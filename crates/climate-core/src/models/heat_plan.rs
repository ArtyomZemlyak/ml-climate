//! 2-store thermal plant state, relay, and zero-allocation 6-hour beam-search planner
//! with exact `(dur=2, 4, 6)` prefix sharing.
use crate::config::{ClimateError, Result};
use crate::models::heat::{nan_max, store_at, ThermalGrid};
use serde::Serialize;

pub const DECAY: [f64; 2] = [
    0.8464817248906141, // exp(-1/6)
    0.9591894571091382, // exp(-1/24)
];
const ONE_MINUS_DECAY: [f64; 2] = [1.0 - DECAY[0], 1.0 - DECAY[1]];
pub const HORIZON_HOURS: usize = 6;
pub const STEPS_PER_HOUR: usize = 6;
pub const SUPPLY_GRID: [f64; 6] = [36.0, 40.0, 44.0, 48.0, 52.0, 56.0];
const CAP_PENALTY: [f64; 6] = [
    0.002 * (36.0 / 50.0) * (36.0 / 50.0),
    0.002 * (40.0 / 50.0) * (40.0 / 50.0),
    0.002 * (44.0 / 50.0) * (44.0 / 50.0),
    0.002 * (48.0 / 50.0) * (48.0 / 50.0),
    0.002 * (52.0 / 50.0) * (52.0 / 50.0),
    0.002 * (56.0 / 50.0) * (56.0 / 50.0),
];
pub const DURATIONS: [usize; 3] = [2, 4, 6];

/// 5-element 2-store state: `[room, fast_1h, slow_4h, status, water]`.
#[inline]
pub fn state_at(z: &ThermalGrid, idx: usize) -> [f64; 5] {
    let n = z.len();
    if idx >= n || !z.is_well_formed(n) {
        return [f64::NAN; 5];
    }
    [
        z.r[idx],
        store_at(&z.dose, idx, 1.0),
        store_at(&z.dose, idx, 4.0),
        z.status[idx],
        z.water[idx],
    ]
}

#[inline(always)]
pub fn relay(r: f64, prev: f64, goal: f64, band: f64) -> bool {
    let rounded = (r * 10.0).round_ties_even() / 10.0;
    if rounded <= goal - band {
        true
    } else if rounded >= goal + band {
        false
    } else {
        prev > 0.5
    }
}

#[derive(Clone, Copy, Default)]
struct PreparedStep2 {
    air: f64,
    loss_scale: f64,
    base_dr: f64,
}

#[inline(always)]
fn step_prepared_on(
    s: [f64; 5],
    st: PreparedStep2,
    limit: f64,
    c3: f64,
    c4: f64,
) -> [f64; 5] {
    let [r, fast, slow, _, water] = s;
    let flow = water + 0.88 * (limit - water);
    let dose = nan_max(0.8 * flow + 0.2 * water - r, 0.0);
    let dr = st.base_dr + st.loss_scale * (st.air - r) + c3 * fast + c4 * slow;
    [
        r + dr,
        DECAY[0] * fast + ONE_MINUS_DECAY[0] * dose,
        DECAY[1] * slow + ONE_MINUS_DECAY[1] * dose,
        1.0,
        flow,
    ]
}

#[inline(always)]
fn step_prepared_off(s: [f64; 5], st: PreparedStep2, c3: f64, c4: f64) -> [f64; 5] {
    let [r, fast, slow, _, water] = s;
    let flow = water + 0.04 * (r - water);
    let dr = st.base_dr + st.loss_scale * (st.air - r) + c3 * fast + c4 * slow;
    [r + dr, DECAY[0] * fast, DECAY[1] * slow, 0.0, flow]
}

/// One 10-minute 2-store transition step.
#[inline]
pub fn step(
    s: [f64; 5],
    weather: [f64; 5],
    call: bool,
    limit: f64,
    coef: &[f64; 7],
    gain: f64,
) -> [f64; 5] {
    let [r, fast, slow, _was, water] = s;
    let [a, wind, _, se, nw] = weather;
    let flow = if call {
        water + 0.88 * (limit - water)
    } else {
        water + 0.04 * (r - water)
    };
    let dose = if call {
        nan_max(0.8 * flow + 0.2 * water - r, 0.0) * gain
    } else {
        0.0
    };
    let loss = (a - r) * (1.0 / 30.0);
    let dr = (coef[0]
        + coef[1] * loss
        + coef[2] * loss * wind * (1.0 / 12.0)
        + coef[3] * fast * (1.0 / 24.0)
        + coef[4] * slow * (1.0 / 24.0)
        + coef[5] * se * (1.0 / 300.0)
        + coef[6] * nw * (1.0 / 150.0))
        * (1.0 / 6.0);
    [
        r + dr,
        DECAY[0] * fast + ONE_MINUS_DECAY[0] * dose,
        DECAY[1] * slow + ONE_MINUS_DECAY[1] * dose,
        if call { 1.0 } else { 0.0 },
        flow,
    ]
}

fn action_spec(ai: u8) -> (usize, f64) {
    if ai == 0 {
        (0, 0.0)
    } else {
        let k = (ai - 1) as usize;
        (DURATIONS[k / 6], SUPPLY_GRID[k % 6])
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ScenarioPlan {
    pub request_min: i64,
    pub supply_target: Option<i64>,
    pub simulated_1h: f64,
    pub simulated_6h: f64,
}

/// Zero-allocation beam search over 6 hourly heat pulses with exact `(dur=2, 4, 6)` prefix sharing.
pub fn compare(
    initial: [f64; 5],
    w: &[[f64; 5]],
    goals: &[f64; 36],
    coef: &[f64; 7],
) -> Result<ScenarioPlan> {
    if w.len() != 36
        || !initial.iter().all(|v| v.is_finite())
        || !w.iter().all(|r| r.iter().all(|v| v.is_finite()))
        || !goals.iter().all(|v| v.is_finite())
        || !coef.iter().all(|v| v.is_finite())
    {
        return Err(ClimateError::Validation("Incomplete scenario".into()));
    }

    let c0 = coef[0] / 6.0;
    let c1 = coef[1] / 180.0;
    let c2 = coef[2] / 2160.0;
    let c3 = coef[3] / 144.0;
    let c4 = coef[4] / 144.0;
    let c5 = coef[5] / 1800.0;
    let c6 = coef[6] / 900.0;

    let mut prep = [PreparedStep2::default(); 36];
    for i in 0..36 {
        let [air, wind, _, se, nw] = w[i];
        prep[i] = PreparedStep2 {
            air,
            loss_scale: c1 + c2 * wind,
            base_dr: c0 + c5 * se + c6 * nw,
        };
    }

    const WIDTH: usize = 8;
    const MAX_CANDS: usize = WIDTH * 19;

    #[derive(Clone, Copy, Default)]
    struct Beam {
        state: [f64; 5],
        score: f64,
        hist: [u8; HORIZON_HOURS],
    }

    let mut beams = [Beam::default(); WIDTH];
    let mut n_beams = 1usize;
    beams[0] = Beam {
        state: initial,
        score: 0.0,
        hist: [0; HORIZON_HOURS],
    };

    let mut next_beams = [Beam::default(); MAX_CANDS];
    let mut order = [(0.0f64, 0u16); MAX_CANDS];

    for hour in 0..HORIZON_HOURS {
        let base_i = hour * STEPS_PER_HOUR;
        let mut n_next = 0usize;

        for bi in 0..n_beams {
            let b = beams[bi];

            {
                let mut st = b.state;
                let mut sc = b.score;
                if st[3] > 0.5 {
                    sc += 0.25;
                }
                for j in 0..6 {
                    st = step_prepared_off(st, prep[base_i + j], c3, c4);
                    let err = st[0] - goals[base_i + j];
                    sc += err * err;
                }
                let mut hist = b.hist;
                hist[hour] = 0;
                order[n_next] = (sc, n_next as u16);
                next_beams[n_next] = Beam {
                    state: st,
                    score: sc,
                    hist,
                };
                n_next += 1;
            }

            let base_slot = n_next;
            n_next += 18;
            for ci in 0..6 {
                let cap = SUPPLY_GRID[ci];
                let pen = CAP_PENALTY[ci];

                let mut st = b.state;
                let mut sc = b.score;
                if st[3] <= 0.5 {
                    sc += 0.25;
                }
                for j in 0..2 {
                    sc += pen;
                    st = step_prepared_on(st, prep[base_i + j], cap, c3, c4);
                    let err = st[0] - goals[base_i + j];
                    sc += err * err;
                }

                {
                    let mut st2 = st;
                    let mut sc2 = sc + 0.25;
                    for j in 2..6 {
                        st2 = step_prepared_off(st2, prep[base_i + j], c3, c4);
                        let err = st2[0] - goals[base_i + j];
                        sc2 += err * err;
                    }
                    let slot = base_slot + ci;
                    let mut hist = b.hist;
                    hist[hour] = (1 + ci) as u8;
                    order[slot] = (sc2, slot as u16);
                    next_beams[slot] = Beam {
                        state: st2,
                        score: sc2,
                        hist,
                    };
                }

                for j in 2..4 {
                    sc += pen;
                    st = step_prepared_on(st, prep[base_i + j], cap, c3, c4);
                    let err = st[0] - goals[base_i + j];
                    sc += err * err;
                }

                {
                    let mut st4 = st;
                    let mut sc4 = sc + 0.25;
                    for j in 4..6 {
                        st4 = step_prepared_off(st4, prep[base_i + j], c3, c4);
                        let err = st4[0] - goals[base_i + j];
                        sc4 += err * err;
                    }
                    let slot = base_slot + 6 + ci;
                    let mut hist = b.hist;
                    hist[hour] = (7 + ci) as u8;
                    order[slot] = (sc4, slot as u16);
                    next_beams[slot] = Beam {
                        state: st4,
                        score: sc4,
                        hist,
                    };
                }

                for j in 4..6 {
                    sc += pen;
                    st = step_prepared_on(st, prep[base_i + j], cap, c3, c4);
                    let err = st[0] - goals[base_i + j];
                    sc += err * err;
                }
                let slot = base_slot + 12 + ci;
                let mut hist = b.hist;
                hist[hour] = (13 + ci) as u8;
                order[slot] = (sc, slot as u16);
                next_beams[slot] = Beam {
                    state: st,
                    score: sc,
                    hist,
                };
            }
        }

        let ord = &mut order[..n_next];
        let keep = WIDTH.min(n_next);
        if n_next > keep {
            ord.select_nth_unstable_by(keep, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        ord[..keep].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for i in 0..keep {
            beams[i] = next_beams[ord[i].1 as usize];
        }
        n_beams = keep;
    }

    let best = &beams[0];
    let mut st = initial;
    let mut sim_1h = 0.0;
    for i in 0..36 {
        let (dur, cap) = action_spec(best.hist[i / 6]);
        st = if (i % 6) < dur {
            step_prepared_on(st, prep[i], cap, c3, c4)
        } else {
            step_prepared_off(st, prep[i], c3, c4)
        };
        if i == 5 {
            sim_1h = st[0];
        }
    }
    if !sim_1h.is_finite() || !st[0].is_finite() {
        return Err(ClimateError::Validation("Non-finite scenario".into()));
    }
    let (dur0, cap0) = action_spec(best.hist[0]);
    Ok(ScenarioPlan {
        request_min: (dur0 * 10) as i64,
        supply_target: if cap0 > 0.0 { Some(cap0 as i64) } else { None },
        simulated_1h: sim_1h,
        simulated_6h: st[0],
    })
}
