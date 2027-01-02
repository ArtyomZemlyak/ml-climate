//! Ultra-optimized receding-horizon 10-minute MPC heat dispatcher with prefix sharing
//! and exact monotone branch-and-bound pruning.
use crate::config::{goal_at, round_digits, PzaCurve};
use crate::models::heat::{exp_decay_12, nan_max, ThermalGrid};
use crate::models::heat_plan::relay;
use crate::models::inertia::{
    advance_prepared_off, advance_prepared_on_pre, boiler_on_cs_base, initial_state, prepare_steps,
    PlantFit, PreparedStep, GAIN_INFLOW,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelayPlan {
    pub heat: bool,
    pub minutes: i64,
    pub delay: i64,
    pub supply: Option<i64>,
    pub peak: f64,
    pub intervention: bool,
    pub baseline: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterPlan {
    pub heat: bool,
    pub minutes: i64,
    pub delay: i64,
    pub supply: Option<i64>,
    pub peak: f64,
}

#[inline(always)]
fn eval_score(cost: [f64; 3]) -> f64 {
    let mean = (cost[0] + cost[1] + cost[2]) * (1.0 / 3.0);
    let max = cost[0].max(cost[1]).max(cost[2]);
    0.65 * mean + 0.35 * max
}

#[inline(always)]
fn steps_finite(steps: &[PreparedStep; 36]) -> bool {
    steps
        .iter()
        .all(|st| st.air.is_finite() && st.loss_scale.is_finite() && st.base_dr.is_finite())
}

/// Compare baseline schedule vs 10-minute midpoint override across all 3 efficiency gains.
pub fn relay_plan_prepared(
    fit: &PlantFit,
    state: [f64; 7],
    steps: &[PreparedStep; 36],
    base_cs: &[f64; 36],
    goals: &[f64; 37],
    band: f64,
) -> Option<RelayPlan> {
    if !state.iter().all(|v| v.is_finite())
        || !goals.iter().all(|v| v.is_finite())
        || !band.is_finite()
        || !base_cs.iter().all(|v| v.is_finite())
        || !steps_finite(steps)
    {
        return None;
    }
    let mut s = [[state; 3]; 2];
    let mut loss = [[0.0; 3]; 2];
    let mut costs = [[0.0; 3]; 2];
    let mut peak = [0.0f64; 2];
    let mut req_mid = [[false; 2]; 6];
    let first = base_cs[0] as i64;

    for k in 0..36 {
        let cs = base_cs[k];
        let step = steps[k];
        let weight = match k + 1 {
            3 => 0.10 / 3.0,
            6 => 0.20 / 6.0,
            18 => 0.45 / 18.0,
            36 => 0.25 / 36.0,
            _ => 0.0,
        };
        let settings = [goals[k], if k == 0 { 23.5 } else { goals[k] }];
        let goal_next = goals[k + 1];
        for branch in 0..2 {
            let setting = settings[branch];
            for g in 0..3 {
                let on = relay(s[branch][g][0], s[branch][g][6], setting, band);
                if k < 6 && g == 1 {
                    req_mid[k][branch] = on;
                }
                s[branch][g] = if on {
                    advance_prepared_on_pre(
                        fit,
                        s[branch][g],
                        step,
                        cs,
                        boiler_on_cs_base(fit, cs),
                        GAIN_INFLOW[g],
                    )
                } else {
                    advance_prepared_off(fit, s[branch][g], step)
                };
                peak[branch] = nan_max(peak[branch], s[branch][g][5]);
                let e = (s[branch][g][0] - goal_next).abs();
                loss[branch][g] += e + nan_max(e - 0.6, 0.0);
                if weight > 0.0 {
                    costs[branch][g] += weight * loss[branch][g];
                }
            }
        }
    }

    if !costs.iter().all(|row| row.iter().all(|v| v.is_finite()))
        || !peak.iter().all(|v| v.is_finite())
    {
        return None;
    }

    let use_override =
        req_mid[0][0] != req_mid[0][1] && (0..3).all(|g| costs[1][g] < costs[0][g]);
    let idx = if use_override { 1 } else { 0 };
    let seq: [bool; 6] = [
        req_mid[0][idx],
        req_mid[1][idx],
        req_mid[2][idx],
        req_mid[3][idx],
        req_mid[4][idx],
        req_mid[5][idx],
    ];
    let delay = seq.iter().position(|&b| b).unwrap_or(0);
    let run = if seq.iter().any(|&b| b) {
        (delay..6)
            .find(|&k| !seq[k])
            .map(|k| k - delay)
            .unwrap_or(6 - delay)
    } else {
        0
    };

    Some(RelayPlan {
        heat: seq[0],
        minutes: (run * 10) as i64,
        delay: (delay * 10) as i64,
        supply: if seq[0] { Some(first) } else { None },
        peak: round_digits(peak[idx], 2),
        intervention: use_override,
        baseline: costs[0][1],
    })
}

pub fn relay_plan(
    fit: &PlantFit,
    state: [f64; 7],
    weather: &[[f64; 5]; 36],
    goals: &[f64; 37],
    previous_cs: f64,
    band: f64,
    pza_curve: &PzaCurve,
) -> Option<RelayPlan> {
    let steps = prepare_steps(fit, weather);
    let base_cs = prepare_base_cs(weather, state[6], previous_cs, pza_curve);
    relay_plan_prepared(fit, state, &steps, &base_cs, goals, band)
}

#[inline]
pub fn prepare_base_cs(
    weather: &[[f64; 5]; 36],
    prev_call: f64,
    previous_cs: f64,
    pza_curve: &PzaCurve,
) -> [f64; 36] {
    let mut base_cs = [0.0; 36];
    for k in 0..36 {
        base_cs[k] = pza_curve.eval(weather[k][0]).floor();
    }
    if prev_call > 0.5 && (31.0..=63.0).contains(&previous_cs) {
        base_cs[0] = previous_cs;
    }
    base_cs
}

/// Precomputed water penalties and `cs_base` terms for `solve_water_prepared`.
#[derive(Clone, Copy)]
pub struct PreparedWaterGrid {
    pub steps: [PreparedStep; 36],
    pub base_cs: [f64; 36],
    pub tail_cs_base: [f64; 36],
    pub tail_pen: [f64; 36],
    pub water_6: [[f64; 6]; 3],
    pub cs_base_6: [[f64; 6]; 3],
    pub pen_6: [[f64; 6]; 3],
}

impl PreparedWaterGrid {
    pub fn build(
        fit: &PlantFit,
        weather: &[[f64; 5]; 36],
        prev_call: f64,
        previous_cs: f64,
        pza_curve: &PzaCurve,
    ) -> Self {
        let steps = prepare_steps(fit, weather);
        let base_cs = prepare_base_cs(weather, prev_call, previous_cs, pza_curve);
        let mut tail_pen = [0.0; 36];
        let mut tail_cs_base = [0.0; 36];
        for k in 0..36 {
            let w = base_cs[k] * 0.02;
            tail_pen[k] = 0.003 * w * w;
            tail_cs_base[k] = boiler_on_cs_base(fit, base_cs[k]);
        }
        let offsets = [0.0, -2.0, 2.0];
        let mut water_6 = [[0.0; 6]; 3];
        let mut cs_base_6 = [[0.0; 6]; 3];
        let mut pen_6 = [[0.0; 6]; 3];
        for oi in 0..3 {
            let off = offsets[oi];
            for k in 0..6 {
                let w = if off == 0.0 {
                    base_cs[k]
                } else {
                    (base_cs[k] + off).clamp(36.0, 56.0)
                };
                water_6[oi][k] = w;
                cs_base_6[oi][k] = boiler_on_cs_base(fit, w);
                let ws = w * 0.02;
                pen_6[oi][k] = 0.003 * ws * ws;
            }
        }
        Self {
            steps,
            base_cs,
            tail_cs_base,
            tail_pen,
            water_6,
            cs_base_6,
            pen_6,
        }
    }
}

/// Enumerate all 64 first-hour pulse candidates + 5h thermostat tail using prefix sharing
/// and exact monotone branch-and-bound pruning.
pub fn solve_water_prepared(
    fit: &PlantFit,
    state: [f64; 7],
    grid: &PreparedWaterGrid,
    goals: &[f64; 37],
    vary_water: bool,
    band: f64,
) -> Option<WaterPlan> {
    let n_offsets = if vary_water { 3usize } else { 1usize };
    if !state.iter().all(|v| v.is_finite())
        || !goals.iter().all(|v| v.is_finite())
        || !band.is_finite()
        || !grid.base_cs.iter().all(|v| v.is_finite())
        || !grid.tail_cs_base.iter().all(|v| v.is_finite())
        || !grid.tail_pen.iter().all(|v| v.is_finite())
        || !steps_finite(&grid.steps)
        || !(0..n_offsets).all(|oi| {
            grid.water_6[oi].iter().all(|v| v.is_finite())
                && grid.cs_base_6[oi].iter().all(|v| v.is_finite())
                && grid.pen_6[oi].iter().all(|v| v.is_finite())
        })
    {
        return None;
    }

    let mut off_s = [[state; 3]; 7];
    let mut off_c = [[0.0; 3]; 7];
    let mut off_p = [0.0f64; 7];
    for k in 0..6 {
        let mut s = off_s[k];
        let mut c = off_c[k];
        let mut p = off_p[k];
        let step = grid.steps[k];
        let goal_next = goals[k + 1];
        for g in 0..3 {
            if s[g][6] > 0.5 {
                c[g] += 0.08;
            }
            s[g] = advance_prepared_off(fit, s[g], step);
            let err = s[g][0] - goal_next;
            c[g] += err * err;
            p = nan_max(p, s[g][5]);
        }
        if !c.iter().all(|v| v.is_finite()) || !p.is_finite() {
            return None;
        }
        off_s[k + 1] = s;
        off_c[k + 1] = c;
        off_p[k + 1] = p;
    }

    struct BestWater {
        score: f64,
        ord: usize,
        a: usize,
        b: usize,
        first: f64,
        peak: f64,
    }
    let mut best = BestWater {
        score: f64::INFINITY,
        ord: usize::MAX,
        a: 0,
        b: 0,
        first: 0.0,
        peak: 0.0,
    };
    let mut invalid = false;

    let finish_tail = |best: &mut BestWater,
                       invalid: &mut bool,
                       mut s: [[f64; 7]; 3],
                       mut cost: [f64; 3],
                       mut peak: f64,
                       a: usize,
                       b: usize,
                       tail_start: usize,
                       first_water: f64,
                       ord_idx: usize| {
        for k in tail_start..6 {
            let step = grid.steps[k];
            let goal_next = goals[k + 1];
            for g in 0..3 {
                if s[g][6] > 0.5 {
                    cost[g] += 0.08;
                }
                s[g] = advance_prepared_off(fit, s[g], step);
                let err = s[g][0] - goal_next;
                cost[g] += err * err;
                peak = nan_max(peak, s[g][5]);
            }
        }
        if !cost.iter().all(|v| v.is_finite()) || !peak.is_finite() {
            *invalid = true;
            return;
        }
        let h1_score = eval_score(cost);
        if !h1_score.is_finite() {
            *invalid = true;
            return;
        }
        if best.score.is_finite() && h1_score > best.score {
            return;
        }
        for k in 6..36 {
            let step = grid.steps[k];
            let water = grid.base_cs[k];
            let cs_base = grid.tail_cs_base[k];
            let w_pen = grid.tail_pen[k];
            let goal_k = goals[k];
            let goal_next = goals[k + 1];
            for g in 0..3 {
                let on = relay(s[g][0], s[g][6], goal_k, band);
                let prev_on = s[g][6] > 0.5;
                if on != prev_on {
                    cost[g] += 0.08;
                }
                if on {
                    cost[g] += w_pen;
                    s[g] = advance_prepared_on_pre(fit, s[g], step, water, cs_base, GAIN_INFLOW[g]);
                } else {
                    s[g] = advance_prepared_off(fit, s[g], step);
                }
                let err = s[g][0] - goal_next;
                cost[g] += err * err;
                peak = nan_max(peak, s[g][5]);
            }
            if !cost.iter().all(|v| v.is_finite()) || !peak.is_finite() {
                *invalid = true;
                return;
            }
            let cur_score = eval_score(cost);
            if !cur_score.is_finite() {
                *invalid = true;
                return;
            }
            if best.score.is_finite() && cur_score > best.score {
                return;
            }
        }
        let score = eval_score(cost);
        if !score.is_finite() {
            *invalid = true;
            return;
        }
        if score < best.score || (score == best.score && ord_idx < best.ord) {
            best.score = score;
            best.ord = ord_idx;
            best.a = a;
            best.b = b;
            best.first = first_water;
            best.peak = peak;
        }
    };

    finish_tail(
        &mut best,
        &mut invalid,
        off_s[6],
        off_c[6],
        off_p[6],
        0,
        0,
        6,
        grid.base_cs[0],
        0,
    );
    if invalid {
        return None;
    }

    let mut pair_base = 0usize;
    for a in 0..6 {
        let num_b = 6 - a;
        for oi in 0..n_offsets {
            let mut s = off_s[a];
            let mut cost = off_c[a];
            let mut peak = off_p[a];
            let first_water = grid.water_6[oi][0];
            let mut same_as_zero = oi != 0;

            for step_idx in 0..num_b {
                let k = a + step_idx;
                let b = k + 1;
                let water = grid.water_6[oi][k];
                if water != grid.water_6[0][k] {
                    same_as_zero = false;
                }
                let w_pen = grid.pen_6[oi][k];
                let cs_base = grid.cs_base_6[oi][k];
                let step = grid.steps[k];
                let goal_next = goals[k + 1];

                for g in 0..3 {
                    if s[g][6] <= 0.5 {
                        cost[g] += 0.08;
                    }
                    cost[g] += w_pen;
                    s[g] = advance_prepared_on_pre(fit, s[g], step, water, cs_base, GAIN_INFLOW[g]);
                    let err = s[g][0] - goal_next;
                    cost[g] += err * err;
                    peak = nan_max(peak, s[g][5]);
                }

                if !cost.iter().all(|v| v.is_finite()) || !peak.is_finite() {
                    return None;
                }
                let cur_score = eval_score(cost);
                if !cur_score.is_finite() {
                    return None;
                }

                if same_as_zero {
                    continue;
                }
                if best.score.is_finite() && cur_score > best.score {
                    break;
                }
                let ord_idx = 1 + (pair_base + step_idx) * n_offsets + oi;
                finish_tail(
                    &mut best,
                    &mut invalid,
                    s,
                    cost,
                    peak,
                    a,
                    b,
                    b,
                    first_water,
                    ord_idx,
                );
                if invalid {
                    return None;
                }
            }
        }
        pair_base += num_b;
    }

    if invalid || !best.score.is_finite() || !best.peak.is_finite() {
        return None;
    }
    let active = best.a == 0 && best.b > 0;
    Some(WaterPlan {
        heat: active,
        minutes: ((best.b - best.a) * 10) as i64,
        delay: (best.a * 10) as i64,
        supply: if active { Some(best.first as i64) } else { None },
        peak: round_digits(best.peak, 1),
    })
}

pub fn solve_water(
    fit: &PlantFit,
    state: [f64; 7],
    weather: &[[f64; 5]; 36],
    goals: &[f64; 37],
    previous_cs: f64,
    vary_water: bool,
    band: f64,
    pza_curve: &PzaCurve,
) -> Option<WaterPlan> {
    let grid = PreparedWaterGrid::build(fit, weather, state[6], previous_cs, pza_curve);
    solve_water_prepared(fit, state, &grid, goals, vary_water, band)
}

pub fn solve(
    fit: &PlantFit,
    state: [f64; 7],
    weather: &[[f64; 5]; 36],
    goals: &[f64; 37],
    previous_cs: f64,
    vary_water: bool,
    band: f64,
    pza_curve: &PzaCurve,
) -> Option<(RelayPlan, WaterPlan)> {
    let grid = PreparedWaterGrid::build(fit, weather, state[6], previous_cs, pza_curve);
    let live = relay_plan_prepared(fit, state, &grid.steps, &grid.base_cs, goals, band)?;
    let water = solve_water_prepared(fit, state, &grid, goals, vary_water, band)?;
    Some((live, water))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DispatchOutput {
    Blocked { blocked: String },
    Ready {
        at: i64,
        band: f64,
        active: bool,
        pza: RelayPlan,
        water_shadow: WaterPlan,
        trend: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        actor: Option<serde_json::Value>,
    },
}

/// Full 10-minute dispatch projection.
pub fn project(
    fit: &PlantFit,
    z: &ThermalGrid,
    w: &[[f64; 5]],
    stamp: i64,
    band: f64,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
) -> DispatchOutput {
    let n = z.len();
    if n < 37 || !z.is_well_formed(n) {
        return DispatchOutput::Blocked {
            blocked: "telemetry".into(),
        };
    }
    let end = n - 1;
    if w.len() < n + 36 {
        return DispatchOutput::Blocked {
            blocked: "weather".into(),
        };
    }
    let mut state = initial_state(z, end);
    let air_diff = z.air[end] - w[end][0];
    let decay12 = exp_decay_12();
    let mut future = [[0.0; 5]; 36];
    future.copy_from_slice(&w[n..n + 36]);
    for k in 0..36 {
        future[k][0] += air_diff * decay12[k];
    }
    let valid_status = z.status[end] == 0.0 || z.status[end] == 1.0;
    let active_now = z.status[end] > 0.5;
    if !state.iter().all(|v| v.is_finite())
        || !air_diff.is_finite()
        || !future.iter().all(|r| r.iter().all(|v| v.is_finite()))
        || z.dhw[end] != 0.0
        || !valid_status
        || !(5.0 < state[5] && state[5] < 65.0)
        || !(15.0..=70.0).contains(&z.pza[end])
        || (active_now && !z.cs[end].is_finite())
        || !z.r[end - 6].is_finite()
    {
        return DispatchOutput::Blocked {
            blocked: "telemetry".into(),
        };
    }
    state[6] = z.status[end];
    let cs_now = if active_now { z.cs[end] } else { 0.0 };
    let mut goals = [0.0; 37];
    for k in 0..37 {
        goals[k] = goal_at(schedule, tz_offset_hours, stamp + 600 * (k as i64));
    }
    match solve(fit, state, &future, &goals, cs_now, true, band, pza_curve) {
        Some((pza, water_shadow)) => DispatchOutput::Ready {
            at: stamp,
            band,
            active: state[6] > 0.5,
            pza,
            water_shadow,
            trend: round_digits(state[0] - z.r[end - 6], 2),
            actor: None,
        },
        None => DispatchOutput::Blocked {
            blocked: "model".into(),
        },
    }
}
