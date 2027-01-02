//! Ultra-optimized generalized gap-bounded ML + RL 16-corner enclosure solver
//! (parameterized by `SafetyConfig`, schedule, timezone, and `PzaCurve`).
use crate::config::{goal_at, PzaCurve, SafetyConfig};
use crate::models::direct_actor::{
    context, is_valid_actor_model, observer_update, ActorModel,
};
use crate::models::dispatch::{solve_water_prepared, PreparedWaterGrid};
use crate::models::heat::{exp_decay_12, store_weights, ThermalGrid};
use crate::models::heat_plan::relay;
use crate::models::inertia::{
    advance_prepared_off, advance_prepared_on_pre, boiler_on_cs_base, PlantFit, GAIN_INFLOW,
};
use crate::models::online_rl::{eval_actor_any, OnlinePlantRls};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAX_GAP_BINS: usize = 72;

/// Compact stack representation of 1 or 2 exact interval bounds (zero heap allocations).
#[derive(Clone, Copy)]
pub struct BoundsPair {
    vals: [f64; 2],
    len: usize,
}

impl BoundsPair {
    #[inline]
    pub fn slice(&self) -> &[f64] {
        &self.vals[..self.len]
    }
    #[inline]
    pub fn lo(&self) -> f64 {
        self.vals[0]
    }
    #[inline]
    pub fn hi(&self) -> f64 {
        self.vals[self.len - 1]
    }
    #[inline]
    fn from_lo_hi(lo: f64, hi: f64) -> Self {
        if hi == lo {
            Self {
                vals: [lo, lo],
                len: 1,
            }
        } else if lo < hi {
            Self {
                vals: [lo, hi],
                len: 2,
            }
        } else {
            Self {
                vals: [hi, lo],
                len: 2,
            }
        }
    }
}

/// Exact lower and upper bounds for truncated exponential store. Missing `dose` lies in `[0.0, 60.0]`.
#[inline]
pub fn store_bounds_pair(dose: &[f64], hours: f64) -> BoundsPair {
    if !hours.is_finite() || hours <= 0.0 {
        return BoundsPair::from_lo_hi(f64::NAN, f64::NAN);
    }
    let tau = (hours * 6.0) as usize;
    let len = tau.saturating_mul(3);
    if tau == 0 || len == 0 {
        return BoundsPair::from_lo_hi(f64::NAN, f64::NAN);
    }
    let n = dose.len();
    let mut lo = 0.0;
    let mut missing_w = 0.0;

    if let Some(weights) = store_weights(tau) {
        let valid_k = len.min(n);
        for k in 0..valid_k {
            let v = dose[n - 1 - k];
            let wt = weights[k];
            if v.is_finite() {
                lo += v * wt;
            } else {
                missing_w += wt;
            }
        }
        for k in valid_k..len {
            missing_w += weights[k];
        }
        return BoundsPair::from_lo_hi(lo, lo + 60.0 * missing_w);
    }

    let decay = (-1.0 / (tau as f64)).exp();
    let mut wsum = 0.0;
    let mut w = 1.0;
    for _ in 0..len {
        wsum += w;
        w *= decay;
    }
    w = 1.0;
    for k in 0..len {
        let weight = w / wsum;
        let v = if k < n { dose[n - 1 - k] } else { f64::NAN };
        if v.is_finite() {
            lo += v * weight;
        } else {
            missing_w += weight;
        }
        w *= decay;
    }
    BoundsPair::from_lo_hi(lo, lo + 60.0 * missing_w)
}

pub fn store_bounds(dose: &[f64], hours: f64) -> Vec<f64> {
    store_bounds_pair(dose, hours).slice().to_vec()
}

/// Propagate residual observer bounds over the last 36 transitions.
pub fn residual_range_pair(z: &ThermalGrid, w: &[[f64; 5]], coef: &[f64; 7]) -> Option<BoundsPair> {
    if !coef.iter().all(|v| v.is_finite()) || coef[3] < 0.0 || coef[4] < 0.0 {
        return None;
    }
    let n = z.len();
    if n < 37 || !z.is_well_formed(n) || w.len() < n {
        return None;
    }
    let mut lo = 0.0f64;
    let mut hi = 0.0f64;
    for j in (n - 36)..n {
        let r0 = z.r[j - 1];
        let r1 = z.r[j];
        let d0 = z.dose[j - 1];
        let d1 = z.dose[j];
        let h0 = z.dhw[j - 1];
        let h1 = z.dhw[j];
        if !(r0.is_finite()
            && r1.is_finite()
            && d0.is_finite()
            && d1.is_finite()
            && h0.is_finite()
            && h1.is_finite())
        {
            lo = -0.32;
            hi = 0.32;
            continue;
        }
        if h0 != 0.0 || h1 != 0.0 {
            continue;
        }
        let fast = store_bounds_pair(&z.dose[..j], 1.0);
        let slow = store_bounds_pair(&z.dose[..j], 4.0);
        let mut met_j = w[j];
        if z.air[j].is_finite() {
            met_j[0] = z.air[j];
        }
        lo = observer_update(lo, r0, fast.hi(), slow.hi(), r1, met_j, coef);
        hi = observer_update(hi, r0, fast.lo(), slow.lo(), r1, met_j, coef);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    Some(BoundsPair::from_lo_hi(lo, hi))
}

pub fn residual_range(z: &ThermalGrid, w: &[[f64; 5]], coef: &[f64; 7]) -> Option<Vec<f64>> {
    residual_range_pair(z, w, coef).map(|p| p.slice().to_vec())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryOutput {
    pub at: i64,
    pub active: bool,
    pub band: f64,
    pub room: f64,
    pub goal: f64,
    pub complete: usize,
    pub gap_bins: usize,
    pub residual: [f64; 2],
    pub rl_on: usize,
    pub rl_n: usize,
    pub ml_on: usize,
    pub ml_n: usize,
    pub known_lag: bool,
    pub choice: Option<i64>,
    pub ml_supply: Option<i64>,
    pub ml_range: Option<[i64; 2]>,
    pub rl_range: Option<[i64; 2]>,
    pub peak: f64,
    pub forecast: BTreeMap<String, [f64; 2]>,
}

/// Evaluate real ML (`inertia` plant) and RL v2/v3 across exact missing-history corner bounds.
#[allow(clippy::too_many_arguments)]
pub fn calculate(
    stamps: &[i64],
    z: &ThermalGrid,
    w: &[[f64; 5]],
    plant: &PlantFit,
    actor: &ActorModel,
    band: f64,
    safety: &SafetyConfig,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
) -> Option<RecoveryOutput> {
    calculate_with_rls(
        stamps,
        z,
        w,
        plant,
        actor,
        band,
        safety,
        schedule,
        tz_offset_hours,
        pza_curve,
        None,
    )
}

/// Evaluate real ML (`inertia` plant) and RL v2/v3 across exact missing-history corner bounds,
/// optionally conditioned on live `OnlinePlantRls` gain/bias estimates.
#[allow(clippy::too_many_arguments)]
pub fn calculate_with_rls(
    stamps: &[i64],
    z: &ThermalGrid,
    w: &[[f64; 5]],
    plant: &PlantFit,
    actor: &ActorModel,
    band: f64,
    safety: &SafetyConfig,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    rls: Option<&OnlinePlantRls>,
) -> Option<RecoveryOutput> {
    if stamps.len() != 217 || !z.is_well_formed(217) || w.len() != 253 {
        return None;
    }
    let stamp = stamps[216];
    if stamp % 600 != 0
        || stamps.windows(2).any(|x| x[1] - x[0] != 600)
        || !w[216..].iter().all(|row| row.iter().all(|v| v.is_finite()))
    {
        return None;
    }

    let tail = &z.dose[1..217];
    let complete = match tail.iter().rposition(|v| !v.is_finite()) {
        Some(pos) => tail.len() - (pos + 1),
        None => tail.len(),
    };
    let gap_bins = z.dose.iter().filter(|v| !v.is_finite()).count();
    if !(1..=MAX_GAP_BINS).contains(&gap_bins) || !(3..216).contains(&complete) {
        return None;
    }

    let expected_goal = goal_at(schedule, tz_offset_hours, stamp);
    if z.dose
        .iter()
        .filter(|v| v.is_finite())
        .any(|&v| !(0.0..=60.0).contains(&v))
        || z.dhw[214..217].iter().any(|&v| v != 0.0)
        || z.status[214..217]
            .iter()
            .any(|&v| !(v == 0.0 || v == 1.0))
        || !z.r[214..217].iter().all(|v| v.is_finite())
        || (z.r[215] - z.r[214]).abs() > 0.6
        || (z.r[216] - z.r[215]).abs() > 0.6
        || !(safety.room_min_c < z.r[216] && z.r[216] < safety.room_max_c)
        || !(5.0 < z.water[216] && z.water[216] < 65.0)
        || !(31.0..=63.0).contains(&z.pza[216])
        || !(if z.status[216] == 1.0 {
            (30.0..=70.0).contains(&z.cs[216])
        } else {
            (15.0..=70.0).contains(&z.cs[216])
        })
        || z.u[216] != expected_goal
    {
        return None;
    }

    if !is_valid_actor_model(actor) {
        return None;
    }
    let coef: [f64; 7] = actor.coef.as_slice().try_into().ok()?;
    let gain_hat = rls.map(|r| r.safe_gain()).unwrap_or(1.0);
    let bias_hat = rls.map(|r| r.safe_bias()).unwrap_or(0.0);
    let mut met_now = w[216];
    if z.air[216].is_finite() {
        met_now[0] = z.air[216];
    }
    let pza_now = (pza_curve.eval(met_now[0]) - 0.1).floor();

    let r = z.r[216];
    let water = z.water[216];
    let active = z.status[216];
    let cs = z.cs[216];

    let known_lag = z.r[210].is_finite() && complete >= 7;
    let lag_pair = if known_lag {
        BoundsPair::from_lo_hi(z.r[210], z.r[210])
    } else {
        BoundsPair::from_lo_hi(20.0, 27.0)
    };
    let residual = residual_range_pair(z, w, &coef)?;
    let b_fast = store_bounds_pair(&z.dose, 1.0);
    let b_slow = store_bounds_pair(&z.dose, 4.0);
    let dwell = z
        .status
        .iter()
        .rev()
        .position(|&v| v != active)
        .unwrap_or(stamps.len());
    let ctx = context(stamp, &w[216..241], schedule, tz_offset_hours);

    let mut rl_on = 0usize;
    let mut rl_n = 0usize;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut on_min = f64::INFINITY;
    let mut on_max = f64::NEG_INFINITY;
    for &fast in b_fast.slice() {
        for &slow in b_slow.slice() {
            for &past in lag_pair.slice() {
                for &obs in residual.slice() {
                    let (vote, target) = eval_actor_any(
                        actor,
                        [r, fast, slow, active, water],
                        past,
                        met_now,
                        ctx,
                        obs,
                        if active > 0.5 { cs } else { 0.0 },
                        dwell,
                        gain_hat,
                        bias_hat,
                        pza_now,
                    );
                    if !target.is_finite() {
                        return None;
                    }
                    rl_n += 1;
                    t_min = t_min.min(target);
                    t_max = t_max.max(target);
                    if vote {
                        rl_on += 1;
                        on_min = on_min.min(target);
                        on_max = on_max.max(target);
                    }
                }
            }
        }
    }

    let air_diff = z.air[216] - w[216][0];
    if !air_diff.is_finite() {
        return None;
    }
    let decay12 = exp_decay_12();
    let mut future = [[0.0; 5]; 36];
    future.copy_from_slice(&w[217..253]);
    for i in 0..36 {
        future[i][0] += air_diff * decay12[i];
    }
    let mut goals = [0.0; 37];
    for i in 0..37 {
        goals[i] = goal_at(schedule, tz_offset_hours, stamp + 600 * (i as i64));
    }

    let wgrid = PreparedWaterGrid::build(plant, &future, active, cs, pza_curve);
    let mut pza_floor = wgrid.base_cs;
    let mut pza_cs_base = wgrid.tail_cs_base;
    pza_floor[0] = pza_curve.eval(future[0][0]).floor();
    pza_cs_base[0] = boiler_on_cs_base(plant, pza_floor[0]);

    let b0 = store_bounds_pair(&z.dose, 0.5);
    let b1 = store_bounds_pair(&z.dose, 2.0);
    let b2 = store_bounds_pair(&z.dose, 6.0);
    let b3 = store_bounds_pair(&z.dose, 12.0);

    let mut corners = [[0.0; 7]; 16];
    let mut ml_n = 0usize;
    for &m0 in b0.slice() {
        for &m1 in b1.slice() {
            for &m2 in b2.slice() {
                for &m3 in b3.slice() {
                    corners[ml_n] = [r, m0, m1, m2, m3, water, active];
                    ml_n += 1;
                }
            }
        }
    }

    let mut ml_on = 0usize;
    let mut ml_lo = i64::MAX;
    let mut ml_hi = i64::MIN;
    let mut peak = f64::NEG_INFINITY;
    for idx in 0..ml_n {
        let plan = solve_water_prepared(plant, corners[idx], &wgrid, &goals, true, band)?;
        if plan.heat {
            ml_on += 1;
            if let Some(sup) = plan.supply {
                ml_lo = ml_lo.min(sup);
                ml_hi = ml_hi.max(sup);
            }
        }
        peak = peak.max(plan.peak);
    }

    let mut forecast = BTreeMap::new();
    for i in 0..36 {
        let lim = pza_floor[i];
        let cs_base = pza_cs_base[i];
        let step = wgrid.steps[i];
        let goal_i = goals[i];
        for st in &mut corners[..ml_n] {
            let call = relay(st[0], st[6], goal_i, band);
            *st = if call {
                advance_prepared_on_pre(plant, *st, step, lim, cs_base, GAIN_INFLOW[1])
            } else {
                advance_prepared_off(plant, *st, step)
            };
            if !st.iter().all(|v| v.is_finite()) {
                return None;
            }
        }
        if matches!(i + 1, 6 | 18 | 36) {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for st in &corners[..ml_n] {
                lo = lo.min(st[0]);
                hi = hi.max(st[0]);
            }
            forecast.insert(((i + 1) / 6).to_string(), [lo, hi]);
        }
    }

    let mut min_g = f64::INFINITY;
    let mut max_g = f64::NEG_INFINITY;
    for &g in &goals[..19] {
        min_g = min_g.min(g);
        max_g = max_g.max(g);
    }
    let [low1, high1] = *forecast.get("1")?;
    let mut choice = None;
    if known_lag && rl_on == 0 && low1 >= min_g - 0.6 {
        choice = Some(0);
    } else if known_lag
        && rl_on == rl_n
        && (t_max - t_min) <= 6.0
        && t_min >= 30.0
        && peak < 62.0
        && high1 <= max_g + 0.5
    {
        choice = Some(t_min as i64);
    }

    let ml_supply = if ml_lo <= ml_hi { Some(ml_lo) } else { None };
    let ml_range = if ml_lo <= ml_hi {
        Some([ml_lo, ml_hi])
    } else {
        None
    };
    let rl_range = if rl_on > 0 {
        Some([on_min as i64, on_max as i64])
    } else {
        None
    };

    Some(RecoveryOutput {
        at: stamp,
        active: active > 0.5,
        band,
        room: r,
        goal: goals[0],
        complete,
        gap_bins,
        residual: [residual.lo(), residual.hi()],
        rl_on,
        rl_n,
        ml_on,
        ml_n,
        known_lag,
        choice,
        ml_supply,
        ml_range,
        rl_range,
        peak,
        forecast,
    })
}
