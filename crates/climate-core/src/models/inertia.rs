//! Ultra-optimized 4-store grey-box thermal forecaster, MPC inertia plan, and online NLMS calibration.
use crate::config::{
    goal_at, read_json_opt, round_digits, save_json_atomic, ClimateError, PzaCurve, Result,
};
use crate::models::heat::{
    exp_decay_12, mean_at, mean_col_at, nan_max, nan_min, np_clip, store_at, weather_features_at,
    LinearFit, ThermalGrid, RELAY_BAND,
};
use crate::models::heat_plan::relay;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const DECAY: [f64; 4] = [
    0.7165313105737893,      // exp(-1/3)
    0.9200444146293233,      // exp(-1/12)
    0.972_604_477_116_348_3, // exp(-1/36)
    0.9862071167439162,      // exp(-1/72)
];
pub const ONE_MINUS_DECAY: [f64; 4] = [
    1.0 - DECAY[0],
    1.0 - DECAY[1],
    1.0 - DECAY[2],
    1.0 - DECAY[3],
];
pub const STORE_HOURS: [f64; 4] = [0.5, 2.0, 6.0, 12.0];
pub const GAINS: [f64; 3] = [0.8, 1.0, 1.2];
pub const GAIN_INFLOW: [[f64; 4]; 3] = [
    [
        0.8 * ONE_MINUS_DECAY[0],
        0.8 * ONE_MINUS_DECAY[1],
        0.8 * ONE_MINUS_DECAY[2],
        0.8 * ONE_MINUS_DECAY[3],
    ],
    [
        ONE_MINUS_DECAY[0],
        ONE_MINUS_DECAY[1],
        ONE_MINUS_DECAY[2],
        ONE_MINUS_DECAY[3],
    ],
    [
        1.2 * ONE_MINUS_DECAY[0],
        1.2 * ONE_MINUS_DECAY[1],
        1.2 * ONE_MINUS_DECAY[2],
        1.2 * ONE_MINUS_DECAY[3],
    ],
];

const SUPPLY_GRID: [f64; 6] = [36.0, 40.0, 44.0, 48.0, 52.0, 56.0];
const SUPPLY_PENALTIES: [f64; 6] = [
    0.004 * (36.0 / 50.0) * (36.0 / 50.0),
    0.004 * (40.0 / 50.0) * (40.0 / 50.0),
    0.004 * (44.0 / 50.0) * (44.0 / 50.0),
    0.004 * (48.0 / 50.0) * (48.0 / 50.0),
    0.004 * (52.0 / 50.0) * (52.0 / 50.0),
    0.004 * (56.0 / 50.0) * (56.0 / 50.0),
];

#[derive(Deserialize)]
struct PlantFitRaw {
    boiler: LinearFit,
    gain: [f64; 9],
}

/// Flattened, division-free 4-store plant model with precomputed ON/OFF boiler baselines.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "PlantFitRaw")]
pub struct PlantFit {
    pub boiler: LinearFit,
    pub gain: [f64; 9],
    pub b_mu: [f64; 11],
    pub b_inv_scale: [f64; 11],
    pub b_coef: [f64; 11],
    pub on_base: f64,
    pub off_base: f64,
    pub off_prev0_base: f64,
    pub g_c0: f64,
    pub g_air: f64,
    pub g_wind: f64,
    pub g_m: [f64; 4],
    pub g_se: f64,
    pub g_nw: f64,
}

impl PlantFit {
    /// Construct a validated `PlantFit` programmatically (e.g. for built-in simulators).
    pub fn from_parts(boiler: LinearFit, gain: [f64; 9]) -> std::result::Result<Self, String> {
        Self::try_from(PlantFitRaw { boiler, gain })
    }
}

impl TryFrom<PlantFitRaw> for PlantFit {
    type Error = String;
    fn try_from(raw: PlantFitRaw) -> std::result::Result<Self, Self::Error> {
        if raw.boiler.mu.len() != 11
            || raw.boiler.inv_scale.len() != 11
            || raw.boiler.coef.len() != 11
        {
            return Err("PlantFit boiler linear model must have length 11".into());
        }
        if !raw.gain.iter().all(|v| v.is_finite()) {
            return Err("PlantFit gain contains non-finite values".into());
        }
        let mut b_mu = [0.0; 11];
        let mut b_inv_scale = [0.0; 11];
        let mut b_coef = [0.0; 11];
        b_mu.copy_from_slice(&raw.boiler.mu[..11]);
        b_inv_scale.copy_from_slice(&raw.boiler.inv_scale[..11]);
        b_coef.copy_from_slice(&raw.boiler.coef[..11]);
        let zero_term = |i: usize| ((-b_mu[i]) * b_inv_scale[i]).clamp(-6.0, 6.0) * b_coef[i];
        let one_term0 = ((1.0 - b_mu[0]) * b_inv_scale[0]).clamp(-6.0, 6.0) * b_coef[0];

        let mut on_base = raw.boiler.bias + one_term0;
        for i in 7..11 {
            on_base += zero_term(i);
        }
        let mut off_base = raw.boiler.bias;
        for i in 0..7 {
            off_base += zero_term(i);
        }
        let off_prev0_base = off_base + zero_term(7) + zero_term(9);
        if !on_base.is_finite() || !off_base.is_finite() || !off_prev0_base.is_finite() {
            return Err("PlantFit non-finite boiler baseline".into());
        }

        let g = raw.gain;
        Ok(Self {
            boiler: raw.boiler,
            gain: g,
            b_mu,
            b_inv_scale,
            b_coef,
            on_base,
            off_base,
            off_prev0_base,
            g_c0: g[0] / 6.0,
            g_air: g[1] / 180.0,
            g_wind: g[2] / 2160.0,
            g_m: [g[3] / 144.0, g[4] / 144.0, g[5] / 144.0, g[6] / 144.0],
            g_se: g[7] / 1800.0,
            g_nw: g[8] / 900.0,
        })
    }
}

/// Precomputed per-step weather terms shared across all candidates, beams, corners, and gains.
#[derive(Debug, Clone, Copy, Default)]
pub struct PreparedStep {
    pub air: f64,
    pub loss_scale: f64,
    pub base_dr: f64,
}

#[inline]
pub fn prepare_steps(fit: &PlantFit, weather: &[[f64; 5]; 36]) -> [PreparedStep; 36] {
    let mut out = [PreparedStep::default(); 36];
    for k in 0..36 {
        let [air, wind, _, se, nw] = weather[k];
        out[k] = PreparedStep {
            air,
            loss_scale: fit.g_air + fit.g_wind * wind,
            base_dr: fit.g_c0 + fit.g_se * se + fit.g_nw * nw,
        };
    }
    out
}

#[derive(Deserialize)]
struct InertiaHorizonModelRaw {
    mu: Vec<f64>,
    scale: Vec<f64>,
    coef: Vec<f64>,
    bias: f64,
    mix: f64,
    update: bool,
    amount: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "InertiaHorizonModelRaw")]
pub struct InertiaHorizonModel {
    pub mu: [f64; 51],
    pub inv_scale: [f64; 51],
    pub coef: [f64; 51],
    pub bias: f64,
    pub mix: f64,
    pub update: bool,
    pub amount: f64,
}

impl TryFrom<InertiaHorizonModelRaw> for InertiaHorizonModel {
    type Error = String;
    fn try_from(raw: InertiaHorizonModelRaw) -> std::result::Result<Self, Self::Error> {
        if raw.mu.len() != 51 || raw.scale.len() != 51 || raw.coef.len() != 51 {
            return Err("InertiaHorizonModel must have length 51".into());
        }
        if !raw.bias.is_finite()
            || !raw.mix.is_finite()
            || !raw.amount.is_finite()
            || !raw.mu.iter().all(|v| v.is_finite())
            || !raw.coef.iter().all(|v| v.is_finite())
            || !raw.scale.iter().all(|v| v.is_finite() && *v != 0.0)
        {
            return Err("InertiaHorizonModel contains non-finite values or zero scale".into());
        }
        let mut mu = [0.0; 51];
        let mut inv_scale = [0.0; 51];
        let mut coef = [0.0; 51];
        for i in 0..51 {
            mu[i] = raw.mu[i];
            inv_scale[i] = 1.0 / raw.scale[i];
            if !inv_scale[i].is_finite() {
                return Err("InertiaHorizonModel scale underflow".into());
            }
            coef[i] = raw.coef[i];
        }
        Ok(Self {
            mu,
            inv_scale,
            coef,
            bias: raw.bias,
            mix: raw.mix,
            update: raw.update,
            amount: raw.amount,
        })
    }
}

impl InertiaHorizonModel {
    #[inline]
    pub fn fixed(&self, x: &[f64; 51], base: f64) -> f64 {
        let mut sum = self.bias;
        for i in 0..51 {
            let z = ((x[i] - self.mu[i]) * self.inv_scale[i]).clamp(-6.0, 6.0);
            sum += z * self.coef[i];
        }
        base + self.amount * sum.clamp(-0.8, 0.8)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct InertiaBundle {
    pub plant: PlantFit,
    #[serde(rename = "1")]
    pub h1: InertiaHorizonModel,
    #[serde(rename = "3")]
    pub h3: InertiaHorizonModel,
    #[serde(rename = "6")]
    pub h6: InertiaHorizonModel,
}

impl InertiaBundle {
    pub fn try_horizon(&self, h: usize) -> Option<&InertiaHorizonModel> {
        match h {
            1 => Some(&self.h1),
            3 => Some(&self.h3),
            6 => Some(&self.h6),
            _ => None,
        }
    }
}

/// Precompute the `cs`-dependent constant part of `boiler_flow_on`.
#[inline(always)]
pub fn boiler_on_cs_base(fit: &PlantFit, cs: f64) -> f64 {
    let t3 = ((nan_max(44.0 - cs, 0.0) - fit.b_mu[3]) * fit.b_inv_scale[3]).clamp(-6.0, 6.0)
        * fit.b_coef[3];
    let t4 = ((nan_max(39.0 - cs, 0.0) - fit.b_mu[4]) * fit.b_inv_scale[4]).clamp(-6.0, 6.0)
        * fit.b_coef[4];
    fit.on_base + t3 + t4
}

/// Ultra-fast boiler water response for `call == 1.0` with precomputed `cs_base`.
#[inline(always)]
pub fn boiler_flow_on_pre(fit: &PlantFit, bt: f64, r: f64, prev: f64, cs: f64, cs_base: f64) -> f64 {
    let gap = cs - bt;
    let t1 = ((gap - fit.b_mu[1]) * fit.b_inv_scale[1]).clamp(-6.0, 6.0) * fit.b_coef[1];
    let t2 = ((nan_max(gap, 0.0) - fit.b_mu[2]) * fit.b_inv_scale[2]).clamp(-6.0, 6.0)
        * fit.b_coef[2];
    let t5 = ((prev - fit.b_mu[5]) * fit.b_inv_scale[5]).clamp(-6.0, 6.0) * fit.b_coef[5];
    let t6 = ((prev * gap - fit.b_mu[6]) * fit.b_inv_scale[6]).clamp(-6.0, 6.0) * fit.b_coef[6];
    let delta = cs_base + t1 + t2 + t5 + t6;
    np_clip(bt + delta, r - 2.0, 75.0)
}

#[inline(always)]
pub fn boiler_flow_on(fit: &PlantFit, bt: f64, r: f64, prev: f64, cs: f64) -> f64 {
    boiler_flow_on_pre(fit, bt, r, prev, cs, boiler_on_cs_base(fit, cs))
}

#[inline(always)]
pub fn boiler_flow_off(fit: &PlantFit, bt: f64, r: f64, prev: f64) -> f64 {
    let excess = bt - r;
    let t8 = ((excess - fit.b_mu[8]) * fit.b_inv_scale[8]).clamp(-6.0, 6.0) * fit.b_coef[8];
    let t10 = ((nan_max(excess - 9.0, 0.0) - fit.b_mu[10]) * fit.b_inv_scale[10]).clamp(-6.0, 6.0)
        * fit.b_coef[10];
    let delta = if prev == 0.0 {
        fit.off_prev0_base + t8 + t10
    } else {
        let t7 = ((prev - fit.b_mu[7]) * fit.b_inv_scale[7]).clamp(-6.0, 6.0) * fit.b_coef[7];
        let t9 =
            ((prev * excess - fit.b_mu[9]) * fit.b_inv_scale[9]).clamp(-6.0, 6.0) * fit.b_coef[9];
        fit.off_base + t7 + t8 + t9 + t10
    };
    np_clip(bt + delta, r - 2.0, 75.0)
}

/// General 11-feature boiler water response.
#[inline]
pub fn boiler_flow(fit: &PlantFit, bt: f64, r: f64, call: f64, prev: f64, cs: f64) -> f64 {
    if !cs.is_finite() {
        return f64::NAN;
    }
    if call == 1.0 {
        boiler_flow_on(fit, bt, r, prev, cs)
    } else if call == 0.0 {
        boiler_flow_off(fit, bt, r, prev)
    } else {
        let excess = bt - r;
        let gap = cs - bt;
        let off = 1.0 - call;
        let x = [
            call,
            call * gap,
            call * nan_max(gap, 0.0),
            call * nan_max(44.0 - cs, 0.0),
            call * nan_max(39.0 - cs, 0.0),
            call * prev,
            call * prev * gap,
            off * prev,
            off * excess,
            off * prev * excess,
            off * nan_max(excess - 9.0, 0.0),
        ];
        np_clip(bt + fit.boiler.estimate(&x), r - 2.0, 75.0)
    }
}

#[inline]
pub fn mass_at(z: &ThermalGrid, idx: usize) -> [f64; 4] {
    let n = z.len();
    if idx >= n || !z.is_well_formed(n) {
        return [f64::NAN; 4];
    }
    [
        store_at(&z.dose, idx, 0.5),
        store_at(&z.dose, idx, 2.0),
        store_at(&z.dose, idx, 6.0),
        store_at(&z.dose, idx, 12.0),
    ]
}

#[inline(always)]
pub fn advance_prepared_on_pre(
    fit: &PlantFit,
    s: [f64; 7],
    step: PreparedStep,
    limit: f64,
    cs_base: f64,
    inflow: [f64; 4],
) -> [f64; 7] {
    let r = s[0];
    let bt = s[5];
    let hot = boiler_flow_on_pre(fit, bt, r, s[6], limit, cs_base);
    let dose = nan_max(0.8 * hot + 0.2 * bt - r, 0.0);
    let dr = step.base_dr
        + step.loss_scale * (step.air - r)
        + fit.g_m[0] * s[1]
        + fit.g_m[1] * s[2]
        + fit.g_m[2] * s[3]
        + fit.g_m[3] * s[4];
    [
        r + dr,
        s[1] * DECAY[0] + inflow[0] * dose,
        s[2] * DECAY[1] + inflow[1] * dose,
        s[3] * DECAY[2] + inflow[2] * dose,
        s[4] * DECAY[3] + inflow[3] * dose,
        hot,
        1.0,
    ]
}

#[inline(always)]
pub fn advance_prepared_on(
    fit: &PlantFit,
    s: [f64; 7],
    step: PreparedStep,
    limit: f64,
    inflow: [f64; 4],
) -> [f64; 7] {
    advance_prepared_on_pre(fit, s, step, limit, boiler_on_cs_base(fit, limit), inflow)
}

#[inline(always)]
pub fn advance_prepared_off(fit: &PlantFit, s: [f64; 7], step: PreparedStep) -> [f64; 7] {
    let r = s[0];
    let hot = boiler_flow_off(fit, s[5], r, s[6]);
    let dr = step.base_dr
        + step.loss_scale * (step.air - r)
        + fit.g_m[0] * s[1]
        + fit.g_m[1] * s[2]
        + fit.g_m[2] * s[3]
        + fit.g_m[3] * s[4];
    [
        r + dr,
        s[1] * DECAY[0],
        s[2] * DECAY[1],
        s[3] * DECAY[2],
        s[4] * DECAY[3],
        hot,
        0.0,
    ]
}

/// Single 10-minute 4-store plant step.
#[inline]
pub fn plant_step(
    fit: &PlantFit,
    r: f64,
    m: [f64; 4],
    bt: f64,
    prev: f64,
    call: f64,
    target: f64,
    weather: [f64; 5],
) -> (f64, [f64; 4], f64, f64) {
    let [air, wind, _, se, nw] = weather;
    let hot = boiler_flow(fit, bt, r, call, prev, target);
    let dose = nan_max(0.8 * hot + 0.2 * bt - r, 0.0) * call;
    let next_m = [
        m[0] * DECAY[0] + ONE_MINUS_DECAY[0] * dose,
        m[1] * DECAY[1] + ONE_MINUS_DECAY[1] * dose,
        m[2] * DECAY[2] + ONE_MINUS_DECAY[2] * dose,
        m[3] * DECAY[3] + ONE_MINUS_DECAY[3] * dose,
    ];
    let dr = fit.g_c0
        + (fit.g_air + fit.g_wind * wind) * (air - r)
        + fit.g_m[0] * m[0]
        + fit.g_m[1] * m[1]
        + fit.g_m[2] * m[2]
        + fit.g_m[3] * m[3]
        + fit.g_se * se
        + fit.g_nw * nw;
    (r + dr, next_m, hot, call)
}

/// 7-element state `[r, m0, m1, m2, m3, bt, prev]` advanced with efficiency multiplier `eff`.
#[inline]
pub fn advance_state(
    fit: &PlantFit,
    s: [f64; 7],
    weather: [f64; 5],
    call: f64,
    limit: f64,
    eff: f64,
) -> [f64; 7] {
    let m = [s[1], s[2], s[3], s[4]];
    let (r2, mut mem, bt2, on) = plant_step(fit, s[0], m, s[5], s[6], call, limit, weather);
    if eff != 1.0 && call != 0.0 {
        for i in 0..4 {
            let old = m[i] * DECAY[i];
            mem[i] = old + (mem[i] - old) * eff;
        }
    }
    [r2, mem[0], mem[1], mem[2], mem[3], bt2, on]
}

#[inline]
pub fn initial_state(z: &ThermalGrid, idx: usize) -> [f64; 7] {
    let n = z.len();
    if idx >= n || !z.is_well_formed(n) {
        return [f64::NAN; 7];
    }
    let m = mass_at(z, idx);
    [
        z.r[idx],
        m[0],
        m[1],
        m[2],
        m[3],
        z.water[idx],
        if z.call[idx] > 0.5 { 1.0 } else { 0.0 },
    ]
}

/// 36-step rollout under constant thermostat target `z.u[t]` using a configurable relay band.
pub fn rollout_with_mass_and_band(
    fit: &PlantFit,
    z: &ThermalGrid,
    w: &[[f64; 5]],
    t: usize,
    init_mem: [f64; 4],
    pza_curve: &PzaCurve,
    air_band: f64,
) -> [[f64; 3]; 36] {
    let n = z.len();
    if t >= n
        || !z.is_well_formed(n)
        || t.checked_add(36).is_none_or(|end| end >= w.len())
        || !air_band.is_finite()
        || air_band <= 0.0
    {
        return [[f64::NAN; 3]; 36];
    }
    let mut r = z.r[t];
    let mut bt = z.water[t];
    let s = z.status[t];
    let mut prev = if z.call[t] > 0.5 { 1.0 } else { 0.0 };
    let cs = z.cs[t];
    let u = z.u[t];
    let air_diff = z.air[t] - w[t][0];
    let decay12 = exp_decay_12();
    let mut mem = init_mem;
    let mut path = [[0.0; 3]; 36];

    for j in 0..36 {
        let mut met = w[t + j + 1];
        met[0] += air_diff * decay12[j];
        let mut target = pza_curve.eval(met[0]).floor();
        if j == 0 && s == 1.0 && prev == 1.0 {
            target = cs;
        }
        let demand = if j == 0 {
            s
        } else if relay(r, prev, u, air_band) {
            1.0
        } else {
            0.0
        };
        let (r2, m2, bt2, p2) =
            plant_step(fit, r, mem, bt, prev, demand, np_clip(target, 31.0, 63.0), met);
        r = r2;
        mem = m2;
        bt = bt2;
        prev = p2;
        path[j] = [r, bt, prev];
    }
    path
}

/// 36-step rollout under constant thermostat target `z.u[t]` (default `RELAY_BAND = 0.3`).
pub fn rollout_with_mass(
    fit: &PlantFit,
    z: &ThermalGrid,
    w: &[[f64; 5]],
    t: usize,
    init_mem: [f64; 4],
    pza_curve: &PzaCurve,
) -> [[f64; 3]; 36] {
    rollout_with_mass_and_band(fit, z, w, t, init_mem, pza_curve, RELAY_BAND)
}

pub fn rollout(
    fit: &PlantFit,
    z: &ThermalGrid,
    w: &[[f64; 5]],
    t: usize,
    pza_curve: &PzaCurve,
) -> [[f64; 3]; 36] {
    rollout_with_mass(fit, z, w, t, mass_at(z, t), pza_curve)
}

fn context_base_mid(z: &ThermalGrid, w: &[[f64; 5]], t: usize, gain: [f64; 4]) -> [f64; 37] {
    let n = z.len();
    if t < 36 || t >= n || !z.is_well_formed(n) || t >= w.len() {
        return [f64::NAN; 37];
    }
    let err = z.r[t] - z.u[t];
    let s = z.status[t];
    let mut out = [0.0; 37];
    let mut k = 0usize;
    let mut push = |v: f64| {
        out[k] = v;
        k += 1;
    };
    for g in gain {
        push(g);
    }
    push(gain[0] - gain[2]);
    push(z.b[t] - z.r[t]);
    push(err);
    push(s);
    push((z.r[t] - z.r[t - 2]) - (z.r[t - 2] - z.r[t - 4]));
    push(z.water[t] - z.r[t]);
    push(z.call[t]);
    push(nan_max(err, 0.0) * s);
    push(nan_min(err, 0.0) * (1.0 - s));

    for lag in [1usize, 3, 6, 12, 24] {
        push(z.r[t] - z.r[t - lag]);
        push(z.b[t] - z.b[t - lag]);
        push(mean_at(&z.dose, t, lag));
    }
    for lag in [6usize, 18, 36] {
        push(mean_col_at(w, 3, t, lag));
        push(z.air[t] - z.air[t - lag]);
        push(mean_at(&z.status, t, lag));
    }
    debug_assert_eq!(k, 37);
    out
}

#[inline]
fn context_assemble(
    z: &ThermalGrid,
    w: &[[f64; 5]],
    t: usize,
    h: usize,
    path: &[[f64; 3]; 36],
    mid37: &[f64; 37],
    pza_curve: &PzaCurve,
) -> [f64; 51] {
    let n = h.saturating_mul(6);
    let zn = z.len();
    if n == 0
        || n > 36
        || t >= zn
        || !z.is_well_formed(zn)
        || t.checked_add(n).is_none_or(|end| end >= w.len())
    {
        return [f64::NAN; 51];
    }
    let forecast = path[n - 1][0];
    let mut call_sum = 0.0;
    let mut bt_sum = 0.0;
    for j in 0..n {
        bt_sum += path[j][1];
        call_sum += path[j][2];
    }
    let inv_n = 1.0 / (n as f64);
    let mut out = [0.0; 51];
    out[0] = forecast - z.r[t];
    out[1] = call_sum * inv_n;
    out[2] = bt_sum * inv_n - z.water[t];
    out[3..40].copy_from_slice(mid37);
    out[40..48].copy_from_slice(&weather_features_at(w, t, n, pza_curve));
    out[48] = w[t + 1][3];
    out[49] = w[t + n][3];
    out[50] = w[t + n][0] - z.air[t];
    out
}

/// Build 51-feature context vector for horizon `h` (1, 3, 6).
pub fn context_at(
    z: &ThermalGrid,
    w: &[[f64; 5]],
    t: usize,
    h: usize,
    path: &[[f64; 3]; 36],
    pza_curve: &PzaCurve,
) -> [f64; 51] {
    let mid = context_base_mid(z, w, t, mass_at(z, t));
    context_assemble(z, w, t, h, path, &mid, pza_curve)
}

#[inline]
pub fn online_x(z: &ThermalGrid, t: usize) -> [f64; 6] {
    let n = z.len();
    if t < 6 || t >= n || !z.is_well_formed(n) {
        return [f64::NAN; 6];
    }
    [
        1.0f64.clamp(-1.5, 1.5),
        (z.r[t] - z.u[t]).clamp(-1.5, 1.5),
        (z.status[t] - 0.5).clamp(-1.5, 1.5),
        ((z.air[t] + 5.0) / 18.0).clamp(-1.5, 1.5),
        ((z.b[t] - z.r[t] - 2.0) / 4.0).clamp(-1.5, 1.5),
        (z.r[t] - z.r[t - 6]).clamp(-1.5, 1.5),
    ]
}

#[inline]
pub fn calibrate(weights: &[f64; 6], x: &[f64; 6], pred: f64, h: usize) -> f64 {
    let mut dot = 0.0;
    for i in 0..6 {
        dot += weights[i] * x[i];
    }
    let lim = 0.08 * (h as f64);
    pred + dot.clamp(-lim, lim)
}

#[inline]
pub fn learn_weights(
    weights: &[f64; 6],
    x: &[f64; 6],
    pred: f64,
    actual: f64,
    h: usize,
) -> [f64; 6] {
    let lim = 0.25 * (h as f64);
    let err = (actual - pred).clamp(-lim, lim);
    let norm = 1.0 + x.iter().map(|v| v * v).sum::<f64>();
    // Scale both step size and L2 shrinkage by 1/sqrt(6*h) for overlapping 10-min correlated
    // windows so multi-step overshoot is suppressed without crushing steady-state h=3/h=6 weights.
    let corr = (6.0 * (h as f64)).sqrt();
    let step_scale = 0.035 * err / norm / corr;
    let decay = 1.0 - 0.001 / corr;
    let mut out = [0.0; 6];
    for i in 0..6 {
        out[i] = (decay * weights[i] + step_scale * x[i]).clamp(-0.12, 0.12);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InertiaPlanResult {
    Blocked { blocked: String },
    Plan {
        request_min: i64,
        supply_target: Option<i64>,
        simulated_1h: f64,
    },
}

impl InertiaPlanResult {
    pub fn is_blocked(&self) -> bool {
        matches!(self, InertiaPlanResult::Blocked { .. })
    }
}

#[inline(always)]
fn rank_costs(costs: [f64; 3]) -> f64 {
    let mean = (costs[0] + costs[1] + costs[2]) * (1.0 / 3.0);
    let max = costs[0].max(costs[1]).max(costs[2]);
    0.65 * mean + 0.35 * max
}

/// Zero-allocation 6-hour beam search with 3 efficiency gains and exact `(dur=2, 4, 6)` prefix sharing.
pub fn project_inertia_plan(
    fit: &PlantFit,
    z: &ThermalGrid,
    w: &[[f64; 5]],
    stamp: i64,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
) -> InertiaPlanResult {
    let n = z.len();
    if n < 37 || !z.is_well_formed(n) {
        return InertiaPlanResult::Blocked {
            blocked: "telemetry".into(),
        };
    }
    let end = n - 1;
    let active_now = z.status[end] > 0.5;
    let supply = z.cs[end];
    if z.dhw[end] > 0.0
        || !(z.duty[end] + z.water[end]).is_finite()
        || (active_now && !supply.is_finite())
    {
        return InertiaPlanResult::Blocked {
            blocked: "telemetry".into(),
        };
    }
    if active_now && z.call[end] > 0.0 && (supply < 20.0 || z.water[end] - supply > 12.0) {
        return InertiaPlanResult::Blocked {
            blocked: "supply".into(),
        };
    }
    let s0 = initial_state(z, end);
    if !s0.iter().all(|v| v.is_finite()) || w.len() < end + 37 {
        return InertiaPlanResult::Blocked {
            blocked: "telemetry".into(),
        };
    }

    let air_diff = z.air[end] - w[end][0];
    if !air_diff.is_finite() {
        return InertiaPlanResult::Blocked {
            blocked: "telemetry".into(),
        };
    }
    let decay12 = exp_decay_12();
    let mut future = [[0.0; 5]; 36];
    future.copy_from_slice(&w[end + 1..end + 37]);
    for k in 0..36 {
        future[k][0] += air_diff * decay12[k];
        if !future[k].iter().all(|v| v.is_finite()) {
            return InertiaPlanResult::Blocked {
                blocked: "telemetry".into(),
            };
        }
    }
    let prep = prepare_steps(fit, &future);

    let mut goals = [0.0; 36];
    for k in 0..36 {
        goals[k] = goal_at(schedule, tz_offset_hours, stamp + 600 * ((k + 1) as i64));
    }

    const WIDTH: usize = 12;
    const MAX_CANDS: usize = WIDTH * 19;

    #[derive(Clone, Copy)]
    struct Beam {
        states: [[f64; 7]; 3],
        costs: [f64; 3],
        hist: [u8; 6],
    }

    impl Default for Beam {
        fn default() -> Self {
            Self {
                states: [[0.0; 7]; 3],
                costs: [0.0; 3],
                hist: [0; 6],
            }
        }
    }

    let mut beams = [Beam::default(); WIDTH];
    let mut n_beams = 1usize;
    beams[0] = Beam {
        states: [s0, s0, s0],
        costs: [0.0; 3],
        hist: [0; 6],
    };

    let supply_cs_base: [f64; 6] = std::array::from_fn(|i| boiler_on_cs_base(fit, SUPPLY_GRID[i]));
    let mut next_beams = [Beam::default(); MAX_CANDS];
    let mut order = [(0.0f64, 0u16); MAX_CANDS];

    for hour in 0..6 {
        let base_k = 6 * hour;
        let mut n_next = 0usize;

        for bi in 0..n_beams {
            let b = beams[bi];

            {
                let mut states = b.states;
                let mut costs = b.costs;
                for g in 0..3 {
                    if states[g][6] > 0.5 {
                        costs[g] += 0.32;
                    }
                    for j in 0..6 {
                        let k = base_k + j;
                        states[g] = advance_prepared_off(fit, states[g], prep[k]);
                        let err = states[g][0] - goals[k];
                        costs[g] += err * err;
                    }
                }
                let mut hist = b.hist;
                hist[hour] = 0;
                order[n_next] = (rank_costs(costs), n_next as u16);
                next_beams[n_next] = Beam {
                    states,
                    costs,
                    hist,
                };
                n_next += 1;
            }

            let base_slot = n_next;
            n_next += 18;
            for ci in 0..6 {
                let lim = SUPPLY_GRID[ci];
                let cs_base = supply_cs_base[ci];
                let pen = SUPPLY_PENALTIES[ci];

                let mut states = b.states;
                let mut costs = b.costs;
                for g in 0..3 {
                    if states[g][6] <= 0.5 {
                        costs[g] += 0.32;
                    }
                    for j in 0..2 {
                        let k = base_k + j;
                        costs[g] += pen;
                        states[g] = advance_prepared_on_pre(
                            fit,
                            states[g],
                            prep[k],
                            lim,
                            cs_base,
                            GAIN_INFLOW[g],
                        );
                        let err = states[g][0] - goals[k];
                        costs[g] += err * err;
                    }
                }

                {
                    let mut st2 = states;
                    let mut c2 = costs;
                    for g in 0..3 {
                        c2[g] += 0.32;
                        for j in 2..6 {
                            let k = base_k + j;
                            st2[g] = advance_prepared_off(fit, st2[g], prep[k]);
                            let err = st2[g][0] - goals[k];
                            c2[g] += err * err;
                        }
                    }
                    let slot = base_slot + ci;
                    let mut hist = b.hist;
                    hist[hour] = (1 + ci) as u8;
                    order[slot] = (rank_costs(c2), slot as u16);
                    next_beams[slot] = Beam {
                        states: st2,
                        costs: c2,
                        hist,
                    };
                }

                for g in 0..3 {
                    for j in 2..4 {
                        let k = base_k + j;
                        costs[g] += pen;
                        states[g] = advance_prepared_on_pre(
                            fit,
                            states[g],
                            prep[k],
                            lim,
                            cs_base,
                            GAIN_INFLOW[g],
                        );
                        let err = states[g][0] - goals[k];
                        costs[g] += err * err;
                    }
                }

                {
                    let mut st4 = states;
                    let mut c4 = costs;
                    for g in 0..3 {
                        c4[g] += 0.32;
                        for j in 4..6 {
                            let k = base_k + j;
                            st4[g] = advance_prepared_off(fit, st4[g], prep[k]);
                            let err = st4[g][0] - goals[k];
                            c4[g] += err * err;
                        }
                    }
                    let slot = base_slot + 6 + ci;
                    let mut hist = b.hist;
                    hist[hour] = (7 + ci) as u8;
                    order[slot] = (rank_costs(c4), slot as u16);
                    next_beams[slot] = Beam {
                        states: st4,
                        costs: c4,
                        hist,
                    };
                }

                for g in 0..3 {
                    for j in 4..6 {
                        let k = base_k + j;
                        costs[g] += pen;
                        states[g] = advance_prepared_on_pre(
                            fit,
                            states[g],
                            prep[k],
                            lim,
                            cs_base,
                            GAIN_INFLOW[g],
                        );
                        let err = states[g][0] - goals[k];
                        costs[g] += err * err;
                    }
                }
                let slot = base_slot + 12 + ci;
                let mut hist = b.hist;
                hist[hour] = (13 + ci) as u8;
                order[slot] = (rank_costs(costs), slot as u16);
                next_beams[slot] = Beam {
                    states,
                    costs,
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

    let opt0 = beams[0].hist[0];
    let (dur0, lim0) = if opt0 == 0 {
        (0usize, 0.0f64)
    } else {
        let k = (opt0 - 1) as usize;
        ([2usize, 4, 6][k / 6], SUPPLY_GRID[k % 6])
    };
    let mut s = s0;
    for j in 0..6 {
        s = if j < dur0 {
            advance_prepared_on(fit, s, prep[j], lim0, GAIN_INFLOW[1])
        } else {
            advance_prepared_off(fit, s, prep[j])
        };
    }
    if !s[0].is_finite() || !beams[0].costs.iter().all(|v| v.is_finite()) {
        return InertiaPlanResult::Blocked {
            blocked: "telemetry".into(),
        };
    }
    InertiaPlanResult::Plan {
        request_min: (dur0 * 10) as i64,
        supply_target: if lim0 > 0.0 { Some(lim0 as i64) } else { None },
        simulated_1h: round_digits(s[0], 2),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreRow {
    pub n: i64,
    pub mae: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InertiaLiveOutput {
    pub mode: String,
    pub hold: BTreeMap<String, f64>,
    pub updates: i64,
    pub skipped: i64,
    pub water_10min: f64,
    pub plan: InertiaPlanResult,
    pub scores: BTreeMap<String, ScoreRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct QueueEntry {
    key: String,
    due: i64,
    features: [f64; 6],
    target: f64,
    values: [f64; 3],
    /// Uncalibrated fixed+mix base prediction saved at enqueue time so NLMS recomputes
    /// fresh error against *current* weights on maturation (prevents 6x delayed-residual overshoot).
    #[serde(default)]
    base_val: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LearningState {
    version: i64,
    at: i64,
    queue: Vec<QueueEntry>,
    weights: BTreeMap<String, [f64; 6]>,
    metrics: BTreeMap<String, (i64, f64, f64, f64)>,
    learned: i64,
    skipped: i64,
    #[serde(default)]
    last: Option<InertiaLiveOutput>,
}

impl LearningState {
    fn new_state() -> Self {
        let mut weights = BTreeMap::new();
        let mut metrics = BTreeMap::new();
        for h in ["1", "3", "6"] {
            weights.insert(h.to_string(), [0.0; 6]);
            metrics.insert(h.to_string(), (0, 0.0, 0.0, 0.0));
        }
        Self {
            version: 1,
            at: 0,
            queue: Vec::new(),
            weights,
            metrics,
            learned: 0,
            skipped: 0,
            last: None,
        }
    }

    fn is_sane(&self) -> bool {
        if self.version != 1 || self.at < 0 || self.learned < 0 || self.skipped < 0 {
            return false;
        }
        for (k, wt) in &self.weights {
            if !matches!(k.as_str(), "1" | "3" | "6") || !wt.iter().all(|v| v.is_finite()) {
                return false;
            }
        }
        for (k, &(cnt, a, b, c)) in &self.metrics {
            if !matches!(k.as_str(), "1" | "3" | "6")
                || cnt < 0
                || !a.is_finite()
                || !b.is_finite()
                || !c.is_finite()
            {
                return false;
            }
        }
        for q in &self.queue {
            if !matches!(q.key.as_str(), "1" | "3" | "6")
                || !q.features.iter().all(|v| v.is_finite())
                || !q.target.is_finite()
                || !q.values.iter().all(|v| v.is_finite())
                || !q.base_val.is_none_or(|v| v.is_finite())
            {
                return false;
            }
        }
        true
    }
}

fn load_learning_state_or_reset(path: &Path) -> LearningState {
    match read_json_opt::<LearningState>(path) {
        Ok(Some(st)) if st.is_sane() => st,
        Ok(Some(_)) => {
            eprintln!(
                "Warning: resetting invalid thermal learning state at {}",
                path.display()
            );
            LearningState::new_state()
        }
        Ok(None) => LearningState::new_state(),
        Err(e) => {
            eprintln!(
                "Warning: resetting corrupt thermal learning state at {}: {e}",
                path.display()
            );
            LearningState::new_state()
        }
    }
}

/// Advance online inertia calibration state atomically.
#[allow(clippy::too_many_arguments)]
pub fn live_tick(
    folder: &Path,
    stamp: i64,
    z: &ThermalGrid,
    w: &[[f64; 5]],
    legacy_hold: [f64; 3],
    v2_hold: [f64; 3],
    models: &InertiaBundle,
    stamps: &[i64],
    air_band: f64,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    persist_state: bool,
) -> Result<InertiaLiveOutput> {
    let n = stamps.len();
    if n < 217
        || stamps[n - 1] != stamp
        || stamps.windows(2).any(|x| x[1] - x[0] != 600)
        || w.len() < n + 36
        || !z.is_well_formed(n)
    {
        return Err(ClimateError::Validation(
            "Thermal data and timestamp do not match".into(),
        ));
    }
    if !legacy_hold.iter().all(|v| v.is_finite()) || !v2_hold.iter().all(|v| v.is_finite()) {
        return Err(ClimateError::Validation("Non-finite hold forecast".into()));
    }
    if stamp <= 0 || stamp % 600 != 0 {
        return Err(ClimateError::Validation(
            "Wrong learning state or timestamp".into(),
        ));
    }
    let state_path = folder.join("thermal-learning-v1.json");
    let mut state = load_learning_state_or_reset(&state_path);
    for h in ["1", "3", "6"] {
        state.weights.entry(h.to_string()).or_insert([0.0; 6]);
        state
            .metrics
            .entry(h.to_string())
            .or_insert((0, 0.0, 0.0, 0.0));
    }

    if stamp < state.at {
        if state.at - stamp <= 3600
            && let Some(last) = state.last
        {
            return Ok(last);
        }
        // Large backward jump (or bogus future state.at): clear pending queue and resume cleanly.
        state.queue.clear();
        state.at = 0;
        state.last = None;
    } else if stamp == state.at
        && let Some(last) = state.last
    {
        return Ok(last);
    }
    let t = z.len() - 1;
    let current = z.r[t];
    if !(10.0 < current && current < 40.0) || !z.u[t].is_finite() {
        return Err(ClimateError::Validation("Invalid label".into()));
    }

    let mut future = Vec::with_capacity(state.queue.len());
    for q in state.queue.drain(..) {
        if q.due > stamp {
            if q.due <= stamp.saturating_add(21_600) {
                future.push(q);
            }
            continue;
        }
        let h: usize = match q.key.as_str() {
            "1" => 1,
            "3" => 3,
            "6" => 6,
            _ => {
                return Err(ClimateError::Validation(format!(
                    "Invalid horizon key in learning queue: {}",
                    q.key
                )));
            }
        };
        let hm = models
            .try_horizon(h)
            .ok_or_else(|| ClimateError::Validation("Invalid horizon".into()))?;
        let span = 6 * h + 1;
        let start = z.len().saturating_sub(span);
        let clean_u = z.u[start..].iter().all(|&v| v == q.target);
        let clean_dhw = if h == 1 {
            z.dhw[start..].iter().all(|&d| d == 0.0)
        } else {
            let max_dhw_bins = if h == 3 { 0.6 } else { 1.2 };
            z.dhw[start..]
                .iter()
                .all(|&d| d.is_finite() && (0.0..=1.0).contains(&d))
                && z.dhw.last().copied() == Some(0.0)
                && z.dhw[start..].iter().sum::<f64>() <= max_dhw_bins
        };
        let clean_rd = z.r[start..]
            .iter()
            .zip(&z.duty[start..])
            .all(|(&r, &d)| (r + d).is_finite())
            && z.r[start..].windows(2).all(|w| (w[1] - w[0]).abs() <= 0.6);
        if q.due != stamp || !clean_u || !clean_dhw || !clean_rd {
            state.skipped += 1;
            continue;
        }
        let m = state
            .metrics
            .entry(q.key.clone())
            .or_insert((0, 0.0, 0.0, 0.0));
        m.0 += 1;
        m.1 += (q.values[0] - current).abs();
        m.2 += (q.values[1] - current).abs();
        m.3 += (q.values[2] - current).abs();
        if !m.1.is_finite() || !m.2.is_finite() || !m.3.is_finite() {
            return Err(ClimateError::Validation(
                "Non-finite metrics in thermal learning state".into(),
            ));
        }
        if hm.update
            && let Some(wt) = state.weights.get_mut(&q.key)
        {
            let pred_now = match q.base_val {
                Some(bv) => calibrate(wt, &q.features, bv, h),
                None => q.values[2],
            };
            let next_wt = learn_weights(wt, &q.features, pred_now, current, h);
            if !next_wt.iter().all(|v| v.is_finite()) {
                return Err(ClimateError::Validation("Non-finite learned weights".into()));
            }
            *wt = next_wt;
            state.learned += 1;
        }
    }
    state.queue = future;

    let init_mass = mass_at(z, t);
    let eff_band = if air_band.is_finite() && air_band > 0.0 {
        air_band
    } else {
        RELAY_BAND
    };
    let path = rollout_with_mass_and_band(&models.plant, z, w, t, init_mass, pza_curve, eff_band);
    let mid37 = context_base_mid(z, w, t, init_mass);
    let feats = online_x(z, t);
    if !feats.iter().all(|v| v.is_finite()) || !path[0][1].is_finite() {
        return Err(ClimateError::Validation("Unusable estimate".into()));
    }
    let mut estimates = BTreeMap::new();
    for (idx, h) in [1usize, 3, 6].into_iter().enumerate() {
        let k = h.to_string();
        let m = models
            .try_horizon(h)
            .ok_or_else(|| ClimateError::Validation("Invalid horizon".into()))?;
        let x = context_assemble(z, w, t, h, &path, &mid37, pza_curve);
        let base = v2_hold[idx];
        let val = m.fixed(&x, base) * (1.0 - m.mix) + path[6 * h - 1][0] * m.mix;
        let pred = if m.update {
            let wt = state.weights.get(&k).copied().unwrap_or([0.0; 6]);
            calibrate(&wt, &feats, val, h)
        } else {
            val
        };
        if !(10.0 < pred && pred < 40.0) {
            return Err(ClimateError::Validation("Unusable estimate".into()));
        }
        estimates.insert(k.clone(), round_digits(pred, 3));
        state.queue.push(QueueEntry {
            key: k,
            due: stamp + 3600 * (h as i64),
            features: feats,
            target: z.u[t],
            values: [legacy_hold[idx], base, pred],
            base_val: Some(val),
        });
    }
    if state.queue.len() > 128 {
        let drop_n = state.queue.len() - 128;
        state.queue.drain(0..drop_n);
    }

    let mut scores = BTreeMap::new();
    for (k, &(cnt, a, b, c)) in &state.metrics {
        if cnt < 0 || !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return Err(ClimateError::Validation(
                "Non-finite metrics in thermal learning state".into(),
            ));
        }
        let mae = if cnt > 0 {
            let nf = cnt as f64;
            let row = [
                round_digits(a / nf, 4),
                round_digits(b / nf, 4),
                round_digits(c / nf, 4),
            ];
            if !row.iter().all(|v| v.is_finite()) {
                return Err(ClimateError::Validation("Non-finite MAE score".into()));
            }
            Some(row)
        } else {
            None
        };
        scores.insert(k.clone(), ScoreRow { n: cnt, mae });
    }

    let result = InertiaLiveOutput {
        mode: "shadow".into(),
        hold: estimates,
        updates: state.learned,
        skipped: state.skipped,
        water_10min: round_digits(path[0][1], 2),
        plan: project_inertia_plan(&models.plant, z, w, stamp, schedule, tz_offset_hours),
        scores,
    };
    state.last = Some(result.clone());
    state.at = stamp;
    if persist_state {
        save_json_atomic(&state_path, &state)?;
    }
    Ok(result)
}

/// Read-only snapshot of live 4-store NLMS online weight calibration for `/api/learning`.
#[derive(Debug, Clone, Serialize)]
pub struct NlmsLearningSnapshot {
    pub at: i64,
    pub learned: i64,
    pub skipped: i64,
    pub weights: BTreeMap<String, [f64; 6]>,
    pub scores: BTreeMap<String, ScoreRow>,
}

/// Read `thermal-learning-v1.json` safely without mutating disk (returns `None` if absent or corrupt).
pub fn read_nlms_snapshot(folder: &Path) -> Option<NlmsLearningSnapshot> {
    let state: LearningState = read_json_opt(&folder.join("thermal-learning-v1.json"))
        .ok()
        .flatten()?;
    if state.version != 1 {
        return None;
    }
    let mut weights = BTreeMap::new();
    for (k, wt) in &state.weights {
        if matches!(k.as_str(), "1" | "3" | "6") && wt.iter().all(|v| v.is_finite()) {
            let mut rounded = [0.0; 6];
            for (dst, &src) in rounded.iter_mut().zip(wt.iter()) {
                *dst = round_digits(src, 4);
            }
            weights.insert(k.clone(), rounded);
        }
    }
    let mut scores = BTreeMap::new();
    for (k, &(cnt, a, b, c)) in &state.metrics {
        if !matches!(k.as_str(), "1" | "3" | "6")
            || cnt < 0
            || !a.is_finite()
            || !b.is_finite()
            || !c.is_finite()
        {
            continue;
        }
        let mae = if cnt > 0 {
            let nf = cnt as f64;
            let row = [
                round_digits(a / nf, 4),
                round_digits(b / nf, 4),
                round_digits(c / nf, 4),
            ];
            if row.iter().all(|v| v.is_finite()) {
                Some(row)
            } else {
                None
            }
        } else {
            None
        };
        scores.insert(k.clone(), ScoreRow { n: cnt, mae });
    }
    Some(NlmsLearningSnapshot {
        at: state.at,
        learned: state.learned,
        skipped: state.skipped,
        weights,
        scores,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nlms_queue_backward_compat_dhw_skip_and_recomputed_pred_no_overshoot() {
        // 1. Legacy thermal-learning-v1.json QueueEntry without `base_val` must deserialize cleanly
        let legacy_json = r#"{
            "version": 1,
            "at": 1767225600,
            "queue": [{
                "key": "1",
                "due": 1767229200,
                "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "target": 23.0,
                "values": [23.0, 23.0, 23.0]
            }],
            "weights": {"1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
            "metrics": {"1": [0, 0.0, 0.0, 0.0]},
            "learned": 0,
            "skipped": 0
        }"#;
        let parsed: LearningState =
            serde_json::from_str(legacy_json).expect("legacy LearningState must deserialize");
        assert_eq!(parsed.queue.len(), 1);
        assert_eq!(parsed.queue[0].base_val, None);

        // 2. Recomputing pred_now = calibrate(wt, x, base_val, 1) converges cleanly without
        //    overshooting a +0.05 C constant bias across 144 correlated 10-min steps (24h).
        let mut wt = [0.0f64; 6];
        let x = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let base_val = 23.0;
        let actual = 23.05;
        for _ in 0..144 {
            let pred_now = calibrate(&wt, &x, base_val, 1);
            wt = learn_weights(&wt, &x, pred_now, actual, 1);
        }
        assert!(
            wt[0] > 0.025 && wt[0] <= 0.05,
            "NLMS bias weight must approach +0.05 cleanly without overshoot, got {}",
            wt[0]
        );

        // 3. Scaled decay preserves h=6 steady-state calibration (does not crush weight to ~30%)
        let mut wt6 = [0.0f64; 6];
        for _ in 0..1000 {
            let pred_now = calibrate(&wt6, &x, base_val, 6);
            wt6 = learn_weights(&wt6, &x, pred_now, actual, 6);
        }
        assert!(
            wt6[0] > 0.042 && wt6[0] <= 0.05,
            "h=6 NLMS steady-state retention must remain >84% of +0.05 bias, got {}",
            wt6[0]
        );

        // 4. Corrupt thermal-learning-v1.json self-heals via load_learning_state_or_reset
        let tmp = std::env::temp_dir().join(format!(
            "ml_climate_nlms_heal_{}.json",
            std::process::id()
        ));
        std::fs::write(&tmp, "{truncated corrupt").unwrap();
        let healed = load_learning_state_or_reset(&tmp);
        assert_eq!(healed.version, 1);
        assert_eq!(healed.at, 0);
        assert!(healed.is_sane());
        let _ = std::fs::remove_file(&tmp);
    }
}
