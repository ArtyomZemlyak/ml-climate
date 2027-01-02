//! Parameterized thermal grid construction, PZA curve evaluation, exponential stores,
//! 63-feature matrix builder, and zero-allocation direct MLP + Ridge ensemble forecast.
use crate::config::{ClimateError, PzaCurve, Result};
use crate::telemetry::{asof_slice, open_readonly, query_series, SetpointMask};
use serde::Deserialize;
use std::path::Path;
use std::sync::OnceLock;

pub const RELAY_BAND: f64 = 0.3;

/// Configured SQLite telemetry channel paths for building a 10-minute `ThermalGrid`.
#[derive(Debug, Clone)]
pub struct ThermalChannelPaths {
    pub ch: String,
    pub flame: String,
    pub dhw: String,
    pub fault: String,
    pub rml: String,
    pub bt: String,
    pub cs: String,
    pub outside: String,
    pub boiler_room: String,
    pub room: String,
    pub target: String,
    pub status: String,
}

impl ThermalChannelPaths {
    pub fn as_array(&self) -> [(&'static str, &str); 12] {
        [
            ("ch", &self.ch),
            ("flame", &self.flame),
            ("dhw", &self.dhw),
            ("fault", &self.fault),
            ("rml", &self.rml),
            ("bt", &self.bt),
            ("cs", &self.cs),
            ("outside", &self.outside),
            ("boiler", &self.boiler_room),
            ("room", &self.room),
            ("target", &self.target),
            ("status", &self.status),
        ]
    }
}

/// NumPy-compatible `np.clip(x, lo, hi)`: propagates NaN and never panics on inverted bounds (`lo > hi`).
#[inline]
pub fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() || lo.is_nan() || hi.is_nan() {
        f64::NAN
    } else if lo >= hi {
        hi
    } else {
        x.clamp(lo, hi)
    }
}

/// NumPy-compatible `np.maximum(a, b)` that propagates NaN.
#[inline]
pub fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// NumPy-compatible `np.minimum(a, b)` that propagates NaN.
#[inline]
pub fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

/// Precomputed `exp(-k / 12.0)` for `k = 0..36`.
#[inline]
pub fn exp_decay_12() -> &'static [f64; 36] {
    static TABLE: OnceLock<[f64; 36]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|k| (-(k as f64) / 12.0).exp()))
}

/// Precomputed `exp(-k / 4.0)` for `k = 0..12`.
#[inline]
pub fn exp_decay_4() -> &'static [f64; 12] {
    static TABLE: OnceLock<[f64; 12]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|k| (-(k as f64) / 4.0).exp()))
}

struct StoreTables {
    t3: [f64; 9],
    t6: [f64; 18],
    t12: [f64; 36],
    t24: [f64; 72],
    t36: [f64; 108],
    t72: [f64; 216],
}

fn build_store_weights<const N: usize>(tau: usize) -> [f64; N] {
    let decay = (-1.0 / (tau as f64)).exp();
    let mut raw = [0.0; N];
    let mut w = 1.0;
    let mut sum = 0.0;
    for slot in &mut raw {
        *slot = w;
        sum += w;
        w *= decay;
    }
    let inv = 1.0 / sum;
    for slot in &mut raw {
        *slot *= inv;
    }
    raw
}

/// Precomputed normalized exponential kernel weights for all 6 thermal time constants.
#[inline]
pub fn store_weights(tau: usize) -> Option<&'static [f64]> {
    static TABLES: OnceLock<StoreTables> = OnceLock::new();
    let t = TABLES.get_or_init(|| StoreTables {
        t3: build_store_weights::<9>(3),
        t6: build_store_weights::<18>(6),
        t12: build_store_weights::<36>(12),
        t24: build_store_weights::<72>(24),
        t36: build_store_weights::<108>(36),
        t72: build_store_weights::<216>(72),
    });
    match tau {
        3 => Some(&t.t3),
        6 => Some(&t.t6),
        12 => Some(&t.t12),
        24 => Some(&t.t24),
        36 => Some(&t.t36),
        72 => Some(&t.t72),
        _ => None,
    }
}

/// Fail-closed moving average over `n` samples ending at `idx`.
#[inline]
pub fn mean_at(x: &[f64], idx: usize, n: usize) -> f64 {
    if n == 0 || idx >= x.len() || idx + 1 < n {
        return f64::NAN;
    }
    let start = idx + 1 - n;
    let mut sum = 0.0;
    for &v in &x[start..=idx] {
        if !v.is_finite() {
            return f64::NAN;
        }
        sum += v;
    }
    sum / (n as f64)
}

/// Zero-allocation column moving average directly over `&[[f64; 5]]`.
#[inline]
pub fn mean_col_at(w: &[[f64; 5]], col: usize, idx: usize, n: usize) -> f64 {
    if n == 0 || col >= 5 || idx >= w.len() || idx + 1 < n {
        return f64::NAN;
    }
    let start = idx + 1 - n;
    let mut sum = 0.0;
    for row in &w[start..=idx] {
        let v = row[col];
        if !v.is_finite() {
            return f64::NAN;
        }
        sum += v;
    }
    sum / (n as f64)
}

#[inline]
pub fn lag_at(x: &[f64], idx: usize, n: usize) -> f64 {
    if idx < n || idx - n >= x.len() {
        f64::NAN
    } else {
        x[idx - n]
    }
}

/// Fail-closed truncated exponential moving average (`3 * hours * 6` bins) ending at `idx`.
#[inline]
pub fn store_at(x: &[f64], idx: usize, hours: f64) -> f64 {
    if !hours.is_finite() || hours <= 0.0 {
        return f64::NAN;
    }
    let tau = (hours * 6.0) as usize;
    let len = tau.saturating_mul(3);
    if tau == 0 || len == 0 || idx >= x.len() || idx + 1 < len {
        return f64::NAN;
    }
    if let Some(weights) = store_weights(tau) {
        let mut acc = 0.0;
        let slice = &x[idx + 1 - len..=idx];
        for (k, &wt) in weights.iter().enumerate() {
            let v = slice[len - 1 - k];
            if !v.is_finite() {
                return f64::NAN;
            }
            acc += v * wt;
        }
        return acc;
    }
    let mut acc = 0.0;
    let mut wsum = 0.0;
    let decay = (-1.0 / (tau as f64)).exp();
    let mut w = 1.0;
    for k in 0..len {
        let v = x[idx - k];
        if !v.is_finite() {
            return f64::NAN;
        }
        acc += v * w;
        wsum += w;
        w *= decay;
    }
    acc / wsum
}

/// Zero-allocation truncated exponential moving average on a column of `&[[f64; 5]]`.
#[inline]
pub fn store_col_at(w: &[[f64; 5]], col: usize, idx: usize, hours: f64) -> f64 {
    if col >= 5 || !hours.is_finite() || hours <= 0.0 {
        return f64::NAN;
    }
    let tau = (hours * 6.0) as usize;
    let len = tau.saturating_mul(3);
    if tau == 0 || len == 0 || idx >= w.len() || idx + 1 < len {
        return f64::NAN;
    }
    let slice = &w[idx + 1 - len..=idx];
    if let Some(weights) = store_weights(tau) {
        let mut acc = 0.0;
        for (k, &wt) in weights.iter().enumerate() {
            let v = slice[len - 1 - k][col];
            if !v.is_finite() {
                return f64::NAN;
            }
            acc += v * wt;
        }
        return acc;
    }
    let mut acc = 0.0;
    let mut wsum = 0.0;
    let decay = (-1.0 / (tau as f64)).exp();
    let mut wt = 1.0;
    for k in 0..len {
        let v = slice[len - 1 - k][col];
        if !v.is_finite() {
            return f64::NAN;
        }
        acc += v * wt;
        wsum += wt;
        wt *= decay;
    }
    acc / wsum
}

/// Full vector version of `store`.
pub fn store_vec(x: &[f64], hours: f64) -> Vec<f64> {
    (0..x.len()).map(|i| store_at(x, i, hours)).collect()
}

/// 10-minute thermal state arrays covering room, weather, schedule, boiler, and PZA.
#[derive(Debug, Clone)]
pub struct ThermalGrid {
    pub r: Vec<f64>,
    pub air: Vec<f64>,
    pub u: Vec<f64>,
    pub b: Vec<f64>,
    pub status: Vec<f64>,
    pub duty: Vec<f64>,
    pub dose: Vec<f64>,
    pub water: Vec<f64>,
    pub cs: Vec<f64>,
    pub call: Vec<f64>,
    pub dhw: Vec<f64>,
    pub lit: Vec<f64>,
    pub pza: Vec<f64>,
}

impl ThermalGrid {
    pub fn len(&self) -> usize {
        self.r.len()
    }
    pub fn is_empty(&self) -> bool {
        self.r.is_empty()
    }
    /// Verify all 13 component vectors have identical length `n`.
    pub fn is_well_formed(&self, n: usize) -> bool {
        self.r.len() == n
            && self.air.len() == n
            && self.u.len() == n
            && self.b.len() == n
            && self.status.len() == n
            && self.duty.len() == n
            && self.dose.len() == n
            && self.water.len() == n
            && self.cs.len() == n
            && self.call.len() == n
            && self.dhw.len() == n
            && self.lit.len() == n
            && self.pza.len() == n
    }
}

/// Build `ThermalGrid` from raw series on exact 10-minute `stamps`.
pub fn build_grid(
    raw: &[Vec<(i64, Option<f64>)>; 12],
    stamps: &[i64],
    water_request: Option<&[(i64, Option<f64>)]>,
    pza_curve: &PzaCurve,
) -> Result<ThermalGrid> {
    if stamps.windows(2).any(|w| w[1] - w[0] != 600) {
        return Err(ClimateError::Validation("Expected ten minute steps".into()));
    }
    let n = stamps.len();
    let mut mins = Vec::with_capacity(n * 10);
    for &s in stamps {
        for m in 0..10 {
            mins.push(s - 540 + m * 60);
        }
    }
    // 0=ch, 1=flame, 2=dhw, 3=fault, 4=rml, 5=bt, 6=cs, 7=outside, 8=boiler, 9=room, 10=target, 11=status.
    let ch = asof_slice(&raw[0], &mins, 75);
    let fl = asof_slice(&raw[1], &mins, 75);
    let dhw_m = asof_slice(&raw[2], &mins, 75);
    let fault = asof_slice(&raw[3], &mins, 75);
    let bt = asof_slice(&raw[5], &mins, 75);
    let cs_m = asof_slice(&raw[6], &mins, 75);

    let r = asof_slice(&raw[9], stamps, 1200);
    let air = asof_slice(&raw[7], stamps, 900);
    let u = asof_slice(&raw[10], stamps, 36 * 3600);
    let b = asof_slice(&raw[8], stamps, 1800);
    let mut status = asof_slice(&raw[11], stamps, 36 * 3600);

    if let Some(wr) = water_request {
        let wr_vals = asof_slice(wr, stamps, 1800);
        for i in 0..n {
            if wr_vals[i] == 1.0 {
                status[i] = 1.0;
            }
        }
    }

    let mut duty = Vec::with_capacity(n);
    let mut dose = Vec::with_capacity(n);
    let mut water = Vec::with_capacity(n);
    let mut cs = Vec::with_capacity(n);
    let mut call = Vec::with_capacity(n);
    let mut dhw = Vec::with_capacity(n);
    let mut lit = Vec::with_capacity(n);
    let mut pza = Vec::with_capacity(n);

    for i in 0..n {
        let base = i * 10;
        let mut on_sum = 0.0;
        let mut act_sum = 0.0;
        let mut dose_sum = 0.0;
        let mut dhw_sum = 0.0;
        let mut any_bad_good = false;
        let mut any_bad_dhw = false;
        let mut any_bad_dose = !r[i].is_finite();
        let mut last_on = f64::NAN;

        for m in 0..10 {
            let k = base + m;
            let good =
                ch[k].is_finite() && fl[k].is_finite() && dhw_m[k].is_finite() && fault[k] == 0.0;
            if !dhw_m[k].is_finite() {
                any_bad_dhw = true;
            } else {
                dhw_sum += dhw_m[k];
            }
            if !good {
                any_bad_good = true;
                any_bad_dose = true;
                if m == 9 {
                    last_on = f64::NAN;
                }
            } else {
                let is_on = if ch[k] == 1.0 && fl[k] == 1.0 && dhw_m[k] == 0.0 {
                    1.0
                } else {
                    0.0
                };
                let is_act = if ch[k] == 1.0 && dhw_m[k] == 0.0 {
                    1.0
                } else {
                    0.0
                };
                on_sum += is_on;
                act_sum += is_act;
                if m == 9 {
                    last_on = is_on;
                }
                if !bt[k].is_finite() || !r[i].is_finite() {
                    any_bad_dose = true;
                } else {
                    dose_sum += is_act * (bt[k] - r[i]).clamp(0.0, 60.0);
                }
            }
        }
        duty.push(if any_bad_good { f64::NAN } else { on_sum / 10.0 });
        call.push(if any_bad_good { f64::NAN } else { act_sum / 10.0 });
        dose.push(if any_bad_dose { f64::NAN } else { dose_sum / 10.0 });
        dhw.push(if any_bad_dhw { f64::NAN } else { dhw_sum / 10.0 });
        water.push(bt[base + 9]);
        cs.push(cs_m[base + 9]);
        lit.push(last_on);
        pza.push(pza_curve.eval(air[i]));
    }

    Ok(ThermalGrid {
        r,
        air,
        u,
        b,
        status,
        duty,
        dose,
        water,
        cs,
        call,
        dhw,
        lit,
        pza,
    })
}

/// Load 217-step thermal measurements ending at `stamp` from `points.sqlite`.
/// Load a contiguous `total_steps`-bin (10-minute cadence) thermal window ending at `stamp`.
pub fn load_measurements_window(
    folder: &Path,
    stamp: i64,
    total_steps: usize,
    channels: &ThermalChannelPaths,
    water_status_path: Option<&str>,
    pza_curve: &PzaCurve,
    setpoint_mask: Option<&SetpointMask>,
) -> Result<(Vec<i64>, ThermalGrid)> {
    if total_steps < 2 {
        return Err(ClimateError::Validation("total_steps must be >= 2".into()));
    }
    let last_idx = (total_steps - 1) as i64;
    let mut stamps = Vec::with_capacity(total_steps);
    for k in 0..total_steps {
        stamps.push(stamp - (last_idx - (k as i64)) * 600);
    }
    let db = open_readonly(folder)?;
    let mut raw: [Vec<(i64, Option<f64>)>; 12] = Default::default();
    for (idx, (key, path)) in channels.as_array().into_iter().enumerate() {
        let age = if key == "target" || key == "status" {
            36 * 3600
        } else {
            1800
        };
        let rows = query_series(&db, path, stamps[0] - age, stamp)?;
        if rows.is_empty() && key != "rml" {
            return Err(ClimateError::Validation(format!("Missing channel {key}")));
        }
        raw[idx] = rows;
    }
    let water_req = if let Some(path) = water_status_path {
        let rows = query_series(&db, path, stamps[0] - 1800, stamp)?;
        if rows.is_empty() { None } else { Some(rows) }
    } else {
        None
    };
    let mut z = build_grid(&raw, &stamps, water_req.as_deref(), pza_curve)?;
    if let Some(mask) = setpoint_mask {
        mask.apply(&db, &stamps, &mut z.u)?;
    }
    Ok((stamps, z))
}

pub fn load_measurements(
    folder: &Path,
    stamp: i64,
    channels: &ThermalChannelPaths,
    water_status_path: Option<&str>,
    pza_curve: &PzaCurve,
    setpoint_mask: Option<&SetpointMask>,
) -> Result<(Vec<i64>, ThermalGrid)> {
    load_measurements_window(
        folder,
        stamp,
        217,
        channels,
        water_status_path,
        pza_curve,
        setpoint_mask,
    )
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ThermalCoverage {
    pub complete: usize,
    pub required: usize,
    pub earliest: i64,
}

/// Count contiguous finite trailing bins in the last 216 intervals.
pub fn coverage(z: &ThermalGrid, stamp: i64) -> ThermalCoverage {
    let start = z.dose.len().saturating_sub(216);
    let tail = &z.dose[start..];
    let last_gap = tail.iter().rposition(|v| !v.is_finite());
    let complete = match last_gap {
        Some(pos) => tail.len() - (pos + 1),
        None => tail.len(),
    };
    let required = 216usize;
    ThermalCoverage {
        complete,
        required,
        earliest: stamp + ((required - complete) as i64) * 600,
    }
}

/// Compute the 8 weather features at index `t` over the next `n` 10-minute bins.
#[inline]
pub fn weather_features_at(w: &[[f64; 5]], t: usize, n: usize, pza_curve: &PzaCurve) -> [f64; 8] {
    if n == 0 || t.checked_add(n).is_none_or(|end| end >= w.len()) {
        return [f64::NAN; 8];
    }
    let mut sum = [0.0; 5];
    for k in 1..=n {
        let row = w[t + k];
        for c in 0..5 {
            sum[c] += row[c];
        }
    }
    let inv = 1.0 / (n as f64);
    let air = sum[0] * inv;
    let wind = sum[1] * inv;
    let cloud = sum[2] * inv;
    let se = sum[3] * inv;
    let nw = sum[4] * inv;
    [
        air - w[t][0],
        pza_curve.eval(air),
        wind,
        cloud,
        se,
        nw,
        wind * (24.0 - air),
        se * (24.0 - air),
    ]
}

/// Build the 55 horizon-independent thermal features at index `t` (shared across 1h, 3h, 6h).
pub fn matrices_base55(z: &ThermalGrid, w: &[[f64; 5]], t: usize) -> [f64; 55] {
    let n = z.len();
    if t >= n || !z.is_well_formed(n) || t >= w.len() {
        return [f64::NAN; 55];
    }
    let r = z.r[t];
    let b = z.b[t];
    let u = z.u[t];
    let a = z.air[t];
    let s = z.status[t];
    let bt = z.water[t];
    let cs = z.cs[t];
    let pza = z.pza[t];
    let dose = z.dose[t];
    let err = r - u;

    let mut out = [0.0; 55];
    let mut k = 0usize;
    let mut push = |v: f64| {
        out[k] = v;
        k += 1;
    };

    push(err);
    push(b - r);
    push(u);
    push(a);
    push(pza);
    push(s);
    push(s * err);
    push(nan_max(err - RELAY_BAND, 0.0));
    push(nan_max(-err - RELAY_BAND, 0.0));
    push(s * (pza - r));
    push(bt - r);
    push(cs - pza);
    push(cs - bt);
    push(z.call[t]);
    push(z.lit[t]);
    push(z.dhw[t]);
    push(dose);
    push((bt - lag_at(&z.water, t, 1)) * 6.0);
    push(bt - lag_at(&z.water, t, 6));

    for n in [2usize, 6, 18, 36, 72] {
        push(r - lag_at(&z.r, t, n));
        push(b - lag_at(&z.b, t, n));
        push(mean_at(&z.duty, t, n));
        push(mean_at(&z.dose, t, n));
    }

    push(mean_at(&z.duty, t, 3));
    push(mean_at(&z.call, t, 6));
    push(mean_at(&z.dhw, t, 6));
    push(a - lag_at(&z.air, t, 6));
    push(a - lag_at(&z.air, t, 36));
    push(u - lag_at(&z.u, t, 6));
    push(u - lag_at(&z.u, t, 24));

    for tau in [1.0, 4.0, 12.0] {
        push(store_at(&z.dose, t, tau));
        push(store_col_at(w, 3, t, tau));
        push(store_col_at(w, 4, t, tau));
    }
    debug_assert_eq!(k, 55);
    out
}

/// Append the 8 horizon-specific weather features to `base55`.
#[inline]
pub fn matrices_with_horizon(
    base55: &[f64; 55],
    w: &[[f64; 5]],
    t: usize,
    h: usize,
    pza_curve: &PzaCurve,
) -> [f64; 63] {
    let mut out = [0.0; 63];
    out[..55].copy_from_slice(base55);
    out[55..63].copy_from_slice(&weather_features_at(w, t, h.saturating_mul(6), pza_curve));
    out
}

/// Build the 63-feature vector at index `t` for horizon `h` (1, 3, or 6 hours).
pub fn matrices_at(
    z: &ThermalGrid,
    w: &[[f64; 5]],
    t: usize,
    h: usize,
    pza_curve: &PzaCurve,
) -> [f64; 63] {
    let base = matrices_base55(z, w, t);
    matrices_with_horizon(&base, w, t, h, pza_curve)
}

#[derive(Deserialize)]
struct LinearFitRaw {
    mu: Vec<f64>,
    scale: Vec<f64>,
    coef: Vec<f64>,
    bias: f64,
}

/// Standardized clipped linear ridge estimator with precomputed `inv_scale` (zero divisions at runtime).
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "LinearFitRaw")]
pub struct LinearFit {
    pub mu: Vec<f64>,
    pub inv_scale: Vec<f64>,
    pub coef: Vec<f64>,
    pub bias: f64,
}

impl TryFrom<LinearFitRaw> for LinearFit {
    type Error = String;
    fn try_from(raw: LinearFitRaw) -> std::result::Result<Self, Self::Error> {
        let n = raw.mu.len();
        if n == 0 || raw.scale.len() != n || raw.coef.len() != n {
            return Err("LinearFit dimension mismatch".into());
        }
        if !raw.bias.is_finite()
            || !raw.mu.iter().all(|v| v.is_finite())
            || !raw.coef.iter().all(|v| v.is_finite())
            || !raw.scale.iter().all(|v| v.is_finite() && *v != 0.0)
        {
            return Err("LinearFit contains non-finite values or zero scale".into());
        }
        let inv_scale: Vec<f64> = raw.scale.into_iter().map(|s| 1.0 / s).collect();
        if !inv_scale.iter().all(|v| v.is_finite()) {
            return Err("LinearFit scale underflow".into());
        }
        Ok(Self {
            mu: raw.mu,
            inv_scale,
            coef: raw.coef,
            bias: raw.bias,
        })
    }
}

impl LinearFit {
    /// Construct a validated `LinearFit` programmatically (e.g. for synthetic simulator plants).
    pub fn from_parts(
        mu: Vec<f64>,
        scale: Vec<f64>,
        coef: Vec<f64>,
        bias: f64,
    ) -> std::result::Result<Self, String> {
        Self::try_from(LinearFitRaw {
            mu,
            scale,
            coef,
            bias,
        })
    }

    #[inline]
    pub fn estimate(&self, x: &[f64]) -> f64 {
        if x.len() != self.mu.len()
            || self.inv_scale.len() != self.mu.len()
            || self.coef.len() != self.mu.len()
        {
            return f64::NAN;
        }
        let mut sum = self.bias;
        for i in 0..x.len() {
            let z = ((x[i] - self.mu[i]) * self.inv_scale[i]).clamp(-6.0, 6.0);
            sum += z * self.coef[i];
        }
        sum
    }
}

#[derive(Deserialize)]
struct MlpLayerRaw(Vec<Vec<f64>>, Vec<f64>);

/// Contiguous row-major dense MLP layer for cache locality and AVX2/FMA auto-vectorization.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "MlpLayerRaw")]
pub struct MlpLayer {
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl TryFrom<MlpLayerRaw> for MlpLayer {
    type Error = String;
    fn try_from(MlpLayerRaw(rows, bias): MlpLayerRaw) -> std::result::Result<Self, Self::Error> {
        let in_dim = rows.len();
        let out_dim = bias.len();
        if in_dim == 0 || out_dim == 0 {
            return Err("MlpLayer requires non-zero in_dim and out_dim".into());
        }
        if !bias.iter().all(|v| v.is_finite()) {
            return Err("MlpLayer contains non-finite bias".into());
        }
        let total = in_dim
            .checked_mul(out_dim)
            .ok_or_else(|| "MlpLayer dimension overflow".to_string())?;
        let mut weights = Vec::with_capacity(total);
        for row in rows {
            if row.len() != out_dim {
                return Err("MlpLayer weight rows must match bias length".into());
            }
            if !row.iter().all(|v| v.is_finite()) {
                return Err("MlpLayer contains non-finite weight".into());
            }
            weights.extend_from_slice(&row);
        }
        Ok(Self {
            weights,
            bias,
            in_dim,
            out_dim,
        })
    }
}

impl MlpLayer {
    /// Evaluate `dst[0..out_dim] = bias + src[0..in_dim] * weights`, applying `tanh` if `activate`.
    #[inline]
    pub fn eval_into(&self, src: &[f64], dst: &mut [f64], activate: bool) {
        let out_dim = self.out_dim;
        if self.in_dim == 0
            || out_dim == 0
            || src.len() < self.in_dim
            || dst.len() < out_dim
            || self.bias.len() != out_dim
            || self.weights.len() != self.in_dim.saturating_mul(out_dim)
        {
            for v in dst.iter_mut() {
                *v = f64::NAN;
            }
            return;
        }
        let out = &mut dst[..out_dim];
        out.copy_from_slice(&self.bias);
        for (i, &val) in src[..self.in_dim].iter().enumerate() {
            let row = &self.weights[i * out_dim..(i + 1) * out_dim];
            for o in 0..out_dim {
                out[o] += val * row[o];
            }
        }
        if activate {
            for v in out.iter_mut() {
                *v = v.tanh();
            }
        }
    }
}

#[derive(Deserialize)]
struct DirectHorizonFitRaw {
    mu: Vec<f64>,
    scale: Vec<f64>,
    nets: Vec<Vec<MlpLayer>>,
    adjust: LinearFit,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "DirectHorizonFitRaw")]
pub struct DirectHorizonFit {
    pub mu: Vec<f64>,
    pub inv_scale: Vec<f64>,
    pub nets: Vec<Vec<MlpLayer>>,
    pub adjust: LinearFit,
}

impl TryFrom<DirectHorizonFitRaw> for DirectHorizonFit {
    type Error = String;
    fn try_from(raw: DirectHorizonFitRaw) -> std::result::Result<Self, Self::Error> {
        if raw.mu.len() != 63
            || raw.scale.len() != 63
            || raw.adjust.mu.len() != 63
            || raw.nets.is_empty()
        {
            return Err("DirectHorizonFit invalid dimensions or empty nets".into());
        }
        if !raw.mu.iter().all(|v| v.is_finite())
            || !raw.scale.iter().all(|v| v.is_finite() && *v != 0.0)
        {
            return Err("DirectHorizonFit non-finite mu/scale or zero scale".into());
        }
        let inv_scale: Vec<f64> = raw.scale.into_iter().map(|s| 1.0 / s).collect();
        if !inv_scale.iter().all(|v| v.is_finite()) {
            return Err("DirectHorizonFit scale underflow".into());
        }
        for net in &raw.nets {
            if net.is_empty() {
                return Err("DirectHorizonFit contains empty net".into());
            }
            let mut expected_in = 63usize;
            for layer in net {
                if layer.in_dim == 0
                    || layer.out_dim == 0
                    || layer.in_dim > 64
                    || layer.out_dim > 64
                    || layer.in_dim != expected_in
                {
                    return Err("DirectHorizonFit invalid or unchained MLP layer".into());
                }
                expected_in = layer.out_dim;
            }
            if expected_in < 2 {
                return Err("DirectHorizonFit final layer out_dim must be >= 2".into());
            }
        }
        Ok(Self {
            mu: raw.mu,
            inv_scale,
            nets: raw.nets,
            adjust: raw.adjust,
        })
    }
}

/// Zero-allocation direct thermal ensemble: returns `(temp, duty)`.
pub fn direct_forecast(fit: &DirectHorizonFit, x: &[f64; 63], legacy: f64) -> (f64, f64) {
    if fit.nets.is_empty() || fit.mu.len() != 63 || fit.inv_scale.len() != 63 {
        return (f64::NAN, f64::NAN);
    }
    let mut norm = [0.0; 64];
    for i in 0..63 {
        norm[i] = ((x[i] - fit.mu[i]) * fit.inv_scale[i]).clamp(-4.0, 4.0);
    }
    let mut duty_sum = 0.0;
    let mut buf_a = [0.0; 64];
    let mut buf_b = [0.0; 64];
    for net in &fit.nets {
        if net.is_empty() {
            return (f64::NAN, f64::NAN);
        }
        buf_a[..63].copy_from_slice(&norm[..63]);
        let last_idx = net.len() - 1;
        for (li, layer) in net.iter().enumerate() {
            layer.eval_into(&buf_a, &mut buf_b, li < last_idx);
            std::mem::swap(&mut buf_a, &mut buf_b);
        }
        duty_sum += buf_a[1];
    }
    let duty = (duty_sum / (fit.nets.len() as f64)).clamp(0.0, 1.0);
    let temp = legacy + 0.5 * fit.adjust.estimate(x);
    (temp, duty)
}
