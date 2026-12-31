//! Hourly climate forecast (`climate.json`), 6h phase model (`phase-6h.json`),
//! replay outlook (`replay.json`), and 10-minute short forecast (`short.json`).
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::OnceLock;

pub const CLIMATE_HORIZONS: [usize; 4] = [3, 6, 12, 24];

struct ClimateKernels {
    exp_step_6: [f64; 25],
    k_se: [f64; 48],
    k_nw: [f64; 48],
    w_slow_12: [f64; 12],
    w_fast_12: [f64; 12],
    exp_4_rev: [f64; 12],
}

#[inline]
fn kernels() -> &'static ClimateKernels {
    static K: OnceLock<ClimateKernels> = OnceLock::new();
    K.get_or_init(|| {
        let exp_step_6 = std::array::from_fn(|s| (-(s as f64) / 6.0).exp());
        let k_se = std::array::from_fn(|age| {
            let a = age as f64;
            (1.0 - (-(a + 0.5) / 2.0).exp()) * (-a / 5.0).exp()
        });
        let k_nw = std::array::from_fn(|age| (-(age as f64) / 3.0).exp());
        let mut w_slow = [0.0; 12];
        let mut w_fast = [0.0; 12];
        let mut exp_4_rev = [0.0; 12];
        let mut ss = 0.0;
        let mut sf = 0.0;
        for k in 0..12 {
            let age = (11 - k) as f64;
            let s = (-age / 4.0).exp();
            let f = (-age / 1.5).exp();
            exp_4_rev[k] = s;
            w_slow[k] = s;
            w_fast[k] = f;
            ss += s;
            sf += f;
        }
        for k in 0..12 {
            w_slow[k] /= ss;
            w_fast[k] /= sf;
        }
        ClimateKernels {
            exp_step_6,
            k_se,
            k_nw,
            w_slow_12: w_slow,
            w_fast_12: w_fast,
            exp_4_rev,
        }
    })
}

#[derive(Deserialize)]
struct RidgeFitRaw {
    bias: f64,
    coef: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "RidgeFitRaw")]
pub struct RidgeFit {
    pub bias: f64,
    pub coef: Vec<f64>,
}

impl TryFrom<RidgeFitRaw> for RidgeFit {
    type Error = String;
    fn try_from(raw: RidgeFitRaw) -> std::result::Result<Self, Self::Error> {
        if raw.coef.is_empty()
            || !raw.bias.is_finite()
            || !raw.coef.iter().all(|v| v.is_finite())
        {
            return Err("RidgeFit requires non-empty finite bias and coef".into());
        }
        Ok(Self {
            bias: raw.bias,
            coef: raw.coef,
        })
    }
}

impl RidgeFit {
    #[inline]
    pub fn predict(&self, x: &[f64], room: f64) -> f64 {
        if x.len() != self.coef.len() {
            return f64::NAN;
        }
        let mut s = room + self.bias;
        for i in 0..x.len() {
            s += x[i] * self.coef[i];
        }
        s
    }
}

#[derive(Deserialize)]
struct ClimateBundleRaw {
    models: BTreeMap<String, RidgeFit>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "ClimateBundleRaw")]
pub struct ClimateBundle {
    pub models: BTreeMap<String, RidgeFit>,
}

impl TryFrom<ClimateBundleRaw> for ClimateBundle {
    type Error = String;
    fn try_from(raw: ClimateBundleRaw) -> std::result::Result<Self, Self::Error> {
        for h in CLIMATE_HORIZONS {
            let key = h.to_string();
            let fit = raw
                .models
                .get(&key)
                .ok_or_else(|| format!("ClimateBundle missing horizon {key}"))?;
            if fit.coef.len() != 28 {
                return Err(format!("ClimateBundle horizon {key} coef must have length 28"));
            }
        }
        Ok(Self { models: raw.models })
    }
}

#[derive(Deserialize)]
struct Phase6BundleRaw {
    fit: RidgeFit,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "Phase6BundleRaw")]
pub struct Phase6Bundle {
    pub fit: RidgeFit,
}

impl TryFrom<Phase6BundleRaw> for Phase6Bundle {
    type Error = String;
    fn try_from(raw: Phase6BundleRaw) -> std::result::Result<Self, Self::Error> {
        if raw.fit.coef.len() != 40 {
            return Err("Phase6Bundle fit coef must have length 40".into());
        }
        Ok(Self { fit: raw.fit })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReplayError {
    pub mean: f64,
}

#[derive(Deserialize)]
struct ReplayBundleRaw {
    weights: Vec<[f64; 2]>,
    thresholds: [f64; 2],
    errors: BTreeMap<String, ReplayError>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "ReplayBundleRaw")]
pub struct ReplayBundle {
    pub weights: Vec<[f64; 2]>,
    pub thresholds: [f64; 2],
    pub errors: BTreeMap<String, ReplayError>,
}

impl TryFrom<ReplayBundleRaw> for ReplayBundle {
    type Error = String;
    fn try_from(raw: ReplayBundleRaw) -> std::result::Result<Self, Self::Error> {
        if raw.weights.len() != 14
            || !raw
                .weights
                .iter()
                .all(|pair| pair[0].is_finite() && pair[1].is_finite())
            || !raw.thresholds.iter().all(|v| v.is_finite())
            || !raw.errors.values().all(|e| e.mean.is_finite())
        {
            return Err(
                "ReplayBundle requires 14 finite weight pairs and finite thresholds/errors".into(),
            );
        }
        Ok(Self {
            weights: raw.weights,
            thresholds: raw.thresholds,
            errors: raw.errors,
        })
    }
}

#[derive(Deserialize)]
struct ShortBundleRaw {
    #[serde(rename = "1")]
    h1: RidgeFit,
    #[serde(rename = "3")]
    h3: RidgeFit,
    #[serde(rename = "6")]
    h6: RidgeFit,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "ShortBundleRaw")]
pub struct ShortBundle {
    #[serde(rename = "1")]
    pub h1: RidgeFit,
    #[serde(rename = "3")]
    pub h3: RidgeFit,
    #[serde(rename = "6")]
    pub h6: RidgeFit,
}

impl TryFrom<ShortBundleRaw> for ShortBundle {
    type Error = String;
    fn try_from(raw: ShortBundleRaw) -> std::result::Result<Self, Self::Error> {
        if raw.h1.coef.len() != 21 || raw.h3.coef.len() != 21 || raw.h6.coef.len() != 21 {
            return Err("ShortBundle fits must have coef length 21".into());
        }
        Ok(Self {
            h1: raw.h1,
            h3: raw.h3,
            h6: raw.h6,
        })
    }
}

/// Build the 28-feature lagged climate vector at `t = 24`.
pub fn climate_design_lagged(
    hours: &[f64; 25],
    data: &[[f64; 4]; 25],
    weather: &[[f64; 5]],
    h: usize,
) -> [f64; 28] {
    if !(1..=24).contains(&h) || weather.len() <= 24 + h {
        return [f64::NAN; 28];
    }
    let t = 24usize;
    let room = |i: usize| data[i][0];
    let outside = |i: usize| data[i][1];
    let boiler = |i: usize| data[i][3];

    let angle = hours[t] * (2.0 * PI / 24.0);
    let mut past_out_sum = 0.0;
    let mut past_b6_sum = 0.0;
    for k in 1..=24 {
        past_out_sum += outside(t - k);
        if k <= 6 {
            past_b6_sum += boiler(t - k);
        }
    }
    let base13 = [
        room(t),
        room(t) - room(t - 2),
        room(t) - room(t - 6),
        room(t) - room(t - 12),
        room(t) - room(t - 24),
        outside(t) - outside(t - 6),
        past_out_sum / 24.0,
        angle.sin(),
        angle.cos(),
        (2.0 * angle).sin(),
        (2.0 * angle).cos(),
        boiler(t) - room(t),
        past_b6_sum / 6.0 - room(t),
    ];

    let speed = boiler(t) - boiler(t - 2);
    let sensor9 = [
        room(t) - room(t - 1),
        boiler(t) - boiler(t - 1),
        speed,
        boiler(t) - boiler(t - 6),
        speed.max(0.0),
        outside(t) - outside(t - 2),
        outside(t) - outside(t - 12),
        outside(t) - outside(t - 24),
        outside(t),
    ];

    let ker = kernels();
    let mut air_sum = 0.0;
    let mut air_first = 0.0;
    let mut air_last = 0.0;
    let mut loss_diff_sum = 0.0;
    let mut cloud_sum = 0.0;
    let base_loss = (room(t) - outside(t)) * weather[t][1];
    let air_bias = outside(t) - weather[t][0];
    for step in 1..=h {
        let f_idx = t + step;
        let air = weather[f_idx][0] + air_bias * ker.exp_step_6[step];
        if step == 1 {
            air_first = air;
        }
        if step == h {
            air_last = air;
        }
        air_sum += air;
        let loss = (room(t) - air) * weather[f_idx][1];
        loss_diff_sum += loss - base_loss;
        cloud_sum += weather[f_idx][2];
    }

    let wlen = 24 + h;
    let mut se_load = 0.0;
    let mut nw_load = 0.0;
    for pos in 0..wlen {
        let idx = t + pos - 23;
        let age = wlen - 1 - pos;
        se_load += weather[idx][3] * ker.k_se[age];
        nw_load += weather[idx][4] * ker.k_nw[age];
    }

    let hf = h as f64;
    let weather6 = [
        air_sum / hf - outside(t),
        air_last - air_first,
        loss_diff_sum / hf,
        cloud_sum / hf - weather[t][2],
        se_load,
        nw_load,
    ];

    let mut out = [0.0; 28];
    out[0..13].copy_from_slice(&base13);
    out[13..22].copy_from_slice(&sensor9);
    out[22..28].copy_from_slice(&weather6);
    out
}

fn phase6_from_base(base: &[f64; 28], data: &[[f64; 4]; 25]) -> [f64; 40] {
    let ker = kernels();
    let t = 24usize;
    let mut trends = [0.0; 9];
    for (si, &col) in [0usize, 3, 1].iter().enumerate() {
        let mut slow = 0.0;
        let mut fast = 0.0;
        for k in 0..12 {
            let diff = data[t - 11 + k][col] - data[t - 12 + k][col];
            slow += diff * ker.w_slow_12[k];
            fast += diff * ker.w_fast_12[k];
        }
        trends[si * 3] = fast;
        trends[si * 3 + 1] = fast - slow;
        trends[si * 3 + 2] = fast.clamp(-0.3, 0.3);
    }

    let phase = [
        (trends[0] / 0.18).tanh(),
        (trends[3] / 0.6).tanh(),
        ((data[t][0] - 24.0) / 0.35).tanh(),
    ];

    let mut out = [0.0; 40];
    out[0..28].copy_from_slice(base);
    out[28..37].copy_from_slice(&trends);
    out[37..40].copy_from_slice(&phase);
    out
}

/// Build the 40-feature `phase` vector for 6h shadow.
pub fn phase6_features(hours: &[f64; 25], data: &[[f64; 4]; 25], weather: &[[f64; 5]]) -> [f64; 40] {
    let base = climate_design_lagged(hours, data, weather, 6);
    phase6_from_base(&base, data)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForecastPoint {
    pub h: usize,
    pub value: f64,
    pub error: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlookStep {
    pub forecast: f64,
    pub weather: [f64; 5],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EstimateOutput {
    pub forecast: Vec<ForecastPoint>,
    pub phase6: f64,
    pub prev: [f64; 4],
    pub current: [f64; 4],
    pub outlook: Vec<OutlookStep>,
    pub weights: Vec<[f64; 2]>,
    pub thresholds: [f64; 2],
}

/// Evaluate hourly climate forecast + phase6 + replay outlook.
pub fn estimate(
    hours: &[f64; 25],
    data: &[[f64; 4]; 25],
    meteo: &[[f64; 5]],
    climate: &ClimateBundle,
    phase6: &Phase6Bundle,
    replay: &ReplayBundle,
) -> std::result::Result<EstimateOutput, &'static str> {
    if !data.iter().all(|row| row.iter().all(|v| v.is_finite())) {
        return Err(crate::config::HISTORY_GAP_WARNING);
    }
    for row in data {
        if !(22.0..=25.0).contains(&row[2])
            || !(10.0..=45.0).contains(&row[0])
            || !(10.0..=45.0).contains(&row[3])
            || !(-65.0..=60.0).contains(&row[1])
        {
            return Err("Проверьте диапазоны и назначение каналов.");
        }
    }
    if meteo.len() < 49
        || !hours.iter().all(|v| v.is_finite())
        || !meteo[..49].iter().all(|row| row.iter().all(|v| v.is_finite()))
    {
        return Err("Проверьте погоду и файлы модели. Расчёт приостановлен.");
    }
    let mut forecast = Vec::with_capacity(4);
    let mut base_h6 = [0.0; 28];
    for h in CLIMATE_HORIZONS {
        let x = climate_design_lagged(hours, data, meteo, h);
        if h == 6 {
            base_h6 = x;
        }
        let key = h.to_string();
        let fit = climate.models.get(&key).ok_or("Missing climate horizon")?;
        let val = fit.predict(&x, data[24][0]);
        if !val.is_finite() {
            return Err("Проверьте погоду и файлы модели. Расчёт приостановлен.");
        }
        let err = replay.errors.get(&key).map(|e| e.mean).unwrap_or(0.0);
        forecast.push(ForecastPoint {
            h,
            value: val,
            error: err,
        });
    }
    let x6 = phase6_from_base(&base_h6, data);
    let shadow = phase6.fit.predict(&x6, data[24][0]);
    if !shadow.is_finite() {
        return Err("Проверьте погоду и файлы модели. Расчёт приостановлен.");
    }

    let exp4 = &kernels().exp_4_rev;
    let mut outlook = Vec::with_capacity(9);
    for i in 24..33 {
        let mut stored = 0.0;
        for k in 0..12 {
            stored += meteo[i - 11 + k][3] * exp4[k];
        }
        let next = meteo[i + 1];
        outlook.push(OutlookStep {
            forecast: next[0],
            weather: [next[1], next[2], next[3], next[4], stored],
        });
    }

    Ok(EstimateOutput {
        forecast,
        phase6: shadow,
        prev: data[23],
        current: data[24],
        outlook,
        weights: replay.weights.clone(),
        thresholds: replay.thresholds,
    })
}

/// 10-minute short forecast.
pub fn short_forecast(
    matrix: &[[f64; 4]],
    weather: &[[f64; 5]],
    fits: &ShortBundle,
) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    let len_v = 2 * matrix.len().saturating_sub(1) + 1;
    if matrix.is_empty() || len_v < 73 {
        return out;
    }
    let last = *matrix.last().unwrap();
    if !last[0].is_finite() || !last[3].is_finite() {
        return out;
    }
    let held_at = |col: usize, idx_5m: usize| -> (f64, f64) {
        let mut i = idx_5m;
        loop {
            if i.is_multiple_of(2) {
                let v = matrix[i / 2][col];
                if v.is_finite() {
                    let age = (idx_5m - i) as f64;
                    return if age <= 12.0 { (v, age) } else { (f64::NAN, age) };
                }
            }
            if i == 0 || idx_5m - i >= 12 {
                return (f64::NAN, (idx_5m - i) as f64);
            }
            i -= 1;
        }
    };

    let t = len_v - 1;
    let (r_t, age_t) = held_at(0, t);
    let (b_t, _) = held_at(3, t);
    let hour = t / 12;
    if hour < 6 || weather.len() <= hour + 6 {
        return out;
    }

    for (h, fit) in [(1usize, &fits.h1), (3, &fits.h3), (6, &fits.h6)] {
        let mut x = [0.0; 21];
        let mut k = 0;
        let mut push = |v: f64| {
            x[k] = v;
            k += 1;
        };
        push(r_t);
        push(b_t - r_t);
        push(age_t / 12.0);
        for &col in &[0usize, 3] {
            let cur = if col == 0 { r_t } else { b_t };
            for &delay in &[12usize, 36, 72] {
                push(cur - held_at(col, t - delay).0);
            }
        }
        for &col in &[0usize, 3] {
            let cur = if col == 0 { r_t } else { b_t };
            push(cur - held_at(col, t - 2).0);
            push(cur - held_at(col, t - 6).0);
        }
        let mut f_air = 0.0;
        let mut f_wind = 0.0;
        let mut f_cloud = 0.0;
        let mut f_se = 0.0;
        let mut f_nw = 0.0;
        for step in 1..=h {
            let row = weather[hour + step];
            f_air += row[0];
            f_wind += row[1];
            f_cloud += row[2];
            f_se += row[3];
            f_nw += row[4];
        }
        let mut p_se = 0.0;
        for step in 0..6 {
            p_se += weather[hour - step][3];
        }
        let hf = h as f64;
        push(weather[hour][0]);
        push(weather[hour][0] - weather[hour - 6][0]);
        push(f_air / hf - weather[hour][0]);
        push(f_wind / hf);
        push(f_cloud / hf);
        push(p_se / 6.0);
        push(f_se / hf);
        push(f_nw / hf);
        debug_assert_eq!(k, 21);

        if x.iter().all(|v| v.is_finite()) {
            let pred = fit.predict(&x, r_t);
            if pred.is_finite() {
                out.insert(h.to_string(), pred);
            }
        }
    }
    out
}
