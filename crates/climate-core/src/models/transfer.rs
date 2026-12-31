//! Neural-net transfer & schedule transition scenarios (`transition_v1`, `transfer_v1`)
//! and headless air-setpoint replay planner.
use crate::config::{ClimateError, Result};
use crate::models::climate::EstimateOutput;
use crate::models::heat::{exp_decay_4, MlpLayer};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct NetEnsembleRaw {
    nets: Vec<Vec<MlpLayer>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "NetEnsembleRaw")]
pub struct NetEnsemble {
    pub nets: Vec<Vec<MlpLayer>>,
}

impl TryFrom<NetEnsembleRaw> for NetEnsemble {
    type Error = String;
    fn try_from(raw: NetEnsembleRaw) -> std::result::Result<Self, Self::Error> {
        if raw.nets.is_empty() {
            return Err("NetEnsemble requires at least one net".into());
        }
        let expected_in0 = raw.nets[0]
            .first()
            .ok_or_else(|| "NetEnsemble contains empty net".to_string())?
            .in_dim;
        for net in &raw.nets {
            if net.is_empty() {
                return Err("NetEnsemble contains empty net".into());
            }
            let mut expected_in = expected_in0;
            for layer in net {
                if layer.in_dim == 0
                    || layer.out_dim == 0
                    || layer.in_dim > 64
                    || layer.out_dim > 64
                    || layer.in_dim != expected_in
                {
                    return Err("NetEnsemble invalid or unchained MLP layer".into());
                }
                expected_in = layer.out_dim;
            }
            if expected_in < 1 {
                return Err("NetEnsemble final layer out_dim must be >= 1".into());
            }
        }
        Ok(Self { nets: raw.nets })
    }
}

impl NetEnsemble {
    /// Expected input feature count of the ensemble's first MLP layer.
    pub fn in_dim(&self) -> usize {
        self.nets
            .first()
            .and_then(|n| n.first())
            .map(|l| l.in_dim)
            .unwrap_or(0)
    }

    /// Zero-allocation mean output of the MLP ensemble on feature vector `x`.
    pub fn residual(&self, x: &[f64]) -> f64 {
        let xlen = x.len();
        if self.nets.is_empty() || xlen == 0 || xlen > 64 {
            return f64::NAN;
        }
        let mut sum = 0.0;
        let mut a = [0.0; 64];
        let mut b = [0.0; 64];
        for net in &self.nets {
            let Some(first) = net.first() else {
                return f64::NAN;
            };
            if first.in_dim != xlen {
                return f64::NAN;
            }
            a[..xlen].copy_from_slice(x);
            let last_idx = net.len() - 1;
            for (li, layer) in net.iter().enumerate() {
                layer.eval_into(&a, &mut b, li < last_idx);
                std::mem::swap(&mut a, &mut b);
            }
            sum += a[0];
        }
        sum / (self.nets.len() as f64)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct NetHorizons {
    #[serde(rename = "1")]
    pub h1: NetEnsemble,
    #[serde(rename = "3")]
    pub h3: NetEnsemble,
    #[serde(rename = "6")]
    pub h6: NetEnsemble,
}

impl NetHorizons {
    pub fn try_horizon(&self, h: usize) -> Option<&NetEnsemble> {
        match h {
            1 => Some(&self.h1),
            3 => Some(&self.h3),
            6 => Some(&self.h6),
            _ => None,
        }
    }
}

/// 23-feature thermal_transfer input at index `t`.
pub fn transfer_features(data: &[[f64; 4]], weather: &[[f64; 5]], t: usize, h: usize) -> [f64; 23] {
    if h == 0
        || t < 11
        || t >= data.len()
        || t.checked_add(h).is_none_or(|end| end >= weather.len())
    {
        return [f64::NAN; 23];
    }
    let r = |i: usize| data[i][0];
    let air = |i: usize| data[i][1];
    let b = |i: usize| data[i][3];

    let mut r_past = 0.0;
    let mut b_past = 0.0;
    let mut se_load = 0.0;
    let mut nw_load = 0.0;
    let d4 = exp_decay_4();
    for k in 0..12 {
        r_past += r(t - k);
        b_past += b(t - k);
        let w = d4[k];
        se_load += weather[t - k][3] * w;
        nw_load += weather[t - k][4] * w;
    }

    let mut out = [0.0; 23];
    let mut idx = 0usize;
    let mut push = |v: f64| {
        out[idx] = v.clamp(-4.0, 4.0);
        idx += 1;
    };

    push((r(t) - 24.0) / 0.7);
    push((b(t) - r(t) - 2.5) / 3.0);
    push((r_past / 12.0 - 24.0) / 0.6);
    push((b_past / 12.0 - 26.0) / 3.0);

    let diff_w = [0.45, 0.25, 0.15, 0.08, 0.05, 0.02];
    for &(col, scale) in &[(0usize, 0.25), (3usize, 0.95)] {
        for &lag in &[1usize, 2, 4, 8] {
            push((data[t][col] - data[t - lag][col]) / (scale * (lag as f64).sqrt()));
        }
        let mut d = 0.0;
        for k in 0..6 {
            d += (data[t - k][col] - data[t - k - 1][col]) * diff_w[k];
        }
        push(d / scale);
    }

    let mut f_temp = 0.0;
    let mut f_wind = 0.0;
    let mut f_cloud = 0.0;
    let mut f_se = 0.0;
    let mut f_nw = 0.0;
    for step in 1..=h {
        let row = weather[t + step];
        f_temp += row[0];
        f_wind += row[1];
        f_cloud += row[2];
        f_se += row[3];
        f_nw += row[4];
    }
    let hf = h as f64;
    push((air(t) + 5.0) / 15.0);
    push((air(t) - air(t - 6)) / 6.0);
    push((f_temp / hf - weather[t][0]) / 5.0);
    push((f_wind / hf - 10.0) / 10.0);
    push((f_cloud / hf - 70.0) / 50.0);
    push(se_load / 1350.0);
    push(nw_load / 1350.0);
    push((f_se / hf) / 300.0);
    push((f_nw / hf) / 150.0);
    debug_assert_eq!(idx, 23);
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferRow {
    pub net: f64,
    pub blend: f64,
    pub extreme: bool,
    pub guarded: f64,
}

/// Transfer shadow forecast.
pub fn transfer_shadow(
    fits: &NetHorizons,
    data: &[[f64; 4]],
    weather: &[[f64; 5]],
    short: &BTreeMap<String, f64>,
) -> Result<BTreeMap<String, TransferRow>> {
    if data.len() < 13 {
        return Err(ClimateError::Validation("Insufficient history".into()));
    }
    if data.iter().any(|r| {
        let d = (r[2] - 24.0).abs();
        d.is_nan() || d > 0.05
    }) {
        return Ok(BTreeMap::new());
    }
    let t = data.len() - 1;
    if weather.len() <= t + 6 {
        return Err(ClimateError::Validation("Insufficient weather".into()));
    }
    let mut out = BTreeMap::new();
    for h in [1usize, 3, 6] {
        let key = h.to_string();
        let Some(&sh) = short.get(&key) else {
            continue;
        };
        let x = transfer_features(data, weather, t, h);
        let ref_v = 24.0 + (data[t][0] - 24.0) * (-(h as f64) / 4.0).exp();
        let fit = fits
            .try_horizon(h)
            .ok_or_else(|| ClimateError::Validation("Invalid horizon".into()))?;
        let p = ref_v + fit.residual(&x);
        if !p.is_finite() || !(10.0..=45.0).contains(&p) {
            return Err(ClimateError::Validation(
                "Invalid bedroom prediction".into(),
            ));
        }
        let blend = 0.5 * (sh + p);
        let recent = &weather[t - 6..=t + h];
        let extreme = recent.iter().any(|r| r[3] >= 200.0 || r[0] <= -25.0);
        out.insert(
            key,
            TransferRow {
                net: p,
                blend,
                extreme,
                guarded: if extreme { sh } else { blend },
            },
        );
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionRow {
    pub hold: f64,
    pub profile: Option<f64>,
}

/// Compute schedule transition scenarios for 1h, 3h, 6h.
pub fn transition_scenarios(
    fits: &NetHorizons,
    data: &[[f64; 4]],
    weather: &[[f64; 5]],
    clock_hour: usize,
    profile: &[f64; 24],
    stepped: bool,
) -> Result<BTreeMap<String, TransitionRow>> {
    if data.len() < 13 {
        return Err(ClimateError::Validation("Insufficient history".into()));
    }
    let lower = if stepped { 22.0 } else { 22.5 };
    if data
        .iter()
        .any(|r| !r.iter().all(|v| v.is_finite()) || r[2] < lower || r[2] > 25.0)
    {
        return Ok(BTreeMap::new());
    }
    let t = data.len() - 1;
    if weather.len() <= t + 6 {
        return Err(ClimateError::Validation("Insufficient weather".into()));
    }
    let mut result = BTreeMap::new();
    let a = (-0.25f64).exp();

    for h in [1usize, 3, 6] {
        let base_x = transfer_features(data, weather, t, h);
        let mut r_u_sum = 0.0;
        let mut b_u_sum = 0.0;
        for k in 0..12 {
            r_u_sum += data[t - k][0] - data[t - k][2];
            b_u_sum += data[t - k][3] - data[t - k][2];
        }
        let fit = fits
            .try_horizon(h)
            .ok_or_else(|| ClimateError::Validation("Invalid horizon".into()))?;
        let eval_plan = |plan: &[f64]| -> Result<f64> {
            let mut x = [0.0; 31];
            x[0..23].copy_from_slice(&base_x);
            x[0] = (data[t][0] - data[t][2]) / 0.7;
            x[2] = (r_u_sum / 12.0) / 0.6;
            x[3] = (b_u_sum / 12.0 - 2.0) / 3.0;

            let u_t = data[t][2];
            x[23] = u_t - data[t - 1][2];
            x[24] = u_t - data[t - 3][2];
            x[25] = u_t - data[t - 6][2];
            x[26] = u_t - data[t - 12][2];
            let dif_mean = plan.iter().map(|&g| g - u_t).sum::<f64>() / (h as f64);
            x[27] = plan[0] - u_t;
            x[28] = dif_mean;
            x[29] = plan[h - 1] - u_t;
            x[30] = (data[t][0] - data[t - 1][0]) - (data[t - 1][0] - data[t - 2][0]);
            for v in &mut x {
                *v = v.clamp(-4.0, 4.0);
            }

            let mut plan_term = 0.0;
            for i in 0..h {
                plan_term += plan[i] * a.powi((h - 1 - i) as i32);
            }
            let base = data[t][0] * a.powi(h as i32) + (1.0 - a) * plan_term;
            let pred = base + fit.residual(&x);
            if !pred.is_finite() || !(10.0..=45.0).contains(&pred) {
                return Err(ClimateError::Validation("Invalid scenario".into()));
            }
            Ok(pred)
        };

        let hold_plan: Vec<f64> = vec![data[t][2]; h];
        let goals: Vec<f64> = (0..h).map(|i| profile[(clock_hour + i) % 24]).collect();
        let hold_pred = eval_plan(&hold_plan)?;
        let prof_pred = if goals.iter().all(|&g| (lower..=25.0).contains(&g)) {
            Some(eval_plan(&goals)?)
        } else {
            None
        };
        result.insert(
            h.to_string(),
            TransitionRow {
                hold: hold_pred,
                profile: prof_pred,
            },
        );
    }
    Ok(result)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannerShadow {
    pub profile: [f64; 24],
    pub simulated_setting: Option<f64>,
    pub by_initial_heat: [Option<f64>; 2],
}

/// Headless 9-hour hypothetical air-target planner.
pub fn planner_shadow(
    est: &EstimateOutput,
    clock_hour: usize,
    profile: &[f64; 24],
) -> PlannerShadow {
    if est.weights.len() != 14 || est.outlook.len() > 9 {
        return PlannerShadow {
            profile: *profile,
            simulated_setting: None,
            by_initial_heat: [None, None],
        };
    }
    let goals: [f64; 10] = std::array::from_fn(|i| profile[(clock_hour + i) % 24]);
    let choices = |offset: usize| -> Vec<f64> {
        let mut out = Vec::new();
        for &g in &goals[offset..offset + 3] {
            for d in [0.0, -0.5, 0.5] {
                let v = (g + d).clamp(22.0, 25.0);
                if !out.contains(&v) {
                    out.push(v);
                }
            }
        }
        out
    };
    let c0 = choices(0);
    let c3 = choices(3);
    let [lo, hi] = est.thresholds;

    let run = |initial: i32| -> Option<f64> {
        let mut best = f64::INFINITY;
        let mut chosen: Option<f64> = None;
        for &first in &c0 {
            for &second in &c3 {
                let mut r = est.current[0];
                let prev_setting = est.current[2];
                let mut b = est.current[3];
                let mut prev = est.prev[0];
                let mut pb = est.prev[3];
                let mut heat = initial;
                let mut cost =
                    0.045 * ((first - prev_setting).powi(2) + (second - first).powi(2));
                for (j, w) in est.outlook.iter().enumerate() {
                    let target = if j < 3 {
                        first
                    } else if j < 6 {
                        second
                    } else {
                        goals[j]
                    };
                    let equiv = r - (target - 24.0);
                    let call = if equiv < lo {
                        1
                    } else if equiv > hi {
                        0
                    } else {
                        heat
                    };
                    cost += 0.018 * (target - goals[j]).powi(2)
                        + if call != heat { 0.04 } else { 0.0 };
                    let [wind, cloud, se, nw, stored] = w.weather;
                    let diff = w.forecast - r;
                    let cf = call as f64;
                    let x = [
                        1.0,
                        r,
                        r - prev,
                        b - r,
                        b - pb,
                        diff,
                        cf,
                        cf * (b - r),
                        cf * diff,
                        wind * diff,
                        cloud,
                        se,
                        nw,
                        stored,
                    ];
                    prev = r;
                    pb = b;
                    heat = call;
                    for (val, &[dr, db]) in x.iter().zip(est.weights.iter()) {
                        r += val * dr;
                        b += val * db;
                    }
                    cost += (r - goals[j + 1]).powi(2) * if j < 6 { 1.0 } else { 0.5 };
                }
                if cost < best {
                    best = cost;
                    chosen = Some(first);
                }
            }
        }
        chosen
    };

    let a = run(0);
    let b = run(1);
    PlannerShadow {
        profile: *profile,
        simulated_setting: if a.is_some() && a == b { a } else { None },
        by_initial_heat: [a, b],
    }
}
