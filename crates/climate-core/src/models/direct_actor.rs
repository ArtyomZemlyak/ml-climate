//! Causal heat-balance observer and RL v2/v3 water supply policy actor (`supply-v2` / `supply-v3`).
use crate::config::{goal_at, round_digits, PzaCurve};
use crate::models::heat::{np_clip, ThermalGrid};
use crate::models::heat_plan::state_at;
use crate::models::online_rl::{eval_actor_any, is_valid_v3_model, OnlinePlantRls};
use serde::{Deserialize, Serialize};

pub const FEATURES_V2: [&str; 19] = [
    "offset",
    "error",
    "rate",
    "fast",
    "slow",
    "cold",
    "wind",
    "sun",
    "on",
    "residual",
    "next_hour",
    "hours_1_3",
    "hours_3_5",
    "hours_5_6",
    "weather_trend",
    "se_forecast",
    "nw_forecast",
    "water_excess",
    "stored_gradient",
];

pub const LIMITS_V2: (f64, f64) = (30.0, 70.0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorModel {
    pub version: i64,
    pub features: Vec<String>,
    pub weights: Vec<Vec<f64>>,
    pub coef: Vec<f64>,
    #[serde(default)]
    pub limits: Option<Vec<f64>>,
    #[serde(default)]
    pub step: Option<i64>,
}

/// 8-feature day-ahead schedule & weather context at `stamp`.
#[inline]
pub fn context(
    stamp: i64,
    w_window: &[[f64; 5]],
    schedule: &[f64; 24],
    tz_offset_hours: i32,
) -> [f64; 8] {
    if w_window.len() < 25 {
        return [f64::NAN; 8];
    }
    let mut goals = [0.0; 36];
    for k in 0..36 {
        goals[k] = goal_at(schedule, tz_offset_hours, stamp + 600 * ((k + 1) as i64));
    }
    let avg = |a: usize, b: usize| -> f64 { goals[a..b].iter().sum::<f64>() / ((b - a) as f64) };
    let mut t_sum = 0.0;
    let mut se_sum = 0.0;
    let mut nw_sum = 0.0;
    for k in 1..=24 {
        t_sum += w_window[k][0];
        se_sum += w_window[k][3];
        nw_sum += w_window[k][4];
    }
    [
        goals[0],
        avg(0, 6),
        avg(6, 18),
        avg(18, 30),
        avg(30, 36),
        t_sum / 24.0 - w_window[0][0],
        se_sum / 24.0,
        nw_sum / 24.0,
    ]
}

#[inline]
pub fn round_1(x: f64) -> f64 {
    (x * 10.0).round_ties_even() / 10.0
}

/// One-step drift prediction for the causal residual observer.
#[inline]
pub fn observed_drift(r: f64, fast: f64, slow: f64, met: [f64; 5], c: &[f64; 7]) -> f64 {
    let [air, wind, _, se, nw] = met;
    (c[0]
        + (air - round_1(r)) / 30.0 * (c[1] + c[2] * wind / 12.0)
        + (c[3] * fast + c[4] * slow) / 24.0
        + c[5] * se / 300.0
        + c[6] * nw / 150.0)
        / 6.0
}

/// Update causal unmodelled-drift observer.
#[inline]
pub fn observer_update(
    observer: f64,
    before_r: f64,
    before_fast: f64,
    before_slow: f64,
    after_r: f64,
    met: [f64; 5],
    c: &[f64; 7],
) -> f64 {
    let innovation = round_1(after_r)
        - round_1(before_r)
        - observed_drift(before_r, before_fast, before_slow, met, c);
    (observer + (6.0 * innovation.clamp(-0.25, 0.25) - observer) / 21.0).clamp(-0.32, 0.32)
}

/// Evaluate trained RL v2 linear policy heads (19 features, 1 °C steps in `30..=70`, ±4 °C ramp).
/// Returns `(call: bool, cap: f64)` where `cap == 0.0` when `call == false`.
#[inline]
pub fn eval_policy(
    w_ask: &[f64],
    w_cap: &[f64],
    s: [f64; 5],
    lag_room: f64,
    met: [f64; 5],
    ctx: [f64; 8],
    obs: f64,
    prev_cs: f64,
    dwell: usize,
) -> (bool, f64) {
    let [r_raw, fast, slow, was, water] = s;
    let [a, wind, _, se, _] = met;
    let [goal, h1, h3, h5, h6, trend, sun, nw] = ctx;
    let r = round_1(r_raw);
    let feats19 = [
        1.0,
        r - goal,
        r - round_1(lag_room),
        (fast - 12.0) / 12.0,
        (slow - 12.0) / 12.0,
        (-a - 5.0) / 15.0,
        (wind - 10.0) * (24.0 - a) / 360.0,
        se / 300.0,
        was - 0.5,
        obs / 0.12,
        h1 - goal,
        h3 - goal,
        h5 - goal,
        h6 - goal,
        trend / 5.0,
        sun / 300.0,
        nw / 120.0,
        (water - r - 20.0) / 20.0,
        (fast - slow) / 12.0,
    ];
    let n = FEATURES_V2.len();
    if w_ask.len() != n || w_cap.len() != n {
        return (false, f64::NAN);
    }
    let mut ask = 0.0;
    let mut desired = 0.0;
    for i in 0..n {
        ask += w_ask[i] * feats19[i];
        desired += w_cap[i] * feats19[i];
    }
    let was_on = was > 0.5;
    let on = if dwell < 3 {
        if was_on && dwell <= 1 && ask < -0.85 {
            false
        } else {
            was_on
        }
    } else {
        ask >= 0.0
    };
    let mut cap = np_clip(desired, LIMITS_V2.0, LIMITS_V2.1).round_ties_even();
    let last = np_clip(prev_cs, LIMITS_V2.0, LIMITS_V2.1).round_ties_even();
    if was_on {
        cap = np_clip(cap, last - 4.0, last + 4.0);
    }
    (on, if on { cap } else { 0.0 })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ActorDecision {
    Blocked { blocked: String },
    Vote {
        at: i64,
        version: i64,
        heat: bool,
        supply: Option<f64>,
        observed: bool,
        observed_minutes: Option<i64>,
        residual: f64,
        water_sent: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rls_gain: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rls_bias: Option<f64>,
    },
}

/// Validate that `model` conforms strictly to the RL v2 schema (`version == 2`, 19 features, `[30, 70]`, `step == 1`).
pub fn is_valid_v2_model(model: &ActorModel) -> bool {
    model.version == 2
        && model.features.len() == FEATURES_V2.len()
        && model
            .features
            .iter()
            .zip(FEATURES_V2.iter())
            .all(|(a, b)| a == b)
        && model.limits.as_deref() == Some(&[LIMITS_V2.0, LIMITS_V2.1])
        && model.step == Some(1)
        && model.weights.len() == 2
        && model.weights[0].len() == FEATURES_V2.len()
        && model.weights[1].len() == FEATURES_V2.len()
        && model.coef.len() == 7
        && model.weights[0].iter().all(|v| v.is_finite())
        && model.weights[1].iter().all(|v| v.is_finite())
        && model.coef.iter().all(|v| v.is_finite())
}

/// Validate either RL v2 (19 features) or RMA Online-Adaptive RL v3 (24 features).
pub fn is_valid_actor_model(model: &ActorModel) -> bool {
    is_valid_v2_model(model) || is_valid_v3_model(model)
}

/// Full one-step water RL v2/v3 actor recommendation (backward-compatible entry point).
#[allow(clippy::too_many_arguments)]
pub fn recommend(
    z: &ThermalGrid,
    w: &[[f64; 5]],
    stamp: i64,
    model: &ActorModel,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    stamps: Option<&[i64]>,
    weather_ts: Option<&[i64]>,
) -> ActorDecision {
    recommend_with_rls(z, w, stamp, model, schedule, tz_offset_hours, stamps, weather_ts, None, None)
}

/// Full one-step water RL v2/v3 actor recommendation with optional live `OnlinePlantRls` and `PzaCurve`.
#[allow(clippy::too_many_arguments)]
pub fn recommend_with_rls(
    z: &ThermalGrid,
    w: &[[f64; 5]],
    stamp: i64,
    model: &ActorModel,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    stamps: Option<&[i64]>,
    weather_ts: Option<&[i64]>,
    rls: Option<&OnlinePlantRls>,
    pza_curve: Option<&PzaCurve>,
) -> ActorDecision {
    let blocked = |why: &str| ActorDecision::Blocked {
        blocked: why.to_string(),
    };
    let n = z.len();
    if !z.is_well_formed(n) {
        return blocked("telemetry");
    }
    if let (Some(st), Some(wt)) = (stamps, weather_ts)
        && (st.len() != n
            || wt.len() != w.len()
            || (0..n).any(|i| st[i] != stamp + 600 * ((i as i64) + 1 - (n as i64)))
            || (0..w.len()).any(|i| wt[i] != stamp + 600 * ((i as i64) + 1 - (n as i64))))
    {
        return blocked("alignment");
    }
    if n < 144 || w.len() < n + 24 || stamp % 600 != 0 {
        return blocked("time");
    }
    if !is_valid_actor_model(model) {
        let schema_bad = !(model.version == 2 || model.version == 3)
            || model.limits.as_deref() != Some(&[LIMITS_V2.0, LIMITS_V2.1])
            || model.step != Some(1);
        return blocked(if schema_bad { "schema" } else { "weights" });
    }
    let coef: [f64; 7] = model.coef.as_slice().try_into().unwrap();

    // Six hours of wash-in (37 states: n-37..n).
    let mut s = [[0.0; 5]; 37];
    for j in 0..37 {
        s[j] = state_at(z, n - 37 + j);
        if !s[j].iter().all(|v| v.is_finite()) {
            return blocked("telemetry");
        }
        if !(s[j][3] == 0.0 || s[j][3] == 1.0) || !(20.0 < s[j][0] && s[j][0] < 27.0) {
            return blocked("telemetry");
        }
        let dhw = z.dhw[n - 37 + j];
        if !dhw.is_finite() || !(0.0..=1.0).contains(&dhw) {
            return blocked("telemetry");
        }
        if j > 0 && (s[j][0] - s[j - 1][0]).abs() > 0.6 {
            return blocked("telemetry");
        }
    }
    if !w[n - 37..n + 24]
        .iter()
        .all(|row| row.iter().all(|v| v.is_finite()))
        || !(5.0 < s[36][4] && s[36][4] < 65.0)
        || !(21.0 < s[36][0] && s[36][0] < 25.5)
        || z.dhw[n - 2] != 0.0
        || z.dhw[n - 1] != 0.0
    {
        return blocked("telemetry");
    }
    if crate::models::online_rl::is_room_sensor_flatlined_at(z, w, n - 1, &coef) {
        return blocked("sensor_flatline");
    }

    let mut obs = 0.0;
    for j in 0..36 {
        if z.dhw[n - 37 + j] == 0.0 && z.dhw[n - 36 + j] == 0.0 {
            let idx = n - 36 + j;
            let mut met_i = w[idx];
            if z.air[idx].is_finite() {
                met_i[0] = z.air[idx];
            }
            obs = observer_update(
                obs,
                s[j][0],
                s[j][1],
                s[j][2],
                s[j + 1][0],
                met_i,
                &coef,
            );
        }
    }

    let was = s[36][3];
    let last_change = z.status.iter().rposition(|&v| v != was);
    let dwell = match last_change {
        Some(idx) => n - 1 - idx,
        None => 3 + (stamp.div_euclid(600).rem_euclid(3) as usize),
    };

    let mut last = 0.0;
    if was > 0.5 {
        let cs = z.cs[n - 1];
        if !cs.is_finite() || !(LIMITS_V2.0..=LIMITS_V2.1).contains(&cs) {
            return blocked("previous");
        }
        last = cs.clamp(LIMITS_V2.0, LIMITS_V2.1);
    }

    // Keep context() weather_trend on raw Open-Meteo grid while evaluating local met_now[0] & PZA
    // in the local outdoor-thermometer frame (matching fit_plant_coef_ridge & OnlinePlantRls).
    let ctx = context(stamp, &w[n - 1..n + 24], schedule, tz_offset_hours);
    let mut met_now = w[n - 1];
    if z.air[n - 1].is_finite() {
        met_now[0] = z.air[n - 1];
    }
    let gain_hat = rls.map(|r| r.safe_gain()).unwrap_or(1.0);
    let bias_hat = rls.map(|r| r.safe_bias()).unwrap_or(0.0);
    let pza_now = pza_curve
        .map(|pc| (pc.eval(met_now[0]) - 0.1).floor())
        .filter(|v| v.is_finite())
        .unwrap_or_else(|| {
            if z.pza[n - 1].is_finite() {
                (z.pza[n - 1] - 0.1).floor()
            } else {
                48.0
            }
        });
    let (call, cap) = eval_actor_any(
        model,
        s[36],
        s[30][0],
        met_now,
        ctx,
        obs,
        last,
        dwell,
        gain_hat,
        bias_hat,
        pza_now,
    );
    if !obs.is_finite()
        || !cap.is_finite()
        || (call && !(LIMITS_V2.0..=LIMITS_V2.1).contains(&cap))
    {
        return blocked("result");
    }

    ActorDecision::Vote {
        at: stamp,
        version: model.version,
        heat: call,
        supply: if call { Some(round_digits(cap, 2)) } else { None },
        observed: was > 0.5,
        observed_minutes: last_change.map(|_| (10 * dwell) as i64),
        residual: round_digits(obs, 4),
        water_sent: false,
        rls_gain: if model.version == 3 {
            Some(round_digits(gain_hat, 3))
        } else {
            None
        },
        rls_bias: if model.version == 3 {
            Some(round_digits(bias_hat, 3))
        } else {
            None
        },
    }
}
