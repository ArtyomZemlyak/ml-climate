//! Safe Online-Adaptive Reinforcement Learning (RL v3 — RMA + Orthogonal 1-Hour Integral RLS
//! + Condensing Gas Proxy + Pure-Rust Gated Offline-to-Online CEM Auto-Retrainer).
//!
//! Architecture:
//! 1. `OnlinePlantRls` runs live on every 10-minute telemetry step (persisted atomically to
//!    `online-rl-v1.json`) and identifies real-time house gain (`gain_hat`) and unmeasured
//!    heat-loss/solar bias (`bias_hat`) on non-overlapping 1-hour integral blocks (6× SNR over
//!    0.1 °C room sensor quantization), strictly skipping DHW, gaps, and sensor glitches.
//! 2. `eval_policy_v3` evaluates the 24-feature RMA (Rapid Motor Adaptation) linear policy
//!    combining the 19 v2 state/weather/schedule features with 5 online-adaptive & nonlinear
//!    features (`gain_inv_delta`, `rls_bias`, `pza_headroom`, `err_quad`, `preheat_deficit`)
//!    and scaling fast/slow thermal stores by live `gain_hat`.
//! 3. `retrain_policy_v3` executes full offline-to-online episodic CEM policy search + multi-
//!    scenario chronological & frost stress validation in 100% pure Rust (zero Python/GPU),
//!    enforcing strict physical sign barriers, zero frost overheating, bounded boiler cycling,
//!    and minimum holdout improvement before promoting any candidate.

use crate::config::{goal_at, read_json_opt, round_digits, save_json_atomic, ClimateError, PzaCurve, Result};
use crate::models::direct_actor::{context, eval_policy, observer_update, round_1, ActorModel, FEATURES_V2, LIMITS_V2};
use crate::models::heat::{nan_max, np_clip, ThermalGrid};
use crate::models::heat_plan::{relay, state_at, DECAY};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::Path;

pub const FEATURES_V3: [&str; 24] = [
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
    "gain_inv_delta",
    "rls_bias",
    "pza_headroom",
    "err_quad",
    "preheat_deficit",
];

pub const ONLINE_RL_STATE_FILE: &str = "online-rl-v1.json";
pub const RETRAIN_HISTORY_FILE: &str = "retrain-history.json";

const GAIN_MIN: f64 = 0.68;
const GAIN_MAX: f64 = 1.35;
const BIAS_MAX: f64 = 0.28;
const MAX_RING_24H: usize = 144;
pub const MAX_RLS_HISTORY: usize = 72;
pub const MAX_RETRAIN_HISTORY: usize = 12;

/// Condensing / flue-loss gas burn energy proxy for one 10-minute step.
/// Proportional to delivered water-to-room delta divided by boiler thermal efficiency
/// (penalizing high supply temperatures above 40 °C by ~1.4% per °C).
#[inline]
pub fn gas_energy_step(call: bool, flow_c: f64, room_c: f64) -> f64 {
    if !call || !flow_c.is_finite() || !room_c.is_finite() {
        return 0.0;
    }
    let dt = (flow_c - room_c).max(0.0);
    let eff_pen = 1.0 + 0.014 * (flow_c - 40.0).max(0.0);
    dt * eff_pen
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineRlStepMetric {
    pub stamp: i64,
    pub abs_err: f64,
    pub gas: f64,
    pub started: bool,
}

/// One clean 1-hour RLS adaptation milestone persisted for the live Learning UI chart.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineRlHistoryPoint {
    pub stamp: i64,
    pub gain_hat: f64,
    pub bias_hat: f64,
    pub h_1h: f64,
    pub innov: f64,
    pub kind: String,
    #[serde(default)]
    pub mae_24h: Option<f64>,
    #[serde(default)]
    pub gas_24h: f64,
}

/// Detect a genuinely frozen/stuck room temperature sensor at grid index `end_idx` using
/// physics-based net thermal drift: `r_max - r_min < 0.05 °C` across 18 contiguous non-DHW
/// 10-minute steps (3 h) DESPITE a large expected temperature move (`|sum(dr_heat + dr_base)| >= 0.75 °C`).
/// Normal steady-state winter modulating equilibrium has `dr_heat + dr_base ≈ 0` and never false-triggers.
pub fn is_room_sensor_flatlined_at(
    z: &ThermalGrid,
    w: &[[f64; 5]],
    end_idx: usize,
    coef: &[f64; 7],
) -> bool {
    let n = z.len();
    if end_idx < 18 || end_idx >= n || end_idx >= w.len() || !z.is_well_formed(n) {
        return false;
    }
    if !coef.iter().all(|v| v.is_finite()) {
        return false;
    }
    let start = end_idx - 17;
    let mut r_min = f64::INFINITY;
    let mut r_max = f64::NEG_INFINITY;
    for i in start..=end_idx {
        let r = z.r[i];
        if !r.is_finite() || z.dhw[i] != 0.0 {
            return false;
        }
        r_min = r_min.min(r);
        r_max = r_max.max(r);
    }
    if (r_max - r_min) >= 0.05 {
        return false;
    }
    let mut exp_delta = 0.0;
    for i in start..=end_idx {
        let before = state_at(z, i - 1);
        let (r_prev, fast_prev, slow_prev) =
            if before[0].is_finite() && before[1].is_finite() && before[2].is_finite() {
                (before[0], before[1], before[2])
            } else if z.r[i - 1].is_finite() && z.dose[i - 1].is_finite() {
                (z.r[i - 1], z.dose[i - 1], z.dose[i - 1])
            } else {
                return false;
            };
        let mut met_i = w[i];
        if z.air[i].is_finite() {
            met_i[0] = z.air[i];
        }
        if !met_i.iter().all(|v| v.is_finite()) {
            return false;
        }
        let [air_n, wind_n, _, se_n, nw_n] = met_i;
        let loss_n = (air_n - r_prev) / 30.0;
        let dr_base = (coef[0]
            + loss_n * (coef[1] + coef[2] * wind_n / 12.0)
            + coef[5] * se_n / 300.0
            + coef[6] * nw_n / 150.0)
            / 6.0;
        let dr_heat = (coef[3] * fast_prev + coef[4] * slow_prev) / 24.0 / 6.0;
        exp_delta += dr_base + dr_heat;
    }
    exp_delta.is_finite() && exp_delta.abs() >= 0.75
}

/// Persistent state of the live Orthogonal 1-Hour Integral RLS plant estimator and gas/comfort tracker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlinePlantRls {
    pub version: i64,
    pub last_stamp: i64,
    pub gain_hat: f64,
    pub p_gain: f64,
    pub bias_hat: f64,
    pub p_bias: f64,
    pub acc_steps: usize,
    pub acc_heat: f64,
    pub acc_base: f64,
    pub acc_real: f64,
    pub acc_dirty: bool,
    #[serde(default)]
    pub acc_call: usize,
    #[serde(default)]
    pub acc_solar_wm2: f64,
    pub hours_heating: u64,
    pub hours_idle: u64,
    pub skipped_dirty: u64,
    pub gas_index_total: f64,
    /// Fingerprint of the 7-element plant `coef` array `gain_hat`/`bias_hat` were identified against.
    /// When a promoted retrain changes `coef`, adaptation resets cleanly to nominal without
    /// stacking stale drift on top of newly fitted physics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coef_ref: Option<[f64; 7]>,
    #[serde(default)]
    pub ring_24h: VecDeque<OnlineRlStepMetric>,
    #[serde(default)]
    pub history: VecDeque<OnlineRlHistoryPoint>,
}

impl Default for OnlinePlantRls {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlinePlantRls {
    pub fn new() -> Self {
        Self {
            version: 1,
            last_stamp: 0,
            gain_hat: 1.0,
            p_gain: 0.04,
            bias_hat: 0.0,
            p_bias: 0.015,
            acc_steps: 0,
            acc_heat: 0.0,
            acc_base: 0.0,
            acc_real: 0.0,
            acc_dirty: false,
            acc_call: 0,
            acc_solar_wm2: 0.0,
            hours_heating: 0,
            hours_idle: 0,
            skipped_dirty: 0,
            gas_index_total: 0.0,
            coef_ref: None,
            ring_24h: VecDeque::with_capacity(MAX_RING_24H),
            history: VecDeque::with_capacity(MAX_RLS_HISTORY),
        }
    }

    /// Ensure online plant adaptation is bound to the active 7-element `coef` vector.
    /// If a promoted retrain changes `coef`, reset plant adaptation (`gain_hat`/`bias_hat` + partial
    /// hour accumulator) cleanly to nominal while preserving gas/comfort metrics and history.
    pub fn sync_coef_ref(&mut self, coef: &[f64; 7]) {
        if !coef.iter().all(|v| v.is_finite()) {
            return;
        }
        match self.coef_ref {
            None => {
                self.coef_ref = Some(*coef);
            }
            Some(prev) => {
                if prev
                    .iter()
                    .zip(coef.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-6)
                {
                    self.gain_hat = 1.0;
                    self.p_gain = 0.04;
                    self.bias_hat = 0.0;
                    self.p_bias = 0.015;
                    self.hours_heating = 0;
                    self.hours_idle = 0;
                    self.acc_steps = 0;
                    self.acc_heat = 0.0;
                    self.acc_base = 0.0;
                    self.acc_real = 0.0;
                    self.acc_dirty = false;
                    self.acc_call = 0;
                    self.acc_solar_wm2 = 0.0;
                    self.coef_ref = Some(*coef);
                }
            }
        }
    }

    /// Load persisted state, failing closed to clean defaults if missing or corrupted.
    pub fn load_or_default(folder: &Path) -> Self {
        let path = folder.join(ONLINE_RL_STATE_FILE);
        match read_json_opt::<Self>(&path) {
            Ok(Some(mut st)) if st.is_sane() => {
                while st.ring_24h.len() > MAX_RING_24H {
                    st.ring_24h.pop_front();
                }
                while st.history.len() > MAX_RLS_HISTORY {
                    st.history.pop_front();
                }
                st
            }
            _ => Self::new(),
        }
    }

    pub fn save_atomic(&self, folder: &Path) -> Result<()> {
        save_json_atomic(&folder.join(ONLINE_RL_STATE_FILE), self)
    }

    #[inline]
    pub fn is_sane(&self) -> bool {
        self.version == 1
            && self.last_stamp >= 0
            && self.gain_hat.is_finite()
            && (GAIN_MIN..=GAIN_MAX).contains(&self.gain_hat)
            && self.p_gain.is_finite()
            && (0.002..=0.08).contains(&self.p_gain)
            && self.bias_hat.is_finite()
            && (-BIAS_MAX..=BIAS_MAX).contains(&self.bias_hat)
            && self.p_bias.is_finite()
            && (0.001..=0.04).contains(&self.p_bias)
            && self.acc_steps < 6
            && self.acc_call <= self.acc_steps
            && self.acc_solar_wm2.is_finite()
            && (0.0..=1e5).contains(&self.acc_solar_wm2)
            && self.acc_heat.is_finite()
            && self.acc_heat.abs() <= 100.0
            && self.acc_base.is_finite()
            && self.acc_base.abs() <= 100.0
            && self.acc_real.is_finite()
            && self.acc_real.abs() <= 100.0
            && self.gas_index_total.is_finite()
            && (0.0..=1e12).contains(&self.gas_index_total)
            && self
                .coef_ref
                .is_none_or(|c| c.iter().all(|v| v.is_finite()))
            && self.ring_24h.len() <= MAX_RING_24H
            && self.ring_24h.iter().all(|m| {
                m.stamp >= 0
                    && m.abs_err.is_finite()
                    && (0.0..=50.0).contains(&m.abs_err)
                    && m.gas.is_finite()
                    && (0.0..=500.0).contains(&m.gas)
            })
            && self.history.len() <= MAX_RLS_HISTORY
            && self.history.iter().all(|h| {
                h.stamp >= 0
                    && h.gain_hat.is_finite()
                    && (GAIN_MIN..=GAIN_MAX).contains(&h.gain_hat)
                    && h.bias_hat.is_finite()
                    && (-BIAS_MAX..=BIAS_MAX).contains(&h.bias_hat)
                    && h.h_1h.is_finite()
                    && h.h_1h.abs() <= 100.0
                    && h.innov.is_finite()
                    && h.innov.abs() <= 10.0
                    && matches!(h.kind.as_str(), "heat" | "idle")
                    && h.mae_24h.is_none_or(|m| m.is_finite() && (0.0..=50.0).contains(&m))
                    && h.gas_24h.is_finite()
                    && (0.0..=1e6).contains(&h.gas_24h)
            })
    }

    /// Fail-closed live gain estimate (returns `1.0` if state is corrupted).
    #[inline]
    pub fn safe_gain(&self) -> f64 {
        if self.is_sane() {
            self.gain_hat.clamp(GAIN_MIN, GAIN_MAX)
        } else {
            1.0
        }
    }

    /// Fail-closed live bias estimate in °C/h (returns `0.0` if state is corrupted).
    #[inline]
    pub fn safe_bias(&self) -> f64 {
        if self.is_sane() {
            self.bias_hat.clamp(-BIAS_MAX, BIAS_MAX)
        } else {
            0.0
        }
    }

    /// Apply one 1-hour orthogonal integral RLS update on a clean 6-step window.
    #[inline]
    pub fn apply_hour_block(&mut self, h_1h: f64, b_1h: f64, r_1h: f64) {
        self.apply_hour_block_at(self.last_stamp, h_1h, b_1h, r_1h);
    }

    /// Apply one 1-hour orthogonal integral RLS update and append a clean history milestone when `stamp > 0`.
    pub fn apply_hour_block_at(&mut self, stamp: i64, h_1h: f64, b_1h: f64, r_1h: f64) {
        self.apply_hour_block_classified(stamp, h_1h, b_1h, r_1h, None, 0.0);
    }

    fn apply_hour_block_classified(
        &mut self,
        stamp: i64,
        h_1h: f64,
        b_1h: f64,
        r_1h: f64,
        call_steps: Option<usize>,
        mean_solar_wm2: f64,
    ) {
        if !h_1h.is_finite() || !b_1h.is_finite() || !r_1h.is_finite() || !mean_solar_wm2.is_finite()
        {
            self.skipped_dirty = self.skipped_dirty.saturating_add(1);
            return;
        }
        // Reject anomalous airing / open-window / disturbance hours before mutating gain_hat or bias_hat.
        // Includes self.bias_hat so legitimate bias stays symmetric, scales tolerance on high-SNR
        // heating boosts so initial gain_hat learning is never starved, and guards the severe-frost
        // idle rule by negative residual so valid frost cooling is preserved.
        if call_steps.is_some() {
            let resid = r_1h - b_1h - self.gain_hat * h_1h - self.bias_hat;
            let tol = 0.75 + 0.35 * h_1h.abs();
            if resid.abs() > tol || (call_steps == Some(0) && r_1h < -0.9 && resid < -0.35) {
                self.skipped_dirty = self.skipped_dirty.saturating_add(1);
                return;
            }
        }
        let (do_heat, do_idle) = match call_steps {
            None => (h_1h >= 0.25, h_1h <= 0.12),
            Some(calls) => {
                // Prevent strong afternoon sunshine (summed SE+NW >= 200 W/m^2) from corrupting
                // boiler gain_hat without leaking gain error into bias_hat (active sunny heating
                // skips cleanly), and route boiler-off decaying-tail hours (calls == 0 && h_1h <= 0.25)
                // into bias_hat to eliminate the 3-hour post-heating dead-zone skip.
                let solar_uncertain = mean_solar_wm2 >= 200.0;
                if h_1h >= 0.30 && calls >= 2 && !solar_uncertain {
                    (true, false)
                } else if (calls == 0 && h_1h <= 0.25) || h_1h <= 0.12 {
                    (false, true)
                } else {
                    (false, false)
                }
            }
        };
        let mut updated: Option<(&'static str, f64)> = None;
        if do_heat {
            let y_g = r_1h - b_1h - self.bias_hat;
            let innov_g = (y_g - self.gain_hat * h_1h).clamp(-0.45, 0.45);
            let lam_g = 0.96;
            let k_g = (self.p_gain * h_1h) / (lam_g + self.p_gain * h_1h * h_1h);
            self.gain_hat =
                (0.996 * self.gain_hat + 0.004 * 1.0 + k_g * innov_g).clamp(GAIN_MIN, GAIN_MAX);
            self.p_gain = ((1.0 - k_g * h_1h) * self.p_gain / lam_g).clamp(0.002, 0.08);
            self.hours_heating = self.hours_heating.saturating_add(1);
            updated = Some(("heat", innov_g));
        } else if do_idle {
            let y_b = r_1h - b_1h - self.gain_hat * h_1h;
            let innov_b = (y_b - self.bias_hat).clamp(-0.35, 0.35);
            let lam_b = 0.94;
            let k_b = self.p_bias / (lam_b + self.p_bias);
            self.bias_hat = (0.97 * self.bias_hat + k_b * innov_b).clamp(-BIAS_MAX, BIAS_MAX);
            self.p_bias = ((1.0 - k_b) * self.p_bias / lam_b).clamp(0.001, 0.04);
            self.hours_idle = self.hours_idle.saturating_add(1);
            updated = Some(("idle", innov_b));
        }
        if let Some((kind, innov)) = updated
            && stamp > 0
        {
            let n24 = self.ring_24h.len();
            let mae_24h = if n24 > 0 {
                Some(round_digits(
                    self.ring_24h.iter().map(|m| m.abs_err).sum::<f64>() / (n24 as f64),
                    3,
                ))
            } else {
                None
            };
            let gas_24h = round_digits(
                self.ring_24h.iter().map(|m| m.gas).sum::<f64>().min(1e6),
                1,
            );
            if self.history.len() >= MAX_RLS_HISTORY {
                self.history.pop_front();
            }
            self.history.push_back(OnlineRlHistoryPoint {
                stamp,
                gain_hat: round_digits(self.gain_hat, 4),
                bias_hat: round_digits(self.bias_hat, 4),
                h_1h: round_digits(h_1h.clamp(-100.0, 100.0), 3),
                innov: round_digits(innov, 4),
                kind: kind.into(),
                mae_24h,
                gas_24h,
            });
        }
    }

    /// Observe one sequential 10-minute transition `(before -> after)` at `stamp`.
    /// Idempotent on repeated timestamps (`stamp <= self.last_stamp` is ignored).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_step(
        &mut self,
        stamp: i64,
        before: [f64; 5],
        after: [f64; 5],
        met_next: [f64; 5],
        goal_c: f64,
        dhw_active: bool,
        coef: &[f64; 7],
    ) {
        self.observe_step_inner(stamp, before, after, met_next, goal_c, dhw_active, false, coef);
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_step_inner(
        &mut self,
        stamp: i64,
        before: [f64; 5],
        after: [f64; 5],
        met_next: [f64; 5],
        goal_c: f64,
        dhw_active: bool,
        sensor_flatline: bool,
        coef: &[f64; 7],
    ) {
        self.sync_coef_ref(coef);
        if stamp <= self.last_stamp {
            return;
        }
        // Reset incomplete 1-hour accumulator if there was a time gap (> 600 s).
        if self.last_stamp > 0 && stamp - self.last_stamp != 600 {
            self.acc_steps = 0;
            self.acc_heat = 0.0;
            self.acc_base = 0.0;
            self.acc_real = 0.0;
            self.acc_dirty = false;
            self.acc_call = 0;
            self.acc_solar_wm2 = 0.0;
        }
        self.last_stamp = stamp;

        let finite_ok = before.iter().all(|v| v.is_finite())
            && after.iter().all(|v| v.is_finite())
            && met_next.iter().all(|v| v.is_finite())
            && goal_c.is_finite();
        let jump_ok = finite_ok && (after[0] - before[0]).abs() <= 0.6;
        let step_clean = finite_ok && jump_ok && !dhw_active && !sensor_flatline;

        // Prune stale (>24h) entries from rolling 24h ring on every advancing timestamp
        while let Some(front) = self.ring_24h.front() {
            if front.stamp <= stamp.saturating_sub(86_400) {
                self.ring_24h.pop_front();
            } else {
                break;
            }
        }

        // Track gas & comfort metrics on finite non-glitch telemetry (exclude DHW from space-heating gas)
        if finite_ok && jump_ok {
            let call = after[3] > 0.5;
            let was = before[3] > 0.5;
            let gas = if dhw_active {
                0.0
            } else {
                gas_energy_step(call, after[4], after[0]).min(500.0)
            };
            self.gas_index_total = (self.gas_index_total + gas).min(1e12);
            if self.ring_24h.len() >= MAX_RING_24H {
                self.ring_24h.pop_front();
            }
            self.ring_24h.push_back(OnlineRlStepMetric {
                stamp,
                abs_err: (after[0] - goal_c).abs().min(50.0),
                gas,
                started: !dhw_active && call && !was,
            });
        }

        if !step_clean {
            self.acc_dirty = true;
        } else {
            let [air_n, wind_n, _, se_n, nw_n] = met_next;
            let loss_n = (air_n - before[0]) / 30.0;
            let dr_base = (coef[0]
                + loss_n * (coef[1] + coef[2] * wind_n / 12.0)
                + coef[5] * se_n / 300.0
                + coef[6] * nw_n / 150.0)
                / 6.0;
            let dr_heat = (coef[3] * before[1] + coef[4] * before[2]) / 24.0 / 6.0;
            let dr_real = after[0] - before[0];
            self.acc_base += dr_base;
            self.acc_heat += dr_heat;
            self.acc_real += dr_real;
            if after[3] > 0.5 {
                self.acc_call = self.acc_call.saturating_add(1);
            }
            self.acc_solar_wm2 += (se_n.clamp(0.0, 2000.0) + nw_n.clamp(0.0, 2000.0)) / 6.0;
        }

        self.acc_steps += 1;
        if self.acc_steps >= 6 {
            if self.acc_dirty {
                self.skipped_dirty = self.skipped_dirty.saturating_add(1);
            } else {
                self.apply_hour_block_classified(
                    stamp,
                    self.acc_heat,
                    self.acc_base,
                    self.acc_real,
                    Some(self.acc_call),
                    self.acc_solar_wm2,
                );
            }
            self.acc_steps = 0;
            self.acc_heat = 0.0;
            self.acc_base = 0.0;
            self.acc_real = 0.0;
            self.acc_dirty = false;
            self.acc_call = 0;
            self.acc_solar_wm2 = 0.0;
        }
    }

    /// Advance online RLS state idempotently from a `ThermalGrid` + aligned weather grid.
    pub fn advance_from_grid(
        &mut self,
        stamps: &[i64],
        z: &ThermalGrid,
        w: &[[f64; 5]],
        schedule: &[f64; 24],
        tz_offset_hours: i32,
        coef: &[f64; 7],
    ) {
        self.sync_coef_ref(coef);
        let n = z.len();
        if n < 37 || stamps.len() != n || w.len() < n || !z.is_well_formed(n) {
            return;
        }
        // Only walk recent unseen transitions (at most last 36 hours = 216 bins).
        let start_i = if self.last_stamp == 0 {
            n.saturating_sub(144).max(1)
        } else {
            stamps
                .partition_point(|&t| t <= self.last_stamp)
                .max(1)
                .min(n)
        };
        for i in start_i..n {
            let before = state_at(z, i - 1);
            let after = state_at(z, i);
            let dhw_active = z.dhw[i - 1] != 0.0 || z.dhw[i] != 0.0;
            let flatlined = is_room_sensor_flatlined_at(z, w, i, coef);
            let goal_c = goal_at(schedule, tz_offset_hours, stamps[i]);
            let mut met_obs = w[i];
            if z.air[i].is_finite() {
                met_obs[0] = z.air[i];
            }
            self.observe_step_inner(
                stamps[i],
                before,
                after,
                met_obs,
                goal_c,
                dhw_active,
                flatlined,
                coef,
            );
        }
    }

    /// Summarize live online RL adaptation & gas telemetry for `/api/status` and UI.
    pub fn summary(&self, active_version: i64) -> OnlineRlSummary {
        let n24 = self.ring_24h.len();
        let (mae_24h, within_0_5_24h, gas_index_24h, starts_24h) = if n24 > 0 {
            let sum_err: f64 = self.ring_24h.iter().map(|m| m.abs_err).sum();
            let in05 = self.ring_24h.iter().filter(|m| m.abs_err <= 0.5).count();
            let sum_gas: f64 = self.ring_24h.iter().map(|m| m.gas).sum();
            let starts = self.ring_24h.iter().filter(|m| m.started).count();
            (
                Some(round_digits(sum_err / (n24 as f64), 3)),
                Some(round_digits(100.0 * (in05 as f64) / (n24 as f64), 1)),
                round_digits(sum_gas, 1),
                starts as u64,
            )
        } else {
            (None, None, 0.0, 0)
        };

        let gain = self.safe_gain();
        let bias = self.safe_bias();
        let total_hours = self.hours_heating + self.hours_idle;
        let (retrain_recommended, drift_reason) = if total_hours >= 24 && (gain - 1.0).abs() >= 0.14 {
            (
                true,
                Some(format!(
                    "Heating gain drifted to {:.2}x over {}h — consider running ml-climate retrain",
                    gain, total_hours
                )),
            )
        } else if total_hours >= 24 && bias.abs() >= 0.12 {
            (
                true,
                Some(format!(
                    "Persistent heat-balance offset {:+.2} C/h over {}h — consider running ml-climate retrain",
                    bias, total_hours
                )),
            )
        } else {
            (false, None)
        };

        OnlineRlSummary {
            model_version: active_version,
            gain_hat: round_digits(gain, 3),
            bias_hat: round_digits(bias, 3),
            hours_heating: self.hours_heating,
            hours_idle: self.hours_idle,
            skipped_dirty: self.skipped_dirty,
            mae_24h,
            within_0_5_24h,
            gas_index_24h,
            gas_index_total: round_digits(self.gas_index_total, 1),
            starts_24h,
            retrain_recommended,
            drift_reason,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineRlSummary {
    pub model_version: i64,
    pub gain_hat: f64,
    pub bias_hat: f64,
    pub hours_heating: u64,
    pub hours_idle: u64,
    pub skipped_dirty: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mae_24h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within_0_5_24h: Option<f64>,
    pub gas_index_24h: f64,
    pub gas_index_total: f64,
    pub starts_24h: u64,
    pub retrain_recommended: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drift_reason: Option<String>,
}

/// Physical negative-feedback sign invariants for the 24-feature RMA Online-Adaptive RL v3 policy.
pub fn valid_weights_v3(w_ask: &[f64], w_cap: &[f64]) -> bool {
    if w_ask.len() != FEATURES_V3.len() || w_cap.len() != FEATURES_V3.len() {
        return false;
    }
    if !w_ask.iter().all(|v| v.is_finite()) || !w_cap.iter().all(|v| v.is_finite()) {
        return false;
    }
    // Negative feedback on room error, rate, stored thermal mass, and residual
    let cap_neg = w_cap[1] < 0.0
        && w_cap[2] < 0.0
        && w_cap[3] < 0.0
        && w_cap[4] < 0.0
        && w_cap[9] < 0.0;
    let ask_neg = w_ask[1] < 0.0
        && w_ask[2] < 0.0
        && w_ask[4] < 0.0
        && w_ask[8] >= 0.0
        && w_ask[9] < 0.0;
    // Bounded positive weather slope
    let cold_ok = w_cap[5] > 0.0 && w_cap[5] <= 9.5;
    // RMA online adaptation sign safety:
    //   [19] gain_inv_delta > 0 (weaker heating) must never slash heating
    //   [20] rls_bias > 0 (extra free warmth) must never boost heating
    //   [22] err_quad (signed error^2) must reinforce negative feedback
    let rma_ok = w_cap[19] >= -0.5
        && w_ask[19] >= -0.1
        && w_cap[20] <= 0.2
        && w_ask[20] <= 0.05
        && w_ask[22] <= 0.05
        && w_cap[22] <= 0.2;
    cap_neg && ask_neg && cold_ok && rma_ok
}

/// Validate that `model` conforms strictly to the RL v3 schema (`version == 3`, 24 features, `[30, 70]`, `step == 1`).
pub fn is_valid_v3_model(model: &ActorModel) -> bool {
    model.version == 3
        && model.features.len() == FEATURES_V3.len()
        && model
            .features
            .iter()
            .zip(FEATURES_V3.iter())
            .all(|(a, b)| a == b)
        && model.limits.as_deref() == Some(&[LIMITS_V2.0, LIMITS_V2.1])
        && model.step == Some(1)
        && model.weights.len() == 2
        && model.coef.len() == 7
        && model.coef.iter().all(|v| v.is_finite())
        && model.coef[1] >= 0.0
        && model.coef[3] >= 0.0
        && model.coef[4] >= 0.0
        && valid_weights_v3(&model.weights[0], &model.weights[1])
}

/// Evaluate trained 24-feature RMA Online-Adaptive RL v3 policy heads
/// (`1 °C` steps in `30..=70`, `±4 °C` ramp, 30-min dwell with `ask < -0.85` at `dwell <= 1` abort).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_policy_v3(
    w_ask: &[f64],
    w_cap: &[f64],
    s: [f64; 5],
    lag_room: f64,
    met: [f64; 5],
    ctx: [f64; 8],
    obs: f64,
    prev_cs: f64,
    dwell: usize,
    gain_hat: f64,
    bias_hat: f64,
    pza_c: f64,
) -> (bool, f64) {
    let n = FEATURES_V3.len();
    if w_ask.len() != n || w_cap.len() != n {
        return (false, f64::NAN);
    }
    let [r_raw, fast, slow, was, water] = s;
    let [a, wind, _, se, _] = met;
    let [goal, h1, h3, h5, h6, trend, sun, nw] = ctx;
    let r = round_1(r_raw);
    let err = r - goal;
    let g_safe = if gain_hat.is_finite() {
        gain_hat.clamp(0.65, 1.40)
    } else {
        1.0
    };
    let b_safe = if bias_hat.is_finite() {
        bias_hat.clamp(-BIAS_MAX, BIAS_MAX)
    } else {
        0.0
    };
    let pza_safe = if pza_c.is_finite() { pza_c } else { 48.0 };

    let g_inv = (1.0 / g_safe - 1.0).clamp(-0.35, 0.55);
    let b_norm = (b_safe / 0.15).clamp(-2.0, 2.0);
    let pza_h = ((pza_safe - 48.0) / 12.0).clamp(-2.0, 2.0);
    let err_q = (err * err.abs()).clamp(-1.5, 1.5);
    let pre_def = nan_max(h3 - goal, 0.0) * (1.0 / g_safe).clamp(0.70, 1.45);

    // Physics invariance: scale stored heat by live identified heating gain
    let eff_fast = fast * g_safe;
    let eff_slow = slow * g_safe;

    let feats24 = [
        1.0,
        err,
        r - round_1(lag_room),
        (eff_fast - 12.0) / 12.0,
        (eff_slow - 12.0) / 12.0,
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
        (eff_fast - eff_slow) / 12.0,
        g_inv,
        b_norm,
        pza_h,
        err_q,
        pre_def,
    ];

    let mut ask = 0.0;
    let mut desired = 0.0;
    for i in 0..n {
        ask += w_ask[i] * feats24[i];
        desired += w_cap[i] * feats24[i];
    }
    if !ask.is_finite() || !desired.is_finite() {
        return (false, f64::NAN);
    }
    let was_on = was > 0.5;
    // Allow an extreme negative policy ask (< -0.85) at dwell <= 1 to abort an uncommanded
    // native ZONT spike without enabling short-cycling on RL's own starts (w_ask[8] >= 0).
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

/// Evaluate either a v2 (19-feature) or v3 (24-feature RMA) `ActorModel` uniformly.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_actor_any(
    model: &ActorModel,
    s: [f64; 5],
    lag_room: f64,
    met: [f64; 5],
    ctx: [f64; 8],
    obs: f64,
    prev_cs: f64,
    dwell: usize,
    gain_hat: f64,
    bias_hat: f64,
    pza_c: f64,
) -> (bool, f64) {
    if model.weights.len() != 2 {
        return (false, f64::NAN);
    }
    if model.version == 3 {
        eval_policy_v3(
            &model.weights[0],
            &model.weights[1],
            s,
            lag_room,
            met,
            ctx,
            obs,
            prev_cs,
            dwell,
            gain_hat,
            bias_hat,
            pza_c,
        )
    } else {
        eval_policy(
            &model.weights[0],
            &model.weights[1],
            s,
            lag_room,
            met,
            ctx,
            obs,
            prev_cs,
            dwell,
        )
    }
}

/// Upgrade a v2 (19-feature) `ActorModel` into a v3 (24-feature RMA) warm-start anchor.
pub fn upgrade_v2_to_v3_init(v2: &ActorModel) -> Result<ActorModel> {
    if v2.version == 3 && is_valid_v3_model(v2) {
        return Ok(v2.clone());
    }
    if v2.weights.len() != 2 || v2.weights[0].len() != FEATURES_V2.len() || v2.weights[1].len() != FEATURES_V2.len() {
        return Err(ClimateError::Validation("Expected 19-feature v2 actor for upgrade".into()));
    }
    let mut w_ask = v2.weights[0].clone();
    let mut w_cap = v2.weights[1].clone();
    w_ask[8] = w_ask[8].max(0.0);
    w_ask.extend_from_slice(&[0.45, -0.25, -0.05, -0.35, 0.20]);
    w_cap.extend_from_slice(&[8.00, -2.50, 1.00, -3.50, 2.50]);
    Ok(ActorModel {
        version: 3,
        features: FEATURES_V3.iter().map(|s| (*s).to_string()).collect(),
        weights: vec![w_ask, w_cap],
        coef: v2.coef.clone(),
        limits: Some(vec![LIMITS_V2.0, LIMITS_V2.1]),
        step: Some(1),
    })
}

/// Side-by-side 6-hour closed-loop trajectories comparing:
/// 1. `rl`: active RL v3/v2 policy + discrete PZA-capped presets,
/// 2. `native`: standard thermostat relay (`air_band`) + schedule + PZA,
/// 3. `no_heat`: passive cooling with boiler OFF for 6 hours.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForecastScenarios {
    pub at: i64,
    pub model_version: i64,
    pub hours: [u8; 6],
    pub rl: [f64; 6],
    pub native: [f64; 6],
    pub no_heat: [f64; 6],
    pub rl_heat_min_6h: u16,
    pub native_heat_min_6h: u16,
    #[serde(default)]
    pub rl_gas_6h: f64,
    #[serde(default)]
    pub native_gas_6h: f64,
    #[serde(default)]
    pub rl_starts_6h: u8,
    #[serde(default)]
    pub native_starts_6h: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rl_next_supply: Option<f64>,
    #[serde(default)]
    pub rl_plan_min: [u8; 6],
    #[serde(default)]
    pub rl_plan_supply: [f64; 6],
}

/// Simulate 3 deterministic 6-hour room trajectories (`rl`, `native`, `no_heat`) from the same
/// live thermal state `s0` using the live RLS `gain_hat` and `bias_hat`. Returns `None` on any non-finite input.
#[allow(clippy::too_many_arguments)]
pub fn forecast_scenarios(
    stamp: i64,
    s0: [f64; 5],
    lag_ring0: [f64; 6],
    w_future: &[[f64; 5]],
    actor: &ActorModel,
    coef: &[f64; 7],
    rls: Option<&OnlinePlantRls>,
    obs0: f64,
    prev_cap0: f64,
    dwell0: usize,
    air_band: f64,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    presets: &[f64],
) -> Option<ForecastScenarios> {
    forecast_scenarios_with_air_diff(
        stamp,
        s0,
        lag_ring0,
        w_future,
        0.0,
        actor,
        coef,
        rls,
        obs0,
        prev_cap0,
        dwell0,
        air_band,
        schedule,
        tz_offset_hours,
        pza_curve,
        presets,
    )
}

/// Like `forecast_scenarios`, applying a decaying local outdoor-sensor bias (`air_diff * exp(-j/12)`)
/// ONLY to `met_now[0]`, `met_next[0]`, and `pza_now` while keeping `context()`'s `weather_trend`
/// strictly on unmodified Open-Meteo `w_future`.
#[allow(clippy::too_many_arguments)]
pub fn forecast_scenarios_with_air_diff(
    stamp: i64,
    s0: [f64; 5],
    lag_ring0: [f64; 6],
    w_future: &[[f64; 5]],
    air_diff: f64,
    actor: &ActorModel,
    coef: &[f64; 7],
    rls: Option<&OnlinePlantRls>,
    obs0: f64,
    prev_cap0: f64,
    dwell0: usize,
    air_band: f64,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    presets: &[f64],
) -> Option<ForecastScenarios> {
    if w_future.len() < 37
        || !s0.iter().all(|v| v.is_finite())
        || !lag_ring0.iter().all(|v| v.is_finite())
        || !coef.iter().all(|v| v.is_finite())
        || !obs0.is_finite()
        || !air_band.is_finite()
        || !air_diff.is_finite()
        || !w_future[..37].iter().all(|r| r.iter().all(|v| v.is_finite()))
    {
        return None;
    }
    let clamped_air_diff = air_diff.clamp(-10.0, 10.0);

    let mut sorted_presets: Vec<f64> = presets
        .iter()
        .copied()
        .filter(|v| v.is_finite() && (LIMITS_V2.0..=LIMITS_V2.1).contains(v))
        .collect();
    sorted_presets.sort_by(|a, b| a.total_cmp(b));
    sorted_presets.dedup();

    let gain = rls.map(|r| r.safe_gain()).unwrap_or(1.0);
    let bias_hat = rls.map(|r| r.safe_bias()).unwrap_or(0.0);
    let bias_step = bias_hat / 6.0;

    // 1. Closed-loop RL v3/v2 trajectory
    let mut s_rl = s0;
    let mut obs_rl = obs0.clamp(-0.32, 0.32);
    let mut prev_cap = if prev_cap0.is_finite() { prev_cap0 } else { 0.0 };
    let mut dwell = dwell0.max(1);
    let mut ring = lag_ring0;
    let mut rl_pts = [0.0; 6];
    let mut rl_heat_min_6h = 0u16;
    let mut rl_gas_6h = 0.0f64;
    let mut rl_starts_6h = 0u8;
    let mut rl_next_supply: Option<f64> = None;
    let mut rl_plan_min = [0u8; 6];
    let mut rl_plan_sum = [0.0f64; 6];
    let mut rl_plan_cnt = [0u8; 6];

    // 2. Native thermostat relay + PZA trajectory
    let mut s_nat = s0;
    let mut nat_pts = [0.0; 6];
    let mut native_heat_min_6h = 0u16;
    let mut native_gas_6h = 0.0f64;
    let mut native_starts_6h = 0u8;

    // 3. Passive cooling (boiler OFF) trajectory
    let mut s_off = s0;
    let mut off_pts = [0.0; 6];

    let mut w_win = [[0.0; 5]; 25];
    for j in 0..36 {
        let t_step = stamp + (j as i64) * 600;
        let mut met_now = w_future[j];
        let mut met_next = w_future[j + 1];
        if clamped_air_diff != 0.0 {
            met_now[0] += clamped_air_diff * (-(j as f64) / 12.0).exp();
            met_next[0] += clamped_air_diff * (-((j + 1) as f64) / 12.0).exp();
        }
        for k in 0..25 {
            let idx = (j + k).min(36);
            w_win[k] = w_future[idx];
        }
        // Unmodified Open-Meteo window preserves pure weather_trend without sensor-decay distortion.
        let ctx = context(t_step, &w_win, schedule, tz_offset_hours);
        let pza_now = (pza_curve.eval(met_now[0]) - 0.1).floor();

        // RL step
        let (raw_call, raw_cap) = eval_actor_any(
            actor,
            s_rl,
            ring[j % 6],
            met_now,
            ctx,
            obs_rl,
            prev_cap,
            dwell,
            gain,
            bias_hat,
            if pza_now.is_finite() { pza_now } else { 48.0 },
        );
        ring[j % 6] = s_rl[0];
        let eff_cap = pza_preset_cap(raw_cap, met_now[0], raw_call, &sorted_presets, pza_curve);
        let eff_call = raw_call && eff_cap > 0.0;
        let was_rl = s_rl[3] > 0.5;
        let before_rl = s_rl;
        let (next_rl, _) = step_delayed_2store(
            s_rl,
            met_next,
            eff_call,
            eff_cap,
            coef,
            gain,
            bias_step,
            0.88,
            s_rl[1],
            0.0,
        );
        s_rl = next_rl;
        obs_rl = observer_update(obs_rl, before_rl[0], before_rl[1], before_rl[2], s_rl[0], met_next, coef);
        dwell = if eff_call == was_rl { dwell + 1 } else { 1 };
        prev_cap = eff_cap;
        if eff_call {
            let h_idx = j / 6;
            rl_heat_min_6h = rl_heat_min_6h.saturating_add(10);
            rl_gas_6h += gas_energy_step(true, s_rl[4], s_rl[0]);
            if !was_rl {
                rl_starts_6h = rl_starts_6h.saturating_add(1);
            }
            rl_plan_min[h_idx] = rl_plan_min[h_idx].saturating_add(10);
            rl_plan_sum[h_idx] += eff_cap;
            rl_plan_cnt[h_idx] = rl_plan_cnt[h_idx].saturating_add(1);
            if rl_next_supply.is_none() {
                rl_next_supply = Some(round_digits(eff_cap, 1));
            }
        }

        // Native relay step
        let goal_now = goal_at(schedule, tz_offset_hours, t_step);
        let was_nat = s_nat[3] > 0.5;
        let nat_call = relay(s_nat[0], s_nat[3], goal_now, air_band);
        let nat_cap = if nat_call && pza_now.is_finite() && pza_now > 20.0 {
            pza_now.min(LIMITS_V2.1)
        } else {
            0.0
        };
        let nat_eff = nat_call && nat_cap > 0.0;
        let (next_nat, _) = step_delayed_2store(
            s_nat,
            met_next,
            nat_eff,
            nat_cap,
            coef,
            gain,
            bias_step,
            0.88,
            s_nat[1],
            0.0,
        );
        s_nat = next_nat;
        if nat_eff {
            native_heat_min_6h = native_heat_min_6h.saturating_add(10);
            native_gas_6h += gas_energy_step(true, s_nat[4], s_nat[0]);
            if !was_nat {
                native_starts_6h = native_starts_6h.saturating_add(1);
            }
        }

        // Passive cooling step (boiler OFF)
        let (next_off, _) = step_delayed_2store(
            s_off,
            met_next,
            false,
            0.0,
            coef,
            gain,
            bias_step,
            0.88,
            s_off[1],
            0.0,
        );
        s_off = next_off;

        if (j + 1) % 6 == 0 {
            let h_idx = j / 6;
            if !s_rl[0].is_finite() || !s_nat[0].is_finite() || !s_off[0].is_finite() {
                return None;
            }
            rl_pts[h_idx] = round_digits(s_rl[0], 2);
            nat_pts[h_idx] = round_digits(s_nat[0], 2);
            off_pts[h_idx] = round_digits(s_off[0], 2);
        }
    }

    let mut rl_plan_supply = [0.0f64; 6];
    for h_idx in 0..6 {
        if rl_plan_cnt[h_idx] > 0 {
            rl_plan_supply[h_idx] = round_digits(rl_plan_sum[h_idx] / (rl_plan_cnt[h_idx] as f64), 1);
        }
    }

    Some(ForecastScenarios {
        at: stamp,
        model_version: actor.version,
        hours: [1, 2, 3, 4, 5, 6],
        rl: rl_pts,
        native: nat_pts,
        no_heat: off_pts,
        rl_heat_min_6h,
        native_heat_min_6h,
        rl_gas_6h: round_digits(rl_gas_6h, 1),
        native_gas_6h: round_digits(native_gas_6h, 1),
        rl_starts_6h,
        native_starts_6h,
        rl_next_supply,
        rl_plan_min,
        rl_plan_supply,
    })
}

/// Compact persisted record of a `ml-climate retrain` run for the Learning UI audit table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrainHistoryEntry {
    pub at: i64,
    pub promoted: bool,
    #[serde(default)]
    pub gate_passed: bool,
    pub promote_requested: bool,
    pub weather_coverage_pct: f64,
    pub train_steps: usize,
    pub val_days: usize,
    pub incumbent_mae_c: f64,
    pub candidate_mae_c: f64,
    pub incumbent_w05_pct: f64,
    pub candidate_w05_pct: f64,
    pub candidate_frost_over25_pct: f64,
    pub candidate_max_starts_day: f64,
    pub improvement_pct: f64,
    pub gate_reason: String,
}

pub fn load_retrain_history(folder: &Path) -> Vec<RetrainHistoryEntry> {
    match read_json_opt::<Vec<RetrainHistoryEntry>>(&folder.join(RETRAIN_HISTORY_FILE)) {
        Ok(Some(mut items)) => {
            items.retain(|e| {
                e.at >= 0
                    && e.weather_coverage_pct.is_finite()
                    && e.incumbent_mae_c.is_finite()
                    && e.candidate_mae_c.is_finite()
                    && e.incumbent_w05_pct.is_finite()
                    && e.candidate_w05_pct.is_finite()
                    && e.candidate_frost_over25_pct.is_finite()
                    && e.candidate_max_starts_day.is_finite()
                    && e.improvement_pct.is_finite()
            });
            if items.len() > MAX_RETRAIN_HISTORY {
                let drop_n = items.len() - MAX_RETRAIN_HISTORY;
                items.drain(0..drop_n);
            }
            items
        }
        _ => Vec::new(),
    }
}

pub fn append_retrain_history_atomic(folder: &Path, entry: RetrainHistoryEntry) -> Result<()> {
    let mut items = load_retrain_history(folder);
    items.push(entry);
    if items.len() > MAX_RETRAIN_HISTORY {
        let drop_n = items.len() - MAX_RETRAIN_HISTORY;
        items.drain(0..drop_n);
    }
    save_json_atomic(&folder.join(RETRAIN_HISTORY_FILE), &items)
}

// ============================================================================
// Pure-Rust Gated Offline-to-Online CEM Auto-Retrainer (Zero Python on VPS!)
// ============================================================================

/// Configuration for pure-Rust gated offline-to-online RL v3 retraining.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrainConfig {
    pub rounds: usize,
    pub pop_size: usize,
    pub batch_episodes: usize,
    pub seeds: Vec<u64>,
    pub gas_weight: f64,
    pub min_improvement_pct: f64,
    pub max_starts_per_day: f64,
    pub presets: Vec<f64>,
}

impl Default for RetrainConfig {
    fn default() -> Self {
        Self {
            rounds: 45,
            pop_size: 48,
            batch_episodes: 16,
            seeds: vec![479, 1831, 5281],
            gas_weight: 0.002,
            min_improvement_pct: 1.0,
            max_starts_per_day: 6.2,
            presets: vec![36.0, 40.0, 44.0, 48.0, 50.0, 56.0],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub mean_mae_c: f64,
    pub mean_within_0_5_pct: f64,
    pub max_starts_per_day: f64,
    pub frost_over25_pct: f64,
    pub frost_below22_pct: f64,
    pub mean_gas_index: f64,
    pub composite_cost: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrainReport {
    pub promoted: bool,
    pub gate_reason: String,
    pub train_steps: usize,
    pub val_days: usize,
    pub candidates_evaluated: usize,
    pub candidates_eligible: usize,
    pub fitted_coef: [f64; 7],
    pub incumbent: ValidationSummary,
    pub candidate: ValidationSummary,
    pub improvement_pct: f64,
}

/// Deterministic fast xorshift64* + Box-Muller RNG (zero external crates).
struct FastRng {
    state: u64,
    spare: Option<f64>,
}

impl FastRng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: s, spare: None }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform01()
    }

    #[inline]
    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.uniform01().max(1e-12);
        let u2 = self.uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Map continuous policy supply temperature onto sorted discrete hardware presets capped by PZA.
/// Mirrors `train_policy.py::pza_preset_cap` & `backend-zont::native::pick_step`:
/// returns `0.0` if no preset fits `<= floor(pza - 0.1)` or if `presets[0] - cap > 6.0`.
#[inline]
fn pza_preset_cap(cap: f64, outside_c: f64, call: bool, presets: &[f64], pza_curve: &PzaCurve) -> f64 {
    if !call || !cap.is_finite() {
        return 0.0;
    }
    let pza = (pza_curve.eval(outside_c) - 0.1).floor();
    if !pza.is_finite() || pza <= 20.0 {
        return 0.0;
    }
    if presets.is_empty() {
        return cap.min(pza).clamp(30.0, 70.0);
    }
    let first = presets[0];
    if cap < first && first - cap > 6.0 {
        return 0.0;
    }
    let mut best = f64::NAN;
    let mut best_diff = f64::INFINITY;
    for &p in presets {
        if p <= pza {
            let d = (p - cap).abs();
            // Strict `<` on ascending `presets` breaks exact ties downward (matches Python argmin & ZONT)
            if d < best_diff {
                best_diff = d;
                best = p;
            }
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

/// Fit non-negative 7-coefficient thermal plant `coef` on chronological clean non-DHW 1-hour blocks
/// via ridge-regularized projected Gauss-Seidel (matches `train_policy.py::identify_2store`).
pub fn fit_plant_coef_ridge(
    z: &ThermalGrid,
    w: &[[f64; 5]],
    end_excl: usize,
    fallback: &[f64; 7],
) -> [f64; 7] {
    let n = end_excl.min(z.len()).min(w.len());
    if n < 120 {
        return *fallback;
    }
    let mut ata = [[0.0f64; 7]; 7];
    let mut aty = [0.0f64; 7];
    let mut used = 0usize;

    // 1-hour (6-step) averaged blocks suppress 0.1 °C sensor quantization noise (6x SNR)
    for i in 77..n {
        let mut block_ok = true;
        let mut x_avg = [0.0f64; 7];
        for k in (i - 6)..i {
            if z.dhw[k] != 0.0 || z.dhw[k + 1] != 0.0 {
                block_ok = false;
                break;
            }
            let s0 = state_at(z, k);
            let r1 = z.r[k + 1];
            let met = w[k + 1];
            if !s0.iter().all(|v| v.is_finite())
                || !r1.is_finite()
                || !met.iter().all(|v| v.is_finite())
                || (r1 - s0[0]).abs() > 0.6
            {
                block_ok = false;
                break;
            }
            let air_t = if z.air[k + 1].is_finite() {
                z.air[k + 1]
            } else {
                met[0]
            };
            let loss = (air_t - s0[0]) / 30.0;
            x_avg[0] += 1.0 / 6.0;
            x_avg[1] += loss / 6.0;
            x_avg[2] += loss * (met[1] / 12.0) / 6.0;
            x_avg[3] += (s0[1] / 24.0) / 6.0;
            x_avg[4] += (s0[2] / 24.0) / 6.0;
            x_avg[5] += (met[3] / 300.0) / 6.0;
            x_avg[6] += (met[4] / 150.0) / 6.0;
        }
        if !block_ok || !z.r[i].is_finite() || !z.r[i - 6].is_finite() {
            continue;
        }
        let y_1h = z.r[i] - z.r[i - 6];
        if !y_1h.is_finite() || y_1h.abs() > 3.0 {
            continue;
        }
        for r in 0..7 {
            aty[r] += x_avg[r] * y_1h;
            for c in 0..7 {
                ata[r][c] += x_avg[r] * x_avg[c];
            }
        }
        used += 1;
    }
    if used < 144 {
        return *fallback;
    }
    // Ridge prior centered on `fallback` keeps scarce regimes (low sun / mild wind) physically bounded
    let ridge = 12.0;
    for k in 0..7 {
        ata[k][k] += ridge;
        aty[k] += ridge * fallback[k];
    }
    // Strictly SPD quadratic with non-negativity c[1..7] >= 0 solved via projected Gauss-Seidel
    let mut c = *fallback;
    for k in 1..7 {
        c[k] = c[k].max(0.0);
    }
    for _ in 0..150 {
        let mut max_delta = 0.0f64;
        for k in 0..7 {
            let mut rhs = aty[k];
            for j in 0..7 {
                if j != k {
                    rhs -= ata[k][j] * c[j];
                }
            }
            let mut next = rhs / ata[k][k];
            if k >= 1 {
                next = next.max(0.0);
            }
            if !next.is_finite() {
                return *fallback;
            }
            max_delta = max_delta.max((next - c[k]).abs());
            c[k] = next;
        }
        if max_delta < 1e-10 {
            break;
        }
    }
    if c.iter().all(|v| v.is_finite())
        && c[1] > 0.05
        && c[3] >= 0.0
        && c[4] >= 0.0
        && (c[3] + c[4]) > 0.05
    {
        c
    } else {
        *fallback
    }
}

#[allow(clippy::too_many_arguments)]
fn step_delayed_2store(
    s: [f64; 5],
    met: [f64; 5],
    call: bool,
    cap: f64,
    coef: &[f64; 7],
    gain: f64,
    noise: f64,
    response: f64,
    pipe: f64,
    retention: f64,
) -> ([f64; 5], f64) {
    let [r, fast, slow, _, bt] = s;
    let [air, wind, _, se, nw] = met;
    let water = if call {
        bt + response * (cap - bt)
    } else {
        bt + 0.04 * (r - bt)
    };
    let supply = 0.8 * water + 0.2 * bt;
    let dose = if call { (supply - r).max(0.0) } else { 0.0 };
    let next_pipe = retention * pipe + (1.0 - retention) * dose;
    let loss = (air - r) / 30.0;
    let dr = (coef[0]
        + loss * (coef[1] + coef[2] * wind / 12.0)
        + gain * (coef[3] * fast + coef[4] * slow) / 24.0
        + coef[5] * se / 300.0
        + coef[6] * nw / 150.0)
        / 6.0;
    let nf = DECAY[0] * fast + (1.0 - DECAY[0]) * next_pipe;
    let ns = DECAY[1] * slow + (1.0 - DECAY[1]) * next_pipe;
    ([r + dr + noise, nf, ns, if call { 1.0 } else { 0.0 }, water], next_pipe)
}

#[allow(clippy::too_many_arguments)]
fn eval_episode_single(
    model: &ActorModel,
    stamps: &[i64],
    z: &ThermalGrid,
    w: &[[f64; 5]],
    coef: &[f64; 7],
    start: usize,
    steps: usize,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    presets: &[f64],
    use_pza: bool,
    gain: f64,
    lag_min: f64,
    response: f64,
    temp_shift: f64,
    forecast_solar_mult: f64,
    plant_solar_mult: f64,
    unfc_sun_pulse_wm2: f64,
    room_delta: f64,
    unmeasured_c_per_h: f64,
    warm_rls: Option<(f64, f64)>,
    gas_weight: f64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let mut s = state_at(z, start);
    s[0] += room_delta;
    if !s.iter().all(|v| v.is_finite()) {
        return (
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        );
    }
    let mut obs = 0.0;
    let mut dwell = 3usize;
    let mut prev_cap = if s[3] > 0.5 { s[4].clamp(30.0, 70.0).round_ties_even() } else { 0.0 };
    let mut ring = [0.0; 6];
    for k in 0..6 {
        let idx = start.saturating_sub(6 - k);
        ring[k] = z.r[idx] + room_delta;
    }
    let mut pipe = s[1];
    let retention = (-10.0 / lag_min.max(0.001)).exp();
    let mut rls = OnlinePlantRls::new();
    if let Some((wg, wb)) = warm_rls {
        rls.gain_hat = wg.clamp(GAIN_MIN, GAIN_MAX);
        rls.bias_hat = wb.clamp(-BIAS_MAX, BIAS_MAX);
        rls.p_gain = 0.012;
        rls.p_bias = 0.006;
    }

    let mut cost_sum = 0.0;
    let mut bias_sum = 0.0;
    let mut abs_sum = 0.0;
    let mut within05 = 0usize;
    let mut over25 = 0usize;
    let mut below22 = 0usize;
    let mut starts = 0.0;
    let mut gas_sum = 0.0;

    let mut w_win = [[0.0; 5]; 25];
    for j in 0..steps {
        let t = start + j;
        for k in 0..25 {
            let mut row = w[t + k];
            row[0] = (row[0] + temp_shift).clamp(-37.0, 18.0);
            row[3] *= forecast_solar_mult;
            row[4] *= forecast_solar_mult;
            w_win[k] = row;
        }
        let ctx = context(stamps[t], &w_win, schedule, tz_offset_hours);
        let pza_now = (pza_curve.eval(w_win[0][0]) - 0.1).floor();
        let was_on = s[3] > 0.5;

        let (raw_call, raw_cap) = eval_actor_any(
            model,
            s,
            ring[j % 6],
            w_win[0],
            ctx,
            obs,
            prev_cap,
            dwell,
            rls.safe_gain(),
            rls.safe_bias(),
            pza_now,
        );
        ring[j % 6] = s[0];

        let eff_cap = if use_pza {
            pza_preset_cap(raw_cap, w_win[0][0], raw_call, presets, pza_curve)
        } else if raw_call {
            raw_cap.clamp(30.0, 70.0)
        } else {
            0.0
        };
        let eff_call = eff_cap > 0.0 && raw_call;

        let before = s;
        // Realized plant solar can diverge from forecasted Open-Meteo solar (cloud-cover surprise).
        let mut met_plant = w[t + 1];
        met_plant[0] = (met_plant[0] + temp_shift).clamp(-37.0, 18.0);
        met_plant[3] *= plant_solar_mult;
        met_plant[4] *= plant_solar_mult;
        // Inject a midday SE solar pulse on overcast/winter archives so `unfc_sun` stays active
        // even when raw weather irradiance is zero.
        if unfc_sun_pulse_wm2 > 0.0 && w[t + 1][3] < 40.0 {
            let local_h = (stamps[t + 1] + (tz_offset_hours as i64) * 3600)
                .div_euclid(3600)
                .rem_euclid(24);
            if (10..=14).contains(&local_h) {
                met_plant[3] += unfc_sun_pulse_wm2;
            }
        }
        let (next_s, next_pipe) = step_delayed_2store(
            s,
            met_plant,
            eff_call,
            eff_cap,
            coef,
            gain,
            unmeasured_c_per_h / 6.0,
            response,
            pipe,
            retention,
        );
        s = next_s;
        pipe = next_pipe;
        obs = observer_update(obs, before[0], before[1], before[2], s[0], w_win[1], coef);
        rls.observe_step(stamps[t + 1], before, s, w_win[1], ctx[0], false, coef);

        let err = s[0] - ctx[0];
        if !s.iter().all(|v| v.is_finite()) || !err.is_finite() {
            return (
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            );
        }
        let st = if eff_call && !was_on { 1.0 } else { 0.0 };
        let ch = if eff_call && was_on { (eff_cap - prev_cap).abs() } else { 0.0 };
        let g = gas_energy_step(eff_call, s[4], s[0]);

        abs_sum += err.abs();
        bias_sum += err;
        if err.abs() <= 0.5 {
            within05 += 1;
        }
        if s[0] > 25.0 {
            over25 += 1;
        }
        if s[0] < 22.0 {
            below22 += 1;
        }
        starts += st;
        gas_sum += g;

        cost_sum += 1.9 * err.abs()
            + 2.4 * err * err
            + 2.4 * (err.abs() - 0.28).max(0.0)
            + 1.10 * st
            + 0.018 * ch
            + 7.0 * (s[0] - 24.48).max(0.0)
            + 38.0 * (s[0] - 24.85).max(0.0)
            + 3.5 * (22.30 - s[0]).max(0.0)
            + if raw_call {
                0.04 * (raw_cap - 60.0).max(0.0) + 0.008 * (raw_cap - 58.0).max(0.0).powi(2)
            } else {
                0.0
            }
            + 0.18 * (s[4] - 64.0).max(0.0)
            + gas_weight * g;

        dwell = if eff_call == was_on { dwell + 1 } else { 1 };
        prev_cap = eff_cap;
    }

    let nf = steps as f64;
    let starts_day = starts * (144.0 / nf);
    let excess_starts = (starts_day - 5.6).max(0.0);
    let loss = (cost_sum + 0.45 * bias_sum.abs()) / nf + 0.45 * excess_starts;
    (
        loss,
        abs_sum / nf,
        100.0 * (within05 as f64) / nf,
        starts_day,
        100.0 * (over25 as f64) / nf,
        100.0 * (below22 as f64) / nf,
        gas_sum / nf,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_model_suite(
    model: &ActorModel,
    stamps: &[i64],
    z: &ThermalGrid,
    w: &[[f64; 5]],
    coef: &[f64; 7],
    val_starts: &[usize],
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    presets: &[f64],
    gas_weight: f64,
) -> (ValidationSummary, f64) {
    struct ValScenario {
        name: &'static str,
        use_pza: bool,
        gain: f64,
        lag: f64,
        resp: f64,
        tshift: f64,
        forecast_sol: f64,
        plant_sol: f64,
        sun_pulse: f64,
        rdelta: f64,
        unmeasured: f64,
        warm_rls: Option<(f64, f64)>,
        is_oracle: bool,
    }
    // 12 physical validation scenarios:
    // - 10 non-oracle scenarios (nominal, cold ±22% gain, stale/wrong RLS safety check, continuous OT,
    //   floor lag, severe frost, frost+lag, bright sun, and unforecast midday cloud-break sunshine)
    // - 2 steady-state adapted RMA scenarios (lo_warm, hi_warm with non-zero unmeasured drift)
    let suite = [
        ValScenario { name: "nom",       use_pza: true,  gain: 1.00, lag:  0.0, resp: 0.88, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "lo",        use_pza: true,  gain: 0.78, lag:  0.0, resp: 0.88, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "hi",        use_pza: true,  gain: 1.22, lag:  0.0, resp: 0.88, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "lo_warm",   use_pza: true,  gain: 0.78, lag:  0.0, resp: 0.88, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured: -0.05, warm_rls: Some((0.80, -0.04)), is_oracle: true  },
        ValScenario { name: "hi_warm",   use_pza: true,  gain: 1.22, lag:  0.0, resp: 0.88, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.05, warm_rls: Some((1.20,  0.04)), is_oracle: true  },
        ValScenario { name: "stale_rls", use_pza: true,  gain: 1.00, lag:  0.0, resp: 0.88, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: Some((0.80,  0.12)), is_oracle: false },
        ValScenario { name: "cnt",       use_pza: false, gain: 1.00, lag:  0.0, resp: 0.88, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "lag",       use_pza: true,  gain: 1.00, lag: 40.0, resp: 0.58, tshift:   0.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "frost",     use_pza: true,  gain: 1.00, lag:  0.0, resp: 0.88, tshift: -24.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "fr_lag",    use_pza: true,  gain: 1.00, lag: 35.0, resp: 0.58, tshift: -24.0, forecast_sol: 1.0, plant_sol: 1.0, sun_pulse:   0.0, rdelta: 0.0, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "sun",       use_pza: true,  gain: 1.20, lag: 30.0, resp: 0.65, tshift:   0.0, forecast_sol: 1.4, plant_sol: 1.4, sun_pulse:   0.0, rdelta: 0.5, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
        ValScenario { name: "unfc_sun",  use_pza: true,  gain: 1.05, lag: 20.0, resp: 0.72, tshift:   0.0, forecast_sol: 0.4, plant_sol: 1.8, sun_pulse: 160.0, rdelta: 0.2, unmeasured:  0.00, warm_rls: None,               is_oracle: false },
    ];

    let mut cost_sum = 0.0;
    let mut cold_cost_sum = 0.0;
    let mut cold_runs = 0usize;
    let mut mae_sum = 0.0;
    let mut w05_sum = 0.0;
    let mut gas_sum = 0.0;
    let mut max_starts = 0.0f64;
    let mut frost_o25 = 0.0f64;
    let mut frost_b22 = 0.0f64;
    let mut total_runs = 0usize;

    for sc in suite {
        let mut sc_starts = 0.0;
        let mut sc_o25 = 0.0;
        let mut sc_b22 = 0.0;
        for &st in val_starts {
            let (loss, mae, w05, sd, o25, b22, gas) = eval_episode_single(
                model,
                stamps,
                z,
                w,
                coef,
                st,
                144,
                schedule,
                tz_offset_hours,
                pza_curve,
                presets,
                sc.use_pza,
                sc.gain,
                sc.lag,
                sc.resp,
                sc.tshift,
                sc.forecast_sol,
                sc.plant_sol,
                sc.sun_pulse,
                sc.rdelta,
                sc.unmeasured,
                sc.warm_rls,
                gas_weight,
            );
            if !(loss.is_finite()
                && mae.is_finite()
                && w05.is_finite()
                && sd.is_finite()
                && o25.is_finite()
                && b22.is_finite()
                && gas.is_finite())
            {
                return (
                    ValidationSummary {
                        mean_mae_c: f64::NAN,
                        mean_within_0_5_pct: f64::NAN,
                        max_starts_per_day: f64::NAN,
                        frost_over25_pct: f64::NAN,
                        frost_below22_pct: f64::NAN,
                        mean_gas_index: f64::NAN,
                        composite_cost: f64::NAN,
                    },
                    f64::NAN,
                );
            }
            cost_sum += loss;
            if !sc.is_oracle {
                cold_cost_sum += loss;
                cold_runs += 1;
            }
            mae_sum += mae;
            w05_sum += w05;
            gas_sum += gas;
            sc_starts += sd;
            sc_o25 += o25;
            sc_b22 += b22;
            total_runs += 1;
        }
        let k = val_starts.len().max(1) as f64;
        max_starts = max_starts.max(sc_starts / k);
        if sc.name == "frost" || sc.name == "fr_lag" {
            frost_o25 = frost_o25.max(sc_o25 / k);
            frost_b22 = frost_b22.max(sc_b22 / k);
        }
    }

    let nf = total_runs.max(1) as f64;
    let cold_nf = cold_runs.max(1) as f64;
    (
        ValidationSummary {
            mean_mae_c: round_digits(mae_sum / nf, 4),
            mean_within_0_5_pct: round_digits(w05_sum / nf, 1),
            max_starts_per_day: round_digits(max_starts, 2),
            frost_over25_pct: round_digits(frost_o25, 2),
            frost_below22_pct: round_digits(frost_b22, 2),
            mean_gas_index: round_digits(gas_sum / nf, 2),
            composite_cost: round_digits(cost_sum / nf, 5),
        },
        round_digits(cold_cost_sum / cold_nf, 5),
    )
}

/// Run full pure-Rust gated Offline-to-Online CEM retraining on chronological telemetry.
/// Returns `(RetrainReport, Option<ActorModel>)` where `Some(candidate)` is returned only if promoted.
#[allow(clippy::too_many_arguments)]
pub fn retrain_policy_v3(
    stamps: &[i64],
    z: &ThermalGrid,
    w: &[[f64; 5]],
    incumbent: &ActorModel,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    cfg: &RetrainConfig,
) -> Result<(RetrainReport, Option<ActorModel>)> {
    let n = z.len();
    if n < 640 || stamps.len() != n || w.len() < n + 25 || !z.is_well_formed(n) {
        return Err(ClimateError::Validation(
            "Need at least 640 sequential 10-min steps (~4.5 days) for gated RL retraining".into(),
        ));
    }
    let fallback_coef: [f64; 7] = incumbent
        .coef
        .as_slice()
        .try_into()
        .map_err(|_| ClimateError::Validation("Incumbent actor must have 7 plant coefs".into()))?;

    // Sort finite presets ascending once for exact downward tie-breaking parity
    let mut sorted_presets: Vec<f64> = cfg
        .presets
        .iter()
        .copied()
        .filter(|v| v.is_finite() && (LIMITS_V2.0..=LIMITS_V2.1).contains(v))
        .collect();
    sorted_presets.sort_by(|a, b| a.total_cmp(b));
    sorted_presets.dedup();

    // Trim leading empty NaN prefix (e.g., short archive padded to --days 30) before 75/25 split
    let first_valid = z
        .r
        .iter()
        .position(|v| v.is_finite())
        .unwrap_or(n);
    if n.saturating_sub(first_valid) < 640 {
        return Err(ClimateError::Validation(
            "Need at least 640 non-empty 10-min steps (~4.5 days) for gated RL retraining".into(),
        ));
    }
    // Strict chronological 75% train / 25% holdout validation split (zero leakage!)
    let cut = first_valid + (((n - first_valid) as f64) * 0.75) as usize;
    let fitted_coef = fit_plant_coef_ridge(z, w, cut, &fallback_coef);

    // Align simulated episode outdoor temperatures to the local thermometer frame used by
    // `fit_plant_coef_ridge` via a constant training-split median offset (preserves `weather_trend`).
    let mut air_diffs: Vec<f64> = (first_valid..cut)
        .filter_map(|i| {
            let a = z.air[i];
            let m = w[i][0];
            if a.is_finite() && m.is_finite() {
                Some(a - m)
            } else {
                None
            }
        })
        .collect();
    let median_air_offset = if air_diffs.len() >= 36 {
        air_diffs.sort_by(|a, b| a.total_cmp(b));
        air_diffs[air_diffs.len() / 2].clamp(-10.0, 10.0)
    } else {
        0.0
    };
    let w_sim: Vec<[f64; 5]> = w
        .iter()
        .map(|&row| {
            let mut r = row;
            if r[0].is_finite() {
                r[0] += median_air_offset;
            }
            r
        })
        .collect();

    // Collect valid 24h (144-step) episode start points:
    // Simulated rollouts only consume historical `z` at `start` (plus 12h dose wash-in
    // `start-71..=start` and 1h lag ring `start-6..=start`), while future steps are driven
    // by the simulated plant + weather `w_sim[start..=start+167]`. Checking `z.dhw == 0` only on
    // the initial boundary prevents daily household hot-water usage from discarding all days.
    let is_window_clean = |start: usize| -> bool {
        if start < 71 || start + 146 >= n || start + 168 >= w_sim.len() {
            return false;
        }
        // Full 12h dose wash-in for initial state_at(z, start)
        for i in (start - 71)..=start {
            if !z.dose[i].is_finite() || !(0.0..=60.0).contains(&z.dose[i]) {
                return false;
            }
        }
        // Continuous 600s timestamps across wash-in + 24h episode
        for i in (start - 70)..=(start + 145) {
            if stamps[i] - stamps[i - 1] != 600 {
                return false;
            }
        }
        // Clean non-DHW initial state & 1h lag ring (start-6..=start) with physical sensor bounds
        for i in (start - 6)..=start {
            if !z.r[i].is_finite()
                || !(15.0..=35.0).contains(&z.r[i])
                || !z.water[i].is_finite()
                || !(5.0..=80.0).contains(&z.water[i])
                || !(z.status[i] == 0.0 || z.status[i] == 1.0)
                || z.dhw[i] != 0.0
            {
                return false;
            }
            if i > start - 6 && (z.r[i] - z.r[i - 1]).abs() > 0.6 {
                return false;
            }
        }
        // Finite weather across full episode + 4h day-ahead context (start-6..=start+167)
        for row in &w_sim[(start - 6)..=(start + 167)] {
            if !row.iter().all(|v| v.is_finite()) {
                return false;
            }
        }
        true
    };

    let mut train_starts = Vec::new();
    let train_lo = first_valid.max(71);
    // Keep full 24h episode + 4h day-ahead context (168 steps) strictly before `cut` (zero val overlap)
    for i in train_lo..cut.saturating_sub(168) {
        if is_window_clean(i) {
            train_starts.push(i);
        }
    }
    let mut val_starts = Vec::new();
    let mut cursor = (cut + 6).max(71);
    while cursor + 146 < n {
        if is_window_clean(cursor) {
            val_starts.push(cursor);
            cursor += 144; // non-overlapping validation days
        } else {
            cursor += 6;
        }
    }
    if train_starts.is_empty() || val_starts.is_empty() {
        return Err(ClimateError::Validation(
            "Insufficient gap-free 24h windows for chronological train/val split".into(),
        ));
    }

    let warm = upgrade_v2_to_v3_init(incumbent)?;
    let spread_ask: [f64; 24] = [
        0.16, 0.14, 0.14, 0.10, 0.11, 0.14, 0.08, 0.08, 0.08, 0.15, 0.14, 0.22, 0.14, 0.09, 0.08,
        0.08, 0.05, 0.10, 0.08, 0.22, 0.18, 0.10, 0.20, 0.15,
    ];
    let spread_cap: [f64; 24] = [
        2.4, 2.4, 1.6, 0.8, 0.8, 2.4, 0.8, 0.8, 0.8, 1.6, 1.6, 2.4, 1.6, 0.8, 0.8, 0.8, 0.8, 1.2,
        1.2, 3.0, 1.8, 1.2, 2.0, 1.6,
    ];

    let mut bank: Vec<ActorModel> = Vec::new();
    let half = (cfg.pop_size / 2).max(2);
    let pop_n = 2 * half;
    let elite_k = (pop_n / 6).max(2);

    for &seed in &cfg.seeds {
        let mut rng = FastRng::new(seed);
        let mut mu_ask = warm.weights[0].clone();
        let mut mu_cap = warm.weights[1].clone();
        let mut sc_ask = spread_ask.map(|v| v * 0.72);
        let mut sc_cap = spread_cap.map(|v| v * 0.72);

        for r_idx in 0..cfg.rounds {
            // Sample mirrored antithetic population
            let mut pop_ask = Vec::with_capacity(pop_n);
            let mut pop_cap = Vec::with_capacity(pop_n);
            for _ in 0..half {
                let mut da = [0.0; 24];
                let mut dc = [0.0; 24];
                for d in 0..24 {
                    da[d] = rng.normal() * sc_ask[d];
                    dc[d] = rng.normal() * sc_cap[d];
                }
                let mut a_pos = vec![0.0; 24];
                let mut a_neg = vec![0.0; 24];
                let mut c_pos = vec![0.0; 24];
                let mut c_neg = vec![0.0; 24];
                for d in 0..24 {
                    a_pos[d] = mu_ask[d] + da[d];
                    a_neg[d] = mu_ask[d] - da[d];
                    c_pos[d] = mu_cap[d] + dc[d];
                    c_neg[d] = mu_cap[d] - dc[d];
                }
                pop_ask.push(a_pos);
                pop_cap.push(c_pos);
                pop_ask.push(a_neg);
                pop_cap.push(c_neg);
            }

            // Sample shared domain-randomized episode batch for low-variance comparison:
            // - 50% of episodes warm-start RLS near (gain, unmeasured) so RMA weights w[19..21]
            //   receive strong gradients right from hour 0, while 50% start cold to preserve transient safety.
            // - `plant_solar_mult` diverges from `forecast_solar_mult = 1.0` to train robustness to cloud errors.
            let mut ep_cfg = Vec::with_capacity(cfg.batch_episodes);
            for ep_idx in 0..cfg.batch_episodes {
                let st = train_starts[(rng.next_u64() as usize) % train_starts.len()];
                let gain = rng.uniform(0.74, 1.26);
                let unm = rng.uniform(-0.07, 0.06);
                let warm_rls = if ep_idx % 2 == 0 {
                    Some((
                        (gain * rng.uniform(0.95, 1.05)).clamp(GAIN_MIN, GAIN_MAX),
                        (unm + rng.uniform(-0.02, 0.02)).clamp(-BIAS_MAX, BIAS_MAX),
                    ))
                } else {
                    None
                };
                ep_cfg.push((
                    st,
                    rng.uniform01() < 0.72,           // use_pza
                    gain,
                    rng.uniform(1.0, 44.0),           // lag_min
                    rng.uniform(0.48, 0.96),          // response
                    rng.uniform(-26.0, 3.0),          // temp_shift
                    rng.uniform(0.55, 1.75),          // plant_solar_mult (unforecast solar error)
                    rng.uniform(-0.35, 0.35),         // room_delta
                    unm,
                    warm_rls,
                ));
            }

            let mut scores: Vec<(usize, f64)> = Vec::with_capacity(pop_n);
            for p_i in 0..pop_n {
                let cand = ActorModel {
                    version: 3,
                    features: FEATURES_V3.iter().map(|s| (*s).to_string()).collect(),
                    weights: vec![pop_ask[p_i].clone(), pop_cap[p_i].clone()],
                    coef: fitted_coef.to_vec(),
                    limits: Some(vec![LIMITS_V2.0, LIMITS_V2.1]),
                    step: Some(1),
                };
                let mut losses = Vec::with_capacity(ep_cfg.len());
                for &(st, use_pza, gain, lag, resp, tshift, plant_sol, rdelta, unm, warm_rls) in
                    &ep_cfg
                {
                    let (loss, _, _, _, _, _, _) = eval_episode_single(
                        &cand,
                        stamps,
                        z,
                        &w_sim,
                        &fitted_coef,
                        st,
                        144,
                        schedule,
                        tz_offset_hours,
                        pza_curve,
                        &sorted_presets,
                        use_pza,
                        gain,
                        lag,
                        resp,
                        tshift,
                        1.0,
                        plant_sol,
                        0.0,
                        rdelta,
                        unm,
                        warm_rls,
                        cfg.gas_weight,
                    );
                    losses.push(loss);
                }
                losses.sort_by(|a, b| a.total_cmp(b));
                let mean_l = losses.iter().sum::<f64>() / (losses.len() as f64);
                let q85 = losses[((losses.len() * 85) / 100).min(losses.len() - 1)];
                let sign_pen = if valid_weights_v3(&pop_ask[p_i], &pop_cap[p_i]) {
                    0.0
                } else {
                    5.0
                };
                scores.push((p_i, 0.78 * mean_l + 0.22 * q85 + sign_pen));
            }
            scores.sort_by(|a, b| a.1.total_cmp(&b.1));

            for d in 0..24 {
                let mean_a: f64 = scores[..elite_k].iter().map(|&(i, _)| pop_ask[i][d]).sum::<f64>()
                    / (elite_k as f64);
                let mean_c: f64 = scores[..elite_k].iter().map(|&(i, _)| pop_cap[i][d]).sum::<f64>()
                    / (elite_k as f64);
                let var_a: f64 = scores[..elite_k]
                    .iter()
                    .map(|&(i, _)| (pop_ask[i][d] - mean_a).powi(2))
                    .sum::<f64>()
                    / (elite_k as f64);
                let var_c: f64 = scores[..elite_k]
                    .iter()
                    .map(|&(i, _)| (pop_cap[i][d] - mean_c).powi(2))
                    .sum::<f64>()
                    / (elite_k as f64);
                mu_ask[d] = 0.3 * mu_ask[d] + 0.7 * mean_a;
                mu_cap[d] = 0.3 * mu_cap[d] + 0.7 * mean_c;
                sc_ask[d] = (0.5 * sc_ask[d] + 0.5 * var_a.sqrt()).max(0.06 * spread_ask[d]);
                sc_cap[d] = (0.5 * sc_cap[d] + 0.5 * var_c.sqrt()).max(0.06 * spread_cap[d]);
            }

            if (r_idx + 1) % 10 == 0 || r_idx + 1 == cfg.rounds {
                bank.push(ActorModel {
                    version: 3,
                    features: FEATURES_V3.iter().map(|s| (*s).to_string()).collect(),
                    weights: vec![
                        mu_ask.iter().map(|&v| round_digits(v, 6)).collect(),
                        mu_cap.iter().map(|&v| round_digits(v, 6)).collect(),
                    ],
                    coef: fitted_coef.to_vec(),
                    limits: Some(vec![LIMITS_V2.0, LIMITS_V2.1]),
                    step: Some(1),
                });
            }
        }
    }

    // Evaluate incumbent and all valid candidates on chronological holdout + stress suite
    let (inc_summary, inc_cold_cost) = validate_model_suite(
        incumbent,
        stamps,
        z,
        &w_sim,
        &fitted_coef,
        &val_starts,
        schedule,
        tz_offset_hours,
        pza_curve,
        &sorted_presets,
        cfg.gas_weight,
    );
    if !inc_summary.composite_cost.is_finite()
        || !inc_summary.mean_mae_c.is_finite()
        || !inc_cold_cost.is_finite()
    {
        return Err(ClimateError::Validation(
            "Incumbent validation produced non-finite metrics".into(),
        ));
    }

    let mut eligible_cnt = 0usize;
    let mut best_cand: Option<(ActorModel, ValidationSummary)> = None;
    for cand in &bank {
        if !is_valid_v3_model(cand) {
            continue;
        }
        eligible_cnt += 1;
        let (summary, cand_cold_cost) = validate_model_suite(
            cand,
            stamps,
            z,
            &w_sim,
            &fitted_coef,
            &val_starts,
            schedule,
            tz_offset_hours,
            pza_curve,
            &sorted_presets,
            cfg.gas_weight,
        );
        let passes_hard = summary.composite_cost.is_finite()
            && summary.mean_mae_c.is_finite()
            && summary.mean_within_0_5_pct.is_finite()
            && summary.max_starts_per_day.is_finite()
            && summary.frost_over25_pct.is_finite()
            && summary.frost_below22_pct.is_finite()
            && summary.mean_gas_index.is_finite()
            && cand_cold_cost.is_finite()
            && cand_cold_cost <= inc_cold_cost * 1.005
            && summary.frost_over25_pct <= 0.0
            && summary.frost_below22_pct <= 0.10
            && summary.max_starts_per_day <= cfg.max_starts_per_day;
        if !passes_hard {
            continue;
        }
        let better = match &best_cand {
            None => true,
            Some((_, prev)) => summary.composite_cost < prev.composite_cost,
        };
        if better {
            best_cand = Some((cand.clone(), summary));
        }
    }

    let Some((winner, cand_summary)) = best_cand else {
        return Ok((
            RetrainReport {
                promoted: false,
                gate_reason: "No candidate cleared all hard safety gates (sign invariants, 0% frost >25C, starts cap)".into(),
                train_steps: cut.saturating_sub(first_valid),
                val_days: val_starts.len(),
                candidates_evaluated: bank.len(),
                candidates_eligible: eligible_cnt,
                fitted_coef,
                incumbent: inc_summary.clone(),
                candidate: inc_summary,
                improvement_pct: 0.0,
            },
            None,
        ));
    };

    let imp_pct = if inc_summary.composite_cost > 1e-9 {
        100.0 * (inc_summary.composite_cost - cand_summary.composite_cost) / inc_summary.composite_cost
    } else {
        0.0
    };
    let promoted = imp_pct >= cfg.min_improvement_pct;
    let gate_reason = if promoted {
        format!(
            "PASSED all gates: composite cost improved by {:.2}% (MAE {:.4} -> {:.4} C, frost >25C = 0.00%, max starts = {:.2}/d)",
            imp_pct, inc_summary.mean_mae_c, cand_summary.mean_mae_c, cand_summary.max_starts_per_day
        )
    } else {
        format!(
            "Kept incumbent: candidate passed safety gates but improvement {:.2}% < required {:.2}%",
            imp_pct, cfg.min_improvement_pct
        )
    };

    let report = RetrainReport {
        promoted,
        gate_reason,
        train_steps: cut.saturating_sub(first_valid),
        val_days: val_starts.len(),
        candidates_evaluated: bank.len(),
        candidates_eligible: eligible_cnt,
        fitted_coef,
        incumbent: inc_summary,
        candidate: cand_summary,
        improvement_pct: round_digits(imp_pct, 2),
    };
    Ok((report, if promoted { Some(winner) } else { None }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_coef() -> [f64; 7] {
        [0.05, 0.36, 0.08, 0.16, 0.54, 0.10, 0.04]
    }

    #[test]
    fn rls_recovers_gain_drift_and_rejects_dhw_glitches() {
        let coef = test_coef();
        let mut rls = OnlinePlantRls::new();
        let mut s = [23.2, 18.0, 18.0, 1.0, 52.0];
        let met = [-18.0, 8.0, 40.0, 0.0, 0.0];

        // Simulate 72 hours (432 bins) with true heating gain = 0.80x
        for step in 0..432 {
            let stamp = 1_768_000_000 + (step as i64) * 600;
            let (next_s, _) =
                step_delayed_2store(s, met, true, 52.0, &coef, 0.80, 0.0, 0.88, s[1], 0.0);
            // Inject one huge DHW glitch at step 50 that must be rejected!
            if step == 50 {
                let mut bad = next_s;
                bad[0] += 3.5;
                rls.observe_step(stamp, s, bad, met, 24.0, true, &coef);
            } else {
                rls.observe_step(stamp, s, next_s, met, 24.0, false, &coef);
            }
            s = next_s;
        }
        assert!(rls.hours_heating >= 65, "hours_heating={}", rls.hours_heating);
        assert!(rls.skipped_dirty >= 1);
        assert!(
            (rls.safe_gain() - 0.80).abs() < 0.05,
            "expected gain_hat near 0.80, got {}",
            rls.safe_gain()
        );
        assert!(rls.is_sane());
    }

    #[test]
    fn rls_recovers_idle_bias_idempotency_and_corrupt_fallback() {
        let coef = test_coef();
        let mut rls = OnlinePlantRls::new();
        let mut s = [23.5, 0.0, 0.0, 0.0, 26.0];
        let met = [-5.0, 4.0, 50.0, 0.0, 0.0];

        // Simulate 48 idle hours with +0.14 °C/h unmeasured internal heat gain
        for step in 0..288 {
            let stamp = 1_768_100_000 + (step as i64) * 600;
            let (mut next_s, _) =
                step_delayed_2store(s, met, false, 0.0, &coef, 1.0, 0.0, 0.88, 0.0, 0.0);
            next_s[0] += 0.14 / 6.0;
            rls.observe_step(stamp, s, next_s, met, 23.0, false, &coef);
            // Duplicate stamp must be strictly idempotent
            rls.observe_step(stamp, s, next_s, met, 23.0, false, &coef);
            s = next_s;
        }
        assert_eq!(rls.hours_idle, 48);
        assert_eq!(rls.hours_heating, 0);
        assert!(
            rls.safe_bias() > 0.05 && rls.safe_bias() < 0.20,
            "expected positive bias_hat, got {}",
            rls.safe_bias()
        );

        let dir = std::env::temp_dir().join(format!(
            "ml_climate_rls_test_{}_{}",
            std::process::id(),
            crate::config::unix_now()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        rls.save_atomic(&dir).unwrap();
        let loaded = OnlinePlantRls::load_or_default(&dir);
        assert_eq!(loaded.hours_idle, 48);
        assert!((loaded.safe_bias() - rls.safe_bias()).abs() < 1e-12);

        // Corrupt JSON must fail closed to safe defaults
        std::fs::write(dir.join(ONLINE_RL_STATE_FILE), b"{not-valid-json").unwrap();
        let fallback = OnlinePlantRls::load_or_default(&dir);
        assert_eq!(fallback.safe_gain(), 1.0);
        assert_eq!(fallback.safe_bias(), 0.0);
        assert_eq!(fallback.hours_idle, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eval_policy_v3_and_rls_match_python_reference() {
        let w_ask = [
            -0.08, -1.35, -0.45, -0.18, -0.32, 0.25, 0.06, -0.05, 0.42, -0.28, 0.12, 0.35, 0.15,
            0.08, -0.04, -0.06, -0.02, -0.10, -0.05, 0.48, -0.30, 0.04, -0.22, 0.36,
        ];
        let w_cap = [
            45.5, -7.8, -2.1, -1.4, -1.9, 6.2, 1.3, -0.8, 0.5, -1.7, 0.9, 2.2, 1.1, 0.6, -0.4,
            -0.9, -0.3, -1.1, -0.4, 7.5, -3.2, 1.2, -1.8, 2.6,
        ];
        let met = [-11.4, 14.2, 60.0, 45.0, 12.0];
        let ctx = [23.0, 23.0, 24.0, 24.0, 24.0, -2.3, 60.0, 15.0];

        // Ramp-clamped active heat (46 + 4 = 50)
        let (on1, cap1) = eval_policy_v3(
            &w_ask,
            &w_cap,
            [22.64, 14.5, 11.2, 1.0, 44.2],
            22.76,
            met,
            ctx,
            -0.06,
            46.0,
            4,
            0.82,
            -0.09,
            51.0,
        );
        assert!(on1 && (cap1 - 50.0).abs() < 1e-9);

        // Fresh start (unclamped raw 24-feature dot product -> 64.0)
        let (on2, cap2) = eval_policy_v3(
            &w_ask,
            &w_cap,
            [22.64, 14.5, 11.2, 0.0, 44.2],
            22.76,
            met,
            ctx,
            -0.06,
            46.0,
            4,
            0.82,
            -0.09,
            51.0,
        );
        assert!(on2 && (cap2 - 64.0).abs() < 1e-9);

        // Warm room + high gain + positive bias -> pause
        let (on3, cap3) = eval_policy_v3(
            &w_ask,
            &w_cap,
            [23.62, 18.0, 16.0, 1.0, 48.0],
            23.5,
            met,
            ctx,
            0.10,
            46.0,
            4,
            1.20,
            0.12,
            51.0,
        );
        assert!(!on3 && cap3 == 0.0);

        // NaN input must fail closed
        let (on_nan, cap_nan) = eval_policy_v3(
            &w_ask,
            &w_cap,
            [f64::NAN, 14.5, 11.2, 1.0, 44.2],
            22.76,
            met,
            ctx,
            -0.06,
            46.0,
            1,
            0.82,
            -0.09,
            51.0,
        );
        assert!(!on_nan && cap_nan.is_nan());

        // Exact 12-decimal RLS update parity with Python
        let mut rls = OnlinePlantRls::new();
        rls.apply_hour_block(0.62, -0.41, 0.09);
        assert!((rls.gain_hat - 0.996948868949).abs() < 1e-10);
        assert!((rls.p_gain - 0.041009825954).abs() < 1e-10);
        assert!((rls.bias_hat - 0.0).abs() < 1e-12);
        rls.apply_hour_block(0.05, -0.38, -0.22);
        assert!((rls.gain_hat - 0.996948868949).abs() < 1e-10);
        assert!((rls.bias_hat - 0.001730144867).abs() < 1e-10);
        assert!((rls.p_bias - 0.015706806283).abs() < 1e-10);
    }

    #[test]
    fn retrain_policy_v3_end_to_end_gate_check() {
        let coef = test_coef();
        let total_steps = 12 * 144;
        let base_ts = 1_768_000_000i64;
        let stamps: Vec<i64> = (0..total_steps).map(|i| base_ts + (i as i64) * 600).collect();
        let mut w = Vec::with_capacity(total_steps + 36);
        for i in 0..(total_steps + 36) {
            let h = (i as f64) / 6.0;
            let air = -9.0 + 4.0 * (h * std::f64::consts::TAU / 24.0).sin();
            w.push([air, 7.0, 50.0, 0.0, 0.0]);
        }
        let mut z = ThermalGrid {
            r: Vec::with_capacity(total_steps),
            air: Vec::with_capacity(total_steps),
            u: vec![23.0; total_steps],
            b: vec![20.0; total_steps],
            status: Vec::with_capacity(total_steps),
            duty: Vec::with_capacity(total_steps),
            dose: Vec::with_capacity(total_steps),
            water: Vec::with_capacity(total_steps),
            cs: Vec::with_capacity(total_steps),
            call: Vec::with_capacity(total_steps),
            dhw: vec![0.0; total_steps],
            lit: Vec::with_capacity(total_steps),
            pza: Vec::with_capacity(total_steps),
        };
        let pza = PzaCurve::default();
        let mut s = [23.0, 10.0, 10.0, 0.0, 32.0];
        for i in 0..total_steps {
            let call = s[0] < 23.0 || (s[3] > 0.5 && s[0] < 23.4);
            let cap = if call { 46.0 } else { 0.0 };
            let (ns, _) = step_delayed_2store(s, w[i], call, cap, &coef, 1.0, 0.0, 0.88, s[1], 0.0);
            s = ns;
            let dose = if call { (s[4] - s[0]).max(0.0) } else { 0.0 };
            z.r.push(s[0]);
            z.air.push(w[i][0]);
            z.status.push(s[3]);
            z.duty.push(s[3]);
            z.dose.push(dose);
            z.water.push(s[4]);
            z.cs.push(if call { cap } else { f64::NAN });
            z.call.push(s[3]);
            z.lit.push(s[3]);
            z.pza.push(pza.eval(w[i][0]));
        }
        let mut w_ask = vec![0.0; 19];
        let mut w_cap = vec![0.0; 19];
        w_ask[0] = -0.15;
        w_ask[1] = -1.6;
        w_ask[2] = -0.4;
        w_ask[4] = -0.25;
        w_ask[5] = 0.25;
        w_ask[9] = -0.25;
        w_cap[0] = 45.0;
        w_cap[1] = -8.0;
        w_cap[2] = -2.0;
        w_cap[3] = -1.0;
        w_cap[4] = -1.5;
        w_cap[5] = 5.5;
        w_cap[9] = -1.5;
        let inc = ActorModel {
            version: 2,
            features: crate::models::direct_actor::FEATURES_V2
                .iter()
                .map(|s| s.to_string())
                .collect(),
            limits: Some(vec![30.0, 70.0]),
            step: Some(1),
            weights: vec![w_ask, w_cap],
            coef: coef.to_vec(),
        };
        let cfg = RetrainConfig {
            rounds: 4,
            pop_size: 12,
            batch_episodes: 4,
            seeds: vec![479],
            gas_weight: 0.002,
            min_improvement_pct: 0.5,
            max_starts_per_day: 7.0,
            presets: vec![36.0, 40.0, 44.0, 48.0, 50.0, 56.0],
        };
        let sched = [23.0; 24];
        let (rep, cand) =
            retrain_policy_v3(&stamps, &z, &w, &inc, &sched, 3, &pza, &cfg).unwrap();
        assert!(rep.candidates_evaluated >= 1);
        assert!(rep.incumbent.mean_mae_c.is_finite());
        if rep.promoted {
            let m = cand.expect("promoted report must include candidate");
            assert!(is_valid_v3_model(&m));
        }
    }

    #[test]
    fn gas_energy_rewards_lower_condensing_flow_temp() {
        assert_eq!(gas_energy_step(false, 56.0, 24.0), 0.0);
        let e36 = gas_energy_step(true, 36.0, 24.0);
        let e48 = gas_energy_step(true, 48.0, 24.0);
        let e56 = gas_energy_step(true, 56.0, 24.0);
        assert!(e36 < e48 && e48 < e56);
        // Per degree of (flow - room), 56C has strictly worse efficiency than 36C
        assert!(e56 / (56.0 - 24.0) > e36 / (36.0 - 24.0));
    }

    #[test]
    fn v3_policy_respects_physical_sign_barriers_and_gain_adaptation() {
        let mut w_ask = vec![0.0; 24];
        let mut w_cap = vec![0.0; 24];
        w_ask[0] = -0.05;
        w_ask[1] = -1.2;
        w_ask[2] = -0.4;
        w_ask[4] = -0.25;
        w_ask[5] = 0.3;
        w_ask[9] = -0.2;
        w_ask[19] = 0.5; // lower gain -> ask more
        w_cap[0] = 46.0;
        w_cap[1] = -8.0;
        w_cap[2] = -2.0;
        w_cap[3] = -1.0;
        w_cap[4] = -1.5;
        w_cap[5] = 6.0;
        w_cap[9] = -1.5;
        w_cap[19] = 8.0; // lower gain -> raise supply

        assert!(valid_weights_v3(&w_ask, &w_cap));
        // Flipping error feedback positive must fail physical sign barrier
        let mut bad_ask = w_ask.clone();
        bad_ask[1] = 0.5;
        assert!(!valid_weights_v3(&bad_ask, &w_cap));

        let s = [23.6, 12.0, 12.0, 1.0, 44.0];
        let met = [-12.0, 8.0, 50.0, 0.0, 0.0];
        let ctx = [24.0, 24.0, 24.0, 24.0, 24.0, 0.0, 0.0, 0.0];
        let (on_nom, cap_nom) = eval_policy_v3(&w_ask, &w_cap, s, 23.6, met, ctx, 0.0, 44.0, 4, 1.0, 0.0, 52.0);
        let (on_weak, cap_weak) = eval_policy_v3(&w_ask, &w_cap, s, 23.6, met, ctx, 0.0, 44.0, 4, 0.78, 0.0, 52.0);
        assert!(on_nom && on_weak);
        assert!(cap_weak >= cap_nom, "weaker plant gain must request >= supply ({cap_weak} vs {cap_nom})");
    }

    #[test]
    fn rls_is_sane_rejects_corrupt_ring_prunes_24h_and_excludes_dhw_gas() {
        let coef = test_coef();
        let mut rls = OnlinePlantRls::new();
        let s0 = [23.0, 12.0, 10.0, 0.0, 34.0];
        let s1 = [23.1, 14.0, 11.0, 1.0, 48.0];
        let met = [-10.0, 6.0, 40.0, 0.0, 0.0];

        // DHW active step must record 0 space-heating gas and 0 space-heating starts
        rls.observe_step(1_768_000_000, s0, s1, met, 23.0, true, &coef);
        assert_eq!(rls.gas_index_total, 0.0);
        assert_eq!(rls.ring_24h.len(), 1);
        assert_eq!(rls.ring_24h[0].gas, 0.0);
        assert!(!rls.ring_24h[0].started);

        // Next step >24h later must prune the stale ring entry by timestamp
        rls.observe_step(1_768_000_000 + 90_000, s0, s1, met, 23.0, false, &coef);
        assert_eq!(rls.ring_24h.len(), 1);
        assert!(rls.ring_24h[0].gas > 0.0);
        assert!(rls.ring_24h[0].started);

        // Huge corrupted ring entry or overflowed gas_index_total must fail is_sane()
        let mut bad = rls.clone();
        bad.gas_index_total = f64::MAX;
        assert!(!bad.is_sane());

        let mut bad_ring = rls.clone();
        bad_ring.ring_24h[0].gas = 9999.0;
        assert!(!bad_ring.is_sane());

        let mut bad_ver = rls.clone();
        bad_ver.version = 2;
        assert!(!bad_ver.is_sane());
    }

    #[test]
    fn pza_preset_cap_matches_python_and_zont_mild_cutoff() {
        let pza = PzaCurve::default();
        let presets = [36.0, 40.0, 44.0, 48.0, 50.0, 56.0];
        // Mild outdoor +15 C -> pza = 26.5 -> floor(26.4) = 26 < lowest preset 36 -> must return 0.0
        assert_eq!(pza_preset_cap(40.0, 15.0, true, &presets, &pza), 0.0);
        // Requested cap 29 C (< 36 - 6) -> must return 0.0
        assert_eq!(pza_preset_cap(29.0, -10.0, true, &presets, &pza), 0.0);
        // Exact tie at 42.0 between 40 and 44 must break downward to 40.0
        assert_eq!(pza_preset_cap(42.0, -10.0, true, &presets, &pza), 40.0);
    }

    #[test]
    fn retrain_rejects_dose_washin_nans_and_fits_non_negative_coefs() {
        let coef = test_coef();
        let total_steps = 12 * 144;
        let base_ts = 1_768_000_000i64;
        let stamps: Vec<i64> = (0..total_steps).map(|i| base_ts + (i as i64) * 600).collect();
        let mut w = Vec::with_capacity(total_steps + 36);
        for i in 0..(total_steps + 36) {
            let h = (i as f64) / 6.0;
            let air = -9.0 + 4.0 * (h * std::f64::consts::TAU / 24.0).sin();
            w.push([air, 7.0, 50.0, 0.0, 0.0]);
        }
        let mut z = ThermalGrid {
            r: Vec::with_capacity(total_steps),
            air: Vec::with_capacity(total_steps),
            u: vec![23.0; total_steps],
            b: vec![20.0; total_steps],
            status: Vec::with_capacity(total_steps),
            duty: Vec::with_capacity(total_steps),
            dose: Vec::with_capacity(total_steps),
            water: Vec::with_capacity(total_steps),
            cs: Vec::with_capacity(total_steps),
            call: Vec::with_capacity(total_steps),
            dhw: vec![0.0; total_steps],
            lit: Vec::with_capacity(total_steps),
            pza: Vec::with_capacity(total_steps),
        };
        let pza = PzaCurve::default();
        let mut s = [23.0, 10.0, 10.0, 0.0, 32.0];
        for i in 0..total_steps {
            let call = s[0] < 23.0 || (s[3] > 0.5 && s[0] < 23.4);
            let cap = if call { 46.0 } else { 0.0 };
            let (ns, _) = step_delayed_2store(s, w[i], call, cap, &coef, 1.0, 0.0, 0.88, s[1], 0.0);
            s = ns;
            let dose = if call { (s[4] - s[0]).max(0.0) } else { 0.0 };
            z.r.push(s[0]);
            z.air.push(w[i][0]);
            z.status.push(s[3]);
            z.duty.push(s[3]);
            z.dose.push(dose);
            z.water.push(s[4]);
            z.cs.push(if call { cap } else { f64::NAN });
            z.call.push(s[3]);
            z.lit.push(s[3]);
            z.pza.push(pza.eval(w[i][0]));
        }

        // Inject dose NaN right inside [cut-20] wash-in zone so naive window check would poison slow store!
        let cut = (total_steps * 3) / 4;
        z.dose[cut - 20] = f64::NAN;
        // Also inject a leading empty NaN prefix (first 2 days) to verify prefix-trimming split!
        for i in 0..288 {
            z.r[i] = f64::NAN;
            z.dose[i] = f64::NAN;
        }

        let fitted = fit_plant_coef_ridge(&z, &w, cut, &coef);
        assert!(fitted.iter().all(|v| v.is_finite()));
        for k in 1..7 {
            assert!(fitted[k] >= 0.0, "coef[{k}] must be non-negative, got {}", fitted[k]);
        }

        let mut w_ask = vec![0.0; 19];
        let mut w_cap = vec![0.0; 19];
        w_ask[0] = -0.15;
        w_ask[1] = -1.6;
        w_ask[2] = -0.4;
        w_ask[4] = -0.25;
        w_ask[5] = 0.25;
        w_ask[9] = -0.25;
        w_cap[0] = 45.0;
        w_cap[1] = -8.0;
        w_cap[2] = -2.0;
        w_cap[3] = -1.0;
        w_cap[4] = -1.5;
        w_cap[5] = 5.5;
        w_cap[9] = -1.5;
        let inc = ActorModel {
            version: 2,
            features: crate::models::direct_actor::FEATURES_V2
                .iter()
                .map(|s| s.to_string())
                .collect(),
            limits: Some(vec![30.0, 70.0]),
            step: Some(1),
            weights: vec![w_ask, w_cap],
            coef: coef.to_vec(),
        };
        let cfg = RetrainConfig {
            rounds: 4,
            pop_size: 12,
            batch_episodes: 4,
            seeds: vec![479],
            gas_weight: 0.002,
            min_improvement_pct: 0.5,
            max_starts_per_day: 7.0,
            presets: vec![56.0, 36.0, 48.0, 40.0, 50.0, 44.0], // intentionally unsorted!
        };
        let sched = [23.0; 24];
        let (rep, _) =
            retrain_policy_v3(&stamps, &z, &w, &inc, &sched, 3, &pza, &cfg).unwrap();
        assert!(rep.incumbent.composite_cost.is_finite());
        assert!(rep.candidate.composite_cost.is_finite());
        assert!(rep.fitted_coef[3] >= 0.0 && rep.fitted_coef[4] >= 0.0);
    }

    #[test]
    fn forecast_scenarios_separates_rl_native_and_no_heat_and_rejects_nan() {
        let coef = [0.002, 0.036, 0.004, 0.014, 0.015, 0.012, 0.005];
        let mut w_ask = vec![0.0; 19];
        let mut w_cap = vec![0.0; 19];
        w_ask[0] = -0.15;
        w_ask[1] = -2.0;
        w_cap[0] = 46.0;
        w_cap[1] = -8.0;
        let actor = ActorModel {
            version: 2,
            features: crate::models::direct_actor::FEATURES_V2
                .iter()
                .map(|s| s.to_string())
                .collect(),
            limits: Some(vec![30.0, 70.0]),
            step: Some(1),
            weights: vec![w_ask, w_cap],
            coef: coef.to_vec(),
        };
        let pza = PzaCurve::default();
        let sched = [23.5; 24];
        let w_cold = [[-16.0, 6.0, 80.0, 0.0, 0.0]; 37];
        let s0 = [22.9, 6.0, 6.0, 0.0, 32.0];
        let ring = [23.0; 6];
        let rls = OnlinePlantRls::new();
        let presets = [36.0, 40.0, 44.0, 48.0, 50.0, 56.0];

        let sc = forecast_scenarios(
            1_767_225_600,
            s0,
            ring,
            &w_cold,
            &actor,
            &coef,
            Some(&rls),
            0.0,
            0.0,
            3,
            0.2,
            &sched,
            3,
            &pza,
            &presets,
        )
        .expect("valid forecast_scenarios");
        assert_eq!(sc.hours, [1, 2, 3, 4, 5, 6]);
        assert!(sc.rl.iter().all(|v| v.is_finite()));
        assert!(sc.native.iter().all(|v| v.is_finite()));
        assert!(sc.no_heat.iter().all(|v| v.is_finite()));
        assert!(sc.rl_heat_min_6h > 0, "cold room below goal must schedule RL heat");
        assert!(sc.rl_gas_6h > 0.0 && sc.rl_gas_6h.is_finite());
        assert!(sc.rl_starts_6h >= 1);
        assert!(sc.native_gas_6h >= 0.0 && sc.native_gas_6h.is_finite());
        assert!(
            sc.no_heat[5] < sc.rl[5],
            "passive cooling ({}) must end colder than RL ({})",
            sc.no_heat[5],
            sc.rl[5]
        );
        // NaN state fails closed to None
        assert!(forecast_scenarios(
            1_767_225_600,
            [f64::NAN, 6.0, 6.0, 0.0, 32.0],
            ring,
            &w_cold,
            &actor,
            &coef,
            Some(&rls),
            0.0,
            0.0,
            3,
            0.2,
            &sched,
            3,
            &pza,
            &presets,
        )
        .is_none());
    }

    #[test]
    fn rls_history_caps_at_72_and_retrain_history_roundtrips() {
        let mut rls = OnlinePlantRls::new();
        for i in 0..85i64 {
            rls.apply_hour_block_at(1_767_225_600 + i * 3600, 0.4, -0.1, 0.35);
        }
        assert_eq!(rls.history.len(), MAX_RLS_HISTORY);
        assert!(rls.is_sane());
        assert_eq!(rls.history.back().unwrap().kind, "heat");

        let dir = std::env::temp_dir().join(format!(
            "ml_climate_retrain_hist_{}_{}",
            std::process::id(),
            crate::config::unix_now()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..15i64 {
            append_retrain_history_atomic(
                &dir,
                RetrainHistoryEntry {
                    at: 1_767_225_600 + i * 86_400,
                    promoted: i == 14,
                    gate_passed: i >= 10,
                    promote_requested: i == 14,
                    weather_coverage_pct: 82.5,
                    train_steps: 2400,
                    val_days: 7,
                    incumbent_mae_c: 0.31,
                    candidate_mae_c: 0.28,
                    incumbent_w05_pct: 86.0,
                    candidate_w05_pct: 91.0,
                    candidate_frost_over25_pct: 0.0,
                    candidate_max_starts_day: 4.5,
                    improvement_pct: 2.4,
                    gate_reason: "OK".into(),
                },
            )
            .unwrap();
        }
        let loaded = load_retrain_history(&dir);
        assert_eq!(loaded.len(), MAX_RETRAIN_HISTORY);
        assert!(loaded.last().unwrap().promoted);
        assert!(loaded.last().unwrap().gate_passed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn retrain_survives_daily_dhw_pulses_and_rls_guards_sun_and_decay_tail() {
        let coef = test_coef();
        let total_steps = 12 * 144;
        let base_ts = 1_768_000_000i64;
        let stamps: Vec<i64> = (0..total_steps).map(|i| base_ts + (i as i64) * 600).collect();
        let mut w = Vec::with_capacity(total_steps + 36);
        for i in 0..(total_steps + 36) {
            let h = (i as f64) / 6.0;
            let air = -10.0 + 3.0 * (h * std::f64::consts::TAU / 24.0).sin();
            let sun = (h % 24.0 - 9.0).clamp(0.0, 6.0) * 30.0;
            w.push([air, 6.0, 40.0, sun, sun * 0.3]);
        }
        let mut z = ThermalGrid {
            r: Vec::with_capacity(total_steps),
            air: Vec::with_capacity(total_steps),
            u: vec![23.5; total_steps],
            b: vec![20.0; total_steps],
            status: Vec::with_capacity(total_steps),
            duty: Vec::with_capacity(total_steps),
            dose: Vec::with_capacity(total_steps),
            water: Vec::with_capacity(total_steps),
            cs: Vec::with_capacity(total_steps),
            call: Vec::with_capacity(total_steps),
            dhw: vec![0.0; total_steps],
            lit: Vec::with_capacity(total_steps),
            pza: Vec::with_capacity(total_steps),
        };
        let pza = PzaCurve::default();
        let mut s = [23.5, 10.0, 10.0, 0.0, 32.0];
        for i in 0..total_steps {
            let call = s[0] < 23.3 || (s[3] > 0.5 && s[0] < 23.7);
            let cap = if call { 46.0 } else { 0.0 };
            let (ns, _) = step_delayed_2store(s, w[i], call, cap, &coef, 1.0, 0.0, 0.88, s[1], 0.0);
            s = ns;
            let dose = if call { (s[4] - s[0]).max(0.0) } else { 0.0 };
            z.r.push(s[0]);
            z.air.push(w[i][0] - 2.5); // realistic -2.5 C local outdoor sensor offset
            z.status.push(s[3]);
            z.duty.push(s[3]);
            z.dose.push(dose);
            z.water.push(s[4]);
            z.cs.push(if call { cap } else { f64::NAN });
            z.call.push(s[3]);
            z.lit.push(s[3]);
            z.pza.push(pza.eval(w[i][0]));
            // Realistic household hot water pulse every 6 hours (36 steps) — previously broke retrain!
            if i % 36 == 18 {
                z.dhw[i] = 1.0;
            }
        }
        let mut w_ask = vec![0.0; 19];
        let mut w_cap = vec![0.0; 19];
        w_ask[0] = -0.15;
        w_ask[1] = -1.6;
        w_ask[2] = -0.4;
        w_ask[4] = -0.25;
        w_ask[5] = 0.25;
        w_ask[9] = -0.25;
        w_cap[0] = 45.0;
        w_cap[1] = -8.0;
        w_cap[2] = -2.0;
        w_cap[3] = -1.0;
        w_cap[4] = -1.5;
        w_cap[5] = 5.5;
        w_cap[9] = -1.5;
        let inc = ActorModel {
            version: 2,
            features: crate::models::direct_actor::FEATURES_V2
                .iter()
                .map(|s| s.to_string())
                .collect(),
            limits: Some(vec![30.0, 70.0]),
            step: Some(1),
            weights: vec![w_ask, w_cap],
            coef: coef.to_vec(),
        };
        let cfg = RetrainConfig {
            rounds: 2,
            pop_size: 8,
            batch_episodes: 4,
            seeds: vec![479],
            gas_weight: 0.002,
            min_improvement_pct: 0.5,
            max_starts_per_day: 7.0,
            presets: vec![36.0, 40.0, 44.0, 48.0, 50.0, 56.0],
        };
        let sched = [23.5; 24];
        let (rep, _) = retrain_policy_v3(&stamps, &z, &w, &inc, &sched, 3, &pza, &cfg)
            .expect("retrain must succeed despite daily 6-hourly DHW pulses");
        assert!(rep.candidates_evaluated >= 1);

        // 2. RLS decaying slab tail (calls == 0, h_1h ~ 0.18 in old (0.12, 0.25) dead zone) -> routes to bias_hat!
        let mut rls_tail = OnlinePlantRls::new();
        let met_night = [-8.0, 5.0, 80.0, 0.0, 0.0];
        let mut st = [23.5, 6.5, 7.0, 0.0, 30.0];
        for step in 0..6 {
            let (mut ns, _) =
                step_delayed_2store(st, met_night, false, 0.0, &coef, 1.0, 0.0, 0.88, 0.0, 0.0);
            ns[0] += 0.12 / 6.0;
            rls_tail.observe_step(base_ts + (step as i64) * 600, st, ns, met_night, 23.5, false, &coef);
            st = ns;
        }
        assert_eq!(rls_tail.hours_heating, 0);
        assert_eq!(rls_tail.hours_idle, 1, "boiler-off decaying tail must update bias_hat");
        assert!(rls_tail.bias_hat > 0.0);

        // 3. Bright sunny afternoon (SE+NW = 300 >= 200 W/m^2) with boiler ON must SKIP cleanly
        //    (neither gain_hat nor bias_hat may be cross-contaminated!).
        let mut rls_sun = OnlinePlantRls::new();
        let met_sun = [-4.0, 4.0, 20.0, 240.0, 60.0];
        let mut st2 = [23.5, 16.0, 14.0, 1.0, 48.0];
        for step in 0..6 {
            let (mut ns, _) =
                step_delayed_2store(st2, met_sun, true, 48.0, &coef, 0.80, 0.0, 0.88, st2[1], 0.0);
            ns[0] += 0.25 / 6.0; // unforecast extra sun warming
            rls_sun.observe_step(base_ts + (step as i64) * 600, st2, ns, met_sun, 23.5, false, &coef);
            st2 = ns;
        }
        assert_eq!(
            rls_sun.hours_heating, 0,
            "strong solar hour must not corrupt boiler gain_hat"
        );
        assert_eq!(
            rls_sun.hours_idle, 0,
            "active sunny heating must skip cleanly without leaking gain error into bias_hat"
        );
        assert_eq!(rls_sun.gain_hat, 1.0);
        assert_eq!(rls_sun.bias_hat, 0.0);

        // 3b. Overcast/diffuse winter midday (SE+NW = 130 < 200 W/m^2) still updates gain_hat
        let mut rls_diffuse = OnlinePlantRls::new();
        let met_diff = [-6.0, 5.0, 75.0, 100.0, 30.0];
        let mut st_d = [23.5, 16.0, 14.0, 1.0, 48.0];
        for step in 0..6 {
            let (ns, _) =
                step_delayed_2store(st_d, met_diff, true, 48.0, &coef, 0.80, 0.0, 0.88, st_d[1], 0.0);
            rls_diffuse.observe_step(base_ts + (step as i64) * 600, st_d, ns, met_diff, 23.5, false, &coef);
            st_d = ns;
        }
        assert_eq!(
            rls_diffuse.hours_heating, 1,
            "diffuse winter midday (<200 W/m^2 combined) must still update gain_hat"
        );
        assert!(rls_diffuse.gain_hat < 1.0);

        // 4. Extreme negative ask (< -0.85) at dwell <= 1 aborts uncommanded burst, while smooth
        //    ±4 C ramp is always preserved and valid_weights_v3 enforces w_ask[8] >= 0.0.
        let mut wa = [0.0; 24];
        let mut wc = [0.0; 24];
        wa[0] = -0.10;
        wa[1] = -2.0; // err = +0.5 -> ask = -1.10 < -0.85
        wa[2] = -0.4;
        wa[4] = -0.25;
        wa[8] = 0.25;
        wa[9] = -0.2;
        wc[0] = 40.0;
        wc[1] = -8.0;
        wc[2] = -2.0;
        wc[3] = -1.0;
        wc[4] = -1.5;
        wc[5] = 5.5;
        wc[9] = -1.5;
        assert!(valid_weights_v3(&wa, &wc));
        let mut wa_bad_hyst = wa;
        wa_bad_hyst[8] = -0.05;
        assert!(
            !valid_weights_v3(&wa_bad_hyst, &wc),
            "negative on-hysteresis w_ask[8] must be rejected"
        );

        let met0 = [-10.0, 5.0, 50.0, 0.0, 0.0];
        let ctx0 = [23.0, 23.0, 23.0, 23.0, 23.0, 0.0, 0.0, 0.0];
        let (on_break, cap_break) = eval_policy_v3(
            &wa,
            &wc,
            [23.5, 10.0, 10.0, 1.0, 54.0],
            23.5,
            met0,
            ctx0,
            0.0,
            54.0,
            1,
            1.0,
            0.0,
            54.0,
        );
        assert!(
            !on_break && cap_break == 0.0,
            "extreme negative ask (<-0.85) at dwell == 1 must cancel uncommanded spike"
        );

        // Mild negative ask (-0.2) preserves anti-cycling dwell < 3 AND smooth -4 C ramp (54 -> 50 C)
        let (on_keep, cap_step1) = eval_policy_v3(
            &wa,
            &wc,
            [23.1, 10.0, 10.0, 1.0, 54.0],
            23.1,
            met0,
            ctx0,
            0.0,
            54.0,
            1,
            1.0,
            0.0,
            54.0,
        );
        assert!(on_keep, "mild negative ask must respect dwell < 3");
        assert_eq!(cap_step1, 50.0, "dwell == 1 must preserve smooth -4 C ramp floor");

        // At dwell == 2, even extreme negative ask respects dwell < 3 (only dwell <= 1 aborts)
        let (on_keep2, cap_ramp) = eval_policy_v3(
            &wa,
            &wc,
            [23.5, 10.0, 10.0, 1.0, 54.0],
            23.5,
            met0,
            ctx0,
            0.0,
            54.0,
            2,
            1.0,
            0.0,
            54.0,
        );
        assert!(on_keep2, "dwell == 2 must preserve anti-cycling dwell < 3");
        assert_eq!(cap_ramp, 50.0, "dwell == 2 must preserve smooth -4 C ramp limit");

        // 5. forecast_scenarios_with_air_diff keeps weather_trend uncorrupted on flat forecast:
        //    a model sensitive ONLY to weather_trend (w_cap[14]) must produce identical cap regardless of air_diff.
        let mut wa_t = [0.0; 24];
        let mut wc_t = [0.0; 24];
        wa_t[0] = 2.0; // always heat
        wa_t[1] = -1.0;
        wa_t[2] = -0.2;
        wa_t[4] = -0.1;
        wa_t[9] = -0.1;
        wc_t[0] = 44.0;
        wc_t[1] = -1.0;
        wc_t[2] = -0.1;
        wc_t[3] = -0.1;
        wc_t[4] = -0.1;
        wc_t[5] = 0.001; // near-zero direct cold sensitivity
        wc_t[9] = -0.1;
        wc_t[14] = -20.0; // huge weather_trend sensitivity
        let trend_actor = ActorModel {
            version: 3,
            features: FEATURES_V3.iter().map(|s| (*s).to_string()).collect(),
            limits: Some(vec![30.0, 70.0]),
            step: Some(1),
            weights: vec![wa_t.to_vec(), wc_t.to_vec()],
            coef: coef.to_vec(),
        };
        let flat_w = [[-10.0, 5.0, 50.0, 0.0, 0.0]; 37];
        let sc0 = forecast_scenarios_with_air_diff(
            base_ts,
            [23.0, 12.0, 12.0, 0.0, 35.0],
            [23.0; 6],
            &flat_w,
            0.0,
            &trend_actor,
            &coef,
            None,
            0.0,
            0.0,
            4,
            0.3,
            &[23.0; 24],
            3,
            &pza,
            &[36.0, 40.0, 44.0, 48.0, 50.0, 56.0],
        )
        .expect("sc0");
        let sc_bias = forecast_scenarios_with_air_diff(
            base_ts,
            [23.0, 12.0, 12.0, 0.0, 35.0],
            [23.0; 6],
            &flat_w,
            -8.0,
            &trend_actor,
            &coef,
            None,
            0.0,
            0.0,
            4,
            0.3,
            &[23.0; 24],
            3,
            &pza,
            &[36.0, 40.0, 44.0, 48.0, 50.0, 56.0],
        )
        .expect("sc_bias");
        assert_eq!(
            sc0.rl_next_supply, sc_bias.rl_next_supply,
            "air_diff decay must NOT inject phantom weather_trend into context()"
        );
    }

    #[test]
    fn rls_coef_ref_reset_airing_guard_and_sensor_flatline() {
        let coef_a = test_coef();
        let mut coef_b = coef_a;
        coef_b[3] += 0.05;

        // 1. coef_ref fingerprint resets plant adaptation on promoted coef change while keeping gas & history
        let mut rls = OnlinePlantRls::new();
        rls.sync_coef_ref(&coef_a);
        rls.gain_hat = 1.18;
        rls.bias_hat = -0.09;
        rls.hours_heating = 15;
        rls.hours_idle = 7;
        rls.gas_index_total = 420.5;
        rls.last_stamp = 1_768_000_000;
        rls.sync_coef_ref(&coef_a);
        assert_eq!(rls.gain_hat, 1.18, "identical coef must preserve gain_hat");
        rls.sync_coef_ref(&coef_b);
        assert_eq!(rls.gain_hat, 1.0, "changed coef must reset gain_hat to nominal");
        assert_eq!(rls.bias_hat, 0.0, "changed coef must reset bias_hat to 0");
        assert_eq!(rls.hours_heating, 0);
        assert_eq!(rls.hours_idle, 0);
        assert_eq!(rls.gas_index_total, 420.5, "gas_index_total must be preserved");
        assert_eq!(rls.last_stamp, 1_768_000_000, "last_stamp must be preserved");
        assert_eq!(rls.coef_ref, Some(coef_b));
        assert!(rls.is_sane());

        // 2. Window-open airing (-1.1 C/h idle drop) is rejected without corrupting bias_hat
        let skipped_before = rls.skipped_dirty;
        rls.apply_hour_block_classified(1_768_003_600, 0.0, -0.15, -1.1, Some(0), 0.0);
        assert_eq!(rls.bias_hat, 0.0, "window airing drop must not poison bias_hat");
        assert_eq!(rls.hours_idle, 0);
        assert_eq!(rls.skipped_dirty, skipped_before + 1);

        // 3. Frozen room sensor under strong net thermal surplus trips physics flatline guard,
        //    while steady-state winter modulating equilibrium (~0 net drift) does NOT false-trigger!
        let n = 100usize;
        let w_flat = vec![[-10.0, 5.0, 50.0, 0.0, 0.0]; n + 36];
        let z_flat = ThermalGrid {
            r: vec![22.5; n],
            air: vec![-10.0; n],
            u: vec![24.0; n],
            b: vec![22.0; n],
            status: vec![1.0; n],
            duty: vec![1.0; n],
            dose: vec![25.5; n],
            water: vec![48.0; n],
            cs: vec![48.0; n],
            call: vec![1.0; n],
            dhw: vec![0.0; n],
            lit: vec![1.0; n],
            pza: vec![50.0; n],
        };
        assert!(
            is_room_sensor_flatlined_at(&z_flat, &w_flat, n - 1, &coef_a),
            "frozen sensor during heavy hot-water boost must trip flatline guard"
        );
        let mut z_moving = z_flat.clone();
        z_moving.r[n - 1] = 22.6;
        assert!(!is_room_sensor_flatlined_at(&z_moving, &w_flat, n - 1, &coef_a));
        // Steady-state equilibrium at -10 C (dose ~10.5 -> dr_heat + dr_base ≈ 0) MUST NOT trip!
        let mut z_steady = z_flat.clone();
        z_steady.dose = vec![10.5; n];
        z_steady.water = vec![34.5; n];
        assert!(
            !is_room_sensor_flatlined_at(&z_steady, &w_flat, n - 1, &coef_a),
            "steady-state winter equilibrium at 0.1 C quantization must NEVER false-trigger flatline"
        );

        // 4. advance_from_grid advances last_stamp across flatlined steps (no retroactive replay!)
        let mut rls_fl = OnlinePlantRls::new();
        let stamps: Vec<i64> = (0..n).map(|i| 1_768_000_000 + (i as i64) * 600).collect();
        rls_fl.last_stamp = stamps[n - 19];
        rls_fl.advance_from_grid(&stamps, &z_flat, &w_flat, &[24.0; 24], 3, &coef_a);
        assert_eq!(
            rls_fl.last_stamp,
            stamps[n - 1],
            "last_stamp must still advance across flatlined steps to prevent retroactive poisoning"
        );
        assert_eq!(rls_fl.hours_heating, 0);
        assert_eq!(rls_fl.gain_hat, 1.0);
    }
}
