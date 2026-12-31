//! Stateful zero-hardware `SimBackend` implementing `HeatingBackend` + `TelemetrySource`,
//! plus fast closed-loop multi-day simulation runner (`run_simulation`).
use crate::plant::{default_sim_plant, synthetic_winter_weather, SimConfig};
use climate_core::backend::{
    ActuatorCommand, BackendCapabilities, BoilerState, HeatingBackend, LeaseStatus, RoomSnapshot,
    TelemetrySource,
};
use climate_core::config::{round_digits, ClimateError, Result, SiteConfig};
use climate_core::models::direct_actor::{
    recommend_with_rls as actor_recommend_with_rls, ActorDecision, ActorModel,
};
use climate_core::models::dispatch::{project as dispatch_project, DispatchOutput};
use climate_core::models::heat::ThermalGrid;
use climate_core::models::heat_plan::relay;
use climate_core::models::inertia::{plant_step, PlantFit};
use climate_core::models::online_rl::{gas_energy_step, OnlinePlantRls};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::time::Instant;

const HISTORY_LEN: usize = 217;

#[derive(Debug, Clone)]
struct SimStepRecord {
    stamp: i64,
    r: f64,
    air: f64,
    u: f64,
    b: f64,
    status: f64,
    duty: f64,
    dose: f64,
    water: f64,
    cs: f64,
    call: f64,
    dhw: f64,
    lit: f64,
    pza: f64,
    weather: [f64; 5],
}

/// Zero-hardware virtual house + OpenTherm boiler implementing `TelemetrySource` and `HeatingBackend`.
pub struct SimBackend {
    site: SiteConfig,
    sim_cfg: SimConfig,
    plant: PlantFit,
    state: [f64; 7], // [r, m0, m1, m2, m3, bt, prev_call]
    current_ts: i64,
    history: VecDeque<SimStepRecord>,
    lease: LeaseStatus,
}

impl SimBackend {
    /// Create a new virtual house simulator pre-warmed with 36 hours (217 bins) of realistic
    /// closed-loop thermostat history ending at `start_ts` (aligned to 600s).
    pub fn new(site: SiteConfig, sim_cfg: SimConfig, plant: PlantFit, start_ts: i64) -> Self {
        let aligned = start_ts.div_euclid(600) * 600;
        let warmup_start = aligned - ((HISTORY_LEN - 1) as i64) * 600;
        let weather = synthetic_winter_weather(
            warmup_start,
            HISTORY_LEN,
            sim_cfg.initial_outside_c,
            site.timezone_offset_hours,
        );

        let mut r = sim_cfg.initial_room_c;
        let mut bt = sim_cfg.initial_water_c;
        let mut m = [10.0, 10.0, 10.0, 10.0];
        let mut prev = 0.0;
        let mut history = VecDeque::with_capacity(HISTORY_LEN);

        for (i, &w_row) in weather.iter().enumerate() {
            let ts = warmup_start + (i as i64) * 600;
            let goal = site.goal_at(ts);
            let pza = site.pza_curve.eval(w_row[0]);
            let cs = pza.floor().clamp(31.0, 63.0);
            let on = relay(r, prev, goal, sim_cfg.air_band_c);
            let call = if on { 1.0 } else { 0.0 };
            let prev_bt = bt;
            let (r2, m2, bt2, p2) = plant_step(&plant, r, m, bt, prev, call, cs, w_row);
            let dose = if on {
                (0.8 * bt2 + 0.2 * prev_bt - r).clamp(0.0, 60.0)
            } else {
                0.0
            };
            r = r2;
            m = m2;
            bt = bt2;
            prev = p2;
            history.push_back(SimStepRecord {
                stamp: ts,
                r,
                air: w_row[0],
                u: goal,
                b: r + 1.4,
                status: call,
                duty: call,
                dose,
                water: bt,
                cs,
                call,
                dhw: 0.0,
                lit: call,
                pza,
                weather: w_row,
            });
        }

        Self {
            site,
            sim_cfg,
            plant,
            state: [r, m[0], m[1], m[2], m[3], bt, prev],
            current_ts: aligned,
            history,
            lease: LeaseStatus::default(),
        }
    }

    pub fn from_site(site: SiteConfig, start_ts: i64) -> Result<Self> {
        let sim_cfg = SimConfig::from_site_config(&site)?;
        Ok(Self::new(site, sim_cfg, default_sim_plant(), start_ts))
    }

    pub fn current_timestamp(&self) -> i64 {
        self.current_ts
    }

    pub fn site(&self) -> &SiteConfig {
        &self.site
    }

    pub fn sim_config(&self) -> &SimConfig {
        &self.sim_cfg
    }

    pub fn plant(&self) -> &PlantFit {
        &self.plant
    }

    /// Advance the virtual house by one 10-minute physics step under the active lease (or built-in thermostat).
    pub fn step_10min(&mut self, weather_row: Option<[f64; 5]>) -> RoomSnapshot {
        let next_ts = self.current_ts + 600;
        let w_row = weather_row.unwrap_or_else(|| {
            synthetic_winter_weather(
                next_ts,
                1,
                self.sim_cfg.initial_outside_c,
                self.site.timezone_offset_hours,
            )[0]
        });

        // Expire lease naturally when next_ts reaches or passes expires_at.
        if self.lease.active
            && self
                .lease
                .expires_at
                .is_some_and(|exp| next_ts > exp)
        {
            self.lease = LeaseStatus::default();
        }

        let goal = self.site.goal_at(next_ts);
        let pza = self.site.pza_curve.eval(w_row[0]);
        let pza_cap = pza.floor().clamp(31.0, 63.0);

        let (call_on, target_cs) = match self.lease.command {
            ActuatorCommand::Heat { target_c } if self.lease.active => {
                (true, (target_c as f64).min(pza_cap).clamp(30.0, 70.0))
            }
            ActuatorCommand::Pause if self.lease.active => (false, pza_cap),
            _ => {
                let on = relay(self.state[0], self.state[6], goal, self.sim_cfg.air_band_c);
                (on, pza_cap)
            }
        };

        let call = if call_on { 1.0 } else { 0.0 };
        let prev_bt = self.state[5];
        let prev_r = self.state[0];
        let m = [self.state[1], self.state[2], self.state[3], self.state[4]];
        let (r2, m2, bt2, p2) =
            plant_step(&self.plant, prev_r, m, prev_bt, self.state[6], call, target_cs, w_row);
        let dose = if call_on {
            (0.8 * bt2 + 0.2 * prev_bt - prev_r).clamp(0.0, 60.0)
        } else {
            0.0
        };
        self.state = [r2, m2[0], m2[1], m2[2], m2[3], bt2, p2];
        self.current_ts = next_ts;

        if self.history.len() >= HISTORY_LEN {
            self.history.pop_front();
        }
        self.history.push_back(SimStepRecord {
            stamp: next_ts,
            r: r2,
            air: w_row[0],
            u: goal,
            b: r2 + 1.4,
            status: call,
            duty: call,
            dose,
            water: bt2,
            cs: target_cs,
            call,
            dhw: 0.0,
            lit: call,
            pza,
            weather: w_row,
        });

        self.read_snapshot(next_ts).expect("sim snapshot valid")
    }

    /// Return the 217 past + 36 future weather rows aligned with `read_thermal_grid`.
    pub fn weather_window(&self) -> (Vec<[f64; 5]>, Vec<i64>) {
        let mut w = Vec::with_capacity(self.history.len() + 36);
        let mut w_ts = Vec::with_capacity(self.history.len() + 36);
        for rec in &self.history {
            w.push(rec.weather);
            w_ts.push(rec.stamp);
        }
        let future = synthetic_winter_weather(
            self.current_ts + 600,
            36,
            self.sim_cfg.initial_outside_c,
            self.site.timezone_offset_hours,
        );
        for (k, row) in future.into_iter().enumerate() {
            w.push(row);
            w_ts.push(self.current_ts + ((k + 1) as i64) * 600);
        }
        (w, w_ts)
    }
}

impl TelemetrySource for SimBackend {
    fn read_snapshot(&self, now: i64) -> Result<RoomSnapshot> {
        let last = self
            .history
            .back()
            .ok_or_else(|| ClimateError::Validation("Empty simulator history".into()))?;
        Ok(RoomSnapshot {
            timestamp: now,
            room_temp_c: round_digits(last.r, 2),
            target_temp_c: last.u,
            outside_temp_c: round_digits(last.air, 2),
            boiler_room_temp_c: Some(round_digits(last.b, 2)),
            air_demand: last.status > 0.5,
            air_band_c: self.sim_cfg.air_band_c,
            boiler: BoilerState {
                central_heating: last.call > 0.5,
                flame: last.lit > 0.5,
                dhw_active: false,
                fault: false,
                flow_temp_c: round_digits(last.water, 2),
                return_temp_c: Some(round_digits((last.water - 7.5).max(last.r), 2)),
                setpoint_temp_c: last.cs,
                modulation_pct: Some(if last.lit > 0.5 { 45.0 } else { 0.0 }),
                measured_at: last.stamp,
            },
        })
    }

    fn read_thermal_grid(&self, _stamp: i64) -> Result<(Vec<i64>, ThermalGrid)> {
        let n = self.history.len();
        let mut stamps = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        let mut air = Vec::with_capacity(n);
        let mut u = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        let mut status = Vec::with_capacity(n);
        let mut duty = Vec::with_capacity(n);
        let mut dose = Vec::with_capacity(n);
        let mut water = Vec::with_capacity(n);
        let mut cs = Vec::with_capacity(n);
        let mut call = Vec::with_capacity(n);
        let mut dhw = Vec::with_capacity(n);
        let mut lit = Vec::with_capacity(n);
        let mut pza = Vec::with_capacity(n);

        for rec in &self.history {
            stamps.push(rec.stamp);
            r.push(rec.r);
            air.push(rec.air);
            u.push(rec.u);
            b.push(rec.b);
            status.push(rec.status);
            duty.push(rec.duty);
            dose.push(rec.dose);
            water.push(rec.water);
            cs.push(rec.cs);
            call.push(rec.call);
            dhw.push(rec.dhw);
            lit.push(rec.lit);
            pza.push(rec.pza);
        }
        Ok((
            stamps,
            ThermalGrid {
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
            },
        ))
    }
}

impl HeatingBackend for SimBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "Virtual 4-Store House Simulator".into(),
            supports_supply_modulation: true,
            supports_pause_override: true,
            supports_hardware_lease_timer: true,
            lease_duration_secs: 600,
            supply_presets_c: self.sim_cfg.supply_presets_c.clone(),
            min_supply_c: 15.0,
            max_supply_c: 56.0,
        }
    }

    fn apply_command(
        &mut self,
        cmd: ActuatorCommand,
        duration_secs: i64,
        now: i64,
    ) -> Result<LeaseStatus> {
        match cmd {
            ActuatorCommand::Hold => self.restore_schedule(now),
            ActuatorCommand::Pause => {
                self.lease = LeaseStatus {
                    active: true,
                    command: ActuatorCommand::Pause,
                    started_at: Some(now),
                    expires_at: Some(now + duration_secs.clamp(60, 600)),
                    confirmed: true,
                    alarm: false,
                    message: "Simulated pause lease active".into(),
                };
                Ok(self.lease.clone())
            }
            ActuatorCommand::Heat { target_c } => {
                if !(30..=70).contains(&target_c) {
                    return Err(ClimateError::Validation(
                        "Simulated supply target out of range 30..=70 C".into(),
                    ));
                }
                self.lease = LeaseStatus {
                    active: true,
                    command: ActuatorCommand::Heat { target_c },
                    started_at: Some(now),
                    expires_at: Some(now + duration_secs.clamp(60, 600)),
                    confirmed: true,
                    alarm: false,
                    message: format!("Simulated heat lease active at {target_c} C"),
                };
                Ok(self.lease.clone())
            }
        }
    }

    fn restore_schedule(&mut self, _now: i64) -> Result<LeaseStatus> {
        self.lease = LeaseStatus::default();
        Ok(self.lease.clone())
    }

    fn lease_status(&self) -> LeaseStatus {
        self.lease.clone()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimMetrics {
    pub steps: usize,
    pub mae_c: f64,
    pub p90_c: f64,
    pub within_0_3c_pct: f64,
    pub within_0_5c_pct: f64,
    pub starts_per_day: f64,
    pub duty_pct: f64,
    pub min_room_c: f64,
    pub max_room_c: f64,
    pub peak_flow_c: f64,
    pub gas_index: f64,
    pub rl_commands: usize,
    pub ml_vetoes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimComparisonReport {
    pub days: usize,
    pub steps: usize,
    pub air_band_c: f64,
    pub baseline_thermostat: SimMetrics,
    pub ml_climate_rl: SimMetrics,
    pub mean_inference_us: f64,
}

fn nearest_preset_under_cap(desired: i64, presets: &[i64], cap: f64) -> Option<i64> {
    let usable: Vec<i64> = presets.iter().copied().filter(|&t| (t as f64) <= cap).collect();
    let first = *usable.first()?;
    if desired < first && first.saturating_sub(desired) > 6 {
        return None;
    }
    usable
        .into_iter()
        .min_by(|&a, &b| a.abs_diff(desired).cmp(&b.abs_diff(desired)).then_with(|| a.cmp(&b)))
}

#[allow(clippy::too_many_arguments)]
fn finalize_metrics(
    abs_errs: &mut [f64],
    starts: usize,
    on_steps: usize,
    min_r: f64,
    max_r: f64,
    peak_flow: f64,
    gas_sum: f64,
    rl_commands: usize,
    ml_vetoes: usize,
) -> SimMetrics {
    let n = abs_errs.len().max(1);
    abs_errs.sort_by(f64::total_cmp);
    let mae = abs_errs.iter().sum::<f64>() / (n as f64);
    let pos = 0.9 * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let p90 = abs_errs[lo] + (pos - (lo as f64)) * (abs_errs[hi] - abs_errs[lo]);
    let w03 = abs_errs.iter().filter(|&&e| e <= 0.3).count();
    let w05 = abs_errs.iter().filter(|&&e| e <= 0.5).count();
    let days = (n as f64) / 144.0;
    SimMetrics {
        steps: n,
        mae_c: round_digits(mae, 3),
        p90_c: round_digits(p90, 3),
        within_0_3c_pct: round_digits(100.0 * (w03 as f64) / (n as f64), 1),
        within_0_5c_pct: round_digits(100.0 * (w05 as f64) / (n as f64), 1),
        starts_per_day: round_digits((starts as f64) / days.max(1e-6), 2),
        duty_pct: round_digits(100.0 * (on_steps as f64) / (n as f64), 1),
        min_room_c: round_digits(min_r, 2),
        max_room_c: round_digits(max_r, 2),
        peak_flow_c: round_digits(peak_flow, 1),
        gas_index: round_digits(gas_sum / (n as f64), 2),
        rl_commands,
        ml_vetoes,
    }
}

/// Run a deterministic side-by-side closed-loop simulation comparing a standard relay thermostat
/// against the full `climate-core` RL v2 + ML Safety Envelope + PZA preset controller.
pub fn run_simulation(
    site: &SiteConfig,
    plant: &PlantFit,
    actor: &ActorModel,
    days: usize,
    air_band: f64,
) -> Result<SimComparisonReport> {
    if days == 0 || days > 90 {
        return Err(ClimateError::Validation(
            "Simulation days must be within 1..=90".into(),
        ));
    }
    let sim_cfg = SimConfig {
        air_band_c: air_band,
        ..SimConfig::from_site_config(site)?
    };
    let steps = days * 144;
    // Fixed deterministic winter timestamp (2026-01-15T00:00:00Z, aligned to 600s)
    let start_ts = 1_768_435_200i64;
    let total_weather = synthetic_winter_weather(
        start_ts + 600,
        steps + 36,
        sim_cfg.initial_outside_c,
        site.timezone_offset_hours,
    );

    // 1. Baseline: standard relay thermostat + PZA curve
    let mut base_sim = SimBackend::new(site.clone(), sim_cfg.clone(), plant.clone(), start_ts);
    let mut base_errs = Vec::with_capacity(steps);
    let mut base_starts = 0usize;
    let mut base_on = 0usize;
    let mut base_prev_on = base_sim.read_snapshot(start_ts)?.boiler.central_heating;
    let mut base_min_r = f64::INFINITY;
    let mut base_max_r = f64::NEG_INFINITY;
    let mut base_peak_flow = f64::NEG_INFINITY;
    let mut base_gas_sum = 0.0;

    for &weather in total_weather.iter().take(steps) {
        let snap = base_sim.step_10min(Some(weather));
        let on = snap.boiler.central_heating;
        if on && !base_prev_on {
            base_starts += 1;
        }
        if on {
            base_on += 1;
        }
        base_prev_on = on;
        base_errs.push((snap.room_temp_c - snap.target_temp_c).abs());
        base_min_r = base_min_r.min(snap.room_temp_c);
        base_max_r = base_max_r.max(snap.room_temp_c);
        base_peak_flow = base_peak_flow.max(snap.boiler.flow_temp_c);
        base_gas_sum += gas_energy_step(on, snap.boiler.flow_temp_c, snap.room_temp_c);
    }
    let baseline_thermostat = finalize_metrics(
        &mut base_errs,
        base_starts,
        base_on,
        base_min_r,
        base_max_r,
        base_peak_flow,
        base_gas_sum,
        0,
        0,
    );

    // 2. ML-Climate: real RL v2/v3 actor + live OnlinePlantRls + 64-candidate ML Safety Envelope + PZA preset quantization
    let mut rl_sim = SimBackend::new(site.clone(), sim_cfg.clone(), plant.clone(), start_ts);
    let mut rl_errs = Vec::with_capacity(steps);
    let mut rl_starts = 0usize;
    let mut rl_on = 0usize;
    let mut rl_prev_on = rl_sim.read_snapshot(start_ts)?.boiler.central_heating;
    let mut rl_min_r = f64::INFINITY;
    let mut rl_max_r = f64::NEG_INFINITY;
    let mut rl_peak_flow = f64::NEG_INFINITY;
    let mut rl_gas_sum = 0.0;
    let mut rl_commands = 0usize;
    let mut ml_vetoes = 0usize;
    let mut total_infer_us = 0.0;
    let mut rls = OnlinePlantRls::new();
    let rls_coef: [f64; 7] = actor
        .coef
        .as_slice()
        .try_into()
        .unwrap_or([0.06, 0.34, 0.06, 0.14, 0.56, 0.10, 0.03]);

    for i in 0..steps {
        let now = rl_sim.current_timestamp();
        let (stamps, z) = rl_sim.read_thermal_grid(now)?;
        let (mut w_win, mut w_ts) = rl_sim.weather_window();
        // Inject exact matching future weather for the 36-step horizon
        let past_len = z.len();
        w_win.truncate(past_len);
        w_ts.truncate(past_len);
        for k in 0..36 {
            w_win.push(total_weather[i + k]);
            w_ts.push(now + ((k + 1) as i64) * 600);
        }

        let t0 = Instant::now();
        rls.advance_from_grid(
            &stamps,
            &z,
            &w_win,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            &rls_coef,
        );
        let disp = dispatch_project(
            plant,
            &z,
            &w_win,
            now,
            air_band,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            &site.pza_curve,
        );
        let vote = actor_recommend_with_rls(
            &z,
            &w_win,
            now,
            actor,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            Some(&stamps),
            Some(&w_ts),
            Some(&rls),
            Some(&site.pza_curve),
        );
        total_infer_us += t0.elapsed().as_secs_f64() * 1_000_000.0;

        let room = *z.r.last().unwrap();
        let outside = *z.air.last().unwrap();
        let pza_cap = (site.pza_curve.eval(outside) - 0.1).floor();
        let (min_g, max_g) = site.goal_horizon(now);

        let mut cmd = ActuatorCommand::Hold;
        if let (
            DispatchOutput::Ready { water_shadow, .. },
            ActorDecision::Vote { heat, supply, .. },
        ) = (disp, vote)
        {
            if room > site.safety.room_min_c && room < site.safety.room_max_c {
                if heat {
                    if room >= max_g + 0.35 || water_shadow.peak >= 62.0 {
                        ml_vetoes += 1;
                    } else if let Some(sup) = supply {
                        let desired = sup.round_ties_even() as i64;
                        if let Some(preset) =
                            nearest_preset_under_cap(desired, &sim_cfg.supply_presets_c, pza_cap)
                        {
                            cmd = ActuatorCommand::Heat { target_c: preset };
                            rl_commands += 1;
                        }
                    }
                } else if room < min_g - 0.5 {
                    ml_vetoes += 1;
                } else {
                    cmd = ActuatorCommand::Pause;
                    rl_commands += 1;
                }
            } else {
                ml_vetoes += 1;
            }
        }

        rl_sim.apply_command(cmd, 600, now)?;
        let snap = rl_sim.step_10min(Some(total_weather[i]));
        let on = snap.boiler.central_heating;
        if on && !rl_prev_on {
            rl_starts += 1;
        }
        if on {
            rl_on += 1;
        }
        rl_prev_on = on;
        rl_errs.push((snap.room_temp_c - snap.target_temp_c).abs());
        rl_min_r = rl_min_r.min(snap.room_temp_c);
        rl_max_r = rl_max_r.max(snap.room_temp_c);
        rl_peak_flow = rl_peak_flow.max(snap.boiler.flow_temp_c);
        rl_gas_sum += gas_energy_step(on, snap.boiler.flow_temp_c, snap.room_temp_c);
    }

    let ml_climate_rl = finalize_metrics(
        &mut rl_errs,
        rl_starts,
        rl_on,
        rl_min_r,
        rl_max_r,
        rl_peak_flow,
        rl_gas_sum,
        rl_commands,
        ml_vetoes,
    );

    Ok(SimComparisonReport {
        days,
        steps,
        air_band_c: air_band,
        baseline_thermostat,
        ml_climate_rl,
        mean_inference_us: round_digits(total_infer_us / (steps as f64), 1),
    })
}
