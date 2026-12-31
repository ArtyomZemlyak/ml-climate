//! First-class `HeatingBackend` + `TelemetrySource` implementation for ZONT SMART 2.0 PRO.
use crate::config::ZontConfig;
use crate::native::{
    self, confirm_mode, inspect_lease, read_boiler_sample, read_circuits, restore,
    setpoint_mask_for_folder, timed_pair_with_prior, NativeState,
};
use crate::transport::{DeviceSession, ZontTransport};
use climate_core::backend::{
    ActuatorCommand, BackendCapabilities, BoilerState, HeatingBackend, LeaseStatus, RoomSnapshot,
    TelemetrySource,
};
use climate_core::config::{save_json_atomic, ClimateError, Result, SiteConfig};
use climate_core::models::heat::{load_measurements, ThermalGrid};
use std::path::PathBuf;

/// Pluggable ZONT SMART 2.0 PRO adapter implementing `TelemetrySource` and `HeatingBackend`.
pub struct ZontBackend<T: ZontTransport> {
    api: T,
    site: SiteConfig,
    zont: ZontConfig,
    state_root: PathBuf,
    device_folder: PathBuf,
}

impl<T: ZontTransport> ZontBackend<T> {
    pub fn new(
        api: T,
        site: SiteConfig,
        zont: ZontConfig,
        state_root: PathBuf,
        device_folder: PathBuf,
    ) -> Self {
        Self {
            api,
            site,
            zont,
            state_root,
            device_folder,
        }
    }

    pub fn transport(&self) -> &T {
        &self.api
    }

    pub fn zont_config(&self) -> &ZontConfig {
        &self.zont
    }

    fn state_to_lease(s: &NativeState) -> LeaseStatus {
        let active = s.until.is_some();
        let command = if !active {
            ActuatorCommand::Hold
        } else {
            match s.desired {
                Some(0) => ActuatorCommand::Pause,
                Some(t) => ActuatorCommand::Heat { target_c: t },
                None => ActuatorCommand::Hold,
            }
        };
        LeaseStatus {
            active,
            command,
            started_at: s.sent,
            expires_at: s.until,
            confirmed: s.confirmed.is_some(),
            alarm: s.alarm.unwrap_or(false),
            message: s.message.clone(),
        }
    }
}

impl<T: ZontTransport> TelemetrySource for ZontBackend<T> {
    fn read_snapshot(&self, now: i64) -> Result<RoomSnapshot> {
        let state = NativeState::read(&self.state_root).unwrap_or_default();
        let mut device = DeviceSession::new(&self.api, &self.site, &self.zont, true);
        let room_temp_c = device.check(now, false, state.layout.as_ref())?;
        let (a, _b, _cs) = read_circuits(&device)?;
        let sample = read_boiler_sample(&device, now)?;
        let air_demand = a.get("active").and_then(|v| v.as_bool()).unwrap_or(device.demand);
        let air_band_c = a
            .get("hysteresis")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .unwrap_or(self.site.safety.default_air_band_c);
        let target_temp_c = a
            .get("target_temp")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .unwrap_or_else(|| self.site.goal_at(now));
        let outside_temp_c = device.outside.unwrap_or(f64::NAN);

        Ok(RoomSnapshot {
            timestamp: now,
            room_temp_c,
            target_temp_c,
            outside_temp_c,
            boiler_room_temp_c: state.observed.and_then(|o| o.boiler_room),
            air_demand,
            air_band_c,
            boiler: BoilerState {
                central_heating: sample.ch,
                flame: sample.flame,
                dhw_active: sample.dhw,
                fault: sample.fault,
                flow_temp_c: sample.flow,
                return_temp_c: None,
                setpoint_temp_c: sample.request,
                modulation_pct: None,
                measured_at: sample.at,
            },
        })
    }

    fn read_thermal_grid(&self, stamp: i64) -> Result<(Vec<i64>, ThermalGrid)> {
        let water_path = NativeState::read(&self.state_root)
            .ok()
            .and_then(|s| s.layout.map(|l| ZontConfig::water_status_path(l.wid)));
        let mask = setpoint_mask_for_folder(&self.device_folder, &self.site, &self.zont);
        load_measurements(
            &self.device_folder,
            stamp,
            &self.zont.thermal_channel_paths(),
            water_path.as_deref(),
            &self.site.pza_curve,
            mask.as_ref(),
        )
    }
}

impl<T: ZontTransport> HeatingBackend for ZontBackend<T> {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: format!("ZONT {}", self.zont.device_type_code),
            supports_supply_modulation: true,
            supports_pause_override: true,
            supports_hardware_lease_timer: true,
            lease_duration_secs: 600,
            supply_presets_c: self.zont.supply_presets_c.clone(),
            min_supply_c: self.zont.water_min_temp_c,
            max_supply_c: self.zont.water_max_temp_c,
        }
    }

    fn apply_command(
        &mut self,
        cmd: ActuatorCommand,
        duration_secs: i64,
        now: i64,
    ) -> Result<LeaseStatus> {
        let native_path = self.state_root.join("native.json");
        let mut s = NativeState::read(&self.state_root)?;
        let mut persist = |st: &NativeState| save_json_atomic(&native_path, st);

        match cmd {
            ActuatorCommand::Hold => {
                if s.until.is_some() {
                    let device = DeviceSession::new(&self.api, &self.site, &self.zont, true);
                    restore(&mut s, &device, now, &mut persist, false)?;
                }
                Ok(Self::state_to_lease(&s))
            }
            ActuatorCommand::Pause | ActuatorCommand::Heat { .. } => {
                let desired = match cmd {
                    ActuatorCommand::Pause => 0,
                    ActuatorCommand::Heat { target_c } => target_c,
                    ActuatorCommand::Hold => unreachable!(),
                };
                let lay = s
                    .layout
                    .clone()
                    .ok_or_else(|| ClimateError::Validation("ZONT water layout not prepared".into()))?;
                let mid = *lay.ids.get(&desired.to_string()).ok_or_else(|| {
                    ClimateError::Validation(format!("No ZONT preset for {desired} C"))
                })?;
                let mut device = DeviceSession::new(&self.api, &self.site, &self.zont, true);
                let _room = device.check(now, false, Some(&lay))?;
                let slot = now.div_euclid(600) * 600;
                let mut pending = s.clone();
                pending.slot = Some(slot);
                pending.desired = Some(desired);
                pending.sent = Some(now);
                let lease_secs = duration_secs.clamp(120, 600);
                let duration_mins = ((lease_secs + 59) / 60).clamp(2, 10);
                let mut before_send = |current: i64| -> Result<()> {
                    s.slot = Some(slot);
                    s.desired = Some(desired);
                    s.sent = Some(current);
                    s.until = Some(current + duration_mins * 60);
                    s.confirmed = None;
                    s.bus = None;
                    s.standby = None;
                    s.mismatch = None;
                    s.reached = None;
                    s.diagnostic = None;
                    s.ack = Some(false);
                    s.restored_at = None;
                    s.return_since = None;
                    s.message = "Проверяю таймер ZONT".into();
                    persist(&s)
                };
                let sent = timed_pair_with_prior(
                    &device,
                    &pending,
                    mid,
                    &mut || true,
                    &mut before_send,
                    None,
                    duration_mins,
                )?;
                if !sent {
                    s.message = "Перед отправкой изменились условия. Команда отменена".into();
                    persist(&s)?;
                    return Ok(Self::state_to_lease(&s));
                }
                let (ca, cb, ccs) = confirm_mode(&mut s, &device, mid)?;
                inspect_lease(&mut s, &device, now, &ca, &cb, &ccs)?;
                persist(&s)?;
                Ok(Self::state_to_lease(&s))
            }
        }
    }

    fn restore_schedule(&mut self, now: i64) -> Result<LeaseStatus> {
        let native_path = self.state_root.join("native.json");
        let mut s = NativeState::read(&self.state_root)?;
        let mut persist = |st: &NativeState| save_json_atomic(&native_path, st);
        if s.until.is_some() {
            let device = DeviceSession::new(&self.api, &self.site, &self.zont, true);
            restore(&mut s, &device, now, &mut persist, false)?;
        }
        Ok(Self::state_to_lease(&s))
    }

    fn lease_status(&self) -> LeaseStatus {
        let s = NativeState::read(&self.state_root).unwrap_or_default();
        Self::state_to_lease(&s)
    }
}

/// Expose `native::parse_layout` cleanly via adapter helper when callers inspect configs.
pub fn parse_zont_layout(
    cfg: &serde_json::Value,
    zont: &ZontConfig,
) -> Result<Option<native::WaterLayout>> {
    native::parse_layout(cfg, zont)
}
