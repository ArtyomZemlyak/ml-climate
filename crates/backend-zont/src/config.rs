//! Parameterized ZONT SMART 2.0 PRO hardware configuration loaded from `SiteConfig.backend.zont`.
//! Contains ZERO hardcoded personal device, circuit, sensor, or mode identifiers.
use climate_core::config::{ClimateError, Result, SiteConfig};
use climate_core::models::heat::ThermalChannelPaths;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

fn default_device_type_code() -> String {
    "SMART20_PRO".into()
}
fn default_air_circuit_name() -> String {
    "Heating".into()
}
fn default_normal_mode_name() -> String {
    "Schedule".into()
}
fn default_water_consumer_name() -> String {
    "ML Supply".into()
}
fn default_paired_air_park_temp_c() -> f64 {
    22.0
}
fn default_water_min_temp_c() -> f64 {
    15.0
}
fn default_water_max_temp_c() -> f64 {
    56.0
}
fn default_boiler_max_temp_c() -> f64 {
    70.0
}
fn default_supply_presets_c() -> Vec<i64> {
    vec![36, 40, 44, 48, 50, 56]
}
fn default_max_modes() -> usize {
    13
}
fn default_memory_limit_pct() -> i64 {
    90
}
fn default_prepare_memory_limit_pct() -> i64 {
    85
}
fn default_radio_dbm_min() -> f64 {
    -42.0
}
fn default_true() -> bool {
    true
}

/// Complete site-specific ZONT hardware identifiers and safety caps loaded from `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZontConfig {
    pub device_id: i64,
    #[serde(default = "default_device_type_code")]
    pub device_type_code: String,
    pub air_circuit_id: i64,
    #[serde(default = "default_air_circuit_name")]
    pub air_circuit_name: String,
    pub boiler_circuit_id: i64,
    pub dhw_circuit_id: i64,
    pub adapter_id: i64,
    pub room_sensor_id: i64,
    pub outside_sensor_id: i64,
    pub boiler_room_sensor_id: i64,
    pub normal_mode_id: i64,
    #[serde(default = "default_normal_mode_name")]
    pub normal_mode_name: String,
    pub schedule_timetable_id: i64,
    pub pza_curve_id: i64,
    #[serde(default = "default_water_consumer_name")]
    pub water_consumer_name: String,
    #[serde(default = "default_paired_air_park_temp_c")]
    pub paired_air_park_temp_c: f64,
    #[serde(default = "default_water_min_temp_c")]
    pub water_min_temp_c: f64,
    #[serde(default = "default_water_max_temp_c")]
    pub water_max_temp_c: f64,
    #[serde(default = "default_boiler_max_temp_c")]
    pub boiler_max_temp_c: f64,
    #[serde(default = "default_supply_presets_c")]
    pub supply_presets_c: Vec<i64>,
    #[serde(default)]
    pub legacy_supply_presets_c: Option<Vec<i64>>,
    #[serde(default = "default_max_modes")]
    pub max_modes: usize,
    #[serde(default = "default_memory_limit_pct")]
    pub memory_limit_pct: i64,
    #[serde(default = "default_prepare_memory_limit_pct")]
    pub prepare_memory_limit_pct: i64,
    #[serde(default = "default_radio_dbm_min")]
    pub radio_dbm_min: f64,
    #[serde(default)]
    pub reserved_mode_ids: Vec<i64>,
    /// Optional legacy air-trim mode ID; if configured, enables read-only validation and
    /// stranded-mode safety cleanup back to `normal_mode_id` (NEVER activates legacy trim).
    #[serde(default)]
    pub legacy_trim_mode_id: Option<i64>,
    #[serde(default)]
    pub legacy_trim_mode_name: Option<String>,
    #[serde(default)]
    pub legacy_trim_temp_c: Option<f64>,
    #[serde(default = "default_true")]
    pub require_schedule_match: bool,
}

impl ZontConfig {
    /// Synthetic placeholder ZONT configuration for unit tests and documentation examples.
    pub fn example() -> Self {
        Self {
            device_id: 100_001,
            device_type_code: default_device_type_code(),
            air_circuit_id: 20_001,
            air_circuit_name: default_air_circuit_name(),
            boiler_circuit_id: 20_002,
            dhw_circuit_id: 20_003,
            adapter_id: 4_001,
            room_sensor_id: 4_002,
            outside_sensor_id: 8_001,
            boiler_room_sensor_id: 8_002,
            normal_mode_id: 20_100,
            normal_mode_name: default_normal_mode_name(),
            schedule_timetable_id: 20_101,
            pza_curve_id: 8_010,
            water_consumer_name: default_water_consumer_name(),
            paired_air_park_temp_c: default_paired_air_park_temp_c(),
            water_min_temp_c: default_water_min_temp_c(),
            water_max_temp_c: default_water_max_temp_c(),
            boiler_max_temp_c: default_boiler_max_temp_c(),
            supply_presets_c: default_supply_presets_c(),
            legacy_supply_presets_c: Some(vec![36, 40, 44, 48, 52, 56]),
            max_modes: default_max_modes(),
            memory_limit_pct: default_memory_limit_pct(),
            prepare_memory_limit_pct: default_prepare_memory_limit_pct(),
            radio_dbm_min: default_radio_dbm_min(),
            reserved_mode_ids: Vec::new(),
            legacy_trim_mode_id: None,
            legacy_trim_mode_name: None,
            legacy_trim_temp_c: None,
            require_schedule_match: true,
        }
    }

    /// Deserialize and validate `ZontConfig` from `site.backend.zont`.
    pub fn from_site_config(site: &SiteConfig) -> Result<Self> {
        let raw = site.backend.zont.as_ref().ok_or_else(|| {
            ClimateError::Validation("Missing backend.zont section in config.json".into())
        })?;
        let cfg: Self = serde_json::from_value(raw.clone())?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.device_id <= 0 {
            return Err(ClimateError::Validation("zont.device_id must be > 0".into()));
        }
        let circuit_ids: HashSet<i64> = [
            self.air_circuit_id,
            self.boiler_circuit_id,
            self.dhw_circuit_id,
        ]
        .into();
        if circuit_ids.len() != 3 || circuit_ids.iter().any(|&id| id <= 0) {
            return Err(ClimateError::Validation(
                "zont air/boiler/dhw circuit IDs must be distinct positive integers".into(),
            ));
        }
        if self.adapter_id <= 0
            || self.room_sensor_id <= 0
            || self.outside_sensor_id <= 0
            || self.boiler_room_sensor_id <= 0
            || self.normal_mode_id <= 0
            || self.schedule_timetable_id <= 0
            || self.pza_curve_id <= 0
        {
            return Err(ClimateError::Validation(
                "zont sensor/adapter/mode/timetable/pza IDs must be positive".into(),
            ));
        }
        if self.water_consumer_name.trim().is_empty()
            || self.air_circuit_name.trim().is_empty()
            || self.normal_mode_name.trim().is_empty()
        {
            return Err(ClimateError::Validation(
                "zont names must not be empty".into(),
            ));
        }
        let check_presets = |presets: &[i64], label: &str| -> Result<()> {
            if presets.is_empty()
                || presets.windows(2).any(|w| w[1] <= w[0])
                || presets.iter().any(|&t| !(30..=70).contains(&t))
            {
                return Err(ClimateError::Validation(format!(
                    "{label} must be non-empty strictly increasing integers in 30..=70"
                )));
            }
            Ok(())
        };
        check_presets(&self.supply_presets_c, "supply_presets_c")?;
        if let Some(leg) = &self.legacy_supply_presets_c {
            check_presets(leg, "legacy_supply_presets_c")?;
        }
        if !self.paired_air_park_temp_c.is_finite()
            || !(15.0..=25.0).contains(&self.paired_air_park_temp_c)
            || !self.water_min_temp_c.is_finite()
            || !self.water_max_temp_c.is_finite()
            || !self.boiler_max_temp_c.is_finite()
            || self.water_min_temp_c >= self.water_max_temp_c
            || self.water_max_temp_c > self.boiler_max_temp_c
        {
            return Err(ClimateError::Validation(
                "zont temperature limits invalid".into(),
            ));
        }
        if self.max_modes < self.supply_presets_c.len() + 2
            || !(50..=98).contains(&self.memory_limit_pct)
            || !(40..=95).contains(&self.prepare_memory_limit_pct)
            || !self.radio_dbm_min.is_finite()
        {
            return Err(ClimateError::Validation(
                "zont memory or mode limits invalid".into(),
            ));
        }
        Ok(())
    }

    /// Build the 12 SQLite channel paths required for 10-minute thermal physics models.
    pub fn thermal_channel_paths(&self) -> ThermalChannelPaths {
        let a = self.adapter_id;
        ThermalChannelPaths {
            ch: format!("z3k_boiler_adapter/{a}/s/ch"),
            flame: format!("z3k_boiler_adapter/{a}/s/fl"),
            dhw: format!("z3k_boiler_adapter/{a}/s/dhw"),
            fault: format!("z3k_boiler_adapter/{a}/s/f"),
            rml: format!("z3k_boiler_adapter/{a}/rml"),
            bt: format!("z3k_boiler_adapter/{a}/bt"),
            cs: format!("z3k_boiler_adapter/{a}/cs"),
            outside: format!("z3k_temperature/{}", self.outside_sensor_id),
            boiler_room: format!("z3k_temperature/{}", self.boiler_room_sensor_id),
            room: format!("z3k_radio_sensor/{}/temperature", self.room_sensor_id),
            target: format!("z3k_heating_circuit/{}/target_temp", self.air_circuit_id),
            status: format!("z3k_heating_circuit/{}/status", self.air_circuit_id),
        }
    }

    /// Build the 4 standard monitor channels `[room, outside, setpoint, boiler_room]`.
    pub fn monitor_channel_paths(&self) -> [String; 4] {
        [
            format!("z3k_radio_sensor/{}/temperature", self.room_sensor_id),
            format!("z3k_temperature/{}", self.outside_sensor_id),
            format!("z3k_heating_circuit/{}/target_temp", self.air_circuit_id),
            format!("z3k_temperature/{}", self.boiler_room_sensor_id),
        ]
    }

    pub fn air_mode_id_path(&self) -> String {
        format!("z3k_heating_circuit/{}/mode_id", self.air_circuit_id)
    }

    pub fn water_status_path(wid: i64) -> String {
        format!("z3k_heating_circuit/{wid}/status")
    }

    /// All non-ML mode IDs that must never collide with newly created paired water modes.
    pub fn is_reserved_mode_id(&self, id: i64) -> bool {
        id == self.normal_mode_id
            || self.legacy_trim_mode_id == Some(id)
            || self.reserved_mode_ids.contains(&id)
    }
}
