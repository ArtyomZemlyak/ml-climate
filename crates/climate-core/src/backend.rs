//! Controller-agnostic heating backend traits (`HeatingBackend`, `TelemetrySource`)
//! and shared domain types for plugging in ZONT, Home Assistant, OpenTherm, MQTT, or simulators.
use crate::config::Result;
use crate::models::heat::ThermalGrid;
use serde::{Deserialize, Serialize};

/// Bounded actuator command issued for a single control slot (typically 10 minutes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActuatorCommand {
    /// Request central heating at the specified supply-water temperature (°C).
    Heat { target_c: i64 },
    /// Temporarily suppress heating demand for one bounded lease window.
    Pause,
    /// Release control and let the controller's autonomous schedule run.
    Hold,
}

/// Live OpenTherm / boiler telemetry snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoilerState {
    pub central_heating: bool,
    pub flame: bool,
    pub dhw_active: bool,
    pub fault: bool,
    pub flow_temp_c: f64,
    pub return_temp_c: Option<f64>,
    pub setpoint_temp_c: f64,
    pub modulation_pct: Option<f64>,
    pub measured_at: i64,
}

/// Controller-agnostic instantaneous room, outdoor, and boiler snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomSnapshot {
    pub timestamp: i64,
    pub room_temp_c: f64,
    pub target_temp_c: f64,
    pub outside_temp_c: f64,
    pub boiler_room_temp_c: Option<f64>,
    pub air_demand: bool,
    pub air_band_c: f64,
    pub boiler: BoilerState,
}

/// Static capabilities advertised by a heating controller backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub name: String,
    pub supports_supply_modulation: bool,
    pub supports_pause_override: bool,
    pub supports_hardware_lease_timer: bool,
    pub lease_duration_secs: i64,
    pub supply_presets_c: Vec<i64>,
    pub min_supply_c: f64,
    pub max_supply_c: f64,
}

/// Verified physical and thermal safety envelope checked before any actuation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafetyEnvelope {
    pub room_min_c: f64,
    pub room_max_c: f64,
    pub pza_cap_c: f64,
    pub max_peak_flow_c: f64,
    pub forecast_1h_low_c: Option<f64>,
    pub forecast_1h_high_c: Option<f64>,
    pub dhw_priority_active: bool,
}

/// Outcome of the RL policy + ML safety envelope arbitration for one slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlDecision {
    pub slot_ts: i64,
    pub command: ActuatorCommand,
    pub rl_supply_c: Option<f64>,
    pub ml_supply_c: Option<f64>,
    pub envelope: SafetyEnvelope,
    pub reason: Option<String>,
}

/// Current lease and fail-safe status reported by a `HeatingBackend`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeaseStatus {
    pub active: bool,
    pub command: ActuatorCommand,
    pub started_at: Option<i64>,
    pub expires_at: Option<i64>,
    pub confirmed: bool,
    pub alarm: bool,
    pub message: String,
}

impl Default for LeaseStatus {
    fn default() -> Self {
        Self {
            active: false,
            command: ActuatorCommand::Hold,
            started_at: None,
            expires_at: None,
            confirmed: false,
            alarm: false,
            message: "Autonomous schedule active".into(),
        }
    }
}

/// Read-only telemetry interface implemented by hardware drivers and simulators.
pub trait TelemetrySource: Send + Sync {
    /// Read the current room, outdoor, and boiler snapshot at `now`.
    fn read_snapshot(&self, now: i64) -> Result<RoomSnapshot>;

    /// Read a 217-bin 10-minute `ThermalGrid` ending at `stamp` (aligned to 600s).
    fn read_thermal_grid(&self, stamp: i64) -> Result<(Vec<i64>, ThermalGrid)>;
}

/// Pluggable heating controller backend supporting bounded timed leases and instant restore.
pub trait HeatingBackend: TelemetrySource {
    /// Advertise static hardware capabilities (presets, hardware timer, supply limits).
    fn capabilities(&self) -> BackendCapabilities;

    /// Apply a bounded actuator command (`Heat`, `Pause`, or `Hold`) for `duration_secs`.
    fn apply_command(
        &mut self,
        cmd: ActuatorCommand,
        duration_secs: i64,
        now: i64,
    ) -> Result<LeaseStatus>;

    /// Immediately return the controller to its native autonomous schedule.
    fn restore_schedule(&mut self, now: i64) -> Result<LeaseStatus>;

    /// Inspect current lease and fail-safe status without mutating hardware.
    fn lease_status(&self) -> LeaseStatus;
}
