//! Strict typed direct water-supply supervisor for ZONT SMART 2.0 PRO / Widget v3.
//! Parameterized completely by `SiteConfig` + `ZontConfig` with zero hardcoded personal IDs.
//! Preserves all hardware safety invariants: two-tier 90s return grace, minute-9 `time_left=0`
//! tolerance, pause staggered-expiry guard, fail-closed NaN tolerance, multi-slot lease chaining
//! with `demand_at`/`bus_at`/`restored_at` handover, downward PZA modulation, standby-safe
//! overtemp protection, nearest-preset `<= cap` selection, boundary `restore()`, and `band_goal`.
use crate::config::ZontConfig;
use crate::transport::{DeviceSession, ZontTransport, API_BASE, V3_DEVICES};
use climate_core::config::{
    goal_horizon, parse_iso_timestamp, read_json_opt, validate_profile, ClimateError, Result,
    SiteConfig, AIR_BANDS, BOILER_BANDS, HISTORY_GAP_WARNING,
};
use climate_core::controls::HeatControls;
use climate_core::telemetry::{collect_arrays, unpack_rows, SetpointMask};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn default_native_message() -> String {
    "Работает штатная схема ZONT".into()
}

fn de_i64_lenient<'de, D>(deserializer: D) -> std::result::Result<i64, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Value::deserialize(deserializer)?;
    if let Some(i) = v.as_i64() {
        return Ok(i);
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f >= (i64::MIN as f64)
        && f < (i64::MAX as f64)
    {
        return Ok(f as i64);
    }
    Err(serde::de::Error::custom(
        "expected integer or finite float timestamp",
    ))
}

fn de_opt_i64_lenient<'de, D>(deserializer: D) -> std::result::Result<Option<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Option::<Value>::deserialize(deserializer)?;
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(val) => {
            if let Some(i) = val.as_i64() {
                return Ok(Some(i));
            }
            if let Some(f) = val.as_f64()
                && f.is_finite()
                && f >= (i64::MIN as f64)
                && f < (i64::MAX as f64)
            {
                return Ok(Some(f as i64));
            }
            Err(serde::de::Error::custom(
                "expected integer, finite float, or null",
            ))
        }
    }
}

fn de_finite_f64<'de, D>(deserializer: D) -> std::result::Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Value::deserialize(deserializer)?;
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| serde::de::Error::custom("expected finite number"))
}

fn de_opt_memory<'de, D>(deserializer: D) -> std::result::Result<Option<i64>, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Option::<Value>::deserialize(deserializer)?;
    Ok(v.and_then(|val| {
        if let Some(i) = val.as_i64() {
            Some(i)
        } else {
            val.as_f64()
                .filter(|x| x.is_finite() && *x >= (i64::MIN as f64) && *x <= (i64::MAX as f64))
                .map(|x| x.round() as i64)
        }
    }))
}

/// Fail-closed schedule goal check allowing ±30s around `:00` transitions so
/// minor clock skew between the host and ZONT does not cause false mismatches.
#[inline]
fn goal_matches_boundary(site: &SiteConfig, target_temp: Option<f64>, now: i64) -> bool {
    let Some(t) = target_temp else {
        return false;
    };
    t == site.goal_at(now)
        || t == site.goal_at(now.saturating_sub(30))
        || t == site.goal_at(now.saturating_add(30))
}

fn frame_goal_horizon(frame: &Value, site: &SiteConfig, zont: &ZontConfig, now: i64) -> (f64, f64) {
    if !zont.require_schedule_match
        && let Some(vals) = frame.get("schedule").and_then(|v| v.as_array())
        && let Some(floats) = vals
            .iter()
            .map(|x| x.as_f64())
            .collect::<Option<Vec<f64>>>()
        && let Ok(sched) = validate_profile(&floats)
    {
        return goal_horizon(&sched, site.timezone_offset_hours, now);
    }
    site.goal_horizon(now)
}

/// Strictly check whether a JSON integer timer field is absent, `null`, or exact integer `0`.
/// Non-zero ints, floats, strings, booleans, arrays, and objects return `false` (fail closed).
pub fn is_zero_or_null(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::Number(n)) => n.as_i64() == Some(0),
        _ => false,
    }
}

fn is_zero_temp_or_null(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::Number(n)) => n.as_i64() == Some(0) || n.as_f64() == Some(0.0),
        _ => false,
    }
}

#[derive(Debug, Clone, Eq, Serialize, Deserialize)]
pub struct WaterLayout {
    pub wid: i64,
    pub ids: BTreeMap<String, i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wide: Option<bool>,
}

impl PartialEq for WaterLayout {
    fn eq(&self, other: &Self) -> bool {
        self.wid == other.wid && self.ids == other.ids
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoilerSample {
    #[serde(deserialize_with = "de_i64_lenient")]
    pub at: i64,
    pub request: f64,
    pub flow: f64,
    pub flame: bool,
    pub ch: bool,
    pub dhw: bool,
    pub fault: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservedState {
    pub room: f64,
    #[serde(deserialize_with = "de_finite_f64")]
    pub room_at: f64,
    pub target: f64,
    pub outside: f64,
    pub dhw: f64,
    #[serde(default)]
    pub boiler_room: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReachedEvent {
    #[serde(deserialize_with = "de_i64_lenient")]
    pub at: i64,
    pub flow: f64,
    pub target: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRecord {
    #[serde(deserialize_with = "de_i64_lenient")]
    pub at: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default)]
    pub rl: Option<f64>,
    #[serde(default)]
    pub ml: Option<f64>,
    #[serde(default)]
    pub heat: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_i64_lenient")]
    pub target: Option<i64>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ml_on: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ml_n: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rl_on: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rl_n: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingRequest {
    pub revision: i64,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boiler: Option<f64>,
    #[serde(default, deserialize_with = "de_i64_lenient")]
    pub at: i64,
}

const PUBLIC_NATIVE_KEYS: [&str; 30] = [
    "revision",
    "enabled",
    "prepared",
    "message",
    "air",
    "boiler",
    "checked",
    "flow",
    "bus",
    "memory",
    "decision",
    "desired",
    "sent",
    "until",
    "confirmed",
    "ack",
    "returning",
    "standby",
    "reached",
    "pending",
    "stage",
    "alarm",
    "diagnostic",
    "armed",
    "link",
    "link_checked",
    "last_received",
    "boiler_sample",
    "observed",
    "tested",
];

/// Complete persisted `native.json` state (100% portal JSON contract compatible).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeState {
    pub revision: i64,
    pub enabled: bool,
    #[serde(default)]
    pub prepared: bool,
    #[serde(default = "default_native_message")]
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<WaterLayout>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watch_schedule: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boiler: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub checked: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bus: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_memory"
    )]
    pub memory: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<DecisionRecord>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub slot: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desired: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub sent: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub until: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub confirmed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ack: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub returning: Option<bool>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub return_since: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub restored_at: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub mismatch: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standby: Option<bool>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub standby_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reached: Option<ReachedEvent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<PendingRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub started: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub sync_since: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_sent: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alarm: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub armed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub link_checked: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub last_received: Option<i64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub sample_end: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boiler_sample: Option<BoilerSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<ObservedState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tested: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_resume: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cloud_timeouts: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_read_errs: Option<u8>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_opt_i64_lenient"
    )]
    pub lease_read_err_since: Option<i64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for NativeState {
    fn default() -> Self {
        Self {
            revision: 0,
            enabled: false,
            prepared: false,
            message: default_native_message(),
            layout: None,
            pin: None,
            watch_schedule: None,
            air: None,
            boiler: None,
            checked: None,
            flow: None,
            bus: None,
            memory: None,
            decision: None,
            slot: None,
            desired: None,
            sent: None,
            until: None,
            confirmed: None,
            ack: None,
            returning: None,
            return_since: None,
            restored_at: None,
            mismatch: None,
            standby: None,
            standby_at: None,
            reached: None,
            pending: None,
            stage: None,
            started: None,
            sync_since: None,
            expected: None,
            off_sent: None,
            alarm: None,
            diagnostic: None,
            armed: None,
            link: None,
            link_checked: None,
            last_received: None,
            sample_end: None,
            boiler_sample: None,
            observed: None,
            tested: None,
            auto_resume: None,
            cloud_timeouts: Vec::new(),
            lease_read_errs: None,
            lease_read_err_since: None,
            extra: BTreeMap::new(),
        }
    }
}

impl NativeState {
    pub fn read(root: &Path) -> Result<Self> {
        Ok(read_json_opt(&root.join("native.json"))?.unwrap_or_default())
    }

    /// Public view serialized into `/api/status` using the strict allowlist.
    pub fn public_json(&self) -> Value {
        let mut out = serde_json::Map::new();
        if let Ok(Value::Object(all)) = serde_json::to_value(self) {
            for key in PUBLIC_NATIVE_KEYS {
                if let Some(val) = all.get(key) {
                    out.insert(key.into(), val.clone());
                }
            }
        }
        let wide = self
            .layout
            .as_ref()
            .and_then(|l| l.wide)
            .unwrap_or(false);
        let mut temps: Vec<i64> = self
            .layout
            .as_ref()
            .map(|l| {
                l.ids
                    .keys()
                    .filter(|k| k.as_str() != "0")
                    .filter_map(|k| k.parse::<i64>().ok())
                    .collect()
            })
            .unwrap_or_default();
        temps.sort();
        out.insert("wide".into(), json!(wide));
        out.insert("temperatures".into(), json!(temps));
        Value::Object(out)
    }
}

/// Build a read-only `SetpointMask` for `climate-core::telemetry` from `native.json` & `schedule.json`.
/// Masks synthetic `paired_air_park_temp_c` ONLY when `air_circuit_id/mode_id` holds a managed lease preset.
pub fn setpoint_mask_for_folder(
    device_folder: &Path,
    site: &SiteConfig,
    zont: &ZontConfig,
) -> Option<SetpointMask> {
    let mut roots: Vec<PathBuf> = Vec::with_capacity(2);
    if let Some(parent) = device_folder.parent().filter(|p| !p.as_os_str().is_empty()) {
        roots.push(parent.to_path_buf());
    }
    if let Some(env_root) = std::env::var_os("ML_CLIMATE_STATE_DIR")
        .or_else(|| std::env::var_os("ZONT_STATE_DIRECTORY"))
        .filter(|v| !v.is_empty())
    {
        let env_path = PathBuf::from(env_root);
        if !roots.contains(&env_path) {
            roots.push(env_path);
        }
    }
    let mut found: Option<(PathBuf, HashSet<i64>)> = None;
    for root in &roots {
        if !root.join("native.json").is_file() {
            continue;
        }
        if let Ok(state) = NativeState::read(root)
            && let Some(layout) = state.layout
            && !layout.ids.is_empty()
        {
            found = Some((root.clone(), layout.ids.values().copied().collect()));
            break;
        }
    }
    let (state_root, ids) = found?;
    let mut schedule = site.schedule.hourly_target_c;
    let ordered = std::iter::once(&state_root).chain(roots.iter().filter(|r| *r != &state_root));
    for root in ordered {
        if let Ok(Some(vals)) = read_json_opt::<Vec<f64>>(&root.join("schedule.json"))
            && let Ok(valid) = validate_profile(&vals)
        {
            schedule = valid;
            break;
        }
    }
    Some(SetpointMask {
        mode_path: zont.air_mode_id_path(),
        lease_mode_ids: ids,
        parked_temp_c: zont.paired_air_park_temp_c,
        schedule,
        tz_offset_hours: site.timezone_offset_hours,
    })
}

pub fn zone_json(circuit_id: i64, temp_c: f64) -> Value {
    let setting = if temp_c != 0.0 {
        2730 + (temp_c * 10.0).round_ties_even() as i64
    } else {
        0
    };
    json!({
        "heating_circuit": circuit_id,
        "temperature_setting": setting,
        "adjusting_sensor": Value::Null,
        "pza": Value::Null,
    })
}

pub fn one_by_id(items: &[Value], ident: i64) -> Result<&Value> {
    let mut matches = items
        .iter()
        .filter(|x| x.get("id").and_then(|v| v.as_i64()) == Some(ident));
    let first = matches
        .next()
        .ok_or_else(|| ClimateError::Validation("Проверьте конфигурацию ZONT".into()))?;
    if matches.next().is_some() {
        return Err(ClimateError::Validation(
            "Проверьте конфигурацию ZONT".into(),
        ));
    }
    Ok(first)
}

/// Match `WaterLayout` keys against configured primary or optional legacy preset grids.
pub fn presets<'a>(table: Option<&WaterLayout>, zont: &'a ZontConfig) -> Result<&'a [i64]> {
    let Some(t) = table else {
        return Ok(zont.supply_presets_c.as_slice());
    };
    let keys: HashSet<&str> = t.ids.keys().map(String::as_str).collect();
    let candidates: Vec<&[i64]> = std::iter::once(zont.supply_presets_c.as_slice())
        .chain(zont.legacy_supply_presets_c.as_deref())
        .collect();
    for grid in candidates {
        let expected: HashSet<String> = std::iter::once("0".to_string())
            .chain(grid.iter().map(|v| v.to_string()))
            .collect();
        if keys.len() == expected.len() && expected.iter().all(|k| keys.contains(k.as_str())) {
            return Ok(grid);
        }
    }
    Err(ClimateError::Validation(
        "Неизвестный набор режимов подачи".into(),
    ))
}

/// Validate and parse installed paired water consumer circuit + preset modes.
pub fn parse_layout(cfg: &Value, zont: &ZontConfig) -> Result<Option<WaterLayout>> {
    let circuits = cfg
        .get("heating_circuits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Проверьте конфигурацию ZONT".into()))?;
    let modes = cfg
        .get("heating_modes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Проверьте конфигурацию ZONT".into()))?;

    let wname = zont.water_consumer_name.as_str();
    let matches: Vec<&Value> = circuits
        .iter()
        .filter(|z| z.get("name").and_then(|v| v.as_str()) == Some(wname))
        .collect();
    if matches.is_empty() {
        return Ok(None);
    }
    if matches.len() != 1 || circuits.len() != 4 || modes.len() > zont.max_modes {
        return Err(ClimateError::Validation(
            "Проверьте конфигурацию ZONT".into(),
        ));
    }
    let w = matches[0];
    let wid = w
        .get("id")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| ClimateError::Validation("Проверьте конфигурацию ZONT".into()))?;
    let pza = w.get("pza").and_then(|v| v.as_i64()).unwrap_or(-1);
    let ctrl_empty = w
        .get("control_devices")
        .and_then(|v| v.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(false);
    if wid == zont.air_circuit_id
        || wid == zont.boiler_circuit_id
        || wid == zont.dhw_circuit_id
        || w.get("type").and_then(|v| v.as_i64()) != Some(3)
        || w.get("water_temp_sensor").and_then(|v| v.as_i64()) != Some(zont.adapter_id)
        || !w.get("air_temp_sensor").is_none_or(|v| v.is_null())
        || !(pza == 0 || pza == 255)
        || !ctrl_empty
        || w.get("setting_register").and_then(|v| v.as_i64()) != Some(2058)
        || w.get("heat_request").and_then(|v| v.as_i64()) != Some(2730)
        || w.get("hysteresis").and_then(|v| v.as_f64()) != Some(2.0)
        || w.get("water_max_temperature").and_then(|v| v.as_f64()) != Some(zont.water_max_temp_c)
        || w.get("water_min_temperature").and_then(|v| v.as_f64()) != Some(zont.water_min_temp_c)
    {
        return Err(ClimateError::Validation(
            "Проверьте конфигурацию ZONT".into(),
        ));
    }
    if one_by_id(circuits, zont.boiler_circuit_id)?
        .get("pza")
        .and_then(|v| v.as_i64())
        != Some(zont.pza_curve_id)
        || one_by_id(circuits, zont.air_circuit_id)?
            .get("pza")
            .and_then(|v| v.as_i64())
            != Some(zont.pza_curve_id)
    {
        return Err(ClimateError::Validation(
            "Проверьте конфигурацию ZONT".into(),
        ));
    }

    let managed: Vec<&Value> = modes
        .iter()
        .filter(|m| {
            m.get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.starts_with(wname))
                .unwrap_or(false)
        })
        .collect();
    let candidates: Vec<&[i64]> = std::iter::once(zont.supply_presets_c.as_slice())
        .chain(zont.legacy_supply_presets_c.as_deref())
        .collect();
    let mut chosen_grid: Option<&[i64]> = None;
    for grid in candidates {
        if managed.len() == grid.len() + 1 {
            let all_present = std::iter::once(0i64)
                .chain(grid.iter().copied())
                .all(|t| {
                    let name = format!("{wname} {t}");
                    managed
                        .iter()
                        .filter(|m| m.get("name").and_then(|v| v.as_str()) == Some(name.as_str()))
                        .count()
                        == 1
                });
            if all_present {
                chosen_grid = Some(grid);
                break;
            }
        }
    }
    let grid = chosen_grid.ok_or_else(|| {
        ClimateError::Validation("Проверьте конфигурацию ZONT".into())
    })?;

    let mut ids = BTreeMap::new();
    let mut seen = HashSet::new();
    for t in std::iter::once(0i64).chain(grid.iter().copied()) {
        let name = format!("{wname} {t}");
        let found: Vec<&Value> = modes
            .iter()
            .filter(|m| m.get("name").and_then(|v| v.as_str()) == Some(name.as_str()))
            .collect();
        if found.len() != 1 {
            return Err(ClimateError::Validation(
                "Проверьте конфигурацию ZONT".into(),
            ));
        }
        let m = found[0];
        let expected_zones = json!([
            zone_json(zont.air_circuit_id, zont.paired_air_park_temp_c),
            zone_json(wid, t as f64)
        ]);
        if m.get("heating_zones") != Some(&expected_zones)
            || m.get("max_modulation_level").and_then(|v| v.as_i64()) != Some(0)
            || m.get("setting_register").and_then(|v| v.as_i64()) != Some(10)
        {
            return Err(ClimateError::Validation(
                "Проверьте конфигурацию ZONT".into(),
            ));
        }
        let id = m
            .get("id")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| ClimateError::Validation("Проверьте конфигурацию ZONT".into()))?;
        if zont.is_reserved_mode_id(id) || !seen.insert(id) {
            return Err(ClimateError::Validation(
                "Проверьте конфигурацию ZONT".into(),
            ));
        }
        ids.insert(t.to_string(), id);
    }

    Ok(Some(WaterLayout {
        wid,
        ids,
        wide: None,
    }))
}

/// Verify hardware `io.z3k-state` actually holds all paired presets (not just cloud echo).
pub fn hardware_matches(raw: &Value, expected: &WaterLayout, zont: &ZontConfig) -> bool {
    let Some(io) = raw.pointer("/io/z3k-state").and_then(|v| v.as_object()) else {
        return false;
    };
    for k in [
        zont.boiler_circuit_id,
        zont.air_circuit_id,
        expected.wid,
        zont.adapter_id,
    ] {
        if !io.contains_key(&k.to_string()) {
            return false;
        }
    }
    let ids: HashSet<i64> = expected.ids.values().copied().collect();
    let get_set = |obj: &Value| -> HashSet<i64> {
        obj.get("heating_modes_with_heating_circuit")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
            .unwrap_or_default()
    };
    let air = &io[&zont.air_circuit_id.to_string()];
    let water = &io[&expected.wid.to_string()];
    get_set(water) == ids
        && ids.is_subset(&get_set(air))
        && air.get("target_sensor_id").and_then(|v| v.as_i64()) == Some(zont.room_sensor_id)
        && water.get("target_sensor_id").and_then(|v| v.as_i64()) == Some(zont.adapter_id)
        && ids.iter().all(|id| io.contains_key(&id.to_string()))
}

/// Real boiler PZA cap: while idle, uses configured `SiteConfig.pza_curve` from live outside temp
/// because ZONT's idle `boiler.target_temp` can remain stale.
pub fn boiler_cap<T: ZontTransport>(boiler: &Value, device: &DeviceSession<'_, T>) -> Result<f64> {
    let cap = boiler
        .get("target_temp")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && 5.0 < *v && *v <= device.zont.boiler_max_temp_c)
        .ok_or_else(|| ClimateError::Validation("Invalid boiler target_temp".into()))?;
    if let Some(outside) = device.outside
        && outside.is_finite()
        && (-60.0..=50.0).contains(&outside)
    {
        let curve = (device.site.pza_curve.eval(outside) - 0.1).floor();
        if !device.ch {
            return Ok(curve);
        }
        return Ok(cap.min(curve + 1.0));
    }
    Ok(cap)
}

/// Verify boiler circuit is in `on_request` (or verified `unknown` equivalent).
pub fn on_request<T: ZontTransport>(device: &DeviceSession<'_, T>, b: &Value) -> bool {
    if b.get("is_off").and_then(|v| v.as_bool()).unwrap_or(false)
        || b.get("in_summer_mode")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        || !is_zero_or_null(b.get("time_left"))
        || b.get("status").and_then(|v| v.as_str()) != Some("ok")
    {
        return false;
    }
    let wm = b.get("work_mode").and_then(|v| v.as_str()).unwrap_or("");
    if wm == "on_request" {
        return true;
    }
    if wm != "unknown" || !b.get("current_mode").is_none_or(|v| v.is_null()) {
        return false;
    }
    let Some(cfg) = &device.configuration else {
        return false;
    };
    let Some(circuits) = cfg.get("heating_circuits").and_then(|v| v.as_array()) else {
        return false;
    };
    let Ok(source) = one_by_id(circuits, device.zont.boiler_circuit_id) else {
        return false;
    };
    let Some(io) = &device.boiler_io else {
        return false;
    };
    let ctrl_ok = source
        .get("control_devices")
        .and_then(|v| v.as_array())
        .map(|a| a.len() == 1 && a[0].as_i64() == Some(device.zont.adapter_id))
        .unwrap_or(false);
    let modes_empty = io
        .get("heating_modes_with_heating_circuit")
        .and_then(|v| v.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(false);
    let sp = io.get("setpoint_temp").and_then(|v| v.as_f64());
    let bt = b.get("target_temp").and_then(|v| v.as_f64());
    source.get("type").and_then(|v| v.as_i64()) == Some(0)
        && source.get("setting_register").and_then(|v| v.as_i64()) == Some(2304)
        && source.get("water_temp_sensor").and_then(|v| v.as_i64()) == Some(device.zont.adapter_id)
        && ctrl_ok
        && source.get("pza").and_then(|v| v.as_i64()) == Some(device.zont.pza_curve_id)
        && source.get("heat_request").and_then(|v| v.as_i64()) == Some(0)
        && source
            .get("water_max_temperature")
            .and_then(|v| v.as_f64())
            == Some(device.zont.boiler_max_temp_c)
        && io.get("mode_id").and_then(|v| v.as_i64()) == Some(0)
        && io.get("target_sensor_id").and_then(|v| v.as_i64()) == Some(device.zont.adapter_id)
        && io.get("target_temp").and_then(|v| v.as_f64()) == Some(20.0)
        && io
            .get("heating_mode_time_left")
            .and_then(|v| v.as_i64())
            == Some(0)
        && matches!(io.get("status").and_then(|v| v.as_i64()), Some(0 | 1))
        && modes_empty
        && matches!(
            (sp, bt),
            (Some(s), Some(t))
                if (device.zont.water_min_temp_c..=device.zont.boiler_max_temp_c).contains(&s)
                    && (t - s).abs() < 0.11
        )
}

pub fn read_circuits<T: ZontTransport>(
    device: &DeviceSession<'_, T>,
) -> Result<(Value, Value, Vec<Value>)> {
    let resp = device.call(V3_DEVICES, None)?;
    let devs = resp
        .get("devices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing devices".into()))?;
    let w = one_by_id(devs, device.ident())?;
    if w.get("online").and_then(|v| v.as_bool()) != Some(true)
        || w.pointer("/state/name").and_then(|v| v.as_str()) != Some("online")
    {
        return Err(ClimateError::TransientHttp("Offline".into()));
    }
    let cs = w
        .get("circuits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing circuits".into()))?
        .clone();
    let a = one_by_id(&cs, device.zont.air_circuit_id)?.clone();
    let b = one_by_id(&cs, device.zont.boiler_circuit_id)?.clone();
    if a.get("type").and_then(|v| v.as_str()) != Some("consumer")
        || b.get("type").and_then(|v| v.as_str()) != Some("boiler")
    {
        return Err(ClimateError::Validation("Wrong circuit types".into()));
    }
    Ok((a, b, cs))
}

pub fn activate_circuit_mode<T: ZontTransport>(
    device: &DeviceSession<'_, T>,
    mid: i64,
    circuit: i64,
) -> Result<()> {
    let url = format!("{V3_DEVICES}/{}/modes/{mid}/actions/activate", device.ident());
    device.call(&url, Some(&json!({ "circuit_id": circuit })))?;
    Ok(())
}

/// Read coherent OpenTherm sample (s, cs, bt aligned to exact same timestamp).
pub fn read_boiler_sample<T: ZontTransport>(
    device: &DeviceSession<'_, T>,
    end: i64,
) -> Result<BoilerSample> {
    let resp = device.call(
        &format!("{API_BASE}load_data"),
        Some(&json!({
            "requests": [{
                "device_id": device.ident(),
                "mintime": end - 600,
                "maxtime": end,
                "data_types": ["z3k_boiler_adapter"],
            }]
        })),
    )?;
    let rec = resp
        .get("responses")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| ClimateError::Validation("Missing boiler response".into()))?;
    if rec.get("ok").and_then(|v| v.as_bool()) != Some(true)
        || rec.get("device_id").and_then(|v| v.as_i64()) != Some(device.ident())
    {
        return Err(ClimateError::Validation("Invalid boiler response".into()));
    }
    let mut arrs = Vec::new();
    collect_arrays(rec, "", &mut arrs);
    let map: HashMap<String, &[Value]> = arrs.into_iter().collect();

    let adapter_id = device.zont.adapter_id;
    let mut pts = Vec::with_capacity(3);
    for key in ["s", "cs", "bt"] {
        let p = format!("z3k_boiler_adapter/{adapter_id}/{key}");
        let rows = map
            .get(&p)
            .ok_or_else(|| ClimateError::Validation(format!("Missing {p}")))?;
        let unpacked = unpack_rows(rows)?;
        let (ts, vals) = unpacked
            .last()
            .ok_or_else(|| ClimateError::Validation(format!("Empty {p}")))?;
        let v = vals
            .first()
            .cloned()
            .ok_or_else(|| ClimateError::Validation(format!("Empty val {p}")))?;
        pts.push((*ts, v));
    }
    let at = pts[0].0;
    if !(-10..180).contains(&(end - at)) || pts.iter().any(|(t, _)| *t != at) {
        return Err(ClimateError::TransientHttp(
            "Unaligned boiler sample".into(),
        ));
    }
    let flags = pts[0]
        .1
        .as_array()
        .ok_or_else(|| ClimateError::Validation("Invalid flags".into()))?;
    let target = pts[1]
        .1
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Invalid target".into()))?;
    let flow = pts[2]
        .1
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Invalid flow".into()))?;
    let has = |f: &str| flags.iter().any(|x| x.as_str() == Some(f));
    Ok(BoilerSample {
        at,
        request: target,
        flow,
        flame: has("fl"),
        ch: has("ch"),
        dhw: has("dhw"),
        fault: has("f"),
    })
}

pub fn update_sample(s: &mut NativeState, a: &Value, b: &Value, now: i64) -> Result<()> {
    let ah = a
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Missing or invalid air hysteresis".into()))?;
    let bh = b
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Missing or invalid boiler hysteresis".into()))?;
    let flow = b
        .get("actual_temp")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| {
            ClimateError::Validation("Missing or invalid boiler actual_temp".into())
        })?;
    if (s.air, s.boiler) != (Some(ah), Some(bh)) {
        s.revision += 1;
    }
    s.air = Some(ah);
    s.boiler = Some(bh);
    s.checked = Some(now);
    s.flow = Some(flow);
    Ok(())
}

pub fn fail_state<F: FnMut(&NativeState) -> Result<()>>(
    s: &mut NativeState,
    persist: &mut F,
) -> Result<()> {
    s.armed = None;
    s.enabled = false;
    s.auto_resume = None;
    s.lease_read_errs = None;
    s.lease_read_err_since = None;
    s.standby = None;
    s.standby_at = None;
    s.alarm = Some(true);
    s.message = "Прямая подача остановлена. Проверьте контуры и расписание в ZONT".into();
    s.revision += 1;
    persist(s)
}

/// Fail-closed tolerance check: returns `false` if either input is NaN/Inf or `|a - b| > tol`.
#[inline]
pub fn within_tol(a: f64, b: f64, tol: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= tol
}

pub fn sync_live_telemetry<T: ZontTransport>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    now: i64,
) {
    s.link = Some("verified".into());
    s.link_checked = Some(now);
    if let Some(rx) = device.last_rx {
        s.last_received = Some(rx);
    }
    if let Some(mem) = device.memory_pct {
        s.memory = Some(mem);
    }
    if device.direct && device.bus_at > 0 && device.bus.is_finite() && device.water.is_finite() {
        s.boiler_sample = Some(BoilerSample {
            at: device.bus_at,
            request: device.bus,
            flow: device.water,
            flame: device.flame,
            ch: device.ch,
            dhw: device.dhw,
            fault: device.fault,
        });
    }
}

/// Check whether `ts` falls inside a confirmed, just-restored prior lease window.
pub fn lease_active_at(s: &NativeState, ts: i64) -> bool {
    s.ack.unwrap_or(false)
        && matches!(
            (s.sent, s.restored_at),
            (Some(sent), Some(restored_at)) if sent <= ts && ts <= restored_at
        )
}

fn lease_active_within(s: &NativeState, ts: i64, grace_after: i64) -> bool {
    s.ack.unwrap_or(false)
        && matches!(
            (s.sent, s.restored_at),
            (Some(sent), Some(restored_at)) if sent <= ts && ts <= restored_at.saturating_add(grace_after)
        )
}

fn slot_handover(prior_lease: Option<&NativeState>, stamp: i64, now: i64) -> bool {
    prior_lease.is_some_and(|s| {
        s.slot == Some(stamp - 600)
            && s.ack.unwrap_or(false)
            && matches!(
                (s.sent, s.restored_at),
                (Some(sent), Some(restored_at))
                    if sent <= stamp
                        && restored_at >= stamp - 90
                        && (0..120).contains(&(now - restored_at))
            )
    })
}

fn demand_matches_air<T: ZontTransport>(
    device: &DeviceSession<'_, T>,
    air_active: bool,
    prior_lease: Option<&NativeState>,
    check_ts: i64,
) -> bool {
    if device.demand == air_active {
        return true;
    }
    let Some(s) = prior_lease else {
        return false;
    };
    let Some(restored_at) = s.restored_at else {
        return false;
    };
    if !(lease_active_within(s, device.demand_at, 15)
        && (0..120).contains(&(check_ts - restored_at)))
    {
        return false;
    }
    if !air_active || device.demand {
        return false;
    }
    // Right after restore(), v3 `air.active` flips to `true` immediately while archived
    // `load_data` demand and `load_io` `air_io.status` can still reflect the parked lease for 10-30s.
    true
}

fn is_non_empty_json(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        None | Some(Value::Null) => false,
    }
}

fn is_fresh_dispatch(f: &Value, now: i64, site: &SiteConfig) -> bool {
    let slot = now.div_euclid(600) * 600;
    let origin_ok = f
        .get("origin")
        .and_then(|v| v.as_str())
        .and_then(|o| parse_iso_timestamp(o).ok())
        .is_some_and(|t| t.div_euclid(600) == now.div_euclid(600));
    let plan = f.pointer("/heat_shadow/dispatch").filter(|v| v.is_object());
    let checked = f.get("checked").and_then(|v| v.as_i64());
    let actor_ver = plan
        .and_then(|p| p.pointer("/actor/version"))
        .and_then(|v| v.as_i64());
    f.get("mode").and_then(|v| v.as_str()) == Some("live")
        && matches!(
            f.get("stale"),
            None | Some(Value::Null) | Some(Value::Bool(false))
        )
        && f.get("warning").is_none_or(|v| v.is_null())
        && origin_ok
        && is_non_empty_json(f.get("forecast"))
        && is_non_empty_json(f.get("transition_v1"))
        && checked.is_some_and(|c| (0..site.safety.checked_window_secs).contains(&(now - c)))
        && plan.and_then(|p| p.get("at")).and_then(|v| v.as_i64()) == Some(slot)
        && matches!(actor_ver, Some(2) | Some(3))
        && is_non_empty_json(plan.and_then(|p| p.get("water_shadow")))
}

/// Choose nearest physical ZONT preset within boiler PZA cap (`<= cap`).
pub fn physical_target<T: ZontTransport>(
    temp: i64,
    supply: Option<f64>,
    air: &Value,
    boiler: &Value,
    device: &DeviceSession<'_, T>,
) -> Result<(Option<i64>, Option<String>)> {
    physical_target_with_prior(temp, supply, air, boiler, device, None, 0)
}

/// Choose nearest physical ZONT preset with optional prior-lease bus handover context.
pub fn physical_target_with_prior<T: ZontTransport>(
    temp: i64,
    supply: Option<f64>,
    air: &Value,
    boiler: &Value,
    device: &DeviceSession<'_, T>,
    prior_lease: Option<&NativeState>,
    now: i64,
) -> Result<(Option<i64>, Option<String>)> {
    let air_active = air.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
    if temp == 0 {
        if !air_active {
            // Preemptively hold off native ZONT relay if room is within 0.15 °C of cut-in,
            // preventing a spurious full-PZA burst right after a prior pause expires.
            let near_cut_in = match (
                air.get("actual_temp")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite()),
                air.get("target_temp")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite()),
                air.get("hysteresis")
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite()),
            ) {
                (Some(actual), Some(target_c), Some(hyst)) => {
                    let pre_margin = 0.15f64.min(hyst.max(0.0));
                    actual <= (target_c - hyst + pre_margin).min(target_c)
                }
                _ => false,
            };
            if !near_cut_in {
                return Ok((None, Some("RL выбрал паузу. Запрос уже снят".into())));
            }
        }
        return Ok((Some(0), None));
    }
    let cap = boiler_cap(boiler, device)?;
    if let Some(sup) = supply
        && (!sup.is_finite() || !(15.0..=device.zont.boiler_max_temp_c).contains(&sup))
    {
        return Err(ClimateError::Validation("Invalid ML supply".into()));
    }
    let cfg = device
        .configuration
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing configuration".into()))?;
    let table = parse_layout(cfg, device.zont)?;
    let grid = presets(table.as_ref(), device.zont)?;
    let usable: Vec<i64> = grid.iter().copied().filter(|&t| (t as f64) <= cap).collect();
    if usable.is_empty() {
        return Ok((
            None,
            Some("Нет подходящего режима с учётом ПЗА. Работает расписание".into()),
        ));
    }
    if temp < usable[0] && usable[0].saturating_sub(temp) > 6 {
        return Ok((
            None,
            Some("Нет подходящего режима с учётом ПЗА. Работает расписание".into()),
        ));
    }
    let target = usable
        .iter()
        .copied()
        .min_by(|&a, &b| a.abs_diff(temp).cmp(&b.abs_diff(temp)).then_with(|| a.cmp(&b)))
        .unwrap();
    if device.ch && air_active {
        if !device.bus.is_finite() || !device.water.is_finite() {
            return Err(ClimateError::Validation(
                "Non-finite boiler bus or water temp".into(),
            ));
        }
        let bus_from_prior_lease = prior_lease.is_some_and(|s| {
            lease_active_within(s, device.bus_at, 45)
                && s.restored_at
                    .is_some_and(|ra| (0..120).contains(&(now - ra)))
        });
        let eff_bus = if bus_from_prior_lease { cap } else { device.bus };
        let tf = target as f64;
        let temp_f = temp as f64;
        if tf < eff_bus && (eff_bus <= temp_f || (eff_bus - temp_f).abs() <= (tf - temp_f).abs()) {
            return Ok((
                None,
                Some("Котёл уже греет по ПЗА выше доступной ступени. Работает расписание".into()),
            ));
        }
        if (eff_bus - tf).abs() <= 1.0
            || (!bus_from_prior_lease && eff_bus <= tf + 1.0 && device.water >= tf - 2.0)
        {
            return Ok((
                None,
                Some("Подача уже достаточна. Работает расписание".into()),
            ));
        }
    }
    Ok((Some(target), None))
}

/// Two-tier safe return to ZONT schedule (12s read-only grace, 24s per-tick readback, 90s total deadline).
pub fn restore<T: ZontTransport, F: FnMut(&NativeState) -> Result<()>>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    now: i64,
    persist: &mut F,
    natural: bool,
) -> Result<()> {
    let layout = s
        .layout
        .clone()
        .ok_or_else(|| ClimateError::Validation("Missing layout".into()))?;
    let desired = s
        .desired
        .ok_or_else(|| ClimateError::Validation("Missing desired".into()))?;
    let parked = *layout
        .ids
        .get("0")
        .ok_or_else(|| ClimateError::Validation("Missing parked preset".into()))?;
    let mid = *layout
        .ids
        .get(&desired.to_string())
        .ok_or_else(|| ClimateError::Validation("Missing active preset".into()))?;

    let normal_id = device.zont.normal_mode_id;
    let safety = &device.site.safety;

    let check_restored = || -> Result<(Value, Value, Value, bool, bool)> {
        let (a, b, cs) = read_circuits(device)?;
        let w = one_by_id(&cs, layout.wid)?.clone();
        let am = a.get("current_mode").and_then(|v| v.as_i64());
        let wm = w.get("current_mode").and_then(|v| v.as_i64());
        let a_tgt = a.get("target_temp").and_then(|v| v.as_f64());
        let live_now = now.max(device.api.now_secs());
        let target_ok = a_tgt.is_some_and(f64::is_finite)
            && (!device.zont.require_schedule_match
                || goal_matches_boundary(device.site, a_tgt, now)
                || goal_matches_boundary(device.site, a_tgt, live_now));
        let ok = am == Some(normal_id)
            && wm == Some(parked)
            && w.get("is_off").and_then(|v| v.as_bool()) == Some(true)
            && w.get("active").and_then(|v| v.as_bool()) == Some(false)
            && is_zero_or_null(a.get("time_left"))
            && is_zero_or_null(w.get("time_left"))
            && a.get("is_off").and_then(|v| v.as_bool()) == Some(false)
            && a.get("in_summer_mode").and_then(|v| v.as_bool()) == Some(false)
            && target_ok;
        let manual = !(am == Some(mid) || am == Some(normal_id))
            || !(wm == Some(mid) || wm == Some(parked));
        Ok((a, b, w, ok, manual))
    };

    let manual_settled = |a: &Value, w: &Value, manual: bool| -> bool {
        let am = a.get("current_mode").and_then(|v| v.as_i64());
        let wm = w.get("current_mode").and_then(|v| v.as_i64());
        manual && am != Some(mid) && (desired == 0 || wm != Some(mid))
    };

    let returning_flag = s.returning.unwrap_or(false);
    let read_only_grace = (natural && !returning_flag)
        || (returning_flag
            && s.return_since
                .map(|rs| (0..safety.return_deadline_secs).contains(&(now - rs)))
                .unwrap_or(false));

    let (mut a, mut b, mut w, mut restored, mut manual) = if read_only_grace {
        let started = Instant::now();
        let mut last = None;
        let mut last_err = None;
        for attempt in 0..5 {
            match check_restored() {
                Ok(res) => {
                    let done = res.3 || res.4;
                    last = Some(res);
                    if done {
                        break;
                    }
                }
                Err(e) if e.is_transient() => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
            if attempt == 4
                || started.elapsed() + Duration::from_secs(3)
                    > Duration::from_secs(safety.natural_grace_secs)
            {
                break;
            }
            device.api.sleep_secs(3);
        }
        match last {
            Some(res) => res,
            None => {
                return Err(last_err.unwrap_or_else(|| {
                    ClimateError::CloudTimeout("Transient error during restore grace".into())
                }));
            }
        }
    } else {
        check_restored()?
    };

    let mut err: Option<ClimateError> = None;
    if !restored {
        let wm = w.get("current_mode").and_then(|v| v.as_i64());
        let need_w = wm == Some(mid) && (desired != 0 || !is_zero_or_null(w.get("time_left")));
        let need_a = a.get("current_mode").and_then(|v| v.as_i64()) == Some(mid);
        if need_w || need_a {
            if !s.returning.unwrap_or(false) || s.return_since.is_none() {
                s.returning = Some(true);
                if s.return_since.is_none() {
                    s.return_since = Some(now);
                }
                persist(s)?;
            }
            if need_w {
                if let Err(e) = activate_circuit_mode(device, parked, layout.wid) {
                    if matches!(e, ClimateError::Validation(_)) || e.is_transient() {
                        err = Some(e);
                    } else {
                        return Err(e);
                    }
                }
                match read_circuits(device) {
                    Ok((fresh_a, _, _)) => a = fresh_a,
                    Err(e) if e.is_transient() => {
                        if err.is_none() {
                            err = Some(e);
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
            if a.get("current_mode").and_then(|v| v.as_i64()) == Some(mid)
                && let Err(e) =
                    activate_circuit_mode(device, normal_id, device.zont.air_circuit_id)
            {
                if matches!(e, ClimateError::Validation(_)) || e.is_transient() {
                    if err.is_none() {
                        err = Some(e);
                    }
                } else {
                    return Err(e);
                }
            }
            let started = Instant::now();
            for attempt in 0..9 {
                match check_restored() {
                    Ok(res) => {
                        a = res.0;
                        b = res.1;
                        w = res.2;
                        restored = res.3;
                        manual = res.4;
                        if restored || manual_settled(&a, &w, manual) {
                            break;
                        }
                    }
                    Err(e) if e.is_transient() => {
                        if err.is_none() {
                            err = Some(e);
                        }
                    }
                    Err(e) => return Err(e),
                }
                if attempt == 8
                    || started.elapsed() + Duration::from_secs(3)
                        > Duration::from_secs(safety.return_wait_secs)
                {
                    break;
                }
                device.api.sleep_secs(3);
            }
        }
    }

    if manual_settled(&a, &w, manual) {
        s.enabled = false;
        s.auto_resume = None;
        s.lease_read_errs = None;
        s.lease_read_err_since = None;
        s.alarm = Some(true);
        s.message = "Режим изменён вручную. Приоритет у владельца".into();
        s.until = None;
        s.returning = None;
        s.return_since = None;
        s.restored_at = None;
        persist(s)?;
        return Ok(());
    }

    if !restored {
        let since = s.return_since.unwrap_or(now);
        if (s.ack.unwrap_or(false) || s.auto_resume == Some(true))
            && !s.alarm.unwrap_or(false)
            && (0..safety.return_deadline_secs).contains(&(now - since))
        {
            s.returning = Some(true);
            if s.return_since.is_none() {
                s.return_since = Some(now);
            }
            s.message = "Жду подтверждения возврата расписания от ZONT".into();
            persist(s)?;
            return Ok(());
        }
        if let Some(e) = err {
            return Err(e);
        }
        return Err(ClimateError::Validation("Проверьте возврат в ZONT".into()));
    }

    let done_at = device.api.now_secs().clamp(now, now.saturating_add(60));
    update_sample(s, &a, &b, done_at)?;
    s.lease_read_errs = None;
    s.lease_read_err_since = None;
    s.standby = None;
    s.standby_at = None;
    let sent = s.sent.unwrap_or(0);
    if !s.ack.unwrap_or(false) && done_at < sent + 720 {
        s.enabled = false;
        s.returning = None;
        s.return_since = None;
        s.message = if s.auto_resume == Some(true) {
            "Проверяю возврат после таймаута ZONT (автовозобновление через 12 мин)".into()
        } else {
            "Проверяю возврат после неподтверждённой команды".into()
        };
    } else {
        s.until = None;
        s.returning = None;
        s.return_since = None;
        if s.ack.unwrap_or(false) {
            s.restored_at = Some(done_at);
        } else {
            s.restored_at = None;
        }
        if s.alarm.unwrap_or(false) {
            s.message = "Расписание восстановлено. Прямая подача остановлена до проверки".into();
        } else if s.auto_resume == Some(true) {
            s.message = "Расписание подтверждено. Автовозобновление на следующем шаге".into();
        } else {
            s.message = "Расписание восстановлено. Водяной контур отключён".into();
        }
    }
    persist(s)
}

/// Validate generalized gap-bounded recovery decision.
pub fn recovery_ready(frame: &Value, now: i64, site: &SiteConfig, zont: &ZontConfig) -> bool {
    let Some(p) = frame.get("recovery").filter(|v| v.is_object()) else {
        return false;
    };
    let stamp = now.div_euclid(600) * 600;
    let origin_ok = frame
        .get("origin")
        .and_then(|v| v.as_str())
        .and_then(|s| parse_iso_timestamp(s).ok())
        == Some(stamp);
    let Some(checked) = frame.get("checked").and_then(|v| v.as_i64()) else {
        return false;
    };
    let stale_ok = matches!(
        frame.get("stale"),
        None | Some(Value::Null) | Some(Value::Bool(false))
    );
    let warning_ok = match frame.get("warning") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s == HISTORY_GAP_WARNING,
        _ => false,
    };
    let th = match frame.get("thermal_history") {
        None | Some(Value::Null) => None,
        Some(v) if v.is_object() => Some(v),
        _ => return false,
    };
    let complete = th.and_then(|x| x.get("complete")).and_then(|v| v.as_i64());
    let required = match th.and_then(|x| x.get("required")) {
        None => 216i64,
        Some(v) => match v.as_i64() {
            Some(r) => r,
            None => return false,
        },
    };
    let p_complete_ok = match p.get("complete") {
        None | Some(Value::Null) => true,
        Some(v) => v.as_i64() == complete,
    };
    let gap_bins_ok = match p.get("gap_bins") {
        None => true,
        Some(v) => v.as_i64().is_some_and(|g| (1..=72).contains(&g)),
    };
    let sched_ok = frame
        .get("schedule")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.len() == 24
                && if zont.require_schedule_match {
                    a.iter()
                        .zip(site.schedule.hourly_target_c.iter())
                        .all(|(x, &e)| x.as_f64() == Some(e))
                } else {
                    a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))
                }
        })
        .unwrap_or(false);
    let vals = frame.get("values").and_then(|v| v.as_array());
    let room_v = vals.and_then(|a| a.first()).and_then(|v| v.as_f64());
    let goal_v = vals.and_then(|a| a.get(2)).and_then(|v| v.as_f64());

    let (Some(ml_on), Some(ml_n), Some(rl_on), Some(rl_n)) = (
        p.get("ml_on").and_then(|v| v.as_u64()),
        p.get("ml_n").and_then(|v| v.as_u64()),
        p.get("rl_on").and_then(|v| v.as_u64()),
        p.get("rl_n").and_then(|v| v.as_u64()),
    ) else {
        return false;
    };
    let Some(peak) = p.get("peak").and_then(|v| v.as_f64()) else {
        return false;
    };

    let fc_ok = ["1", "3", "6"].iter().all(|h| {
        p.pointer(&format!("/forecast/{h}"))
            .and_then(|v| v.as_array())
            .map(|a| {
                a.len() == 2
                    && matches!(
                        (a[0].as_f64(), a[1].as_f64()),
                        (Some(lo), Some(hi)) if 19.0 <= lo && lo <= hi && hi <= 27.0
                    )
            })
            .unwrap_or(false)
    });

    p.get("at").and_then(|v| v.as_i64()) == Some(stamp)
        && frame.get("mode").and_then(|v| v.as_str()) == Some("live")
        && stale_ok
        && frame.get("rl_warning").is_none_or(|v| v.is_null())
        && warning_ok
        && frame.get("weather_lag_hours").and_then(|v| v.as_i64()) == Some(0)
        && origin_ok
        && stamp <= checked
        && checked <= now
        && now < stamp + site.safety.slot_window_secs
        && frame.get("air_circuit").and_then(|v| v.as_i64()) == Some(zont.air_circuit_id)
        && sched_ok
        && matches!(complete, Some(c) if c >= 3 && c < required)
        && p_complete_ok
        && gap_bins_ok
        && p.get("goal").and_then(|v| v.as_f64()) == goal_v
        && goal_v.is_some_and(|g| {
            g.is_finite() && (!zont.require_schedule_match || g == site.goal_at(now))
        })
        && matches!(
            (p.get("room").and_then(|v| v.as_f64()), room_v),
            (Some(pr), Some(rv)) if pr.is_finite() && pr == rv
        )
        && p.get("active").and_then(|v| v.as_bool()).is_some()
        && p.get("known_lag").and_then(|v| v.as_bool()).is_some()
        && ml_on <= ml_n
        && ml_n <= 16
        && rl_on <= rl_n
        && rl_n <= 16
        && ml_n.min(rl_n) > 0
        && (5.0 < peak && peak < 65.0)
        && fc_ok
}

/// Evaluate recovery decision against permissions, margins, and boiler PZA cap.
pub fn recovery_target<T: ZontTransport>(
    frame: &Value,
    now: i64,
    room: f64,
    air: &Value,
    boiler: &Value,
    device: &DeviceSession<'_, T>,
    options: &HeatControls,
) -> Result<(Option<i64>, Option<String>)> {
    recovery_target_with_prior(frame, now, room, air, boiler, device, options, None)
}

/// Evaluate recovery decision with optional prior-lease handover context.
pub fn recovery_target_with_prior<T: ZontTransport>(
    frame: &Value,
    now: i64,
    room: f64,
    air: &Value,
    boiler: &Value,
    device: &DeviceSession<'_, T>,
    options: &HeatControls,
    prior_lease: Option<&NativeState>,
) -> Result<(Option<i64>, Option<String>)> {
    let safety = &device.site.safety;
    if !room.is_finite()
        || !(safety.room_min_c < room && room < safety.room_max_c)
        || !recovery_ready(frame, now, device.site, device.zont)
    {
        return Err(ClimateError::Validation("Recovery not ready".into()));
    }
    let p = &frame["recovery"];
    let hold = "RL и защита ML проверили сценарии. Сохраняю расписание".to_string();
    let choice_opt = match p.get("choice") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let t = v
                .as_i64()
                .ok_or_else(|| ClimateError::Validation("Invalid recovery choice".into()))?;
            if !(t == 0 || (30..=70).contains(&t)) {
                return Err(ClimateError::Validation("Invalid recovery temp".into()));
            }
            Some(t)
        }
    };
    let ml_supply = match p.get("ml_supply") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let sup = v
                .as_f64()
                .filter(|x| x.is_finite() && (15.0..=device.zont.boiler_max_temp_c).contains(x))
                .ok_or_else(|| ClimateError::Validation("Invalid recovery ml_supply".into()))?;
            Some(sup)
        }
    };
    let Some(temp) = choice_opt else {
        return Ok((None, Some(hold)));
    };
    let known_lag = p
        .get("known_lag")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let band = p
        .get("band")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    let active = p.get("active").and_then(|v| v.as_bool());
    let p_room = p.get("room").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
    let p_goal = p.get("goal").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
    let air_hyst = air
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    let air_active = air.get("active").and_then(|v| v.as_bool());
    let stamp = now.div_euclid(600) * 600;
    let handover = slot_handover(prior_lease, stamp, now);
    let active_lag_ok = active == air_active
        || (active == Some(false) && air_active == Some(true) && (handover || temp == 0));
    if !known_lag
        || band.is_none()
        || band != air_hyst
        || air_active.is_none()
        || !active_lag_ok
        || !air_active.is_some_and(|aa| demand_matches_air(device, aa, prior_lease, now))
        || !within_tol(room, p_room, 0.2)
        || (device.zont.require_schedule_match && device.site.goal_at(now + 780) != p_goal)
    {
        return Ok((None, Some(hold)));
    }
    if !options.allows(temp != 0) {
        return Ok((None, Some("Команда запрещена в настройках RL".into())));
    }
    let low = p
        .pointer("/forecast/1/0")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| ClimateError::Validation("Missing recovery forecast low".into()))?;
    let high = p
        .pointer("/forecast/1/1")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| ClimateError::Validation("Missing recovery forecast high".into()))?;
    let peak = p
        .get("peak")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| ClimateError::Validation("Missing recovery peak".into()))?;
    let rl_on = p
        .get("rl_on")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| ClimateError::Validation("Missing recovery rl_on".into()))?;
    let rl_n = p
        .get("rl_n")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| ClimateError::Validation("Missing recovery rl_n".into()))?;
    let (min_g, max_g) = frame_goal_horizon(frame, device.site, device.zont, now);
    if temp != 0 {
        if rl_on != rl_n {
            return Err(ClimateError::Validation(
                "Unanimous RL heat required".into(),
            ));
        }
        if room >= max_g + 0.35
            || high > max_g + 0.5
            || peak >= 62.0
            || (options.band > 0.0 && high > max_g - options.band)
        {
            return Ok((None, Some(hold)));
        }
    } else {
        if rl_on != 0 {
            return Err(ClimateError::Validation(
                "Unanimous RL pause required".into(),
            ));
        }
        if room < min_g - 0.5
            || low < min_g - 0.6
            || (options.band > 0.0 && low < min_g + options.band)
        {
            return Ok((None, Some(hold)));
        }
    }
    physical_target_with_prior(temp, ml_supply, air, boiler, device, prior_lease, now)
}

/// Submit a typed UI request into `native.json`.
pub fn submit_request(
    s: &mut NativeState,
    req: &Value,
    ready: bool,
    now: i64,
) -> Result<Option<&'static str>> {
    let obj = req
        .as_object()
        .ok_or_else(|| ClimateError::Validation("Bad request".into()))?;
    let rev = obj
        .get("revision")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| ClimateError::Validation("Bad revision".into()))?;
    let action = obj
        .get("action")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ClimateError::Validation("Bad action".into()))?;
    if !matches!(action, "bands" | "prepare" | "start" | "arm" | "stop" | "check") {
        return Err(ClimateError::Validation("Unsupported action".into()));
    }
    let is_bands = action == "bands";
    let expected_keys: HashSet<&str> = if is_bands {
        ["revision", "action", "air", "boiler"].into()
    } else {
        ["revision", "action"].into()
    };
    if obj.len() != expected_keys.len() || !obj.keys().all(|k| expected_keys.contains(k.as_str())) {
        return Err(ClimateError::Validation("Unexpected fields".into()));
    }
    let (mut air_v, mut boiler_v) = (None, None);
    if is_bands {
        let a = obj
            .get("air")
            .and_then(|v| v.as_f64())
            .filter(|v| AIR_BANDS.contains(v))
            .ok_or_else(|| ClimateError::Validation("Bad air band".into()))?;
        let b = obj
            .get("boiler")
            .and_then(|v| v.as_f64())
            .filter(|v| BOILER_BANDS.contains(v))
            .ok_or_else(|| ClimateError::Validation("Bad boiler band".into()))?;
        air_v = Some(a);
        boiler_v = Some(b);
    }

    if action == "check" {
        if rev != s.revision || !s.alarm.unwrap_or(false) || s.until.is_some() || s.stage.is_some()
        {
            return Ok(Some("unavailable"));
        }
        s.enabled = false;
        s.auto_resume = None;
        s.pending = Some(PendingRequest {
            revision: rev,
            action: action.into(),
            air: None,
            boiler: None,
            at: now,
        });
        s.message = "Сверяю расписание и настройки".into();
    } else if action != "stop" {
        if rev != s.revision {
            return Ok(Some("changed"));
        }
        if !ready
            || s.alarm.unwrap_or(false)
            || s.pending.is_some()
            || s.stage.is_some()
            || s.until.is_some()
            || s.enabled
            || s.armed.unwrap_or(false)
        {
            return Ok(Some("unavailable"));
        }
        if !(0..750).contains(&(now - s.checked.unwrap_or(0)))
            || (action == "start" && !s.prepared)
        {
            return Ok(Some("unavailable"));
        }
        if action == "prepare" && s.prepared {
            return Ok(Some("changed"));
        }
        if action == "arm" {
            if !s.watch_schedule.unwrap_or(false)
                || !s.prepared
                || s.layout.is_none()
                || s.link.as_deref() != Some("verified")
                || !(0..150).contains(&(now - s.link_checked.unwrap_or(0)))
            {
                return Ok(Some("unavailable"));
            }
            s.armed = Some(true);
            s.auto_resume = None;
            s.message = "ML и RL ждут непрерывную историю. Работает расписание".into();
            s.revision += 1;
            return Ok(None);
        }
        if is_bands && air_v == s.air && boiler_v == s.boiler {
            return Ok(None);
        }
        s.auto_resume = None;
        s.pending = Some(PendingRequest {
            revision: rev,
            action: action.into(),
            air: air_v,
            boiler: boiler_v,
            at: now,
        });
        s.message = "Заявка принята. Ожидаю проверку ZONT".into();
    } else {
        s.pending = None;
        s.armed = None;
        s.enabled = false;
        s.auto_resume = None;
        s.lease_read_errs = None;
        s.lease_read_err_since = None;
        s.message = if s.until.is_none() {
            "Прямое управление отключено".into()
        } else {
            "Возвращаю расписание".into()
        };
    }
    s.revision += 1;
    Ok(None)
}

/// Confirm that a newly activated 10-minute timed mode appears on both air and water circuits.
pub fn confirm_mode<T: ZontTransport>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    mid: i64,
) -> Result<(Value, Value, Vec<Value>)> {
    let layout = s
        .layout
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing layout".into()))?;
    let parked = *layout
        .ids
        .get("0")
        .ok_or_else(|| ClimateError::Validation("Missing parked preset".into()))?;
    let normal_id = device.zont.normal_mode_id;
    let park_temp = device.zont.paired_air_park_temp_c;
    let started = Instant::now();
    let mut air_ready = false;
    let mut last_a = Value::Null;
    let mut last_w = Value::Null;
    let mut last_transient: Option<ClimateError> = None;

    for attempt in 0..8 {
        let (a, b, cs) = match read_circuits(device) {
            Ok(v) => v,
            Err(e) if e.is_transient() => {
                last_transient = Some(e);
                if attempt == 7
                    || started.elapsed() + Duration::from_secs(3)
                        > Duration::from_secs(device.site.safety.return_wait_secs)
                {
                    break;
                }
                device.api.sleep_secs(3);
                continue;
            }
            Err(e) => return Err(e),
        };
        let w = one_by_id(&cs, layout.wid)?.clone();
        let am = a.get("current_mode").and_then(|v| v.as_i64());
        let wm = w.get("current_mode").and_then(|v| v.as_i64());
        if !(am == Some(normal_id) || am == Some(mid))
            || a.get("status").and_then(|v| v.as_str()) != Some("ok")
            || b.get("status").and_then(|v| v.as_str()) != Some("ok")
            || a.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true)
            || a.get("in_summer_mode")
                .and_then(|v| v.as_bool())
                .unwrap_or(true)
            || !(wm == Some(mid) || wm == Some(parked))
        {
            return Err(ClimateError::Validation("Unexpected circuit state".into()));
        }
        let a_tl_ok = a
            .get("time_left")
            .and_then(|v| v.as_i64())
            .is_some_and(|tl| (1..=10).contains(&tl));
        let w_tl_ok = w
            .get("time_left")
            .and_then(|v| v.as_i64())
            .is_some_and(|tl| (1..=10).contains(&tl));
        air_ready = am == Some(mid)
            && a.get("target_temp").and_then(|v| v.as_f64()) == Some(park_temp)
            && a.get("active").and_then(|v| v.as_bool()) == Some(false)
            && a_tl_ok;
        if air_ready && wm == Some(mid) && w_tl_ok {
            return Ok((a, b, cs));
        }
        last_a = a;
        last_w = w;
        if attempt == 7
            || started.elapsed() + Duration::from_secs(3)
                > Duration::from_secs(device.site.safety.return_wait_secs)
        {
            break;
        }
        device.api.sleep_secs(3);
    }

    if last_a.is_null()
        && let Some(e) = last_transient
    {
        return Err(e);
    }

    let zone = if air_ready { "Подача" } else { "Воздух" };
    let z = if air_ready { &last_w } else { &last_a };
    let detail = if z.get("current_mode").and_then(|v| v.as_i64()) != Some(mid) {
        " · режим не подтверждён"
    } else if is_zero_or_null(z.get("time_left")) {
        " · нет подтверждения таймера"
    } else {
        " · состояние не подтверждено"
    };
    s.diagnostic = Some(format!("{zone}{detail}"));
    Err(ClimateError::Validation("Unconfirmed timed mode".into()))
}

/// Inspect active 10-minute lease against OpenTherm bus confirmation (including minute-9 `time_left=0`).
pub fn inspect_lease<T: ZontTransport>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    now: i64,
    a: &Value,
    b: &Value,
    cs: &[Value],
) -> Result<()> {
    let target = s.desired.unwrap_or(0);
    let layout = s
        .layout
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing layout".into()))?;
    let w = one_by_id(cs, layout.wid)?;
    let mid = *layout
        .ids
        .get(&target.to_string())
        .ok_or_else(|| ClimateError::Validation("Missing preset id".into()))?;
    let max_min = match (s.until, s.sent) {
        (Some(u), Some(st)) if u > st => (u.saturating_sub(st).saturating_add(59) / 60).max(10),
        _ => 10,
    };
    let finishing = s.ack.unwrap_or(false)
        && s.until
            .is_some_and(|u| now >= u.saturating_sub(device.site.safety.finish_grace_secs));
    let timer_ok = |z: &Value| -> bool {
        match z.get("time_left") {
            None | Some(Value::Null) => finishing,
            Some(v) => v.as_i64().is_some_and(|tl| {
                if finishing {
                    (0..=max_min).contains(&tl)
                } else {
                    (1..=max_min).contains(&tl)
                }
            }),
        }
    };
    let a_tl_ok = timer_ok(a);
    let w_tl_ok = timer_ok(w);
    if a.get("current_mode").and_then(|v| v.as_i64()) != Some(mid)
        || w.get("current_mode").and_then(|v| v.as_i64()) != Some(mid)
        || a.get("target_temp").and_then(|v| v.as_f64()) != Some(device.zont.paired_air_park_temp_c)
        || a.get("active").and_then(|v| v.as_bool()) != Some(false)
        || a.get("status").and_then(|v| v.as_str()) != Some("ok")
        || b.get("status").and_then(|v| v.as_str()) != Some("ok")
        || a.get("in_summer_mode")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
        || a.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true)
        || !a_tl_ok
        || !w_tl_ok
    {
        return Err(ClimateError::Validation("Lease state mismatch".into()));
    }
    let w_ok = if target != 0 {
        w.get("target_temp").and_then(|v| v.as_f64()) == Some(target as f64)
            && w.get("status").and_then(|v| v.as_str()) == Some("ok")
            && w.get("is_off").and_then(|v| v.as_bool()) == Some(false)
    } else {
        w.get("is_off").and_then(|v| v.as_bool()) == Some(true)
            && w.get("active").and_then(|v| v.as_bool()) == Some(false)
    };
    if !w_ok {
        return Err(ClimateError::Validation("Water zone state mismatch".into()));
    }

    s.ack = Some(true);
    s.lease_read_errs = None;
    s.lease_read_err_since = None;
    s.message = "ZONT принял режим. Проверяю задание на шине".into();
    let sent = s.sent.unwrap_or(0);
    if device.bus_at > sent {
        s.bus = Some(device.bus);
        s.flow = Some(device.water);
        s.standby = Some(false);
        let w_active = w.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
        let b_tgt = b.get("target_temp").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let tf = target as f64;
        let bus_matches = (device.bus - tf).abs() <= 1.0 && (b_tgt - tf).abs() <= 1.0;
        let standby_margin = (s.boiler.filter(|v| v.is_finite()).unwrap_or(5.0) * 0.5 + 0.5)
            .clamp(2.0, 5.5);
        if (target != 0 && w_active && device.ch && bus_matches) || (target == 0 && !device.ch) {
            s.confirmed = Some(device.bus_at);
            s.message = if target != 0 {
                "Задание подтверждено по шине".into()
            } else {
                "Пауза подтверждена по шине".into()
            };
        } else if target != 0 && w_active && !device.ch && bus_matches {
            // OpenTherm bus and boiler circuit already hold our exact preset; boiler is in normal
            // burner anti-cycling / ignition standby (not a bus mismatch).
            s.confirmed = Some(device.bus_at);
            s.standby = Some(true);
            s.standby_at.get_or_insert(now);
            s.message = "Задание на шине (котёл в паузе/антицикле)".into();
        } else if target != 0 && !device.ch && !w_active && device.water >= tf - standby_margin {
            // Water is already warm enough inside ZONT's boiler hysteresis band: boiler is off
            // as expected and ZONT does not flush a new OpenTherm `cs` until `w_active` wakes up.
            s.standby = Some(true);
            s.standby_at.get_or_insert(now);
            s.message = "Вода уже достаточно тёплая. Запрос нагрева снят".into();
        } else {
            let mm = *s.mismatch.get_or_insert(now);
            let woke_from_standby = s.standby_at.is_some();
            if now.saturating_sub(mm) >= 120
                || (!woke_from_standby && s.confirmed.is_none() && now.saturating_sub(sent) >= 180)
            {
                s.diagnostic = Some(format!(
                    "bus={:.1} b_tgt={:.1} water={:.1} target={} ch={} w_active={}",
                    device.bus, b_tgt, device.water, target, device.ch, w_active
                ));
                return Err(ClimateError::Validation("Bus confirmation mismatch".into()));
            }
            return Ok(());
        }
        s.mismatch = None;
    }
    if !(s.standby.unwrap_or(false) || s.confirmed.is_some() || now.saturating_sub(sent) < 180) {
        return Err(ClimateError::Validation("Timed out waiting for bus".into()));
    }
    Ok(())
}

fn find_device_in_list(devices: &[Value], ident: i64) -> Result<&Value> {
    let mut matches = devices.iter().filter(|v| {
        v.get("device_id")
            .or_else(|| v.get("id"))
            .and_then(|id| id.as_i64())
            == Some(ident)
    });
    let first = matches
        .next()
        .ok_or_else(|| ClimateError::Validation("Device not found".into()))?;
    if matches.next().is_some() {
        return Err(ClimateError::Validation("Duplicate device id".into()));
    }
    Ok(first)
}

pub fn fetch_config<T: ZontTransport>(device: &DeviceSession<'_, T>) -> Result<Value> {
    let resp = device.call(&format!("{API_BASE}devices"), Some(&json!({ "load_io": false })))?;
    let devs = resp
        .get("devices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing devices".into()))?;
    let raw = find_device_in_list(devs, device.ident())?;
    let now = device.api.now_secs();
    let last_rx = raw.get("last_receive_time").and_then(|v| v.as_i64());
    if raw.get("online").and_then(|v| v.as_bool()) != Some(true)
        || raw.pointer("/device_type/code").and_then(|v| v.as_str())
            != Some(device.zont.device_type_code.as_str())
        || !last_rx.is_some_and(|rx| (-10..180).contains(&(now - rx)))
    {
        return Err(ClimateError::Validation(
            "Проверьте конфигурацию ZONT".into(),
        ));
    }
    let cfg = raw
        .get("z3k_config")
        .ok_or_else(|| ClimateError::Validation("Missing z3k_config".into()))?;
    let circuits = cfg
        .get("heating_circuits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing heating_circuits".into()))?;
    let a = one_by_id(circuits, device.zont.air_circuit_id)?;
    let b = one_by_id(circuits, device.zont.boiler_circuit_id)?;
    let b_devs: Option<Vec<i64>> = b
        .get("control_devices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.iter().map(|v| v.as_i64()).collect());
    if a.get("type").and_then(|v| v.as_i64()) != Some(3)
        || a.get("air_temp_sensor").and_then(|v| v.as_i64()) != Some(device.zont.room_sensor_id)
        || a.get("water_temp_sensor").and_then(|v| v.as_i64()) != Some(device.zont.adapter_id)
        || a.get("pza").and_then(|v| v.as_i64()) != Some(device.zont.pza_curve_id)
        || a.get("heat_request").and_then(|v| v.as_i64()) != Some(2730)
        || a.get("setting_register").and_then(|v| v.as_i64()) != Some(2048)
        || b.get("type").and_then(|v| v.as_i64()) != Some(0)
        || b_devs.as_deref() != Some(&[device.zont.adapter_id])
        || b.get("water_max_temperature").and_then(|v| v.as_f64())
            != Some(device.zont.boiler_max_temp_c)
        || cfg.get("timezone").and_then(|v| v.as_i64())
            != Some(device.site.timezone_offset_hours as i64)
    {
        return Err(ClimateError::Validation(
            "Проверьте конфигурацию ZONT".into(),
        ));
    }
    Ok(cfg.clone())
}

/// Read-only hardware link & mode-table verification.
pub fn link_status<T: ZontTransport>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    now: i64,
) -> Result<String> {
    let resp = device.call(&format!("{API_BASE}devices"), Some(&json!({ "load_io": true })))?;
    let devs = resp
        .get("devices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing devices".into()))?;
    let raw = find_device_in_list(devs, device.ident())?;
    let received = raw
        .get("last_receive_time")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let online = raw.get("online").and_then(|v| v.as_bool()).unwrap_or(false);
    let ready = online && (-10..180).contains(&(now - received));
    let link = if !ready {
        "offline".to_string()
    } else {
        let matches = s
            .layout
            .as_ref()
            .and_then(|expected| {
                let cfg = raw.get("z3k_config")?;
                let parsed = parse_layout(cfg, device.zont).ok().flatten()?;
                Some(hardware_matches(raw, expected, device.zont) && &parsed == expected)
            })
            .unwrap_or(false);
        if matches {
            "verified".to_string()
        } else {
            "unverified".to_string()
        }
    };
    s.link = Some(link.clone());
    s.link_checked = Some(now);
    s.last_received = Some(received);
    Ok(link)
}

/// Verify explicit successful `Sync_z3k_config` raw event.
pub fn sync_confirmed<T: ZontTransport>(
    device: &DeviceSession<'_, T>,
    since: i64,
    now: i64,
) -> Result<bool> {
    let upper = now.saturating_add(10);
    let resp = device.call(
        &format!("{API_BASE}raw_events"),
        Some(&json!({
            "device_id": device.ident(),
            "only": ["Sync_z3k_config"],
            "mintime": since,
            "maxtime": upper,
        })),
    )?;
    let events = resp
        .get("events")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing events".into()))?;
    let matching: Vec<(i64, &Value)> = events
        .iter()
        .filter_map(|e| {
            let arr = e.as_array()?;
            let ts = arr.get(1)?.as_i64()?;
            let kind = arr.get(2)?.as_str()?;
            if kind == "Sync_z3k_config" && (since..=upper).contains(&ts) {
                Some((ts, e))
            } else {
                None
            }
        })
        .collect();
    if matching.is_empty() {
        return Ok(false);
    }
    let latest = matching.iter().map(|(t, _)| *t).max().unwrap();
    let ok = matching
        .iter()
        .filter(|(t, _)| *t == latest)
        .all(|(_, e)| {
            e.as_array()
                .and_then(|a| a.get(6))
                .and_then(|p| p.pointer("/command_args/fail"))
                .and_then(|v| v.as_bool())
                == Some(false)
        });
    Ok(ok)
}

/// Verify radio room sensor timestamp against epoch or matching archived packet.
pub fn radio_timestamp<T: ZontTransport>(
    device: &DeviceSession<'_, T>,
    room: &Value,
    now: i64,
) -> Result<f64> {
    let stamp = room
        .get("state_time")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Invalid radio state_time".into()))?;
    if stamp >= 1_000_000_000.0 {
        let delta = (now as f64) - stamp;
        if !(-10.0..900.0).contains(&delta) {
            return Err(ClimateError::Validation("Stale radio sensor".into()));
        }
        return Ok(stamp);
    }
    let resp = device.call(
        &format!("{API_BASE}load_data"),
        Some(&json!({
            "requests": [{
                "device_id": device.ident(),
                "mintime": now - 900,
                "maxtime": now,
                "data_types": ["z3k_radio_sensor"],
            }]
        })),
    )?;
    let rec = resp
        .get("responses")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| ClimateError::Validation("Missing radio response".into()))?;
    if rec.get("ok").and_then(|v| v.as_bool()) != Some(true)
        || rec.get("device_id").and_then(|v| v.as_i64()) != Some(device.ident())
    {
        return Err(ClimateError::Validation("Invalid radio response".into()));
    }
    let mut arrs = Vec::new();
    collect_arrays(rec, "", &mut arrs);
    let map: HashMap<String, &[Value]> = arrs.into_iter().collect();

    let radio_id = device.zont.room_sensor_id;
    let mut pts = Vec::with_capacity(3);
    for key in ["temperature", "flags", "dbm"] {
        let p = format!("z3k_radio_sensor/{radio_id}/{key}");
        let rows = map
            .get(&p)
            .ok_or_else(|| ClimateError::Validation(format!("Missing {p}")))?;
        let unpacked = unpack_rows(rows)?;
        let (ts, vals) = unpacked
            .last()
            .ok_or_else(|| ClimateError::Validation(format!("Empty {p}")))?;
        let v = vals
            .first()
            .cloned()
            .ok_or_else(|| ClimateError::Validation(format!("Empty val {p}")))?;
        pts.push((*ts, v));
    }
    let at = pts[0].0;
    if !(-10..900).contains(&(now - at)) || pts.iter().any(|(t, _)| *t != at) {
        return Err(ClimateError::Validation("Unaligned radio sample".into()));
    }
    let temp = pts[0].1.as_f64();
    let flags = pts[1].1.as_i64();
    let dbm = pts[2].1.as_f64().unwrap_or(-99.0);
    if temp != room.get("temperature").and_then(|v| v.as_f64())
        || flags != Some(0)
        || !(device.zont.radio_dbm_min < dbm && dbm < 0.0)
    {
        return Err(ClimateError::Validation("Radio sensor mismatch".into()));
    }
    Ok(at as f64)
}

/// Read-only minute checks, including the parked ML consumer when installed.
pub fn observe_schedule<T: ZontTransport>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    now: i64,
) -> Result<()> {
    s.observed = None;
    s.link = Some("unverified".into());
    s.link_checked = Some(now);
    let resp = device.call(&format!("{API_BASE}devices"), Some(&json!({ "load_io": true })))?;
    let devs = resp
        .get("devices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing devices".into()))?;
    let raw = find_device_in_list(devs, device.ident())?;
    let end = raw
        .get("last_receive_time")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    s.last_received = Some(end);
    if raw.get("online").and_then(|v| v.as_bool()) != Some(true)
        || !(-10..180).contains(&(now - end))
    {
        s.link = Some("offline".into());
        s.message = "Нет связи с контроллером. Коррекция выключена".into();
        return Ok(());
    }
    let io = raw
        .pointer("/io/z3k-state")
        .and_then(|v| v.as_object())
        .ok_or_else(|| ClimateError::Validation("Missing z3k-state".into()))?;
    let get_io = |k: i64| -> Result<&Value> {
        io.get(&k.to_string())
            .ok_or_else(|| ClimateError::Validation(format!("Missing io {k}")))
    };
    let z = device.zont;
    let air = get_io(z.air_circuit_id)?;
    let room = get_io(z.room_sensor_id)?;
    let weather = get_io(z.outside_sensor_id)?;
    let boiler = get_io(z.adapter_id)?;
    let dhw = get_io(z.dhw_circuit_id)?;

    let bs = read_boiler_sample(device, now.min(end))?;
    let bs_fault = bs.fault;
    let bs_flow = bs.flow;
    s.boiler_sample = Some(bs);

    let boiler_status_ok = [
        "no_adapter_connection",
        "no_boiler_connection",
        "boiler_fail",
        "no_valid_params",
    ]
    .iter()
    .all(|k| {
        boiler
            .pointer(&format!("/status/{k}"))
            .and_then(|v| v.as_bool())
            == Some(false)
    });
    if raw.pointer("/device_type/code").and_then(|v| v.as_str())
        != Some(z.device_type_code.as_str())
        || bs_fault
        || !boiler_status_ok
    {
        return Err(ClimateError::Validation("Boiler adapter fault".into()));
    }
    if air.get("target_sensor_id").and_then(|v| v.as_i64()) != Some(z.room_sensor_id)
        || room.get("sensor_ok").and_then(|v| v.as_bool()) != Some(true)
        || weather.get("sensor_ok").and_then(|v| v.as_bool()) != Some(true)
        || dhw.get("target_sensor_id").and_then(|v| v.as_i64()) != Some(z.adapter_id)
    {
        return Err(ClimateError::Validation("Sensor check failed".into()));
    }
    let room_at = radio_timestamp(device, room, now)?;
    let cfg = raw
        .get("z3k_config")
        .ok_or_else(|| ClimateError::Validation("Missing z3k_config".into()))?;
    if parse_layout(cfg, z)? != s.layout
        || cfg.get("timezone").and_then(|v| v.as_i64())
            != Some(device.site.timezone_offset_hours as i64)
    {
        return Err(ClimateError::Validation("Layout or timezone mismatch".into()));
    }
    s.memory = raw
        .pointer("/io/memory-use-state/percents")
        .and_then(|v| v.as_i64());
    if let Some(expected) = &s.layout {
        if !s.prepared || !hardware_matches(raw, expected, z) {
            return Err(ClimateError::Validation("Hardware mode table mismatch".into()));
        }
        let parked = get_io(expected.wid)?;
        let off_id = expected.ids.get("0").copied();
        if parked.get("mode_id").and_then(|v| v.as_i64()) != off_id
            || !is_zero_or_null(parked.get("heating_mode_time_left"))
            || !is_zero_temp_or_null(parked.get("target_temp"))
        {
            return Err(ClimateError::Validation("ML water circuit not parked".into()));
        }
        if !matches!(s.memory, Some(m) if (1..=z.memory_limit_pct).contains(&m)) {
            s.message = "Проверьте память ZONT. Команды приостановлены".into();
            return Ok(());
        }
    }
    let circuits = cfg
        .get("heating_circuits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing heating_circuits".into()))?;
    let a = one_by_id(circuits, z.air_circuit_id)?;
    let b = one_by_id(circuits, z.boiler_circuit_id)?;
    let b_devs: Option<Vec<i64>> = b
        .get("control_devices")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.iter().map(|x| x.as_i64()).collect());
    if a.get("pza").and_then(|v| v.as_i64()) != Some(z.pza_curve_id)
        || b.get("pza").and_then(|v| v.as_i64()) != Some(z.pza_curve_id)
        || b_devs.as_deref() != Some(&[z.adapter_id])
    {
        return Err(ClimateError::Validation(
            "PZA or boiler control mismatch".into(),
        ));
    }
    if s.layout.is_some() {
        let a_hyst = a
            .get("hysteresis")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let b_hyst = b
            .get("hysteresis")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        if a_hyst.is_none()
            || b_hyst.is_none()
            || a_hyst != s.pin.or(s.air)
            || b_hyst != s.boiler
        {
            return Err(ClimateError::Validation("Hysteresis mismatch".into()));
        }
    }
    let expected_goal = device.site.goal_at(now);
    let air_tgt = air.get("target_temp").and_then(|v| v.as_f64());
    if air.get("mode_id").and_then(|v| v.as_i64()) != Some(z.normal_mode_id)
        || (z.require_schedule_match && !goal_matches_boundary(device.site, air_tgt, now))
        || !is_zero_or_null(air.get("heating_mode_time_left"))
    {
        s.message = "Сверьте текущий режим с расписанием ZONT. Коррекция выключена".into();
        return Ok(());
    }
    let room_t = room
        .get("temperature")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Invalid room temp".into()))?;
    let out_t = weather
        .get("curr_temp")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Invalid outside temp".into()))?;
    let dhw_t = dhw
        .get("target_temp")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Invalid dhw temp".into()))?;
    let plant_temp = io.get(&z.boiler_room_sensor_id.to_string()).and_then(|p| {
        if p.get("sensor_ok").and_then(|v| v.as_bool()) == Some(true) {
            p.get("curr_temp")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
        } else {
            None
        }
    });
    let mut b_with_flow = b.clone();
    if let Some(obj) = b_with_flow.as_object_mut() {
        obj.insert("actual_temp".into(), json!(bs_flow));
    }
    update_sample(s, a, &b_with_flow, now)?;
    s.link = Some("verified".into());
    s.message = "Расписание ZONT подтверждено. Коррекция выключена".into();
    let observed_target = if z.require_schedule_match {
        expected_goal
    } else {
        air.get("target_temp")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .unwrap_or(expected_goal)
    };
    s.observed = Some(ObservedState {
        room: room_t,
        room_at,
        target: observed_target,
        outside: out_t,
        dhw: dhw_t,
        boiler_room: plant_temp,
    });
    Ok(())
}

/// Build an updated ZONT config with the paired water consumer & preset modes.
pub fn build_water_config(old: &Value, zont: &ZontConfig) -> Result<Value> {
    let mut c = old.clone();
    let circuits = c
        .get("heating_circuits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing heating_circuits".into()))?;
    let ids: HashSet<i64> = circuits
        .iter()
        .filter_map(|x| x.get("id").and_then(|v| v.as_i64()))
        .collect();
    let expected_ids: HashSet<i64> = [
        zont.air_circuit_id,
        zont.boiler_circuit_id,
        zont.dhw_circuit_id,
    ]
    .into();
    if ids != expected_ids {
        return Err(ClimateError::Validation(
            "Unexpected existing circuits".into(),
        ));
    }
    let modes = c
        .get("heating_modes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing heating_modes".into()))?;
    let wname = zont.water_consumer_name.as_str();
    if modes.iter().any(|x| {
        x.get("name")
            .and_then(|v| v.as_str())
            .map(|n| n.starts_with(wname))
            .unwrap_or(false)
    }) {
        return Err(ClimateError::Validation("ML modes already exist".into()));
    }

    let mut used: HashSet<i64> = HashSet::new();
    if let Some(obj) = c.as_object() {
        for v in obj.values() {
            if let Some(arr) = v.as_array() {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(|x| x.as_i64()) {
                        used.insert(id);
                    }
                }
            }
        }
    }

    let mut counter = c
        .pointer("/counters/2")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| ClimateError::Validation("Missing counters/2".into()))?;
    let mut alloc_id = || -> Result<i64> {
        while counter < 4095 && used.contains(&(8192 + counter)) {
            counter += 1;
        }
        if !(0..4095).contains(&counter) {
            return Err(ClimateError::Validation("Counter exhausted".into()));
        }
        let next_id = 8192 + counter;
        used.insert(next_id);
        counter += 1;
        Ok(next_id)
    };

    let wid = alloc_id()?;
    let mut water = one_by_id(
        c["heating_circuits"]
            .as_array()
            .ok_or_else(|| ClimateError::Validation("Missing circuits".into()))?,
        zont.air_circuit_id,
    )?
    .clone();
    if let Some(obj) = water.as_object_mut() {
        obj.insert("id".into(), json!(wid));
        obj.insert("name".into(), json!(wname));
        obj.insert("air_temp_sensor".into(), Value::Null);
        obj.insert("air_temp_sensor_reserve".into(), Value::Null);
        obj.insert("water_temp_sensor".into(), json!(zont.adapter_id));
        obj.insert("hysteresis".into(), json!(2.0));
        obj.insert("water_min_temperature".into(), json!(zont.water_min_temp_c));
        obj.insert("water_max_temperature".into(), json!(zont.water_max_temp_c));
        obj.insert("control_devices".into(), json!([]));
        obj.insert("pza".into(), json!(255));
        obj.insert("setting_register".into(), json!(2048 | 2 | 8));
        obj.insert("heat_request".into(), json!(2730));
    }
    let template_id = zont.legacy_trim_mode_id.unwrap_or(zont.normal_mode_id);
    let mode_template = one_by_id(
        c["heating_modes"]
            .as_array()
            .ok_or_else(|| ClimateError::Validation("Missing modes".into()))?,
        template_id,
    )?
    .clone();
    c["heating_circuits"]
        .as_array_mut()
        .unwrap()
        .push(water);

    for t in std::iter::once(0i64).chain(zont.supply_presets_c.iter().copied()) {
        let mid = alloc_id()?;
        let mut mode = mode_template.clone();
        if let Some(obj) = mode.as_object_mut() {
            obj.insert("id".into(), json!(mid));
            obj.insert("name".into(), json!(format!("{wname} {t}")));
            obj.insert("max_modulation_level".into(), json!(0));
            obj.insert("setting_register".into(), json!(10));
            obj.insert(
                "heating_zones".into(),
                json!([
                    zone_json(zont.air_circuit_id, zont.paired_air_park_temp_c),
                    zone_json(wid, t as f64)
                ]),
            );
        }
        c["heating_modes"].as_array_mut().unwrap().push(mode);
    }
    c["counters"]["2"] = json!(counter);
    Ok(c)
}

/// Select the nearest physical preset from the RL v2 actor's vote.
pub fn select_vote(
    frame: &Value,
    now: i64,
    room: f64,
    grid: &[i64],
    site: &SiteConfig,
    zont: &ZontConfig,
) -> Result<(i64, i64)> {
    let stamp = frame
        .get("origin")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ClimateError::Validation("Missing origin".into()))
        .and_then(parse_iso_timestamp)?;
    let checked = frame.get("checked").and_then(|v| v.as_i64()).unwrap_or(-1);
    let sched_ok = |key: &str| {
        frame
            .get(key)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.len() == 24
                    && if zont.require_schedule_match {
                        a.iter()
                            .zip(site.schedule.hourly_target_c.iter())
                            .all(|(x, &e)| x.as_f64() == Some(e))
                    } else {
                        a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))
                    }
            })
            .unwrap_or(false)
    };
    let stale_ok = matches!(
        frame.get("stale"),
        None | Some(Value::Null) | Some(Value::Bool(false))
    );
    if stamp % 600 != 0
        || !(0..site.safety.slot_window_secs).contains(&(now - stamp))
        || !(0..site.safety.checked_window_secs).contains(&(now - checked))
        || frame.get("mode").and_then(|v| v.as_str()) != Some("live")
        || !stale_ok
        || frame.get("warning").map(|v| !v.is_null()).unwrap_or(false)
        || !sched_ok("schedule")
        || !sched_ok("profile")
        || frame.get("air_circuit").and_then(|v| v.as_i64()) != Some(zont.air_circuit_id)
    {
        return Err(ClimateError::Validation("Frame not eligible".into()));
    }
    let plan = frame
        .pointer("/heat_shadow/dispatch")
        .ok_or_else(|| ClimateError::Validation("Missing dispatch".into()))?;
    let vote = plan
        .get("actor")
        .ok_or_else(|| ClimateError::Validation("Missing actor".into()))?;
    let ver = vote.get("version").and_then(|v| v.as_i64()).unwrap_or(0);
    let heat = vote
        .get("heat")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| ClimateError::Validation("Missing vote heat".into()))?;
    let room_f = frame
        .pointer("/values/0")
        .and_then(|v| v.as_f64())
        .unwrap_or(f64::NAN);
    if vote.get("at").and_then(|v| v.as_i64()) != Some(stamp)
        || plan.get("at").and_then(|v| v.as_i64()) != Some(stamp)
        || !matches!(ver, 2 | 3)
        || vote.get("water_sent").and_then(|v| v.as_bool()) != Some(false)
        || !within_tol(room, room_f, 0.3)
        || !(site.safety.room_min_c < room && room < site.safety.room_max_c)
    {
        return Err(ClimateError::Validation("Actor state mismatch".into()));
    }
    let (min_g, max_g) = frame_goal_horizon(frame, site, zont, now);
    if !heat {
        if room < min_g - 0.5 {
            return Err(ClimateError::Validation("Room too cool for pause".into()));
        }
        return Ok((stamp, 0));
    }
    let value = vote
        .get("supply")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| ClimateError::Validation("Missing supply".into()))?;
    if room >= max_g + 0.35 {
        return Err(ClimateError::Validation("Room too warm for heat".into()));
    }
    if !(30.0..=70.0).contains(&value) || value % 1.0 != 0.0 {
        return Err(ClimateError::Validation("Supply out of range".into()));
    }
    let chosen = grid
        .iter()
        .copied()
        .min_by(|a, b| {
            ((*a as f64) - value)
                .abs()
                .total_cmp(&((*b as f64) - value).abs())
        })
        .ok_or_else(|| ClimateError::Validation("Empty preset grid".into()))?;
    Ok((stamp, chosen))
}

/// Evaluate RL-primary + ML safety envelope arbitration.
pub fn joint_target<T: ZontTransport>(
    frame: &Value,
    now: i64,
    room: f64,
    air: &Value,
    boiler: &Value,
    device: &DeviceSession<'_, T>,
    options: &HeatControls,
) -> Result<(Option<i64>, Option<String>)> {
    joint_target_with_prior(frame, now, room, air, boiler, device, options, None)
}

/// Evaluate RL-primary + ML safety envelope with optional prior-lease handover context.
pub fn joint_target_with_prior<T: ZontTransport>(
    frame: &Value,
    now: i64,
    room: f64,
    air: &Value,
    boiler: &Value,
    device: &DeviceSession<'_, T>,
    options: &HeatControls,
    prior_lease: Option<&NativeState>,
) -> Result<(Option<i64>, Option<String>)> {
    let vals = frame
        .get("values")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing frame values".into()))?;
    let v0 = vals
        .first()
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && (10.0..=45.0).contains(v))
        .ok_or_else(|| ClimateError::Validation("Invalid observer room value".into()))?;
    let v2 = vals
        .get(2)
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && (22.0..=25.0).contains(v))
        .ok_or_else(|| ClimateError::Validation("Invalid observer target value".into()))?;
    if !room.is_finite()
        || !(device.site.safety.room_min_c < room && room < device.site.safety.room_max_c)
    {
        return Err(ClimateError::Validation("Room temp out of bounds".into()));
    }
    let goal = if device.zont.require_schedule_match {
        let g = device.site.goal_at(now);
        if v2 != g {
            return Ok((
                None,
                Some("Изменился запрос или расписание. Оставляю ZONT".into()),
            ));
        }
        g
    } else {
        v2
    };
    if (room - v0).abs() > 0.3 {
        return Ok((
            None,
            Some("Показания датчика спальни обновились. Оставляю ZONT".into()),
        ));
    }

    let cfg = device
        .configuration
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing configuration".into()))?;
    let table = parse_layout(cfg, device.zont)?;
    let grid = presets(table.as_ref(), device.zont)?;
    let (stamp, _temp) = select_vote(frame, now, room, grid, device.site, device.zont)?;

    let plan = &frame["heat_shadow"]["dispatch"];
    let vote = &plan["actor"];
    let ml = &plan["water_shadow"];
    let fc_ok = is_non_empty_json(frame.get("forecast"))
        && v2 == goal
        && ["1", "3", "6"].iter().all(|h| {
            frame
                .pointer(&format!("/transition_v1/{h}/profile"))
                .and_then(|v| v.as_f64())
                .map(|v| (19.0..=27.0).contains(&v))
                .unwrap_or(false)
        });
    let plan_active = plan
        .get("active")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| ClimateError::Validation("Missing plan active".into()))?;
    let _ml_heat = ml
        .get("heat")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| ClimateError::Validation("Missing ml heat".into()))?;
    let ml_peak = ml
        .get("peak")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| ClimateError::Validation("Missing ml peak".into()))?;
    if !fc_ok || !(5.0 < ml_peak && ml_peak < 65.0) {
        return Err(ClimateError::Validation("Invalid joint forecast".into()));
    }
    let ml_supply = match ml.get("supply") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_f64()
                .filter(|x| x.is_finite() && (15.0..=device.zont.boiler_max_temp_c).contains(x))
                .ok_or_else(|| ClimateError::Validation("Invalid ML supply".into()))?,
        ),
    };
    let plan_band = plan
        .get("band")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    let air_hyst = air
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    let air_active = air.get("active").and_then(|v| v.as_bool());
    let vote_heat = vote
        .get("heat")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| ClimateError::Validation("Missing vote heat".into()))?;
    let handover = slot_handover(prior_lease, stamp, now);
    let active_lag_ok = Some(plan_active) == air_active
        || (!plan_active && air_active == Some(true) && (handover || !vote_heat));
    if plan_band.is_none()
        || plan_band != air_hyst
        || air_active.is_none()
        || !active_lag_ok
        || vote.get("observed").and_then(|v| v.as_bool()) != Some(plan_active)
        || !air_active.is_some_and(|aa| demand_matches_air(device, aa, prior_lease, now))
        || (device.zont.require_schedule_match && device.site.goal_at(now + 780) != goal)
    {
        return Ok((
            None,
            Some("Изменился запрос или расписание. Оставляю ZONT".into()),
        ));
    }
    let (min_g, max_g) = frame_goal_horizon(frame, device.site, device.zont, now);
    let band_goal = if vote_heat { max_g } else { min_g };
    if let Some(reason) = options.veto_reason(vote_heat, band_goal, frame) {
        return Ok((None, Some(reason.into())));
    }
    let fc1 = frame
        .pointer("/transition_v1/1/profile")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| ClimateError::Validation("Missing 1h profile forecast".into()))?;
    let chosen = if vote_heat {
        if ml_peak >= 62.0 || fc1 > max_g + 0.5 {
            return Ok((
                None,
                Some("Защита ML: риск перегрева. Работает расписание".into()),
            ));
        }
        let vote_sup = vote
            .get("supply")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite())
            .ok_or_else(|| ClimateError::Validation("Missing vote supply".into()))?;
        vote_sup.round_ties_even() as i64
    } else {
        if fc1 < min_g - 0.6 {
            return Ok((
                None,
                Some("Защита ML: риск переохлаждения. Работает расписание".into()),
            ));
        }
        0
    };
    physical_target_with_prior(chosen, ml_supply, air, boiler, device, prior_lease, now)
}

/// Activate a 10-minute timed paired mode after verifying scope in both APIs.
pub fn timed_pair<T: ZontTransport, P: FnMut() -> bool, B: FnMut(i64) -> Result<()>>(
    device: &DeviceSession<'_, T>,
    s: &NativeState,
    mid: i64,
    permitted: &mut P,
    before_send: &mut B,
) -> Result<bool> {
    timed_pair_with_prior(device, s, mid, permitted, before_send, None, 10)
}

/// Activate a bounded timed paired mode (`2..=10` minutes) with optional prior-lease demand-lag handover context.
pub fn timed_pair_with_prior<T: ZontTransport, P: FnMut() -> bool, B: FnMut(i64) -> Result<()>>(
    device: &DeviceSession<'_, T>,
    s: &NativeState,
    mid: i64,
    permitted: &mut P,
    before_send: &mut B,
    prior_lease: Option<&NativeState>,
    duration_mins: i64,
) -> Result<bool> {
    let layout = s
        .layout
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing layout".into()))?;
    let desired = s
        .desired
        .ok_or_else(|| ClimateError::Validation("Missing desired".into()))?;
    if layout.ids.get(&desired.to_string()).copied() != Some(mid) {
        return Err(ClimateError::Validation("Mode id mismatch".into()));
    }
    let cfg = device
        .configuration
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing configuration".into()))?;
    let modes = cfg
        .get("heating_modes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing heating_modes".into()))?;
    let z_mode = one_by_id(modes, mid)?;
    let expected_zones = json!([
        zone_json(device.zont.air_circuit_id, device.zont.paired_air_park_temp_c),
        zone_json(layout.wid, desired as f64)
    ]);
    if z_mode.get("heating_zones") != Some(&expected_zones)
        || z_mode.get("max_modulation_level").and_then(|v| v.as_i64()) != Some(0)
        || z_mode.get("setting_register").and_then(|v| v.as_i64()) != Some(10)
    {
        return Err(ClimateError::Validation("Mode scope invalid".into()));
    }

    let v3 = device.call(V3_DEVICES, None)?;
    let devs = v3
        .get("devices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing v3 devices".into()))?;
    let dev = one_by_id(devs, device.ident())?;
    let v3_modes = dev
        .get("modes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing v3 modes".into()))?;
    let mut can_apply: Vec<i64> = one_by_id(v3_modes, mid)?
        .get("can_be_applied")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing can_be_applied".into()))?
        .iter()
        .map(|x| x.as_i64())
        .collect::<Option<Vec<i64>>>()
        .ok_or_else(|| ClimateError::Validation("Invalid can_be_applied element".into()))?;
    can_apply.sort();
    let mut exp_apply = vec![device.zont.air_circuit_id, layout.wid];
    exp_apply.sort();
    if dev.get("online").and_then(|v| v.as_bool()) != Some(true)
        || dev.pointer("/state/name").and_then(|v| v.as_str()) != Some("online")
        || can_apply != exp_apply
    {
        return Err(ClimateError::Validation("V3 scope mismatch".into()));
    }
    let cs = dev
        .get("circuits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing v3 circuits".into()))?;
    let a = one_by_id(cs, device.zont.air_circuit_id)?;
    let w = one_by_id(cs, layout.wid)?;
    let boiler = one_by_id(cs, device.zont.boiler_circuit_id)?;
    let dhw = one_by_id(cs, device.zont.dhw_circuit_id)?;

    let now_ts = device.api.now_secs();
    let dhw_active = dhw
        .get("active")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| ClimateError::Validation("Invalid DHW active".into()))?;
    if !on_request(device, boiler)
        || dhw.get("status").and_then(|v| v.as_str()) != Some("ok")
        || a.get("status").and_then(|v| v.as_str()) != Some("ok")
        || a.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true)
        || a.get("in_summer_mode")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
        || (device.zont.require_schedule_match
            && !goal_matches_boundary(
                device.site,
                a.get("target_temp").and_then(|v| v.as_f64()),
                now_ts,
            ))
    {
        return Err(ClimateError::Validation(
            "Pre-send circuit check failed".into(),
        ));
    }
    let any_timer = cs.iter().any(|v| !is_zero_or_null(v.get("time_left")));
    if a.get("current_mode").and_then(|v| v.as_i64()) != Some(device.zont.normal_mode_id)
        || w.get("is_off").and_then(|v| v.as_bool()) != Some(true)
        || w.get("active").and_then(|v| v.as_bool()) != Some(false)
        || w.get("current_mode").and_then(|v| v.as_i64()) != layout.ids.get("0").copied()
        || any_timer
    {
        return Err(ClimateError::Validation(
            "Pre-send mode check failed".into(),
        ));
    }

    let current = s.sent.unwrap_or(now_ts).max(now_ts);
    let slot = s.slot.unwrap_or(0);
    let a_tgt = a.get("target_temp").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let a_active = a.get("active").and_then(|v| v.as_bool());
    let a_hyst = a
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    let b_hyst = boiler
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    if dhw_active
        || !(0..device.site.safety.slot_window_secs).contains(&(current - slot))
        || (device.zont.require_schedule_match && device.site.goal_at(current + 780) != a_tgt)
        || !a_active.is_some_and(|aa| demand_matches_air(device, aa, prior_lease, current))
        || a_hyst.is_none()
        || a_hyst != s.air
        || b_hyst.is_none()
        || b_hyst != s.boiler
        || !permitted()
        || (desired != 0 && boiler_cap(boiler, device)? < desired as f64)
    {
        return Ok(false);
    }

    let mins = duration_mins.clamp(2, 10);
    before_send(current)?;
    let url = format!("{V3_DEVICES}/{}/modes/{mid}/actions/activate", device.ident());
    device.call(&url, Some(&json!({ "duration": mins })))?;
    Ok(true)
}

/// Shared safe execution of a bounded timed lease (`2..=10` min), used by both `supervise` and
/// `ZontBackend::apply_command`. Never retries the write on cloud/HTTP timeout; instead runs
/// strictly read-only `confirm_mode` verification, adjusts `s.until` if a delayed command landed
/// cleanly on hardware, and immediately restores if `can_send()` or DHW changed during the wait.
#[allow(clippy::too_many_arguments)]
pub fn execute_timed_lease<T, P, F>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    now: i64,
    slot: i64,
    desired: i64,
    mid: i64,
    duration_mins: i64,
    prior_lease: Option<&NativeState>,
    can_send: &mut P,
    persist: &mut F,
) -> Result<bool>
where
    T: ZontTransport,
    P: FnMut() -> bool,
    F: FnMut(&NativeState) -> Result<()>,
{
    let mins = duration_mins.clamp(2, 10);
    let mut pending = s.clone();
    pending.slot = Some(slot);
    pending.desired = Some(desired);
    pending.sent = Some(now);

    let mut sent_at: Option<i64> = None;
    let mut before_send = |current: i64| -> Result<()> {
        sent_at = Some(current);
        s.diagnostic = None;
        s.mismatch = None;
        s.standby = None;
        s.standby_at = None;
        s.bus = None;
        s.reached = None;
        s.return_since = None;
        s.restored_at = None;
        s.lease_read_errs = None;
        s.lease_read_err_since = None;
        s.slot = Some(slot);
        s.desired = Some(desired);
        s.until = Some(current + mins * 60);
        s.sent = Some(current);
        s.confirmed = None;
        s.ack = Some(false);
        s.message = "Проверяю таймер ZONT".into();
        persist(s)
    };

    let timed_out_activate = match timed_pair_with_prior(
        device,
        &pending,
        mid,
        can_send,
        &mut before_send,
        prior_lease,
        mins,
    ) {
        Ok(false) => return Ok(false),
        Ok(true) => false,
        Err(e) if e.is_transient() && sent_at.is_some() => true,
        Err(e) => return Err(e),
    };

    let (ca, cb, ccs) = match confirm_mode(s, device, mid) {
        Ok(v) => v,
        Err(confirm_err) => {
            if timed_out_activate {
                // Manual override or unexpected circuit state stays hard fail-closed Validation.
                if matches!(confirm_err, ClimateError::Validation(ref msg) if msg == "Unexpected circuit state")
                {
                    return Err(confirm_err);
                }
                return Err(ClimateError::CloudTimeout(
                    "ZONT activate timeout (unconfirmed)".into(),
                ));
            }
            return Err(confirm_err);
        }
    };

    let live_now = device.api.now_secs().max(now);
    if timed_out_activate {
        let base = sent_at.unwrap_or(live_now);
        s.until = Some(live_now.min(base.saturating_add(36)) + mins * 60);
    }
    inspect_lease(s, device, live_now, &ca, &cb, &ccs)?;
    persist(s)?;

    // Re-check DHW and user/schedule permissions after the wait (they do not hold controller_lock).
    let dhw_ok = one_by_id(&ccs, device.zont.dhw_circuit_id)
        .ok()
        .is_some_and(|d| {
            d.get("active").and_then(|v| v.as_bool()) == Some(false)
                && d.get("status").and_then(|v| v.as_str()) == Some("ok")
        });
    if !dhw_ok {
        restore(s, device, live_now, persist, false)?;
        return Err(ClimateError::HotWaterDemand);
    }
    if !can_send() {
        s.enabled = false;
        s.auto_resume = None;
        restore(s, device, live_now, persist, false)?;
        return Ok(true);
    }
    Ok(true)
}

/// Verify pending ZONT configuration save (`prepare` or `bands`) after explicit hardware sync.
pub fn verify_setup<T: ZontTransport, F: FnMut(&NativeState) -> Result<()>>(
    s: &mut NativeState,
    device: &DeviceSession<'_, T>,
    now: i64,
    persist: &mut F,
) -> Result<bool> {
    let since = s
        .sync_since
        .ok_or_else(|| ClimateError::Validation("Missing sync_since".into()))?;
    if !sync_confirmed(device, since, device.api.now_secs())? {
        return Ok(false);
    }
    let cfg = fetch_config(device)?;
    let (a, b, all_c) = read_circuits(device)?;
    update_sample(s, &a, &b, now)?;
    if s.stage.as_deref() == Some("prepare") {
        let Some(found) = parse_layout(&cfg, device.zont)? else {
            return Ok(false);
        };
        let exp: WaterLayout = serde_json::from_value(
            s.expected
                .clone()
                .ok_or_else(|| ClimateError::Validation("Missing expected layout".into()))?,
        )?;
        if found != exp {
            return Err(ClimateError::Validation("Prepared layout mismatch".into()));
        }
        let w = one_by_id(&all_c, found.wid)?;
        if w.get("name").and_then(|v| v.as_str()) != Some(device.zont.water_consumer_name.as_str())
            || w.get("type").and_then(|v| v.as_str()) != Some("consumer")
        {
            return Err(ClimateError::Validation(
                "Prepared circuit mismatch".into(),
            ));
        }
        let off = *found
            .ids
            .get("0")
            .ok_or_else(|| ClimateError::Validation("Missing off mode".into()))?;
        if w.get("current_mode").and_then(|v| v.as_i64()) != Some(off)
            || w.get("is_off").and_then(|v| v.as_bool()) != Some(true)
            || w.get("active").and_then(|v| v.as_bool()) != Some(false)
        {
            if !s.off_sent.unwrap_or(false) {
                s.off_sent = Some(true);
                persist(s)?;
                activate_circuit_mode(device, off, found.wid)?;
            }
            return Ok(false);
        }
        s.prepared = true;
        s.layout = Some(found);
        s.watch_schedule = Some(true);
        s.pin = s.pin.or(s.air);
        s.message = "Контур готов. Прямое управление выключено".into();
    } else {
        let circuits = cfg
            .get("heating_circuits")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing circuits".into()))?;
        let exp = s
            .expected
            .as_ref()
            .ok_or_else(|| ClimateError::Validation("Missing expected bands".into()))?;
        let exp_air = exp
            .get("air")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let exp_boiler = exp
            .get("boiler")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let cfg_air = one_by_id(circuits, device.zont.air_circuit_id)?
            .get("hysteresis")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let cfg_boiler = one_by_id(circuits, device.zont.boiler_circuit_id)?
            .get("hysteresis")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        if exp_air.is_none()
            || exp_boiler.is_none()
            || s.air != exp_air
            || cfg_air != s.air
            || s.boiler != exp_boiler
            || cfg_boiler != s.boiler
        {
            return Ok(false);
        }
        s.pin = s.air;
        s.message = "ZONT подтвердил гистерезис обоих контуров".into();
    }
    s.stage = None;
    s.expected = None;
    s.off_sent = None;
    s.alarm = None;
    s.sync_since = None;
    s.revision += 1;
    Ok(true)
}

/// Apply a one-shot ZONT configuration save (`prepare` or `bands`) after backup & concurrency check.
pub fn configure<
    T: ZontTransport,
    F: FnMut(&NativeState) -> Result<()>,
    B: FnMut(&Value) -> Result<()>,
>(
    s: &mut NativeState,
    req: &PendingRequest,
    device: &DeviceSession<'_, T>,
    now: i64,
    persist: &mut F,
    backup: &mut B,
) -> Result<()> {
    let old = fetch_config(device)?;
    let (a, b, items) = read_circuits(device)?;
    if a.get("current_mode").and_then(|v| v.as_i64()) != Some(device.zont.normal_mode_id)
        || a.get("status").and_then(|v| v.as_str()) != Some("ok")
        || b.get("status").and_then(|v| v.as_str()) != Some("ok")
        || a.get("in_summer_mode")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
        || a.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true)
        || !is_zero_or_null(a.get("time_left"))
    {
        return Err(ClimateError::Validation("Circuits not idle".into()));
    }
    let old_circuits = old
        .get("heating_circuits")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing circuits".into()))?;
    let a_hyst = a
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    let b_hyst = b
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    if a_hyst.is_none()
        || b_hyst.is_none()
        || s.air != a_hyst
        || a_hyst
            != one_by_id(old_circuits, device.zont.air_circuit_id)?
                .get("hysteresis")
                .and_then(|v| v.as_f64())
        || s.boiler != b_hyst
        || b_hyst
            != one_by_id(old_circuits, device.zont.boiler_circuit_id)?
                .get("hysteresis")
                .and_then(|v| v.as_f64())
    {
        return Err(ClimateError::Validation("Hysteresis drifted".into()));
    }

    let (updated, expected_val, expected_layout) = if req.action == "prepare" {
        if parse_layout(&old, device.zont)?.is_some() || items.len() != 3 {
            return Err(ClimateError::Validation("Already prepared".into()));
        }
        let dev_resp =
            device.call(&format!("{API_BASE}devices"), Some(&json!({ "load_io": true })))?;
        let devs = dev_resp
            .get("devices")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing devices".into()))?;
        let raw = find_device_in_list(devs, device.ident())?;
        let used = raw
            .pointer("/io/memory-use-state/percents")
            .and_then(|v| v.as_i64())
            .unwrap_or(100);
        if !(1..device.zont.prepare_memory_limit_pct).contains(&used) {
            return Err(ClimateError::Validation(
                "Нет запаса памяти для новых режимов".into(),
            ));
        }
        let upd = build_water_config(&old, device.zont)?;
        let lay = parse_layout(&upd, device.zont)?;
        let exp_v = serde_json::to_value(&lay)?;
        (upd, exp_v, lay)
    } else {
        let dev_resp =
            device.call(&format!("{API_BASE}devices"), Some(&json!({ "load_io": true })))?;
        let devs = dev_resp
            .get("devices")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing devices".into()))?;
        let raw = find_device_in_list(devs, device.ident())?;
        let used = raw
            .pointer("/io/memory-use-state/percents")
            .and_then(|v| v.as_i64())
            .unwrap_or(100);
        if !(1..=device.zont.memory_limit_pct).contains(&used) {
            return Err(ClimateError::Validation(
                "Нет запаса памяти для сохранения настроек".into(),
            ));
        }
        let mut upd = old.clone();
        let air_v = req
            .air
            .ok_or_else(|| ClimateError::Validation("Missing air band".into()))?;
        let boiler_v = req
            .boiler
            .ok_or_else(|| ClimateError::Validation("Missing boiler band".into()))?;
        if let Some(arr) = upd
            .get_mut("heating_circuits")
            .and_then(|v| v.as_array_mut())
        {
            for item in arr.iter_mut() {
                if item.get("id").and_then(|v| v.as_i64()) == Some(device.zont.air_circuit_id) {
                    item["hysteresis"] = json!(air_v);
                } else if item.get("id").and_then(|v| v.as_i64())
                    == Some(device.zont.boiler_circuit_id)
                {
                    item["hysteresis"] = json!(boiler_v);
                }
            }
        }
        let exp_v = json!({ "air": air_v, "boiler": boiler_v });
        (upd, exp_v, s.layout.clone())
    };

    let modes_len = updated
        .get("heating_modes")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(device.zont.max_modes + 1);
    if modes_len > device.zont.max_modes || parse_layout(&updated, device.zont)? != expected_layout
    {
        return Err(ClimateError::Validation(
            "Updated layout check failed".into(),
        ));
    }
    if fetch_config(device)? != old {
        return Err(ClimateError::Validation(
            "Изменения в другой вкладке ZONT".into(),
        ));
    }
    backup(&json!({
        "heating_circuits": old["heating_circuits"],
        "heating_modes": old["heating_modes"],
        "counters": old["counters"],
    }))?;
    s.stage = Some(req.action.clone());
    s.expected = Some(expected_val);
    s.started = Some(now);
    s.sync_since = Some(device.api.now_secs().saturating_sub(10));
    s.message = "Жду подтверждения от ZONT".into();
    persist(s)?;

    device.call(
        &format!("{API_BASE}save_z3k_config"),
        Some(&json!({
            "device_id": device.ident(),
            "config": updated,
            "commands": [],
            "reason": "Z3KDialogSave",
            "need_reload": false,
            "change_wifi_settings": false,
        })),
    )?;

    if req.action == "prepare" {
        verify_setup(s, device, now, persist)?;
        persist(s)?;
    }
    Ok(())
}

fn is_structural_schedule_error(err: &ClimateError) -> bool {
    match err {
        ClimateError::Http(_) => true,
        ClimateError::Validation(msg) => matches!(
            msg.as_str(),
            "ML water circuit not parked"
                | "Hardware mode table mismatch"
                | "Layout or timezone mismatch"
                | "PZA or boiler control mismatch"
                | "Hysteresis mismatch"
                | "Boiler adapter fault"
        ),
        _ => false,
    }
}

/// Complete direct water supervisor tick.
pub fn supervise<T, Fetch, Persist, Backup, CanSend>(
    s: &mut NativeState,
    device: &mut DeviceSession<'_, T>,
    mut now: i64,
    fetch: &mut Fetch,
    persist: &mut Persist,
    backup: &mut Backup,
    permitted: bool,
    restore_only: bool,
    options: Option<&HeatControls>,
    can_send: &mut CanSend,
) -> Result<bool>
where
    T: ZontTransport,
    Fetch: FnMut() -> Result<Value>,
    Persist: FnMut(&NativeState) -> Result<()>,
    Backup: FnMut(&Value) -> Result<()>,
    CanSend: FnMut() -> bool,
{
    let normal_id = device.zont.normal_mode_id;
    let safety = device.site.safety.clone();

    if let Some(until) = s.until
        && (s.returning.unwrap_or(false) || !permitted || !s.enabled || now >= until)
    {
        let natural = !s.returning.unwrap_or(false) && permitted && s.enabled && now >= until;
        if !permitted {
            s.enabled = false;
            s.auto_resume = None;
        }
        let restore_wall = Instant::now();
        let restore_clock_start = device.api.now_secs();
        restore(s, device, now, persist, natural)?;
        let wall_fast = restore_wall.elapsed() < Duration::from_secs(15);
        let clock_fast = device.api.now_secs().saturating_sub(restore_clock_start) < 15;
        let live_now = device.api.now_secs();
        let eff_now = if (0..60).contains(&(live_now - now)) {
            live_now
        } else {
            now
        };
        let next_slot_ready = eff_now.rem_euclid(600) < safety.slot_window_secs
            && eff_now.div_euclid(600) != s.slot.unwrap_or(0).div_euclid(600);
        let chain = !restore_only
            && natural
            && s.until.is_none()
            && !s.alarm.unwrap_or(false)
            && s.enabled
            && permitted
            && options.is_some()
            && wall_fast
            && clock_fast
            && next_slot_ready;
        if !chain {
            return Ok(true);
        }
        now = eff_now;
    }
    if restore_only {
        return Ok(false);
    }

    if s.auto_resume == Some(true)
        && s.until.is_none()
        && !s.alarm.unwrap_or(false)
        && s.pending.is_none()
        && s.stage.is_none()
    {
        s.auto_resume = None;
        if permitted {
            s.enabled = true;
            s.message = "Автовозобновление после чистого возврата ZONT".into();
        }
        persist(s)?;
    }

    if !permitted && (s.armed.unwrap_or(false) || s.enabled) && s.until.is_none() {
        s.armed = None;
        s.enabled = false;
        s.auto_resume = None;
        s.revision += 1;
        s.message = "Управление отключено. Работает расписание".into();
        persist(s)?;
    }

    for chain_pass in 0..2 {
        let mut frame: Option<Value> = None;

        if s.watch_schedule.unwrap_or(false)
        && s.pending.is_none()
        && s.stage.is_none()
        && s.until.is_none()
        && !s.alarm.unwrap_or(false)
        && s.sync_since.is_none()
    {
        if let Err(err) = observe_schedule(s, device, now) {
            if is_structural_schedule_error(&err) {
                return Err(err);
            }
            s.link = Some("unverified".into());
            s.message = "Нет подтверждения показаний ZONT. Команды приостановлены".into();
        }
        persist(s)?;
        if !permitted || s.link.as_deref() != Some("verified") {
            return Ok(true);
        }
        if s.armed.unwrap_or(false) || s.enabled {
            let mut wait = |s: &mut NativeState, msg: String| -> Result<bool> {
                s.message = msg;
                persist(s)?;
                Ok(true)
            };
            if s.boiler_sample.as_ref().map(|b| b.dhw).unwrap_or(false) {
                return wait(s, "Приоритет горячей воды".into());
            }
            let slot = now.div_euclid(600) * 600;
            if now.rem_euclid(600) >= safety.slot_window_secs
                || now.div_euclid(600) == s.slot.unwrap_or(0).div_euclid(600)
            {
                if let Some(dec) = &s.decision
                    && dec.at == slot
                    && let Some(ref reason) = dec.reason
                {
                    return wait(s, reason.clone());
                }
                let msg = if s.armed.unwrap_or(false) {
                    "ML и RL ждут данные. Работает расписание"
                } else {
                    "Жду следующий 10-минутный расчёт"
                };
                return wait(s, msg.into());
            }
            let f = fetch()?;
            if !recovery_ready(&f, now, device.site, device.zont)
                && !is_fresh_dispatch(&f, now, device.site)
            {
                return wait(
                    s,
                    "Жду свежий прогноз ML и решение RL. Работает расписание".into(),
                );
            }
            if s.armed.take().unwrap_or(false) {
                s.enabled = true;
                s.revision += 1;
                persist(s)?;
            }
            frame = Some(f);
        }
    } else if s.watch_schedule.unwrap_or(false) && (s.until.is_some() || s.pending.is_some()) {
        s.observed = None;
        if s.until.is_none() {
            s.link = None;
            s.link_checked = None;
            s.last_received = None;
            s.boiler_sample = None;
        }
    }

    if s.stage.is_some() {
        let verified = verify_setup(s, device, now, persist)?;
        if !verified && now - s.started.unwrap_or(0) >= 240 {
            s.alarm = Some(true);
            s.message = "ZONT не подтвердил запись. Проверьте настройки перед повтором".into();
            s.stage = None;
            s.revision += 1;
        }
        persist(s)?;
        return Ok(true);
    }

    if let Some(req) = s.pending.take() {
        if !(0..150).contains(&(now - req.at)) {
            s.message = "Заявка устарела и отменена".into();
            s.revision += 1;
            persist(s)?;
            return Ok(true);
        }
        s.message = "Проверяю конфигурацию".into();
        persist(s)?;
        if req.action == "check" {
            if s.layout.is_some() && link_status(s, device, now)? != "verified" {
                s.alarm = Some(true);
                s.message = "Нет подтверждения от контроллера. Команды остановлены".into();
                persist(s)?;
                return Ok(true);
            }
            if let Some(since) = s.sync_since
                && !sync_confirmed(device, since, now)?
            {
                s.alarm = Some(true);
                s.message = "Нет успешной синхронизации настроек с прибором".into();
                persist(s)?;
                return Ok(true);
            }
            device.direct = true;
            let room = device.check(now, false, s.layout.as_ref())?;
            let (a, b, cs) = read_circuits(device)?;
            let any_timer = cs.iter().any(|z| !is_zero_or_null(z.get("time_left")));
            let a_temp = a.get("actual_temp").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
            let check_tgt = a.get("target_temp").and_then(|v| v.as_f64());
            let check_goal_ok = goal_matches_boundary(device.site, check_tgt, now);
            if a.get("current_mode").and_then(|v| v.as_i64()) != Some(normal_id)
                || a.get("status").and_then(|v| v.as_str()) != Some("ok")
                || b.get("status").and_then(|v| v.as_str()) != Some("ok")
                || a.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true)
                || a.get("in_summer_mode")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true)
                || any_timer
                || (device.zont.require_schedule_match && !check_goal_ok)
                || !within_tol(room, a_temp, 0.2)
                || !on_request(device, &b)
                || one_by_id(&cs, device.zont.dhw_circuit_id)?
                    .get("type")
                    .and_then(|v| v.as_str())
                    != Some("dhw")
            {
                return Err(ClimateError::Validation("Schedule check failed".into()));
            }
            let cfg = device
                .configuration
                .as_ref()
                .ok_or_else(|| ClimateError::Validation("Missing config".into()))?;
            let found = parse_layout(cfg, device.zont)?;
            let cfg_c = cfg
                .get("heating_circuits")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ClimateError::Validation("Missing circuits".into()))?;
            let a_hyst = a
                .get("hysteresis")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite());
            let b_hyst = b
                .get("hysteresis")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite());
            if found != s.layout
                || !a_hyst.is_some_and(|v| AIR_BANDS.contains(&v))
                || !b_hyst.is_some_and(|v| BOILER_BANDS.contains(&v))
                || a_hyst
                    != one_by_id(cfg_c, device.zont.air_circuit_id)?
                        .get("hysteresis")
                        .and_then(|v| v.as_f64())
                || b_hyst
                    != one_by_id(cfg_c, device.zont.boiler_circuit_id)?
                        .get("hysteresis")
                        .and_then(|v| v.as_f64())
            {
                return Err(ClimateError::Validation("Config check failed".into()));
            }
            if let Some(ref f_lay) = found {
                let w = one_by_id(&cs, f_lay.wid)?;
                if w.get("is_off").and_then(|v| v.as_bool()) != Some(true)
                    || w.get("active").and_then(|v| v.as_bool()) != Some(false)
                    || w.get("current_mode").and_then(|v| v.as_i64()) != f_lay.ids.get("0").copied()
                {
                    return Err(ClimateError::Validation("Water circuit not parked".into()));
                }
            }
            update_sample(s, &a, &b, now)?;
            sync_live_telemetry(s, device, now);
            if s.layout.is_some() {
                s.watch_schedule = Some(true);
                s.pin = s.air.or(s.pin);
            }
            s.sync_since = None;
            s.alarm = Some(false);
            s.diagnostic = None;
            s.standby = None;
            s.standby_at = None;
            s.auto_resume = None;
            s.cloud_timeouts.clear();
            s.lease_read_errs = None;
            s.lease_read_err_since = None;
            s.message = "Расписание ZONT подтверждено".into();
            persist(s)?;
            return Ok(true);
        }
        if req.action != "start" {
            device.check(now, false, s.layout.as_ref())?;
            configure(s, &req, device, now, persist, backup)?;
            return Ok(true);
        }
        if !permitted || !s.prepared {
            s.message = "Запуск отменён: нет разрешения на прямое управление".into();
            s.revision += 1;
            persist(s)?;
            return Ok(true);
        }
        s.enabled = true;
        s.message = "Ожидаю свежий расчёт".into();
        s.alarm = Some(false);
        s.revision += 1;
        persist(s)?;
    }

    if !s.enabled {
        if s.alarm.unwrap_or(false) && s.layout.is_some() {
            if now - s.link_checked.unwrap_or(0) >= 50 {
                let link = link_status(s, device, now)?;
                s.message = match link.as_str() {
                    "offline" => "Нет связи с контроллером. Команды остановлены",
                    "unverified" => "Жду подтверждения режимов от устройства",
                    _ => "Устройство на связи. Необходимо сверить расписание",
                }
                .into();
                let end = s.last_received.unwrap_or(0);
                if end > 0 && end <= now + 10 && (link != "offline" || s.sample_end != Some(end)) {
                    s.boiler_sample = None;
                    if let Ok(bs) = read_boiler_sample(device, end) {
                        s.boiler_sample = Some(bs);
                        s.sample_end = Some(end);
                    }
                }
                if link == "verified"
                    && let Some(since) = s.sync_since
                    && !sync_confirmed(device, since, now).unwrap_or(false)
                {
                    s.message =
                        "Связь есть. Нет успешной синхронизации настроек с прибором".into();
                }
                persist(s)?;
            }
            return Ok(true);
        }
        if now - s.checked.unwrap_or(0) >= 600 {
            let (a, b, cs) = read_circuits(device)?;
            update_sample(s, &a, &b, now)?;
            if s.prepared {
                let lay = s
                    .layout
                    .as_ref()
                    .ok_or_else(|| ClimateError::Validation("Missing layout".into()))?;
                let w = one_by_id(&cs, lay.wid)?;
                if w.get("is_off").and_then(|v| v.as_bool()) != Some(true)
                    || w.get("active").and_then(|v| v.as_bool()) != Some(false)
                {
                    return Err(ClimateError::Validation(
                        "Water circuit unexpectedly active".into(),
                    ));
                }
            }
            persist(s)?;
        }
        return Ok(s.alarm.unwrap_or(false));
    }

    if !permitted {
        return Err(ClimateError::Validation("Not permitted".into()));
    }
    let opts = options.ok_or_else(|| ClimateError::Validation("Missing options".into()))?;
    if s.until.is_some() && !opts.allows(s.desired.unwrap_or(0) != 0) {
        restore(s, device, now, persist, false)?;
        return Ok(true);
    }

    let room = device.check(now, false, s.layout.as_ref())?;
    if !(safety.room_min_c < room
        && room < safety.room_max_c
        && 5.0 < device.water
        && device.water < 65.0)
    {
        return Err(ClimateError::Validation(
            "Room or water temp out of bounds".into(),
        ));
    }
    let cfg = device
        .configuration
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing config".into()))?;
    if parse_layout(cfg, device.zont)? != s.layout {
        return Err(ClimateError::Validation("Layout changed".into()));
    }
    let (a, b, cs) = read_circuits(device)?;
    let a_temp = a.get("actual_temp").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
    let a_hyst = a
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    let b_hyst = b
        .get("hysteresis")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite());
    if a_hyst.is_none()
        || b_hyst.is_none()
        || a_hyst != s.air
        || b_hyst != s.boiler
        || a.get("status").and_then(|v| v.as_str()) != Some("ok")
        || b.get("status").and_then(|v| v.as_str()) != Some("ok")
        || !on_request(device, &b)
        || a.get("in_summer_mode")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
        || !within_tol(room, a_temp, 0.2)
    {
        return Err(ClimateError::Validation("Live circuit check failed".into()));
    }
    update_sample(s, &a, &b, now)?;
    sync_live_telemetry(s, device, now);

    let lay = s
        .layout
        .clone()
        .ok_or_else(|| ClimateError::Validation("Missing layout".into()))?;

    if let Some(until) = s.until {
        let w = one_by_id(&cs, lay.wid)?;
        let desired = s
            .desired
            .ok_or_else(|| ClimateError::Validation("Missing desired".into()))?;
        let parked = *lay
            .ids
            .get("0")
            .ok_or_else(|| ClimateError::Validation("Missing parked preset".into()))?;
        let mid = *lay
            .ids
            .get(&desired.to_string())
            .ok_or_else(|| ClimateError::Validation("Missing active preset".into()))?;
        let am = a.get("current_mode").and_then(|v| v.as_i64());
        let wm = w.get("current_mode").and_then(|v| v.as_i64());
        let early_restored = am == Some(normal_id)
            && wm == Some(parked)
            && is_zero_or_null(a.get("time_left"))
            && is_zero_or_null(w.get("time_left"));
        let finishing_restored = s.ack.unwrap_or(false)
            && now >= until.saturating_sub(safety.finish_grace_secs)
            && (am == Some(mid) || am == Some(normal_id))
            && (wm == Some(mid) || wm == Some(parked))
            && (am == Some(normal_id) || (desired != 0 && wm == Some(parked)));
        if early_restored || finishing_restored {
            let restore_wall = Instant::now();
            let restore_clock_start = device.api.now_secs();
            restore(s, device, now, persist, true)?;
            let wall_fast = restore_wall.elapsed() < Duration::from_secs(15);
            let clock_fast = device.api.now_secs().saturating_sub(restore_clock_start) < 15;
            let live_now = device.api.now_secs();
            let eff_now = if (0..60).contains(&(live_now - now)) {
                live_now
            } else {
                now
            };
            let next_slot_ready = eff_now.rem_euclid(600) < safety.slot_window_secs
                && eff_now.div_euclid(600) != s.slot.unwrap_or(0).div_euclid(600);
            let chain = chain_pass == 0
                && !restore_only
                && s.until.is_none()
                && !s.alarm.unwrap_or(false)
                && s.enabled
                && permitted
                && wall_fast
                && clock_fast
                && next_slot_ready;
            if chain {
                now = eff_now;
                continue;
            }
            return Ok(true);
        }
        inspect_lease(s, device, now, &a, &b, &cs)?;
        let w_active = w.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
        if desired != 0
            && device.water_at > s.sent.unwrap_or(0)
            && device.water_at == device.bus_at
            && (device.water >= safety.overtemp_cap_c
                || (device.ch
                    && w_active
                    && s.confirmed.is_some()
                    && device.water >= desired as f64 + safety.overtemp_margin_c))
        {
            s.reached = Some(ReachedEvent {
                at: device.water_at,
                flow: device.water,
                target: desired,
            });
            s.returning = Some(true);
            s.return_since.get_or_insert(now);
            persist(s)?;
            restore(s, device, now, persist, false)?;
            if s.until.is_none() && !s.alarm.unwrap_or(false) {
                s.message =
                    "Защита по перегреву подачи. Запрос RL снят, расписание восстановлено".into();
            }
        }
        persist(s)?;
        return Ok(true);
    }

    let w = one_by_id(&cs, lay.wid)?;
    let air_tgt = a.get("target_temp").and_then(|v| v.as_f64());
    let goal_matches_normal = goal_matches_boundary(device.site, air_tgt, now);
    if a.get("current_mode").and_then(|v| v.as_i64()) != Some(normal_id)
        || (device.zont.require_schedule_match && !goal_matches_normal)
        || a.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true)
        || !is_zero_or_null(a.get("time_left"))
        || w.get("is_off").and_then(|v| v.as_bool()) != Some(true)
        || w.get("active").and_then(|v| v.as_bool()) != Some(false)
        || w.get("name").and_then(|v| v.as_str()) != Some(device.zont.water_consumer_name.as_str())
        || w.get("type").and_then(|v| v.as_str()) != Some("consumer")
        || !is_zero_or_null(w.get("time_left"))
    {
        return Err(ClimateError::Validation(
            "Not in normal schedule state".into(),
        ));
    }

    if now.rem_euclid(600) >= safety.slot_window_secs
        || now.div_euclid(600) == s.slot.unwrap_or(0).div_euclid(600)
    {
        s.message = "Жду следующий 10-минутный расчёт".into();
        persist(s)?;
        return Ok(true);
    }

    let f = match frame {
        Some(f) => f,
        None => fetch()?,
    };
    let (stamp, temp, reason) = if recovery_ready(&f, now, device.site, device.zont) {
        let plan = &f["recovery"];
        let stamp = plan["at"]
            .as_i64()
            .ok_or_else(|| ClimateError::Validation("Missing recovery timestamp".into()))?;
        let (temp, reason) =
            recovery_target_with_prior(&f, now, room, &a, &b, device, opts, Some(s))?;
        let choice = plan.get("choice").and_then(|v| v.as_f64());
        s.decision = Some(DecisionRecord {
            at: stamp,
            source: Some("recovery".into()),
            rl: choice,
            ml: plan.get("ml_supply").and_then(|v| v.as_f64()),
            heat: choice.map(|c| c != 0.0).unwrap_or(false),
            cap: Some(boiler_cap(&b, device)?),
            target: temp,
            reason: reason.clone(),
            ml_on: plan.get("ml_on").and_then(|v| v.as_u64()).map(|v| v as usize),
            ml_n: plan.get("ml_n").and_then(|v| v.as_u64()).map(|v| v as usize),
            rl_on: plan.get("rl_on").and_then(|v| v.as_u64()).map(|v| v as usize),
            rl_n: plan.get("rl_n").and_then(|v| v.as_u64()).map(|v| v as usize),
        });
        (stamp, temp, reason)
    } else {
        if !is_fresh_dispatch(&f, now, device.site) {
            s.message = "Нет свежего решения. Работает расписание".into();
            persist(s)?;
            return Ok(true);
        }
        let vote = &f["heat_shadow"]["dispatch"]["actor"];
        let (min_g, max_g) = frame_goal_horizon(&f, device.site, device.zont, now);
        let vh = vote.get("heat").and_then(|v| v.as_bool());
        let stamp = now.div_euclid(600) * 600;
        if (vh == Some(false) && room < min_g - 0.5) || (vh == Some(true) && room >= max_g + 0.35) {
            let msg = "Ограничение по температуре спальни. Работает расписание".to_string();
            s.slot = Some(stamp);
            s.decision = Some(DecisionRecord {
                at: stamp,
                source: None,
                rl: vote.get("supply").and_then(|v| v.as_f64()),
                ml: f
                    .pointer("/heat_shadow/dispatch/water_shadow/supply")
                    .and_then(|v| v.as_f64()),
                heat: vh.unwrap_or(false),
                cap: Some(boiler_cap(&b, device)?),
                target: None,
                reason: Some(msg.clone()),
                ml_on: None,
                ml_n: None,
                rl_on: None,
                rl_n: None,
            });
            s.message = msg;
            persist(s)?;
            return Ok(true);
        }
        let (temp, reason) =
            joint_target_with_prior(&f, now, room, &a, &b, device, opts, Some(s))?;
        s.decision = Some(DecisionRecord {
            at: stamp,
            source: None,
            rl: vote.get("supply").and_then(|v| v.as_f64()),
            ml: f
                .pointer("/heat_shadow/dispatch/water_shadow/supply")
                .and_then(|v| v.as_f64()),
            heat: vh.unwrap_or(false),
            cap: Some(boiler_cap(&b, device)?),
            target: temp,
            reason: reason.clone(),
            ml_on: None,
            ml_n: None,
            rl_on: None,
            rl_n: None,
        });
        (stamp, temp, reason)
    };

    if let Some(r) = reason {
        // Keep the 10-min slot open for reactive retry within slot_window_secs only when room
        // is near native cut-in (<= goal + 0.25 °C); warm rooms stamp s.slot to avoid redundant reads.
        let near_watch =
            r == "RL выбрал паузу. Запрос уже снят" && room <= device.site.goal_at(now) + 0.25;
        if !near_watch {
            s.slot = Some(stamp);
        }
        s.message = r;
        persist(s)?;
        return Ok(true);
    }

    let chosen = temp.ok_or_else(|| ClimateError::Validation("No chosen target".into()))?;
    let mid = *lay
        .ids
        .get(&chosen.to_string())
        .ok_or_else(|| ClimateError::Validation("Missing preset id".into()))?;

    let prior = s.clone();
    if !execute_timed_lease(
        s,
        device,
        now,
        stamp,
        chosen,
        mid,
        10,
        Some(&prior),
        can_send,
        persist,
    )? {
        // Keep slot open so a transient pre-send condition change (e.g. brief DHW tap) can retry
        // cleanly within slot_window_secs without dropping the whole 10-min slot.
        s.message = "Перед отправкой изменились условия. Команда отменена".into();
        if let Some(dec) = s.decision.as_mut() {
            dec.target = None;
            dec.reason = Some(s.message.clone());
        }
        persist(s)?;
        return Ok(true);
    }
    return Ok(true);
    }
    Ok(true)
}
