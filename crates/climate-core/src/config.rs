//! Site configuration (`SiteConfig`), PZA curve, schedule helpers, finite JSON serialization,
//! collision-safe atomic fsync persistence, and cross-process controller locking.
use chrono::{FixedOffset, TimeZone};
use serde::ser::{
    Error as SerError, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub const AIR_BANDS: [f64; 5] = [0.1, 0.2, 0.3, 0.4, 0.5];
pub const BOILER_BANDS: [f64; 6] = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
pub const STEP_SECS: i64 = 600;

/// Exact gap-warning string preserved for drop-in web portal compatibility.
pub const HISTORY_GAP_WARNING: &str =
    "За последние 25 часов есть пропуски. Прогноз приостановлен.";

pub const DEFAULT_SCHEDULE_PROFILE: [f64; 24] = [
    23.0, 23.0, 23.0, 23.0, 23.0, 23.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0,
    24.0, 24.0, 24.0, 24.0, 24.0, 23.0, 23.0, 23.0,
];

#[derive(Debug, Error)]
pub enum ClimateError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("SQLite error: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("Transient HTTP error: {0}")]
    TransientHttp(String),
    #[error("Cloud timeout: {0}")]
    CloudTimeout(String),
    #[error("Hot water demand active")]
    HotWaterDemand,
    #[error("{0}")]
    Validation(String),
}

impl ClimateError {
    /// Returns true only for transient network/cloud timeouts safe for bounded read-only retry.
    #[inline]
    pub fn is_transient(&self) -> bool {
        matches!(self, Self::CloudTimeout(_) | Self::TransientHttp(_))
    }
}

pub type Result<T> = std::result::Result<T, ClimateError>;

#[derive(Debug, Error)]
pub enum ControllerLockError {
    #[error("Controller lock busy")]
    Busy,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Open-Meteo geographic and dual-facade solar orientation configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeatherConfig {
    pub latitude: f64,
    pub longitude: f64,
    #[serde(default = "default_facade_azimuths")]
    pub facade_azimuths: [i32; 2],
}

fn default_facade_azimuths() -> [i32; 2] {
    [-45, 135]
}

impl Default for WeatherConfig {
    fn default() -> Self {
        Self {
            latitude: 60.17,
            longitude: 24.94,
            facade_azimuths: default_facade_azimuths(),
        }
    }
}

/// 24-hour target room temperature schedule (°C, one value per local clock hour `0..24`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduleConfig {
    pub hourly_target_c: [f64; 24],
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self {
            hourly_target_c: DEFAULT_SCHEDULE_PROFILE,
        }
    }
}

/// Piecewise-linear weather-compensated supply temperature curve (PZA).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PzaCurve {
    pub outside_c: Vec<f64>,
    pub supply_c: Vec<f64>,
}

impl Default for PzaCurve {
    fn default() -> Self {
        Self {
            outside_c: vec![-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0],
            supply_c: vec![64.0, 61.4, 56.9, 50.5, 42.4, 32.4, 20.6],
        }
    }
}

impl PzaCurve {
    pub fn validate(&self) -> Result<()> {
        if self.outside_c.len() < 2 || self.outside_c.len() != self.supply_c.len() {
            return Err(ClimateError::Validation(
                "pza_curve requires >= 2 matching outside_c / supply_c points".into(),
            ));
        }
        if !self.outside_c.iter().all(|v| v.is_finite())
            || !self.supply_c.iter().all(|v| v.is_finite())
        {
            return Err(ClimateError::Validation(
                "pza_curve points must be finite".into(),
            ));
        }
        if self.outside_c.windows(2).any(|w| w[1] <= w[0]) {
            return Err(ClimateError::Validation(
                "pza_curve outside_c must be strictly increasing".into(),
            ));
        }
        Ok(())
    }

    /// Piecewise-linear interpolation matching `np.interp(outside, outside_c, supply_c)`.
    #[inline]
    pub fn eval(&self, outside: f64) -> f64 {
        if !outside.is_finite() || self.outside_c.len() < 2 || self.outside_c.len() != self.supply_c.len()
        {
            return f64::NAN;
        }
        let n = self.outside_c.len();
        if outside <= self.outside_c[0] {
            return self.supply_c[0];
        }
        if outside >= self.outside_c[n - 1] {
            return self.supply_c[n - 1];
        }
        for i in 0..(n - 1) {
            if outside <= self.outside_c[i + 1] {
                let t = (outside - self.outside_c[i]) / (self.outside_c[i + 1] - self.outside_c[i]);
                return self.supply_c[i] + t * (self.supply_c[i + 1] - self.supply_c[i]);
            }
        }
        self.supply_c[n - 1]
    }
}

/// Hard safety envelopes and lease timing parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SafetyConfig {
    #[serde(default = "default_room_min")]
    pub room_min_c: f64,
    #[serde(default = "default_room_max")]
    pub room_max_c: f64,
    #[serde(default = "default_overtemp_margin")]
    pub overtemp_margin_c: f64,
    #[serde(default = "default_overtemp_cap")]
    pub overtemp_cap_c: f64,
    #[serde(default = "default_slot_window")]
    pub slot_window_secs: i64,
    #[serde(default = "default_checked_window")]
    pub checked_window_secs: i64,
    #[serde(default = "default_finish_grace")]
    pub finish_grace_secs: i64,
    #[serde(default = "default_natural_grace")]
    pub natural_grace_secs: u64,
    #[serde(default = "default_return_wait")]
    pub return_wait_secs: u64,
    #[serde(default = "default_return_deadline")]
    pub return_deadline_secs: i64,
    #[serde(default = "default_air_band_c")]
    pub default_air_band_c: f64,
}

fn default_room_min() -> f64 {
    21.5
}
fn default_room_max() -> f64 {
    25.3
}
fn default_overtemp_margin() -> f64 {
    6.0
}
fn default_overtemp_cap() -> f64 {
    63.0
}
fn default_slot_window() -> i64 {
    240
}
fn default_checked_window() -> i64 {
    300
}
fn default_finish_grace() -> i64 {
    75
}
fn default_natural_grace() -> u64 {
    12
}
fn default_return_wait() -> u64 {
    24
}
fn default_return_deadline() -> i64 {
    90
}
fn default_air_band_c() -> f64 {
    0.2
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            room_min_c: default_room_min(),
            room_max_c: default_room_max(),
            overtemp_margin_c: default_overtemp_margin(),
            overtemp_cap_c: default_overtemp_cap(),
            slot_window_secs: default_slot_window(),
            checked_window_secs: default_checked_window(),
            finish_grace_secs: default_finish_grace(),
            natural_grace_secs: default_natural_grace(),
            return_wait_secs: default_return_wait(),
            return_deadline_secs: default_return_deadline(),
            default_air_band_c: default_air_band_c(),
        }
    }
}

/// Loopback HTTP portal configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpConfig {
    #[serde(default = "default_bind_host")]
    pub bind_host: String,
    #[serde(default = "default_port")]
    pub port: u16,
}

fn default_bind_host() -> String {
    "127.0.0.1".into()
}
fn default_port() -> u16 {
    8766
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            bind_host: default_bind_host(),
            port: default_port(),
        }
    }
}

/// Controller-agnostic backend selection and extensible backend-specific sections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendConfig {
    /// Active backend kind (`"sim"`, `"zont"`, or a custom adapter name).
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zont: Option<Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            kind: "sim".into(),
            sim: None,
            zont: None,
            extra: BTreeMap::new(),
        }
    }
}

/// Complete site configuration loaded from `--config <path.json>`.
/// Contains ZERO hardcoded installation identifiers or personal data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiteConfig {
    #[serde(default = "default_site_name")]
    pub site_name: String,
    #[serde(default)]
    pub timezone_offset_hours: i32,
    #[serde(default)]
    pub weather: WeatherConfig,
    #[serde(default)]
    pub schedule: ScheduleConfig,
    #[serde(default)]
    pub pza_curve: PzaCurve,
    #[serde(default)]
    pub safety: SafetyConfig,
    #[serde(default)]
    pub http: HttpConfig,
    #[serde(default)]
    pub backend: BackendConfig,
}

fn default_site_name() -> String {
    "Example House".into()
}

impl SiteConfig {
    /// Generic zero-hardware simulator configuration suitable for immediate local demos.
    pub fn default_sim() -> Self {
        Self {
            site_name: "Example Nordic House".into(),
            timezone_offset_hours: 2,
            weather: WeatherConfig::default(),
            schedule: ScheduleConfig::default(),
            pza_curve: PzaCurve::default(),
            safety: SafetyConfig::default(),
            http: HttpConfig::default(),
            backend: BackendConfig::default(),
        }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let cfg: Self = read_json_opt(path)?.ok_or_else(|| {
            ClimateError::Validation(format!("Config file not found: {}", path.display()))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if !(-12..=14).contains(&self.timezone_offset_hours) {
            return Err(ClimateError::Validation(
                "timezone_offset_hours must be within -12..=14".into(),
            ));
        }
        if !self.weather.latitude.is_finite()
            || !(-90.0..=90.0).contains(&self.weather.latitude)
            || !self.weather.longitude.is_finite()
            || !(-180.0..=180.0).contains(&self.weather.longitude)
        {
            return Err(ClimateError::Validation(
                "weather latitude/longitude out of range".into(),
            ));
        }
        validate_profile(&self.schedule.hourly_target_c)?;
        self.pza_curve.validate()?;
        let s = &self.safety;
        if !s.room_min_c.is_finite()
            || !s.room_max_c.is_finite()
            || s.room_min_c >= s.room_max_c
            || !(10.0..=30.0).contains(&s.room_min_c)
            || !(15.0..=35.0).contains(&s.room_max_c)
        {
            return Err(ClimateError::Validation(
                "safety room_min_c/room_max_c invalid".into(),
            ));
        }
        if !s.overtemp_margin_c.is_finite()
            || s.overtemp_margin_c <= 0.0
            || !s.overtemp_cap_c.is_finite()
            || !(35.0..=85.0).contains(&s.overtemp_cap_c)
        {
            return Err(ClimateError::Validation(
                "safety overtemp bounds invalid".into(),
            ));
        }
        if !(30..=590).contains(&s.slot_window_secs)
            || !(30..=600).contains(&s.checked_window_secs)
            || !(0..=180).contains(&s.finish_grace_secs)
            || !(15..=300).contains(&s.return_deadline_secs)
            || !AIR_BANDS.contains(&s.default_air_band_c)
        {
            return Err(ClimateError::Validation(
                "safety timing or default_air_band_c invalid".into(),
            ));
        }
        if self.http.port == 0 || self.http.bind_host.trim().is_empty() {
            return Err(ClimateError::Validation("http bind_host/port invalid".into()));
        }
        if self.backend.kind.trim().is_empty() {
            return Err(ClimateError::Validation("backend.kind must not be empty".into()));
        }
        Ok(())
    }

    #[inline]
    pub fn goal_at(&self, ts: i64) -> f64 {
        goal_at(&self.schedule.hourly_target_c, self.timezone_offset_hours, ts)
    }

    #[inline]
    pub fn goal_horizon(&self, ts: i64) -> (f64, f64) {
        goal_horizon(&self.schedule.hourly_target_c, self.timezone_offset_hours, ts)
    }

    #[inline]
    pub fn format_local_minute(&self, ts: i64) -> String {
        format_local_minute(self.timezone_offset_hours, ts)
    }
}

#[inline]
pub fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

/// Cross-process + in-process exclusive controller lock backed by stdlib `File::lock` (0 `unsafe`).
pub struct ControllerLock {
    mutex: Mutex<()>,
    path: PathBuf,
}

/// RAII guard for `ControllerLock`.
/// `_file` is declared before `_mutex_guard` and unlocked in `Drop` so the OS file lock
/// is always released before the in-process mutex unlocks.
pub struct ControllerLockGuard<'a> {
    _file: File,
    _mutex_guard: MutexGuard<'a, ()>,
}

impl Drop for ControllerLockGuard<'_> {
    fn drop(&mut self) {
        let _ = self._file.unlock();
    }
}

impl ControllerLock {
    pub fn new(path: PathBuf) -> Self {
        Self {
            mutex: Mutex::new(()),
            path,
        }
    }

    pub fn for_state_dir(root: &Path) -> Self {
        Self::new(root.join("controller.lock"))
    }

    fn open_lock_file(&self) -> std::io::Result<File> {
        if let Some(parent) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&self.path)
    }

    /// Acquire exclusive in-process and OS file lock, blocking until available.
    pub fn lock_blocking(&self) -> Result<ControllerLockGuard<'_>> {
        let guard = match self.mutex.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let file = self.open_lock_file()?;
        file.lock()?;
        Ok(ControllerLockGuard {
            _file: file,
            _mutex_guard: guard,
        })
    }

    /// Attempt non-blocking acquisition of both in-process and OS file locks.
    pub fn try_lock(&self) -> std::result::Result<ControllerLockGuard<'_>, ControllerLockError> {
        let guard = match self.mutex.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => return Err(ControllerLockError::Busy),
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        };
        let file = self.open_lock_file()?;
        match file.try_lock() {
            Ok(()) => Ok(ControllerLockGuard {
                _file: file,
                _mutex_guard: guard,
            }),
            Err(std::fs::TryLockError::WouldBlock) => Err(ControllerLockError::Busy),
            Err(std::fs::TryLockError::Error(e)) => Err(ControllerLockError::Io(e)),
        }
    }
}

/// NumPy-compatible `np.clip(x, lo, hi)`: never panics on NaN or inverted bounds,
/// propagates NaN, and clips `±Inf` to `[lo, hi]`.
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

#[inline]
pub fn local_hour(tz_offset_hours: i32, ts: i64) -> usize {
    let h = (ts.div_euclid(3600) + tz_offset_hours as i64).rem_euclid(24);
    h as usize
}

#[inline]
pub fn goal_at(schedule: &[f64; 24], tz_offset_hours: i32, ts: i64) -> f64 {
    schedule[local_hour(tz_offset_hours, ts)]
}

/// Target range `(min, max)` over the next 3 hours (`now..=now+3h`) for anticipatory pre-heat/pre-cool.
#[inline]
pub fn goal_horizon(schedule: &[f64; 24], tz_offset_hours: i32, ts: i64) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for k in 0..=18 {
        let g = goal_at(schedule, tz_offset_hours, ts.saturating_add(k * 600));
        lo = lo.min(g);
        hi = hi.max(g);
    }
    (lo, hi)
}

/// Format unix timestamp as local ISO-8601 with minute precision (`YYYY-MM-DDTHH:MM±HH:MM`).
/// Never panics on out-of-range timestamps.
pub fn format_local_minute(tz_offset_hours: i32, ts: i64) -> String {
    let Some(tz) = FixedOffset::east_opt(tz_offset_hours * 3600) else {
        return ts.to_string();
    };
    match tz.timestamp_opt(ts, 0).single() {
        Some(dt) => dt.format("%Y-%m-%dT%H:%M%:z").to_string(),
        None => ts.to_string(),
    }
}

/// Parse ISO-8601 timestamp with timezone into unix seconds.
pub fn parse_iso_timestamp(s: &str) -> Result<i64> {
    chrono::DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.timestamp())
        .or_else(|_| {
            chrono::DateTime::parse_from_str(s, "%Y-%m-%dT%H:%M%:z").map(|dt| dt.timestamp())
        })
        .map_err(|e| ClimateError::Validation(format!("Invalid ISO timestamp {s}: {e}")))
}

/// Validate a 24-hour target temperature schedule (22..=25 °C in 0.5 °C steps).
pub fn validate_profile(values: &[f64]) -> Result<[f64; 24]> {
    if values.len() != 24 {
        return Err(ClimateError::Validation(
            "Schedule requires 24 values in 0.5 C steps between 22 and 25 C".into(),
        ));
    }
    let mut out = [0.0; 24];
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() || !(22.0..=25.0).contains(&v) || (v * 2.0).fract() != 0.0 {
            return Err(ClimateError::Validation(
                "Schedule requires 24 values in 0.5 C steps between 22 and 25 C".into(),
            ));
        }
        out[i] = v;
    }
    Ok(out)
}

/// Read JSON file if it exists, stripping optional UTF-8 BOM.
/// Fails closed on permission/I/O errors rather than treating unreadable files as missing.
pub fn read_json_opt<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    Ok(Some(serde_json::from_str(trimmed)?))
}

struct FiniteValue<'a, T: ?Sized>(&'a T);

impl<T: Serialize + ?Sized> Serialize for FiniteValue<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.0.serialize(FiniteSerializer(serializer))
    }
}

/// Serializer wrapper that rejects any non-finite (`NaN`, `±Infinity`) floats (`allow_nan=False`).
pub struct FiniteSerializer<S>(pub S);
pub struct FiniteCompound<C>(C);

impl<C: SerializeSeq> SerializeSeq for FiniteCompound<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_element(&FiniteValue(value))
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

impl<C: SerializeTuple> SerializeTuple for FiniteCompound<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_element(&FiniteValue(value))
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

impl<C: SerializeTupleStruct> SerializeTupleStruct for FiniteCompound<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_field(&FiniteValue(value))
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

impl<C: SerializeTupleVariant> SerializeTupleVariant for FiniteCompound<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_field(&FiniteValue(value))
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

impl<C: SerializeMap> SerializeMap for FiniteCompound<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_key<T: ?Sized + Serialize>(
        &mut self,
        key: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_key(&FiniteValue(key))
    }

    fn serialize_value<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_value(&FiniteValue(value))
    }

    fn serialize_entry<K: ?Sized + Serialize, V: ?Sized + Serialize>(
        &mut self,
        key: &K,
        value: &V,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_entry(&FiniteValue(key), &FiniteValue(value))
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

impl<C: SerializeStruct> SerializeStruct for FiniteCompound<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_field(key, &FiniteValue(value))
    }

    fn skip_field(&mut self, key: &'static str) -> std::result::Result<(), Self::Error> {
        self.0.skip_field(key)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

impl<C: SerializeStructVariant> SerializeStructVariant for FiniteCompound<C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.0.serialize_field(key, &FiniteValue(value))
    }

    fn skip_field(&mut self, key: &'static str) -> std::result::Result<(), Self::Error> {
        self.0.skip_field(key)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

impl<S: Serializer> Serializer for FiniteSerializer<S> {
    type Ok = S::Ok;
    type Error = S::Error;

    type SerializeSeq = FiniteCompound<S::SerializeSeq>;
    type SerializeTuple = FiniteCompound<S::SerializeTuple>;
    type SerializeTupleStruct = FiniteCompound<S::SerializeTupleStruct>;
    type SerializeTupleVariant = FiniteCompound<S::SerializeTupleVariant>;
    type SerializeMap = FiniteCompound<S::SerializeMap>;
    type SerializeStruct = FiniteCompound<S::SerializeStruct>;
    type SerializeStructVariant = FiniteCompound<S::SerializeStructVariant>;

    fn serialize_bool(self, v: bool) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_bool(v)
    }
    fn serialize_i8(self, v: i8) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_i8(v)
    }
    fn serialize_i16(self, v: i16) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_i16(v)
    }
    fn serialize_i32(self, v: i32) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_i32(v)
    }
    fn serialize_i64(self, v: i64) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_i64(v)
    }
    fn serialize_i128(self, v: i128) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_i128(v)
    }
    fn serialize_u8(self, v: u8) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_u8(v)
    }
    fn serialize_u16(self, v: u16) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_u16(v)
    }
    fn serialize_u32(self, v: u32) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_u32(v)
    }
    fn serialize_u64(self, v: u64) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_u64(v)
    }
    fn serialize_u128(self, v: u128) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_u128(v)
    }
    fn serialize_f32(self, v: f32) -> std::result::Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(S::Error::custom("Non-finite f32 is not allowed in JSON"));
        }
        self.0.serialize_f32(v)
    }
    fn serialize_f64(self, v: f64) -> std::result::Result<Self::Ok, Self::Error> {
        if !v.is_finite() {
            return Err(S::Error::custom("Non-finite f64 is not allowed in JSON"));
        }
        self.0.serialize_f64(v)
    }
    fn serialize_char(self, v: char) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_char(v)
    }
    fn serialize_str(self, v: &str) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_str(v)
    }
    fn serialize_bytes(self, v: &[u8]) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_bytes(v)
    }
    fn serialize_none(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_none()
    }
    fn serialize_some<T: ?Sized + Serialize>(
        self,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_some(&FiniteValue(value))
    }
    fn serialize_unit(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_unit()
    }
    fn serialize_unit_struct(
        self,
        name: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_unit_struct(name)
    }
    fn serialize_unit_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_unit_variant(name, variant_index, variant)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.serialize_newtype_struct(name, &FiniteValue(value))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0
            .serialize_newtype_variant(name, variant_index, variant, &FiniteValue(value))
    }
    fn serialize_seq(
        self,
        len: Option<usize>,
    ) -> std::result::Result<Self::SerializeSeq, Self::Error> {
        self.0.serialize_seq(len).map(FiniteCompound)
    }
    fn serialize_tuple(
        self,
        len: usize,
    ) -> std::result::Result<Self::SerializeTuple, Self::Error> {
        self.0.serialize_tuple(len).map(FiniteCompound)
    }
    fn serialize_tuple_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleStruct, Self::Error> {
        self.0.serialize_tuple_struct(name, len).map(FiniteCompound)
    }
    fn serialize_tuple_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleVariant, Self::Error> {
        self.0
            .serialize_tuple_variant(name, variant_index, variant, len)
            .map(FiniteCompound)
    }
    fn serialize_map(
        self,
        len: Option<usize>,
    ) -> std::result::Result<Self::SerializeMap, Self::Error> {
        self.0.serialize_map(len).map(FiniteCompound)
    }
    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStruct, Self::Error> {
        self.0.serialize_struct(name, len).map(FiniteCompound)
    }
    fn serialize_struct_variant(
        self,
        name: &'static str,
        variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStructVariant, Self::Error> {
        self.0
            .serialize_struct_variant(name, variant_index, variant, len)
            .map(FiniteCompound)
    }
    fn collect_str<T: ?Sized + std::fmt::Display>(
        self,
        value: &T,
    ) -> std::result::Result<Self::Ok, Self::Error> {
        self.0.collect_str(value)
    }
    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

/// Serialize a value to JSON bytes, rejecting any NaN or ±Infinity float (`allow_nan=False`).
pub fn serialize_json_finite<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::new(&mut buf);
    value.serialize(FiniteSerializer(&mut ser))?;
    Ok(buf)
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Create a unique temp file in the same directory as `path`, write & fsync `bytes`,
/// atomically rename into place, and fsync the parent directory on Unix.
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(p) = parent {
        fs::create_dir_all(p)?;
    }
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let pid = std::process::id();

    let mut created: Option<(PathBuf, File)> = None;
    for _ in 0..64 {
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".tmp.{fname}.{pid}.{seq}");
        let candidate = match parent {
            Some(p) => p.join(tmp_name),
            None => PathBuf::from(tmp_name),
        };
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                created = Some((candidate, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    let (tmp, mut file) = created.ok_or_else(|| {
        ClimateError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "Could not allocate unique atomic temp file",
        ))
    })?;

    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }

    let rename_res = {
        #[cfg(windows)]
        {
            let mut last = Ok(());
            for attempt in 0..20 {
                match fs::rename(&tmp, path) {
                    Ok(()) => {
                        last = Ok(());
                        break;
                    }
                    Err(e)
                        if e.kind() == std::io::ErrorKind::PermissionDenied && attempt < 19 =>
                    {
                        last = Err(e);
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(e) => {
                        last = Err(e);
                        break;
                    }
                }
            }
            last
        }
        #[cfg(not(windows))]
        {
            fs::rename(&tmp, path)
        }
    };
    if let Err(e) = rename_res {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }

    #[cfg(unix)]
    {
        let dir_path = parent.unwrap_or_else(|| Path::new("."));
        File::open(dir_path)?.sync_all()?;
    }
    Ok(())
}

/// Atomic JSON write with `allow_nan=False`, collision-safe temp file, and fsync.
pub fn save_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serialize_json_finite(value)?;
    write_bytes_atomic(path, &bytes)
}

/// Remove orphaned `.tmp.*` staging files older than `max_age_secs` left behind by abrupt kills.
pub fn sweep_stale_tmp_files(dir: &Path, max_age_secs: u64) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if !s.starts_with(".tmp.") && !(s.starts_with('.') && s.ends_with(".tmp")) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let stale = meta
            .modified()
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age.as_secs() >= max_age_secs);
        if stale && fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Round-half-to-even to `digits` decimal places (matching Python's `round(x, ndigits)`).
#[inline]
pub fn round_digits(x: f64, digits: i32) -> f64 {
    let scale = 10_f64.powi(digits);
    (x * scale).round_ties_even() / scale
}
