//! ZONT HTTP transport trait, real HTTPS client (no redirects, strict timeouts, bounded reads),
//! explicit-allowlist `ReadOnlyTransport`, and hardware-verified `DeviceSession` wrapper.
use crate::config::ZontConfig;
use crate::native::WaterLayout;
use climate_core::config::{unix_now, ClimateError, Result, SiteConfig};
use climate_core::telemetry::{collect_arrays, unpack_rows};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::time::Duration;

pub const API_BASE: &str = "https://my.zont.online/api/";
pub const V3_DEVICES: &str = "https://my.zont.online/api/widget/v3/devices";
pub const MAX_HTTP_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;

fn is_printable_ascii(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

enum BoundedJsonError {
    TooLarge,
    Io(std::io::Error),
    Json(serde_json::Error),
}

fn read_json_bounded(resp: ureq::Response) -> std::result::Result<Value, BoundedJsonError> {
    let mut buf = Vec::new();
    resp.into_reader()
        .take(MAX_HTTP_RESPONSE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(BoundedJsonError::Io)?;
    if (buf.len() as u64) > MAX_HTTP_RESPONSE_BYTES {
        return Err(BoundedJsonError::TooLarge);
    }
    serde_json::from_slice(&buf).map_err(BoundedJsonError::Json)
}

pub fn extract_history_response(v: &Value, ident: i64, kinds: &[&str]) -> Result<Value> {
    if v.get("ok").and_then(|b| b.as_bool()) == Some(false) {
        let code = v
            .get("error")
            .and_then(|e| e.as_str())
            .filter(|s| !s.is_empty());
        if code.is_some_and(|c| c.eq_ignore_ascii_case("timeout")) {
            return Err(ClimateError::CloudTimeout(
                "ZONT declined history request: timeout".into(),
            ));
        }
        return Err(ClimateError::Validation(
            "ZONT declined history request".into(),
        ));
    }
    let responses = v
        .get("responses")
        .and_then(|r| r.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing responses".into()))?;
    let item = responses
        .first()
        .ok_or_else(|| ClimateError::Validation("Empty history response".into()))?;
    if item.get("ok").and_then(|b| b.as_bool()) != Some(true)
        || item.get("device_id").and_then(|d| d.as_i64()) != Some(ident)
    {
        let item_err = item
            .get("error")
            .and_then(|e| e.as_str())
            .filter(|s| !s.is_empty());
        if item_err.is_some_and(|c| c.eq_ignore_ascii_case("timeout")) {
            return Err(ClimateError::CloudTimeout(
                "Device history read failed: timeout".into(),
            ));
        }
        return Err(ClimateError::Validation(
            "Device history read failed".into(),
        ));
    }
    let mut out = serde_json::Map::new();
    for &k in kinds {
        if let Some(val) = item.get(k) {
            out.insert(k.to_string(), val.clone());
        }
    }
    if out.is_empty() {
        return Err(ClimateError::Validation(
            "Response missing requested telemetry fields".into(),
        ));
    }
    Ok(Value::Object(out))
}

/// Abstract ZONT transport so every safety scenario can be tested deterministically with zero network I/O.
pub trait ZontTransport: Send + Sync {
    fn ident(&self) -> i64;
    fn call(&self, url: &str, body: Option<&Value>) -> Result<Value>;
    fn fetch_history(&self, kinds: &[&str], first: i64, last: i64) -> Result<Value> {
        let payload = json!({
            "requests": [{
                "device_id": self.ident(),
                "data_types": kinds,
                "mintime": first,
                "maxtime": last,
            }]
        });
        let v = self.call(&format!("{API_BASE}load_data"), Some(&payload))?;
        extract_history_response(&v, self.ident(), kinds)
    }
    fn sleep_secs(&self, secs: u64) {
        std::thread::sleep(Duration::from_secs(secs));
    }
    fn now_secs(&self) -> i64 {
        unix_now()
    }
}

/// Production HTTPS client using rustls (no redirects, strict 12s / 90s timeouts, 16 MiB body cap).
pub struct ZontHttpClient {
    ident: i64,
    client_header: String,
    token: String,
    agent_fast: ureq::Agent,
    agent_hist: ureq::Agent,
}

impl ZontHttpClient {
    pub fn new(ident: i64, client_header: String, token: String) -> Result<Self> {
        if !is_printable_ascii(&client_header) || !is_printable_ascii(&token) {
            return Err(ClimateError::Validation(
                "Invalid ZONT credentials format".into(),
            ));
        }
        // Disable idle connection pooling so cross-tick POST calls never hit stale server-closed
        // TLS sockets (`ureq 2.x` never retries POST on recycled sockets and has no idle TTL).
        let agent_fast = ureq::AgentBuilder::new()
            .redirects(0)
            .max_idle_connections(0)
            .timeout_connect(Duration::from_secs(5))
            .timeout(Duration::from_secs(18))
            .build();
        let agent_hist = ureq::AgentBuilder::new()
            .redirects(0)
            .max_idle_connections(0)
            .timeout_connect(Duration::from_secs(10))
            .timeout(Duration::from_secs(45))
            .build();
        Ok(Self {
            ident,
            client_header,
            token,
            agent_fast,
            agent_hist,
        })
    }

    fn read_credential_file(
        cred_dir: &std::path::Path,
        primary: &str,
        fallback: &str,
    ) -> std::io::Result<String> {
        match std::fs::read_to_string(cred_dir.join(primary)) {
            Ok(s) => Ok(s),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::read_to_string(cred_dir.join(fallback))
            }
            Err(e) => Err(e),
        }
    }

    pub fn load_from_credentials(ident: i64, cred_dir: &std::path::Path) -> Result<Self> {
        let client = Self::read_credential_file(cred_dir, "client", "zont-client")?
            .trim()
            .to_string();
        let token = Self::read_credential_file(cred_dir, "token", "zont-token")?
            .trim()
            .to_string();
        Self::new(ident, client, token)
    }

    /// Read-only history fetch with exponential backoff on 429/5xx and mid-body I/O/EOF drops.
    pub fn fetch_history(&self, kinds: &[&str], first: i64, last: i64) -> Result<Value> {
        let payload = json!({
            "requests": [{
                "device_id": self.ident,
                "data_types": kinds,
                "mintime": first,
                "maxtime": last,
            }]
        });
        let url = format!("{API_BASE}load_data");
        let backoffs = [5u64, 15u64];
        let mut last_err = None;
        for attempt in 0..3 {
            let req = self
                .agent_hist
                .post(&url)
                .set("X-ZONT-Client", &self.client_header)
                .set("X-ZONT-Token", &self.token)
                .set("Content-Type", "application/json");
            match req.send_json(payload.clone()) {
                Ok(resp) => {
                    let status = resp.status();
                    if !(200..300).contains(&status) {
                        last_err = Some(ClimateError::TransientHttp(format!(
                            "Unexpected HTTP {status}"
                        )));
                        if attempt < backoffs.len() {
                            std::thread::sleep(Duration::from_secs(backoffs[attempt]));
                            continue;
                        }
                        break;
                    }
                    match read_json_bounded(resp) {
                        Ok(v) => match extract_history_response(&v, self.ident, kinds) {
                            Ok(rec) => return Ok(rec),
                            Err(e) if e.is_transient() => {
                                last_err = Some(e);
                                if attempt < backoffs.len() {
                                    std::thread::sleep(Duration::from_secs(backoffs[attempt]));
                                    continue;
                                }
                                break;
                            }
                            Err(e) => return Err(e),
                        },
                        Err(BoundedJsonError::TooLarge) => {
                            return Err(ClimateError::Http(
                                "HTTP response exceeded 16 MiB limit".into(),
                            ));
                        }
                        Err(BoundedJsonError::Io(e)) => {
                            last_err = Some(ClimateError::TransientHttp(e.to_string()));
                            if attempt < backoffs.len() {
                                std::thread::sleep(Duration::from_secs(backoffs[attempt]));
                                continue;
                            }
                            break;
                        }
                        Err(BoundedJsonError::Json(e)) => {
                            if e.is_eof() {
                                last_err = Some(ClimateError::TransientHttp(e.to_string()));
                                if attempt < backoffs.len() {
                                    std::thread::sleep(Duration::from_secs(backoffs[attempt]));
                                    continue;
                                }
                                break;
                            }
                            return Err(ClimateError::Json(e));
                        }
                    }
                }
                Err(ureq::Error::Status(code, _)) => {
                    let retryable = matches!(code, 429 | 500 | 502 | 503 | 504);
                    last_err = Some(if retryable {
                        ClimateError::TransientHttp(format!("HTTP {code}"))
                    } else {
                        ClimateError::Http(format!("HTTP {code}"))
                    });
                    if !retryable || attempt >= backoffs.len() {
                        break;
                    }
                    std::thread::sleep(Duration::from_secs(backoffs[attempt]));
                }
                Err(e) => {
                    last_err = Some(ClimateError::TransientHttp(e.to_string()));
                    if attempt >= backoffs.len() {
                        break;
                    }
                    std::thread::sleep(Duration::from_secs(backoffs[attempt]));
                }
            }
        }
        Err(last_err.unwrap_or_else(|| ClimateError::Http("History fetch failed".into())))
    }
}

impl ZontTransport for ZontHttpClient {
    fn ident(&self) -> i64 {
        self.ident
    }

    fn call(&self, url: &str, body: Option<&Value>) -> Result<Value> {
        let resp = match body {
            Some(b) => self
                .agent_fast
                .post(url)
                .set("X-ZONT-Client", &self.client_header)
                .set("X-ZONT-Token", &self.token)
                .set("Content-Type", "application/json")
                .send_json(b.clone()),
            None => self
                .agent_fast
                .get(url)
                .set("X-ZONT-Client", &self.client_header)
                .set("X-ZONT-Token", &self.token)
                .call(),
        }
        .map_err(|e| match e {
            ureq::Error::Transport(_) => ClimateError::TransientHttp(e.to_string()),
            ureq::Error::Status(429 | 500 | 502 | 503 | 504, _) => {
                ClimateError::TransientHttp(e.to_string())
            }
            other => ClimateError::Http(other.to_string()),
        })?;

        let status = resp.status();
        if !(200..300).contains(&status) {
            return Err(ClimateError::TransientHttp(format!(
                "Unexpected HTTP {status}"
            )));
        }
        let x: Value = match read_json_bounded(resp) {
            Ok(v) => v,
            Err(BoundedJsonError::TooLarge) => {
                return Err(ClimateError::Http(
                    "HTTP response exceeded 16 MiB limit".into(),
                ));
            }
            Err(BoundedJsonError::Io(e)) => {
                return Err(ClimateError::TransientHttp(e.to_string()));
            }
            Err(BoundedJsonError::Json(e)) if e.is_eof() => {
                return Err(ClimateError::TransientHttp(e.to_string()));
            }
            Err(BoundedJsonError::Json(e)) => return Err(ClimateError::Json(e)),
        };
        if x.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            let err = x
                .get("error")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            if err.is_some_and(|code| code.eq_ignore_ascii_case("timeout")) {
                return Err(ClimateError::CloudTimeout("ZONT declined: timeout".into()));
            }
            return Err(ClimateError::Validation(match err {
                Some(code) => format!("ZONT declined: {code}"),
                None => "ZONT declined".into(),
            }));
        }
        Ok(x)
    }

    fn fetch_history(&self, kinds: &[&str], first: i64, last: i64) -> Result<Value> {
        ZontHttpClient::fetch_history(self, kinds, first, last)
    }
}

/// Hard safety barrier for shadow / read-only deployments: explicit read-only endpoint allowlist.
pub struct ReadOnlyTransport<T: ZontTransport>(pub T);

impl<T: ZontTransport> ZontTransport for ReadOnlyTransport<T> {
    fn ident(&self) -> i64 {
        self.0.ident()
    }

    fn call(&self, url: &str, body: Option<&Value>) -> Result<Value> {
        let allowed = url == format!("{API_BASE}devices")
            || url == format!("{API_BASE}load_data")
            || url == format!("{API_BASE}raw_events")
            || (url == V3_DEVICES && body.is_none());
        if !allowed {
            return Err(ClimateError::Validation(
                "Blocked ZONT write in read-only shadow mode".into(),
            ));
        }
        self.0.call(url, body)
    }

    fn fetch_history(&self, kinds: &[&str], first: i64, last: i64) -> Result<Value> {
        self.0.fetch_history(kinds, first, last)
    }

    fn sleep_secs(&self, secs: u64) {
        self.0.sleep_secs(secs);
    }

    fn now_secs(&self) -> i64 {
        self.0.now_secs()
    }
}

/// Verified device state cached during a supervisor tick.
pub struct DeviceSession<'a, T: ZontTransport> {
    pub api: &'a T,
    pub site: &'a SiteConfig,
    pub zont: &'a ZontConfig,
    pub direct: bool,
    pub configuration: Option<Value>,
    pub boiler_io: Option<Value>,
    pub air_io: Option<Value>,
    pub outside: Option<f64>,
    pub last_rx: Option<i64>,
    pub memory_pct: Option<i64>,
    pub demand: bool,
    pub demand_at: i64,
    pub water: f64,
    pub flame: bool,
    pub ch: bool,
    pub dhw: bool,
    pub fault: bool,
    pub bus: f64,
    pub bus_at: i64,
    pub water_at: i64,
    pub room_at: Option<i64>,
}

impl<'a, T: ZontTransport> DeviceSession<'a, T> {
    pub fn new(api: &'a T, site: &'a SiteConfig, zont: &'a ZontConfig, direct: bool) -> Self {
        Self {
            api,
            site,
            zont,
            direct,
            configuration: None,
            boiler_io: None,
            air_io: None,
            outside: None,
            last_rx: None,
            memory_pct: None,
            demand: false,
            demand_at: 0,
            water: f64::NAN,
            flame: false,
            ch: false,
            dhw: false,
            fault: false,
            bus: f64::NAN,
            bus_at: 0,
            water_at: 0,
            room_at: None,
        }
    }

    pub fn ident(&self) -> i64 {
        self.api.ident()
    }

    pub fn call(&self, url: &str, body: Option<&Value>) -> Result<Value> {
        self.api.call(url, body)
    }

    /// Read verified air consumer circuit from Widget v3.
    pub fn read_air_circuit(&self) -> Result<Value> {
        let resp = self.call(V3_DEVICES, None)?;
        let devs = resp
            .get("devices")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing devices".into()))?;
        let d = devs
            .iter()
            .find(|x| x.get("id").and_then(|v| v.as_i64()) == Some(self.ident()))
            .ok_or_else(|| ClimateError::Validation("Device not found".into()))?;
        if d.get("online").and_then(|v| v.as_bool()) != Some(true)
            || d.pointer("/state/name").and_then(|v| v.as_str()) != Some("online")
        {
            return Err(ClimateError::TransientHttp("Offline".into()));
        }
        let circuits = d
            .get("circuits")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing circuits".into()))?;
        let c = circuits
            .iter()
            .find(|x| x.get("id").and_then(|v| v.as_i64()) == Some(self.zont.air_circuit_id))
            .ok_or_else(|| ClimateError::Validation("Missing air circuit".into()))?;
        if c.get("type").and_then(|v| v.as_str()) != Some("consumer")
            || c.get("name").and_then(|v| v.as_str()) != Some(self.zont.air_circuit_name.as_str())
        {
            return Err(ClimateError::Validation("Wrong circuit".into()));
        }
        Ok(c.clone())
    }

    /// Activate configured normal schedule mode on the air consumer circuit.
    pub fn activate_air_normal(&self) -> Result<()> {
        let url = format!(
            "{V3_DEVICES}/{}/modes/{}/actions/activate",
            self.ident(),
            self.zont.normal_mode_id
        );
        self.call(&url, Some(&json!({ "circuit_id": self.zont.air_circuit_id })))?;
        Ok(())
    }

    /// Perform full pre-command verification of config, sensors, OpenTherm alignment, and DHW priority.
    pub fn check(
        &mut self,
        now: i64,
        restore: bool,
        pinned_layout: Option<&WaterLayout>,
    ) -> Result<f64> {
        let dev_resp = self.call(
            &format!("{API_BASE}devices"),
            Some(&json!({ "load_io": self.direct })),
        )?;
        let d = dev_resp
            .get("devices")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter().find(|x| {
                    x.get("device_id")
                        .or_else(|| x.get("id"))
                        .and_then(|id| id.as_i64())
                        == Some(self.ident())
                })
            })
            .ok_or_else(|| ClimateError::Validation("Device not found".into()))?;

        let now_live = self.api.now_secs();
        let online = d.get("online").and_then(|v| v.as_bool()).unwrap_or(false);
        let code = d
            .pointer("/device_type/code")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let last_rx = d.get("last_receive_time").and_then(|v| v.as_i64());
        let rx_ok = restore || last_rx.is_some_and(|rx| (-10..180).contains(&(now_live - rx)));
        if code != self.zont.device_type_code {
            return Err(ClimateError::Validation("Device not ready".into()));
        }
        if !online || !rx_ok {
            return Err(ClimateError::TransientHttp("Device not ready".into()));
        }
        self.last_rx = last_rx;
        self.memory_pct = d
            .pointer("/io/memory-use-state/percents")
            .and_then(|v| v.as_i64());

        let cfg = d
            .get("z3k_config")
            .ok_or_else(|| ClimateError::Validation("Missing z3k_config".into()))?
            .clone();
        let state_io = d.pointer("/io/z3k-state");
        self.boiler_io = state_io
            .and_then(|io| io.get(self.zont.boiler_circuit_id.to_string()))
            .cloned();
        self.air_io = state_io
            .and_then(|io| io.get(self.zont.air_circuit_id.to_string()))
            .cloned();
        self.outside = state_io
            .and_then(|io| io.get(self.zont.outside_sensor_id.to_string()))
            .and_then(|w| {
                if w.get("sensor_ok").and_then(|v| v.as_bool()) == Some(true) {
                    w.get("curr_temp")
                        .and_then(|v| v.as_f64())
                        .filter(|v| v.is_finite())
                } else {
                    None
                }
            });

        let circuits = cfg
            .get("heating_circuits")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing heating_circuits".into()))?;
        let modes = cfg
            .get("heating_modes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing heating_modes".into()))?;
        let timetables = cfg
            .get("day_timetables")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation("Missing day_timetables".into()))?;

        fn find_id(items: &[Value], id: i64) -> Result<&Value> {
            items
                .iter()
                .find(|x| x.get("id").and_then(|v| v.as_i64()) == Some(id))
                .ok_or_else(|| ClimateError::Validation(format!("Missing id {id}")))
        }

        let zone = find_id(circuits, self.zont.air_circuit_id)?;
        if restore {
            let normal = find_id(modes, self.zont.normal_mode_id)?;
            let hz = normal.get("heating_zones").and_then(|v| v.as_array());
            let ok = zone.get("type").and_then(|v| v.as_i64()) == Some(3)
                && normal.get("name").and_then(|v| v.as_str())
                    == Some(self.zont.normal_mode_name.as_str())
                && hz.map(|a| a.len()) == Some(1)
                && hz.and_then(|a| a[0].get("heating_circuit").and_then(|v| v.as_i64()))
                    == Some(self.zont.air_circuit_id)
                && hz.and_then(|a| a[0].get("temperature_setting").and_then(|v| v.as_i64()))
                    == Some(self.zont.schedule_timetable_id)
                && timetables.iter().any(|s| {
                    s.get("id").and_then(|v| v.as_i64()) == Some(self.zont.schedule_timetable_id)
                });
            self.configuration = Some(cfg);
            if !ok {
                return Err(ClimateError::Validation("No verified schedule".into()));
            }
            return Ok(self.site.goal_at(now));
        }

        if zone.get("type").and_then(|v| v.as_i64()) != Some(3)
            || zone.get("air_temp_sensor").and_then(|v| v.as_i64())
                != Some(self.zont.room_sensor_id)
            || zone.get("water_temp_sensor").and_then(|v| v.as_i64()) != Some(self.zont.adapter_id)
            || cfg.get("timezone").and_then(|v| v.as_i64())
                != Some(self.site.timezone_offset_hours as i64)
        {
            return Err(ClimateError::Validation("Circuit changed".into()));
        }

        let normal_item = find_id(modes, self.zont.normal_mode_id)?;
        let expected_normal = json!([{
            "heating_circuit": self.zont.air_circuit_id,
            "temperature_setting": self.zont.schedule_timetable_id,
            "adjusting_sensor": Value::Null,
            "pza": Value::Null,
        }]);
        if normal_item.get("name").and_then(|v| v.as_str())
            != Some(self.zont.normal_mode_name.as_str())
            || normal_item.get("heating_zones") != Some(&expected_normal)
        {
            return Err(ClimateError::Validation("Mode changed".into()));
        }

        if let (Some(trim_id), Some(trim_name), Some(trim_temp)) = (
            self.zont.legacy_trim_mode_id,
            self.zont.legacy_trim_mode_name.as_deref(),
            self.zont.legacy_trim_temp_c,
        ) {
            let item = find_id(modes, trim_id)?;
            let setting = 2730 + (trim_temp * 10.0).round_ties_even() as i64;
            let expected = json!([{
                "heating_circuit": self.zont.air_circuit_id,
                "temperature_setting": setting,
                "adjusting_sensor": Value::Null,
                "pza": Value::Null,
            }]);
            if item.get("name").and_then(|v| v.as_str()) != Some(trim_name)
                || item.get("heating_zones") != Some(&expected)
            {
                return Err(ClimateError::Validation("Mode changed".into()));
            }
        }

        if self.zont.require_schedule_match {
            let plan = find_id(timetables, self.zont.schedule_timetable_id)?
                .get("temp24")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ClimateError::Validation("Schedule changed".into()))?;
            let expected_plan: Vec<i64> = self
                .site
                .schedule
                .hourly_target_c
                .iter()
                .map(|&t| 2730 + (t * 10.0).round_ties_even() as i64)
                .collect();
            let actual_plan: Option<Vec<i64>> = plan.iter().map(|v| v.as_i64()).collect();
            if actual_plan.as_deref() != Some(expected_plan.as_slice()) {
                return Err(ClimateError::Validation("Schedule changed".into()));
            }
        }

        let boiler = find_id(circuits, self.zont.boiler_circuit_id)?;
        if let Some(pinned) = pinned_layout {
            if self.direct && !crate::native::hardware_matches(d, pinned, self.zont) {
                return Err(ClimateError::Validation(
                    "Unconfirmed device mode table".into(),
                ));
            }
            let parsed = crate::native::parse_layout(&cfg, self.zont)?;
            if parsed.as_ref() != Some(pinned) {
                return Err(ClimateError::Validation("Changed heat source".into()));
            }
        }
        let boiler_devs: Option<Vec<i64>> = boiler
            .get("control_devices")
            .and_then(|v| v.as_array())
            .and_then(|a| a.iter().map(|v| v.as_i64()).collect());
        if zone.get("pza").and_then(|v| v.as_i64()) != Some(self.zont.pza_curve_id)
            || zone.get("heat_request").and_then(|v| v.as_i64()) != Some(2730)
            || boiler.get("pza").and_then(|v| v.as_i64()) != Some(self.zont.pza_curve_id)
            || boiler_devs.as_deref() != Some(&[self.zont.adapter_id])
            || boiler.get("water_max_temperature").and_then(|v| v.as_f64())
                != Some(self.zont.boiler_max_temp_c)
        {
            return Err(ClimateError::Validation("Changed heat source".into()));
        }

        self.configuration = Some(cfg);

        // Read recent telemetry against live clock to verify sensor, boiler status, alignment, and DHW priority.
        let t_live = self.api.now_secs();
        let rec_resp = self.call(
            &format!("{API_BASE}load_data"),
            Some(&json!({
                "requests": [{
                    "device_id": self.ident(),
                    "data_types": ["z3k_radio_sensor", "z3k_boiler_adapter", "z3k_heating_circuit"],
                    "mintime": t_live - 1800,
                    "maxtime": t_live,
                }]
            })),
        )?;
        let rec = rec_resp
            .get("responses")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .ok_or_else(|| ClimateError::Validation("Missing telemetry".into()))?;
        if rec.get("ok").and_then(|v| v.as_bool()) != Some(true)
            || rec.get("device_id").and_then(|v| v.as_i64()) != Some(self.ident())
        {
            return Err(ClimateError::Validation("Missing telemetry".into()));
        }

        let mut arrs = Vec::new();
        collect_arrays(rec, "", &mut arrs);
        let map: HashMap<String, &[Value]> = arrs.into_iter().collect();

        let last_entry = |path: &str, limit: i64| -> Result<(i64, Value)> {
            let rows = map
                .get(path)
                .ok_or_else(|| ClimateError::Validation(format!("Missing {path}")))?;
            let unpacked = unpack_rows(rows)?;
            let (ts, vals) = unpacked
                .last()
                .ok_or_else(|| ClimateError::Validation(format!("Empty {path}")))?;
            if !(-10..limit).contains(&(t_live - ts)) {
                return Err(ClimateError::TransientHttp("Stale device".into()));
            }
            let val = vals
                .first()
                .cloned()
                .ok_or_else(|| ClimateError::Validation(format!("Missing value {path}")))?;
            Ok((*ts, val))
        };

        let adapter_id = self.zont.adapter_id;
        let air_id = self.zont.air_circuit_id;
        let radio_id = self.zont.room_sensor_id;

        let (flags_at, flags_v) = last_entry(&format!("z3k_boiler_adapter/{adapter_id}/s"), 180)?;
        let flags = flags_v
            .as_array()
            .ok_or_else(|| ClimateError::Validation("Boiler or sensor not ready".into()))?;
        let has_flag = |f: &str| flags.iter().any(|x| x.as_str() == Some(f));

        let (demand_at, demand_v) =
            last_entry(&format!("z3k_heating_circuit/{air_id}/status"), 180)?;
        let (water_at, water_v) = last_entry(&format!("z3k_boiler_adapter/{adapter_id}/bt"), 180)?;
        self.demand = match demand_v.as_i64() {
            Some(0) => false,
            Some(1) => true,
            _ => {
                return Err(ClimateError::Validation(
                    "Invalid heating circuit demand".into(),
                ));
            }
        };
        self.demand_at = demand_at;
        self.water = water_v
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| ClimateError::Validation("Invalid water temp".into()))?;
        self.flame = has_flag("fl");
        self.ch = has_flag("ch");
        self.dhw = has_flag("dhw");
        self.fault = has_flag("f");
        self.water_at = water_at;

        if self.direct {
            let (bus_at, bus_v) =
                last_entry(&format!("z3k_boiler_adapter/{adapter_id}/cs"), 180)?;
            self.bus = bus_v
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| ClimateError::Validation("Invalid bus setpoint".into()))?;
            self.bus_at = bus_at;
            if !(self.bus_at == self.water_at && self.water_at == flags_at) {
                return Err(ClimateError::TransientHttp(
                    "Unaligned OpenTherm measurements".into(),
                ));
            }
        }

        let (_, target_sensor_v) = last_entry(
            &format!("z3k_heating_circuit/{air_id}/target_sensor_id"),
            180,
        )?;
        if has_flag("f") || target_sensor_v.as_i64() != Some(radio_id) {
            return Err(ClimateError::Validation("Boiler or sensor not ready".into()));
        }

        let (_, rflags) = last_entry(&format!("z3k_radio_sensor/{radio_id}/flags"), 900)?;
        let (_, rdbm) = last_entry(&format!("z3k_radio_sensor/{radio_id}/dbm"), 900)?;
        let dbm = rdbm
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| ClimateError::Validation("Check room radio sensor position".into()))?;
        if rflags.as_i64() != Some(0) || !(self.zont.radio_dbm_min < dbm && dbm < 0.0) {
            return Err(ClimateError::Validation(
                "Check room radio sensor position".into(),
            ));
        }

        let (room_at, temp_v) =
            last_entry(&format!("z3k_radio_sensor/{radio_id}/temperature"), 900)?;
        self.room_at = Some(room_at);
        let reading = temp_v
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| ClimateError::Validation("Invalid room temp".into()))?;
        if has_flag("dhw") {
            return Err(ClimateError::HotWaterDemand);
        }
        Ok(reading)
    }
}
