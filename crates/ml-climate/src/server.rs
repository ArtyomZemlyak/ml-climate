//! Loopback-only HTTP/1.1 portal & API server using pure stdlib `TcpListener`
//! (16 workers, 32-slot accept queue, 8s deadline, mandatory `Connection: close`, strict CSRF & CSP).
//! Preserves 100% drop-in API compatibility with `/api/status`, `/api/accuracy`, `/api/automation`,
//! `/api/schedule`, `/10min.csv`, `/replay.js`, `/`, and `/schedule.html`.
use crate::observer::{chart_decisions, chart_forecasts, stale_frame};
use backend_sim::default_sim_actor;
use backend_zont::config::ZontConfig;
use backend_zont::native::{submit_request, NativeState};
use backend_zont::supervisor::{
    automation_status_with_assets, can_enable_with_assets, read_schedule,
};
use climate_core::config::{
    read_json_opt, save_json_atomic, serialize_json_finite, unix_now, validate_profile,
    ClimateError, ControllerLock, ControllerLockError, Result, SiteConfig, HISTORY_GAP_WARNING,
};
use climate_core::controls::HeatControls;
use climate_core::models::direct_actor::{is_valid_v2_model, ActorModel};
use climate_core::models::inertia::read_nlms_snapshot;
use climate_core::models::online_rl::{
    is_valid_v3_model, load_retrain_history, OnlinePlantRls,
};
use climate_core::weather::weather_archive_stats;
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

pub const CSP_HEADER: &str = "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'";

const HTTP_WORKERS: usize = 16;
const HTTP_QUEUE_CAP: usize = 32;
const CONN_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_HEADER_BYTES: usize = 8 * 1024;
const MAX_HEADERS: usize = 64;
const MAX_BODY_BYTES: usize = 512;
const READ_CACHE_BUCKET_SECS: i64 = 30;

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileSig {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

fn file_sig(path: &Path) -> Option<FileSig> {
    let meta = fs::metadata(path).ok()?;
    Some(FileSig {
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

type DecisionsCacheKey = (i64, [Option<FileSig>; 4]);
type AccuracySeriesCacheKey = (i64, Option<FileSig>);

/// Lightweight in-memory JSON byte cache for heavy read-only portal endpoints.
/// Invalidated automatically by file length/mtime changes (including SQLite WAL) and 30s time buckets.
#[derive(Default)]
pub struct ApiReadCache {
    decisions: Option<(DecisionsCacheKey, Arc<Vec<u8>>)>,
    accuracy_series: Option<(AccuracySeriesCacheKey, Arc<Vec<u8>>)>,
}

pub struct AppContext {
    pub site: SiteConfig,
    pub state_root: PathBuf,
    pub live_folder: Option<PathBuf>,
    pub assets_dir: PathBuf,
    pub models_dir: Option<PathBuf>,
    pub supervised: bool,
    pub read_only: bool,
    pub bind_host: String,
    pub port: u16,
    pub latest_state: RwLock<Value>,
    pub controller_lock: ControllerLock,
    pub state_write_lock: Mutex<()>,
    pub api_cache: Mutex<ApiReadCache>,
    pub regulator_wakeup: Option<Arc<(Mutex<bool>, Condvar)>>,
}

impl AppContext {
    pub fn wake_regulator(&self) {
        if let Some(pair) = &self.regulator_wakeup {
            let (lock, cvar) = &**pair;
            let mut flag = lock.lock().unwrap_or_else(|p| p.into_inner());
            *flag = true;
            cvar.notify_all();
        }
    }
    pub fn schedule(&self) -> [f64; 24] {
        read_schedule(&self.state_root, &self.site)
    }

    pub fn require_schedule_match(&self) -> bool {
        if self.site.backend.kind != "zont" {
            return true;
        }
        self.site
            .backend
            .zont
            .as_ref()
            .and_then(|z| z.get("require_schedule_match"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
    }

    pub fn current_status(&self, now: i64) -> Value {
        let mut cur = self
            .latest_state
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(checked) = cur.get("checked").and_then(|v| v.as_i64())
            && checked < now - 660
        {
            cur = stale_frame(&cur, "Опрос устарел. Расчёт приостановлен.");
        }
        if let Some(obj) = cur.as_object_mut() {
            obj.insert("site_name".into(), json!(self.site.site_name));
            obj.insert(
                "timezone_offset_hours".into(),
                json!(self.site.timezone_offset_hours),
            );
            obj.insert("supervised".into(), json!(self.supervised));
            obj.insert("read_only".into(), json!(self.read_only));
            obj.insert("backend".into(), json!(self.site.backend.kind));
            obj.insert("schedule".into(), json!(self.schedule()));
            if self.supervised {
                obj.insert(
                    "automation".into(),
                    automation_status_with_assets(
                        &self.state_root,
                        &self.site,
                        Some(&self.assets_dir),
                        now,
                    ),
                );
            }
        }
        cur
    }
}

/// Validate strict loopback `Host`, `Origin`, and `Sec-Fetch-Site` headers.
pub fn request_allowed(
    host: Option<&str>,
    origin: Option<&str>,
    sec_fetch_site: Option<&str>,
    bind_host: &str,
    port: u16,
    is_post: bool,
) -> bool {
    let expected_host = format!("{bind_host}:{port}");
    let expected_origin = format!("http://{expected_host}");
    let host_ok = host == Some(expected_host.as_str());
    let origin_ok = origin == Some(expected_origin.as_str()) || (origin.is_none() && !is_post);
    let sfs_ok = !is_post || !matches!(sec_fetch_site, Some("cross-site") | Some("same-site"));
    host_ok && origin_ok && sfs_ok
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn respond_bytes(stream: &mut TcpStream, body: &[u8], content_type: &str, code: u16) {
    let reason = status_reason(code);
    let header = format!(
        "HTTP/1.1 {code} {reason}\r\n\
         Connection: close\r\n\
         Content-Type: {content_type}; charset=utf-8\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\n\
         Content-Security-Policy: {CSP_HEADER}\r\n\
         Content-Length: {}\r\n\
         \r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
}

fn respond_json(stream: &mut TcpStream, val: &Value, code: u16) {
    match serialize_json_finite(val) {
        Ok(body) => respond_bytes(stream, &body, "application/json", code),
        Err(e) => {
            eprintln!("HTTP JSON serialization error: {e}");
            respond_bytes(stream, b"{}", "application/json", 500);
        }
    }
}

fn load_active_actor_fast(models_dir: Option<&Path>) -> ActorModel {
    if let Some(mdir) = models_dir {
        let heat_dir = mdir.join("heat");
        let base = if heat_dir.is_dir() { &heat_dir } else { mdir };
        if let Ok(Some(m)) = read_json_opt::<ActorModel>(&base.join("supply-v3.json"))
            && is_valid_v3_model(&m)
        {
            return m;
        }
        if let Ok(Some(m)) = read_json_opt::<ActorModel>(&base.join("supply-v2.json"))
            && is_valid_v2_model(&m)
        {
            return m;
        }
    }
    default_sim_actor()
}

fn build_learning_payload(ctx: &AppContext, now: i64) -> Value {
    let actor = load_active_actor_fast(ctx.models_dir.as_deref());
    let (rls_summary, rls_history, nlms, weather_archive) = if let Some(folder) = &ctx.live_folder {
        let rls = OnlinePlantRls::load_or_default(folder);
        let summary = rls.summary(actor.version);
        let hist: Vec<_> = rls.history.into_iter().collect();
        let nlms = read_nlms_snapshot(folder);
        let w_stats = weather_archive_stats(folder, now, 30);
        (Some(summary), hist, nlms, Some(w_stats))
    } else {
        (None, Vec::new(), None, None)
    };
    let mut retrain_history = Vec::new();
    if let Some(mdir) = ctx.models_dir.as_deref() {
        retrain_history.extend(load_retrain_history(mdir));
    }
    if let Some(fdir) = ctx.live_folder.as_deref() {
        retrain_history.extend(load_retrain_history(fdir));
    }
    retrain_history.sort_by_key(|e| (e.at, e.train_steps, e.promote_requested));
    retrain_history.dedup_by_key(|e| (e.at, e.train_steps, e.promote_requested));
    if retrain_history.len() > 12 {
        let drop_n = retrain_history.len() - 12;
        retrain_history.drain(0..drop_n);
    }

    json!({
        "at": now,
        "timezone_offset_hours": ctx.site.timezone_offset_hours,
        "online_rl": rls_summary,
        "rls_history": rls_history,
        "nlms": nlms,
        "weather_archive": weather_archive,
        "retrain_history": retrain_history,
        "active_policy": {
            "version": actor.version,
            "features": actor.features,
            "weights": actor.weights,
            "coef": actor.coef,
        }
    })
}

fn serve_file(stream: &mut TcpStream, path: &Path, kind: &str) {
    match fs::read(path) {
        Ok(bytes) => respond_bytes(stream, &bytes, kind, 200),
        Err(_) => respond_json(stream, &json!({}), 404),
    }
}

fn save_native_req(
    ctx: &AppContext,
    body: &Value,
    now: i64,
) -> std::result::Result<Option<&'static str>, (u16, &'static str)> {
    if ctx.read_only {
        return Err((409, "readonly"));
    }
    let _guard = ctx.controller_lock.try_lock().map_err(|e| match e {
        ControllerLockError::Busy => (409, "busy"),
        ControllerLockError::Io(_) => (503, "storage"),
    })?;
    let mut current = NativeState::read(&ctx.state_root).map_err(|_| (503, "storage"))?;
    let a = automation_status_with_assets(&ctx.state_root, &ctx.site, Some(&ctx.assets_dir), now);
    let st = ctx
        .latest_state
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .clone();

    let checked = st.get("checked").and_then(|v| v.as_i64()).unwrap_or(0);
    let is_live = st.get("mode").and_then(|v| v.as_str()) == Some("live");
    let not_stale = !st.get("stale").and_then(|v| v.as_bool()).unwrap_or(false);
    let warning = st.get("warning").and_then(|v| v.as_str());
    let healthy = a.get("healthy").and_then(|v| v.as_bool()).unwrap_or(false);
    let no_until = a.get("until").is_none_or(|v| v.is_null());
    let a_enabled = a.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false);
    let band_eq = a.get("device_band").is_some_and(|v| !v.is_null())
        && a.get("device_band") == a.get("expected_band");

    let mut ready = healthy
        && no_until
        && is_live
        && warning.is_none()
        && not_stale
        && (0..660).contains(&(now - checked));
    let action = body.get("action").and_then(|v| v.as_str());
    if action == Some("arm") {
        ready = warning == Some(HISTORY_GAP_WARNING)
            && is_live
            && not_stale
            && (0..420).contains(&(now - checked))
            && no_until
            && a_enabled
            && can_enable_with_assets(&ctx.state_root, &ctx.site, Some(&ctx.assets_dir), now)
            && band_eq
            && (!ctx.require_schedule_match() || ctx.schedule() == ctx.site.schedule.hourly_target_c);
    } else if action == Some("start") {
        let recovery_ok = warning == Some(HISTORY_GAP_WARNING)
            && st.get("recovery").map(|v| !v.is_null()).unwrap_or(false)
            && healthy
            && no_until
            && is_live
            && not_stale
            && (0..660).contains(&(now - checked));
        ready = (ready || recovery_ok)
            && can_enable_with_assets(&ctx.state_root, &ctx.site, Some(&ctx.assets_dir), now)
            && a_enabled
            && band_eq;
    }

    let reason =
        submit_request(&mut current, body, ready, now).map_err(|_| (400, "bad_request"))?;
    if reason.is_none() {
        save_json_atomic(&ctx.state_root.join("native.json"), &current)
            .map_err(|_| (503, "storage"))?;
    }
    Ok(reason)
}

fn save_controls_req(
    ctx: &AppContext,
    body: &Value,
    now: i64,
) -> std::result::Result<Option<&'static str>, (u16, &'static str)> {
    if ctx.read_only {
        return Err((409, "readonly"));
    }
    let mut options = HeatControls::validate_json(body).map_err(|_| (400, "bad_request"))?;
    let _guard = ctx.controller_lock.try_lock().map_err(|e| match e {
        ControllerLockError::Busy => (409, "busy"),
        ControllerLockError::Io(_) => (503, "storage"),
    })?;
    let old = HeatControls::load(&ctx.state_root).map_err(|_| (503, "storage"))?;
    if options.revision != old.revision {
        return Ok(Some("changed"));
    }
    if old == options {
        return Ok(None);
    }
    let permissive = (options.heat && (!old.heat || options.band < old.band))
        || (options.pause && (!old.pause || options.band < old.band));
    if permissive {
        let a =
            automation_status_with_assets(&ctx.state_root, &ctx.site, Some(&ctx.assets_dir), now);
        let st = ctx
            .latest_state
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let warning = st.get("warning").and_then(|v| v.as_str());
        let gap_recovery = warning == Some(HISTORY_GAP_WARNING)
            && st.get("recovery").map(|v| !v.is_null()).unwrap_or(false);
        let checked = st.get("checked").and_then(|v| v.as_i64()).unwrap_or(0);
        let band_checked = a
            .get("band_checked")
            .and_then(backend_zont::supervisor::val_i64_lenient)
            .unwrap_or(0);
        let band_eq = a.get("device_band").is_some_and(|v| !v.is_null())
            && a.get("device_band") == a.get("expected_band");
        if !can_enable_with_assets(&ctx.state_root, &ctx.site, Some(&ctx.assets_dir), now)
            || st.get("mode").and_then(|v| v.as_str()) != Some("live")
            || st.get("stale").and_then(|v| v.as_bool()).unwrap_or(false)
            || (warning.is_some() && !gap_recovery)
            || !(0..660).contains(&(now - checked))
            || !band_eq
            || !(0..750).contains(&(now - band_checked))
        {
            return Ok(Some("unavailable"));
        }
    }
    options.revision += 1;
    save_json_atomic(&ctx.state_root.join("control-options.json"), &options)
        .map_err(|_| (503, "storage"))?;
    Ok(None)
}

fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            matches!(
                b,
                b'!' | b'#'
                    | b'$'
                    | b'%'
                    | b'&'
                    | b'\''
                    | b'*'
                    | b'+'
                    | b'-'
                    | b'.'
                    | b'^'
                    | b'_'
                    | b'`'
                    | b'|'
                    | b'~'
                    | b'0'..=b'9'
                    | b'A'..=b'Z'
                    | b'a'..=b'z'
            )
        })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn read_with_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
) -> std::io::Result<usize> {
    loop {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "HTTP read deadline exceeded",
            ));
        };
        if rem.is_zero() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "HTTP read deadline exceeded",
            ));
        }
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(buf) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

pub fn handle_connection(ctx: &AppContext, mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(CONN_TIMEOUT));
    let _ = stream.set_write_timeout(Some(CONN_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let deadline = Instant::now() + CONN_TIMEOUT;

    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let header_pos = loop {
        if let Some(pos) = find_header_end(&raw) {
            if pos + 4 > MAX_HEADER_BYTES {
                respond_json(&mut stream, &json!({}), 431);
                return;
            }
            break pos;
        }
        if raw.len() >= MAX_HEADER_BYTES {
            respond_json(&mut stream, &json!({}), 431);
            return;
        }
        let n = match read_with_deadline(&mut stream, &mut chunk, deadline) {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        raw.extend_from_slice(&chunk[..n]);
    };

    let Ok(header_text) = std::str::from_utf8(&raw[..header_pos]) else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };
    let body_prefix = &raw[header_pos + 4..];

    let mut lines = header_text.split("\r\n");
    let Some(req_line) = lines.next() else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };
    let mut parts = req_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        respond_json(&mut stream, &json!({}), 400);
        return;
    }

    let is_get = method == "GET";
    let is_post = method == "POST";
    if !is_get && !is_post {
        respond_json(&mut stream, &json!({}), 405);
        return;
    }

    let mut header_count = 0usize;
    let mut host: Option<&str> = None;
    let mut origin: Option<&str> = None;
    let mut sec_fetch_site: Option<&str> = None;
    let mut content_length: Option<&str> = None;
    let mut content_type: Option<&str> = None;
    let mut dup_security_header = false;
    let mut bad_framing_header = false;

    for line in lines {
        header_count += 1;
        if header_count > MAX_HEADERS {
            respond_json(&mut stream, &json!({}), 431);
            return;
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            respond_json(&mut stream, &json!({}), 400);
            return;
        }
        let Some((name, val_raw)) = line.split_once(':') else {
            respond_json(&mut stream, &json!({}), 400);
            return;
        };
        if !is_valid_header_name(name) {
            respond_json(&mut stream, &json!({}), 400);
            return;
        }
        let val = val_raw.trim();
        if name.eq_ignore_ascii_case("host") {
            if host.is_some() {
                dup_security_header = true;
            }
            host = Some(val);
        } else if name.eq_ignore_ascii_case("origin") {
            if origin.is_some() {
                dup_security_header = true;
            }
            origin = Some(val);
        } else if name.eq_ignore_ascii_case("sec-fetch-site") {
            if sec_fetch_site.is_some() {
                dup_security_header = true;
            }
            sec_fetch_site = Some(val);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            bad_framing_header = true;
        } else if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                bad_framing_header = true;
            }
            content_length = Some(val);
        } else if name.eq_ignore_ascii_case("content-type") {
            if content_type.is_some() {
                bad_framing_header = true;
            }
            content_type = Some(val);
        }
    }

    if dup_security_header
        || !request_allowed(host, origin, sec_fetch_site, &ctx.bind_host, ctx.port, is_post)
    {
        respond_json(&mut stream, &json!({}), 403);
        return;
    }
    if bad_framing_header {
        respond_json(&mut stream, &json!({}), 400);
        return;
    }

    let now = unix_now();

    if is_get {
        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p, q),
            None => (target, ""),
        };
        match path {
            "/api/status" => {
                respond_json(&mut stream, &ctx.current_status(now), 200);
            }
            "/api/learning" => {
                respond_json(&mut stream, &build_learning_payload(ctx, now), 200);
            }
            "/api/decisions" => {
                let Some(folder) = &ctx.live_folder else {
                    respond_json(
                        &mut stream,
                        &json!({ "at": now, "slots": [], "summary": { "rl_heat_min": 0, "applied_heat_min": 0, "applied_pause_min": 0, "boiler_on_min": 0, "slots_with_rl": 0 } }),
                        200,
                    );
                    return;
                };
                let cache_key: DecisionsCacheKey = (
                    now.div_euclid(READ_CACHE_BUCKET_SECS),
                    [
                        file_sig(&folder.join("predictions.jsonl")),
                        file_sig(&folder.join("points.sqlite")),
                        file_sig(&folder.join("points.sqlite-wal")),
                        file_sig(&ctx.state_root.join("native.json")),
                    ],
                );
                let cached = ctx
                    .api_cache
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .decisions
                    .as_ref()
                    .filter(|(k, _)| *k == cache_key)
                    .map(|(_, bytes)| Arc::clone(bytes));
                if let Some(bytes) = cached {
                    respond_bytes(&mut stream, &bytes, "application/json", 200);
                    return;
                }
                let zont = if ctx.site.backend.kind == "zont" {
                    ZontConfig::from_site_config(&ctx.site).ok()
                } else {
                    None
                };
                match chart_decisions(folder, now, zont.as_ref(), &ctx.state_root) {
                    Ok(val) => match serialize_json_finite(&val) {
                        Ok(body) => {
                            let bytes = Arc::new(body);
                            ctx.api_cache
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .decisions = Some((cache_key, Arc::clone(&bytes)));
                            respond_bytes(&mut stream, &bytes, "application/json", 200);
                        }
                        Err(e) => {
                            eprintln!("HTTP JSON serialization error: {e}");
                            respond_bytes(&mut stream, b"{}", "application/json", 500);
                        }
                    },
                    Err(_) => respond_json(&mut stream, &json!({}), 503),
                }
            }
            "/api/accuracy" => {
                if query == "series=1" {
                    let Some(folder) = &ctx.live_folder else {
                        respond_json(&mut stream, &json!({ "series": [] }), 200);
                        return;
                    };
                    let cache_key: AccuracySeriesCacheKey = (
                        now.div_euclid(READ_CACHE_BUCKET_SECS),
                        file_sig(&folder.join("predictions.jsonl")),
                    );
                    let cached = ctx
                        .api_cache
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .accuracy_series
                        .as_ref()
                        .filter(|(k, _)| *k == cache_key)
                        .map(|(_, bytes)| Arc::clone(bytes));
                    if let Some(bytes) = cached {
                        respond_bytes(&mut stream, &bytes, "application/json", 200);
                        return;
                    }
                    match chart_forecasts(folder, now) {
                        Ok(series) => match serialize_json_finite(&json!({ "series": series })) {
                            Ok(body) => {
                                let bytes = Arc::new(body);
                                ctx.api_cache
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .accuracy_series = Some((cache_key, Arc::clone(&bytes)));
                                respond_bytes(&mut stream, &bytes, "application/json", 200);
                            }
                            Err(e) => {
                                eprintln!("HTTP JSON serialization error: {e}");
                                respond_bytes(&mut stream, b"{}", "application/json", 500);
                            }
                        },
                        Err(_) => respond_json(&mut stream, &json!({}), 503),
                    }
                } else {
                    let val: Value = ctx
                        .live_folder
                        .as_ref()
                        .and_then(|f| read_json_opt(&f.join("accuracy.json")).ok().flatten())
                        .unwrap_or_else(|| json!({}));
                    respond_json(&mut stream, &val, 200);
                }
            }
            "/schedule.html" => {
                let candidate_a = ctx.assets_dir.join("schedule.html");
                let candidate_b = ctx
                    .models_dir
                    .as_ref()
                    .map(|m| m.join("edge/schedule.html"));
                let page_res = fs::read_to_string(&candidate_a).or_else(|_| match candidate_b {
                    Some(p) => fs::read_to_string(p),
                    None => Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "schedule.html not found",
                    )),
                });
                match page_res {
                    Ok(page) => {
                        let sched_json = serde_json::to_string(&ctx.schedule())
                            .unwrap_or_else(|_| "[]".into());
                        let rendered = if page.contains("let profile = night();") {
                            page.replace(
                                "let profile = night();",
                                &format!("let profile = {sched_json};"),
                            )
                        } else {
                            page.replace(
                                "let profile=flat(),",
                                &format!("let profile={sched_json},"),
                            )
                        };
                        respond_bytes(&mut stream, rendered.as_bytes(), "text/html", 200);
                    }
                    Err(_) => respond_json(&mut stream, &json!({}), 404),
                }
            }
            "/" => {
                let primary = if ctx.supervised {
                    ctx.assets_dir.join("portal.html")
                } else {
                    let dash = ctx.assets_dir.join("dashboard.html");
                    if dash.is_file() {
                        dash
                    } else {
                        ctx.assets_dir.join("portal.html")
                    }
                };
                serve_file(&mut stream, &primary, "text/html");
            }
            "/replay.js" => {
                serve_file(&mut stream, &ctx.assets_dir.join("replay.js"), "text/javascript");
            }
            "/10min.csv" | "/history-10min.csv" => {
                if let Some(folder) = &ctx.live_folder {
                    serve_file(&mut stream, &folder.join(&path[1..]), "text/csv");
                } else {
                    respond_json(&mut stream, &json!({}), 404);
                }
            }
            _ => respond_json(&mut stream, &json!({}), 404),
        }
        return;
    }

    if target != "/api/automation" && target != "/api/schedule" {
        respond_json(&mut stream, &json!({}), 403);
        return;
    }
    let ct_primary = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let Some(cl_str) = content_length else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };
    if cl_str.is_empty() || !cl_str.bytes().all(|b| b.is_ascii_digit()) {
        respond_json(&mut stream, &json!({}), 400);
        return;
    }
    let Ok(content_len) = cl_str.parse::<usize>() else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };
    if ct_primary != "application/json" || !(1..=MAX_BODY_BYTES).contains(&content_len) {
        respond_json(&mut stream, &json!({}), 400);
        return;
    }

    let mut body_buf = Vec::with_capacity(content_len);
    let take_prefix = body_prefix.len().min(content_len);
    body_buf.extend_from_slice(&body_prefix[..take_prefix]);
    while body_buf.len() < content_len {
        let need = content_len - body_buf.len();
        let mut tmp = [0u8; MAX_BODY_BYTES];
        let n = match read_with_deadline(&mut stream, &mut tmp[..need], deadline) {
            Ok(0) => {
                respond_json(&mut stream, &json!({}), 400);
                return;
            }
            Err(_) => return,
            Ok(n) => n,
        };
        body_buf.extend_from_slice(&tmp[..n]);
    }

    let Ok(body) = serde_json::from_slice::<Value>(&body_buf) else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };

    if target == "/api/automation" {
        if !ctx.supervised {
            respond_json(&mut stream, &json!({}), 403);
            return;
        }
        let Some(obj) = body.as_object() else {
            respond_json(&mut stream, &json!({}), 400);
            return;
        };
        if obj.len() == 1 && (obj.contains_key("native") || obj.contains_key("settings")) {
            let res = if let Some(n) = obj.get("native") {
                save_native_req(ctx, n, now)
            } else {
                save_controls_req(ctx, &obj["settings"], now)
            };
            match res {
                Ok(None) => {
                    ctx.wake_regulator();
                    respond_json(
                        &mut stream,
                        &automation_status_with_assets(
                            &ctx.state_root,
                            &ctx.site,
                            Some(&ctx.assets_dir),
                            now,
                        ),
                        200,
                    )
                }
                Ok(Some(reason)) => respond_json(&mut stream, &json!({ "error": reason }), 409),
                Err((400, _)) => respond_json(&mut stream, &json!({}), 400),
                Err((code, err)) => respond_json(&mut stream, &json!({ "error": err }), code),
            }
            return;
        }
        if obj.len() != 1 || !obj.contains_key("enabled") {
            respond_json(&mut stream, &json!({}), 400);
            return;
        }
        let Some(enabled) = obj["enabled"].as_bool() else {
            respond_json(&mut stream, &json!({}), 400);
            return;
        };
        if ctx.read_only {
            respond_json(&mut stream, &json!({ "error": "readonly" }), 409);
            return;
        }
        if enabled
            && ((ctx.require_schedule_match() && ctx.schedule() != ctx.site.schedule.hourly_target_c)
                || !can_enable_with_assets(
                    &ctx.state_root,
                    &ctx.site,
                    Some(&ctx.assets_dir),
                    now,
                ))
        {
            respond_json(&mut stream, &json!({}), 409);
            return;
        }
        let write_res = {
            let _wguard = ctx
                .state_write_lock
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            save_json_atomic(&ctx.state_root.join("automation.json"), &enabled)
        };
        if write_res.is_err() {
            respond_json(&mut stream, &json!({ "error": "storage" }), 503);
            return;
        }
        ctx.wake_regulator();
        respond_json(
            &mut stream,
            &automation_status_with_assets(
                &ctx.state_root,
                &ctx.site,
                Some(&ctx.assets_dir),
                now,
            ),
            200,
        );
        return;
    }

    // POST /api/schedule
    let Ok(values) = serde_json::from_value::<Vec<f64>>(body) else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };
    let Ok(prof) = validate_profile(&values) else {
        respond_json(&mut stream, &json!({}), 400);
        return;
    };
    if ctx.read_only
        || (ctx.supervised
            && ctx.require_schedule_match()
            && prof != ctx.site.schedule.hourly_target_c)
    {
        respond_json(&mut stream, &json!({}), 409);
        return;
    }
    let write_res = {
        let _wguard = ctx
            .state_write_lock
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        save_json_atomic(&ctx.state_root.join("schedule.json"), &prof)
    };
    if write_res.is_err() {
        respond_json(&mut stream, &json!({}), 503);
        return;
    }
    ctx.wake_regulator();
    respond_json(&mut stream, &json!({ "schedule": ctx.schedule() }), 200);
}

/// Bind the loopback HTTP/1.1 listener before spawning background worker threads.
pub fn bind_listener(ctx: &AppContext) -> Result<TcpListener> {
    let addr = format!("{}:{}", ctx.bind_host, ctx.port);
    TcpListener::bind(&addr).map_err(|e| ClimateError::Http(format!("Failed to bind {addr}: {e}")))
}

/// Run the loopback HTTP/1.1 server on an already-bound listener (16 bounded worker threads,
/// 32-slot accept queue, 8-second deadlines, mandatory `Connection: close`).
pub fn run_server_on_listener(ctx: Arc<AppContext>, listener: TcpListener) -> Result<()> {
    let addr = format!("{}:{}", ctx.bind_host, ctx.port);
    println!(
        "http://{addr}/  ml-climate portal ready (backend={}, read_only={})",
        ctx.site.backend.kind, ctx.read_only
    );

    let (tx, rx) = mpsc::sync_channel::<TcpStream>(HTTP_QUEUE_CAP);
    let rx = Arc::new(Mutex::new(rx));

    for _ in 0..HTTP_WORKERS {
        let rx_w = Arc::clone(&rx);
        let ctx_w = Arc::clone(&ctx);
        std::thread::spawn(move || loop {
            let sock = {
                let guard = rx_w.lock().unwrap_or_else(|p| p.into_inner());
                guard.recv()
            };
            match sock {
                Ok(stream) => handle_connection(&ctx_w, stream),
                Err(_) => break,
            }
        });
    }

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let _ = tx.try_send(stream);
            }
            Err(e) => {
                eprintln!("HTTP accept error: {e}");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    Ok(())
}

/// Bind and run the loopback HTTP/1.1 server.
pub fn run_server(ctx: Arc<AppContext>) -> Result<()> {
    let listener = bind_listener(&ctx)?;
    run_server_on_listener(ctx, listener)
}
