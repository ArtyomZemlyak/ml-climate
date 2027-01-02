//! Clean direct-water ZONT supervisor (`supervisor_tick`, `restore_only`, adaptive 15s/60s
//! return cadence, `HotWaterDemand` 90s escalation, corrupt-config resilience, and optional
//! stranded legacy-trim safety cleanup with zero legacy pilot activation).
use crate::config::ZontConfig;
use crate::native::{self, NativeState};
use crate::transport::{DeviceSession, ZontTransport};
use climate_core::config::{
    read_json_opt, save_json_atomic, validate_profile, ClimateError, Result, SiteConfig, AIR_BANDS,
};
use climate_core::controls::HeatControls;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Duration;

const LEGACY_STEP_SECS: i64 = 600;

/// Resolve default air hysteresis band from `SiteConfig` (respecting legacy `room-band-02.enabled` marker if present).
pub fn default_air_band(site: &SiteConfig, assets_dir: Option<&Path>) -> f64 {
    if let Some(dir) = assets_dir
        && dir.join("room-band-02.enabled").is_file()
    {
        return 0.2;
    }
    site.safety.default_air_band_c
}

/// Resolve effective air hysteresis band. Fails closed if `native.json` is corrupt or `pin` is invalid.
pub fn effective_air_band(
    root: &Path,
    site: &SiteConfig,
    assets_dir: Option<&Path>,
) -> Result<f64> {
    let fallback = default_air_band(site, assets_dir);
    let water = NativeState::read(root)?;
    match water.pin {
        Some(pin) => {
            if AIR_BANDS.contains(&pin) {
                Ok(pin)
            } else {
                Err(ClimateError::Validation(format!(
                    "Invalid native band: {pin}"
                )))
            }
        }
        None => Ok(fallback),
    }
}

/// Adaptive regulator sleep cadence: 15s during active return, unconfirmed lease watch,
/// transient link retry, or imminent lease expiry; wakes cleanly at `until` when 16..59s away;
/// otherwise 60s start-to-start minus tick elapsed duration.
pub fn regulator_sleep_duration(state_root: &Path, elapsed: Duration, now: i64) -> Duration {
    if let Ok(s) = NativeState::read(state_root) {
        let fast = s.returning == Some(true)
            || s.until.is_some_and(|u| now >= u.saturating_sub(15))
            || (s.until.is_some() && (s.ack != Some(true) || !s.enabled))
            || s.pending.is_some()
            || s.lease_read_errs.unwrap_or(0) > 0;
        if fast {
            return Duration::from_secs(15);
        }
        if let Some(u) = s.until {
            let rem = u.saturating_sub(now);
            if (16..60).contains(&rem) {
                return Duration::from_secs(rem as u64).saturating_sub(elapsed).max(Duration::from_secs(1));
            }
        }
    }
    Duration::from_secs(60).saturating_sub(elapsed)
}

/// Parse a JSON integer or finite integer-like float epoch/counter into `i64`
/// (tolerates Python float JSON fields in migrated state directories).
pub fn val_i64_lenient(v: &Value) -> Option<i64> {
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    let f = v.as_f64()?;
    if f.is_finite() && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
        Some(f.floor() as i64)
    } else {
        None
    }
}

/// Read master automation enabled flag, supporting both bare `bool` and legacy `{"enabled": bool}`.
pub fn read_automation_enabled(root: &Path) -> bool {
    match read_json_opt::<Value>(&root.join("automation.json")) {
        Ok(Some(Value::Bool(b))) => b,
        Ok(Some(Value::Object(map))) => map
            .get("enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        _ => false,
    }
}

fn format_pilot_summary(p: &Value) -> Value {
    let empty = Vec::new();
    let steps = p
        .get("steps")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty);
    let trims = steps
        .iter()
        .filter(|r| r.get("action").and_then(|v| v.as_str()) == Some("trim"))
        .count();
    json!({
        "version": p.get("version").and_then(val_i64_lenient).unwrap_or(2),
        "start": p.get("start").cloned().unwrap_or(Value::Null),
        "end": p.get("end").cloned().unwrap_or(Value::Null),
        "stop": p.get("stop").cloned().unwrap_or(Value::Null),
        "choices": steps.len(),
        "evaluated": p.get("evaluated").and_then(val_i64_lenient).unwrap_or(0),
        "trims": trims,
        "learned": p.get("updates").and_then(val_i64_lenient).unwrap_or(0),
        "skipped": p.get("skipped").and_then(val_i64_lenient).unwrap_or(0),
        "last": steps.last().cloned().unwrap_or(Value::Null),
        "last_result": p.get("last_result").cloned().unwrap_or(Value::Null),
    })
}

/// Build the `automation` JSON object for `/api/status` (full portal compatibility).
/// Fails closed if `native.json` or `supervisor.json` is unreadable/corrupt or has an invalid `pin`.
pub fn automation_status_with_assets(
    root: &Path,
    site: &SiteConfig,
    assets_dir: Option<&Path>,
    now: i64,
) -> Value {
    let (sup, sup_err) = match read_json_opt::<Value>(&root.join("supervisor.json")) {
        Ok(Some(v)) if v.is_object() => (v, false),
        Ok(None) => (json!({}), false),
        Ok(Some(_)) | Err(_) => (json!({}), true),
    };
    let enabled = read_automation_enabled(root);
    let opts = HeatControls::load(root).ok();

    let fallback_band = default_air_band(site, assets_dir);
    let (native_json, native_alarm, expected_band, native_ok) = match NativeState::read(root) {
        Ok(water) => {
            let (band_val, band_ok) = match water.pin {
                Some(pin) if AIR_BANDS.contains(&pin) => (json!(pin), true),
                Some(_) => (Value::Null, false),
                None => (json!(fallback_band), true),
            };
            let alarm = water.alarm.unwrap_or(false) || !band_ok;
            let mut pub_j = water.public_json();
            if !band_ok
                && let Some(obj) = pub_j.as_object_mut()
            {
                obj.insert("alarm".into(), json!(true));
            }
            (pub_j, alarm, band_val, band_ok)
        }
        Err(_) => (
            json!({
                "alarm": true,
                "enabled": false,
                "prepared": false,
                "message": "Ошибка чтения native.json",
            }),
            true,
            Value::Null,
            false,
        ),
    };

    let heartbeat = sup.get("heartbeat").and_then(val_i64_lenient);
    let fault = sup.get("fault").and_then(|v| v.as_bool()).unwrap_or(false) || sup_err;
    let healthy = native_ok
        && heartbeat.is_some_and(|hb| (0..150).contains(&(now - hb)))
        && !fault
        && !native_alarm;

    let pilot = sup
        .get("pilot")
        .filter(|v| v.is_object())
        .map(format_pilot_summary);

    json!({
        "enabled": enabled,
        "heartbeat": heartbeat,
        "until": sup.get("until").cloned().unwrap_or(Value::Null),
        "native": native_json,
        "settings": opts,
        "device_band": sup.get("device_band").cloned().unwrap_or(Value::Null),
        "band_checked": sup.get("band_checked").cloned().unwrap_or(Value::Null),
        "expected_band": expected_band,
        "settings_seen": sup.get("settings_seen").cloned().unwrap_or(Value::Null),
        "pilot": pilot,
        "last": sup.get("last").cloned().unwrap_or(Value::Null),
        "reason": sup.get("reason").and_then(|v| v.as_str()).unwrap_or("Ожидание запуска"),
        "healthy": healthy,
    })
}

pub fn automation_status(root: &Path, site: &SiteConfig, now: i64) -> Value {
    automation_status_with_assets(root, site, None, now)
}

/// Check if automation can currently be enabled.
/// Honors an explicit `pilot` time window in `supervisor.json` if present (VPS drop-in),
/// or relies directly on supervisor health on clean standalone installations.
pub fn can_enable_with_assets(
    root: &Path,
    site: &SiteConfig,
    assets_dir: Option<&Path>,
    now: i64,
) -> bool {
    let x = automation_status_with_assets(root, site, assets_dir, now);
    let healthy = x.get("healthy").and_then(|v| v.as_bool()).unwrap_or(false);
    if !healthy {
        return false;
    }
    if let Some(p) = x.get("pilot").filter(|v| v.is_object()) {
        let stopped = p.get("stop").map(|v| !v.is_null()).unwrap_or(false);
        let start = p.get("start").and_then(val_i64_lenient).unwrap_or(i64::MAX);
        let end = p.get("end").and_then(val_i64_lenient).unwrap_or(0);
        let margin = if p.get("version").and_then(val_i64_lenient) == Some(2) {
            720
        } else {
            4500
        };
        return !stopped && start <= now && now < end - margin;
    }
    true
}

pub fn can_enable(root: &Path, site: &SiteConfig, now: i64) -> bool {
    can_enable_with_assets(root, site, None, now)
}

/// Read persisted 24-hour target schedule or fall back to `site.schedule.hourly_target_c`.
pub fn read_schedule(root: &Path, site: &SiteConfig) -> [f64; 24] {
    read_json_opt::<Vec<f64>>(&root.join("schedule.json"))
        .ok()
        .flatten()
        .and_then(|v| validate_profile(&v).ok())
        .unwrap_or(site.schedule.hourly_target_c)
}

fn finish_supervisor(
    sup_path: &Path,
    x: &mut Value,
    now: i64,
    reason: &str,
    fault: bool,
    update_heartbeat: bool,
) -> Result<Value> {
    if let Some(obj) = x.as_object_mut() {
        if update_heartbeat {
            obj.insert("heartbeat".into(), json!(now));
        } else {
            obj.insert("restore_heartbeat".into(), json!(now));
        }
        obj.insert("reason".into(), json!(reason));
        obj.insert("fault".into(), json!(fault));
    }
    save_json_atomic(sup_path, x)?;
    Ok(x.clone())
}

fn pilot_window_permits(x: &Value, now: i64) -> (bool, Option<i64>) {
    let Some(p) = x.get("pilot").filter(|v| v.is_object()) else {
        return (true, None);
    };
    let stopped = p.get("stop").map(|v| !v.is_null()).unwrap_or(false);
    let start = p.get("start").and_then(val_i64_lenient).unwrap_or(i64::MAX);
    let end = p.get("end").and_then(val_i64_lenient).unwrap_or(0);
    (!stopped && start <= now && now < end - 720, Some(end))
}

/// Initialize missing (never overwriting existing or corrupt) `control-options.json` and
/// `native.json` on supervised non-read-only daemon startup so fresh `--state` directories
/// bootstrap cleanly without latching a storage fault.
pub fn init_missing_state_files(root: &Path) -> Result<()> {
    std::fs::create_dir_all(root)?;
    let controls_path = root.join("control-options.json");
    match std::fs::symlink_metadata(&controls_path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            save_json_atomic(&controls_path, &HeatControls::default())?;
        }
        Err(e) => return Err(e.into()),
    }
    let native_path = root.join("native.json");
    match std::fs::symlink_metadata(&native_path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            save_json_atomic(&native_path, &NativeState::default())?;
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

/// Top-level direct-water supervisor tick.
/// Catches any inner error and fails closed with `fault: true` in `supervisor.json`.
pub fn supervisor_tick<T, Fetch>(
    root: &Path,
    site: &SiteConfig,
    zont: &ZontConfig,
    now: i64,
    api: &T,
    fetch: &mut Fetch,
    restore_only_mode: bool,
) -> Result<Value>
where
    T: ZontTransport,
    Fetch: FnMut() -> Result<Value>,
{
    let sup_path = root.join("supervisor.json");
    let mut x: Value = match read_json_opt::<Value>(&sup_path) {
        Ok(Some(v)) if v.is_object() => v,
        Ok(None) => json!({}),
        Ok(Some(_)) => return Err(ClimateError::Validation("Invalid supervisor.json".into())),
        Err(e) => return Err(e),
    };

    match supervisor_tick_inner(
        root,
        &sup_path,
        &mut x,
        site,
        zont,
        now,
        api,
        fetch,
        restore_only_mode,
    ) {
        Ok(v) => Ok(v),
        Err(e) => {
            eprintln!("Supervisor error: {e}");
            finish_supervisor(
                &sup_path,
                &mut x,
                api.now_secs().max(now),
                "Ошибка связи или проверки. Проверьте режим в ZONT.",
                true,
                !restore_only_mode,
            )
        }
    }
}

/// Convenience entry point for the backup safety watchdog (`ml-climate restore-only`).
pub fn restore_only<T: ZontTransport>(
    root: &Path,
    site: &SiteConfig,
    zont: &ZontConfig,
    now: i64,
    api: &T,
) -> Result<Value> {
    let mut no_fetch = || {
        Err(ClimateError::Validation(
            "Observer frame unavailable in restore-only mode".into(),
        ))
    };
    supervisor_tick(root, site, zont, now, api, &mut no_fetch, true)
}

fn supervisor_tick_inner<T, Fetch>(
    root: &Path,
    sup_path: &Path,
    x: &mut Value,
    site: &SiteConfig,
    zont: &ZontConfig,
    now: i64,
    api: &T,
    fetch: &mut Fetch,
    restore_only_mode: bool,
) -> Result<Value>
where
    T: ZontTransport,
    Fetch: FnMut() -> Result<Value>,
{
    let late_watch = x.get("late_watch").and_then(val_i64_lenient).unwrap_or(0);
    let native_path = root.join("native.json");
    let mut opts: Option<HeatControls> = None;

    // 1. Primary direct water-supply supervisor path.
    if x.get("until").is_none_or(|v| v.is_null())
        && (!restore_only_mode || native_path.exists())
        && now >= late_watch
    {
        let mut water = NativeState::read(root)?;
        let mut persist = |state: &NativeState| -> Result<()> {
            save_json_atomic(&native_path, state)
        };
        let mut backup = |cfg: &Value| -> Result<()> {
            save_json_atomic(&root.join(format!("before-native-{now}.json")), cfg)
        };
        let sup_hb = x.get("heartbeat").and_then(val_i64_lenient).unwrap_or(0);
        let main_alive = (0..90).contains(&(now - sup_hb));
        let (pilot_ok, pilot_end) = pilot_window_permits(x, now);
        let master_on = read_automation_enabled(root);
        let sched_ok = !zont.require_schedule_match
            || read_schedule(root, site) == site.schedule.hourly_target_c;
        let permitted = master_on && pilot_ok && now >= late_watch && sched_ok;
        let auto_watch_alive = water.auto_resume == Some(true)
            && !water.returning.unwrap_or(false)
            && main_alive
            && water
                .sent
                .or(water.until)
                .is_some_and(|s| now < s.saturating_add(780));
        let water_needs_restore_only = water.until.is_some_and(|u| {
            let disabled_needs_restore = !water.enabled && !auto_watch_alive;
            water.returning.unwrap_or(false)
                || disabled_needs_restore
                || !permitted
                || (now >= u && !auto_watch_alive && (!main_alive || now >= u + 60))
        });
        if !restore_only_mode || water_needs_restore_only {
            let direct = water.enabled
                || water.armed.unwrap_or(false)
                || water.pending.is_some()
                || water.auto_resume == Some(true);
            let mut device = DeviceSession::new(api, site, zont, direct);
            let idle = water.pending.is_none()
                && water.stage.is_none()
                && !water.enabled
                && water.until.is_none()
                && !water.alarm.unwrap_or(false)
                && !water.prepared;

            let will_restore = water.until.is_some()
                && (water.returning.unwrap_or(false) || !permitted || !water.enabled);
            let expiring = water.until.is_some_and(|u| now >= u);
            let need_opts = !restore_only_mode
                && !will_restore
                && direct
                && (water.enabled
                    || water.armed.unwrap_or(false)
                    || water.auto_resume == Some(true)
                    || water
                        .pending
                        .as_ref()
                        .map(|r| r.action == "start")
                        .unwrap_or(false));
            let load_opts_res = if need_opts {
                match HeatControls::load(root) {
                    Ok(o) => {
                        if let Some(obj) = x.as_object_mut() {
                            obj.insert("settings_seen".into(), json!(o.revision));
                        }
                        opts = Some(o);
                        Ok(())
                    }
                    Err(_) if expiring => Ok(()),
                    Err(e) => Err(e),
                }
            } else {
                Ok(())
            };

            let res = load_opts_res.and_then(|()| {
                let expected_opts = opts.clone();
                let mut can_send = || -> bool {
                    let on = read_automation_enabled(root);
                    let cur_opts = HeatControls::load(root).ok();
                    let sched_matches = !zont.require_schedule_match
                        || read_schedule(root, site) == site.schedule.hourly_target_c;
                    let end_ok = pilot_end.is_none_or(|pe| api.now_secs() < pe - 720);
                    on && sched_matches
                        && expected_opts.is_some()
                        && cur_opts == expected_opts
                        && end_ok
                };
                native::supervise(
                    &mut water,
                    &mut device,
                    now,
                    fetch,
                    &mut persist,
                    &mut backup,
                    permitted,
                    restore_only_mode,
                    opts.as_ref(),
                    &mut can_send,
                )
            });

            let now_live = api.now_secs().max(now);
            let taken = match res {
                Ok(t) => t,
                Err(ClimateError::HotWaterDemand) => {
                    // Sync fresh OpenTherm dhw=true reading before returning/persisting so portal
                    // immediately displays DHW priority instead of 60s-old ch=true telemetry.
                    if device.direct
                        && device.bus_at > 0
                        && device.bus.is_finite()
                        && device.water.is_finite()
                    {
                        device.dhw = true;
                        native::sync_live_telemetry(&mut water, &device, now_live);
                    }
                    // Skip re-invoking restore() in the same tick if execute_timed_lease already
                    // initiated returning=true (avoids double-restore & stale-timestamp alarm).
                    if water.until.is_some()
                        && water.returning != Some(true)
                        && let Err(restore_err) =
                            native::restore(&mut water, &device, now_live, &mut persist, false)
                    {
                        let live_after = api.now_secs().max(now_live);
                        water.returning = Some(true);
                        let since = *water.return_since.get_or_insert(live_after);
                        persist(&water)?;
                        if !water.ack.unwrap_or(false)
                            || !(0..site.safety.return_deadline_secs)
                                .contains(&(live_after - since))
                        {
                            native::fail_state(&mut water, &mut persist)?;
                        }
                        return Err(restore_err);
                    }
                    if !water.alarm.unwrap_or(false) && water.until.is_none() {
                        water.message =
                            "Приоритет горячей воды. Запрос ML приостановлен".into();
                        persist(&water)?;
                    }
                    true
                }
                Err(err) => {
                    eprintln!("Native error: {:.120}", err);
                    let no_lease_or_write = water.until.is_none()
                        && water.stage.is_none()
                        && water.pending.is_none();
                    if idle || (no_lease_or_write && err.is_transient()) {
                        if !idle {
                            water.link = Some("unverified".into());
                            water.message =
                                "Временный таймаут облака ZONT. Повторю проверку".into();
                            persist(&water)?;
                        }
                        return finish_supervisor(
                            sup_path,
                            x,
                            now_live,
                            if idle {
                                "Нет свежих показаний ZONT"
                            } else {
                                "Временный таймаут облака ZONT. Повторю проверку"
                            },
                            true,
                            !restore_only_mode,
                        );
                    }
                    if water.stage.is_some() && now_live - water.started.unwrap_or(0) < 240 {
                        return finish_supervisor(
                            sup_path,
                            x,
                            now_live,
                            "Ожидаю сверку записи ZONT",
                            true,
                            !restore_only_mode,
                        );
                    }
                    if water.stage.is_some() {
                        water.stage = None;
                    }

                    // Bounded transient read/return grace for active confirmed leases (never bypasses
                    // 180s bus confirmation deadline, 90s return deadline, manual overrides, or Validation).
                    if err.is_transient()
                        && !water.alarm.unwrap_or(false)
                        && let Some(until) = water.until
                    {
                        if water.ack == Some(true) {
                            let sent = water.sent.unwrap_or(0);
                            let in_active_lease = !water.returning.unwrap_or(false)
                                && now_live < until
                                && permitted
                                && water.enabled;
                            let bus_window_ok = water.confirmed.is_some()
                                || water.standby.unwrap_or(false)
                                || now_live.saturating_sub(sent) < 180;
                            if in_active_lease && bus_window_ok {
                                let errs = water.lease_read_errs.unwrap_or(0).saturating_add(1);
                                let since = *water.lease_read_err_since.get_or_insert(now_live);
                                if errs <= 5 && (0..90).contains(&(now_live - since)) {
                                    water.lease_read_errs = Some(errs);
                                    water.link = Some("unverified".into());
                                    water.message =
                                        "Временный сбой связи ZONT. Повторяю проверку аренды"
                                            .into();
                                    persist(&water)?;
                                    return finish_supervisor(
                                        sup_path,
                                        x,
                                        now_live,
                                        &water.message,
                                        true,
                                        !restore_only_mode,
                                    );
                                }
                            } else if water.returning.unwrap_or(false)
                                || now_live >= until
                                || !permitted
                                || !water.enabled
                            {
                                let since = *water.return_since.get_or_insert(now_live);
                                if (0..site.safety.return_deadline_secs)
                                    .contains(&(now_live - since))
                                {
                                    water.returning = Some(true);
                                    water.link = Some("unverified".into());
                                    water.message =
                                        "Временный сбой ZONT при возврате. Повторяю возврат".into();
                                    persist(&water)?;
                                    return finish_supervisor(
                                        sup_path,
                                        x,
                                        now_live,
                                        &water.message,
                                        true,
                                        !restore_only_mode,
                                    );
                                }
                            }
                        } else {
                            // Unconfirmed send (ack != true): allow at most 1 cloud-timeout
                            // auto-resume per 2 hours after a clean 12-min restore watch; >=2 trips alarm.
                            if water.auto_resume == Some(true) {
                                if water.returning.unwrap_or(false) {
                                    let since = *water.return_since.get_or_insert(now_live);
                                    if (0..site.safety.return_deadline_secs)
                                        .contains(&(now_live - since))
                                    {
                                        water.link = Some("unverified".into());
                                        water.message =
                                            "Временный сбой ZONT при возврате. Повторяю возврат"
                                                .into();
                                        persist(&water)?;
                                        return finish_supervisor(
                                            sup_path,
                                            x,
                                            now_live,
                                            &water.message,
                                            true,
                                            !restore_only_mode,
                                        );
                                    }
                                } else {
                                    let errs =
                                        water.lease_read_errs.unwrap_or(0).saturating_add(1);
                                    let since = *water.lease_read_err_since.get_or_insert(now_live);
                                    if errs <= 5 && (0..90).contains(&(now_live - since)) {
                                        water.lease_read_errs = Some(errs);
                                        water.link = Some("unverified".into());
                                        water.message =
                                            "Временный сбой ZONT при контроле возврата. Повторю проверку"
                                                .into();
                                        persist(&water)?;
                                        return finish_supervisor(
                                            sup_path,
                                            x,
                                            now_live,
                                            &water.message,
                                            true,
                                            !restore_only_mode,
                                        );
                                    }
                                }
                            } else if !restore_only_mode
                                && permitted
                                && water.enabled
                                && !water.returning.unwrap_or(false)
                            {
                                water
                                    .cloud_timeouts
                                    .retain(|&ts| ts <= now_live && now_live.saturating_sub(ts) <= 7200);
                                water.cloud_timeouts.push(now_live);
                                if water.cloud_timeouts.len() == 1 {
                                    water.alarm = Some(false);
                                    water.enabled = false;
                                    water.auto_resume = Some(true);
                                    water.returning = Some(true);
                                    water.return_since = Some(now_live);
                                    water.lease_read_errs = None;
                                    water.lease_read_err_since = None;
                                    water.message =
                                        "Таймаут облака ZONT. Возвращаю расписание (автовозобновление через 12 мин)"
                                            .into();
                                    persist(&water)?;
                                    if let Err(restore_err) =
                                        native::restore(&mut water, &device, now_live, &mut persist, false)
                                    {
                                        eprintln!("Native restore error: {:.120}", restore_err);
                                        if !restore_err.is_transient() {
                                            native::fail_state(&mut water, &mut persist)?;
                                        }
                                    }
                                    return finish_supervisor(
                                        sup_path,
                                        x,
                                        api.now_secs().max(now_live),
                                        &water.message,
                                        true,
                                        !restore_only_mode,
                                    );
                                }
                            } else {
                                // Disabled, returning, unpermitted, or restore-only rescue on an
                                // unconfirmed lease: never arm auto_resume or mutate cloud_timeouts;
                                // retry bounded strictly by return_deadline_secs.
                                let since = *water.return_since.get_or_insert(now_live);
                                if (0..site.safety.return_deadline_secs)
                                    .contains(&(now_live - since))
                                {
                                    water.returning = Some(true);
                                    water.link = Some("unverified".into());
                                    water.message =
                                        "Временный сбой ZONT при возврате. Повторяю возврат".into();
                                    persist(&water)?;
                                    return finish_supervisor(
                                        sup_path,
                                        x,
                                        now_live,
                                        &water.message,
                                        true,
                                        !restore_only_mode,
                                    );
                                }
                            }
                        }
                    }

                    native::fail_state(&mut water, &mut persist)?;
                    if water.until.is_some()
                        && !water.returning.unwrap_or(false)
                        && let Err(restore_err) =
                            native::restore(&mut water, &device, now_live, &mut persist, false)
                    {
                        eprintln!("Native restore error: {:.120}", restore_err);
                    }
                    true
                }
            };

            if let Some(checked) = water.checked
                && let Some(obj) = x.as_object_mut()
            {
                obj.insert("device_band".into(), json!(water.air));
                obj.insert("band_checked".into(), json!(checked));
            }
            if taken {
                if !restore_only_mode && opts.is_none() && water.until.is_none() {
                    match HeatControls::load(root) {
                        Ok(o) => {
                            if let Some(obj) = x.as_object_mut() {
                                obj.insert("settings_seen".into(), json!(o.revision));
                            }
                        }
                        Err(_) => {
                            return finish_supervisor(
                                sup_path,
                                x,
                                api.now_secs().max(now_live),
                                "Не удалось прочитать параметры RL",
                                true,
                                !restore_only_mode,
                            );
                        }
                    }
                }
                let fault = water.alarm.unwrap_or(false)
                    || matches!(water.link.as_deref(), Some("offline" | "unverified"));
                return finish_supervisor(
                    sup_path,
                    x,
                    api.now_secs().max(now_live),
                    &water.message,
                    fault,
                    !restore_only_mode,
                );
            }
        }
    }

    if !restore_only_mode && opts.is_none() {
        match HeatControls::load(root) {
            Ok(o) => {
                if let Some(obj) = x.as_object_mut() {
                    obj.insert("settings_seen".into(), json!(o.revision));
                }
            }
            Err(_) => {
                if x.get("until").is_none_or(|v| v.is_null()) {
                    return finish_supervisor(
                        sup_path,
                        x,
                        now,
                        "Не удалось прочитать параметры RL",
                        true,
                        true,
                    );
                }
            }
        }
    }

    // 2. Optional legacy air-trim (`legacy_trim_mode_id` -> `normal_mode_id`) safety cleanup ONLY.
    // Never activates legacy trim; only restores stranded modes left over from older deployments.
    if let Some(trim_id) = zont.legacy_trim_mode_id {
        let trim_temp = zont.legacy_trim_temp_c.unwrap_or(23.5);
        let normal_id = zont.normal_mode_id;
        let mut air_device = DeviceSession::new(api, site, zont, false);

        if x.get("until").is_none_or(|v| v.is_null()) && now < late_watch {
            let c = air_device.read_air_circuit()?;
            let cm = c.get("current_mode").and_then(|v| v.as_i64());
            let is_off = c.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true);
            let summer = c
                .get("in_summer_mode")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if cm == Some(trim_id)
                && c.get("target_temp").and_then(|v| v.as_f64()) == Some(trim_temp)
                && !is_off
                && !summer
            {
                let last = x.get("last").and_then(val_i64_lenient).unwrap_or(now);
                if let Some(obj) = x.as_object_mut() {
                    obj.insert("until".into(), json!(last + LEGACY_STEP_SECS));
                    obj.insert("ack".into(), json!(true));
                    obj.insert("returning".into(), json!(true));
                    obj.remove("late_watch");
                }
                finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Запоздалая команда. Возвращаю расписание",
                    true,
                    !restore_only_mode,
                )?;
                if !restore_only_mode {
                    return Ok(x.clone());
                }
            } else {
                if !restore_only_mode
                    && (cm != Some(normal_id) || is_off || summer)
                    && let Some(obj) = x.as_object_mut()
                {
                    obj.remove("late_watch");
                }
                if restore_only_mode {
                    return Ok(x.clone());
                }
            }
        }

        let x_until = x.get("until").and_then(val_i64_lenient);
        if restore_only_mode && x_until.is_none_or(|u| now < u + 90) {
            return Ok(x.clone());
        }

        if let Some(_until) = x_until {
            let c = air_device.read_air_circuit()?;
            let cm = c.get("current_mode").and_then(|v| v.as_i64());
            let is_off = c.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true);
            let summer = c
                .get("in_summer_mode")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if is_off || summer || !matches!(cm, Some(id) if id == normal_id || id == trim_id) {
                if let Some(obj) = x.as_object_mut() {
                    obj.remove("until");
                }
                return finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Штатное или ручное управление имеет приоритет",
                    false,
                    !restore_only_mode,
                );
            }
            if cm == Some(normal_id) {
                let target_ok =
                    c.get("target_temp").and_then(|v| v.as_f64()) == Some(site.goal_at(now));
                if !target_ok {
                    return finish_supervisor(
                        sup_path,
                        x,
                        now,
                        "Проверяю уставку расписания",
                        true,
                        !restore_only_mode,
                    );
                }
                if let Some(obj) = x.as_object_mut() {
                    obj.remove("until");
                }
                return finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Расписание восстановлено",
                    false,
                    !restore_only_mode,
                );
            }

            // Stranded in legacy trim mode -> verify schedule and immediately restore normal mode.
            if c.get("target_temp").and_then(|v| v.as_f64()) != Some(trim_temp) {
                return finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Проверяю уставку режима ML",
                    true,
                    !restore_only_mode,
                );
            }
            if let Some(obj) = x.as_object_mut() {
                obj.insert("returning".into(), json!(true));
            }
            finish_supervisor(
                sup_path,
                x,
                now,
                "Проверяю возврат расписания",
                true,
                !restore_only_mode,
            )?;
            if x.get("restore_try")
                .and_then(val_i64_lenient)
                .is_some_and(|rt| now - rt < 120)
            {
                return finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Проверяю возврат расписания",
                    true,
                    !restore_only_mode,
                );
            }
            air_device.check(now, true, None)?;
            let c2 = air_device.read_air_circuit()?;
            let cm2 = c2.get("current_mode").and_then(|v| v.as_i64());
            let is_off2 = c2.get("is_off").and_then(|v| v.as_bool()).unwrap_or(true);
            let summer2 = c2
                .get("in_summer_mode")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if cm2 == Some(trim_id)
                && c2.get("target_temp").and_then(|v| v.as_f64()) != Some(trim_temp)
            {
                return finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Проверяю смену уставки",
                    true,
                    !restore_only_mode,
                );
            }
            if cm2 != Some(trim_id) || is_off2 || summer2 {
                if let Some(obj) = x.as_object_mut() {
                    obj.remove("until");
                }
                return finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Режим изменён вручную",
                    false,
                    !restore_only_mode,
                );
            }
            if let Some(obj) = x.as_object_mut() {
                obj.insert("restore_try".into(), json!(now));
            }
            finish_supervisor(
                sup_path,
                x,
                now,
                "Возврат расписания",
                false,
                !restore_only_mode,
            )?;
            air_device.activate_air_normal()?;
            let after = air_device.read_air_circuit()?;
            if after.get("current_mode").and_then(|v| v.as_i64()) != Some(normal_id)
                || after.get("target_temp").and_then(|v| v.as_f64())
                    != Some(site.goal_at(api.now_secs()))
            {
                return finish_supervisor(
                    sup_path,
                    x,
                    now,
                    "Проверяю подтверждение возврата",
                    true,
                    !restore_only_mode,
                );
            }
            if let Some(obj) = x.as_object_mut() {
                obj.remove("until");
            }
            return finish_supervisor(
                sup_path,
                x,
                now,
                "Расписание восстановлено",
                false,
                !restore_only_mode,
            );
        }
    }

    if restore_only_mode {
        return Ok(x.clone());
    }

    let master_on = read_automation_enabled(root);
    if !master_on {
        return finish_supervisor(
            sup_path,
            x,
            now,
            "Работает штатное расписание",
            false,
            true,
        );
    }
    finish_supervisor(
        sup_path,
        x,
        now,
        "Прямая подача выключена. Работает расписание",
        false,
        true,
    )
}
