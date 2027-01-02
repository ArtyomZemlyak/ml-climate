#![forbid(unsafe_code)]

use backend_zont::adapter::ZontBackend;
use backend_zont::config::ZontConfig;
use backend_zont::native::{
    boiler_cap, execute_timed_lease, inspect_lease, joint_target_with_prior, lease_active_at,
    parse_layout, physical_target_with_prior, read_circuits, recovery_ready,
    recovery_target_with_prior, restore, select_vote, setpoint_mask_for_folder, supervise,
    within_tol, zone_json, NativeState, WaterLayout,
};
use backend_zont::supervisor::{
    init_missing_state_files, regulator_sleep_duration, restore_only, supervisor_tick,
};
use backend_zont::transport::{
    DeviceSession, ReadOnlyTransport, ZontHttpClient, ZontTransport, V3_DEVICES,
};
use climate_core::backend::{ActuatorCommand, HeatingBackend, TelemetrySource};
use climate_core::config::{format_local_minute, save_json_atomic, ClimateError, Result, SiteConfig};
use climate_core::controls::HeatControls;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "ml_climate_zont_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp test dir");
    p
}

type MockResponder = Box<dyn FnMut(&str, Option<&Value>) -> Result<Value> + Send>;

struct MockTransport {
    ident: i64,
    now: Mutex<i64>,
    calls: Mutex<Vec<(String, Option<Value>)>>,
    responder: Mutex<MockResponder>,
}

impl MockTransport {
    fn new<F>(ident: i64, now: i64, f: F) -> Self
    where
        F: FnMut(&str, Option<&Value>) -> Result<Value> + Send + 'static,
    {
        Self {
            ident,
            now: Mutex::new(now),
            calls: Mutex::new(Vec::new()),
            responder: Mutex::new(Box::new(f)),
        }
    }

    fn recorded_calls(&self) -> Vec<(String, Option<Value>)> {
        self.calls.lock().unwrap().clone()
    }
}

impl ZontTransport for MockTransport {
    fn ident(&self) -> i64 {
        self.ident
    }

    fn call(&self, url: &str, body: Option<&Value>) -> Result<Value> {
        self.calls
            .lock()
            .unwrap()
            .push((url.to_string(), body.cloned()));
        (self.responder.lock().unwrap())(url, body)
    }

    fn fetch_history(&self, _kinds: &[&str], _first: i64, _last: i64) -> Result<Value> {
        Ok(json!({}))
    }

    fn sleep_secs(&self, secs: u64) {
        *self.now.lock().unwrap() += secs as i64;
    }

    fn now_secs(&self) -> i64 {
        *self.now.lock().unwrap()
    }
}

fn synthetic_site_and_zont() -> (SiteConfig, ZontConfig) {
    let mut site = SiteConfig::default_sim();
    let zont = ZontConfig::example();
    site.backend.kind = "zont".into();
    site.backend.zont = Some(serde_json::to_value(&zont).expect("serialize zont"));
    (site, zont)
}

/// Build a 100% realistic ZONT `z3k_config` JSON matching `parse_layout` and `DeviceSession::check`.
fn synthetic_water_config(site: &SiteConfig, zont: &ZontConfig) -> Value {
    let water_circuit_id = 30001i64;
    let wname = zont.water_consumer_name.as_str();
    let mut modes = vec![json!({
        "id": zont.normal_mode_id,
        "name": zont.normal_mode_name,
        "heating_zones": [{
            "heating_circuit": zont.air_circuit_id,
            "temperature_setting": zont.schedule_timetable_id,
            "adjusting_sensor": Value::Null,
            "pza": Value::Null
        }]
    })];
    for (mode_id, t) in
        (20101i64..).zip(std::iter::once(0i64).chain(zont.supply_presets_c.iter().copied()))
    {
        modes.push(json!({
            "id": mode_id,
            "name": format!("{wname} {t}"),
            "heating_zones": [
                zone_json(zont.air_circuit_id, zont.paired_air_park_temp_c),
                zone_json(water_circuit_id, t as f64)
            ],
            "max_modulation_level": 0,
            "setting_register": 10
        }));
    }
    if let (Some(trim_id), Some(trim_name), Some(trim_temp)) = (
        zont.legacy_trim_mode_id,
        zont.legacy_trim_mode_name.as_deref(),
        zont.legacy_trim_temp_c,
    ) {
        let setting = 2730 + (trim_temp * 10.0).round_ties_even() as i64;
        modes.push(json!({
            "id": trim_id,
            "name": trim_name,
            "heating_zones": [{
                "heating_circuit": zont.air_circuit_id,
                "temperature_setting": setting,
                "adjusting_sensor": Value::Null,
                "pza": Value::Null
            }]
        }));
    }

    let temp24: Vec<i64> = site
        .schedule
        .hourly_target_c
        .iter()
        .map(|&t| 2730 + (t * 10.0).round_ties_even() as i64)
        .collect();

    json!({
        "timezone": site.timezone_offset_hours,
        "heating_circuits": [
            {
                "id": zont.air_circuit_id,
                "name": zont.air_circuit_name,
                "type": 3,
                "air_temp_sensor": zont.room_sensor_id,
                "water_temp_sensor": zont.adapter_id,
                "pza": zont.pza_curve_id,
                "heat_request": 2730,
                "hysteresis": 0.2
            },
            {
                "id": zont.boiler_circuit_id,
                "name": "Boiler",
                "type": 0,
                "setting_register": 2304,
                "water_temp_sensor": zont.adapter_id,
                "control_devices": [zont.adapter_id],
                "pza": zont.pza_curve_id,
                "heat_request": 0,
                "hysteresis": 5.0,
                "water_max_temperature": zont.boiler_max_temp_c
            },
            {
                "id": zont.dhw_circuit_id,
                "name": "DHW",
                "type": 1
            },
            {
                "id": water_circuit_id,
                "name": wname,
                "type": 3,
                "water_temp_sensor": zont.adapter_id,
                "air_temp_sensor": Value::Null,
                "pza": 0,
                "control_devices": [],
                "setting_register": 2058,
                "heat_request": 2730,
                "hysteresis": 2.0,
                "water_max_temperature": zont.water_max_temp_c,
                "water_min_temperature": zont.water_min_temp_c
            }
        ],
        "heating_modes": modes,
        "day_timetables": [{
            "id": zont.schedule_timetable_id,
            "temp24": temp24
        }]
    })
}

#[allow(clippy::too_many_arguments)]
fn synthetic_devices_api(
    site: &SiteConfig,
    zont: &ZontConfig,
    cfg: &Value,
    layout: &WaterLayout,
    now: i64,
    room_temp: f64,
    outside_temp: f64,
) -> Value {
    let mut io = Map::new();
    let mode_ids: Vec<i64> = layout.ids.values().copied().collect();
    let mut air_modes = mode_ids.clone();
    air_modes.push(zont.normal_mode_id);
    let parked_id = *layout.ids.get("0").unwrap();
    let goal = site.goal_at(now);

    io.insert(
        zont.boiler_circuit_id.to_string(),
        json!({
            "mode_id": 0,
            "target_sensor_id": zont.adapter_id,
            "target_temp": 20.0,
            "setpoint_temp": 50.0,
            "heating_mode_time_left": 0,
            "status": 1,
            "heating_modes_with_heating_circuit": []
        }),
    );
    io.insert(
        zont.air_circuit_id.to_string(),
        json!({
            "mode_id": zont.normal_mode_id,
            "target_temp": goal,
            "heating_mode_time_left": 0,
            "status": 1,
            "target_sensor_id": zont.room_sensor_id,
            "heating_modes_with_heating_circuit": air_modes
        }),
    );
    io.insert(
        layout.wid.to_string(),
        json!({
            "mode_id": parked_id,
            "heating_mode_time_left": 0,
            "target_temp": 0.0,
            "target_sensor_id": zont.adapter_id,
            "heating_modes_with_heating_circuit": mode_ids
        }),
    );
    io.insert(
        zont.adapter_id.to_string(),
        json!({
            "status": {
                "no_adapter_connection": false,
                "no_boiler_connection": false,
                "boiler_fail": false,
                "no_valid_params": false
            }
        }),
    );
    io.insert(
        zont.room_sensor_id.to_string(),
        json!({
            "sensor_ok": true,
            "temperature": room_temp,
            "state_time": now - 5
        }),
    );
    io.insert(
        zont.outside_sensor_id.to_string(),
        json!({"sensor_ok": true, "curr_temp": outside_temp}),
    );
    io.insert(
        zont.boiler_room_sensor_id.to_string(),
        json!({"sensor_ok": true, "curr_temp": 21.0}),
    );
    io.insert(
        zont.dhw_circuit_id.to_string(),
        json!({"target_sensor_id": zont.adapter_id, "target_temp": 55.0}),
    );
    for id in layout.ids.values() {
        io.insert(id.to_string(), json!({"ok": true}));
    }

    json!({
        "ok": true,
        "devices": [{
            "id": zont.device_id,
            "device_id": zont.device_id,
            "online": true,
            "last_receive_time": now - 5,
            "device_type": {"code": zont.device_type_code},
            "z3k_config": cfg,
            "io": {
                "z3k-state": io,
                "memory-use-state": {"percents": 42}
            }
        }]
    })
}

#[allow(clippy::too_many_arguments)]
fn synthetic_load_data_api(
    zont: &ZontConfig,
    now: i64,
    room_temp: f64,
    water_temp: f64,
    bus_temp: f64,
    ch: bool,
    dhw: bool,
    air_demand: bool,
) -> Value {
    let mut flags = Vec::new();
    if ch {
        flags.push("ch");
        flags.push("fl");
    }
    if dhw {
        flags.push("dhw");
    }
    let ts = now - 10;
    json!({
        "ok": true,
        "responses": [{
            "ok": true,
            "device_id": zont.device_id,
            "z3k_boiler_adapter": {
                zont.adapter_id.to_string(): {
                    "s": [[ts, flags]],
                    "bt": [[ts, water_temp]],
                    "cs": [[ts, bus_temp]]
                }
            },
            "z3k_heating_circuit": {
                zont.air_circuit_id.to_string(): {
                    "status": [[ts, if air_demand { 1 } else { 0 }]],
                    "target_sensor_id": [[ts, zont.room_sensor_id]]
                }
            },
            "z3k_radio_sensor": {
                zont.room_sensor_id.to_string(): {
                    "flags": [[ts, 0]],
                    "dbm": [[ts, -28.0]],
                    "temperature": [[ts, room_temp]]
                }
            }
        }]
    })
}

#[allow(clippy::too_many_arguments)]
fn synthetic_v3_devices(
    zont: &ZontConfig,
    air_mode: i64,
    air_target: f64,
    air_active: bool,
    air_time_left: Option<i64>,
    water_mode: i64,
    water_target: f64,
    water_active: bool,
    water_time_left: Option<i64>,
    boiler_target: Option<f64>,
    boiler_active: bool,
    dhw_active: bool,
    room_temp: f64,
    outside_temp: f64,
) -> Value {
    let mut air = json!({
        "id": zont.air_circuit_id,
        "type": "consumer",
        "name": zont.air_circuit_name,
        "current_mode": air_mode,
        "target_temp": air_target,
        "actual_temp": room_temp,
        "hysteresis": 0.2,
        "active": air_active,
        "is_off": false,
        "in_summer_mode": false,
        "status": "ok"
    });
    if let Some(tl) = air_time_left {
        air["time_left"] = json!(tl);
    }

    let mut water = json!({
        "id": 30001,
        "type": "consumer",
        "name": zont.water_consumer_name,
        "current_mode": water_mode,
        "target_temp": water_target,
        "actual_temp": 44.0,
        "active": water_active,
        "is_off": !water_active && water_target <= zont.water_min_temp_c,
        "in_summer_mode": false,
        "status": "ok"
    });
    if let Some(tl) = water_time_left {
        water["time_left"] = json!(tl);
    }

    let mut boiler = json!({
        "id": zont.boiler_circuit_id,
        "type": "boiler",
        "name": "Boiler",
        "work_mode": "on_request",
        "hysteresis": 5.0,
        "active": boiler_active,
        "actual_temp": 44.0,
        "is_off": false,
        "in_summer_mode": false,
        "status": "ok"
    });
    if let Some(bt) = boiler_target {
        boiler["target_temp"] = json!(bt);
    }

    let mut modes = vec![json!({
        "id": zont.normal_mode_id,
        "can_be_applied": [zont.air_circuit_id]
    })];
    for (mid, _) in (20101i64..).zip(
        std::iter::once(0i64).chain(zont.supply_presets_c.iter().copied()),
    ) {
        modes.push(json!({
            "id": mid,
            "can_be_applied": [zont.air_circuit_id, 30001]
        }));
    }

    json!({
        "ok": true,
        "devices": [{
            "id": zont.device_id,
            "online": true,
            "state": {"name": "online"},
            "modes": modes,
            "circuits": [
                air,
                water,
                boiler,
                {
                    "id": zont.dhw_circuit_id,
                    "type": "dhw",
                    "name": "DHW",
                    "active": dhw_active,
                    "status": "ok",
                    "is_off": false,
                    "target_temp": 55.0,
                    "actual_temp": 52.0
                }
            ],
            "sensors": [
                {"id": zont.room_sensor_id, "type": "temperature", "value": room_temp, "status": "ok"},
                {"id": zont.outside_sensor_id, "type": "temperature", "value": outside_temp, "status": "ok"},
                {"id": zont.boiler_room_sensor_id, "type": "temperature", "value": 21.0, "status": "ok"}
            ]
        }]
    })
}

#[allow(clippy::too_many_arguments)]
fn synthetic_live_frame(
    site: &SiteConfig,
    zont: &ZontConfig,
    stamp: i64,
    now: i64,
    room: f64,
    goal: f64,
    rl_heat: bool,
    rl_supply: f64,
    ml_target: Option<i64>,
    ml_peak: f64,
) -> Value {
    let origin = format_local_minute(site.timezone_offset_hours, stamp);
    let sched: Vec<f64> = site.schedule.hourly_target_c.to_vec();
    let actor = if rl_heat {
        json!({
            "version": 2,
            "at": stamp,
            "heat": true,
            "supply": rl_supply,
            "target": rl_supply as i64,
            "observed": true,
            "water_sent": false,
            "action": "heat"
        })
    } else {
        json!({
            "version": 2,
            "at": stamp,
            "heat": false,
            "supply": Value::Null,
            "target": 0,
            "observed": true,
            "water_sent": false,
            "action": "pause"
        })
    };
    json!({
        "origin": origin,
        "checked": now - 10,
        "mode": "live",
        "stale": false,
        "warning": Value::Null,
        "schedule": sched,
        "profile": sched,
        "air_circuit": zont.air_circuit_id,
        "values": [room, -10.0, goal, 21.0],
        "forecast": {"1": room, "3": room, "6": room},
        "transition_v1": {
            "1": {"profile": room},
            "3": {"profile": room},
            "6": {"profile": room}
        },
        "heat_shadow": {
            "dispatch": {
                "at": stamp,
                "active": true,
                "band": 0.2,
                "target": ml_target,
                "peak": ml_peak,
                "actor": actor,
                "water_shadow": {
                    "heat": ml_target.unwrap_or(0) > 0,
                    "minutes": 10,
                    "delay": 0,
                    "supply": ml_target,
                    "peak": ml_peak
                }
            }
        }
    })
}

#[test]
fn pza_curve_and_idle_boiler_cap_regression() {
    let (site, zont) = synthetic_site_and_zont();
    let api = MockTransport::new(zont.device_id, 1_767_225_600, |_, _| Ok(json!({})));
    let mut device = DeviceSession::new(&api, &site, &zont, true);
    // Default PzaCurve at -10 °C is 50.5 °C -> idle floor(50.5 - 0.1) = 50.0 °C
    device.outside = Some(-10.0);
    device.ch = false;

    let idle_boiler = json!({"active": false, "target_temp": 10.0});
    let cap_idle = boiler_cap(&idle_boiler, &device).expect("idle boiler cap");
    assert!((cap_idle - 50.0).abs() < 1e-9, "got {cap_idle}");

    // Active boiler reports OpenTherm target_temp = 48.0 °C -> respects min(48, 50+1) = 48.0
    device.ch = true;
    let active_boiler = json!({"active": true, "target_temp": 48.0});
    let cap_active = boiler_cap(&active_boiler, &device).expect("active boiler cap");
    assert!((cap_active - 48.0).abs() < 1e-9, "got {cap_active}");
}

#[test]
fn read_only_transport_hard_blocks_writes() {
    let inner = MockTransport::new(100001, 1_767_225_600, |url, _| Ok(json!({"url": url})));
    let ro = ReadOnlyTransport(inner);

    assert!(ro.call(V3_DEVICES, None).is_ok());
    assert!(
        ro.call(
            "https://my.zont.online/api/widget/v3/activate_heating_mode",
            Some(&json!({"mode_id": 20101}))
        )
        .is_err()
    );
    assert!(
        ro.call(
            "https://my.zont.online/api/update_device",
            Some(&json!({}))
        )
        .is_err()
    );
}

#[test]
fn within_tol_nan_fail_closed_and_lease_active_at() {
    assert!(!within_tol(f64::NAN, 23.0, 0.3));
    assert!(!within_tol(23.0, f64::NAN, 0.3));
    assert!(!within_tol(23.0, 23.0, f64::NAN));
    assert!(within_tol(23.0, 23.25, 0.3));

    let mut s = NativeState {
        ack: Some(true),
        sent: Some(1000),
        restored_at: Some(1600),
        ..Default::default()
    };
    assert!(lease_active_at(&s, 1000));
    assert!(lease_active_at(&s, 1599));
    assert!(lease_active_at(&s, 1600));
    assert!(!lease_active_at(&s, 1601));
    s.ack = Some(false);
    assert!(!lease_active_at(&s, 1500));
}

#[test]
fn inspect_lease_minute9_zero_time_left_and_pause_staggered_expiry() {
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_767_225_600 + 570; // 30s left in 600s lease -> minute 9!
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont)
        .expect("parse_layout")
        .expect("layout");
    let mode_50 = *layout.ids.get("50").expect("preset 50");
    let mode_pause = *layout.ids.get("0").expect("pause mode");

    // Case 1: Active heat lease in minute 9 where ZONT truncates time_left to 0
    let v3_min9 = synthetic_v3_devices(
        &zont,
        mode_50,
        zont.paired_air_park_temp_c,
        false,
        Some(0),
        mode_50,
        50.0,
        true,
        Some(0),
        Some(50.0),
        true,
        false,
        23.2,
        -10.0,
    );
    let api = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_min9.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut device = DeviceSession::new(&api, &site, &zont, true);
    device.configuration = Some(cfg.clone());
    device.outside = Some(-10.0);
    device.water = 46.0;
    device.water_at = now;
    device.bus = 50.0;
    device.bus_at = now;
    device.ch = true;

    let mut st = NativeState {
        layout: Some(layout.clone()),
        ack: Some(true),
        sent: Some(now - 570),
        until: Some(now + 30),
        desired: Some(50),
        ..Default::default()
    };
    let (a, b, cs) = read_circuits(&device).expect("read_circuits min9");
    inspect_lease(&mut st, &device, now, &a, &b, &cs)
        .expect("minute-9 truncated time_left=0 must NOT abort active lease");
    assert!(st.returning != Some(true));

    // Case 2 (#23.1): Pause lease staggered expiry — water already reverted to parked mode with time_left=null/0 while air finishes
    let v3_staggered_pause = synthetic_v3_devices(
        &zont,
        mode_pause,
        zont.paired_air_park_temp_c,
        false,
        Some(0),
        mode_pause,
        zont.water_min_temp_c,
        false,
        None,
        Some(10.0),
        false,
        false,
        23.2,
        -10.0,
    );
    let api2 = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_staggered_pause.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev2 = DeviceSession::new(&api2, &site, &zont, true);
    dev2.configuration = Some(cfg);
    dev2.outside = Some(-10.0);
    dev2.water = 30.0;
    dev2.water_at = now;
    dev2.bus = 10.0;
    dev2.bus_at = now;
    dev2.ch = false;

    let mut st_pause = NativeState {
        layout: Some(layout),
        ack: Some(true),
        sent: Some(now - 575),
        until: Some(now + 25),
        desired: Some(0),
        ..Default::default()
    };
    let (a2, b2, cs2) = read_circuits(&dev2).expect("read_circuits pause");
    inspect_lease(&mut st_pause, &dev2, now, &a2, &b2, &cs2)
        .expect("#23.1 staggered pause expiry with safe water circuit must not false-abort");
    assert!(st_pause.returning != Some(true));
}

#[test]
fn restore_natural_expiry_and_boundary_goal_transition() {
    let (site, zont) = synthetic_site_and_zont();
    // 06:00:05 local in UTC+2 (2026-01-01 04:00:05 UTC): goal just jumped from 23.0 -> 24.0!
    let now = 1_767_225_600 + 4 * 3600 + 5;
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();
    let goal_now = site.goal_at(now);

    let v3_returned = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal_now,
        true,
        None,
        mode_parked,
        zont.water_min_temp_c,
        false,
        None,
        Some(50.0),
        true,
        false,
        22.9,
        -10.0,
    );
    let api = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_returned.clone())
        } else {
            Err(ClimateError::Validation(format!(
                "unexpected write during natural expiry: {url}"
            )))
        }
    });
    let mut device = DeviceSession::new(&api, &site, &zont, true);
    device.configuration = Some(cfg);
    device.outside = Some(-10.0);

    let mut st = NativeState {
        layout: Some(layout),
        ack: Some(true),
        sent: Some(now - 610),
        until: Some(now - 10),
        desired: Some(50),
        ..Default::default()
    };

    restore(&mut st, &device, now, &mut |_| Ok(()), true)
        .expect("#24.8 boundary restore must accept current schedule goal read-only");
    assert!(st.until.is_none());
    assert_eq!(st.restored_at, Some(now));
    let writes = api
        .recorded_calls()
        .into_iter()
        .filter(|(u, _)| u != V3_DEVICES)
        .count();
    assert_eq!(writes, 0, "natural expiry restore must be strictly read-only");
}

#[test]
fn restore_manual_override_parks_water_without_overwriting_owner() {
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_767_225_600 + 8 * 3600; // 10:00 UTC+2
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_50 = *layout.ids.get("50").unwrap();
    let owner_custom_mode = 29999i64; // User manually picked another mode on air!

    let step = Mutex::new(0usize);
    let zont_c = zont.clone();
    let api = MockTransport::new(zont.device_id, now, move |url, _body| {
        if url == V3_DEVICES {
            let s = *step.lock().unwrap();
            let water_mode = if s == 0 { mode_50 } else { zont_c.normal_mode_id };
            Ok(synthetic_v3_devices(
                &zont_c,
                owner_custom_mode,
                21.5,
                false,
                None,
                water_mode,
                if s == 0 { 50.0 } else { zont_c.water_min_temp_c },
                s == 0,
                None,
                Some(50.0),
                s == 0,
                false,
                23.5,
                -10.0,
            ))
        } else {
            *step.lock().unwrap() += 1;
            Ok(json!({"ok": true}))
        }
    });
    let mut device = DeviceSession::new(&api, &site, &zont, true);
    device.configuration = Some(cfg);
    device.outside = Some(-10.0);

    let mut st = NativeState {
        layout: Some(layout),
        ack: Some(true),
        sent: Some(now - 200),
        until: Some(now + 400),
        desired: Some(50),
        ..Default::default()
    };

    restore(&mut st, &device, now, &mut |_| Ok(()), false)
        .expect("manual override restore must park water cleanly");
    assert!(st.until.is_none());
    let overwrote_air = api.recorded_calls().iter().any(|(_, body)| {
        body.as_ref()
            .and_then(|b| b.get("circuit_id"))
            .and_then(|v| v.as_i64())
            == Some(zont.air_circuit_id)
    });
    assert!(
        !overwrote_air,
        "manual override must NOT overwrite the owner's chosen air mode"
    );
}

#[test]
fn downward_pza_modulation_nearest_preset_and_standby_overtemp() {
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_767_225_600 + 8 * 3600; // 10:00 UTC+2 -> goal 24.0
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let api = MockTransport::new(zont.device_id, now, |_, _| Ok(json!({})));
    let mut device = DeviceSession::new(&api, &site, &zont, true);
    device.configuration = Some(cfg);
    device.outside = Some(-20.0); // PzaCurve(-20) = 56.9 -> cap = 56 °C
    device.ch = true;
    device.demand = true;
    device.demand_at = now;
    device.water = 50.0;
    device.water_at = now;
    device.bus = 56.0;
    device.bus_at = now;

    let air_idle = json!({"active": false, "actual_temp": 23.8, "hysteresis": 0.2});
    let air_active = json!({"active": true, "actual_temp": 23.6, "hysteresis": 0.2});
    let boiler_pza56 = json!({"active": true, "target_temp": 56.0});

    // #24.6: RL requests 54 °C while air is idle (anticipatory preheat) with PZA cap 56 °C -> nearest preset <= 56 is 56!
    let (t56, reason) = physical_target_with_prior(
        54,
        Some(54.0),
        &air_idle,
        &boiler_pza56,
        &device,
        None,
        now,
    )
    .expect("nearest preset <= cap");
    assert_eq!(t56, Some(56));
    assert!(reason.is_none());

    // When air is ALREADY active at PZA cap 56 °C, requesting 54 -> 56 holds ZONT's native PZA without redundant lease!
    let (t_hold, _) = physical_target_with_prior(
        54,
        Some(54.0),
        &air_active,
        &boiler_pza56,
        &device,
        None,
        now,
    )
    .expect("no-op when already heating at PZA cap");
    assert_eq!(t_hold, None);

    // #24.3: RL requests 47 °C while boiler is already actively heating at PZA 56 °C -> modulates DOWN to 48 °C!
    let (t48, reason48) = physical_target_with_prior(
        47,
        Some(47.0),
        &air_active,
        &boiler_pza56,
        &device,
        None,
        now,
    )
    .expect("downward modulation");
    assert_eq!(t48, Some(48));
    assert!(reason48.is_none());

    // #24.10: HeatControls band=0.2 respects goal & blocks heat when 1h forecast is already within band
    let slot = now;
    let now_slot = slot + 30;
    let frame = synthetic_live_frame(
        &site,
        &zont,
        slot,
        now_slot,
        goal - 0.1,
        goal,
        true,
        48.0,
        Some(48),
        48.0,
    );
    let ctrl_band = HeatControls {
        revision: 1,
        heat: true,
        pause: true,
        band: 0.2,
    };
    let (jt_blocked, jt_msg) = joint_target_with_prior(
        &frame,
        now_slot,
        goal - 0.1,
        &air_active,
        &boiler_pza56,
        &device,
        &ctrl_band,
        None,
    )
    .expect("joint_target band check");
    assert!(jt_blocked.is_none());
    assert!(jt_msg.is_some());

    // With band=0.0, RL target 48 passes through cleanly!
    let ctrl_open = HeatControls {
        revision: 1,
        heat: true,
        pause: true,
        band: 0.0,
    };
    let (jt_ok, _) = joint_target_with_prior(
        &frame,
        now_slot,
        goal - 0.1,
        &air_active,
        &boiler_pza56,
        &device,
        &ctrl_open,
        None,
    )
    .expect("joint_target open");
    assert_eq!(jt_ok, Some(48));

    // Reject RL v1 frames strictly in select_vote!
    let mut v1_frame = frame.clone();
    v1_frame["heat_shadow"]["dispatch"]["actor"]["version"] = json!(1);
    assert!(
        select_vote(
            &v1_frame,
            now_slot,
            goal - 0.1,
            &zont.supply_presets_c,
            &site,
            &zont
        )
        .is_err()
    );

    // #23.6 strict JSON type validation in recovery_ready & recovery_target
    let bad_recovery = json!({
        "origin": frame["origin"],
        "checked": now_slot - 10,
        "mode": "live",
        "stale": false,
        "warning": "За последние 25 часов есть пропуски. Прогноз приостановлен.",
        "schedule": site.schedule.hourly_target_c.to_vec(),
        "profile": site.schedule.hourly_target_c.to_vec(),
        "air_circuit": zont.air_circuit_id,
        "values": [23.5, -20.0, goal, 21.0],
        "recovery": {
            "ready": true,
            "at": slot,
            "choice": "bad_string_not_int"
        }
    });
    assert!(!recovery_ready(&bad_recovery, now_slot, &site, &zont));
    assert!(
        recovery_target_with_prior(
            &bad_recovery,
            now_slot,
            23.5,
            &air_active,
            &boiler_pza56,
            &device,
            &ctrl_open,
            None,
        )
        .is_err()
    );
}

#[test]
fn multislot_lease_chaining_and_setpoint_mask_for_folder() {
    let dir = temp_dir("multislot");
    let dev_dir = dir.join("100001");
    std::fs::create_dir_all(&dev_dir).unwrap();
    let (site, zont) = synthetic_site_and_zont();
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_48 = *layout.ids.get("48").unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();

    // Start at 10:00:10 local UTC+2, prior lease just expired at 10:00:00!
    let slot = 1_767_225_600 + 8 * 3600;
    let now = slot + 10;
    let goal = site.goal_at(now);

    let mut prior = NativeState {
        enabled: true,
        prepared: true,
        watch_schedule: Some(true),
        pin: Some(0.2),
        boiler: Some(5.0),
        ack: Some(true),
        slot: Some(slot - 600),
        sent: Some(slot - 600),
        until: Some(slot),
        desired: Some(48),
        layout: Some(layout.clone()),
        ..Default::default()
    };
    save_json_atomic(&dir.join("native.json"), &prior).expect("save native.json");

    let mask = setpoint_mask_for_folder(&dev_dir, &site, &zont)
        .expect("mask must be present for device folder under state root");
    assert!(mask.lease_mode_ids.contains(&mode_48));
    assert!(!mask.lease_mode_ids.contains(&zont.normal_mode_id));
    assert_eq!(mask.parked_temp_c, zont.paired_air_park_temp_c);

    let responses = Mutex::new(VecDeque::from(vec![
        // 1. restore() read_circuits -> naturally expired back to normal_mode_id (air_active = true, room 23.7 < 24.0)
        synthetic_v3_devices(&zont, zont.normal_mode_id, goal, true, None, mode_parked, 15.0, false, None, Some(50.0), true, false, goal - 0.3, -10.0),
        // 2. supervise() post-restore fresh read_circuits
        synthetic_v3_devices(&zont, zont.normal_mode_id, goal, true, None, mode_parked, 15.0, false, None, Some(50.0), true, false, goal - 0.3, -10.0),
        // 3. timed_pair_with_prior() pre-send live v3 verification before activating mode_48
        synthetic_v3_devices(&zont, zont.normal_mode_id, goal, true, None, mode_parked, 15.0, false, None, Some(50.0), true, false, goal - 0.3, -10.0),
        // 4. confirm_mode() after activating air & water to mode_48
        synthetic_v3_devices(&zont, mode_48, zont.paired_air_park_temp_c, false, Some(10), mode_48, 48.0, true, Some(10), Some(48.0), true, false, goal - 0.3, -10.0),
    ]));
    let last_v3 = synthetic_v3_devices(
        &zont,
        mode_48,
        zont.paired_air_park_temp_c,
        false,
        Some(10),
        mode_48,
        48.0,
        true,
        Some(10),
        Some(48.0),
        true,
        false,
        goal - 0.3,
        -10.0,
    );
    let dev_resp = synthetic_devices_api(&site, &zont, &cfg, &layout, now, goal - 0.3, -10.0);
    // [P0-NEW-1] load_data still carries stale air_demand=false from during the just-restored parked lease!
    let load_resp = synthetic_load_data_api(&zont, now, goal - 0.3, 45.0, 48.0, true, false, false);
    let api = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            let mut q = responses.lock().unwrap();
            Ok(q.pop_front().unwrap_or_else(|| last_v3.clone()))
        } else if url.ends_with("/load_data") {
            Ok(load_resp.clone())
        } else if url.ends_with("/devices") {
            Ok(dev_resp.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut device = DeviceSession::new(&api, &site, &zont, true);
    device.configuration = Some(cfg);
    device.outside = Some(-10.0);
    device.water = 45.0;
    device.water_at = now;
    device.bus = 48.0;
    device.bus_at = slot - 5;
    device.demand = true;
    device.demand_at = slot - 5;

    let frame = synthetic_live_frame(
        &site,
        &zont,
        slot,
        now,
        goal - 0.3,
        goal,
        true,
        48.0,
        Some(48),
        48.0,
    );
    let ctrl = HeatControls {
        revision: 1,
        heat: true,
        pause: true,
        band: 0.0,
    };
    let chained = supervise(
        &mut prior,
        &mut device,
        now,
        &mut || Ok(frame.clone()),
        &mut |_| Ok(()),
        &mut |_| Ok(()),
        true,
        false,
        Some(&ctrl),
        &mut || true,
    )
    .expect("same-tick chaining supervise");
    assert!(chained, "supervise must handle expired lease and chain new slot cleanly");
    assert_eq!(prior.desired, Some(48));
    assert!(
        prior.until.is_some_and(|u| u > now),
        "expected chained lease until > now; got msg={:?} link={:?} until={:?}",
        prior.message,
        prior.link,
        prior.until
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn supervisor_corrupt_config_resilience_dhw_escalation_and_sleep_cadence() {
    let dir = temp_dir("supervisor");
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_767_225_600 + 8 * 3600;
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();

    // 1. Adaptive sleep cadence: 60s idle vs 15s when active lease approaches final 15s!
    assert_eq!(
        regulator_sleep_duration(&dir, Duration::from_secs(0), now),
        Duration::from_secs(60)
    );
    let mut near_end = NativeState {
        layout: Some(layout.clone()),
        until: Some(now + 10),
        ..Default::default()
    };
    save_json_atomic(&dir.join("native.json"), &near_end).expect("save near_end");
    assert_eq!(
        regulator_sleep_duration(&dir, Duration::from_secs(0), now),
        Duration::from_secs(15)
    );

    // 2. #23.4/#23.5: Corrupt automation.json & control-options.json must NOT prevent restore_only!
    std::fs::write(dir.join("automation.json"), b"{corrupt json").unwrap();
    std::fs::write(dir.join("control-options.json"), b"{corrupt json").unwrap();
    near_end.until = Some(now - 5);
    near_end.sent = Some(now - 605);
    near_end.desired = Some(48);
    near_end.ack = Some(true);
    save_json_atomic(&dir.join("native.json"), &near_end).expect("save expired");

    let v3_returned = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        true,
        None,
        mode_parked,
        15.0,
        false,
        None,
        Some(50.0),
        true,
        false,
        goal - 0.3,
        -10.0,
    );
    let dev_resp = synthetic_devices_api(&site, &zont, &cfg, &layout, now, goal - 0.3, -10.0);
    let api_restore = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_returned.clone())
        } else {
            Ok(dev_resp.clone())
        }
    });
    let res = restore_only(&dir, &site, &zont, now, &api_restore)
        .expect("restore_only must survive corrupt automation/control-options");
    assert_eq!(res["fault"], false);
    let reloaded = NativeState::read(&dir).expect("reload native");
    assert!(
        reloaded.until.is_none(),
        "expired lease must be cleared despite corrupt configs"
    );

    // 3. DHW priority: clean configs, DHW active while idle -> non-fault grace
    save_json_atomic(&dir.join("automation.json"), &json!(true)).unwrap();
    save_json_atomic(
        &dir.join("control-options.json"),
        &json!({"revision": 1, "heat": true, "pause": true, "band": 0.0}),
    )
    .unwrap();
    let v3_dhw = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        false,
        None,
        zont.normal_mode_id,
        15.0,
        false,
        None,
        Some(55.0),
        false,
        true,
        goal - 0.3,
        -10.0,
    );
    let dev_resp2 = synthetic_devices_api(&site, &zont, &cfg, &layout, now + 100, goal - 0.3, -10.0);
    let load_dhw = synthetic_load_data_api(&zont, now + 100, goal - 0.3, 44.0, 50.0, false, true, false);
    let api_dhw = MockTransport::new(zont.device_id, now + 100, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_dhw.clone())
        } else if url.ends_with("/load_data") {
            Ok(load_dhw.clone())
        } else {
            Ok(dev_resp2.clone())
        }
    });
    let tick1 = supervisor_tick(
        &dir,
        &site,
        &zont,
        now + 100,
        &api_dhw,
        &mut || Ok(json!({})),
        false,
    )
    .expect("DHW tick 1");
    assert_eq!(tick1["fault"], false, "idle DHW must not raise fault");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn zont_backend_trait_implementation() {
    let dir = temp_dir("adapter");
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_767_225_600 + 8 * 3600;
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let v3 = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        true,
        None,
        zont.normal_mode_id,
        15.0,
        false,
        None,
        Some(50.0),
        true,
        false,
        23.4,
        -9.5,
    );
    let dev_resp = synthetic_devices_api(&site, &zont, &cfg, &layout, now, 23.4, -9.5);
    let load_resp = synthetic_load_data_api(&zont, now, 23.4, 46.0, 50.0, true, false, true);
    let api = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3.clone())
        } else if url.ends_with("/load_data") {
            Ok(load_resp.clone())
        } else {
            Ok(dev_resp.clone())
        }
    });
    let mut backend = ZontBackend::new(api, site.clone(), zont.clone(), dir.clone(), dir.clone());
    let caps = backend.capabilities();
    assert!(caps.supports_supply_modulation);
    assert!(caps.supports_pause_override);
    assert!(caps.supports_hardware_lease_timer);
    assert_eq!(caps.supply_presets_c, zont.supply_presets_c);

    let snap = backend.read_snapshot(now).expect("ZontBackend::read_snapshot");
    assert!((snap.room_temp_c - 23.4).abs() < 1e-6);
    assert!((snap.outside_temp_c - (-9.5)).abs() < 1e-6);
    assert!(snap.boiler.central_heating);
    assert!(!snap.boiler.dhw_active);

    let hold = backend
        .apply_command(ActuatorCommand::Hold, 600, now)
        .expect("Hold");
    assert!(!hold.active);

    assert_eq!(
        format_local_minute(site.timezone_offset_hours, now),
        "2026-01-01T10:00+02:00"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn credentials_fallback_channel_paths_bootstrap_duration_and_schedule_match() {
    // 1. LoadCredential: client/token primary + zont-client/zont-token fallback
    let cred_primary = temp_dir("cred_primary");
    std::fs::write(cred_primary.join("client"), "climate-bot@example.com\n").unwrap();
    std::fs::write(cred_primary.join("token"), "test-token-primary\n").unwrap();
    assert!(ZontHttpClient::load_from_credentials(100_001, &cred_primary).is_ok());
    let _ = std::fs::remove_dir_all(&cred_primary);

    let cred_fallback = temp_dir("cred_fallback");
    std::fs::write(cred_fallback.join("zont-client"), "climate-bot@example.com\n").unwrap();
    std::fs::write(cred_fallback.join("zont-token"), "test-token-fallback\n").unwrap();
    assert!(ZontHttpClient::load_from_credentials(100_001, &cred_fallback).is_ok());
    let _ = std::fs::remove_dir_all(&cred_fallback);

    // 2. monitor_channel_paths matches thermal_channel_paths without `/temperature` suffix
    let (site, mut zont) = synthetic_site_and_zont();
    let mon = zont.monitor_channel_paths();
    let th = zont.thermal_channel_paths();
    assert_eq!(mon[0], th.room);
    assert_eq!(mon[1], th.outside);
    assert_eq!(mon[2], th.target);
    assert_eq!(mon[3], th.boiler_room);
    assert_eq!(mon[1], format!("z3k_temperature/{}", zont.outside_sensor_id));
    assert_eq!(
        mon[3],
        format!("z3k_temperature/{}", zont.boiler_room_sensor_id)
    );

    // 3. init_missing_state_files creates missing files and never overwrites corrupt ones
    let fresh = temp_dir("bootstrap_fresh");
    init_missing_state_files(&fresh).expect("init fresh state dir");
    assert_eq!(HeatControls::load(&fresh).unwrap(), HeatControls::default());
    assert!(fresh.join("native.json").is_file());
    std::fs::write(fresh.join("control-options.json"), "{corrupt").unwrap();
    std::fs::write(fresh.join("native.json"), "{corrupt").unwrap();
    init_missing_state_files(&fresh).expect("must not fail or overwrite existing files");
    assert_eq!(
        std::fs::read_to_string(fresh.join("control-options.json")).unwrap(),
        "{corrupt"
    );
    assert_eq!(
        std::fs::read_to_string(fresh.join("native.json")).unwrap(),
        "{corrupt"
    );
    let _ = std::fs::remove_dir_all(&fresh);

    // 4. supervisor_tick on fresh dir without native.json creates native.json; restore_only does not
    let fresh_sup = temp_dir("fresh_sup");
    save_json_atomic(&fresh_sup.join("control-options.json"), &HeatControls::default()).unwrap();
    let now = 1_767_225_600 + 8 * 3600;
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let v3_idle = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        true,
        None,
        *layout.ids.get("0").unwrap(),
        15.0,
        false,
        None,
        Some(50.0),
        true,
        false,
        23.4,
        -10.0,
    );
    let dev_idle = synthetic_devices_api(&site, &zont, &cfg, &layout, now, 23.4, -10.0);
    let load_idle = synthetic_load_data_api(&zont, now, 23.4, 46.0, 50.0, true, false, true);
    let api_ro = MockTransport::new(zont.device_id, now, {
        let v3 = v3_idle.clone();
        let dev = dev_idle.clone();
        let load = load_idle.clone();
        move |url, _| {
            if url == V3_DEVICES {
                Ok(v3.clone())
            } else if url.ends_with("/load_data") {
                Ok(load.clone())
            } else {
                Ok(dev.clone())
            }
        }
    });
    restore_only(&fresh_sup, &site, &zont, now, &api_ro).expect("restore_only on fresh dir");
    assert!(
        !fresh_sup.join("native.json").exists(),
        "restore_only must not create native.json on fresh dir"
    );
    let res_sup = supervisor_tick(
        &fresh_sup,
        &site,
        &zont,
        now,
        &api_ro,
        &mut || Ok(json!({})),
        false,
    )
    .expect("supervisor_tick on fresh dir");
    assert_eq!(res_sup["fault"], false);
    assert!(
        fresh_sup.join("native.json").exists(),
        "normal supervisor_tick must initialize native.json on fresh dir"
    );
    assert!(NativeState::read(&fresh_sup).unwrap().checked.is_some());
    let _ = std::fs::remove_dir_all(&fresh_sup);

    // 5. ZontBackend::apply_command forwards exact duration_mins = ((lease_secs + 59) / 60).clamp(1, 10)
    let dur_dir = temp_dir("apply_duration");
    let mode_48 = *layout.ids.get("48").unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();
    let seeded = NativeState {
        prepared: true,
        air: Some(0.2),
        boiler: Some(5.0),
        layout: Some(layout.clone()),
        ..Default::default()
    };
    save_json_atomic(&dur_dir.join("native.json"), &seeded).unwrap();
    let sent_duration = std::sync::Arc::new(Mutex::new(None::<i64>));
    let sent_duration_ref = std::sync::Arc::clone(&sent_duration);
    let v3_queue = Mutex::new(VecDeque::from(vec![
        synthetic_v3_devices(
            &zont,
            zont.normal_mode_id,
            goal,
            true,
            None,
            mode_parked,
            15.0,
            false,
            None,
            Some(50.0),
            true,
            false,
            goal - 0.3,
            -10.0,
        ),
        synthetic_v3_devices(
            &zont,
            mode_48,
            zont.paired_air_park_temp_c,
            false,
            Some(5),
            mode_48,
            48.0,
            true,
            Some(5),
            Some(48.0),
            true,
            false,
            goal - 0.3,
            -10.0,
        ),
    ]));
    let v3_active = synthetic_v3_devices(
        &zont,
        mode_48,
        zont.paired_air_park_temp_c,
        false,
        Some(5),
        mode_48,
        48.0,
        true,
        Some(5),
        Some(48.0),
        true,
        false,
        goal - 0.3,
        -10.0,
    );
    let api_dur = MockTransport::new(zont.device_id, now, move |url, body| {
        if url.ends_with("/actions/activate") {
            let dur = body.and_then(|b| b.get("duration")).and_then(|v| v.as_i64());
            *sent_duration_ref.lock().unwrap() = dur;
            Ok(json!({"ok": true}))
        } else if url == V3_DEVICES {
            let mut q = v3_queue.lock().unwrap();
            Ok(q.pop_front().unwrap_or_else(|| v3_active.clone()))
        } else if url.ends_with("/load_data") {
            Ok(load_idle.clone())
        } else {
            Ok(dev_idle.clone())
        }
    });
    let mut backend = ZontBackend::new(
        api_dur,
        site.clone(),
        zont.clone(),
        dur_dir.clone(),
        dur_dir.clone(),
    );
    let lease = backend
        .apply_command(ActuatorCommand::Heat { target_c: 48 }, 250, now)
        .expect("apply_command 250s -> 5 min");
    assert_eq!(*sent_duration.lock().unwrap(), Some(5));
    assert_eq!(lease.expires_at, Some(now + 300));
    let _ = std::fs::remove_dir_all(&dur_dir);

    // 6. require_schedule_match=false honors custom schedule in select_vote
    let custom_sched = vec![23.5; 24];
    let vote_frame = json!({
        "origin": format_local_minute(site.timezone_offset_hours, now),
        "checked": now - 5,
        "mode": "live",
        "stale": false,
        "schedule": custom_sched,
        "profile": custom_sched,
        "air_circuit": zont.air_circuit_id,
        "values": [23.4, -10.0, 23.5, 21.0],
        "heat_shadow": {
            "dispatch": {
                "at": now,
                "actor": {
                    "at": now,
                    "version": 2,
                    "heat": true,
                    "supply": 44.0,
                    "water_sent": false
                }
            }
        }
    });
    assert!(
        select_vote(&vote_frame, now, 23.4, &zont.supply_presets_c, &site, &zont).is_err(),
        "require_schedule_match=true must reject non-matching schedule"
    );
    zont.require_schedule_match = false;
    let (_, chosen) = select_vote(&vote_frame, now, 23.4, &zont.supply_presets_c, &site, &zont)
        .expect("require_schedule_match=false must accept valid custom schedule");
    assert_eq!(chosen, 44);
}

#[test]
fn select_vote_accepts_actor_v3_and_rejects_unknown_versions() {
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_767_225_600;
    let sched = site.schedule.hourly_target_c.to_vec();
    let make_frame = |ver: i64| {
        json!({
            "origin": format_local_minute(site.timezone_offset_hours, now),
            "checked": now - 5,
            "mode": "live",
            "stale": false,
            "schedule": sched,
            "profile": sched,
            "air_circuit": zont.air_circuit_id,
            "values": [22.7, -10.0, 23.0, 21.0],
            "heat_shadow": {
                "dispatch": {
                    "at": now,
                    "actor": {
                        "at": now,
                        "version": ver,
                        "heat": true,
                        "supply": 48.0,
                        "rls_gain": 0.85,
                        "rls_bias": -0.04,
                        "water_sent": false
                    }
                }
            }
        })
    };

    let (_, chosen_v3) =
        select_vote(&make_frame(3), now, 22.7, &zont.supply_presets_c, &site, &zont)
            .expect("actor v3 must be accepted by native ZONT dispatcher");
    assert_eq!(chosen_v3, 48);

    assert!(
        select_vote(&make_frame(4), now, 22.7, &zont.supply_presets_c, &site, &zont).is_err(),
        "unknown actor version 4 must be rejected"
    );
    assert!(
        select_vote(&make_frame(1), now, 22.7, &zont.supply_presets_c, &site, &zont).is_err(),
        "legacy actor version 1 must be rejected"
    );
}

#[test]
fn inspect_lease_confirms_stepdown_anticycle_and_boiler_hysteresis_standby() {
    let (site, zont) = synthetic_site_and_zont();
    let sent = 1_767_225_600;
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont)
        .expect("parse_layout")
        .expect("layout");
    let mode_40 = *layout.ids.get("40").expect("preset 40");

    // Step 1 (+21s): residual bus=49 while water=44.4 cools down and w_active=false -> sets mismatch=now (not sent)
    let v3_cool = synthetic_v3_devices(
        &zont,
        mode_40,
        zont.paired_air_park_temp_c,
        false,
        Some(9),
        mode_40,
        40.0,
        false,
        Some(9),
        Some(49.0),
        true,
        false,
        23.6,
        -9.2,
    );
    let api1 = MockTransport::new(zont.device_id, sent + 21, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_cool.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev1 = DeviceSession::new(&api1, &site, &zont, true);
    dev1.configuration = Some(cfg.clone());
    dev1.outside = Some(-9.2);
    dev1.water = 44.4;
    dev1.water_at = sent + 21;
    dev1.bus = 49.0;
    dev1.bus_at = sent + 21;
    dev1.ch = true;

    let mut st = NativeState {
        layout: Some(layout.clone()),
        ack: Some(true),
        boiler: Some(5.0),
        sent: Some(sent),
        until: Some(sent + 600),
        desired: Some(40),
        ..Default::default()
    };
    let (a1, b1, cs1) = read_circuits(&dev1).expect("read_circuits cool");
    inspect_lease(&mut st, &dev1, sent + 21, &a1, &b1, &cs1)
        .expect("initial cooldown mismatch must wait, not alarm immediately");
    assert_eq!(st.mismatch, Some(sent + 21));

    // Step 2 (+141s, 120s since mismatch): water cooled to 37.3, w_active=true, bus=40.0, b_tgt=40.0,
    // boiler temporarily ch=false (Mizudo burner anti-cycling) -> MUST confirm and clear mismatch!
    let v3_anti = synthetic_v3_devices(
        &zont,
        mode_40,
        zont.paired_air_park_temp_c,
        false,
        Some(7),
        mode_40,
        40.0,
        true,
        Some(7),
        Some(40.0),
        false,
        false,
        23.6,
        -9.2,
    );
    let api2 = MockTransport::new(zont.device_id, sent + 141, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_anti.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev2 = DeviceSession::new(&api2, &site, &zont, true);
    dev2.configuration = Some(cfg.clone());
    dev2.outside = Some(-9.2);
    dev2.water = 37.3;
    dev2.water_at = sent + 141;
    dev2.bus = 40.0;
    dev2.bus_at = sent + 141;
    dev2.ch = false;

    let (a2, b2, cs2) = read_circuits(&dev2).expect("read_circuits anticycle");
    inspect_lease(&mut st, &dev2, sent + 141, &a2, &b2, &cs2)
        .expect("bus=40 + b_tgt=40 + w_active=true during anti-cycling must confirm");
    assert_eq!(st.confirmed, Some(sent + 141));
    assert_eq!(st.standby, Some(true));
    assert_eq!(st.mismatch, None);

    // Step 3: Hysteresis standby (boiler=5.0 -> margin=3.0 -> 37.3 >= 37.0) with !w_active & !ch must also stay healthy
    let v3_hyst = synthetic_v3_devices(
        &zont,
        mode_40,
        zont.paired_air_park_temp_c,
        false,
        Some(7),
        mode_40,
        40.0,
        false,
        Some(7),
        Some(40.0),
        false,
        false,
        23.6,
        -9.2,
    );
    let api3 = MockTransport::new(zont.device_id, sent + 160, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_hyst.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev3 = DeviceSession::new(&api3, &site, &zont, true);
    dev3.configuration = Some(cfg);
    dev3.outside = Some(-9.2);
    dev3.water = 37.3;
    dev3.water_at = sent + 160;
    dev3.bus = 40.0;
    dev3.bus_at = sent + 160;
    dev3.ch = false;
    let (a3, b3, cs3) = read_circuits(&dev3).expect("read_circuits hyst");
    inspect_lease(&mut st, &dev3, sent + 160, &a3, &b3, &cs3)
        .expect("water 37.3 within 5C boiler hysteresis below 40C must be standby");
    assert_eq!(st.standby, Some(true));

    // Step 4: True stuck-high bus=49 persisting >=120s MUST still fail closed with Bus confirmation mismatch!
    let mut st_bad = NativeState {
        layout: Some(layout),
        ack: Some(true),
        boiler: Some(5.0),
        sent: Some(sent),
        until: Some(sent + 600),
        desired: Some(40),
        mismatch: Some(sent + 21),
        ..Default::default()
    };
    let err = inspect_lease(&mut st_bad, &dev1, sent + 145, &a1, &b1, &cs1)
        .expect_err("persistent stuck-high bus mismatch >= 120s must fail closed");
    assert!(err.to_string().contains("Bus confirmation mismatch"));
}

#[test]
fn cloud_timeout_late_landing_activate_confirmed_and_permission_revoke_restores() {
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_798_744_830i64;
    let slot = now.div_euclid(600) * 600;
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_48 = *layout.ids.get("48").unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();

    // 1. Reproduce 02:23:01 incident: activate returns CloudTimeout, ZERO retry happens,
    //    then read-only confirm_mode sees mode_48 land on attempt #2 with time_left=10.
    let v3_idle = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        true,
        None,
        mode_parked,
        0.0,
        false,
        None,
        Some(52.0),
        true,
        false,
        23.1,
        -16.0,
    );
    let v3_landed = synthetic_v3_devices(
        &zont,
        mode_48,
        zont.paired_air_park_temp_c,
        false,
        Some(10),
        mode_48,
        48.0,
        true,
        Some(10),
        Some(48.0),
        false,
        false,
        23.1,
        -16.0,
    );
    let activate_calls = std::sync::Arc::new(AtomicU64::new(0));
    let v3_polls = std::sync::Arc::new(AtomicU64::new(0));
    let ac = activate_calls.clone();
    let vp = v3_polls.clone();
    let cfg_c = cfg.clone();
    let z_id = zont.device_id;
    let v3_idle1 = v3_idle.clone();
    let v3_landed1 = v3_landed.clone();
    let api = MockTransport::new(z_id, now, move |url, _| {
        if url.contains("devices") && url.contains("load_io") || url.ends_with("/api/devices") {
            Ok(json!({"ok": true, "devices": [{"id": z_id, "z3k_config": cfg_c}]}))
        } else if url.contains("/actions/activate") {
            ac.fetch_add(1, Ordering::SeqCst);
            Err(ClimateError::CloudTimeout("ZONT declined: timeout".into()))
        } else if url == V3_DEVICES {
            let n = vp.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Pre-send check inside timed_pair_with_prior
                Ok(v3_idle1.clone())
            } else if n == 1 {
                // First confirm_mode poll: transient blip must retry read-only
                Err(ClimateError::TransientHttp("502 Bad Gateway".into()))
            } else if n == 2 {
                // Second confirm_mode poll: not landed yet
                Ok(v3_idle1.clone())
            } else {
                // Third poll (+9s): delayed command landed cleanly!
                Ok(v3_landed1.clone())
            }
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev = DeviceSession::new(&api, &site, &zont, true);
    dev.configuration = Some(cfg.clone());
    dev.outside = Some(-16.0);
    dev.water = 46.0;
    dev.water_at = now;
    dev.bus = 48.0;
    dev.bus_at = now;
    dev.ch = true;
    dev.demand = true;

    let mut st = NativeState {
        enabled: true,
        prepared: true,
        layout: Some(layout.clone()),
        air: Some(0.2),
        boiler: Some(5.0),
        ..Default::default()
    };
    let ok = execute_timed_lease(
        &mut st,
        &dev,
        now,
        slot,
        48,
        mode_48,
        10,
        None,
        &mut || true,
        &mut |_| Ok(()),
    )
    .expect("late-landing activate after CloudTimeout must confirm read-only");
    assert!(ok);
    assert_eq!(
        activate_calls.load(Ordering::SeqCst),
        1,
        "MUST NEVER retry POST /actions/activate"
    );
    assert_eq!(st.ack, Some(true));
    assert_ne!(st.alarm, Some(true));
    assert!(st.until.is_some());

    // 2. If can_send() turns false while confirm_mode waits on a late-landing command,
    //    execute_timed_lease MUST immediately restore native schedule and set enabled=false!
    let restore_calls = std::sync::Arc::new(AtomicU64::new(0));
    let rc = restore_calls.clone();
    let v3_polls2 = std::sync::Arc::new(AtomicU64::new(0));
    let vp2 = v3_polls2.clone();
    let cfg_c2 = cfg.clone();
    let v3_idle2 = v3_idle.clone();
    let v3_landed2 = v3_landed.clone();
    let api2 = MockTransport::new(z_id, now, move |url, _| {
        if url.ends_with("/api/devices") {
            Ok(json!({"ok": true, "devices": [{"id": z_id, "z3k_config": cfg_c2}]}))
        } else if url.contains(&format!("/modes/{mode_48}/actions/activate")) {
            Err(ClimateError::CloudTimeout("ZONT declined: timeout".into()))
        } else if url.contains("/actions/activate") {
            rc.fetch_add(1, Ordering::SeqCst);
            Ok(json!({"ok": true}))
        } else if url == V3_DEVICES {
            let n = vp2.fetch_add(1, Ordering::SeqCst);
            if n == 0 || rc.load(Ordering::SeqCst) > 0 {
                Ok(v3_idle2.clone())
            } else {
                Ok(v3_landed2.clone())
            }
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev2 = DeviceSession::new(&api2, &site, &zont, true);
    dev2.configuration = Some(cfg);
    dev2.outside = Some(-16.0);
    dev2.water = 46.0;
    dev2.water_at = now;
    dev2.bus = 48.0;
    dev2.bus_at = now;
    dev2.ch = true;
    dev2.demand = true;

    let mut st2 = NativeState {
        enabled: true,
        prepared: true,
        layout: Some(layout),
        air: Some(0.2),
        boiler: Some(5.0),
        ..Default::default()
    };
    let mut calls = 0usize;
    execute_timed_lease(
        &mut st2,
        &dev2,
        now,
        slot,
        48,
        mode_48,
        10,
        None,
        &mut || {
            calls += 1;
            calls == 1 // true pre-send, false after confirm_mode (user disabled automation!)
        },
        &mut |_| Ok(()),
    )
    .expect("permission revoke during wait must restore cleanly");
    assert!(!st2.enabled, "enabled must be cleared when user revoked permission");
    assert_eq!(st2.until, None, "restored lease must clear until");
    assert!(restore_calls.load(Ordering::SeqCst) >= 1);
}

#[test]
fn unconfirmed_cloud_timeout_auto_resumes_once_and_circuit_breaks_second() {
    let dir = temp_dir("cloud_timeout_cb");
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_798_744_981i64;
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();
    save_json_atomic(&dir.join("automation.json"), &true).unwrap();
    save_json_atomic(&dir.join("control-options.json"), &HeatControls::default()).unwrap();

    // 1. Active enabled unconfirmed lease hits CloudTimeout (1st in 2h) -> enters 12-min watch with
    //    alarm=false, auto_resume=true, enabled=false, sleep=15s (NOT locked all night!).
    let st = NativeState {
        enabled: true,
        prepared: true,
        layout: Some(layout.clone()),
        air: Some(0.1),
        boiler: Some(5.0),
        desired: Some(48),
        sent: Some(now),
        until: Some(now),
        ack: Some(false),
        alarm: Some(false),
        ..Default::default()
    };
    save_json_atomic(&dir.join("native.json"), &st).unwrap();

    let v3_clean = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        false,
        None,
        mode_parked,
        0.0,
        false,
        None,
        Some(48.0),
        false,
        false,
        23.1,
        -9.1,
    );
    let first_call = std::sync::Arc::new(AtomicU64::new(0));
    let fc = first_call.clone();
    let v3_c = v3_clean.clone();
    let api1 = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            if fc.fetch_add(1, Ordering::SeqCst) < 5 {
                Err(ClimateError::CloudTimeout("ZONT activate timeout (unconfirmed)".into()))
            } else {
                Ok(v3_c.clone())
            }
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut fetch_err = || Err(ClimateError::Validation("unused".into()));
    supervisor_tick(&dir, &site, &zont, now, &api1, &mut fetch_err, false).unwrap();
    let after1 = NativeState::read(&dir).unwrap();
    assert_eq!(after1.alarm, Some(false), "1st cloud timeout in 2h must NOT latch alarm");
    assert_eq!(after1.auto_resume, Some(true));
    assert!(!after1.enabled);
    assert!(after1.until.is_some(), "must hold 12-min watch until sent+720");
    assert_eq!(after1.cloud_timeouts.len(), 1);
    assert_eq!(
        regulator_sleep_duration(&dir, Duration::from_secs(0), now + 10),
        Duration::from_secs(15),
        "unconfirmed watch must tick every 15s"
    );

    // 2. After 12-min clean watch finishes (now + 725), restore clears until; next tick auto-resumes!
    let v3_c2 = v3_clean.clone();
    let api_clean = MockTransport::new(zont.device_id, now + 725, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_c2.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut s_watch = NativeState::read(&dir).unwrap();
    let dev_clean = DeviceSession::new(&api_clean, &site, &zont, true);
    restore(&mut s_watch, &dev_clean, now + 725, &mut |_| Ok(()), false).unwrap();
    assert_eq!(s_watch.until, None);
    assert_eq!(s_watch.auto_resume, Some(true));
    assert_eq!(s_watch.alarm, Some(false));
    save_json_atomic(&dir.join("native.json"), &s_watch).unwrap();

    // Next daemon supervise tick auto-resumes enabled=true (clears auto_resume)
    let mut s_res = NativeState::read(&dir).unwrap();
    let mut dev_res = DeviceSession::new(&api_clean, &site, &zont, true);
    // Stop immediately after auto_resume via a pending check so we don't need full device history
    let _ = supervise(
        &mut s_res,
        &mut dev_res,
        now + 740,
        &mut fetch_err,
        &mut |_| Ok(()),
        &mut |_| Ok(()),
        true,
        false,
        Some(&HeatControls::default()),
        &mut || true,
    );
    assert!(s_res.enabled, "clean post-12m watch must auto-resume enabled=true");
    assert_eq!(s_res.auto_resume, None);

    // 3. 2nd unconfirmed CloudTimeout within 2 hours MUST trip circuit breaker -> hard alarm=true!
    let st2 = NativeState {
        enabled: true,
        prepared: true,
        layout: Some(layout),
        air: Some(0.1),
        boiler: Some(5.0),
        desired: Some(48),
        sent: Some(now + 1200),
        until: Some(now + 1200),
        ack: Some(false),
        alarm: Some(false),
        cloud_timeouts: vec![now],
        ..Default::default()
    };
    save_json_atomic(&dir.join("native.json"), &st2).unwrap();
    let first2 = std::sync::Arc::new(AtomicU64::new(0));
    let f2 = first2.clone();
    let api2 = MockTransport::new(zont.device_id, now + 1200, move |url, _| {
        if url == V3_DEVICES {
            if f2.fetch_add(1, Ordering::SeqCst) < 5 {
                Err(ClimateError::CloudTimeout("ZONT activate timeout (unconfirmed)".into()))
            } else {
                Ok(v3_clean.clone())
            }
        } else {
            Ok(json!({"ok": true}))
        }
    });
    supervisor_tick(&dir, &site, &zont, now + 1200, &api2, &mut fetch_err, false).unwrap();
    let after2 = NativeState::read(&dir).unwrap();
    assert_eq!(
        after2.alarm,
        Some(true),
        "2nd unconfirmed cloud timeout in 2h MUST trip hard alarm"
    );
    assert_eq!(after2.auto_resume, None);
    assert!(!after2.enabled);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn active_lease_transient_read_grace_and_restore_survives_transient_park_error() {
    let dir = temp_dir("lease_grace");
    let (site, zont) = synthetic_site_and_zont();
    let now = 1_798_744_981i64;
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_48 = *layout.ids.get("48").unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();
    save_json_atomic(&dir.join("automation.json"), &true).unwrap();
    save_json_atomic(&dir.join("control-options.json"), &HeatControls::default()).unwrap();

    let st = NativeState {
        enabled: true,
        prepared: true,
        layout: Some(layout.clone()),
        air: Some(0.1),
        boiler: Some(5.0),
        desired: Some(48),
        sent: Some(now - 60),
        until: Some(now + 540),
        confirmed: Some(now - 30),
        ack: Some(true),
        alarm: Some(false),
        ..Default::default()
    };
    save_json_atomic(&dir.join("native.json"), &st).unwrap();

    // 1. Five consecutive TransientHttp blips within 90s during active confirmed lease keep lease
    //    alive & 15s cadence; 6th blip escalates to hard alarm=true.
    let api_down = MockTransport::new(zont.device_id, now, |_, _| {
        Err(ClimateError::TransientHttp("503 Service Unavailable".into()))
    });
    let mut fetch_err = || Err(ClimateError::Validation("unused".into()));
    for step in 1..=5 {
        let t_step = now + ((step - 1) as i64) * 15;
        supervisor_tick(&dir, &site, &zont, t_step, &api_down, &mut fetch_err, false).unwrap();
        let sk = NativeState::read(&dir).unwrap();
        assert_eq!(sk.alarm, Some(false), "blip {step}/5 within 90s must not trip alarm");
        assert!(sk.enabled);
        assert_eq!(sk.lease_read_errs, Some(step));
        assert_eq!(
            regulator_sleep_duration(&dir, Duration::from_secs(0), t_step),
            Duration::from_secs(15)
        );
    }

    supervisor_tick(&dir, &site, &zont, now + 75, &api_down, &mut fetch_err, false).unwrap();
    let s6 = NativeState::read(&dir).unwrap();
    assert_eq!(
        s6.alarm,
        Some(true),
        "6th consecutive transient read error must escalate to hard alarm"
    );
    assert!(!s6.enabled);

    // 2. restore(): TransientHttp on wid park MUST still invoke air restore and run readback loop!
    let v3_active = synthetic_v3_devices(
        &zont,
        mode_48,
        zont.paired_air_park_temp_c,
        false,
        Some(5),
        mode_48,
        48.0,
        true,
        Some(5),
        Some(48.0),
        true,
        false,
        23.1,
        -9.1,
    );
    let v3_restored = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        false,
        None,
        mode_parked,
        0.0,
        false,
        None,
        Some(48.0),
        false,
        false,
        23.1,
        -9.1,
    );
    let air_restored_called = std::sync::Arc::new(AtomicU64::new(0));
    let arc = air_restored_called.clone();
    let air_cid = zont.air_circuit_id;
    let wid = layout.wid;
    let api_restore = MockTransport::new(zont.device_id, now, move |url, body| {
        if url.contains("/actions/activate") {
            let cid = body
                .and_then(|b| b.get("circuit_id"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            if cid == wid {
                return Err(ClimateError::TransientHttp("cloud timeout parking wid".into()));
            }
            if cid == air_cid {
                arc.fetch_add(1, Ordering::SeqCst);
            }
            Ok(json!({"ok": true}))
        } else if url == V3_DEVICES {
            if arc.load(Ordering::SeqCst) > 0 {
                Ok(v3_restored.clone())
            } else {
                Ok(v3_active.clone())
            }
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let dev_r = DeviceSession::new(&api_restore, &site, &zont, true);
    let mut s_r = NativeState {
        enabled: true,
        prepared: true,
        layout: Some(layout),
        air: Some(0.1),
        boiler: Some(5.0),
        desired: Some(48),
        sent: Some(now - 60),
        until: Some(now + 540),
        ack: Some(true),
        ..Default::default()
    };
    restore(&mut s_r, &dev_r, now, &mut |_| Ok(()), false)
        .expect("restore must continue to air circuit even if wid park hits TransientHttp");
    assert_eq!(air_restored_called.load(Ordering::SeqCst), 1);
    assert_eq!(s_r.until, None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn standby_wakeup_after_3min_allows_bus_propagation_and_still_aborts_if_stuck() {
    let (site, zont) = synthetic_site_and_zont();
    let sent = 1_767_225_600 + 8 * 3600;
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).expect("layout").expect("water layout");
    let mode_44 = layout.ids["44"];

    // 1. Lease steps down 50 -> 44°C while residual water cools 50 -> 42.5°C inside 5°C hysteresis
    //    for 6 minutes (`!w_active && !ch`, stale OpenTherm `bus = 54.0` from prior cycle).
    let v3_standby = synthetic_v3_devices(
        &zont,
        mode_44,
        zont.paired_air_park_temp_c,
        false,
        Some(5),
        mode_44,
        44.0,
        false,
        Some(5),
        Some(54.0),
        false,
        false,
        23.8,
        -15.7,
    );
    let api_sb = MockTransport::new(zont.device_id, sent + 300, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_standby.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev_sb = DeviceSession::new(&api_sb, &site, &zont, true);
    dev_sb.configuration = Some(cfg.clone());
    dev_sb.outside = Some(-15.7);
    dev_sb.water = 43.0;
    dev_sb.water_at = sent + 300;
    dev_sb.bus = 54.0;
    dev_sb.bus_at = sent + 300;
    dev_sb.ch = false;

    let mut st = NativeState {
        enabled: true,
        prepared: true,
        layout: Some(layout.clone()),
        ack: Some(true),
        boiler: Some(5.0),
        sent: Some(sent),
        until: Some(sent + 600),
        desired: Some(44),
        ..Default::default()
    };
    let (a_sb, b_sb, cs_sb) = read_circuits(&dev_sb).expect("read standby");
    inspect_lease(&mut st, &dev_sb, sent + 300, &a_sb, &b_sb, &cs_sb)
        .expect("warm-water hysteresis standby must stay healthy");
    assert_eq!(st.standby, Some(true));
    assert_eq!(st.standby_at, Some(sent + 300));
    assert_eq!(st.confirmed, None);
    assert_eq!(st.mismatch, None);

    // 2. At sent + 418s (> 180s!), water cools to 42.0°C and ZONT flips `w_active = true` while
    //    OpenTherm `bus` still lags 1 poll behind at stale 54.0°C. Must NOT trip 0-second abort!
    let v3_wake = synthetic_v3_devices(
        &zont,
        mode_44,
        zont.paired_air_park_temp_c,
        false,
        Some(3),
        mode_44,
        44.0,
        true,
        Some(3),
        Some(54.0),
        false,
        false,
        23.8,
        -15.7,
    );
    let api_wk = MockTransport::new(zont.device_id, sent + 418, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_wake.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev_wk = DeviceSession::new(&api_wk, &site, &zont, true);
    dev_wk.configuration = Some(cfg.clone());
    dev_wk.outside = Some(-15.7);
    dev_wk.water = 42.0;
    dev_wk.water_at = sent + 418;
    dev_wk.bus = 54.0;
    dev_wk.bus_at = sent + 418;
    dev_wk.ch = false;

    let (a_wk, b_wk, cs_wk) = read_circuits(&dev_wk).expect("read wake");
    inspect_lease(&mut st, &dev_wk, sent + 418, &a_wk, &b_wk, &cs_wk)
        .expect("standby wake-up after >3 min must get 120s bus propagation grace");
    assert_eq!(st.mismatch, Some(sent + 418));
    assert_eq!(st.confirmed, None);

    // 3. On the next poll (+17s), OpenTherm refreshes to 44.0°C -> lease confirms cleanly!
    let mut st_ok = st.clone();
    let v3_conf = synthetic_v3_devices(
        &zont,
        mode_44,
        zont.paired_air_park_temp_c,
        false,
        Some(3),
        mode_44,
        44.0,
        true,
        Some(3),
        Some(44.0),
        true,
        false,
        23.8,
        -15.7,
    );
    let api_ok = MockTransport::new(zont.device_id, sent + 435, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_conf.clone())
        } else {
            Ok(json!({"ok": true}))
        }
    });
    let mut dev_ok = DeviceSession::new(&api_ok, &site, &zont, true);
    dev_ok.configuration = Some(cfg);
    dev_ok.outside = Some(-15.7);
    dev_ok.water = 42.0;
    dev_ok.water_at = sent + 435;
    dev_ok.bus = 44.0;
    dev_ok.bus_at = sent + 435;
    dev_ok.ch = true;
    let (a_ok, b_ok, cs_ok) = read_circuits(&dev_ok).expect("read confirm");
    inspect_lease(&mut st_ok, &dev_ok, sent + 435, &a_ok, &b_ok, &cs_ok)
        .expect("delayed bus=44.0 after standby wake-up must confirm");
    assert_eq!(st_ok.confirmed, Some(sent + 435));
    assert_eq!(st_ok.mismatch, None);

    // 4. If bus truly stays stuck at 54.0°C for >= 120s after wake-up, MUST still fail closed + log diagnostic!
    let err = inspect_lease(&mut st, &dev_wk, sent + 540, &a_wk, &b_wk, &cs_wk)
        .expect_err("persistent stuck bus >= 120s after standby wake-up must fail closed");
    assert!(err.to_string().contains("Bus confirmation mismatch"));
    let diag = st.diagnostic.as_deref().unwrap_or("");
    assert!(
        diag.contains("bus=54.0") && diag.contains("target=44"),
        "diagnostic must record exact mismatch telemetry, got: {diag}"
    );
}

#[test]
fn active_lease_preserves_telemetry_unaligned_is_transient_and_preemptive_pause_works() {
    let dir = temp_dir("wave1_safety");
    let (site, zont) = synthetic_site_and_zont();
    let slot = 1_767_225_600 + 19 * 3600;
    let now = slot + 30;
    let goal = site.goal_at(now);
    let cfg = synthetic_water_config(&site, &zont);
    let layout = parse_layout(&cfg, &zont).unwrap().unwrap();
    let mode_48 = *layout.ids.get("48").unwrap();
    let mode_parked = *layout.ids.get("0").unwrap();

    // 1. Preemptive pause near cut-in: actual=23.85, target=24.0, hyst=0.2 -> cut-in 23.8 + 0.15 = 23.95 -> returns Some(0)
    let api_noop = MockTransport::new(zont.device_id, now, |_, _| Ok(json!({"ok": true})));
    let mut dev_noop = DeviceSession::new(&api_noop, &site, &zont, true);
    dev_noop.configuration = Some(cfg.clone());
    let air_near_cutin =
        json!({"active": false, "actual_temp": 23.85, "target_temp": 24.0, "hysteresis": 0.2});
    let air_warm =
        json!({"active": false, "actual_temp": 24.20, "target_temp": 24.0, "hysteresis": 0.2});
    let boiler_idle = json!({"active": false, "target_temp": 50.0});
    let (p_pre, r_pre) =
        physical_target_with_prior(0, None, &air_near_cutin, &boiler_idle, &dev_noop, None, now)
            .expect("preemptive pause near cut-in");
    assert_eq!(p_pre, Some(0));
    assert!(r_pre.is_none());
    let (p_warm, r_warm) =
        physical_target_with_prior(0, None, &air_warm, &boiler_idle, &dev_noop, None, now)
            .expect("warm pause no-op");
    assert_eq!(p_warm, None);
    assert_eq!(r_warm.as_deref(), Some("RL выбрал паузу. Запрос уже снят"));

    // 2. Active lease MUST preserve & refresh link, last_received, memory, and boiler_sample (NOT wipe to None)
    let dev_resp = synthetic_devices_api(&site, &zont, &cfg, &layout, now, goal - 0.2, -10.0);
    let load_ok = synthetic_load_data_api(&zont, now, goal - 0.2, 46.5, 48.0, true, false, false);
    let v3_active = synthetic_v3_devices(
        &zont,
        mode_48,
        zont.paired_air_park_temp_c,
        false,
        Some(7),
        mode_48,
        48.0,
        true,
        Some(7),
        Some(48.0),
        true,
        false,
        goal - 0.2,
        -10.0,
    );
    let api_active = MockTransport::new(zont.device_id, now, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_active.clone())
        } else if url.ends_with("load_data") {
            Ok(load_ok.clone())
        } else {
            Ok(dev_resp.clone())
        }
    });
    let mut active_state = NativeState {
        prepared: true,
        enabled: true,
        watch_schedule: Some(true),
        air: Some(0.2),
        boiler: Some(5.0),
        layout: Some(layout.clone()),
        slot: Some(slot),
        desired: Some(48),
        sent: Some(now - 120),
        until: Some(now + 480),
        ack: Some(true),
        confirmed: Some(now - 100),
        ..Default::default()
    };
    let mut dev_act = DeviceSession::new(&api_active, &site, &zont, true);
    let opts = HeatControls::default();
    supervise(
        &mut active_state,
        &mut dev_act,
        now,
        &mut || Ok(json!({})),
        &mut |_| Ok(()),
        &mut |_| Ok(()),
        true,
        false,
        Some(&opts),
        &mut || true,
    )
    .expect("active lease tick");
    assert_eq!(active_state.link.as_deref(), Some("verified"));
    assert_eq!(active_state.last_received, Some(now - 5));
    assert_eq!(active_state.memory, Some(42));
    let bs = active_state
        .boiler_sample
        .as_ref()
        .expect("active lease must preserve & refresh boiler_sample");
    assert_eq!(bs.request, 48.0);
    assert_eq!(bs.flow, 46.5);
    assert!(bs.ch);

    // 3. Single-tick unaligned OpenTherm measurements returns TransientHttp (not hard Validation)
    let dev_resp2 = synthetic_devices_api(&site, &zont, &cfg, &layout, now, goal - 0.2, -10.0);
    let mut load_unaligned =
        synthetic_load_data_api(&zont, now, goal - 0.2, 46.5, 48.0, true, false, false);
    load_unaligned["responses"][0]["z3k_boiler_adapter"][zont.adapter_id.to_string()]["cs"] =
        json!([[now - 12, 48.0]]);
    let api_unaligned = MockTransport::new(zont.device_id, now, move |url, _| {
        if url.ends_with("load_data") {
            Ok(load_unaligned.clone())
        } else {
            Ok(dev_resp2.clone())
        }
    });
    let mut dev_un = DeviceSession::new(&api_unaligned, &site, &zont, true);
    let err = dev_un
        .check(now, false, Some(&layout))
        .expect_err("unaligned OpenTherm must error");
    assert!(
        err.is_transient(),
        "single-tick unaligned OpenTherm must be transient, got: {err:?}"
    );

    // 4. restore_only skips unexpired or <60s-expired lease when main daemon heartbeat is fresh,
    //    but immediately restores when overdue >= 60s (or daemon heartbeat stale).
    save_json_atomic(&dir.join("automation.json"), &json!(true)).unwrap();
    save_json_atomic(&dir.join("control-options.json"), &opts).unwrap();
    save_json_atomic(
        &dir.join("supervisor.json"),
        &json!({ "heartbeat": now - 10, "fault": false, "reason": "OK" }),
    )
    .unwrap();
    let mut active_for_ro = active_state.clone();
    active_for_ro.until = Some(now - 20); // expired only 20s ago while main daemon is alive
    save_json_atomic(&dir.join("native.json"), &active_for_ro).unwrap();

    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_c = std::sync::Arc::clone(&calls);
    let api_zero = MockTransport::new(zont.device_id, now, move |_, _| {
        calls_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(json!({"ok": true}))
    });
    restore_only(&dir, &site, &zont, now, &api_zero).expect("restore_only yields to live daemon");
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "restore_only must not make ZONT calls when main daemon is alive and <60s past expiry"
    );

    // Once overdue >= 60s, restore_only MUST step in and restore immediately!
    let v3_ret = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal,
        true,
        None,
        mode_parked,
        15.0,
        false,
        None,
        Some(48.0),
        true,
        false,
        goal - 0.2,
        -10.0,
    );
    let dev_ret = synthetic_devices_api(&site, &zont, &cfg, &layout, now + 65, goal - 0.2, -10.0);
    let api_overdue = MockTransport::new(zont.device_id, now + 65, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_ret.clone())
        } else {
            Ok(dev_ret.clone())
        }
    });
    restore_only(&dir, &site, &zont, now + 65, &api_overdue)
        .expect("restore_only must restore when overdue >= 60s");
    let reloaded = NativeState::read(&dir).expect("reload native after overdue restore");
    assert!(reloaded.until.is_none());
    // restore_only MUST NOT spoof main daemon heartbeat in supervisor.json!
    let sup_after: Value =
        climate_core::config::read_json_opt(&dir.join("supervisor.json"))
            .unwrap()
            .unwrap();
    assert_eq!(
        sup_after.get("heartbeat").and_then(|v| v.as_i64()),
        Some(now - 10),
        "restore_only must preserve main daemon heartbeat"
    );
    assert_eq!(
        sup_after.get("restore_heartbeat").and_then(|v| v.as_i64()),
        Some(now + 65),
        "restore_only must record its own restore_heartbeat separately"
    );

    // 4. End-to-end supervisor_tick auto_resume MUST load HeatControls & set direct=true (no Missing options alarm!)
    let mut auto_res_st = NativeState {
        enabled: false,
        prepared: true,
        layout: Some(layout.clone()),
        air: Some(0.2),
        boiler: Some(5.0),
        pin: Some(0.2),
        alarm: Some(false),
        auto_resume: Some(true),
        ..Default::default()
    };
    save_json_atomic(&dir.join("native.json"), &auto_res_st).unwrap();
    // Pick a timestamp inside slot_window_secs (60s into a 600s slot) so supervise reaches options check!
    let t_res = (now / 600) * 600 + 60;
    let goal_res = site.goal_at(t_res);
    let dev_res = synthetic_devices_api(&site, &zont, &cfg, &layout, t_res, goal_res + 0.5, -10.0);
    let ld_res = synthetic_load_data_api(&zont, t_res, goal_res + 0.5, 34.0, 48.0, false, false, false);
    let v3_res = synthetic_v3_devices(
        &zont,
        zont.normal_mode_id,
        goal_res,
        false,
        None,
        mode_parked,
        15.0,
        false,
        None,
        Some(50.0),
        true,
        false,
        goal_res + 0.5,
        -10.0,
    );
    let api_auto_res = MockTransport::new(zont.device_id, t_res, move |url, _| {
        if url == V3_DEVICES {
            Ok(v3_res.clone())
        } else if url.ends_with("load_data") {
            Ok(ld_res.clone())
        } else {
            Ok(dev_res.clone())
        }
    });
    let mut fetch_pause = || {
        Ok(json!({
            "mode": "live",
            "checked": t_res - 10,
            "values": [goal_res + 0.5, -10.0, goal_res, 22.0],
            "heat_shadow": {
                "dispatch": {
                    "at": (t_res / 600) * 600,
                    "band": 0.2,
                    "active": false,
                    "actor": { "at": (t_res / 600) * 600, "version": 3, "heat": false, "supply": null, "observed": true, "residual": 0.0, "water_sent": false },
                    "water_shadow": { "heat": false, "supply": null, "peak": 40.0 }
                }
            }
        }))
    };
    supervisor_tick(&dir, &site, &zont, t_res, &api_auto_res, &mut fetch_pause, false)
        .expect("supervisor_tick auto_resume must succeed");
    let after_res = NativeState::read(&dir).unwrap();
    assert!(
        after_res.enabled,
        "auto_resume must flip enabled=true cleanly; after_res={after_res:?} calls={:?}",
        api_auto_res.recorded_calls().iter().map(|(u, _)| u).collect::<Vec<_>>()
    );
    assert_eq!(after_res.auto_resume, None);
    assert_eq!(
        after_res.alarm,
        Some(false),
        "auto_resume through supervisor_tick must NEVER alarm on Missing options or direct=false"
    );

    // 5. Expired pending request cancels cleanly WITHOUT latching alarm=true
    auto_res_st.auto_resume = None;
    auto_res_st.pending = Some(backend_zont::native::PendingRequest {
        revision: 1,
        action: "start".into(),
        air: None,
        boiler: None,
        at: t_res - 200,
    });
    save_json_atomic(&dir.join("native.json"), &auto_res_st).unwrap();
    let api_noop = MockTransport::new(zont.device_id, t_res, |_, _| Ok(json!({"ok": true})));
    supervisor_tick(&dir, &site, &zont, t_res, &api_noop, &mut fetch_pause, false).unwrap();
    let after_exp = NativeState::read(&dir).unwrap();
    assert!(after_exp.pending.is_none());
    assert_eq!(
        after_exp.alarm,
        Some(false),
        "expired pending request must cancel cleanly without tripping alarm"
    );

    // 6. Unconfirmed lease + explicit user STOP (enabled=false) + transient error MUST NEVER
    // resurrect auto_resume=true or mutate cloud_timeouts (Neon W3 HIGH #2).
    let stopped_unack = NativeState {
        enabled: false,
        prepared: true,
        layout: Some(layout.clone()),
        air: Some(0.2),
        boiler: Some(5.0),
        pin: Some(0.2),
        alarm: Some(false),
        auto_resume: None,
        until: Some(t_res + 500),
        sent: Some(t_res - 100),
        ack: Some(false),
        desired: Some(48),
        cloud_timeouts: vec![t_res - 120],
        ..Default::default()
    };
    save_json_atomic(&dir.join("native.json"), &stopped_unack).unwrap();
    let api_transient = MockTransport::new(zont.device_id, t_res, |_, _| {
        Err(ClimateError::CloudTimeout("simulated cloud timeout".into()))
    });
    supervisor_tick(&dir, &site, &zont, t_res, &api_transient, &mut fetch_pause, false).unwrap();
    let after_stopped = NativeState::read(&dir).unwrap();
    assert!(!after_stopped.enabled);
    assert_eq!(
        after_stopped.auto_resume, None,
        "explicit STOP must never be overridden by auto_resume on transient error"
    );
    assert_eq!(
        after_stopped.cloud_timeouts.len(),
        1,
        "disabled unconfirmed return must not pollute cloud_timeouts into false alarm"
    );
    assert_eq!(after_stopped.returning, Some(true));
    assert_eq!(after_stopped.alarm, Some(false));

    // 7. Per-device history timeout error maps to transient CloudTimeout (Kimi W3 LOW #7).
    let per_dev_timeout = json!({
        "ok": true,
        "responses": [{"ok": false, "device_id": zont.device_id, "error": "timeout"}]
    });
    let hist_err = backend_zont::transport::extract_history_response(
        &per_dev_timeout,
        zont.device_id,
        &["z3k_boiler_adapter"],
    )
    .unwrap_err();
    assert!(
        matches!(hist_err, ClimateError::CloudTimeout(_)) && hist_err.is_transient(),
        "per-device timeout must be transient CloudTimeout, got {hist_err:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
