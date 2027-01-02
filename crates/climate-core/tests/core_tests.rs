#![forbid(unsafe_code)]

use climate_core::config::{
    format_local_minute, goal_at, goal_horizon, read_json_opt, save_json_atomic, validate_profile,
    ControllerLock, PzaCurve, SiteConfig, WeatherConfig,
};
use climate_core::controls::HeatControls;
use climate_core::models::direct_actor::{
    recommend as actor_recommend, ActorDecision, ActorModel, FEATURES_V2,
};
use climate_core::models::dispatch::{project as dispatch_project, DispatchOutput};
use climate_core::models::heat::{LinearFit, ThermalGrid};
use climate_core::models::inertia::{project_inertia_plan, PlantFit, DECAY};
use climate_core::models::recovery;
use climate_core::models::ModelBundle;
use climate_core::telemetry::{
    align, boiler_state, open_readonly, query_series, save_points, SetpointMask,
};
use climate_core::weather::{
    open_meteo_url, weather_doc, weather_grid_from_docs, METEO_KEYS, SOLAR_KEY,
};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "ml_climate_core_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp test dir");
    p
}

fn synthetic_plant() -> PlantFit {
    let boiler = LinearFit::from_parts(
        vec![0.0; 11],
        vec![1.0, 20.0, 20.0, 10.0, 10.0, 1.0, 20.0, 1.0, 25.0, 25.0, 20.0],
        vec![0.0, 11.0, 5.0, 0.0, 0.0, 0.0, 0.0, -0.3, -4.5, -0.5, -1.2],
        0.0,
    )
    .expect("valid LinearFit");
    let gain = [
        -0.008,  // baseline drift
        0.0042,  // (air - room) envelope heat loss
        -0.0005, // wind chill
        0.0038,  // 0.5h radiator store
        0.0046,  // 2h wall/air store
        0.0020,  // 6h masonry mass store
        0.0012,  // 12h deep thermal mass
        0.0009,  // SE solar gain
        0.0004,  // NW solar gain
    ];
    PlantFit::from_parts(boiler, gain).expect("valid PlantFit")
}

fn synthetic_actor_v2() -> ActorModel {
    let mut w_ask = vec![0.0; FEATURES_V2.len()];
    w_ask[1] = -1.4; // negative feedback on error
    w_ask[4] = -0.25; // negative feedback on slow store
    w_ask[8] = 0.50; // dwell hysteresis
    w_ask[11] = 1.2; // anticipatory preheat
    let mut w_cap = vec![0.0; FEATURES_V2.len()];
    w_cap[0] = 46.0;
    w_cap[1] = -9.0;
    w_cap[5] = 6.0;
    w_cap[11] = 6.5;
    ActorModel {
        version: 2,
        features: FEATURES_V2.iter().map(|s| (*s).to_string()).collect(),
        weights: vec![w_ask, w_cap],
        coef: vec![0.06, 0.34, 0.06, 0.14, 0.56, 0.10, 0.03],
        limits: Some(vec![30.0, 70.0]),
        step: Some(1),
    }
}

fn synthetic_window(
    site: &SiteConfig,
    with_gap: bool,
) -> (Vec<i64>, ThermalGrid, Vec<[f64; 5]>, Vec<i64>) {
    let stamp = 1_768_453_200i64; // 2026-01-15T05:00:00Z (aligned to 600s)
    let n = 217usize;
    let stamps: Vec<i64> = (0..n).map(|i| stamp - ((n - 1 - i) as i64) * 600).collect();
    let weather_ts: Vec<i64> = (0..n + 36)
        .map(|i| stamps[0] + (i as i64) * 600)
        .collect();
    let mut z = ThermalGrid {
        r: vec![23.4; n],
        air: vec![-16.0; n],
        u: stamps.iter().map(|&t| site.goal_at(t)).collect(),
        b: vec![25.0; n],
        status: vec![1.0; n],
        duty: vec![1.0; n],
        dose: vec![16.5; n],
        water: vec![42.0; n],
        cs: vec![48.0; n],
        call: vec![1.0; n],
        dhw: vec![0.0; n],
        lit: vec![1.0; n],
        pza: vec![site.pza_curve.eval(-16.0); n],
    };
    for i in 0..n {
        let phase = (i as f64) * 0.08;
        z.r[i] = 23.4 + 0.25 * phase.sin();
        z.b[i] = 25.0 + 1.2 * phase.cos();
        z.air[i] = -16.0 + 3.0 * (phase * 0.25).sin();
        z.pza[i] = site.pza_curve.eval(z.air[i]);
        let on = (i % 12) < 5;
        z.status[i] = if on { 1.0 } else { 0.0 };
        z.call[i] = z.status[i];
        z.lit[i] = z.status[i];
        z.duty[i] = if on { 0.85 } else { 0.0 };
        z.water[i] = if on { 46.0 } else { 31.0 };
        z.cs[i] = if on { 48.0 } else { 42.0 };
        z.dose[i] = if on { 22.0 } else { 0.0 };
    }
    if with_gap {
        for i in 120..150 {
            z.r[i] = f64::NAN;
            z.dose[i] = f64::NAN;
            z.status[i] = f64::NAN;
        }
    }
    let w: Vec<[f64; 5]> = (0..n + 36)
        .map(|i| {
            let phase = (i as f64) * 0.04;
            [
                -16.0 + 3.0 * phase.sin(),
                8.5,
                65.0,
                (phase.cos().max(0.0)) * 90.0,
                15.0,
            ]
        })
        .collect();
    (stamps, z, w, weather_ts)
}

#[test]
fn config_example_json_loads_and_validates() {
    let example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("config.example.json");
    let site = SiteConfig::load(&example_path).expect("config.example.json must load cleanly");
    assert_eq!(site.site_name, "Example Nordic House");
    assert_eq!(site.timezone_offset_hours, 2);
    assert!(site.validate().is_ok());

    let mut bad = site.clone();
    bad.safety.room_min_c = 25.0;
    bad.safety.room_max_c = 24.0;
    assert!(bad.validate().is_err(), "room_min >= room_max must fail");

    let mut bad_tz = site.clone();
    bad_tz.timezone_offset_hours = 20;
    assert!(bad_tz.validate().is_err(), "out-of-range timezone must fail");

    let mut bad_lat = site;
    bad_lat.weather.latitude = 95.0;
    assert!(bad_lat.validate().is_err(), "invalid latitude must fail");
}

#[test]
fn schedule_goal_at_horizon_and_timezone_agnostic() {
    let mut sched = [23.0; 24];
    sched[..6].fill(23.0);
    sched[6..22].fill(24.0);
    assert!(validate_profile(&sched).is_ok());

    let mut invalid = sched;
    invalid[12] = 22.25; // not 0.5 °C step
    assert!(validate_profile(&invalid).is_err());

    // 2026-01-01 04:00:00 UTC -> 06:00 local in UTC+2 (24.0), 23:00 prev day in UTC-5 (23.0)
    let ts_utc = 1_767_225_600 + 4 * 3600;
    assert_eq!(format_local_minute(2, ts_utc), "2026-01-01T06:00+02:00");
    assert_eq!(format_local_minute(-5, ts_utc), "2025-12-31T23:00-05:00");
    assert_eq!(goal_at(&sched, 2, ts_utc), 24.0);
    assert_eq!(goal_at(&sched, -5, ts_utc), 23.0);

    let (min_g, max_g) = goal_horizon(&sched, 2, ts_utc);
    assert_eq!(min_g, 24.0);
    assert_eq!(max_g, 24.0);
}

#[test]
fn pza_curve_interpolation_and_clamping() {
    let pza = PzaCurve::default();
    assert!((pza.eval(-40.0) - 64.0).abs() < 1e-9);
    assert!((pza.eval(-10.0) - 50.5).abs() < 1e-9);
    assert!((pza.eval(0.0) - 42.4).abs() < 1e-9);
    // Midpoint between -10 (50.5) and 0 (42.4) -> -5 => 46.45
    assert!((pza.eval(-5.0) - 46.45).abs() < 1e-9);
    // Clamping outside range
    assert!((pza.eval(-60.0) - 64.0).abs() < 1e-9);
    assert!((pza.eval(35.0) - 20.6).abs() < 1e-9);
}

#[test]
fn finite_serializer_rejects_nan_inf_and_atomic_write_succeeds() {
    let dir = temp_dir("atomic");
    let target = dir.join("state.json");
    save_json_atomic(&target, &json!({"ok": true, "temp": 23.5})).expect("save finite json");
    let loaded: Value = read_json_opt(&target).expect("read").expect("exists");
    assert_eq!(loaded["ok"], true);
    assert_eq!(loaded["temp"], 23.5);

    // Non-finite float must be rejected without corrupting existing file
    let bad = vec![1.0_f64, f64::NAN];
    assert!(save_json_atomic(&target, &bad).is_err());
    let still_ok: Value = read_json_opt(&target).expect("read").expect("still intact");
    assert_eq!(still_ok["temp"], 23.5);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn controller_lock_cross_handle_flock() {
    let dir = temp_dir("flock");
    let lock_a = ControllerLock::for_state_dir(&dir);
    let lock_b = ControllerLock::for_state_dir(&dir);
    let guard1 = lock_a.try_lock().expect("first flock must acquire");
    assert!(
        lock_b.try_lock().is_err(),
        "second concurrent handle must be blocked by OS flock"
    );
    drop(guard1);
    let guard2 = lock_b.try_lock().expect("must acquire after drop");
    drop(guard2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn weather_open_meteo_url_and_grid_parsing() {
    let cfg = WeatherConfig {
        latitude: 60.17,
        longitude: 24.94,
        facade_azimuths: [-45, 135],
    };
    let url = open_meteo_url(&cfg, -45, &METEO_KEYS);
    assert!(url.contains("latitude=60.17"));
    assert!(url.contains("longitude=24.94"));
    assert!(url.contains("azimuth=-45"));

    let base_hour = 1_767_225_600i64 / 3600; // 2026-01-01T00:00 UTC in hours
    let n_hours = 36usize;
    let times: Vec<String> = (0..n_hours)
        .map(|i| {
            let ts = (base_hour + i as i64) * 3600;
            format_local_minute(0, ts)[..16].to_string()
        })
        .collect();
    let mk_payload = |solar: f64| {
        let temps: Vec<f64> = (0..n_hours).map(|i| -10.0 + 0.5 * (i as f64)).collect();
        let winds: Vec<f64> = (0..n_hours).map(|i| 6.0 + 0.1 * (i as f64)).collect();
        let clouds: Vec<f64> = vec![45.0; n_hours];
        let rad: Vec<f64> = (0..n_hours).map(|i| solar + 5.0 * (i as f64)).collect();
        json!({
            "utc_offset_seconds": 0,
            "hourly_units": {
                "temperature_2m_previous_day1": "°C",
                "wind_speed_10m_previous_day1": "km/h",
                "cloud_cover_previous_day1": "%",
                "global_tilted_irradiance_previous_day1": "W/m²"
            },
            "hourly": {
                "time": times,
                "temperature_2m_previous_day1": temps,
                "wind_speed_10m_previous_day1": winds,
                "cloud_cover_previous_day1": clouds,
                "global_tilted_irradiance_previous_day1": rad
            }
        })
    };
    let se_raw = mk_payload(20.0);
    let nw_raw = mk_payload(5.0);
    let timeline = vec![base_hour, base_hour + 1, base_hour + 2];
    let se_cols = weather_doc(&se_raw, &METEO_KEYS, &timeline).expect("se weather_doc");
    let nw_cols = weather_doc(&nw_raw, &[SOLAR_KEY], &timeline).expect("nw weather_doc");
    assert!((se_cols[0][0] - (-10.0)).abs() < 1e-9);
    assert!((se_cols[3][0] - 20.0).abs() < 1e-9);
    assert!((nw_cols[0][2] - 15.0).abs() < 1e-9);

    let base_ts = base_hour * 3600;
    let stamps: Vec<i64> = (0..7).map(|i| base_ts + i * 600).collect();
    let stamp = *stamps.last().unwrap();
    let (mat, w_ts) = weather_grid_from_docs(&[se_raw, nw_raw], stamp, &stamps).expect("grid");
    assert_eq!(mat.len(), stamps.len() + 36);
    assert_eq!(w_ts.len(), mat.len());
    assert!((mat[0][0] - (-10.0)).abs() < 1e-9);
    assert!((mat[0][3] - 20.0).abs() < 1e-9);
    assert!((mat[0][4] - 5.0).abs() < 1e-9);
}

#[test]
fn telemetry_sqlite_align_boiler_state_and_mode_id_masking() {
    let dir = temp_dir("telemetry");
    let t0 = 1_767_225_600i64; // 00:00 UTC -> 02:00 UTC+2
    let t1 = t0 + 600;
    let payload = json!({
        "z3k_heating_circuit": {
            "20001": {
                "temperature": [[t0, 23.1], [-600, 23.2]],
                "target_temp": [[t0, 22.0], [-600, 22.0]],
                "mode_id": [[t0, 20101], [-600, 20100]]
            }
        },
        "z3k_boiler_adapter": {
            "8001": {
                "bt": [[t0, 48.0], [-600, 46.5]],
                "s": [[t0, ["ch", "fl"]], [-600, []]],
                "unknown_key": [[t0, 999]]
            }
        }
    });
    save_points(&dir, &payload, t0 - 60, t1 + 60).expect("save_points");

    let db = open_readonly(&dir).expect("open_readonly");
    let grid = vec![t0, t1];
    let target_rows = query_series(&db, "z3k_heating_circuit/20001/target_temp", t0 - 3600, t1)
        .expect("query target");
    let (mut targets, _ages) = align(&target_rows, &grid, 3600);
    assert_eq!(targets, vec![22.0, 22.0]);

    let mut lease_ids = HashSet::new();
    lease_ids.insert(20101);
    let mut schedule = [24.0; 24];
    schedule[2] = 22.8;
    let mask = SetpointMask {
        mode_path: "z3k_heating_circuit/20001/mode_id".into(),
        lease_mode_ids: lease_ids,
        parked_temp_c: 22.0,
        schedule,
        tz_offset_hours: 2,
    };
    mask.apply(&db, &grid, &mut targets).expect("mask.apply");
    // At t0 mode_id == 20101 (lease active) -> synthetic 22.0 masked to schedule[2] = 22.8!
    assert!((targets[0] - 22.8).abs() < 1e-9);
    // At t1 mode_id == 20100 (normal/manual) -> genuine 22.0 MUST NOT be masked!
    assert!((targets[1] - 22.0).abs() < 1e-9);

    let bs_map = boiler_state(&dir, t1).expect("boiler_state");
    let bs = bs_map.get("8001").expect("adapter 8001 present");
    assert_eq!(bs.ch.as_ref().and_then(|r| r.value), Some(0.0));
    assert_eq!(bs.flow.as_ref().and_then(|r| r.value), Some(46.5));
    assert_eq!(bs.heating, Some(false));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn models_dispatch_rl_v2_and_recovery_16corner() {
    let site = SiteConfig::default_sim();
    let plant = synthetic_plant();
    let actor = synthetic_actor_v2();
    let (stamps, z, w, weather_ts) = synthetic_window(&site, false);
    let stamp = *stamps.last().unwrap();

    assert!((DECAY[0] - 0.7165313105737893).abs() < 1e-12);
    assert!((DECAY[3] - 0.9862071167439162).abs() < 1e-12);

    // 1. Inertia plan
    let inertia = project_inertia_plan(
        &plant,
        &z,
        &w,
        stamp,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
    );
    assert!(!inertia.is_blocked(), "inertia plan must not block on clean window");

    // 2. Dispatch Candidate-0 & finite outputs
    let disp = dispatch_project(
        &plant,
        &z,
        &w,
        stamp,
        site.safety.default_air_band_c,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
        &site.pza_curve,
    );
    match disp {
        DispatchOutput::Ready { water_shadow, .. } => {
            assert!(water_shadow.peak.is_finite());
        }
        DispatchOutput::Blocked { blocked } => panic!("unexpected dispatch block: {blocked}"),
    }

    // 3. RL v2 actor recommendation & rejection of legacy v1 schema
    let rec = actor_recommend(
        &z,
        &w,
        stamp,
        &actor,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
        Some(&stamps),
        Some(&weather_ts),
    );
    match rec {
        ActorDecision::Vote {
            version,
            water_sent,
            ..
        } => {
            assert_eq!(version, 2);
            assert!(!water_sent);
        }
        ActorDecision::Blocked { blocked } => panic!("unexpected actor block: {blocked}"),
    }

    let mut bad_v1 = actor.clone();
    bad_v1.version = 1;
    let rec_v1 = actor_recommend(
        &z,
        &w,
        stamp,
        &bad_v1,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
        Some(&stamps),
        Some(&weather_ts),
    );
    assert!(
        matches!(rec_v1, ActorDecision::Blocked { .. }),
        "v1 actor schema must be blocked"
    );

    // 4. 16-corner gap recovery solver
    let (g_stamps, g_z, g_w, _) = synthetic_window(&site, true);
    let recov = recovery::calculate(
        &g_stamps,
        &g_z,
        &g_w,
        &plant,
        &actor,
        site.safety.default_air_band_c,
        &site.safety,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
        &site.pza_curve,
    )
    .expect("16-corner recovery output");
    assert_eq!(recov.gap_bins, 30);
    assert_eq!(recov.complete, 67);
    assert!(recov.peak.is_finite());
    assert!(recov.rl_n > 0 && recov.ml_n > 0);
}

#[test]
fn heat_controls_fail_closed_and_veto_reason() {
    let dir = temp_dir("controls");
    // Missing control-options.json must fail closed!
    assert!(HeatControls::load(&dir).is_err());

    let ctrl = HeatControls {
        revision: 3,
        heat: true,
        pause: false,
        band: 0.2,
    };
    assert!(ctrl.veto_reason(false, 23.0, &json!({})).is_some());
    assert!(
        ctrl.veto_reason(true, 23.0, &json!({})).is_some(),
        "missing forecast with band > 0 must veto"
    );
    assert!(
        ctrl.veto_reason(true, 23.0, &json!({"transition_v1": {"1": {"profile": 22.9}}}))
            .is_some(),
        "delta 0.1 < band 0.2 must veto"
    );
    assert!(
        ctrl.veto_reason(true, 23.0, &json!({"transition_v1": {"1": {"profile": 22.75}}}))
            .is_none(),
        "delta 0.25 >= band 0.2 must allow"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_bundle_detects_missing_production_forecast_models() {
    let dir = temp_dir("partial_models");
    let actor = json!({
        "version": 2,
        "features": FEATURES_V2,
        "weights": [
            [0.0, -4.0, -1.5, 0.0, -1.0, 0.5, 0.0, 0.0, 0.2, -1.0, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [45.0, -8.0, -3.0, -2.0, -2.0, 6.0, 0.5, -0.5, 0.0, -2.0, 1.0, 0.5, 0.2, 0.1, -0.2, 0.0, 0.0, -0.5, -0.5]
        ],
        "coef": [0.0, 0.01, -0.02, 0.01, 0.005, -0.001, 0.001],
        "limits": [30, 70],
        "step": 1
    });
    save_json_atomic(&dir.join("supply-v2.json"), &actor).unwrap();
    let bundle = ModelBundle::load(&dir).expect("partial bundle loads for sim/tools");
    assert_eq!(
        bundle.missing_forecast_models(),
        vec!["climate.json", "phase-6h.json", "replay.json"]
    );
    assert!(bundle.missing_control_models().contains(&"inertia.json"));
    assert!(!bundle.missing_control_models().contains(&"supply-v2.json"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_bundle_prefers_valid_v3_ignores_invalid_v3_and_hot_reloads() {
    let dir = temp_dir("v3_bundle");
    let v2 = json!({
        "version": 2,
        "features": FEATURES_V2,
        "weights": [
            [0.0, -4.0, -1.5, 0.0, -1.0, 0.5, 0.0, 0.0, 0.2, -1.0, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [45.0, -8.0, -3.0, -2.0, -2.0, 6.0, 0.5, -0.5, 0.0, -2.0, 1.0, 0.5, 0.2, 0.1, -0.2, 0.0, 0.0, -0.5, -0.5]
        ],
        "coef": [0.02, 0.27, 0.03, 0.13, 0.51, 0.04, 0.05],
        "limits": [30, 70],
        "step": 1
    });
    save_json_atomic(&dir.join("supply-v2.json"), &v2).unwrap();

    // Invalid supply-v3.json (positive error feedback violates sign barrier) MUST NOT shadow valid v2!
    let mut bad_v3_ask = vec![0.0; 24];
    let mut bad_v3_cap = vec![0.0; 24];
    bad_v3_ask[1] = 2.0; // invalid positive error sign!
    bad_v3_cap[0] = 45.0;
    let bad_v3 = json!({
        "version": 3,
        "features": climate_core::models::online_rl::FEATURES_V3,
        "weights": [bad_v3_ask, bad_v3_cap],
        "coef": [0.02, 0.27, 0.03, 0.13, 0.51, 0.04, 0.05],
        "limits": [30, 70],
        "step": 1
    });
    save_json_atomic(&dir.join("supply-v3.json"), &bad_v3).unwrap();
    let mut bundle = ModelBundle::load(&dir).expect("loads falling back to v2");
    assert_eq!(bundle.active_actor().unwrap().version, 2);
    assert!(bundle.actor_v3.is_none());

    // Write valid supply-v3.json and verify hot-reload swaps atomically
    let mut ok_ask = vec![0.0; 24];
    let mut ok_cap = vec![0.0; 24];
    ok_ask[1] = -1.2;
    ok_ask[2] = -0.4;
    ok_ask[4] = -0.25;
    ok_ask[9] = -0.2;
    ok_ask[19] = 0.4;
    ok_cap[0] = 45.0;
    ok_cap[1] = -8.0;
    ok_cap[2] = -2.0;
    ok_cap[3] = -1.0;
    ok_cap[4] = -1.5;
    ok_cap[5] = 6.0;
    ok_cap[9] = -1.5;
    ok_cap[19] = 6.0;
    let ok_v3 = json!({
        "version": 3,
        "features": climate_core::models::online_rl::FEATURES_V3,
        "weights": [ok_ask, ok_cap],
        "coef": [0.02, 0.27, 0.03, 0.13, 0.51, 0.04, 0.05],
        "limits": [30, 70],
        "step": 1
    });
    std::thread::sleep(std::time::Duration::from_millis(20));
    save_json_atomic(&dir.join("supply-v3.json"), &ok_v3).unwrap();
    let mut last_sig = None;
    assert!(bundle.reload_actor_v3_if_changed(&dir, &mut last_sig));
    assert_eq!(bundle.active_actor().unwrap().version, 3);
    // Repeated check without file change returns false
    assert!(!bundle.reload_actor_v3_if_changed(&dir, &mut last_sig));
    // Removing supply-v3.json cleanly falls back to supply-v2.json
    std::fs::remove_file(dir.join("supply-v3.json")).unwrap();
    assert!(bundle.reload_actor_v3_if_changed(&dir, &mut last_sig));
    assert_eq!(bundle.active_actor().unwrap().version, 2);
    // Re-adding restores v3
    save_json_atomic(&dir.join("supply-v3.json"), &ok_v3).unwrap();
    assert!(bundle.reload_actor_v3_if_changed(&dir, &mut last_sig));
    assert_eq!(bundle.active_actor().unwrap().version, 3);

    // Also verify 16-corner gap recovery end-to-end with v3 actor + OnlinePlantRls
    let site = SiteConfig::default_sim();
    let (g_stamps, g_z, g_w, _) = synthetic_window(&site, true);
    let plant = synthetic_plant();
    let mut rls = climate_core::models::online_rl::OnlinePlantRls::new();
    rls.gain_hat = 0.85;
    let recov = recovery::calculate_with_rls(
        &g_stamps,
        &g_z,
        &g_w,
        &plant,
        bundle.active_actor().unwrap(),
        site.safety.default_air_band_c,
        &site.safety,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
        &site.pza_curve,
        Some(&rls),
    )
    .expect("16-corner recovery with v3 actor");
    assert!(recov.peak.is_finite() && recov.rl_n > 0 && recov.ml_n > 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn telemetry_wal_idempotent_upsert_and_pruning() {
    let dir = temp_dir("wal_prune");
    let now = 1_767_225_600i64;
    let old_ts = now - 200 * 86_400;
    let keep_ts = now - 10 * 86_400;

    // 1. Save points including a NULL -> value transition and unchanged re-write
    climate_core::telemetry::save_flat_points(
        &dir,
        &[
            ("z3k_radio_sensor/1/temperature", old_ts, Some(21.0)),
            ("z3k_radio_sensor/1/temperature", keep_ts, None),
        ],
    )
    .expect("initial save_flat_points");
    climate_core::telemetry::save_flat_points(
        &dir,
        &[
            ("z3k_radio_sensor/1/temperature", old_ts, Some(21.0)),
            ("z3k_radio_sensor/1/temperature", keep_ts, Some(23.5)),
        ],
    )
    .expect("upsert NULL -> val and skip identical");

    let conn = climate_core::telemetry::open_readonly(&dir).expect("open_readonly");
    let pts = climate_core::telemetry::query_series(
        &conn,
        "z3k_radio_sensor/1/temperature",
        old_ts - 60,
        now,
    )
    .expect("query_series");
    assert_eq!(pts.len(), 2);
    assert_eq!(pts[1], (keep_ts, Some(23.5)));
    drop(conn);

    // 2. prune_old_points deletes rows older than 180d and enforces >=90d floor
    let deleted = climate_core::telemetry::prune_old_points(&dir, 180, now).expect("prune points");
    assert_eq!(deleted, 1);
    let conn2 = climate_core::telemetry::open_readonly(&dir).expect("open_readonly2");
    let after = climate_core::telemetry::query_series(
        &conn2,
        "z3k_radio_sensor/1/temperature",
        old_ts - 60,
        now,
    )
    .expect("query_series after prune");
    assert_eq!(after.len(), 1);
    drop(conn2);
    // Asking for keep_days=1 must still enforce >=90d floor so keep_ts (-10d) survives!
    let deleted_floor =
        climate_core::telemetry::prune_old_points(&dir, 1, now).expect("prune floor");
    assert_eq!(deleted_floor, 0);

    // 3. prune_old_forecasts deletes old forecast-<unix_hour>.json.gz beyond keep_days while enforcing >=35d floor
    let now_hr = now.div_euclid(3600);
    std::fs::write(
        dir.join(format!("forecast-{}.json.gz", now_hr - 120 * 24)),
        b"old",
    )
    .unwrap();
    std::fs::write(
        dir.join(format!("forecast-{}.json.gz", now_hr - 20 * 24)),
        b"new",
    )
    .unwrap();
    let pruned_fc = climate_core::weather::prune_old_forecasts(&dir, 95, now);
    assert_eq!(pruned_fc, 1);
    assert!(!dir.join(format!("forecast-{}.json.gz", now_hr - 120 * 24)).exists());
    assert!(dir.join(format!("forecast-{}.json.gz", now_hr - 20 * 24)).exists());
    assert_eq!(climate_core::weather::prune_old_forecasts(&dir, 5, now), 0);

    let _ = std::fs::remove_dir_all(&dir);
}
