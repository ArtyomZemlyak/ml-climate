#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]
//! CLI entry point for `ml-climate`: unified daemon, backup restore watchdog,
//! zero-hardware virtual house simulator, smoke check, and microbenchmark.

use backend_sim::{
    default_sim_actor, default_sim_plant, run_simulation, synthetic_winter_weather, SimBackend,
    SimConfig,
};
use backend_zont::config::ZontConfig;
use backend_zont::native::{setpoint_mask_for_folder, NativeState};
use backend_zont::supervisor::{
    effective_air_band, init_missing_state_files, read_schedule, regulator_sleep_duration,
    restore_only, supervisor_tick,
};
use backend_zont::transport::{ReadOnlyTransport, ZontHttpClient, ZontTransport};
use climate_core::config::{
    save_json_atomic, serialize_json_finite, sweep_stale_tmp_files, unix_now, ControllerLock,
    Result, SiteConfig,
};
use climate_core::models::direct_actor::recommend as actor_recommend;
use climate_core::models::dispatch::project as dispatch_project;
use climate_core::models::heat::{
    direct_forecast, load_measurements_window, matrices_base55, matrices_with_horizon, ThermalGrid,
};
use climate_core::models::heat_plan::{compare as heat_compare, relay, state_at};
use climate_core::models::inertia::{plant_step, project_inertia_plan};
use climate_core::models::online_rl::{
    append_retrain_history_atomic, retrain_policy_v3, RetrainConfig, RetrainHistoryEntry,
};
use climate_core::models::recovery;
use climate_core::models::ModelBundle;
use climate_core::weather::load_archived_weather_grid;
use ml_climate::observer::{
    evaluate_sim_snapshot, load_mapping_or_default, rolling_estimate, stale_frame, update_once,
};
use ml_climate::server::{bind_listener, run_server_on_listener, AppContext};
use serde_json::{json, Value};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

#[cfg(unix)]
fn sd_notify(msg: &str) {
    let Some(sock) = env::var_os("NOTIFY_SOCKET") else {
        return;
    };
    if sock.is_empty() {
        return;
    }
    let Ok(dgram) = std::os::unix::net::UnixDatagram::unbound() else {
        return;
    };
    let res = {
        #[cfg(target_os = "linux")]
        {
            use std::os::linux::net::SocketAddrExt;
            use std::os::unix::ffi::OsStrExt;
            let bytes = sock.as_bytes();
            if let Some(rest) = bytes.strip_prefix(b"@") {
                std::os::unix::net::SocketAddr::from_abstract_name(rest)
                    .and_then(|addr| dgram.send_to_addr(msg.as_bytes(), &addr))
            } else {
                dgram.send_to(msg.as_bytes(), PathBuf::from(&sock))
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            dgram.send_to(msg.as_bytes(), PathBuf::from(&sock))
        }
    };
    if let Err(e) = res
        && msg.starts_with("READY=")
    {
        eprintln!("sd_notify READY failed: {e}");
    }
}

#[cfg(not(unix))]
fn sd_notify(_msg: &str) {}

enum DaemonTransport {
    Live(ZontHttpClient),
    ReadOnly(ReadOnlyTransport<ZontHttpClient>),
}

impl ZontTransport for DaemonTransport {
    fn ident(&self) -> i64 {
        match self {
            Self::Live(c) => c.ident(),
            Self::ReadOnly(c) => c.ident(),
        }
    }

    fn call(&self, url: &str, body: Option<&Value>) -> Result<Value> {
        match self {
            Self::Live(c) => c.call(url, body),
            Self::ReadOnly(c) => c.call(url, body),
        }
    }

    fn fetch_history(&self, kinds: &[&str], first: i64, last: i64) -> Result<Value> {
        match self {
            Self::Live(c) => c.fetch_history(kinds, first, last),
            Self::ReadOnly(c) => c.fetch_history(kinds, first, last),
        }
    }

    fn sleep_secs(&self, secs: u64) {
        match self {
            Self::Live(c) => c.sleep_secs(secs),
            Self::ReadOnly(c) => c.sleep_secs(secs),
        }
    }

    fn now_secs(&self) -> i64 {
        match self {
            Self::Live(c) => c.now_secs(),
            Self::ReadOnly(c) => c.now_secs(),
        }
    }
}

fn load_live_client(device_id: i64) -> ZontHttpClient {
    if let Ok(cred_dir) = env::var("CREDENTIALS_DIRECTORY") {
        ZontHttpClient::load_from_credentials(device_id, Path::new(&cred_dir))
            .expect("load ZONT credentials from CREDENTIALS_DIRECTORY")
    } else {
        let c = env::var("ZONT_CLIENT").expect("ZONT_CLIENT or CREDENTIALS_DIRECTORY");
        let t = env::var("ZONT_TOKEN").expect("ZONT_TOKEN or CREDENTIALS_DIRECTORY");
        ZontHttpClient::new(device_id, c, t).expect("initialize ZONT HTTPS client")
    }
}

fn usage() -> ! {
    eprintln!(
        "ml-climate — Predictive Thermal ML/RL Heating Controller\n\
         Usage:\n\
         \tml-climate daemon --config <config.json> [--models <dir>] [--state <dir>] [--assets <dir>] [--port <u16>] [--supervised] [--read-only]\n\
         \tml-climate restore-only --config <config.json> --state <dir>\n\
         \tml-climate retrain [--config <config.json>] [--state <dir>] [--models <dir>] [--days <N>] [--gas-weight <f64>] [--rounds <N>] [--seeds <N>] [--min-improvement <pct>] [--synthetic-demo] [--promote] [--json]\n\
         \tml-climate simulate [--days <N>] [--config <config.json>] [--models <dir>] [--json]\n\
         \tml-climate smoke --config <config.json> [--models <dir>]\n\
         \tml-climate bench --config <config.json> [--models <dir>]"
    );
    std::process::exit(2);
}

fn flag_val(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn load_site(args: &[String], required: bool) -> SiteConfig {
    match flag_val(args, "--config") {
        Some(p) => SiteConfig::load(Path::new(&p)).unwrap_or_else(|e| {
            eprintln!("Failed to load config {p}: {e}");
            std::process::exit(1);
        }),
        None if required => usage(),
        None => SiteConfig::default_sim(),
    }
}

fn synthetic_thermal_window(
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

fn cmd_simulate(args: &[String]) {
    let days: usize = flag_val(args, "--days")
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    let as_json = has_flag(args, "--json");
    let site = load_site(args, false);

    let (plant, actor, weight_source) = if let Some(mdir) = flag_val(args, "--models") {
        let bundle = ModelBundle::load(Path::new(&mdir)).unwrap_or_else(|e| {
            eprintln!("Failed to load models from {mdir}: {e}");
            std::process::exit(1);
        });
        let p = bundle
            .inertia
            .as_ref()
            .map(|i| i.plant.clone())
            .unwrap_or_else(default_sim_plant);
        let a = bundle
            .active_actor()
            .cloned()
            .unwrap_or_else(default_sim_actor);
        (p, a, format!("models:{mdir}"))
    } else {
        (default_sim_plant(), default_sim_actor(), "built-in synthetic defaults".into())
    };

    let air_band = site.safety.default_air_band_c;
    let report = run_simulation(&site, &plant, &actor, days, air_band).unwrap_or_else(|e| {
        eprintln!("Simulation failed: {e}");
        std::process::exit(1);
    });

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        return;
    }

    let b = &report.baseline_thermostat;
    let r = &report.ml_climate_rl;
    println!(
        "ml-climate zero-hardware simulation ({} days, {} steps @ 10 min, band ±{:.1} °C)",
        report.days, report.steps, report.air_band_c
    );
    println!("Site: {} | Weights: {}", site.site_name, weight_source);
    println!("-----------------------------------------------------------------------");
    println!(
        "{:<24} {:>16} {:>16}",
        "Metric", "Thermostat+PZA", "ml-climate RL"
    );
    println!("-----------------------------------------------------------------------");
    println!("{:<24} {:>14.3} °C {:>14.3} °C", "MAE |room - goal|", b.mae_c, r.mae_c);
    println!("{:<24} {:>14.3} °C {:>14.3} °C", "p90 |room - goal|", b.p90_c, r.p90_c);
    println!(
        "{:<24} {:>15.1} % {:>15.1} %",
        "Within ±0.3 °C", b.within_0_3c_pct, r.within_0_3c_pct
    );
    println!(
        "{:<24} {:>15.1} % {:>15.1} %",
        "Within ±0.5 °C", b.within_0_5c_pct, r.within_0_5c_pct
    );
    println!(
        "{:<24} {:>16.2} {:>16.2}",
        "Boiler starts / day", b.starts_per_day, r.starts_per_day
    );
    println!(
        "{:<24} {:>15.1} % {:>15.1} %",
        "Heating duty", b.duty_pct, r.duty_pct
    );
    println!(
        "{:<24} {:>6.2}..{:<6.2} °C {:>6.2}..{:<6.2} °C",
        "Room min..max", b.min_room_c, b.max_room_c, r.min_room_c, r.max_room_c
    );
    println!(
        "{:<24} {:>14.1} °C {:>14.1} °C",
        "Peak boiler flow", b.peak_flow_c, r.peak_flow_c
    );
    println!(
        "{:<24} {:>16.2} {:>16.2}",
        "Gas burn index", b.gas_index, r.gas_index
    );
    println!("-----------------------------------------------------------------------");
    println!(
        "RL leases issued: {} | ML safety vetoes: {} | Mean compute: {:.1} us/step",
        r.rl_commands, r.ml_vetoes, report.mean_inference_us
    );
}

fn cmd_smoke(args: &[String]) {
    let site = load_site(args, true);
    let t0 = Instant::now();
    let models = flag_val(args, "--models").map(|dir| {
        ModelBundle::load(Path::new(&dir)).unwrap_or_else(|e| {
            eprintln!("Failed to load models from {dir}: {e}");
            std::process::exit(1);
        })
    });
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let default_plant = default_sim_plant();
    let default_actor = default_sim_actor();
    let plant = models
        .as_ref()
        .and_then(|m| m.inertia.as_ref().map(|i| &i.plant))
        .unwrap_or(&default_plant);
    let actor = models
        .as_ref()
        .and_then(|m| m.active_actor())
        .unwrap_or(&default_actor);

    let (stamps, z, w, weather_ts) = synthetic_thermal_window(&site, false);
    let stamp = *stamps.last().unwrap();
    let mut times_ms = Vec::with_capacity(25);
    for _ in 0..25 {
        let s = Instant::now();
        let disp = dispatch_project(
            plant,
            &z,
            &w,
            stamp,
            site.safety.default_air_band_c,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            &site.pza_curve,
        );
        assert!(matches!(
            disp,
            climate_core::models::dispatch::DispatchOutput::Ready { .. }
        ));
        let vote = actor_recommend(
            &z,
            &w,
            stamp,
            actor,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            Some(&stamps),
            Some(&weather_ts),
        );
        assert!(matches!(
            vote,
            climate_core::models::direct_actor::ActorDecision::Vote { .. }
        ));
        times_ms.push(s.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(f64::total_cmp);

    let (g_stamps, g_z, g_w, _) = synthetic_thermal_window(&site, true);
    let t_rec = Instant::now();
    let rec = recovery::calculate(
        &g_stamps,
        &g_z,
        &g_w,
        plant,
        actor,
        site.safety.default_air_band_c,
        &site.safety,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
        &site.pza_curve,
    )
    .expect("recovery");
    let rec_ms = t_rec.elapsed().as_secs_f64() * 1000.0;

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "ok": true,
            "site": site.site_name,
            "model_load_ms": (load_ms * 100.0).round() / 100.0,
            "dispatch_rl_median_ms": (times_ms[12] * 1000.0).round() / 1000.0,
            "dispatch_rl_p95_ms": (times_ms[23] * 1000.0).round() / 1000.0,
            "recovery_16corner_ms": (rec_ms * 1000.0).round() / 1000.0,
            "recovery_complete": rec.complete,
            "recovery_gap_bins": rec.gap_bins,
        }))
        .unwrap()
    );
}

fn cmd_bench(args: &[String]) {
    let site = load_site(args, true);
    let models = flag_val(args, "--models").map(|dir| {
        ModelBundle::load(Path::new(&dir)).unwrap_or_else(|e| {
            eprintln!("Failed to load models from {dir}: {e}");
            std::process::exit(1);
        })
    });
    let default_plant = default_sim_plant();
    let default_actor = default_sim_actor();
    let plant = models
        .as_ref()
        .and_then(|m| m.inertia.as_ref().map(|i| &i.plant))
        .unwrap_or(&default_plant);
    let actor = models
        .as_ref()
        .and_then(|m| m.active_actor())
        .unwrap_or(&default_actor);

    let (stamps, z, w, weather_ts) = synthetic_thermal_window(&site, false);
    let stamp = *stamps.last().unwrap();
    let (g_stamps, g_z, g_w, _) = synthetic_thermal_window(&site, true);

    fn bench_fn<F: FnMut()>(name: &str, iters: usize, mut f: F) {
        for _ in 0..10 {
            f();
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let s = Instant::now();
            f();
            samples.push(s.elapsed().as_secs_f64() * 1_000_000.0);
        }
        samples.sort_by(f64::total_cmp);
        let p50 = samples[iters / 2];
        let p99 = samples[(iters * 99) / 100];
        println!("{name:28} p50 = {p50:8.1} us   p99 = {p99:8.1} us   ({iters} iters)");
    }

    if let Some(ref m) = models {
        if m.climate.is_some() && m.phase6.is_some() && m.replay.is_some() {
            let grid: Vec<i64> = (0..145).map(|i| stamp - ((144 - i) as i64) * 600).collect();
            let matrix: Vec<[f64; 4]> = (0..145)
                .map(|i| {
                    let idx = 72 + i;
                    [z.r[idx], z.air[idx], z.u[idx], z.b[idx]]
                })
                .collect();
            let meteo: Vec<[f64; 5]> = (0..50)
                .map(|i| w[72 + (i * 6).min(w.len() - 73)])
                .collect();
            bench_fn("rolling_estimate", 300, || {
                std::hint::black_box(rolling_estimate(
                    &grid,
                    &matrix,
                    &meteo,
                    Some(site.schedule.hourly_target_c),
                    m,
                    site.timezone_offset_hours,
                ));
            });
        }
        if let Some(direct) = &m.direct {
            bench_fn("direct_ensemble_1_3_6h", 300, || {
                let base55 = matrices_base55(&z, &w, 216);
                for h in [1, 3, 6] {
                    let x = matrices_with_horizon(&base55, &w, 216, h, &site.pza_curve);
                    std::hint::black_box(direct_forecast(
                        direct.try_horizon(h).expect("horizon"),
                        &x,
                        23.4,
                    ));
                }
            });
        }
        if let Some(coef) = &m.plant_coef {
            bench_fn("heat_plan_beam_6h", 300, || {
                let s = state_at(&z, 216);
                let mut goals = [0.0; 36];
                for k in 0..36 {
                    goals[k] = site.goal_at(stamp + 600 * ((k + 1) as i64));
                }
                std::hint::black_box(heat_compare(s, &w[217..253], &goals, coef).unwrap());
            });
        }
    }

    bench_fn("inertia_plan_4store", 300, || {
        std::hint::black_box(project_inertia_plan(
            plant,
            &z,
            &w,
            stamp,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
        ));
    });
    bench_fn("dispatch_64cand_water", 300, || {
        std::hint::black_box(dispatch_project(
            plant,
            &z,
            &w,
            stamp,
            site.safety.default_air_band_c,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            &site.pza_curve,
        ));
    });
    bench_fn("rl_actor_v2_recommend", 1000, || {
        std::hint::black_box(actor_recommend(
            &z,
            &w,
            stamp,
            actor,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            Some(&stamps),
            Some(&weather_ts),
        ));
    });
    bench_fn("recovery_16corner_solver", 100, || {
        std::hint::black_box(recovery::calculate(
            &g_stamps,
            &g_z,
            &g_w,
            plant,
            actor,
            site.safety.default_air_band_c,
            &site.safety,
            &site.schedule.hourly_target_c,
            site.timezone_offset_hours,
            &site.pza_curve,
        ));
    });
}

fn cmd_daemon(args: &[String]) {
    let site = load_site(args, true);
    let state_root = PathBuf::from(flag_val(args, "--state").unwrap_or_else(|| "state".into()));
    let assets_dir = PathBuf::from(flag_val(args, "--assets").unwrap_or_else(|| "web".into()));
    let models_dir = flag_val(args, "--models").map(PathBuf::from);
    let port: u16 = flag_val(args, "--port")
        .and_then(|s| s.parse().ok())
        .unwrap_or(site.http.port);
    let supervised = has_flag(args, "--supervised")
        || env::var("ML_CLIMATE_SUPERVISED").ok().as_deref() == Some("1")
        || env::var("ZONT_SUPERVISED").ok().as_deref() == Some("1");
    let read_only = has_flag(args, "--read-only");

    if site.backend.kind == "sim" {
        let models = models_dir
            .as_ref()
            .and_then(|d| ModelBundle::load(d).ok())
            .map(Arc::new);
        let sim_folder = state_root.join("sim");
        if !read_only {
            let _ = std::fs::create_dir_all(&sim_folder);
        }
        let sim = Arc::new(Mutex::new(
            SimBackend::from_site(site.clone(), unix_now()).expect("init virtual simulator"),
        ));
        let initial_frame = {
            let guard = sim.lock().unwrap_or_else(|p| p.into_inner());
            evaluate_sim_snapshot(&guard, &sim_folder, models.as_deref(), !read_only)
                .unwrap_or_else(|e| json!({ "mode": "live", "warning": e.to_string() }))
        };

        let ctx = Arc::new(AppContext {
            bind_host: site.http.bind_host.clone(),
            site: site.clone(),
            state_root: state_root.clone(),
            live_folder: Some(sim_folder.clone()),
            assets_dir,
            models_dir,
            supervised,
            read_only,
            port,
            latest_state: RwLock::new(initial_frame),
            controller_lock: ControllerLock::for_state_dir(&state_root),
            state_write_lock: Mutex::new(()),
            api_cache: Mutex::default(),
            regulator_wakeup: None,
        });
        let listener = bind_listener(&ctx).expect("bind http server");

        // Advance virtual simulator every 10 seconds in demo mode so the portal updates live.
        let mono_epoch = Instant::now();
        let sim_hb = Arc::new(AtomicU64::new(0));
        {
            let ctx_sim = Arc::clone(&ctx);
            let sim_bg = Arc::clone(&sim);
            let models_bg = models.clone();
            let folder_bg = sim_folder.clone();
            let sim_hb_bg = Arc::clone(&sim_hb);
            std::thread::spawn(move || loop {
                std::thread::sleep(Duration::from_secs(10));
                sim_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
                let frame = {
                    let mut guard = sim_bg.lock().unwrap_or_else(|p| p.into_inner());
                    guard.step_10min(None);
                    evaluate_sim_snapshot(&guard, &folder_bg, models_bg.as_deref(), !read_only)
                };
                if let Ok(fresh) = frame {
                    *ctx_sim
                        .latest_state
                        .write()
                        .unwrap_or_else(|p| p.into_inner()) = fresh;
                }
                sim_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
            });
        }
        sd_notify("READY=1\n");
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(30));
            let elapsed = mono_epoch.elapsed().as_secs();
            if elapsed.saturating_sub(sim_hb.load(Ordering::Relaxed)) <= 120 {
                sd_notify("WATCHDOG=1\n");
            }
        });

        run_server_on_listener(ctx, listener).expect("http server");
        return;
    }

    if site.backend.kind != "zont" {
        eprintln!("Unsupported backend kind: {}", site.backend.kind);
        std::process::exit(2);
    }

    let zont = ZontConfig::from_site_config(&site).unwrap_or_else(|e| {
        eprintln!("Invalid backend.zont configuration: {e}");
        std::process::exit(1);
    });
    let mdir = models_dir.clone().unwrap_or_else(|| {
        eprintln!("--models <dir> is required when backend.kind == \"zont\"");
        std::process::exit(2);
    });
    let loaded_models = ModelBundle::load(&mdir).unwrap_or_else(|e| {
        eprintln!("Failed to load models from {}: {e}", mdir.display());
        std::process::exit(1);
    });
    let missing_forecast = loaded_models.missing_forecast_models();
    if !missing_forecast.is_empty() {
        eprintln!(
            "Incomplete ZONT model directory {}: missing required forecast model(s): {}",
            mdir.display(),
            missing_forecast.join(", ")
        );
        std::process::exit(1);
    }
    let missing_control = loaded_models.missing_control_models();
    if !missing_control.is_empty() {
        eprintln!(
            "Warning: ZONT model directory {} is missing thermal/RL control model(s): {}",
            mdir.display(),
            missing_control.join(", ")
        );
    }
    let folder = state_root.join(zont.device_id.to_string());
    let paths = load_mapping_or_default(&folder, &zont).expect("load channel mapping");

    let controller_lock = ControllerLock::for_state_dir(&state_root);
    if supervised && !read_only {
        let _guard = controller_lock.lock_blocking().unwrap_or_else(|e| {
            eprintln!("Failed to acquire controller lock for startup bootstrap: {e}");
            std::process::exit(1);
        });
        if let Err(e) = init_missing_state_files(&state_root) {
            eprintln!(
                "Failed to initialize missing supervised state files in {}: {e}",
                state_root.display()
            );
            std::process::exit(1);
        }
    }

    let live_client = load_live_client(zont.device_id);
    let client = Arc::new(if read_only {
        DaemonTransport::ReadOnly(ReadOnlyTransport(live_client))
    } else {
        DaemonTransport::Live(live_client)
    });

    let assets_obs = assets_dir.clone();
    let reg_wakeup = Arc::new((Mutex::new(false), Condvar::new()));
    let ctx = Arc::new(AppContext {
        bind_host: site.http.bind_host.clone(),
        site: site.clone(),
        state_root: state_root.clone(),
        live_folder: Some(folder.clone()),
        assets_dir,
        models_dir,
        supervised,
        read_only,
        port,
        latest_state: RwLock::new(json!({
            "mode": "live",
            "warning": "Ожидание первого опроса ZONT.",
        })),
        controller_lock,
        state_write_lock: Mutex::new(()),
        api_cache: Mutex::default(),
        regulator_wakeup: Some(Arc::clone(&reg_wakeup)),
    });

    // Bind HTTP listener BEFORE spawning ZONT/SQLite worker threads so port conflicts fail cleanly.
    let listener = bind_listener(&ctx).expect("bind http server");
    if !read_only {
        let swept = sweep_stale_tmp_files(&state_root, 3600) + sweep_stale_tmp_files(&folder, 3600);
        if swept > 0 {
            eprintln!("Swept {swept} stale .tmp.* staging file(s) at startup");
        }
    }

    let mono_epoch = Instant::now();
    let obs_hb = Arc::new(AtomicU64::new(0));
    let reg_hb = Arc::new(AtomicU64::new(0));
    let reg_active = supervised && !read_only;

    // Observer thread (5-minute aligned schedule; +10s offset in --read-only shadow mode).
    {
        let ctx_obs = Arc::clone(&ctx);
        let client_obs = Arc::clone(&client);
        let mut models_obs = loaded_models;
        let mdir_obs = mdir.clone();
        let mut last_v3_sig: Option<(u64, std::time::SystemTime)> = [
            mdir_obs.join("heat/supply-v3.json"),
            mdir_obs.join("supply-v3.json"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .and_then(|p| std::fs::metadata(p).ok())
        .and_then(|m| m.modified().ok().map(|t| (m.len(), t)));
        let site_obs = site.clone();
        let zont_obs = zont.clone();
        let folder_obs = folder.clone();
        let state_obs = state_root.clone();
        let obs_hb_bg = Arc::clone(&obs_hb);
        std::thread::spawn(move || loop {
            obs_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
            if models_obs.reload_actor_v3_if_changed(&mdir_obs, &mut last_v3_sig) {
                eprintln!(
                    "{} Hot-reloaded actor policy from {} (active v{})",
                    site_obs.format_local_minute(unix_now()),
                    mdir_obs.display(),
                    models_obs.active_actor().map(|a| a.version).unwrap_or(0)
                );
            }
            let profile = read_schedule(&state_obs, &site_obs);
            let next_state = match effective_air_band(&state_obs, &site_obs, Some(&assets_obs)) {
                Ok(air_band) => match update_once(
                    client_obs.as_ref(),
                    &paths,
                    &folder_obs,
                    profile,
                    &models_obs,
                    air_band,
                    &site_obs,
                    &zont_obs,
                    !read_only,
                ) {
                    Ok(fresh) => fresh,
                    Err(e) => {
                        eprintln!("{} Poll {}", site_obs.format_local_minute(unix_now()), e);
                        let prev = ctx_obs
                            .latest_state
                            .read()
                            .unwrap_or_else(|p| p.into_inner())
                            .clone();
                        stale_frame(
                            &prev,
                            "Ошибка опроса. Показания устарели. Следующая попытка через пять минут.",
                        )
                    }
                },
                Err(e) => {
                    eprintln!(
                        "{} native.json error {}",
                        site_obs.format_local_minute(unix_now()),
                        e
                    );
                    let prev = ctx_obs
                        .latest_state
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                        .clone();
                    stale_frame(
                        &prev,
                        "Ошибка чтения native.json. Расчёт приостановлен.",
                    )
                }
            };
            *ctx_obs
                .latest_state
                .write()
                .unwrap_or_else(|p| p.into_inner()) = next_state;
            let now = unix_now();
            obs_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
            let offset = if read_only { 25 } else { 15 };
            let mut rem = (300 - (now - offset).rem_euclid(300)).max(1) as u64;
            while rem > 0 {
                let step = rem.min(30);
                std::thread::sleep(Duration::from_secs(step));
                obs_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
                rem -= step;
            }
        });
    }

    // Regulator thread (adaptive 15s return / 60s start-to-start cadence + instant Condvar UI wakeup;
    // disabled in --read-only).
    if reg_active {
        let ctx_reg = Arc::clone(&ctx);
        let client_reg = Arc::clone(&client);
        let site_reg = site.clone();
        let zont_reg = zont.clone();
        let state_reg = state_root.clone();
        let wake_reg = Arc::clone(&reg_wakeup);
        let reg_hb_bg = Arc::clone(&reg_hb);
        std::thread::spawn(move || loop {
            let started = Instant::now();
            reg_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
            match ctx_reg.controller_lock.lock_blocking() {
                Ok(_guard) => {
                    // Refresh after acquiring controller_lock so waiting behind restore-only does
                    // not eat into the supervisor_tick watchdog budget.
                    reg_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
                    let now = unix_now();
                    let mut fetch_fn = || Ok(ctx_reg.current_status(unix_now()));
                    if let Err(e) = supervisor_tick(
                        &state_reg,
                        &site_reg,
                        &zont_reg,
                        now,
                        client_reg.as_ref(),
                        &mut fetch_fn,
                        false,
                    ) {
                        eprintln!(
                            "{} Regulator tick error: {e}",
                            site_reg.format_local_minute(unix_now())
                        );
                    }
                }
                Err(e) => {
                    eprintln!(
                        "{} Controller lock error: {e}",
                        site_reg.format_local_minute(unix_now())
                    );
                }
            }
            reg_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
            let sleep_dur = regulator_sleep_duration(&state_reg, started.elapsed(), unix_now());
            let deadline = Instant::now() + sleep_dur;
            let (lock, cvar) = &*wake_reg;
            let mut flag = lock.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if *flag {
                    *flag = false;
                    break;
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let step = rem.min(Duration::from_secs(30));
                let (next_flag, _) = cvar
                    .wait_timeout(flag, step)
                    .unwrap_or_else(|p| p.into_inner());
                flag = next_flag;
                reg_hb_bg.store(mono_epoch.elapsed().as_secs(), Ordering::Relaxed);
            }
        });
    } else if supervised && read_only {
        println!("ml-climate running in read-only shadow mode: regulator actuation disabled");
    }

    // Notify systemd readiness and keep watchdog alive ONLY while worker threads make progress.
    // Monotonic elapsed seconds are immune to backward/forward NTP wall-clock adjustments.
    sd_notify("READY=1\n");
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(30));
        let elapsed = mono_epoch.elapsed().as_secs();
        let obs_ok = elapsed.saturating_sub(obs_hb.load(Ordering::Relaxed)) <= 480;
        let reg_ok = !reg_active || elapsed.saturating_sub(reg_hb.load(Ordering::Relaxed)) <= 360;
        if obs_ok && reg_ok {
            sd_notify("WATCHDOG=1\n");
        }
    });

    run_server_on_listener(ctx, listener).expect("http server");
}

fn restore_only_has_pending_lease(state_root: &Path, now: i64) -> bool {
    let native_needs_check = match backend_zont::native::NativeState::read(state_root) {
        Ok(st) => st.until.is_some() || st.returning.unwrap_or(false),
        // Never fast-exit if native.json is unreadable or corrupt; let restore_only report it.
        Err(_) => true,
    };
    if native_needs_check {
        return true;
    }
    match climate_core::config::read_json_opt::<Value>(&state_root.join("supervisor.json")) {
        Ok(Some(v)) => {
            v.get("until").is_some_and(|u| !u.is_null())
                || v.get("late_watch")
                    .and_then(backend_zont::supervisor::val_i64_lenient)
                    .is_some_and(|lw| lw > now)
        }
        Ok(None) => false,
        Err(_) => true,
    }
}

fn cmd_restore_only(args: &[String]) {
    let site = load_site(args, true);
    let state_root = PathBuf::from(flag_val(args, "--state").unwrap_or_else(|| usage()));
    let zont = ZontConfig::from_site_config(&site).unwrap_or_else(|e| {
        eprintln!("Invalid backend.zont configuration: {e}");
        std::process::exit(1);
    });
    // Fast-exit with zero lock contention or credential/network I/O when no lease is active.
    if !restore_only_has_pending_lease(&state_root, unix_now()) {
        return;
    }
    let client = load_live_client(zont.device_id);
    let lock = ControllerLock::for_state_dir(&state_root);
    let _guard = match lock.lock_blocking() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("restore-only lock error: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = restore_only(&state_root, &site, &zont, unix_now(), &client) {
        eprintln!("restore-only supervisor error: {e}");
        std::process::exit(1);
    }
}

fn synthesize_retrain_archive(site: &SiteConfig, days: usize) -> (Vec<i64>, ThermalGrid, Vec<[f64; 5]>) {
    let steps = days.max(12) * 144;
    let start_ts = 1_766_000_000i64 - (1_766_000_000i64 % 600);
    let sim_cfg = SimConfig::from_site_config(site).unwrap_or_default();
    let plant = default_sim_plant();
    let w = synthetic_winter_weather(
        start_ts,
        steps + 48,
        sim_cfg.initial_outside_c,
        site.timezone_offset_hours,
    );

    let mut stamps = Vec::with_capacity(steps);
    let mut r_vec = Vec::with_capacity(steps);
    let mut air_vec = Vec::with_capacity(steps);
    let mut u_vec = Vec::with_capacity(steps);
    let mut b_vec = Vec::with_capacity(steps);
    let mut status_vec = Vec::with_capacity(steps);
    let mut duty_vec = Vec::with_capacity(steps);
    let mut dose_vec = Vec::with_capacity(steps);
    let mut water_vec = Vec::with_capacity(steps);
    let mut cs_vec = Vec::with_capacity(steps);
    let mut call_vec = Vec::with_capacity(steps);
    let mut dhw_vec = Vec::with_capacity(steps);
    let mut lit_vec = Vec::with_capacity(steps);
    let mut pza_vec = Vec::with_capacity(steps);

    let mut r = sim_cfg.initial_room_c;
    let mut bt = sim_cfg.initial_water_c;
    let mut m = [10.0, 10.0, 10.0, 10.0];
    let mut prev = 0.0;
    for i in 0..steps {
        let ts = start_ts + (i as i64) * 600;
        let goal = site.goal_at(ts);
        let pza = site.pza_curve.eval(w[i][0]);
        let cs = pza.floor().clamp(32.0, 62.0);
        let on = relay(r, prev, goal, 0.25);
        let call = if on { 1.0 } else { 0.0 };
        let prev_bt = bt;
        let (r2, m2, bt2, p2) = plant_step(&plant, r, m, bt, prev, call, cs, w[i]);
        let dose = if on {
            (0.8 * bt2 + 0.2 * prev_bt - r).clamp(0.0, 60.0)
        } else {
            0.0
        };
        stamps.push(ts);
        r_vec.push(r);
        air_vec.push(w[i][0]);
        u_vec.push(goal);
        b_vec.push(r + 1.4);
        status_vec.push(call);
        duty_vec.push(call);
        dose_vec.push(dose);
        water_vec.push(bt);
        cs_vec.push(cs);
        call_vec.push(call);
        dhw_vec.push(0.0);
        lit_vec.push(call);
        pza_vec.push(pza);
        r = r2;
        m = m2;
        bt = bt2;
        prev = p2;
    }

    let z = ThermalGrid {
        r: r_vec,
        air: air_vec,
        u: u_vec,
        b: b_vec,
        status: status_vec,
        duty: duty_vec,
        dose: dose_vec,
        water: water_vec,
        cs: cs_vec,
        call: call_vec,
        dhw: dhw_vec,
        lit: lit_vec,
        pza: pza_vec,
    };
    (stamps, z, w)
}

fn cmd_retrain(args: &[String]) {
    let synthetic = has_flag(args, "--synthetic-demo");
    let promote = has_flag(args, "--promote");
    let as_json = has_flag(args, "--json");
    let site = load_site(args, !synthetic);
    let days: usize = flag_val(args, "--days")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if synthetic { 16 } else { 30 });
    let rounds: usize = flag_val(args, "--rounds")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if synthetic { 16 } else { 45 });
    let n_seeds: usize = flag_val(args, "--seeds")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if synthetic { 2 } else { 3 });
    let gas_weight: f64 = flag_val(args, "--gas-weight")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.002);
    let min_improvement: f64 = flag_val(args, "--min-improvement")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);

    let models_dir = flag_val(args, "--models").map(PathBuf::from);
    if promote && models_dir.is_none() {
        eprintln!("--promote requires --models <dir> so supply-v3.json can be written atomically");
        std::process::exit(2);
    }
    let incumbent = if let Some(ref d) = models_dir {
        let bundle = ModelBundle::load(d).unwrap_or_else(|e| {
            eprintln!("Failed to load incumbent models from {}: {e}", d.display());
            std::process::exit(1);
        });
        bundle.active_actor().cloned().unwrap_or_else(|| {
            eprintln!(
                "No valid supply-v2.json or supply-v3.json actor found in {}",
                d.display()
            );
            std::process::exit(1);
        })
    } else {
        default_sim_actor()
    };

    let seed_pool = [479u64, 1831, 5281, 9127, 13337, 27182];
    let presets = if site.backend.kind == "zont" {
        ZontConfig::from_site_config(&site)
            .map(|z| z.supply_presets_c.into_iter().map(|v| v as f64).collect())
            .unwrap_or_else(|_| vec![36.0, 40.0, 44.0, 48.0, 50.0, 56.0])
    } else {
        SimConfig::from_site_config(&site)
            .map(|s| s.supply_presets_c.into_iter().map(|v| v as f64).collect())
            .unwrap_or_else(|_| vec![36.0, 40.0, 44.0, 48.0, 50.0, 56.0])
    };
    let cfg = RetrainConfig {
        rounds: rounds.max(4),
        pop_size: if synthetic { 24 } else { 48 },
        batch_episodes: if synthetic { 8 } else { 16 },
        seeds: seed_pool.into_iter().take(n_seeds.clamp(1, 6)).collect(),
        gas_weight: gas_weight.max(0.0),
        min_improvement_pct: min_improvement,
        max_starts_per_day: 6.2,
        presets,
    };

    let (stamps, z, w, weather_coverage_pct, history_fallback_dir) = if synthetic {
        let (s, grid, wg) = synthesize_retrain_archive(&site, days);
        (s, grid, wg, 100.0, None)
    } else {
        if site.backend.kind != "zont" {
            eprintln!(
                "Live archive retraining requires backend.kind == \"zont\" (got \"{}\"); pass --synthetic-demo to test offline.",
                site.backend.kind
            );
            std::process::exit(2);
        }
        let state_root = PathBuf::from(flag_val(args, "--state").unwrap_or_else(|| usage()));
        let zont = ZontConfig::from_site_config(&site).unwrap_or_else(|e| {
            eprintln!("Invalid backend.zont configuration: {e}");
            std::process::exit(1);
        });
        let folder = state_root.join(zont.device_id.to_string());
        let water_path = NativeState::read(&state_root)
            .ok()
            .and_then(|s| s.layout.map(|l| ZontConfig::water_status_path(l.wid)));
        let mask = setpoint_mask_for_folder(&folder, &site, &zont);
        let end_ts = (unix_now() / 600) * 600;
        let total_steps = days.clamp(6, 90) * 144;
        let (stamps, z) = load_measurements_window(
            &folder,
            end_ts,
            total_steps,
            &zont.thermal_channel_paths(),
            water_path.as_deref(),
            &site.pza_curve,
            mask.as_ref(),
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to load telemetry archive from {}: {e}", folder.display());
            std::process::exit(1);
        });
        // Reconstruct 10-min weather forcing from archived forecast-*.json.gz (fallback to outdoor sensor)
        let (w, cached_steps) = load_archived_weather_grid(&folder, &stamps, &z.air);
        let active_air_bins = z.air.iter().filter(|v| v.is_finite()).count();
        let cov = ((100.0 * (cached_steps as f64) / ((active_air_bins + 36) as f64))
            .min(100.0)
            * 10.0)
            .round()
            / 10.0;
        (stamps, z, w, cov, Some(folder))
    };

    let t0 = Instant::now();
    let (mut report, candidate) = retrain_policy_v3(
        &stamps,
        &z,
        &w,
        &incumbent,
        &site.schedule.hourly_target_c,
        site.timezone_offset_hours,
        &site.pza_curve,
        &cfg,
    )
    .unwrap_or_else(|e| {
        eprintln!("Retraining failed: {e}");
        std::process::exit(1);
    });
    let elapsed_s = t0.elapsed().as_secs_f64();

    // Fail-closed weather coverage gate: refuse to promote a model trained mostly on fallback constant weather
    let weather_ok = synthetic || weather_coverage_pct >= 75.0;
    if report.promoted && !weather_ok {
        report.promoted = false;
        report.gate_reason = format!(
            "Blocked promotion: archived weather coverage {:.1}% < required 75.0% (avoiding constant-weather bias)",
            weather_coverage_pct
        );
    }

    let mut written_path: Option<PathBuf> = None;
    if promote
        && report.promoted
        && let (Some(cand), Some(mdir)) = (candidate.as_ref(), models_dir.as_ref())
    {
        let target = if mdir.join("heat").is_dir() {
            mdir.join("heat/supply-v3.json")
        } else {
            mdir.join("supply-v3.json")
        };
        if target.is_file() {
            let backup = target.with_extension(format!("json.bak.{}", unix_now()));
            let _ = std::fs::copy(&target, &backup);
        }
        if let Err(e) = save_json_atomic(&target, cand) {
            eprintln!("Failed to save promoted model to {}: {e}", target.display());
            std::process::exit(1);
        }
        written_path = Some(target);
    }

    // Record compact retrain audit entry for the Learning UI when running against real telemetry
    if !synthetic {
        let entry = RetrainHistoryEntry {
            at: unix_now(),
            promoted: written_path.is_some(),
            gate_passed: report.promoted,
            promote_requested: promote,
            weather_coverage_pct,
            train_steps: report.train_steps,
            val_days: report.val_days,
            incumbent_mae_c: report.incumbent.mean_mae_c,
            candidate_mae_c: report.candidate.mean_mae_c,
            incumbent_w05_pct: report.incumbent.mean_within_0_5_pct,
            candidate_w05_pct: report.candidate.mean_within_0_5_pct,
            candidate_frost_over25_pct: report.candidate.frost_over25_pct,
            candidate_max_starts_day: report.candidate.max_starts_per_day,
            improvement_pct: report.improvement_pct,
            gate_reason: report.gate_reason.clone(),
        };
        let saved_primary = models_dir
            .as_deref()
            .is_some_and(|mdir| append_retrain_history_atomic(mdir, entry.clone()).is_ok());
        if !saved_primary
            && let Some(ref fdir) = history_fallback_dir
            && let Err(e) = append_retrain_history_atomic(fdir, entry)
        {
            eprintln!(
                "Warning: could not persist retrain-history.json in {}: {e}",
                fdir.display()
            );
        }
    }

    if as_json {
        let payload = json!({
            "elapsed_s": (elapsed_s * 10.0).round() / 10.0,
            "weather_coverage_pct": weather_coverage_pct,
            "promote_requested": promote,
            "written": written_path.as_ref().map(|p| p.display().to_string()),
            "report": report,
        });
        let finite_bytes = serialize_json_finite(&payload).unwrap_or_else(|e| {
            eprintln!("Non-finite value in retrain JSON report: {e}");
            std::process::exit(1);
        });
        let parsed: Value = serde_json::from_slice(&finite_bytes).unwrap();
        println!("{}", serde_json::to_string_pretty(&parsed).unwrap());
        return;
    }

    println!(
        "ml-climate pure-Rust gated RL v3 retrain ({:.1}s | {} train steps | {} val days | weather {:.1}% | {}/{} eligible)",
        elapsed_s,
        report.train_steps,
        report.val_days,
        weather_coverage_pct,
        report.candidates_eligible,
        report.candidates_evaluated
    );
    println!("  Incumbent : MAE={:.4} °C | W±0.5={:.1}% | maxStarts={:.2}/d | frost>25={:.2}% | gas={:.2} | cost={:.5}",
        report.incumbent.mean_mae_c, report.incumbent.mean_within_0_5_pct,
        report.incumbent.max_starts_per_day, report.incumbent.frost_over25_pct,
        report.incumbent.mean_gas_index, report.incumbent.composite_cost);
    println!("  Candidate : MAE={:.4} °C | W±0.5={:.1}% | maxStarts={:.2}/d | frost>25={:.2}% | gas={:.2} | cost={:.5}",
        report.candidate.mean_mae_c, report.candidate.mean_within_0_5_pct,
        report.candidate.max_starts_per_day, report.candidate.frost_over25_pct,
        report.candidate.mean_gas_index, report.candidate.composite_cost);
    println!("  Verdict   : {}", report.gate_reason);
    if let Some(p) = written_path {
        println!("  Promoted  : {}", p.display());
    } else if report.promoted && !promote {
        println!("  Note      : dry-run only; re-run with --promote --models <dir> to install supply-v3.json");
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    match args[1].as_str() {
        "daemon" => cmd_daemon(&args[2..]),
        "restore-only" => cmd_restore_only(&args[2..]),
        "retrain" => cmd_retrain(&args[2..]),
        "simulate" => cmd_simulate(&args[2..]),
        "smoke" => cmd_smoke(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        _ => usage(),
    }
}
