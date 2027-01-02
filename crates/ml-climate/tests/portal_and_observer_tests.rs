#![forbid(unsafe_code)]

use backend_sim::{default_sim_plant, SimBackend, SimConfig};
use backend_zont::native::NativeState;
use climate_core::config::{save_json_atomic, unix_now, ControllerLock, SiteConfig};
use ml_climate::observer::{
    chart_forecasts, evaluate_sim_snapshot, score_transfer, stale_frame,
};
use ml_climate::server::{handle_connection, request_allowed, AppContext, CSP_HEADER};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "ml_climate_app_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("create temp test dir");
    p
}

fn send_raw_http(ctx: Arc<AppContext>, raw_request: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    let ctx_s = Arc::clone(&ctx);
    let server_thread = std::thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        handle_connection(&ctx_s, stream);
    });

    let mut client = TcpStream::connect(addr).expect("connect");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("timeout");
    client.write_all(raw_request.as_bytes()).expect("write req");
    let _ = client.shutdown(std::net::Shutdown::Write);

    let mut resp = String::new();
    client.read_to_string(&mut resp).expect("read resp");
    server_thread.join().expect("server thread");
    resp
}

#[test]
fn csrf_and_host_guard_unit() {
    assert!(request_allowed(
        Some("127.0.0.1:8080"),
        Some("http://127.0.0.1:8080"),
        Some("same-origin"),
        "127.0.0.1",
        8080,
        true,
    ));
    // Reject cross-site Origin
    assert!(!request_allowed(
        Some("127.0.0.1:8080"),
        Some("https://evil.example"),
        Some("cross-site"),
        "127.0.0.1",
        8080,
        true,
    ));
    // Reject arbitrary Host
    assert!(!request_allowed(
        Some("evil.example"),
        None,
        None,
        "127.0.0.1",
        8080,
        false,
    ));
}

#[test]
fn live_http_server_status_headers_csrf_read_only_and_flock() {
    let dir = temp_dir("http_server");
    let assets_dir = dir.join("web");
    std::fs::create_dir_all(&assets_dir).unwrap();
    std::fs::write(assets_dir.join("portal.html"), "<html><body>ml-climate</body></html>")
        .unwrap();
    std::fs::write(
        assets_dir.join("schedule.html"),
        "<script>let profile = night();</script>",
    )
    .unwrap();

    let site = SiteConfig::default_sim();
    let now = unix_now();
    save_json_atomic(&dir.join("automation.json"), &json!(false)).unwrap();
    save_json_atomic(
        &dir.join("control-options.json"),
        &json!({"revision": 1, "heat": true, "pause": true, "band": 0.0}),
    )
    .unwrap();
    save_json_atomic(&dir.join("native.json"), &NativeState::default()).unwrap();
    save_json_atomic(
        &dir.join("supervisor.json"),
        &json!({
            "heartbeat": now,
            "fault": false,
            "reason": "OK",
            "device_band": 0.2,
            "band_checked": now
        }),
    )
    .unwrap();

    let initial_status = json!({
        "mode": "live",
        "checked": now,
        "values": [23.4, -10.0, 24.0, 21.0]
    });

    let make_ctx = |read_only: bool, port: u16| -> Arc<AppContext> {
        Arc::new(AppContext {
            site: site.clone(),
            state_root: dir.clone(),
            live_folder: None,
            assets_dir: assets_dir.clone(),
            models_dir: None,
            supervised: true,
            read_only,
            bind_host: "127.0.0.1".into(),
            port,
            latest_state: RwLock::new(initial_status.clone()),
            controller_lock: ControllerLock::for_state_dir(&dir),
            state_write_lock: Mutex::new(()),
            api_cache: Mutex::default(),
            regulator_wakeup: None,
        })
    };

    // 1. GET /api/status returns 200 JSON with strict security headers and injected metadata
    let ctx = make_ctx(false, 8766);
    let resp = send_raw_http(
        Arc::clone(&ctx),
        "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n",
    );
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "resp={resp}");
    assert!(resp.contains("Cache-Control: no-store"));
    assert!(resp.contains("X-Content-Type-Options: nosniff"));
    assert!(resp.contains("Referrer-Policy: no-referrer"));
    assert!(resp.contains(&format!("Content-Security-Policy: {CSP_HEADER}")));
    let body = resp.split("\r\n\r\n").nth(1).expect("http body");
    let parsed: Value = serde_json::from_str(body).expect("valid status JSON");
    assert_eq!(parsed["site_name"], "Example Nordic House");
    assert_eq!(parsed["timezone_offset_hours"], 2);
    assert_eq!(parsed["supervised"], true);
    assert_eq!(parsed["read_only"], false);
    assert_eq!(parsed["backend"], "sim");
    assert_eq!(parsed["automation"]["healthy"], true);

    // 2. GET / serves portal.html and GET /schedule.html injects active schedule
    let root_resp = send_raw_http(
        Arc::clone(&ctx),
        "GET / HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n",
    );
    assert!(root_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(root_resp.contains("ml-climate"));

    let sched_resp = send_raw_http(
        Arc::clone(&ctx),
        "GET /schedule.html HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n",
    );
    assert!(sched_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(
        !sched_resp.contains("let profile = night();"),
        "schedule.html must inject active profile, got: {sched_resp}"
    );
    assert!(sched_resp.contains("let profile = [23.0,"));

    // 2b. GET /api/learning returns 200 OK with finite JSON containing active_policy & history arrays
    let learn_resp = send_raw_http(
        Arc::clone(&ctx),
        "GET /api/learning HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n",
    );
    assert!(
        learn_resp.starts_with("HTTP/1.1 200 OK"),
        "GET /api/learning must succeed, got: {learn_resp}"
    );
    let learn_body = learn_resp.split("\r\n\r\n").nth(1).unwrap_or("");
    let learn_json: Value = serde_json::from_str(learn_body).expect("valid learning json");
    assert!(learn_json.get("rls_history").and_then(|v| v.as_array()).is_some());
    assert!(learn_json.get("retrain_history").and_then(|v| v.as_array()).is_some());
    assert!(learn_json.pointer("/active_policy/version").and_then(|v| v.as_i64()).is_some());
    assert!(learn_json.pointer("/active_policy/features").and_then(|v| v.as_array()).is_some());

    // 2c. GET /api/decisions returns 200 OK with finite JSON containing slots & summary
    let dec_resp = send_raw_http(
        Arc::clone(&ctx),
        "GET /api/decisions HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n",
    );
    assert!(
        dec_resp.starts_with("HTTP/1.1 200 OK"),
        "GET /api/decisions must succeed, got: {dec_resp}"
    );
    let dec_body = dec_resp.split("\r\n\r\n").nth(1).unwrap_or("");
    let dec_json: Value = serde_json::from_str(dec_body).expect("valid decisions json");
    assert!(dec_json.get("slots").and_then(|v| v.as_array()).is_some());
    assert!(dec_json.pointer("/summary/rl_heat_min").and_then(|v| v.as_u64()).is_some());

    // 3. Invalid Host -> 403 Forbidden
    let bad_host = send_raw_http(
        Arc::clone(&ctx),
        "GET /api/status HTTP/1.1\r\nHost: evil.example\r\n\r\n",
    );
    assert!(bad_host.starts_with("HTTP/1.1 403 Forbidden"));

    // 4. Cross-site POST -> 403 Forbidden
    let payload = r#"{"enabled":false}"#;
    let bad_origin = send_raw_http(
        Arc::clone(&ctx),
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            payload
        ),
    );
    assert!(bad_origin.starts_with("HTTP/1.1 403 Forbidden"));

    // 5. Duplicate Content-Length -> 400 Bad Request
    let dup_cl = send_raw_http(
        Arc::clone(&ctx),
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nContent-Length: {}\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            payload.len(),
            payload
        ),
    );
    assert!(dup_cl.starts_with("HTTP/1.1 400 Bad Request"));

    // 6. read_only=true -> POST /api/automation rejected with 409 Conflict
    let ro_ctx = make_ctx(true, 8766);
    let ro_resp = send_raw_http(
        ro_ctx,
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            payload
        ),
    );
    assert!(ro_resp.starts_with("HTTP/1.1 409 Conflict"));

    // 7. OS ControllerLock held -> {"settings":...} and {"native":...} return 409 {"error":"busy"},
    //    while emergency stop ({"enabled":false}) MUST still succeed 200!
    let ext_lock = ControllerLock::for_state_dir(&dir);
    let held_lock = ext_lock.try_lock().expect("acquire external lock");

    let settings_body = r#"{"settings":{"revision":1,"heat":false,"pause":true,"band":0.0}}"#;
    let settings_busy = send_raw_http(
        Arc::clone(&ctx),
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            settings_body.len(),
            settings_body
        ),
    );
    assert!(
        settings_busy.starts_with("HTTP/1.1 409 Conflict")
            && settings_busy.contains(r#""error":"busy""#),
        "settings write while regulator holds flock must return 409 busy, got: {settings_busy}"
    );

    let native_body = r#"{"native":{"revision":0,"action":"stop"}}"#;
    let native_busy = send_raw_http(
        Arc::clone(&ctx),
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            native_body.len(),
            native_body
        ),
    );
    assert!(
        native_busy.starts_with("HTTP/1.1 409 Conflict")
            && native_busy.contains(r#""error":"busy""#),
        "native write while regulator holds flock must return 409 busy, got: {native_busy}"
    );

    let stop_resp = send_raw_http(
        Arc::clone(&ctx),
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            payload
        ),
    );
    assert!(
        stop_resp.starts_with("HTTP/1.1 200 OK"),
        "emergency stop (enabled:false) MUST succeed even while flock is held, got: {stop_resp}"
    );
    drop(held_lock);

    // 8. Once ControllerLock is released, settings update and enabling automation succeed 200 OK
    let settings_ok = send_raw_http(
        Arc::clone(&ctx),
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            settings_body.len(),
            settings_body
        ),
    );
    assert!(
        settings_ok.starts_with("HTTP/1.1 200 OK"),
        "settings write after flock release must succeed, got: {settings_ok}"
    );

    let enable_body = r#"{"enabled":true}"#;
    let enable_ok = send_raw_http(
        Arc::clone(&ctx),
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            enable_body.len(),
            enable_body
        ),
    );
    assert!(
        enable_ok.starts_with("HTTP/1.1 200 OK"),
        "healthy enable must succeed, got: {enable_ok}"
    );
    let stored_auto: bool =
        serde_json::from_str(&std::fs::read_to_string(dir.join("automation.json")).unwrap())
            .expect("automation.json must be boolean");
    assert!(stored_auto);

    // 9. require_schedule_match=false on ZONT honors custom schedule.json on POST /api/automation
    let custom_sched = [23.5f64; 24];
    save_json_atomic(&dir.join("schedule.json"), &custom_sched).unwrap();
    let mut zont_site = site.clone();
    zont_site.backend.kind = "zont".into();
    zont_site.backend.zont = Some(json!({ "require_schedule_match": false }));
    let relaxed_ctx = Arc::new(AppContext {
        site: zont_site,
        state_root: dir.clone(),
        live_folder: None,
        assets_dir: assets_dir.clone(),
        models_dir: None,
        supervised: true,
        read_only: false,
        bind_host: "127.0.0.1".into(),
        port: 8766,
        latest_state: RwLock::new(initial_status.clone()),
        controller_lock: ControllerLock::for_state_dir(&dir),
        state_write_lock: Mutex::new(()),
        api_cache: Mutex::default(),
        regulator_wakeup: None,
    });
    let relaxed_enable = send_raw_http(
        relaxed_ctx,
        &format!(
            "POST /api/automation HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nOrigin: http://127.0.0.1:8766\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            enable_body.len(),
            enable_body
        ),
    );
    assert!(
        relaxed_enable.starts_with("HTTP/1.1 200 OK"),
        "require_schedule_match=false must allow custom schedule, got: {relaxed_enable}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn observer_evaluate_sim_snapshot_and_journal_scoring() {
    let dir = temp_dir("observer");
    let site = SiteConfig::default_sim();
    let plant = default_sim_plant();
    let t0 = 1_767_225_600i64;
    let sim = SimBackend::new(site.clone(), SimConfig::default(), plant, t0);

    // Read-only evaluation (persist_state=false) MUST NOT write online-rl-v1.json or 10min.csv
    let ro_dir = temp_dir("observer_ro");
    let ro_status =
        evaluate_sim_snapshot(&sim, &ro_dir, None, false).expect("evaluate_sim_snapshot read-only");
    assert!(ro_status.get("online_rl").is_some());
    assert!(!ro_dir.join("online-rl-v1.json").exists());
    assert!(!ro_dir.join("10min.csv").exists());
    let _ = std::fs::remove_dir_all(&ro_dir);

    let status = evaluate_sim_snapshot(&sim, &dir, None, true).expect("evaluate_sim_snapshot");
    assert_eq!(status["mode"], "live");
    assert_eq!(status["site_name"], site.site_name);
    assert!(status.pointer("/heat_shadow/dispatch/actor/version") == Some(&json!(2)));
    assert!(status.pointer("/values/0").and_then(|v| v.as_f64()).is_some());
    assert!(
        status.pointer("/forecast_scenarios/rl/5").and_then(|v| v.as_f64()).is_some()
            && status.pointer("/forecast_scenarios/native/5").and_then(|v| v.as_f64()).is_some()
            && status.pointer("/forecast_scenarios/no_heat/5").and_then(|v| v.as_f64()).is_some()
            && status.pointer("/forecast_scenarios/rl_plan_min/5").and_then(|v| v.as_u64()).is_some()
            && status.pointer("/forecast_scenarios/rl_plan_supply/5").and_then(|v| v.as_f64()).is_some(),
        "evaluate_sim_snapshot must populate rl, native, no_heat, and hourly rl_plan scenarios"
    );
    assert!(dir.join("10min.csv").exists());
    assert!(dir.join("online-rl-v1.json").exists());

    // stale_frame strips active forecasts and sets warning
    let stale = stale_frame(&status, "Test stale warning");
    assert_eq!(stale["stale"], true);
    assert_eq!(stale["warning"], "Test stale warning");

    // Empty predictions.jsonl yields clean chart & score without panic
    let journal = dir.join("predictions.jsonl");
    std::fs::write(&journal, "").expect("create empty predictions.jsonl");
    let rows = chart_forecasts(&dir, t0).expect("chart_forecasts");
    assert!(rows.is_empty());
    let score = score_transfer(&journal, None).expect("score_transfer");
    assert!(score.is_object());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn chart_decisions_merges_predictions_and_sqlite_execution_bins() {
    use backend_zont::config::ZontConfig;
    use climate_core::telemetry::save_flat_points;
    use ml_climate::observer::chart_decisions;

    let dir = temp_dir("decisions");
    let zont = ZontConfig::example();
    let now = 1_767_225_600i64; // aligned to 600s
    let slot_heat = now - 1200;
    let slot_pause = now - 600;
    let slot_native = now;

    // Write native.json layout mapping preset mode IDs ("0" -> pause, "48" -> 48°C heat)
    let native_json = json!({
        "revision": 1,
        "enabled": true,
        "layout": {
            "wid": 8722,
            "ids": { "0": 8723, "48": 8727 }
        }
    });
    save_json_atomic(&dir.join("native.json"), &native_json).expect("save native.json");

    // Populate SQLite with boiler ch/bt/cs and air circuit mode_id across 3 distinct 10-min bins
    let ch_p = format!("z3k_boiler_adapter/{}/s/ch", zont.adapter_id);
    let bt_p = format!("z3k_boiler_adapter/{}/bt", zont.adapter_id);
    let cs_p = format!("z3k_boiler_adapter/{}/cs", zont.adapter_id);
    let air_m = format!("z3k_heating_circuit/{}/mode_id", zont.air_circuit_id);
    let pts: Vec<(&str, i64, Option<f64>)> = vec![
        // Slot 1: RL heat command (48°C) actually fired boiler at 47.4°C / 48.0°C
        (&ch_p, slot_heat + 60, Some(1.0)),
        (&bt_p, slot_heat + 60, Some(47.4)),
        (&cs_p, slot_heat + 60, Some(48.0)),
        (&air_m, slot_heat + 60, Some(8727.0)),
        // Slot 2: RL pause command (mode 8723 -> 0°C) kept boiler off
        (&ch_p, slot_pause + 60, Some(0.0)),
        (&bt_p, slot_pause + 60, Some(33.2)),
        (&cs_p, slot_pause + 60, Some(10.0)),
        (&air_m, slot_pause + 60, Some(8723.0)),
        // Slot 3: Native ZONT (normal_mode_id, not in layout) ran boiler at 49.0°C
        (&ch_p, slot_native + 60, Some(1.0)),
        (&bt_p, slot_native + 60, Some(49.0)),
        (&cs_p, slot_native + 60, Some(50.0)),
        (&air_m, slot_native + 60, Some(zont.normal_mode_id as f64)),
    ];
    save_flat_points(&dir, &pts).expect("save_flat_points");

    // Populate predictions.jsonl with full + recovery decisions
    let fmt_iso = |ts: i64| climate_core::config::format_local_minute(0, ts);
    let lines = format!(
        "{}\n{}\n{}\n",
        json!({
            "mode": "live",
            "origin": fmt_iso(slot_heat),
            "heat_shadow": {
                "dispatch": {
                    "actor": { "heat": true, "supply": 48.2 },
                    "water_shadow": { "heat": true, "supply": 49.0 }
                }
            }
        }),
        json!({
            "mode": "live",
            "origin": fmt_iso(slot_pause),
            "heat_shadow": {
                "dispatch": {
                    "actor": { "heat": false, "supply": 36.0 },
                    "water_shadow": { "heat": false }
                }
            }
        }),
        json!({
            "mode": "live",
            "origin": fmt_iso(slot_native),
            "recovery": { "choice": 50.0, "rl_on": 2, "rl_n": 2, "ml_on": 4, "ml_n": 4, "ml_supply": 52.0 }
        }),
    );
    std::fs::write(dir.join("predictions.jsonl"), lines).expect("write predictions.jsonl");

    let out = chart_decisions(&dir, now, Some(&zont), &dir).expect("chart_decisions");
    let slots = out["slots"].as_array().expect("slots array");
    let by_t = |ts: i64| {
        slots
            .iter()
            .find(|s| s["t"].as_i64() == Some(ts))
            .expect("slot present")
    };

    let s1 = by_t(slot_heat);
    assert_eq!(s1["rl_heat"], true);
    assert_eq!(s1["rl_supply"], 48.2);
    assert_eq!(s1["rl_source"], "full");
    assert_eq!(s1["applied"], "heat");
    assert_eq!(s1["applied_c"], 48.0);
    assert_eq!(s1["boiler_on"], true);
    assert_eq!(s1["boiler_flow"], 47.4);

    let s2 = by_t(slot_pause);
    assert_eq!(s2["rl_heat"], false);
    assert_eq!(s2["applied"], "pause");
    assert_eq!(s2["applied_c"], 0.0);
    assert_eq!(s2["boiler_on"], false);

    let s3 = by_t(slot_native);
    assert_eq!(s3["rl_heat"], true);
    assert_eq!(s3["rl_supply"], 50.0);
    assert_eq!(s3["rl_source"], "recovery");
    assert_eq!(s3["applied"], "none");
    assert_eq!(s3["boiler_on"], true);
    assert_eq!(s3["boiler_flow"], 49.0);

    assert_eq!(out["summary"]["rl_heat_min"], 20);
    assert_eq!(out["summary"]["applied_heat_min"], 10);
    assert_eq!(out["summary"]["applied_pause_min"], 10);
    assert_eq!(out["summary"]["boiler_on_min"], 20);
    assert_eq!(out["summary"]["slots_with_rl"], 3);

    // Also verify s/fl=0 anti-cycling standby & s/dhw=1 are excluded from boiler_on,
    // and chained multi-slot RL leases carry forward > 11 min until a non-lease mode row arrives.
    let fl_p = format!("z3k_boiler_adapter/{}/s/fl", zont.adapter_id);
    let dhw_p = format!("z3k_boiler_adapter/{}/s/dhw", zont.adapter_id);
    let s2_heat = now - 4800;
    let slot_chain = s2_heat + 600;
    let slot_standby = s2_heat + 1200;
    let slot_fl_stale = s2_heat + 2400;
    let slot_gap = s2_heat + 4200;
    let dir2 = temp_dir("chart_decisions_fl_dhw_chain");
    save_json_atomic(&dir2.join("native.json"), &native_json).expect("save native2");
    let pts2: Vec<(&str, i64, Option<f64>)> = vec![
        // Slot 0: RL heat 48°C, real CH flame ON (ch=1, fl=1, dhw=0)
        (&ch_p, s2_heat + 60, Some(1.0)),
        (&fl_p, s2_heat + 60, Some(1.0)),
        (&dhw_p, s2_heat + 60, Some(0.0)),
        (&bt_p, s2_heat + 60, Some(47.4)),
        (&cs_p, s2_heat + 60, Some(48.0)),
        (&air_m, s2_heat + 60, Some(8727.0)),
        // Slot 1 (+10 min): chained lease (NO new mode_id row!) + anti-cycling standby (ch=1, fl=0, dhw=0)
        (&ch_p, slot_chain + 120, Some(1.0)),
        (&fl_p, slot_chain + 120, Some(0.0)),
        (&dhw_p, slot_chain + 120, Some(0.0)),
        (&bt_p, slot_chain + 120, Some(46.0)),
        // Slot 2 (+20 min): still chained (+19m from mode_id) + DHW priority (ch=1, fl=1, dhw=1)
        (&ch_p, slot_standby + 120, Some(1.0)),
        (&fl_p, slot_standby + 120, Some(1.0)),
        (&dhw_p, slot_standby + 120, Some(1.0)),
        (&bt_p, slot_standby + 120, Some(58.0)),
        // Slot 4 (+40 min): s/fl & s/dhw went >900s stale while s/ch=1 keeps arriving -> fall back to s/ch
        (&ch_p, slot_fl_stale + 120, Some(1.0)),
        (&bt_p, slot_fl_stale + 120, Some(47.0)),
        // Slot 7 (+70 min, slot_gap): zero telemetry -> must NOT fabricate applied="heat"
    ];
    save_flat_points(&dir2, &pts2).expect("save pts2");
    let out2 = chart_decisions(&dir2, now, Some(&zont), &dir2).expect("chart_decisions2");
    let slots2 = out2["slots"].as_array().expect("slots2");
    let find2 = |ts: i64| slots2.iter().find(|s| s["t"].as_i64() == Some(ts)).unwrap();
    assert_eq!(find2(s2_heat)["boiler_on"], true);
    assert_eq!(find2(slot_chain)["boiler_on"], false, "ch=1,fl=0 standby must NOT count as heating");
    assert_eq!(find2(slot_chain)["applied"], "heat", "chained multi-slot lease must carry forward >11m");
    assert_eq!(find2(slot_standby)["boiler_on"], false, "dhw=1 priority must NOT count as CH heating");
    assert_eq!(find2(slot_standby)["applied"], "heat");
    assert_eq!(find2(slot_fl_stale)["boiler_on"], true, "stale >900s s/fl must fall back to s/ch");
    assert_eq!(find2(slot_fl_stale)["applied"], "heat");
    assert_eq!(find2(slot_gap)["boiler_on"], Value::Null);
    assert_eq!(
        find2(slot_gap)["applied"],
        "none",
        "empty telemetry gap must NOT fabricate applied mode"
    );

    let _ = std::fs::remove_dir_all(&dir2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prune_predictions_journal_and_read_cache_invalidation() {
    let dir = temp_dir("journal_cache");
    let now = unix_now();
    let old_ts = (now - 60 * 86_400).div_euclid(600) * 600;
    let keep_ts = (now - 2 * 3600).div_euclid(600) * 600;
    let fmt_iso = |ts: i64| climate_core::config::format_local_minute(0, ts);

    let jpath = dir.join("predictions.jsonl");
    let old_line = json!({"mode":"live","checked":old_ts + 15,"origin":fmt_iso(old_ts),"transition_v1":{"1":{"profile":23.0,"hold":23.0}}}).to_string();
    let keep_line = json!({"mode":"live","checked":keep_ts + 15,"origin":fmt_iso(keep_ts),"transition_v1":{"1":{"profile":23.4,"hold":23.5}}}).to_string();
    // Pad old lines above 6 MiB threshold so compaction triggers cleanly
    let mut big = String::with_capacity(7_500_000);
    for _ in 0..65_000 {
        big.push_str(&old_line);
        big.push('\n');
    }
    big.push_str(&keep_line);
    big.push('\n');
    std::fs::write(&jpath, &big).expect("write oversized journal");

    let dropped =
        ml_climate::observer::prune_predictions_journal(&jpath, 35, now).expect("prune journal");
    assert_eq!(dropped, 65_000);
    let remaining = std::fs::read_to_string(&jpath).expect("read compacted journal");
    assert_eq!(remaining.lines().count(), 1);
    assert!(remaining.contains("23.4"));

    // Verify /api/accuracy?series=1 caches response and invalidates when predictions.jsonl grows
    let site = SiteConfig::default_sim();
    let ctx = Arc::new(AppContext {
        site,
        state_root: dir.clone(),
        live_folder: Some(dir.clone()),
        assets_dir: dir.clone(),
        models_dir: None,
        supervised: false,
        read_only: false,
        bind_host: "127.0.0.1".into(),
        port: 8766,
        latest_state: RwLock::new(json!({"mode": "live", "checked": now})),
        controller_lock: ControllerLock::for_state_dir(&dir),
        state_write_lock: Mutex::new(()),
        api_cache: Mutex::default(),
        regulator_wakeup: None,
    });
    let r1 = send_raw_http(
        Arc::clone(&ctx),
        "GET /api/accuracy?series=1 HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n",
    );
    assert!(r1.starts_with("HTTP/1.1 200 OK"));
    let b1: Value = serde_json::from_str(r1.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(b1["series"].as_array().unwrap().len(), 1);

    // Append second prediction line -> cache key length changes -> immediate invalidation!
    let keep_ts2 = keep_ts + 600;
    let keep_line2 = json!({"mode":"live","checked":keep_ts2 + 15,"origin":fmt_iso(keep_ts2),"transition_v1":{"1":{"profile":23.8,"hold":23.8}}}).to_string();
    std::fs::write(&jpath, format!("{keep_line}\n{keep_line2}\n")).expect("append journal");
    let r2 = send_raw_http(
        Arc::clone(&ctx),
        "GET /api/accuracy?series=1 HTTP/1.1\r\nHost: 127.0.0.1:8766\r\n\r\n",
    );
    assert!(r2.starts_with("HTTP/1.1 200 OK"));
    let b2: Value = serde_json::from_str(r2.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(b2["series"].as_array().unwrap().len(), 2);

    // Verify record_once self-heals a corrupt '\n'-terminated tail line (archives to partial.log,
    // truncates it, and appends the fresh valid record cleanly).
    let heal_dir = temp_dir("journal_corrupt_tail");
    let heal_jpath = heal_dir.join("predictions.jsonl");
    let t1 = keep_ts2;
    let t2 = keep_ts2 + 600;
    std::fs::write(
        &heal_jpath,
        format!("{{\"origin\":\"{}\"}}\n{{\"corrupt_json\0\0\n", fmt_iso(t1)),
    )
    .expect("write corrupt tail");
    let mut frame = json!({
        "mode": "live",
        "origin": fmt_iso(t2),
        "checked": t2 + 15,
        "forecast": [{"h": 3, "value": 23.4, "error": 0.2}, {"h": 6, "value": 23.5, "error": 0.3}],
        "phase6": 23.4,
        "prev": [23.4, -10.0, 23.0, 24.0],
        "current": [23.4, -10.0, 23.0, 24.0],
        "outlook": [{"forecast": -10.0, "weather": [5.0, 50.0, 0.0, 0.0, 0.0]}],
        "weights": [[1.0, 0.0]],
        "thresholds": [0.1, 0.2],
        "values": [23.4, -10.0, 23.0, 24.0]
    });
    let written = ml_climate::observer::record_once(&heal_dir, &mut frame, [23.0; 24], true)
        .expect("record_once must self-heal corrupt newline-terminated tail");
    assert!(written);
    let healed = std::fs::read_to_string(&heal_jpath).unwrap();
    assert_eq!(healed.lines().count(), 2);
    assert!(
        healed.lines().all(|l| serde_json::from_str::<Value>(l).is_ok()),
        "all retained lines must be valid JSON"
    );
    let partial = std::fs::read_to_string(heal_dir.join("partial.log")).unwrap();
    assert!(partial.contains("corrupt_json"));
    let _ = std::fs::remove_dir_all(&heal_dir);

    let _ = std::fs::remove_dir_all(&dir);
}
