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
            && status.pointer("/forecast_scenarios/no_heat/5").and_then(|v| v.as_f64()).is_some(),
        "evaluate_sim_snapshot must populate rl, native, and no_heat 6h forecast scenarios"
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
