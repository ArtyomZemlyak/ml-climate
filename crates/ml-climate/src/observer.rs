//! Live observer pipeline: ZONT or virtual-simulator polling, Open-Meteo weather with cached fallback,
//! active production ML/RL models (`rolling_estimate` + `heat_shadow` + `recovery`),
//! atomic `predictions.jsonl` logging, chart series, and prospective accuracy scoring.
use backend_sim::{default_sim_actor, SimBackend};
use backend_zont::config::ZontConfig;
use backend_zont::native::{setpoint_mask_for_folder, NativeState};
use backend_zont::transport::ZontTransport;
use climate_core::backend::TelemetrySource;
use climate_core::config::{
    format_local_minute, local_hour, parse_iso_timestamp, read_json_opt, round_digits,
    save_json_atomic, serialize_json_finite, unix_now, write_bytes_atomic, ClimateError, Result,
    SiteConfig,
};
use climate_core::models::climate::{estimate, short_forecast, EstimateOutput};
use climate_core::models::direct_actor::{
    observer_update, recommend_with_rls as actor_recommend_with_rls, ActorModel,
};
use climate_core::models::dispatch::{project as dispatch_project, DispatchOutput};
use climate_core::models::heat::{coverage, load_measurements, ThermalGrid};
use climate_core::models::heat_plan::state_at;
use climate_core::models::inertia::project_inertia_plan;
use climate_core::models::online_rl::{
    forecast_scenarios_with_air_diff, ForecastScenarios, OnlinePlantRls,
};
use climate_core::models::recovery;
use climate_core::models::transfer::{
    planner_shadow, transfer_shadow, transition_scenarios, TransitionRow,
};
use climate_core::models::{heat_shadow_snapshot, ModelBundle};
use climate_core::telemetry::{
    boiler_state, prune_old_points, read_recent_execution_bins, save_points, snapshot,
    write_snapshot_csv,
};
use climate_core::weather::{
    fetch_or_load_weather_docs, prune_old_forecasts, weather_grid_from_docs,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const POLL_DATA_TYPES: [&str; 4] = [
    "z3k_temperature",
    "z3k_radio_sensor",
    "z3k_heating_circuit",
    "z3k_boiler_adapter",
];

/// Evaluate climate, phase6, transition, short, and transfer models on a 10-minute snapshot.
pub fn rolling_estimate(
    grid: &[i64],
    matrix: &[[f64; 4]],
    meteo: &[[f64; 5]],
    profile: Option<[f64; 24]>,
    models: &ModelBundle,
    tz_offset_hours: i32,
) -> Map<String, Value> {
    let mut out = Map::new();
    if grid.len() != matrix.len() || grid.len() < 145 || meteo.len() < 50 {
        out.insert(
            "warning".into(),
            json!(climate_core::config::HISTORY_GAP_WARNING),
        );
        return out;
    }

    let (Some(climate_m), Some(phase6_m), Some(replay_m)) =
        (&models.climate, &models.phase6, &models.replay)
    else {
        let missing = models.missing_forecast_models();
        eprintln!(
            "Warning: skipping rolling_estimate due to missing forecast model(s): {}",
            missing.join(", ")
        );
        return out;
    };

    let last_ts = *grid.last().unwrap();
    let offset = (last_ts.rem_euclid(3600) as f64) / 3600.0;
    let base_hour = (last_ts.div_euclid(3600) - 24) as f64;
    let hours: [f64; 25] = std::array::from_fn(|i| (i as f64) + base_hour + offset);

    let mut w = [[0.0; 5]; 49];
    if offset == 0.0 {
        w.copy_from_slice(&meteo[..49]);
    } else {
        let one_minus = 1.0 - offset;
        for i in 0..49 {
            for c in 0..5 {
                w[i][c] = meteo[i][c] * one_minus + meteo[i + 1][c] * offset;
            }
        }
    }

    let start_idx = matrix.len() - 145;
    let hourly: [[f64; 4]; 25] = std::array::from_fn(|i| matrix[start_idx + i * 6]);

    let est: EstimateOutput = match estimate(&hours, &hourly, &w, climate_m, phase6_m, replay_m) {
        Ok(e) => e,
        Err(warn) => {
            out.insert("warning".into(), json!(warn));
            return out;
        }
    };

    out.insert(
        "forecast".into(),
        serde_json::to_value(&est.forecast).unwrap(),
    );
    out.insert("phase6".into(), json!(est.phase6));
    out.insert("prev".into(), json!(est.prev));
    out.insert("current".into(), json!(est.current));
    out.insert(
        "outlook".into(),
        serde_json::to_value(&est.outlook).unwrap(),
    );
    out.insert("weights".into(), json!(est.weights));
    out.insert("thresholds".into(), json!(est.thresholds));

    if let (Some(prof), Some(trans_std)) = (profile, models.transition.as_ref()) {
        let stepped = models.transition_stepped.is_some()
            && (hourly.iter().any(|r| r[2] < 22.5) || prof.iter().any(|&v| v < 22.5));
        let fit = if stepped {
            models.transition_stepped.as_ref().unwrap()
        } else {
            trans_std
        };
        let hour = local_hour(tz_offset_hours, last_ts);
        match transition_scenarios(fit, &hourly, &w, hour, &prof, stepped) {
            Ok(sc) if !sc.is_empty() => {
                out.insert("transition_v1".into(), serde_json::to_value(&sc).unwrap());
                out.insert(
                    "transition_model".into(),
                    json!(if stepped { "stepped" } else { "standard" }),
                );
                out.insert("profile".into(), json!(prof));
            }
            _ => {
                out.insert(
                    "transition_warning".into(),
                    json!("Сценарии расписания недоступны."),
                );
            }
        }
    }

    if let Some(short_bundle) = &models.short {
        let short_map = short_forecast(&matrix[start_idx..], meteo, short_bundle);
        out.insert("short".into(), serde_json::to_value(&short_map).unwrap());
        if let Some(nets) = &models.short_nets {
            match transfer_shadow(nets, &hourly, &w, &short_map) {
                Ok(tv) => {
                    out.insert("transfer_v1".into(), serde_json::to_value(&tv).unwrap());
                }
                Err(_) => {
                    out.insert(
                        "transfer_warning".into(),
                        json!("Не удалось рассчитать дополнительный прогноз."),
                    );
                }
            }
        }
    }

    out
}

/// Complete live 5-minute ZONT observer poll.
/// In read-only shadow mode (`persist_state == false`), performs ZERO ZONT polls and ZERO file writes.
pub fn poll<T: ZontTransport>(
    api: &T,
    paths: &[String; 4],
    folder: &Path,
    profile: Option<[f64; 24]>,
    models: &ModelBundle,
    air_band: f64,
    site: &SiteConfig,
    zont: &ZontConfig,
    persist_state: bool,
) -> Result<Value> {
    let end = api.now_secs();
    if persist_state {
        let cursor_path = folder.join("last-poll.txt");
        let last: i64 = fs::read_to_string(&cursor_path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        let start = (end - 3 * 86400).max((end - 3 * 3600).min(last - 3600));
        let data = api.fetch_history(&POLL_DATA_TYPES, start, end)?;
        save_points(folder, &data, start, end)?;
        if data.as_object().map(|m| !m.is_empty()).unwrap_or(false) {
            write_bytes_atomic(&cursor_path, end.to_string().as_bytes())?;
        }
    }
    evaluate_local_snapshot(
        folder,
        paths,
        end,
        profile,
        models,
        air_band,
        site,
        zont,
        persist_state,
    )
}

/// Run the full prediction pipeline on already-saved `points.sqlite` at timestamp `end`.
pub fn evaluate_local_snapshot(
    folder: &Path,
    paths: &[String; 4],
    end: i64,
    profile: Option<[f64; 24]>,
    models: &ModelBundle,
    air_band: f64,
    site: &SiteConfig,
    zont: &ZontConfig,
    persist_state: bool,
) -> Result<Value> {
    let mask = setpoint_mask_for_folder(folder, site, zont);
    let snap = snapshot(
        folder,
        paths,
        end,
        1,
        site.timezone_offset_hours,
        mask.as_ref(),
        persist_state,
    )?;
    let last_ts = *snap
        .grid
        .last()
        .ok_or_else(|| ClimateError::Validation("Empty snapshot grid".into()))?;
    let origin_hour = end.div_euclid(3600);

    let last_row = *snap.matrix.last().unwrap();
    let values_json: Vec<Value> = last_row
        .iter()
        .map(|&x| if x.is_finite() { json!(x) } else { Value::Null })
        .collect();

    let mut result = Map::new();
    result.insert("mode".into(), json!("live"));
    result.insert("checked".into(), json!(end));
    result.insert("origin".into(), json!(site.format_local_minute(last_ts)));
    result.insert("last".into(), json!(site.format_local_minute(last_ts)));
    result.insert(
        "adapters".into(),
        serde_json::to_value(boiler_state(folder, last_ts)?)?,
    );
    result.insert("values".into(), Value::Array(values_json));
    result.insert("cadence".into(), serde_json::to_value(&snap.cadence)?);

    let parts: Vec<&str> = paths[2].split('/').collect();
    let air_circuit = if parts.len() == 3
        && parts[0] == "z3k_heating_circuit"
        && parts[2] == "target_temp"
    {
        parts[1].parse::<i64>().ok()
    } else {
        None
    };
    if let Some(ac) = air_circuit {
        result.insert("air_circuit".into(), json!(ac));
    }

    if !last_row.iter().all(|v| v.is_finite()) {
        result.insert(
            "warning".into(),
            json!("Нет свежих данных по всем четырём каналам."),
        );
        return Ok(Value::Object(result));
    }

    let (meteo, weather_docs) = match fetch_or_load_weather_docs(
        folder,
        &site.weather,
        origin_hour,
        None,
        persist_state,
    ) {
        Ok(w) => {
            result.insert("weather_lag_hours".into(), json!(0));
            w
        }
        Err(_) => {
            let mut found = None;
            for age in 1..=36 {
                if let Ok(w) = fetch_or_load_weather_docs(
                    folder,
                    &site.weather,
                    origin_hour,
                    Some(origin_hour - age),
                    persist_state,
                ) {
                    result.insert("weather_lag_hours".into(), json!(age));
                    result.insert(
                        "warning".into(),
                        json!(format!(
                            "Использован предыдущий прогноз погоды, отставание {age} ч."
                        )),
                    );
                    found = Some(w);
                    break;
                }
            }
            match found {
                Some(w) => w,
                None => {
                    result.insert(
                        "warning".into(),
                        json!("Проверьте погоду и файлы модели. Расчёт приостановлен."),
                    );
                    return Ok(Value::Object(result));
                }
            }
        }
    };

    let est_map = rolling_estimate(
        &snap.grid,
        &snap.matrix,
        &meteo,
        profile,
        models,
        site.timezone_offset_hours,
    );
    for (k, v) in est_map {
        result.insert(k, v);
    }

    let weather_lag = result
        .get("weather_lag_hours")
        .and_then(|v| v.as_i64())
        .unwrap_or(99);
    let sched = profile.unwrap_or(site.schedule.hourly_target_c);
    if air_circuit == Some(zont.air_circuit_id)
        && (models.direct.is_some()
            || (models.inertia.is_some() && models.active_actor().is_some()))
    {
        let native_state = folder.parent().and_then(|p| NativeState::read(p).ok());
        let water_path = native_state
            .as_ref()
            .and_then(|s| s.layout.as_ref().map(|l| ZontConfig::water_status_path(l.wid)));
        let active_presets: Vec<f64> = native_state
            .as_ref()
            .and_then(|s| s.layout.as_ref())
            .map(|l| {
                let mut temps: Vec<f64> = l
                    .ids
                    .keys()
                    .filter_map(|k| k.parse::<i64>().ok())
                    .filter(|&v| v > 0)
                    .map(|v| v as f64)
                    .collect();
                temps.sort_by(|a, b| a.total_cmp(b));
                temps
            })
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| zont.supply_presets_c.iter().map(|&v| v as f64).collect());
        match load_measurements(
            folder,
            last_ts,
            &zont.thermal_channel_paths(),
            water_path.as_deref(),
            &site.pza_curve,
            mask.as_ref(),
        ) {
            Ok((stamps, z)) => {
                let hist = coverage(&z, last_ts);
                let complete = hist.complete;
                result.insert("thermal_history".into(), serde_json::to_value(&hist)?);
                let has_transition = result
                    .get("transition_v1")
                    .and_then(|v| {
                        serde_json::from_value::<BTreeMap<String, TransitionRow>>(v.clone()).ok()
                    })
                    .unwrap_or_default();
                let weather_pair = weather_grid_from_docs(&weather_docs, last_ts, &stamps);
                let mut latest_rls: Option<OnlinePlantRls> = None;
                if complete == 216
                    && (models.rls_coef().is_some() || models.plant_coef.is_some())
                    && (models.direct.is_some()
                        || (models.inertia.is_some() && models.active_actor().is_some()))
                {
                    match &weather_pair {
                        Ok((w_grid, w_ts)) => {
                            match heat_shadow_snapshot(
                                folder,
                                last_ts,
                                &stamps,
                                &z,
                                w_grid,
                                w_ts,
                                &has_transition,
                                models,
                                air_band,
                                &sched,
                                site.timezone_offset_hours,
                                &site.pza_curve,
                                persist_state,
                            ) {
                                Ok(hs) => {
                                    if let Some(ref orl) = hs.online_rl {
                                        result.insert("online_rl".into(), serde_json::to_value(orl)?);
                                    }
                                    result.insert("heat_shadow".into(), serde_json::to_value(&hs)?);
                                }
                                Err(e) => {
                                    eprintln!("{} Heat shadow {}", site.format_local_minute(end), e);
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!(
                                "{} Heat shadow weather_grid {}",
                                site.format_local_minute(end),
                                e
                            );
                        }
                    }
                }
                if !result.contains_key("heat_shadow")
                    && (3..216).contains(&complete)
                    && weather_lag == 0
                    && let (Some(im), Some(actor)) = (&models.inertia, models.active_actor())
                {
                    match &weather_pair {
                        Ok((w_grid, _)) => {
                            let mut rls = OnlinePlantRls::load_or_default(folder);
                            if let Some(coef) = models.rls_coef() {
                                rls.advance_from_grid(
                                    &stamps,
                                    &z,
                                    w_grid,
                                    &sched,
                                    site.timezone_offset_hours,
                                    &coef,
                                );
                                if persist_state {
                                    let _ = rls.save_atomic(folder);
                                }
                            }
                            result.insert(
                                "online_rl".into(),
                                serde_json::to_value(rls.summary(actor.version))?,
                            );
                            if let Some(rec) = recovery::calculate_with_rls(
                                &stamps,
                                &z,
                                w_grid,
                                &im.plant,
                                actor,
                                air_band,
                                &site.safety,
                                &sched,
                                site.timezone_offset_hours,
                                &site.pza_curve,
                                Some(&rls),
                            ) {
                                result.insert("recovery".into(), serde_json::to_value(&rec)?);
                            }
                            latest_rls = Some(rls);
                        }
                        Err(e) => {
                            eprintln!(
                                "{} Recovery weather_grid {}",
                                site.format_local_minute(end),
                                e
                            );
                        }
                    }
                }
                // Keep Online RL telemetry available even if full-history heat_shadow or recovery was skipped
                if !result.contains_key("online_rl")
                    && let Some(coef) = models.rls_coef()
                {
                    let mut rls = OnlinePlantRls::load_or_default(folder);
                    if let Ok((w_grid, _)) = &weather_pair {
                        rls.advance_from_grid(
                            &stamps,
                            &z,
                            w_grid,
                            &sched,
                            site.timezone_offset_hours,
                            &coef,
                        );
                        if persist_state {
                            let _ = rls.save_atomic(folder);
                        }
                    }
                    let ver = models.active_actor().map(|a| a.version).unwrap_or(2);
                    result.insert("online_rl".into(), serde_json::to_value(rls.summary(ver))?);
                    latest_rls = Some(rls);
                }

                // Compute 6-hour side-by-side scenarios: RL control vs Native ZONT relay vs Passive (boiler OFF)
                if let (Some(actor), Some(coef)) = (models.active_actor(), models.rls_coef())
                    && let Ok((w_grid, _)) = &weather_pair
                {
                    let rls = latest_rls.unwrap_or_else(|| {
                        let mut r = OnlinePlantRls::load_or_default(folder);
                        if !persist_state {
                            r.advance_from_grid(
                                &stamps,
                                &z,
                                w_grid,
                                &sched,
                                site.timezone_offset_hours,
                                &coef,
                            );
                        }
                        r
                    });
                    if let Some(sc) = build_live_forecast_scenarios(
                        last_ts,
                        &z,
                        w_grid,
                        actor,
                        &coef,
                        &rls,
                        air_band,
                        &sched,
                        site.timezone_offset_hours,
                        &site.pza_curve,
                        &active_presets,
                    ) {
                        result.insert("forecast_scenarios".into(), serde_json::to_value(&sc)?);
                    }
                }
            }
            Err(e) => {
                eprintln!(
                    "{} Heat shadow measurements {}",
                    site.format_local_minute(end),
                    e
                );
            }
        }
    }

    Ok(Value::Object(result))
}

/// Produce a live portal-compatible frame directly from `SimBackend` (zero hardware, zero network).
pub fn evaluate_sim_snapshot(
    sim: &SimBackend,
    folder: &Path,
    models: Option<&ModelBundle>,
    persist_csv: bool,
) -> Result<Value> {
    let site = sim.site();
    let now = unix_now();
    let stamp = sim.current_timestamp();
    let snap = sim.read_snapshot(now)?;
    let (stamps, z) = sim.read_thermal_grid(stamp)?;
    let (w_grid, w_ts) = sim.weather_window();
    let plant = models
        .and_then(|m| m.inertia.as_ref().map(|i| &i.plant))
        .unwrap_or_else(|| sim.plant());
    let default_actor = default_sim_actor();
    let actor = models
        .and_then(|m| m.active_actor())
        .unwrap_or(&default_actor);
    let band = sim.sim_config().air_band_c;
    let sched = &site.schedule.hourly_target_c;

    let mut rls = OnlinePlantRls::load_or_default(folder);
    if let Ok(coef) = <[f64; 7]>::try_from(actor.coef.as_slice()) {
        rls.advance_from_grid(&stamps, &z, &w_grid, sched, site.timezone_offset_hours, &coef);
        if persist_csv {
            let _ = rls.save_atomic(folder);
        }
    }
    let online_rl_summary = rls.summary(actor.version);

    let mut disp = dispatch_project(
        plant,
        &z,
        &w_grid,
        stamp,
        band,
        sched,
        site.timezone_offset_hours,
        &site.pza_curve,
    );
    if let DispatchOutput::Ready {
        actor: ref mut slot,
        ..
    } = disp
    {
        let vote = actor_recommend_with_rls(
            &z,
            &w_grid,
            stamp,
            actor,
            sched,
            site.timezone_offset_hours,
            Some(&stamps),
            Some(&w_ts),
            Some(&rls),
            Some(&site.pza_curve),
        );
        *slot = serde_json::to_value(vote).ok();
    }

    let plan = project_inertia_plan(
        plant,
        &z,
        &w_grid,
        stamp,
        sched,
        site.timezone_offset_hours,
    );
    let end_i = z.len() - 1;
    let rollout = climate_core::models::inertia::rollout_with_mass_and_band(
        plant,
        &z,
        &w_grid,
        end_i,
        climate_core::models::inertia::mass_at(&z, end_i),
        &site.pza_curve,
        band,
    );
    let h1 = round_digits(rollout[5][0], 3);
    let h3 = round_digits(rollout[17][0], 3);
    let h6 = round_digits(rollout[35][0], 3);

    if persist_csv {
        let start = stamps.len().saturating_sub(145);
        let grid = &stamps[start..];
        let cols_v = [
            z.r[start..].to_vec(),
            z.air[start..].to_vec(),
            z.u[start..].to_vec(),
            z.b[start..].to_vec(),
        ];
        let zeros = vec![0.0; grid.len()];
        let cols_age = [zeros.clone(), zeros.clone(), zeros.clone(), zeros];
        write_snapshot_csv(
            folder,
            "10min.csv",
            grid,
            &cols_v,
            &cols_age,
            site.timezone_offset_hours,
        )?;
    }

    let scenarios_val = <[f64; 7]>::try_from(actor.coef.as_slice())
        .ok()
        .and_then(|coef| {
            let presets: Vec<f64> = sim
                .sim_config()
                .supply_presets_c
                .iter()
                .map(|&v| v as f64)
                .collect();
            build_live_forecast_scenarios(
                stamp,
                &z,
                &w_grid,
                actor,
                &coef,
                &rls,
                band,
                sched,
                site.timezone_offset_hours,
                &site.pza_curve,
                &presets,
            )
        })
        .and_then(|sc| serde_json::to_value(sc).ok());

    let end_idx = z.len() - 1;
    let origin = site.format_local_minute(stamp);
    let mut out = json!({
        "mode": "live",
        "backend": "sim",
        "site_name": site.site_name,
        "checked": now,
        "origin": origin,
        "last": origin,
        "weather_lag_hours": 0,
        "values": [
            snap.room_temp_c,
            snap.outside_temp_c,
            snap.target_temp_c,
            snap.boiler_room_temp_c.unwrap_or(snap.room_temp_c + 1.4),
        ],
        "cadence": [
            { "n": 144, "median": 600.0 },
            { "n": 144, "median": 600.0 },
            { "n": 144, "median": 600.0 },
            { "n": 144, "median": 600.0 }
        ],
        "adapters": {
            "sim": {
                "ch": { "value": if snap.boiler.central_heating { 1.0 } else { 0.0 }, "age": 0 },
                "flame": { "value": if snap.boiler.flame { 1.0 } else { 0.0 }, "age": 0 },
                "dhw": { "value": 0.0, "age": 0 },
                "fault": { "value": 0.0, "age": 0 },
                "flow": { "value": snap.boiler.flow_temp_c, "age": 0 },
                "return": { "value": snap.boiler.return_temp_c, "age": 0 },
                "requested": { "value": snap.boiler.setpoint_temp_c, "age": 0 },
                "modulation": { "value": snap.boiler.modulation_pct, "age": 0 },
                "heating": snap.boiler.central_heating && snap.boiler.flame
            }
        },
        "forecast": [
            { "h": 3, "value": h3, "error": 0.18 },
            { "h": 6, "value": h6, "error": 0.27 }
        ],
        "transition_v1": {
            "1": { "hold": h1, "profile": h1 },
            "3": { "hold": h3, "profile": h3 },
            "6": { "hold": h6, "profile": h6 }
        },
        "profile": sched,
        "thermal_history": {
            "complete": 216,
            "required": 216,
            "earliest": stamp
        },
        "heat_shadow": {
            "prediction": {
                "1": { "hold": h1, "flame_minutes": if snap.boiler.flame { 35.0 } else { 10.0 } },
                "3": { "hold": h3, "flame_minutes": 95.0 },
                "6": { "hold": h6, "flame_minutes": 185.0 }
            },
            "pza": round_digits(z.pza[end_idx], 1),
            "flow": round_digits(z.water[end_idx], 1),
            "mode": "sim",
            "inertia": {
                "mode": "sim",
                "hold": { "1": h1, "3": h3, "6": h6 },
                "updates": 0,
                "skipped": 0,
                "water_10min": round_digits(rollout[0][1], 2),
                "plan": plan,
                "scores": {}
            },
            "dispatch": disp,
            "online_rl": online_rl_summary
        },
        "online_rl": online_rl_summary
    });
    if let (Some(obj), Some(sc)) = (out.as_object_mut(), scenarios_val) {
        obj.insert("forecast_scenarios".into(), sc);
    }
    Ok(out)
}

/// Build side-by-side 6-hour closed-loop trajectories (`RL` vs `Native relay` vs `No heat`)
/// from full or partially recovered 10-minute telemetry.
#[allow(clippy::too_many_arguments)]
fn build_live_forecast_scenarios(
    stamp: i64,
    z: &ThermalGrid,
    w_grid: &[[f64; 5]],
    actor: &ActorModel,
    coef: &[f64; 7],
    rls: &OnlinePlantRls,
    air_band: f64,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &climate_core::config::PzaCurve,
    presets: &[f64],
) -> Option<ForecastScenarios> {
    let n = z.len();
    if n < 7 || !z.is_well_formed(n) || w_grid.len() < n + 36 {
        return None;
    }
    let end = n - 1;
    let r_now = z.r[end];
    let st_now = z.status[end];
    let wt_now = z.water[end];
    if !r_now.is_finite() || !st_now.is_finite() || !wt_now.is_finite() {
        return None;
    }

    // Use exact 2-store state when 12h dose wash-in is clean; otherwise estimate bounded tail stores
    let s0 = {
        let exact = state_at(z, end);
        if exact.iter().all(|v| v.is_finite()) {
            exact
        } else {
            let mut fast = 0.0;
            let mut slow = 0.0;
            let mut w_f = 0.0;
            let mut w_s = 0.0;
            let d_f = (-1.0f64 / 6.0).exp();
            let d_s = (-1.0f64 / 24.0).exp();
            let mut wf = 1.0;
            let mut ws = 1.0;
            for k in 0..72.min(n) {
                let d = z.dose[end - k];
                if d.is_finite() {
                    fast += wf * d;
                    slow += ws * d;
                    w_f += wf;
                    w_s += ws;
                }
                wf *= d_f;
                ws *= d_s;
            }
            let f_est = if w_f > 0.0 { (fast / w_f).clamp(0.0, 40.0) } else { 0.0 };
            let s_est = if w_s > 0.0 { (slow / w_s).clamp(0.0, 40.0) } else { 0.0 };
            [r_now, f_est, s_est, st_now, wt_now]
        }
    };

    let mut lag_ring = [r_now; 6];
    for k in 0..6 {
        let v = z.r[end.saturating_sub(6 - k)];
        lag_ring[k] = if v.is_finite() { v } else { r_now };
    }

    // Estimate recent causal residual observer over clean non-DHW contiguous tail (up to 36 bins)
    // in the local outdoor-thermometer frame (matching direct_actor::recommend_with_rls).
    let mut obs0 = 0.0;
    let tail_start = n.saturating_sub(36).max(1);
    for i in tail_start..n {
        let sb = state_at(z, i - 1);
        let ra = z.r[i];
        let mut met = w_grid[i];
        if z.air[i].is_finite() {
            met[0] = z.air[i];
        }
        if sb.iter().all(|v| v.is_finite())
            && ra.is_finite()
            && met.iter().all(|v| v.is_finite())
            && z.dhw[i - 1] == 0.0
            && z.dhw[i] == 0.0
            && (ra - sb[0]).abs() <= 0.6
        {
            obs0 = observer_update(obs0, sb[0], sb[1], sb[2], ra, met, coef);
        }
    }

    let was = s0[3];
    let last_change = z.status.iter().rposition(|&v| v.is_finite() && v != was);
    let dwell0 = match last_change {
        Some(idx) => end - idx,
        None => 3,
    };
    let prev_cap0 = if was > 0.5 {
        if z.cs[end].is_finite() {
            z.cs[end].clamp(30.0, 70.0)
        } else {
            wt_now.clamp(30.0, 70.0)
        }
    } else {
        0.0
    };

    // Pass unmodified Open-Meteo `w_grid` plus decaying local outdoor-sensor offset `air_diff` so
    // `context()` weather_trend stays uncorrupted while step-0 PZA & physics match `z.air[end]`.
    let air_diff = if z.air[end].is_finite() && w_grid[end][0].is_finite() {
        (z.air[end] - w_grid[end][0]).clamp(-10.0, 10.0)
    } else {
        0.0
    };

    forecast_scenarios_with_air_diff(
        stamp,
        s0,
        lag_ring,
        &w_grid[end..end + 37],
        air_diff,
        actor,
        coef,
        Some(rls),
        obs0,
        prev_cap0,
        dwell0,
        air_band,
        schedule,
        tz_offset_hours,
        pza_curve,
        presets,
    )
}

/// Produce `control` preview record for portal compatibility.
pub fn planner_preview(frame: &Value) -> Value {
    let mut reasons: Vec<&str> = Vec::new();
    let proposal = frame.get("simulated_setting").and_then(|v| v.as_f64());
    let current_sp = frame
        .pointer("/current/2")
        .and_then(|v| v.as_f64())
        .unwrap_or(f64::NAN);
    match proposal {
        None => reasons.push("Неизвестна фаза нагрева"),
        Some(p) if (p - current_sp).abs() > 0.5 => reasons.push("Изменение больше 0,5 °C"),
        Some(p) if p == current_sp => reasons.push("Уставка уже совпадает"),
        _ => {}
    }
    if frame.get("mode").and_then(|v| v.as_str()) != Some("live")
        || frame.get("warning").map(|v| !v.is_null()).unwrap_or(false)
    {
        reasons.push("Нет подтверждённых свежих показаний");
    }
    let adapters = frame.get("adapters").and_then(|v| v.as_object());
    let one_heating = adapters
        .map(|m| {
            m.len() == 1
                && m.values()
                    .next()
                    .and_then(|a| a.get("heating"))
                    .map(|h| !h.is_null())
                    .unwrap_or(false)
        })
        .unwrap_or(false);
    if !one_heating {
        reasons.push("Нет однозначного состояния отопления по шине");
    }
    let trans_ok = frame
        .get("transition_v1")
        .and_then(|v| v.as_object())
        .map(|m| {
            !m.is_empty()
                && m.values()
                    .all(|row| row.get("profile").map(|p| !p.is_null()).unwrap_or(false))
        })
        .unwrap_or(false);
    if !trans_ok {
        reasons.push("Расписание вне диапазона модели");
    }
    let circuit = frame.get("air_circuit").and_then(|v| v.as_i64());
    if circuit.is_none() {
        reasons.push("Не определён воздушный контур");
    }
    let origin = frame
        .get("origin")
        .and_then(|v| v.as_str())
        .and_then(|s| parse_iso_timestamp(s).ok())
        .unwrap_or(0);
    let checked = frame.get("checked").and_then(|v| v.as_i64()).unwrap_or(0);
    if !(origin <= checked && checked < origin + 600) {
        reasons.push("Срез устарел");
    }
    reasons.push("Режим наблюдения");
    json!({
        "enabled": false,
        "sent": false,
        "proposed_air_c": proposal,
        "reasons": reasons,
        "air_circuit": circuit,
        "valid_until": origin + 600,
        "observed_air_c": current_sp,
    })
}

/// Attach `planner_shadow` + `control` preview and append once per 10-min slot to `predictions.jsonl`.
pub fn record_once(
    folder: &Path,
    frame: &mut Value,
    profile: [f64; 24],
    persist: bool,
) -> Result<bool> {
    if frame.get("forecast").is_none_or(|v| v.is_null())
        || frame.get("weights").is_none_or(|v| v.is_null())
    {
        return Ok(false);
    }
    let est: EstimateOutput = serde_json::from_value(json!({
        "forecast": frame["forecast"],
        "phase6": frame["phase6"],
        "prev": frame["prev"],
        "current": frame["current"],
        "outlook": frame["outlook"],
        "weights": frame["weights"],
        "thresholds": frame["thresholds"],
    }))?;
    let origin_str = frame
        .get("origin")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ClimateError::Validation("Missing origin".into()))?
        .to_string();
    let hour = origin_str
        .get(11..13)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let used_profile = frame
        .get("profile")
        .and_then(|v| serde_json::from_value::<[f64; 24]>(v.clone()).ok())
        .unwrap_or(profile);
    let shadow = planner_shadow(&est, hour, &used_profile);
    if let Some(obj) = frame.as_object_mut() {
        obj.insert("profile".into(), json!(shadow.profile));
        obj.insert("simulated_setting".into(), json!(shadow.simulated_setting));
        obj.insert("by_initial_heat".into(), json!(shadow.by_initial_heat));
    }
    let preview = planner_preview(frame);
    if let Some(obj) = frame.as_object_mut() {
        obj.insert("control".into(), preview);
    }

    if !persist {
        return Ok(false);
    }

    let dest = folder.join("predictions.jsonl");
    let mut payload = serialize_json_finite(frame)?;
    payload.push(b'\n');

    let mut fp = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&dest)?;
    let len = fp.seek(SeekFrom::End(0))?;
    let start = len.saturating_sub(131_072);
    fp.seek(SeekFrom::Start(start))?;
    let mut tail = Vec::new();
    fp.read_to_end(&mut tail)?;
    let mut truncated = false;
    if !tail.is_empty() && !tail.ends_with(b"\n") {
        let cut = tail
            .iter()
            .rposition(|&b| b == b'\n')
            .map(|p| p + 1)
            .unwrap_or(0);
        if cut == 0 && start > 0 {
            return Err(ClimateError::Validation("Journal line exceeds tail window".into()));
        }
        let mut bad = OpenOptions::new()
            .create(true)
            .append(true)
            .open(folder.join("partial.log"))?;
        bad.write_all(&tail[cut..])?;
        bad.write_all(b"\n")?;
        fp.set_len(start + cut as u64)?;
        tail.truncate(cut);
        truncated = true;
    }
    // Scan backward over complete `\n`-terminated lines in `tail`, archiving and truncating any
    // corrupt `\n`-terminated tail line (e.g. NUL bytes from abrupt power loss) instead of
    // permanently wedging predictions.jsonl appends.
    let min_complete_start = if start > 0 {
        tail.iter().position(|&b| b == b'\n').map(|p| p + 1)
    } else {
        Some(0)
    };
    let origin_ts = parse_iso_timestamp(&origin_str).ok();
    while !tail.is_empty() {
        let Some(floor_idx) = min_complete_start else {
            break;
        };
        if tail.len() <= floor_idx {
            break;
        }
        let without_nl = tail.strip_suffix(b"\n").unwrap_or(&tail);
        let line_start = without_nl
            .iter()
            .rposition(|&b| b == b'\n')
            .map(|p| p + 1)
            .unwrap_or(0);
        if line_start < floor_idx {
            break;
        }
        let last_line = &without_nl[line_start..];
        if last_line.is_empty() {
            fp.set_len(start + line_start as u64)?;
            tail.truncate(line_start);
            truncated = true;
            continue;
        }
        match serde_json::from_slice::<Value>(last_line) {
            Ok(last_val) if last_val.is_object() => {
                let last_origin = last_val
                    .get("origin")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let already_recorded = match (parse_iso_timestamp(last_origin).ok(), origin_ts) {
                    (Some(last_t), Some(cur_t)) => last_t >= cur_t,
                    _ => last_origin >= origin_str.as_str(),
                };
                if already_recorded {
                    if truncated {
                        fp.sync_all()?;
                    }
                    return Ok(false);
                }
                break;
            }
            _ => {
                let mut bad = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(folder.join("partial.log"))?;
                bad.write_all(last_line)?;
                bad.write_all(b"\n")?;
                fp.set_len(start + line_start as u64)?;
                tail.truncate(line_start);
                truncated = true;
            }
        }
    }
    fp.seek(SeekFrom::End(0))?;
    fp.write_all(&payload)?;
    fp.flush()?;
    fp.sync_all()?;
    Ok(true)
}

/// Complete ZONT observer cycle: poll + log + hourly accuracy update (clean, zero obsolete SARSA).
pub fn update_once<T: ZontTransport>(
    api: &T,
    paths: &[String; 4],
    folder: &Path,
    profile: [f64; 24],
    models: &ModelBundle,
    air_band: f64,
    site: &SiteConfig,
    zont: &ZontConfig,
    persist: bool,
) -> Result<Value> {
    let mut fresh = poll(
        api,
        paths,
        folder,
        Some(profile),
        models,
        air_band,
        site,
        zont,
        persist,
    )?;
    match record_once(folder, &mut fresh, profile, persist) {
        Ok(written) => {
            if persist && written && fresh.get("transition_v1").is_some() {
                let acc_path = folder.join("accuracy.json");
                let stale_acc = fs::metadata(&acc_path)
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.elapsed().ok())
                    .map(|d| d.as_secs() > 3600)
                    .unwrap_or(true);
                if stale_acc {
                    let now_ts = unix_now();
                    let since = now_ts - 30 * 86400;
                    let journal_path = folder.join("predictions.jsonl");
                    match score_transfer(&journal_path, Some(since)) {
                        Ok(scores) => {
                            if let Err(e) = save_json_atomic(&acc_path, &scores) {
                                eprintln!(
                                    "{} Accuracy save {}",
                                    format_local_minute(site.timezone_offset_hours, now_ts),
                                    e
                                );
                            }
                        }
                        Err(e) => {
                            eprintln!(
                                "{} Accuracy score {}",
                                format_local_minute(site.timezone_offset_hours, now_ts),
                                e
                            );
                        }
                    }
                }
            }
        }
        Err(e) => {
            eprintln!(
                "{} Journal {}",
                format_local_minute(site.timezone_offset_hours, unix_now()),
                e
            );
            if let Some(obj) = fresh.as_object_mut() {
                obj.insert(
                    "warning".into(),
                    json!("Не удалось сохранить расчёт. Проверьте журнал и свободное место."),
                );
                obj.remove("simulated_setting");
            }
        }
    }
    // Daily storage hygiene decoupled from transition_v1/record_once so SQLite (>180d),
    // forecast archives (>95d), and predictions.jsonl (>6 MiB -> 35d) stay bounded even during
    // telemetry gaps or journal recovery.
    if persist {
        let now_ts = unix_now();
        let prune_stamp = folder.join("last-prune.txt");
        let need_prune = fs::metadata(&prune_stamp)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.elapsed().ok())
            .map(|d| d.as_secs() > 86_400)
            .unwrap_or(true);
        if need_prune {
            let journal_path = folder.join("predictions.jsonl");
            let mut prune_ok = true;
            if let Err(e) = prune_old_points(folder, 180, now_ts) {
                prune_ok = false;
                eprintln!(
                    "{} Prune points.sqlite failed: {e}",
                    format_local_minute(site.timezone_offset_hours, now_ts)
                );
            }
            let _ = prune_old_forecasts(folder, 95, now_ts);
            if let Err(e) = prune_predictions_journal(&journal_path, 35, now_ts) {
                prune_ok = false;
                eprintln!(
                    "{} Prune predictions.jsonl failed: {e}",
                    format_local_minute(site.timezone_offset_hours, now_ts)
                );
            }
            if prune_ok {
                let _ = write_bytes_atomic(&prune_stamp, format!("{now_ts}\n").as_bytes());
            }
        }
    }
    Ok(fresh)
}

/// Produce stale dashboard frame.
pub fn stale_frame(previous: &Value, warning: &str) -> Value {
    let mut out = Map::new();
    for k in ["checked", "last", "origin", "values", "cadence"] {
        if let Some(v) = previous.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    out.insert("mode".into(), json!("live"));
    out.insert("stale".into(), json!(true));
    out.insert("warning".into(), json!(warning));
    out.insert("control".into(), json!({ "enabled": false, "sent": false }));
    Value::Object(out)
}

/// Extract recent chart forecast series from tail of `predictions.jsonl`.
pub fn chart_forecasts(folder: &Path, now: i64) -> Result<Vec<Value>> {
    let path = folder.join("predictions.jsonl");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let mut f = fs::File::open(&path)?;
    let len = f.seek(SeekFrom::End(0))?;
    let start = len.saturating_sub(4 * 1024 * 1024);
    f.seek(SeekFrom::Start(start))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    let slice = if start > 0 {
        match buf.iter().position(|&b| b == b'\n') {
            Some(pos) => &buf[pos + 1..],
            None => return Ok(Vec::new()),
        }
    } else {
        &buf[..]
    };

    let degree = |v: Option<&Value>| -> Value {
        match v.and_then(|x| x.as_f64()) {
            Some(x) if x.is_finite() && (10.0..=45.0).contains(&x) => json!(x),
            _ => Value::Null,
        }
    };

    let mut rows: BTreeMap<i64, Value> = BTreeMap::new();
    for line in slice.split_inclusive(|&b| b == b'\n') {
        if !line.ends_with(b"\n") {
            continue;
        }
        let Ok(r) = serde_json::from_slice::<Value>(line) else {
            continue;
        };
        if r.get("mode").and_then(|v| v.as_str()) != Some("live")
            || r.get("stale").and_then(|v| v.as_bool()).unwrap_or(false)
        {
            continue;
        }
        let Some(origin) = r.get("origin").and_then(|v| v.as_str()) else {
            continue;
        };
        let Ok(t) = parse_iso_timestamp(origin) else {
            continue;
        };
        let Some(checked) = r.get("checked").and_then(|v| v.as_i64()) else {
            continue;
        };
        if t.rem_euclid(600) != 0
            || rows.contains_key(&t)
            || !(now - 31 * 3600 <= t && t <= checked && checked <= now && checked < t + 600)
        {
            continue;
        }
        let mut fc = Map::new();
        for h in ["1", "3", "6"] {
            fc.insert(
                h.into(),
                json!([
                    degree(r.pointer(&format!("/transition_v1/{h}/profile"))),
                    degree(r.pointer(&format!("/transition_v1/{h}/hold"))),
                    degree(r.pointer(&format!("/heat_shadow/prediction/{h}/hold"))),
                    degree(r.pointer(&format!("/heat_shadow/inertia/hold/{h}"))),
                ]),
            );
        }
        rows.insert(
            t,
            json!({
                "t": t,
                "checked": checked,
                "forecast": fc,
            }),
        );
    }
    Ok(rows.into_values().collect())
}

/// Extract 24-hour aligned timeline of model decisions (from `predictions.jsonl`) paired with
/// actual boiler heating and applied ZONT mode execution (from read-only `points.sqlite`).
pub fn chart_decisions(
    folder: &Path,
    now: i64,
    zont: Option<&ZontConfig>,
    state_root: &Path,
) -> Result<Value> {
    let end = now.div_euclid(600) * 600;
    let start_ts = end - 25 * 3600;
    let summary_start = end - 24 * 3600;

    #[derive(Default)]
    struct PredRow {
        rl_heat: Option<bool>,
        rl_supply: Option<f64>,
        rl_source: Option<&'static str>,
        ml_heat: Option<bool>,
        ml_supply: Option<f64>,
    }

    let mut preds: BTreeMap<i64, PredRow> = BTreeMap::new();
    let jpath = folder.join("predictions.jsonl");
    if jpath.is_file()
        && let Ok(mut f) = fs::File::open(&jpath)
        && let Ok(len) = f.seek(SeekFrom::End(0))
    {
        let offset = len.saturating_sub(4 * 1024 * 1024);
        if f.seek(SeekFrom::Start(offset)).is_ok() {
            let mut buf = Vec::new();
            if f.read_to_end(&mut buf).is_ok() {
                let slice = if offset > 0 {
                    buf.iter()
                        .position(|&b| b == b'\n')
                        .map(|p| &buf[p + 1..])
                        .unwrap_or(&[])
                } else {
                    &buf[..]
                };
                for line in slice.split_inclusive(|&b| b == b'\n') {
                    if !line.ends_with(b"\n") {
                        continue;
                    }
                    let Ok(r) = serde_json::from_slice::<Value>(line) else {
                        continue;
                    };
                    if r.get("mode").and_then(|v| v.as_str()) != Some("live")
                        || r.get("stale").and_then(|v| v.as_bool()).unwrap_or(false)
                    {
                        continue;
                    }
                    let Some(origin) = r.get("origin").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    let Ok(t) = parse_iso_timestamp(origin) else {
                        continue;
                    };
                    let slot = t.div_euclid(600) * 600;
                    if slot < start_ts || slot > end {
                        continue;
                    }
                    let mut row = PredRow::default();
                    if let Some(act) = r.pointer("/heat_shadow/dispatch/actor")
                        && let Some(heat) = act.get("heat").and_then(|v| v.as_bool())
                    {
                        row.rl_heat = Some(heat);
                        row.rl_supply = act
                            .get("supply")
                            .and_then(|v| v.as_f64())
                            .filter(|v| v.is_finite())
                            .map(|v| round_digits(v, 1));
                        row.rl_source = Some("full");
                    } else if let Some(rec) = r.get("recovery") {
                        if let Some(ch) = rec.get("choice").and_then(|v| v.as_f64()).filter(|v| v.is_finite()) {
                            row.rl_heat = Some(ch > 0.0);
                            row.rl_supply = if ch > 0.0 {
                                Some(round_digits(ch, 1))
                            } else {
                                None
                            };
                            row.rl_source = Some("recovery");
                        } else if let (Some(on), Some(n)) = (
                            rec.get("rl_on").and_then(|v| v.as_u64()),
                            rec.get("rl_n").and_then(|v| v.as_u64()),
                        ) && n > 0
                        {
                            if on == 0 {
                                row.rl_heat = Some(false);
                                row.rl_source = Some("recovery");
                            } else if on == n {
                                row.rl_heat = Some(true);
                                row.rl_supply = rec
                                    .pointer("/rl_range/0")
                                    .and_then(|v| v.as_f64())
                                    .filter(|v| v.is_finite())
                                    .map(|v| round_digits(v, 1));
                                row.rl_source = Some("recovery");
                            }
                        }
                    }

                    if let Some(ml) = r.pointer("/heat_shadow/dispatch/water_shadow")
                        && let Some(heat) = ml.get("heat").and_then(|v| v.as_bool())
                    {
                        row.ml_heat = Some(heat);
                        row.ml_supply = ml
                            .get("supply")
                            .and_then(|v| v.as_f64())
                            .filter(|v| v.is_finite())
                            .map(|v| round_digits(v, 1));
                    } else if let Some(rec) = r.get("recovery")
                        && let (Some(on), Some(n)) = (
                            rec.get("ml_on").and_then(|v| v.as_u64()),
                            rec.get("ml_n").and_then(|v| v.as_u64()),
                        )
                        && n > 0
                    {
                        if on == 0 {
                            row.ml_heat = Some(false);
                        } else if on == n {
                            row.ml_heat = Some(true);
                            row.ml_supply = rec
                                .get("ml_supply")
                                .and_then(|v| v.as_f64())
                                .filter(|v| v.is_finite())
                                .map(|v| round_digits(v, 1));
                        }
                    }
                    preds.insert(slot, row);
                }
            }
        }
    }

    let exec_bins = if let Some(z) = zont {
        let mut mode_to_preset = std::collections::HashMap::new();
        if let Ok(ns) = NativeState::read(state_root)
            && let Some(lay) = ns.layout
        {
            for (k, mid) in lay.ids {
                if let Ok(temp) = k.parse::<i64>() {
                    mode_to_preset.insert(mid, temp);
                }
            }
        }
        let ch_p = format!("z3k_boiler_adapter/{}/s/ch", z.adapter_id);
        let bt_p = format!("z3k_boiler_adapter/{}/bt", z.adapter_id);
        let cs_p = format!("z3k_boiler_adapter/{}/cs", z.adapter_id);
        let air_m = format!("z3k_heating_circuit/{}/mode_id", z.air_circuit_id);
        read_recent_execution_bins(
            folder,
            start_ts,
            end,
            &ch_p,
            &bt_p,
            &cs_p,
            &air_m,
            &mode_to_preset,
        )?
    } else {
        BTreeMap::new()
    };

    let mut slots = Vec::with_capacity(151);
    let mut rl_heat_min = 0u32;
    let mut applied_heat_min = 0u32;
    let mut applied_pause_min = 0u32;
    let mut boiler_on_min = 0u32;
    let mut slots_with_rl = 0u32;

    let mut t = start_ts;
    while t <= end {
        let p = preds.get(&t);
        let ex = exec_bins.get(&t);
        if p.is_some() || ex.is_some() {
            let rl_heat = p.and_then(|x| x.rl_heat);
            let applied = ex.map(|x| x.applied.as_str()).unwrap_or("none");
            let boiler_on = ex.and_then(|x| x.boiler_on);
            if t >= summary_start {
                if rl_heat.is_some() {
                    slots_with_rl += 1;
                }
                if rl_heat == Some(true) {
                    rl_heat_min += 10;
                }
                if applied == "heat" {
                    applied_heat_min += 10;
                } else if applied == "pause" {
                    applied_pause_min += 10;
                }
                if boiler_on == Some(true) {
                    boiler_on_min += 10;
                }
            }
            slots.push(json!({
                "t": t,
                "rl_heat": rl_heat,
                "rl_supply": p.and_then(|x| x.rl_supply),
                "rl_source": p.and_then(|x| x.rl_source),
                "ml_heat": p.and_then(|x| x.ml_heat),
                "ml_supply": p.and_then(|x| x.ml_supply),
                "applied": applied,
                "applied_c": ex.and_then(|x| x.applied_c),
                "boiler_on": boiler_on,
                "boiler_flow": ex.and_then(|x| x.boiler_flow),
                "boiler_req": ex.and_then(|x| x.boiler_req),
            }));
        }
        t += 600;
    }

    Ok(json!({
        "at": end,
        "slots": slots,
        "summary": {
            "rl_heat_min": rl_heat_min,
            "applied_heat_min": applied_heat_min,
            "applied_pause_min": applied_pause_min,
            "boiler_on_min": boiler_on_min,
            "slots_with_rl": slots_with_rl,
        }
    }))
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn error_metrics(err: &[f64]) -> Value {
    let n = err.len();
    let mut abs_e: Vec<f64> = err.iter().map(|v| v.abs()).collect();
    abs_e.sort_by(f64::total_cmp);
    let mae = abs_e.iter().sum::<f64>() / (n as f64);
    let bias = err.iter().sum::<f64>() / (n as f64);
    let hits = abs_e.iter().filter(|&&e| e <= 0.5).count();
    json!({
        "n": n,
        "mae": mae,
        "p90": quantile(&abs_e, 0.9),
        "p95": quantile(&abs_e, 0.95),
        "max": *abs_e.last().unwrap(),
        "hits": hits,
        "hit": (hits as f64) / (n as f64),
        "bias": bias,
    })
}

/// Compact `predictions.jsonl` atomically when it exceeds 6 MiB, keeping the trailing `keep_days`.
/// Streams directly to a temp file (O(1) RAM) and skips disk writes if nothing can be reclaimed.
pub fn prune_predictions_journal(journal_path: &Path, keep_days: i64, now: i64) -> Result<usize> {
    if !journal_path.is_file() || keep_days < 35 || now <= 0 {
        return Ok(0);
    }
    let len = fs::metadata(journal_path)?.len();
    if len <= 6 * 1024 * 1024 {
        return Ok(0);
    }
    let cutoff = now.saturating_sub(keep_days.saturating_mul(86_400));
    #[derive(Deserialize)]
    struct OriginOnly<'a> {
        #[serde(default)]
        origin: Option<&'a str>,
    }
    let line_is_kept = |line: &[u8]| -> bool {
        serde_json::from_slice::<OriginOnly<'_>>(line)
            .ok()
            .and_then(|o| o.origin)
            .and_then(|s| parse_iso_timestamp(s).ok())
            .is_some_and(|ts| ts >= cutoff)
    };

    // Pass 1 (read-only): avoid creating or rewriting any file when nothing is droppable
    // or when compacting would empty the entire journal.
    let mut dropped = 0usize;
    let mut kept_count = 0usize;
    {
        let mut reader = BufReader::new(fs::File::open(journal_path)?);
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            if !line.ends_with(b"\n") {
                continue;
            }
            if line_is_kept(&line) {
                kept_count += 1;
            } else {
                dropped += 1;
            }
        }
    }
    if dropped == 0 || kept_count == 0 {
        return Ok(0);
    }

    // Pass 2 (streaming): copy retained lines to an atomic temp file, close both handles, then rename.
    let parent = journal_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp_name = format!(
        ".{}.prune.{}.{}.tmp",
        journal_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("predictions.jsonl"),
        std::process::id(),
        unix_now()
    );
    let tmp_path = parent.join(tmp_name);
    let write_res: std::io::Result<()> = (|| {
        let mut reader = BufReader::new(fs::File::open(journal_path)?);
        let tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let mut writer = BufWriter::new(tmp_file);
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            if !line.ends_with(b"\n") {
                continue;
            }
            if line_is_kept(&line) {
                writer.write_all(&line)?;
            }
        }
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    if let Err(e) = fs::rename(&tmp_path, journal_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e.into());
    }
    #[cfg(unix)]
    if let Ok(dir) = fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(dropped)
}

struct ScoreFrame {
    checked: i64,
    hour: u8,
    minute: u8,
    room: Option<f64>,
    target: Option<f64>,
    short: [Option<f64>; 3],
    transfer: [Option<(f64, f64, bool)>; 3],
    transition: [Option<(f64, Option<f64>)>; 3],
    profile: Option<[f64; 24]>,
}

fn value_i64_lenient(v: Option<&Value>) -> Option<i64> {
    let v = v?;
    v.as_i64().or_else(|| {
        v.as_f64()
            .filter(|x| x.is_finite() && x.abs() <= 4_503_599_627_370_495.0)
            .map(|x| x as i64)
    })
}

/// Score prospective transfer & transition accuracy from `predictions.jsonl` (streaming, compact RAM).
pub fn score_transfer(journal_path: &Path, since: Option<i64>) -> Result<Value> {
    let mut frames: BTreeMap<i64, ScoreFrame> = BTreeMap::new();
    let file = fs::File::open(journal_path)?;
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        if !line.ends_with(b"\n") {
            continue;
        }
        // Parse one line at a time leniently (so malformed optional subfields or float timestamps
        // never drop the entire frame) and retain only the compact ~180B ScoreFrame in memory.
        let Ok(r) = serde_json::from_slice::<Value>(&line) else {
            continue;
        };
        if r.get("mode").and_then(|v| v.as_str()) != Some("live") {
            continue;
        }
        let Some(origin) = r.get("origin").and_then(|v| v.as_str()) else {
            continue;
        };
        let Ok(ts) = parse_iso_timestamp(origin) else {
            continue;
        };
        if since.is_some_and(|s| ts < s) || frames.contains_key(&ts) {
            continue;
        }
        let hour = origin
            .get(11..13)
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(0);
        let minute = origin
            .get(14..16)
            .and_then(|s| s.parse::<u8>().ok())
            .filter(|&m| m < 60)
            .unwrap_or(0);
        let short_obj = r.get("short");
        let short = [
            short_obj.and_then(|m| m.get("1")).and_then(|v| v.as_f64()),
            short_obj.and_then(|m| m.get("3")).and_then(|v| v.as_f64()),
            short_obj.and_then(|m| m.get("6")).and_then(|v| v.as_f64()),
        ];
        let tf_obj = r.get("transfer_v1");
        let parse_tf = |k: &str| -> Option<(f64, f64, bool)> {
            let e = tf_obj?.get(k)?;
            let blend = e.get("blend")?.as_f64()?;
            let guarded = e.get("guarded")?.as_f64()?;
            let extreme = e.get("extreme").and_then(|v| v.as_bool()).unwrap_or(false);
            Some((blend, guarded, extreme))
        };
        let transfer = [parse_tf("1"), parse_tf("3"), parse_tf("6")];
        let tr_obj = r.get("transition_v1");
        let parse_tr = |k: &str| -> Option<(f64, Option<f64>)> {
            let e = tr_obj?.get(k)?;
            let hold = e.get("hold")?.as_f64()?;
            let prof = e.get("profile").and_then(|v| v.as_f64());
            Some((hold, prof))
        };
        let transition = [parse_tr("1"), parse_tr("3"), parse_tr("6")];
        let profile = r
            .get("profile")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                if arr.len() != 24 {
                    return None;
                }
                let mut out = [0.0f64; 24];
                for (i, item) in arr.iter().enumerate() {
                    let x = item.as_f64()?;
                    if !x.is_finite() {
                        return None;
                    }
                    out[i] = x;
                }
                Some(out)
            });
        let vals = r.get("values").and_then(|v| v.as_array());
        frames.insert(
            ts,
            ScoreFrame {
                checked: value_i64_lenient(r.get("checked")).unwrap_or(-1),
                hour,
                minute,
                room: vals.and_then(|a| a.first()).and_then(|v| v.as_f64()),
                target: vals.and_then(|a| a.get(2)).and_then(|v| v.as_f64()),
                short,
                transfer,
                transition,
                profile,
            },
        );
    }

    let mut result = Map::new();
    for (hi, (key, h)) in [("1", 1i64), ("3", 3i64), ("6", 6i64)].into_iter().enumerate() {
        let mut e_short = Vec::new();
        let mut e_blend = Vec::new();
        let mut e_guarded = Vec::new();
        let mut flagged = 0usize;
        let mut candidates = 0usize;

        for (&ts, f) in &frames {
            let Some((blend_v, guard_v, extreme)) = f.transfer[hi] else {
                continue;
            };
            let Some(short_v) = f.short[hi] else {
                continue;
            };
            candidates += 1;
            let due = ts + 3600 * h;
            let Some(target) = frames.get(&due) else {
                continue;
            };
            if !(ts <= f.checked
                && f.checked < (ts + 600).min(due)
                && due <= target.checked
                && target.checked < due + 600)
            {
                continue;
            }
            let Some(actual) = target.room else {
                continue;
            };
            let r0 = short_v - actual;
            let r1 = blend_v - actual;
            let r2 = guard_v - actual;
            if r0.is_finite() && r1.is_finite() && r2.is_finite() {
                e_short.push(r0);
                e_blend.push(r1);
                e_guarded.push(r2);
                if extreme {
                    flagged += 1;
                }
            }
        }

        let mut entry = Map::new();
        entry.insert("issued".into(), json!(candidates));
        entry.insert("matched".into(), json!(e_short.len()));
        entry.insert("extreme".into(), json!(flagged));
        if !e_short.is_empty() {
            entry.insert("short".into(), error_metrics(&e_short));
            entry.insert("blend".into(), error_metrics(&e_blend));
            entry.insert("guarded".into(), error_metrics(&e_guarded));
        }
        entry.insert("transition".into(), compare_plan(&frames, hi, h));
        result.insert(key.into(), Value::Object(entry));
    }
    Ok(Value::Object(result))
}

fn compare_plan(frames: &BTreeMap<i64, ScoreFrame>, hi: usize, h: i64) -> Value {
    let steps = (h * 6) as usize;
    let mut hold_s = Vec::new();
    let mut hold_m = Vec::new();
    let mut prof_s = Vec::new();
    let mut prof_m = Vec::new();
    let mut sw_s = Vec::new();
    let mut sw_m = Vec::new();

    for (&ts, f) in frames {
        let Some((hold_v, prof_opt)) = f.transition[hi] else {
            continue;
        };
        let Some(short_v) = f.short[hi] else {
            continue;
        };
        let mut all_ok = true;
        let mut observed = Vec::with_capacity(steps);
        for j in 0..=steps {
            let slot = ts + (j as i64) * 600;
            let Some(sf) = frames.get(&slot) else {
                all_ok = false;
                break;
            };
            if !(slot <= sf.checked && sf.checked < slot + 600) {
                all_ok = false;
                break;
            }
            if j < steps {
                match sf.target {
                    Some(v) => observed.push(v),
                    None => {
                        all_ok = false;
                        break;
                    }
                }
            }
        }
        if !all_ok {
            continue;
        }
        let Some(actual) = frames[&(ts + h * 3600)].room else {
            continue;
        };
        let base = short_v - actual;
        if observed.iter().all(|&v| (v - observed[0]).abs() <= 0.05) {
            hold_s.push(base);
            hold_m.push(hold_v - actual);
        }
        if let Some(prof_v) = prof_opt
            && let Some(profile) = f.profile
        {
            let hour = f.hour as usize;
            let start_min = hour * 60 + (f.minute as usize);
            let planned: Vec<f64> = (0..steps)
                .map(|j| profile[((start_min + j * 10) / 60) % 24])
                .collect();
            let model_planned_match = (0..steps)
                .all(|j| (planned[j] - profile[(hour + j / 6) % 24]).abs() <= 0.05);
            if model_planned_match
                && observed
                    .iter()
                    .zip(planned.iter())
                    .all(|(&o, &p)| (o - p).abs() <= 0.05)
            {
                prof_s.push(base);
                prof_m.push(prof_v - actual);
                let pmin = planned.iter().copied().fold(f64::INFINITY, f64::min);
                let pmax = planned.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if pmax - pmin > 0.05 {
                    sw_s.push(base);
                    sw_m.push(prof_v - actual);
                }
            }
        }
    }

    let fmt = |s: &[f64], m: &[f64]| -> Value {
        if s.is_empty() {
            json!({ "n": 0 })
        } else {
            json!({
                "n": s.len(),
                "short": error_metrics(s),
                "model": error_metrics(m),
            })
        }
    };
    json!({
        "hold": fmt(&hold_s, &hold_m),
        "profile": fmt(&prof_s, &prof_m),
        "switch": fmt(&sw_s, &sw_m),
    })
}

/// Load channel mapping from `mapping.json` or derive defaults from `ZontConfig`.
pub fn load_mapping_or_default(folder: &Path, zont: &ZontConfig) -> Result<[String; 4]> {
    if !folder.join("mapping.json").is_file() {
        return Ok(zont.monitor_channel_paths());
    }
    let raw: Value = read_json_opt(&folder.join("mapping.json"))?
        .ok_or_else(|| ClimateError::Validation("Missing mapping.json".into()))?;
    let source = raw
        .get("channels")
        .filter(|v| v.is_object())
        .unwrap_or(&raw);
    let keys = ["room", "outside", "setpoint", "boiler_room"];
    let mut out = Vec::with_capacity(4);
    for k in keys {
        let p = source
            .get(k)
            .and_then(|v| v.as_str())
            .ok_or_else(|| ClimateError::Validation(format!("Missing channel {k}")))?;
        out.push(p.to_string());
    }
    let unique: std::collections::HashSet<&String> = out.iter().collect();
    if unique.len() != 4 || !out[2].ends_with("/target_temp") {
        return Err(ClimateError::Validation("Invalid mapping.json".into()));
    }
    Ok(out.try_into().unwrap())
}
