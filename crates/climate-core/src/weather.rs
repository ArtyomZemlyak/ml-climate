//! Parameterized Open-Meteo weather fetching, gzip archival cache, and hourly/10-minute forcing grids.
use crate::config::{ClimateError, Result, WeatherConfig};
use chrono::{DateTime, NaiveDateTime, TimeZone, Utc};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const SOLAR_KEY: &str = "global_tilted_irradiance_previous_day1";
pub const METEO_KEYS: [&str; 4] = [
    "temperature_2m_previous_day1",
    "wind_speed_10m_previous_day1",
    "cloud_cover_previous_day1",
    SOLAR_KEY,
];

const MAX_WEATHER_BYTES: u64 = 16 * 1024 * 1024;
const MAX_FORECAST_HOURS: i64 = 100_000;

static WEATHER_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn weather_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            .timeout(Duration::from_secs(25))
            .max_idle_connections(0)
            .redirects(0)
            .build()
    })
}

fn fetch_open_meteo_json(agent: &ureq::Agent, url: &str) -> Result<Value> {
    for attempt in 0..2 {
        match agent.get(url).call() {
            Ok(resp) => {
                let status = resp.status();
                if !(200..300).contains(&status) {
                    if attempt == 0 {
                        std::thread::sleep(Duration::from_secs(2));
                        continue;
                    }
                    return Err(ClimateError::TransientHttp(format!(
                        "Open-Meteo HTTP {status}"
                    )));
                }
                match read_bounded(resp.into_reader(), MAX_WEATHER_BYTES, "Open-Meteo response") {
                    Ok(body) => match serde_json::from_slice::<Value>(&body) {
                        Ok(doc) => return Ok(doc),
                        Err(e) if attempt == 0 => {
                            let _ = e;
                            std::thread::sleep(Duration::from_secs(2));
                            continue;
                        }
                        Err(e) => return Err(e.into()),
                    },
                    Err(e) if attempt == 0 => {
                        let _ = e;
                        std::thread::sleep(Duration::from_secs(2));
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
            Err(ureq::Error::Status(code, _)) => {
                let transient = code == 429 || code == 408 || code >= 500;
                if transient && attempt == 0 {
                    std::thread::sleep(Duration::from_secs(2));
                    continue;
                }
                return Err(if transient {
                    ClimateError::TransientHttp(format!("Open-Meteo HTTP {code}"))
                } else {
                    ClimateError::Http(format!("Open-Meteo HTTP {code}"))
                });
            }
            Err(ureq::Error::Transport(e)) => {
                if attempt == 0 {
                    std::thread::sleep(Duration::from_secs(2));
                    continue;
                }
                return Err(ClimateError::TransientHttp(e.to_string()));
            }
        }
    }
    Err(ClimateError::TransientHttp(
        "Open-Meteo retries exhausted".into(),
    ))
}

fn read_bounded(reader: impl Read, max_bytes: u64, label: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    reader.take(max_bytes + 1).read_to_end(&mut buf)?;
    if (buf.len() as u64) > max_bytes {
        return Err(ClimateError::Validation(format!(
            "{label} exceeds {max_bytes} byte limit"
        )));
    }
    Ok(buf)
}

fn create_unique_tmp(folder: &Path, name: &str) -> Result<(PathBuf, File)> {
    fs::create_dir_all(folder)?;
    let pid = std::process::id();
    loop {
        let seq = WEATHER_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = folder.join(format!(".tmp.{name}.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => return Ok((candidate, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

fn write_bytes_atomic_in(folder: &Path, fname: &str, bytes: &[u8]) -> Result<()> {
    let dest = folder.join(fname);
    let (tmp, mut f) = create_unique_tmp(folder, fname)?;
    let write_res: Result<()> = (|| {
        f.write_all(bytes)?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();
    drop(f);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    #[cfg(unix)]
    if let Ok(dir) = File::open(folder) {
        dir.sync_all()?;
    }
    Ok(())
}

fn write_gzip_atomic(folder: &Path, fname: &str, payload: &[u8]) -> Result<()> {
    let dest = folder.join(fname);
    let (tmp, f) = create_unique_tmp(folder, fname)?;
    let write_res: Result<()> = (|| {
        let mut enc = GzEncoder::new(f, Compression::default());
        enc.write_all(payload)?;
        enc.finish()?.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    #[cfg(unix)]
    if let Ok(dir) = File::open(folder) {
        dir.sync_all()?;
    }
    Ok(())
}

fn expected_unit(key: &str) -> &'static str {
    match key {
        "temperature_2m_previous_day1" => "°C",
        "wind_speed_10m_previous_day1" => "km/h",
        "cloud_cover_previous_day1" => "%",
        SOLAR_KEY => "W/m²",
        _ => "",
    }
}

fn parse_utc_hour(s: &str) -> Result<i64> {
    let ts = if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        dt.timestamp()
    } else if let Ok(ndt) = NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M") {
        Utc.from_utc_datetime(&ndt).timestamp()
    } else if let Ok(ndt) = NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S") {
        Utc.from_utc_datetime(&ndt).timestamp()
    } else {
        return Err(ClimateError::Validation(format!(
            "Invalid weather archive timestamp: {s}"
        )));
    };
    if ts.rem_euclid(3600) != 0 {
        return Err(ClimateError::Validation(
            "Weather forecast timestamps must be hourly".into(),
        ));
    }
    Ok(ts.div_euclid(3600))
}

/// Extract validated hourly columns for `timeline` (unix hours) from an in-memory Open-Meteo JSON document.
pub fn weather_doc(doc: &Value, keys: &[&str], timeline: &[i64]) -> Result<Vec<Vec<f64>>> {
    if doc.get("utc_offset_seconds").and_then(|v| v.as_i64()) != Some(0) {
        return Err(ClimateError::Validation(
            "Weather archive requires UTC (utc_offset_seconds == 0)".into(),
        ));
    }
    let table = doc
        .get("hourly")
        .and_then(|v| v.as_object())
        .ok_or_else(|| ClimateError::Validation("Missing hourly section".into()))?;
    let units = doc
        .get("hourly_units")
        .and_then(|v| v.as_object())
        .ok_or_else(|| ClimateError::Validation("Missing hourly_units section".into()))?;
    let time_arr = table
        .get("time")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ClimateError::Validation("Missing time array".into()))?;

    let mut timestamps = Vec::with_capacity(time_arr.len());
    for item in time_arr {
        let s = item
            .as_str()
            .ok_or_else(|| ClimateError::Validation("Expected time string".into()))?;
        timestamps.push(parse_utc_hour(s)?);
    }

    if timeline.is_empty() {
        return Err(ClimateError::Validation("Empty timeline".into()));
    }
    let start = timestamps
        .iter()
        .position(|&h| h == timeline[0])
        .ok_or_else(|| ClimateError::Validation("Incomplete weather timeline".into()))?;
    let stop = start
        .checked_add(timeline.len())
        .ok_or_else(|| ClimateError::Validation("Incomplete weather timeline".into()))?;
    if stop > timestamps.len() || timestamps[start..stop] != *timeline {
        return Err(ClimateError::Validation(
            "Incomplete weather timeline".into(),
        ));
    }

    let mut columns = Vec::with_capacity(keys.len());
    for &key in keys {
        let unit = units.get(key).and_then(|v| v.as_str()).unwrap_or("");
        if unit != expected_unit(key) {
            return Err(ClimateError::Validation(format!(
                "Unexpected unit for {key}"
            )));
        }
        let arr = table
            .get(key)
            .and_then(|v| v.as_array())
            .ok_or_else(|| ClimateError::Validation(format!("Missing column {key}")))?;
        if arr.len() < stop {
            return Err(ClimateError::Validation(
                "Incomplete weather timeline".into(),
            ));
        }
        let mut col = Vec::with_capacity(timeline.len());
        for item in &arr[start..stop] {
            let v = item
                .as_f64()
                .ok_or_else(|| ClimateError::Validation("Missing weather value".into()))?;
            if !v.is_finite() {
                return Err(ClimateError::Validation("Non-finite weather value".into()));
            }
            col.push(v);
        }
        columns.push(col);
    }
    Ok(columns)
}

/// Read validated hourly columns for `timeline` (unix hours) from `meteo.json` or `northwest.json`.
pub fn weather_file(path: &Path, keys: &[&str], timeline: &[i64]) -> Result<Vec<Vec<f64>>> {
    let bytes = read_bounded(File::open(path)?, MAX_WEATHER_BYTES, "weather file")?;
    let raw = String::from_utf8(bytes)
        .map_err(|e| ClimateError::Validation(format!("Invalid UTF-8 in weather file: {e}")))?;
    let trimmed = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let doc: Value = serde_json::from_str(trimmed)?;
    weather_doc(&doc, keys, timeline)
}

fn build_forcing_timeline(hours: &[i64]) -> Result<Vec<i64>> {
    if hours.is_empty() {
        return Err(ClimateError::Validation("Empty hours slice".into()));
    }
    let first = hours[0];
    let last = hours
        .last()
        .unwrap()
        .checked_add(24)
        .ok_or_else(|| ClimateError::Validation("Hours range overflow".into()))?;
    let span = last
        .checked_sub(first)
        .ok_or_else(|| ClimateError::Validation("Hours range overflow".into()))?;
    if !(0..=MAX_FORECAST_HOURS).contains(&span) {
        return Err(ClimateError::Validation("Invalid hours range".into()));
    }
    Ok((first..=last).collect())
}

/// Build `[temp, wind, cloud, se, nw]` hourly rows for an exact `timeline` of unix hours from in-memory docs.
pub fn forcing_exact_from_docs(docs: &[Value; 2], timeline: &[i64]) -> Result<Vec<[f64; 5]>> {
    let meteo = weather_doc(&docs[0], &METEO_KEYS, timeline)?;
    let nw = weather_doc(&docs[1], &[SOLAR_KEY], timeline)?;
    let mut out = Vec::with_capacity(timeline.len());
    for i in 0..timeline.len() {
        out.push([meteo[0][i], meteo[1][i], meteo[2][i], meteo[3][i], nw[0][i]]);
    }
    Ok(out)
}

/// Build `[temp, wind, cloud, se, nw]` hourly rows for `[hours[0] ..= hours.last() + 24]` from in-memory docs.
pub fn forcing_from_docs(docs: &[Value; 2], hours: &[i64]) -> Result<Vec<[f64; 5]>> {
    let timeline = build_forcing_timeline(hours)?;
    forcing_exact_from_docs(docs, &timeline)
}

/// Build `[temp, wind, cloud, se, nw]` hourly rows for an exact `timeline` of unix hours from disk files.
pub fn forcing_exact(folder: &Path, timeline: &[i64]) -> Result<Vec<[f64; 5]>> {
    let meteo = weather_file(&folder.join("meteo.json"), &METEO_KEYS, timeline)?;
    let nw = weather_file(&folder.join("northwest.json"), &[SOLAR_KEY], timeline)?;
    let mut out = Vec::with_capacity(timeline.len());
    for i in 0..timeline.len() {
        out.push([meteo[0][i], meteo[1][i], meteo[2][i], meteo[3][i], nw[0][i]]);
    }
    Ok(out)
}

/// Build `[temp, wind, cloud, se, nw]` hourly rows for `[hours[0] ..= hours.last() + 24]`.
pub fn forcing(folder: &Path, hours: &[i64]) -> Result<Vec<[f64; 5]>> {
    let timeline = build_forcing_timeline(hours)?;
    forcing_exact(folder, &timeline)
}

/// Build Open-Meteo query URL from `WeatherConfig`.
pub fn open_meteo_url(cfg: &WeatherConfig, azimuth: i32, hourly_keys: &[&str]) -> String {
    let hourly: Vec<&str> = hourly_keys
        .iter()
        .map(|k| k.strip_suffix("_previous_day1").unwrap_or(k))
        .collect();
    format!(
        "https://api.open-meteo.com/v1/forecast?latitude={}&longitude={}&timezone=GMT&tilt=90&azimuth={azimuth}&past_days=2&forecast_days=3&hourly={}",
        cfg.latitude,
        cfg.longitude,
        hourly.join(",")
    )
}

fn read_cached_weather_docs(path: &Path) -> Result<[Value; 2]> {
    let raw = read_bounded(
        GzDecoder::new(File::open(path)?),
        MAX_WEATHER_BYTES,
        "weather archive",
    )?;
    let mut parsed: Value = serde_json::from_slice(&raw)?;
    let docs_arr = parsed
        .get_mut("docs")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| ClimateError::Validation("Expected two facade forecast docs".into()))?;
    if docs_arr.len() != 2 {
        return Err(ClimateError::Validation(
            "Expected two facade forecast docs".into(),
        ));
    }
    let d1 = docs_arr.pop().unwrap();
    let d0 = docs_arr.pop().unwrap();
    Ok([d0, d1])
}

/// Fetch or load cached Open-Meteo forecast for `origin` (unix hour), returning `(forcing, [meteo_doc, nw_doc])`.
/// When `allow_writes` is false, performs ZERO filesystem writes (`forecast-*.json.gz`, `meteo.json`, `northwest.json`).
pub fn fetch_or_load_weather_docs(
    folder: &Path,
    weather_cfg: &WeatherConfig,
    origin: i64,
    cached_hour: Option<i64>,
    allow_writes: bool,
) -> Result<(Vec<[f64; 5]>, [Value; 2])> {
    let h_start = origin
        .checked_sub(24)
        .ok_or_else(|| ClimateError::Validation("Weather origin underflow".into()))?;
    let h_end = origin
        .checked_add(1)
        .ok_or_else(|| ClimateError::Validation("Weather origin overflow".into()))?;
    let hours: Vec<i64> = (h_start..=h_end).collect();

    let key_hour = cached_hour.unwrap_or(origin);
    let gz_name = format!("forecast-{key_hour}.json.gz");
    let path = folder.join(&gz_name);

    let mut fetched_fresh = false;
    let cached_valid = if path.is_file() {
        match read_cached_weather_docs(&path)
            .and_then(|docs| forcing_from_docs(&docs, &hours).map(|grid| (grid, docs)))
        {
            Ok(pair) => Some(pair),
            Err(e) if cached_hour.is_some() => return Err(e),
            Err(e) => {
                eprintln!(
                    "Warning: cached weather archive {} failed validation ({e}); refetching",
                    path.display()
                );
                None
            }
        }
    } else if cached_hour.is_some() {
        return Err(ClimateError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "Cached forecast missing",
        )));
    } else {
        None
    };

    let (grid, docs) = match cached_valid {
        Some(pair) => pair,
        None => {
            let agent = weather_agent();
            let mut fetched = Vec::with_capacity(2);
            let [az0, az1] = weather_cfg.facade_azimuths;
            for (azimuth, names) in [(az0, METEO_KEYS.as_slice()), (az1, &[SOLAR_KEY][..])] {
                let url = open_meteo_url(weather_cfg, azimuth, names);
                let mut doc = fetch_open_meteo_json(agent, &url)?;
                for section in ["hourly", "hourly_units"] {
                    if let Some(obj) = doc.get_mut(section).and_then(|v| v.as_object_mut()) {
                        for &k in names {
                            let short = k.strip_suffix("_previous_day1").unwrap_or(k);
                            if let Some(v) = obj.remove(short) {
                                obj.insert(k.to_string(), v);
                            }
                        }
                    }
                }
                fetched.push(doc);
            }
            let d1 = fetched.pop().unwrap();
            let d0 = fetched.pop().unwrap();
            let docs = [d0, d1];
            // Validate strictly BEFORE writing any cache file so a bad Open-Meteo response
            // can never poison forecast-<hour>.json.gz or overwrite healthy meteo.json.
            let grid = forcing_from_docs(&docs, &hours)?;
            if allow_writes {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs() as i64;
                let payload = serde_json::to_vec(&json!({ "received": now, "docs": &docs }))?;
                write_gzip_atomic(folder, &gz_name, &payload)?;
                let _ = prune_old_forecasts(folder, 95, now);
            }
            fetched_fresh = true;
            (grid, docs)
        }
    };

    if allow_writes
        && (fetched_fresh
            || !folder.join("meteo.json").is_file()
            || !folder.join("northwest.json").is_file())
    {
        write_bytes_atomic_in(folder, "meteo.json", &serde_json::to_vec(&docs[0])?)?;
        write_bytes_atomic_in(folder, "northwest.json", &serde_json::to_vec(&docs[1])?)?;
    }
    Ok((grid, docs))
}

/// Remove archived `forecast-<hour>.json.gz` files older than `keep_days` (minimum 35 days).
pub fn prune_old_forecasts(folder: &Path, keep_days: i64, now: i64) -> usize {
    if keep_days < 35 || now <= 0 {
        return 0;
    }
    let cutoff_hour = now.div_euclid(3600).saturating_sub(keep_days.saturating_mul(24));
    let Ok(entries) = fs::read_dir(folder) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        let Some(rest) = s
            .strip_prefix("forecast-")
            .and_then(|x| x.strip_suffix(".json.gz"))
        else {
            continue;
        };
        if let Ok(hr) = rest.parse::<i64>()
            && hr < cutoff_hour
            && fs::remove_file(entry.path()).is_ok()
        {
            removed += 1;
        }
    }
    removed
}

/// Fetch or load cached Open-Meteo forecast for `origin` (unix hour), returning `forcing(origin-24..=origin+1)`.
pub fn fetch_or_load_weather(
    folder: &Path,
    weather_cfg: &WeatherConfig,
    origin: i64,
    cached_hour: Option<i64>,
) -> Result<Vec<[f64; 5]>> {
    fetch_or_load_weather_docs(folder, weather_cfg, origin, cached_hour, true)
        .map(|(grid, _)| grid)
}

fn validate_grid_bounds(stamp: i64, stamps: &[i64]) -> Result<(i64, i64, i64)> {
    if stamps.is_empty() {
        return Err(ClimateError::Validation("Empty stamps slice".into()));
    }
    let end_ts = stamp
        .checked_add(36 * 600)
        .ok_or_else(|| ClimateError::Validation("Weather stamp overflow".into()))?;
    if stamps[0] > end_ts {
        return Err(ClimateError::Validation(
            "Weather does not cover planning horizon".into(),
        ));
    }
    let h0 = stamps[0].div_euclid(3600);
    // Only require the exact hourly bracket needed to interpolate up to `end_ts = stamp + 6h`,
    // instead of demanding an unused +24h tail (extends offline weather archive runway by ~18h).
    let h_end = end_ts
        .checked_add(3599)
        .ok_or_else(|| ClimateError::Validation("Weather hour overflow".into()))?
        .div_euclid(3600);
    let hour_span = h_end
        .checked_sub(h0)
        .ok_or_else(|| ClimateError::Validation("Weather hour overflow".into()))?;
    if !(0..=MAX_FORECAST_HOURS).contains(&hour_span) {
        return Err(ClimateError::Validation(
            "Weather does not cover planning horizon".into(),
        ));
    }
    Ok((h0, h_end, end_ts))
}

fn interpolate_weather_grid(
    hourly: &[[f64; 5]],
    h0: i64,
    end_ts: i64,
    stamps: &[i64],
) -> Result<(Vec<[f64; 5]>, Vec<i64>)> {
    if hourly.is_empty() {
        return Err(ClimateError::Validation(
            "Weather does not cover planning horizon".into(),
        ));
    }
    let span = end_ts
        .checked_sub(stamps[0])
        .ok_or_else(|| ClimateError::Validation("Weather stamp overflow".into()))?;
    if span < 0 {
        return Err(ClimateError::Validation(
            "Weather does not cover planning horizon".into(),
        ));
    }
    let cap = (span / 600 + 1) as usize;
    let mut weather_ts = Vec::with_capacity(cap);
    let mut t = stamps[0];
    while t <= end_ts {
        weather_ts.push(t);
        match t.checked_add(600) {
            Some(next) => t = next,
            None => break,
        }
    }
    if weather_ts.is_empty() {
        return Err(ClimateError::Validation(
            "Weather does not cover planning horizon".into(),
        ));
    }
    let max_idx = (hourly.len() - 1) as f64;
    let q_first = (weather_ts[0] as f64) / 3600.0 - (h0 as f64);
    let q_last = (*weather_ts.last().unwrap() as f64) / 3600.0 - (h0 as f64);
    if q_first < 0.0 || q_last > max_idx {
        return Err(ClimateError::Validation(
            "Weather does not cover planning horizon".into(),
        ));
    }
    let mut w = Vec::with_capacity(weather_ts.len());
    for &ts in &weather_ts {
        let q = (ts as f64) / 3600.0 - (h0 as f64);
        let lo = (q.floor() as usize).min(hourly.len() - 1);
        let hi = (lo + 1).min(hourly.len() - 1);
        let frac = q - (lo as f64);
        let mut row = [0.0; 5];
        for c in 0..5 {
            row[c] = hourly[lo][c] + frac * (hourly[hi][c] - hourly[lo][c]);
        }
        w.push(row);
    }
    Ok((w, weather_ts))
}

/// Linearly interpolate in-memory hourly forcing docs onto 10-minute `weather_ts` from `stamps[0]` through `stamp + 36*600`.
pub fn weather_grid_from_docs(
    docs: &[Value; 2],
    stamp: i64,
    stamps: &[i64],
) -> Result<(Vec<[f64; 5]>, Vec<i64>)> {
    let (h0, h_end, end_ts) = validate_grid_bounds(stamp, stamps)?;
    let hours: Vec<i64> = (h0..=h_end).collect();
    let hourly = forcing_exact_from_docs(docs, &hours)?;
    interpolate_weather_grid(&hourly, h0, end_ts, stamps)
}

/// Linearly interpolate hourly forcing onto 10-minute `weather_ts` from `stamps[0]` through `stamp + 36*600`.
pub fn weather_grid(
    folder: &Path,
    stamp: i64,
    stamps: &[i64],
) -> Result<(Vec<[f64; 5]>, Vec<i64>)> {
    let (h0, h_end, end_ts) = validate_grid_bounds(stamp, stamps)?;
    let hours: Vec<i64> = (h0..=h_end).collect();
    let hourly = forcing_exact(folder, &hours)?;
    interpolate_weather_grid(&hourly, h0, end_ts, stamps)
}

#[allow(dead_code)]
pub fn unit_map() -> HashMap<&'static str, &'static str> {
    METEO_KEYS.iter().map(|&k| (k, expected_unit(k))).collect()
}

fn ingest_hourly_docs(
    docs: &[Value; 2],
    key_hour: i64,
    min_h: i64,
    max_h: i64,
    hourly: &mut HashMap<i64, (i64, [f64; 5])>,
) {
    if docs[0].get("utc_offset_seconds").and_then(|v| v.as_i64()) != Some(0)
        || docs[1].get("utc_offset_seconds").and_then(|v| v.as_i64()) != Some(0)
    {
        return;
    }
    let (Some(t0), Some(t1)) = (
        docs[0].get("hourly").and_then(|v| v.as_object()),
        docs[1].get("hourly").and_then(|v| v.as_object()),
    ) else {
        return;
    };
    let (Some(times0), Some(times1)) = (
        t0.get("time").and_then(|v| v.as_array()),
        t1.get("time").and_then(|v| v.as_array()),
    ) else {
        return;
    };
    let mut nw_by_hour: HashMap<i64, f64> = HashMap::new();
    if let Some(nw_arr) = t1.get(SOLAR_KEY).and_then(|v| v.as_array()) {
        for (ts_v, val_v) in times1.iter().zip(nw_arr.iter()) {
            if let (Some(s), Some(v)) = (ts_v.as_str(), val_v.as_f64())
                && v.is_finite()
                && let Ok(h) = parse_utc_hour(s)
                && (min_h..=max_h).contains(&h)
            {
                nw_by_hour.insert(h, v);
            }
        }
    }
    let cols: [Option<&Vec<Value>>; 4] = [
        t0.get(METEO_KEYS[0]).and_then(|v| v.as_array()),
        t0.get(METEO_KEYS[1]).and_then(|v| v.as_array()),
        t0.get(METEO_KEYS[2]).and_then(|v| v.as_array()),
        t0.get(METEO_KEYS[3]).and_then(|v| v.as_array()),
    ];
    let (Some(c0), Some(c1), Some(c2), Some(c3)) = (cols[0], cols[1], cols[2], cols[3]) else {
        return;
    };
    let n = times0.len().min(c0.len()).min(c1.len()).min(c2.len()).min(c3.len());
    for i in 0..n {
        let Some(s) = times0[i].as_str() else { continue };
        let Ok(h) = parse_utc_hour(s) else { continue };
        if !(min_h..=max_h).contains(&h) {
            continue;
        }
        let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
            c0[i].as_f64(),
            c1[i].as_f64(),
            c2[i].as_f64(),
            c3[i].as_f64(),
        ) else {
            continue;
        };
        let v4 = nw_by_hour.get(&h).copied().unwrap_or(0.0);
        if !(v0.is_finite() && v1.is_finite() && v2.is_finite() && v3.is_finite() && v4.is_finite())
        {
            continue;
        }
        // Prefer closest realized observation (key_hour >= h) over future forecast
        let prio = if key_hour >= h {
            key_hour - h
        } else {
            10_000 + (h - key_hour)
        };
        let replace = match hourly.get(&h) {
            None => true,
            Some(&(prev_prio, _)) => prio < prev_prio,
        };
        if replace {
            hourly.insert(h, (prio, [v0, v1, v2, v3, v4]));
        }
    }
}

/// Reconstruct a 10-minute `[temp, wind, cloud, se, nw]` weather grid over `stamps` (+ 36 future steps)
/// from archived `forecast-*.json.gz` files in `folder`, gracefully falling back to `[fallback_air, 7, 50, 0, 0]`
/// for any hours without cached weather. Returns `(grid, cached_steps_used)`.
pub fn load_archived_weather_grid(
    folder: &Path,
    stamps: &[i64],
    fallback_air: &[f64],
) -> (Vec<[f64; 5]>, usize) {
    if stamps.is_empty() {
        return (Vec::new(), 0);
    }
    let min_h = stamps[0].div_euclid(3600);
    let max_ts = stamps[stamps.len() - 1] + 36 * 600;
    let max_h = max_ts.div_euclid(3600) + 1;

    let mut archives: Vec<(i64, PathBuf)> = Vec::new();
    if let Ok(rd) = fs::read_dir(folder) {
        for entry in rd.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if let Some(rest) = s
                .strip_prefix("forecast-")
                .and_then(|r| r.strip_suffix(".json.gz"))
                && let Ok(h) = rest.parse::<i64>()
                && h + 72 >= min_h
                && h - 48 <= max_h
            {
                archives.push((h, entry.path()));
            }
        }
    }
    archives.sort_by_key(|(h, _)| *h);

    // Subsample densely archived hourly files to at most ~1 file per 6 hours (each spans 120h)
    let mut selected: Vec<(i64, PathBuf)> = Vec::new();
    let mut last_kept: Option<i64> = None;
    for (idx, (h, p)) in archives.iter().enumerate() {
        let is_edge = idx == 0 || idx + 1 == archives.len();
        if is_edge || last_kept.is_none_or(|prev| *h - prev >= 6) {
            selected.push((*h, p.clone()));
            last_kept = Some(*h);
        }
    }

    let mut hourly: HashMap<i64, (i64, [f64; 5])> = HashMap::new();
    for (key_hour, path) in selected {
        let Ok(file) = File::open(&path) else { continue };
        let Ok(raw) = read_bounded(GzDecoder::new(file), MAX_WEATHER_BYTES, "weather archive")
        else {
            continue;
        };
        let Ok(mut parsed) = serde_json::from_slice::<Value>(&raw) else {
            continue;
        };
        let Some(docs_arr) = parsed.get_mut("docs").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        if docs_arr.len() != 2 {
            continue;
        }
        let d1 = docs_arr.pop().unwrap();
        let d0 = docs_arr.pop().unwrap();
        ingest_hourly_docs(&[d0, d1], key_hour, min_h, max_h, &mut hourly);
    }

    // Also inspect latest meteo.json + northwest.json if present as low-priority fallback
    if let (Ok(b0), Ok(b1)) = (
        File::open(folder.join("meteo.json"))
            .map_err(ClimateError::from)
            .and_then(|f| read_bounded(f, MAX_WEATHER_BYTES, "meteo.json")),
        File::open(folder.join("northwest.json"))
            .map_err(ClimateError::from)
            .and_then(|f| read_bounded(f, MAX_WEATHER_BYTES, "northwest.json")),
    ) && let (Ok(d0), Ok(d1)) = (
        serde_json::from_slice::<Value>(&b0),
        serde_json::from_slice::<Value>(&b1),
    ) {
        ingest_hourly_docs(&[d0, d1], max_h + 40_000, min_h, max_h, &mut hourly);
    }

    let mut out = Vec::with_capacity(stamps.len() + 36);
    let mut cached_steps = 0usize;
    let mut last_air = fallback_air
        .iter()
        .copied()
        .find(|v| v.is_finite())
        .unwrap_or(-10.0);

    for idx in 0..(stamps.len() + 36) {
        let ts = if idx < stamps.len() {
            if let Some(&a) = fallback_air.get(idx)
                && a.is_finite()
            {
                last_air = a;
            }
            stamps[idx]
        } else {
            stamps[stamps.len() - 1] + ((idx + 1 - stamps.len()) as i64) * 600
        };
        let is_active_step =
            idx >= stamps.len() || fallback_air.get(idx).is_some_and(|v| v.is_finite());
        let h_lo = ts.div_euclid(3600);
        let h_hi = h_lo + 1;
        let frac = (ts.rem_euclid(3600) as f64) / 3600.0;
        let row = match (hourly.get(&h_lo), hourly.get(&h_hi)) {
            (Some((_, r0)), Some((_, r1))) => {
                if is_active_step {
                    cached_steps += 1;
                }
                let mut r = [0.0; 5];
                for c in 0..5 {
                    r[c] = r0[c] + frac * (r1[c] - r0[c]);
                }
                r
            }
            (Some((_, r0)), None) => {
                if is_active_step {
                    cached_steps += 1;
                }
                *r0
            }
            (None, Some((_, r1))) => {
                if is_active_step {
                    cached_steps += 1;
                }
                *r1
            }
            (None, None) => [last_air, 7.0, 50.0, 0.0, 0.0],
        };
        out.push(row);
    }
    (out, cached_steps)
}

/// Fast read-only inventory of archived `forecast-*.json.gz` files for the Learning dashboard.
#[derive(Debug, Clone, serde::Serialize)]
pub struct WeatherArchiveStats {
    pub files: usize,
    pub hours_covered: usize,
    pub window_hours: usize,
    pub coverage_pct: f64,
    pub ready_for_retrain: bool,
}

/// Count how many hours in the trailing `window_days` window are covered by archived
/// `forecast-<hour>.json.gz` filenames (each covers `[h-48..=h]` realized hours; zero decompression).
pub fn weather_archive_stats(folder: &Path, now_ts: i64, window_days: usize) -> WeatherArchiveStats {
    let window_hours = window_days.clamp(1, 90) * 24;
    let end_h = now_ts.div_euclid(3600);
    let start_h = end_h - (window_hours as i64) + 1;
    let mut covered = vec![false; window_hours];
    let mut files = 0usize;

    if let Ok(rd) = fs::read_dir(folder) {
        for entry in rd.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if let Some(rest) = s
                .strip_prefix("forecast-")
                .and_then(|r| r.strip_suffix(".json.gz"))
                && let Ok(h) = rest.parse::<i64>()
            {
                // Each Open-Meteo archive includes past_days=2 realized hours [h - 48 ..= h]
                let lo = h.saturating_sub(48).max(start_h);
                let hi = h.min(end_h);
                if lo <= hi {
                    files += 1;
                    for hr in lo..=hi {
                        let idx = (hr - start_h) as usize;
                        if idx < window_hours {
                            covered[idx] = true;
                        }
                    }
                }
            }
        }
    }
    let hours_covered = covered.into_iter().filter(|&b| b).count();
    let coverage_pct = ((100.0 * (hours_covered as f64) / (window_hours as f64)) * 10.0).round() / 10.0;
    WeatherArchiveStats {
        files,
        hours_covered,
        window_hours,
        coverage_pct,
        ready_for_retrain: coverage_pct >= 75.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_doc(times: &[&str], temps: &[f64], winds: &[f64], clouds: &[f64], se: &[f64], nw: &[f64]) -> [Value; 2] {
        let d0 = json!({
            "utc_offset_seconds": 0,
            "hourly": {
                "time": times,
                "temperature_2m_previous_day1": temps,
                "wind_speed_10m_previous_day1": winds,
                "cloud_cover_previous_day1": clouds,
                "global_tilted_irradiance_previous_day1": se,
            }
        });
        let d1 = json!({
            "utc_offset_seconds": 0,
            "hourly": {
                "time": times,
                "global_tilted_irradiance_previous_day1": nw,
            }
        });
        [d0, d1]
    }

    #[test]
    fn archived_weather_grid_prefers_realized_over_stale_forecast_and_falls_back() {
        let dir = std::env::temp_dir().join(format!(
            "ml_climate_weather_arch_{}_{}",
            std::process::id(),
            crate::config::unix_now()
        ));
        fs::create_dir_all(&dir).unwrap();
        // Base hour: 2026-01-15T10:00Z = unix hour 491242
        let h0 = parse_utc_hour("2026-01-15T10:00").unwrap();
        let times = ["2026-01-15T10:00", "2026-01-15T11:00"];
        // Earlier forecast (key_hour = h0 - 12, future forecast for h0) has temp = -5.0, se = 50.0
        let stale_docs = make_doc(&times, &[-5.0, -4.0], &[10.0, 10.0], &[80.0, 80.0], &[50.0, 60.0], &[10.0, 10.0]);
        write_gzip_atomic(
            &dir,
            &format!("forecast-{}.json.gz", h0 - 12),
            &serde_json::to_vec(&json!({"received": 0, "docs": stale_docs})).unwrap(),
        )
        .unwrap();
        // Later archive (key_hour = h0 + 1, realized observation for h0) has temp = -11.0, se = 180.0
        let obs_docs = make_doc(&times, &[-11.0, -10.0], &[6.0, 6.0], &[20.0, 20.0], &[180.0, 200.0], &[25.0, 35.0]);
        write_gzip_atomic(
            &dir,
            &format!("forecast-{}.json.gz", h0 + 1),
            &serde_json::to_vec(&json!({"received": 0, "docs": obs_docs})).unwrap(),
        )
        .unwrap();

        // Stamps: 10:00, 10:30 (halfway interpolated), and 20:00 (missing -> fallback)
        let stamps = [h0 * 3600, h0 * 3600 + 1800, (h0 + 10) * 3600];
        let fallback_air = [-12.5, -12.0, -15.5];
        let (grid, cached) = load_archived_weather_grid(&dir, &stamps, &fallback_air);
        assert_eq!(grid.len(), stamps.len() + 36);
        assert_eq!(cached, 2, "only the first 2 stamps are covered by archived hours");
        // Must pick realized -11.0 / 180.0 over stale forecast -5.0 / 50.0
        assert!((grid[0][0] - (-11.0)).abs() < 1e-9);
        assert!((grid[0][3] - 180.0).abs() < 1e-9);
        assert!((grid[0][4] - 25.0).abs() < 1e-9);
        // 10:30 linearly interpolated halfway between 10:00 and 11:00
        assert!((grid[1][0] - (-10.5)).abs() < 1e-9);
        assert!((grid[1][3] - 190.0).abs() < 1e-9);
        // 20:00 falls back to outdoor sensor -15.5 with neutral wind/cloud/sun
        assert!((grid[2][0] - (-15.5)).abs() < 1e-9);
        assert!((grid[2][1] - 7.0).abs() < 1e-9);
        assert!((grid[2][3] - 0.0).abs() < 1e-9);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn weather_archive_stats_counts_30d_coverage_and_gate() {
        let dir = std::env::temp_dir().join(format!(
            "ml_climate_weather_stats_{}_{}",
            std::process::id(),
            crate::config::unix_now()
        ));
        fs::create_dir_all(&dir).unwrap();
        let now_h = 500_000i64;
        let now_ts = now_h * 3600 + 123;
        // 1 file covers 49 realized hours [h-48..=h] out of 720h (< 75%)
        fs::write(dir.join(format!("forecast-{now_h}.json.gz")), b"").unwrap();
        let s1 = weather_archive_stats(&dir, now_ts, 30);
        assert_eq!(s1.files, 1);
        assert_eq!(s1.hours_covered, 49);
        assert_eq!(s1.window_hours, 720);
        assert!(!s1.ready_for_retrain);

        // Add files every 48h across 30 days -> full 100% coverage -> ready_for_retrain = true
        for step in 1..=16 {
            let h = now_h - step * 48;
            fs::write(dir.join(format!("forecast-{h}.json.gz")), b"").unwrap();
        }
        // Corrupt/extreme filename must not overflow or panic
        fs::write(dir.join(format!("forecast-{}.json.gz", i64::MIN)), b"").unwrap();
        let s2 = weather_archive_stats(&dir, now_ts, 30);
        assert_eq!(s2.hours_covered, 720);
        assert!((s2.coverage_pct - 100.0).abs() < 1e-9);
        assert!(s2.ready_for_retrain);
        let _ = fs::remove_dir_all(&dir);
    }
}
