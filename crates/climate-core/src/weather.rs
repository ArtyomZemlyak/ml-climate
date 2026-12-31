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
            .timeout(Duration::from_secs(25))
            .redirects(0)
            .build()
    })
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

/// Build `[temp, wind, cloud, se, nw]` hourly rows for `[hours[0] ..= hours.last() + 24]` from in-memory docs.
pub fn forcing_from_docs(docs: &[Value; 2], hours: &[i64]) -> Result<Vec<[f64; 5]>> {
    let timeline = build_forcing_timeline(hours)?;
    let meteo = weather_doc(&docs[0], &METEO_KEYS, &timeline)?;
    let nw = weather_doc(&docs[1], &[SOLAR_KEY], &timeline)?;
    let mut out = Vec::with_capacity(timeline.len());
    for i in 0..timeline.len() {
        out.push([meteo[0][i], meteo[1][i], meteo[2][i], meteo[3][i], nw[0][i]]);
    }
    Ok(out)
}

/// Build `[temp, wind, cloud, se, nw]` hourly rows for `[hours[0] ..= hours.last() + 24]`.
pub fn forcing(folder: &Path, hours: &[i64]) -> Result<Vec<[f64; 5]>> {
    let timeline = build_forcing_timeline(hours)?;
    let meteo = weather_file(&folder.join("meteo.json"), &METEO_KEYS, &timeline)?;
    let nw = weather_file(&folder.join("northwest.json"), &[SOLAR_KEY], &timeline)?;
    let mut out = Vec::with_capacity(timeline.len());
    for i in 0..timeline.len() {
        out.push([meteo[0][i], meteo[1][i], meteo[2][i], meteo[3][i], nw[0][i]]);
    }
    Ok(out)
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

/// Fetch or load cached Open-Meteo forecast for `origin` (unix hour), returning `(forcing, [meteo_doc, nw_doc])`.
/// When `allow_writes` is false, performs ZERO filesystem writes (`forecast-*.json.gz`, `meteo.json`, `northwest.json`).
pub fn fetch_or_load_weather_docs(
    folder: &Path,
    weather_cfg: &WeatherConfig,
    origin: i64,
    cached_hour: Option<i64>,
    allow_writes: bool,
) -> Result<(Vec<[f64; 5]>, [Value; 2])> {
    let key_hour = cached_hour.unwrap_or(origin);
    let gz_name = format!("forecast-{key_hour}.json.gz");
    let path = folder.join(&gz_name);

    let docs: [Value; 2] = if path.is_file() {
        let raw = read_bounded(
            GzDecoder::new(File::open(&path)?),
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
        [d0, d1]
    } else {
        if cached_hour.is_some() {
            return Err(ClimateError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "Cached forecast missing",
            )));
        }
        let agent = weather_agent();
        let mut fetched = Vec::with_capacity(2);
        let [az0, az1] = weather_cfg.facade_azimuths;
        for (azimuth, names) in [(az0, METEO_KEYS.as_slice()), (az1, &[SOLAR_KEY][..])] {
            let url = open_meteo_url(weather_cfg, azimuth, names);
            let resp = agent
                .get(&url)
                .call()
                .map_err(|e| ClimateError::Http(e.to_string()))?;
            let body = read_bounded(resp.into_reader(), MAX_WEATHER_BYTES, "Open-Meteo response")?;
            let mut doc: Value = serde_json::from_slice(&body)?;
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
        if allow_writes {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as i64;
            let payload = serde_json::to_vec(&json!({ "received": now, "docs": &docs }))?;
            write_gzip_atomic(folder, &gz_name, &payload)?;
        }
        docs
    };

    let h_start = origin
        .checked_sub(24)
        .ok_or_else(|| ClimateError::Validation("Weather origin underflow".into()))?;
    let h_end = origin
        .checked_add(1)
        .ok_or_else(|| ClimateError::Validation("Weather origin overflow".into()))?;
    let hours: Vec<i64> = (h_start..=h_end).collect();
    let grid = forcing_from_docs(&docs, &hours)?;
    if allow_writes {
        write_bytes_atomic_in(folder, "meteo.json", &serde_json::to_vec(&docs[0])?)?;
        write_bytes_atomic_in(folder, "northwest.json", &serde_json::to_vec(&docs[1])?)?;
    }
    Ok((grid, docs))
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
    let h_end = stamp
        .div_euclid(3600)
        .checked_add(1)
        .ok_or_else(|| ClimateError::Validation("Weather hour overflow".into()))?;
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
    let hourly = forcing_from_docs(docs, &hours)?;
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
    let hourly = forcing(folder, &hours)?;
    interpolate_weather_grid(&hourly, h0, end_ts, stamps)
}

#[allow(dead_code)]
pub fn unit_map() -> HashMap<&'static str, &'static str> {
    METEO_KEYS.iter().map(|&k| (k, expected_unit(k))).collect()
}
