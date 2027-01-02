//! Generic SQLite telemetry store (`points.sqlite`), delta-row unpacking, as-of alignment,
//! `mode_id`-scoped setpoint masking, `10min.csv` export, and boiler adapter status queries.
use crate::config::{format_local_minute, local_hour, ClimateError, Result};
use rusqlite::{params, Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static CSV_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub const MONITOR_KEYS: [&str; 4] = ["room", "outside", "setpoint", "boiler_room"];
pub const MONITOR_CAPS: [i64; 4] = [1800, 5400, 36 * 3600, 1800];

/// Parameters for generic read-only `mode_id`-scoped setpoint masking.
/// Masks synthetic `parked_temp_c` (e.g. `22.0 °C`) logged ONLY while `mode_path` holds one of
/// `lease_mode_ids`, restoring `schedule[local_hour(tz_offset_hours, ts)]`.
#[derive(Debug, Clone)]
pub struct SetpointMask {
    pub mode_path: String,
    pub lease_mode_ids: HashSet<i64>,
    pub parked_temp_c: f64,
    pub schedule: [f64; 24],
    pub tz_offset_hours: i32,
}

impl SetpointMask {
    /// Apply `mode_id`-scoped setpoint masking to aligned `target_vals` using read-only SQLite `db`.
    pub fn apply(&self, db: &Connection, grid: &[i64], target_vals: &mut [f64]) -> Result<()> {
        if grid.is_empty()
            || target_vals.len() != grid.len()
            || self.lease_mode_ids.is_empty()
            || !self.parked_temp_c.is_finite()
        {
            return Ok(());
        }
        let limit = MONITOR_CAPS[2];
        let rows = query_series(db, &self.mode_path, grid[0] - limit, *grid.last().unwrap())?;
        if rows.is_empty() {
            return Ok(());
        }
        let mode_vals = asof_slice(&rows, grid, limit);
        for (idx, t_val) in target_vals.iter_mut().enumerate() {
            if *t_val == self.parked_temp_c {
                let mv = mode_vals[idx];
                if mv.is_finite()
                    && mv.fract() == 0.0
                    && self.lease_mode_ids.contains(&(mv as i64))
                {
                    *t_val = self.schedule[local_hour(self.tz_offset_hours, grid[idx])];
                }
            }
        }
        Ok(())
    }
}

/// Unpack delta-time encoded rows `[[t0, v0], [-dt1, v1], ...]`.
pub fn unpack_rows(rows: &[Value]) -> Result<Vec<(i64, Vec<Value>)>> {
    let mut out = Vec::with_capacity(rows.len());
    let mut stamp: Option<i64> = None;
    for item in rows {
        let arr = item
            .as_array()
            .ok_or_else(|| ClimateError::Validation("Expected row array".into()))?;
        if arr.is_empty() {
            continue;
        }
        let delta = arr[0]
            .as_i64()
            .ok_or_else(|| ClimateError::Validation("Expected integer delta timestamp".into()))?;
        let ts = if delta > 0 {
            stamp = Some(delta);
            delta
        } else {
            let prev = stamp.ok_or_else(|| {
                ClimateError::Validation("Series missing initial absolute timestamp".into())
            })?;
            let next = prev - delta;
            stamp = Some(next);
            next
        };
        out.push((ts, arr[1..].to_vec()));
    }
    Ok(out)
}

/// Recursively extract `(path, rows)` pairs from nested history JSON responses.
pub fn collect_arrays<'a>(data: &'a Value, prefix: &str, out: &mut Vec<(String, &'a [Value])>) {
    match data {
        Value::Object(map) => {
            for (k, v) in map {
                let next = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}/{k}")
                };
                collect_arrays(v, &next, out);
            }
        }
        Value::Array(arr) if !arr.is_empty() => {
            if let Some(first) = arr[0].as_array() {
                if !first.is_empty() && first[0].is_i64() {
                    out.push((prefix.to_string(), arr.as_slice()));
                } else {
                    for (i, v) in arr.iter().enumerate() {
                        let next = if prefix.is_empty() {
                            i.to_string()
                        } else {
                            format!("{prefix}/{i}")
                        };
                        collect_arrays(v, &next, out);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Save history response into `points.sqlite`.
pub fn save_points(folder: &Path, data: &Value, start: i64, end: i64) -> Result<usize> {
    fs::create_dir_all(folder)?;
    let mut db = Connection::open(folder.join("points.sqlite"))?;
    db.busy_timeout(std::time::Duration::from_secs(30))?;
    // Keep DELETE journal mode so strict read-only systemd sandboxes (`ReadOnlyPaths=/var/lib/ml-climate`
    // in `ml-climate-retrain.service`) never fail trying to create/mmap `-shm` files.
    let _ = db.execute_batch("PRAGMA journal_mode = DELETE; PRAGMA synchronous = NORMAL;");
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS points(path TEXT, ts INTEGER, val REAL, PRIMARY KEY(path,ts));
         CREATE INDEX IF NOT EXISTS adapter_times ON points(ts) WHERE path GLOB 'z3k_boiler_adapter/*';",
    )?;

    let mut extracted = Vec::new();
    collect_arrays(data, "", &mut extracted);

    let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let mut inserted = 0usize;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO points VALUES(?1, ?2, ?3)
             ON CONFLICT(path, ts) DO UPDATE SET val = excluded.val
             WHERE points.val IS NOT excluded.val",
        )?;
        for (path, rows) in extracted {
            let keep = path.starts_with("z3k_temperature/")
                || path.starts_with("z3k_boiler_adapter/")
                || path.ends_with("/temperature")
                || path.ends_with("/target_temp")
                || path.ends_with("/setpoint_temp")
                || path.ends_with("/worktime")
                || path.ends_with("/status")
                || path.ends_with("/mode_id");
            if !keep {
                continue;
            }
            for (ts, vals) in unpack_rows(rows)? {
                if ts < start || ts > end {
                    continue;
                }
                let first = vals.first();
                if path.starts_with("z3k_boiler_adapter/") && path.ends_with("/s") {
                    let valid_flags: Option<Vec<&str>> = first.and_then(|v| {
                        let a = v.as_array()?;
                        let mut s = Vec::with_capacity(a.len());
                        for item in a {
                            s.push(item.as_str()?);
                        }
                        Some(s)
                    });
                    for flag in ["ch", "fl", "dhw", "f"] {
                        let val: Option<f64> = valid_flags
                            .as_ref()
                            .map(|fl| if fl.contains(&flag) { 1.0 } else { 0.0 });
                        let p = format!("{path}/{flag}");
                        stmt.execute(params![p, ts, val])?;
                        inserted += 1;
                    }
                } else {
                    let val = first
                        .and_then(|v| if v.is_boolean() { None } else { v.as_f64() })
                        .filter(|v| v.is_finite());
                    stmt.execute(params![path, ts, val])?;
                    inserted += 1;
                }
            }
        }
    }
    tx.commit()?;
    Ok(inserted)
}

/// Insert flat `(path, ts, val)` telemetry points directly into `points.sqlite` (for any backend).
pub fn save_flat_points(folder: &Path, points: &[(&str, i64, Option<f64>)]) -> Result<usize> {
    fs::create_dir_all(folder)?;
    let mut db = Connection::open(folder.join("points.sqlite"))?;
    db.busy_timeout(std::time::Duration::from_secs(30))?;
    // Keep DELETE journal mode so strict read-only systemd sandboxes (`ReadOnlyPaths=/var/lib/ml-climate`
    // in `ml-climate-retrain.service`) never fail trying to create/mmap `-shm` files.
    let _ = db.execute_batch("PRAGMA journal_mode = DELETE; PRAGMA synchronous = NORMAL;");
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS points(path TEXT, ts INTEGER, val REAL, PRIMARY KEY(path,ts));
         CREATE INDEX IF NOT EXISTS adapter_times ON points(ts) WHERE path GLOB 'z3k_boiler_adapter/*';",
    )?;
    let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let mut inserted = 0usize;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO points VALUES(?1, ?2, ?3)
             ON CONFLICT(path, ts) DO UPDATE SET val = excluded.val
             WHERE points.val IS NOT excluded.val",
        )?;
        for &(path, ts, val) in points {
            let clean = val.filter(|v| v.is_finite());
            stmt.execute(params![path, ts, clean])?;
            inserted += 1;
        }
    }
    tx.commit()?;
    Ok(inserted)
}

/// Prune `points.sqlite` rows older than `keep_days` (keeping at least 90 days for retraining).
/// Uses a loose index scan on `PRIMARY KEY(path, ts)` and short per-path immediate transactions
/// to avoid a multi-second exclusive full-table scan lock.
pub fn prune_old_points(folder: &Path, keep_days: i64, now: i64) -> Result<usize> {
    let db_path = folder.join("points.sqlite");
    if !db_path.is_file() || keep_days < 90 || now <= 0 {
        return Ok(0);
    }
    let cutoff = now.saturating_sub(keep_days.saturating_mul(86_400));
    let mut db = Connection::open(&db_path)?;
    db.busy_timeout(std::time::Duration::from_secs(15))?;
    let _ = db.execute_batch("PRAGMA journal_mode = DELETE; PRAGMA synchronous = NORMAL;");
    let paths: Vec<String> = {
        let mut stmt = db.prepare(
            "WITH RECURSIVE paths(p) AS (
                SELECT min(path) FROM points
                UNION ALL
                SELECT (SELECT min(path) FROM points WHERE path > p) FROM paths WHERE p IS NOT NULL
             )
             SELECT p FROM paths WHERE p IS NOT NULL",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        out
    };
    let mut deleted = 0usize;
    for path in paths {
        let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        deleted += tx.execute(
            "DELETE FROM points WHERE path = ?1 AND ts < ?2",
            params![path, cutoff],
        )?;
        tx.commit()?;
    }
    Ok(deleted)
}

/// Open `points.sqlite` in read-only mode.
pub fn open_readonly(folder: &Path) -> Result<Connection> {
    let db = Connection::open_with_flags(
        folder.join("points.sqlite"),
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    db.busy_timeout(std::time::Duration::from_secs(15))?;
    let _ = db.execute_batch("PRAGMA temp_store = MEMORY; PRAGMA cache_size = -4000;");
    Ok(db)
}

/// Query `(ts, Option<val>)` rows sorted by timestamp.
pub fn query_series(
    db: &Connection,
    path: &str,
    min_ts: i64,
    max_ts: i64,
) -> Result<Vec<(i64, Option<f64>)>> {
    let mut stmt = db.prepare_cached(
        "SELECT ts, val FROM points WHERE path = ?1 AND ts BETWEEN ?2 AND ?3 ORDER BY ts",
    )?;
    let rows = stmt
        .query_map(params![path, min_ts, max_ts], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// As-of lookup on sorted `(ts, Option<f64>)` rows onto `grid` with maximum `limit` age (seconds).
pub fn align(rows: &[(i64, Option<f64>)], grid: &[i64], limit: i64) -> (Vec<f64>, Vec<f64>) {
    let n = grid.len();
    if rows.is_empty() {
        return (vec![f64::NAN; n], vec![f64::NAN; n]);
    }
    let mut values = Vec::with_capacity(n);
    let mut ages = Vec::with_capacity(n);
    let mut cursor = 0usize;
    for &t in grid {
        while cursor < rows.len() && rows[cursor].0 <= t {
            cursor += 1;
        }
        if cursor == 0 {
            values.push(f64::NAN);
            ages.push(f64::NAN);
        } else {
            let (ts, val) = rows[cursor - 1];
            let age = t - ts;
            ages.push(age as f64);
            if age <= limit {
                values.push(val.unwrap_or(f64::NAN));
            } else {
                values.push(f64::NAN);
            }
        }
    }
    (values, ages)
}

/// Fast as-of lookup (maps None -> NaN).
pub fn asof_slice(rows: &[(i64, Option<f64>)], grid: &[i64], max_age: i64) -> Vec<f64> {
    align(rows, grid, max_age).0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelCadence {
    pub n: usize,
    pub median: Option<f64>,
}

pub struct SnapshotData {
    pub grid: Vec<i64>,
    pub matrix: Vec<[f64; 4]>,
    pub cadence: [ChannelCadence; 4],
}

/// Write `10min.csv` (or `history-10min.csv`) atomically for a 10-minute grid and 4-channel matrix.
pub fn write_snapshot_csv(
    folder: &Path,
    fname: &str,
    grid: &[i64],
    cols_v: &[Vec<f64>; 4],
    cols_age: &[Vec<f64>; 4],
    tz_offset_hours: i32,
) -> Result<()> {
    fs::create_dir_all(folder)?;
    let dest = folder.join(fname);
    let pid = std::process::id();
    let (tmp, file) = loop {
        let seq = CSV_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = folder.join(format!(".tmp.{fname}.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let write_res: Result<()> = (|| {
        let mut f = BufWriter::with_capacity(32 * 1024, file);
        writeln!(
            f,
            "time,room,outside,setpoint,boiler_room,room_age_s,outside_age_s,setpoint_age_s,boiler_room_age_s"
        )?;
        for (idx, &ts) in grid.iter().enumerate() {
            write!(f, "{}", format_local_minute(tz_offset_hours, ts))?;
            for c in 0..4 {
                let x = cols_v[c][idx];
                if x.is_finite() {
                    write!(f, ",{x}")?;
                } else {
                    write!(f, ",")?;
                }
            }
            for c in 0..4 {
                let a = cols_age[c][idx];
                if a.is_finite() {
                    write!(f, ",{a}")?;
                } else {
                    write!(f, ",")?;
                }
            }
            writeln!(f)?;
        }
        f.flush()?;
        f.into_inner()
            .map_err(|e| ClimateError::Io(e.into_error()))?
            .sync_all()?;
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
    if let Ok(dir) = fs::File::open(folder) {
        dir.sync_all()?;
    }
    Ok(())
}

/// Produce 10-minute snapshot over `[hour - days*86400 ..= end]` and optionally write `10min.csv`.
pub fn snapshot(
    folder: &Path,
    paths: &[String; 4],
    end: i64,
    days: i64,
    tz_offset_hours: i32,
    setpoint_mask: Option<&SetpointMask>,
    write_csv: bool,
) -> Result<SnapshotData> {
    let hour = end.div_euclid(3600) * 3600;
    let start = hour - days * 86400;
    let mut grid = Vec::with_capacity(((end - start) / 600 + 1).max(0) as usize);
    let mut t = start;
    while t <= end {
        grid.push(t);
        t += 600;
    }
    if grid.is_empty() {
        return Err(ClimateError::Validation("Empty snapshot grid".into()));
    }

    let db = open_readonly(folder)?;
    let mut cols_v: [Vec<f64>; 4] = Default::default();
    let mut cols_age: [Vec<f64>; 4] = Default::default();
    let mut cadence_vec = Vec::with_capacity(4);

    for i in 0..4 {
        let limit = MONITOR_CAPS[i];
        let rows = query_series(&db, &paths[i], grid[0] - limit, end)?;
        let (v, age) = align(&rows, &grid, limit);
        cols_v[i] = v;
        cols_age[i] = age;

        let stamps: Vec<i64> = rows
            .iter()
            .filter_map(|&(ts, val)| {
                if ts > end - 86400 && val.is_some() {
                    Some(ts)
                } else {
                    None
                }
            })
            .collect();
        let median = if stamps.len() > 1 {
            let mut diffs: Vec<f64> = stamps.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
            diffs.sort_by(f64::total_cmp);
            let m = diffs.len();
            Some(if m % 2 == 1 {
                diffs[m / 2]
            } else {
                0.5 * (diffs[m / 2 - 1] + diffs[m / 2])
            })
        } else {
            None
        };
        cadence_vec.push(ChannelCadence {
            n: stamps.len(),
            median,
        });
    }

    if let Some(mask) = setpoint_mask {
        mask.apply(&db, &grid, &mut cols_v[2])?;
    }

    let mut matrix = Vec::with_capacity(grid.len());
    for row in 0..grid.len() {
        matrix.push([
            cols_v[0][row],
            cols_v[1][row],
            cols_v[2][row],
            cols_v[3][row],
        ]);
    }

    if write_csv {
        let fname = if days == 1 {
            "10min.csv"
        } else {
            "history-10min.csv"
        };
        write_snapshot_csv(folder, fname, &grid, &cols_v, &cols_age, tz_offset_hours)?;
    }

    let cadence: [ChannelCadence; 4] = cadence_vec.try_into().expect("4 channels");
    Ok(SnapshotData {
        grid,
        matrix,
        cadence,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterReading {
    pub value: Option<f64>,
    pub age: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AdapterState {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ch: Option<AdapterReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flame: Option<AdapterReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dhw: Option<AdapterReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fault: Option<AdapterReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flow: Option<AdapterReading>,
    #[serde(rename = "return", skip_serializing_if = "Option::is_none")]
    pub ret: Option<AdapterReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested: Option<AdapterReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modulation: Option<AdapterReading>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_flow: Option<AdapterReading>,
    pub heating: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flow_rate_per_hour: Option<f64>,
}

/// Read recent OpenTherm adapter states at or before `cut`.
pub fn boiler_state(folder: &Path, cut: i64) -> Result<BTreeMap<String, AdapterState>> {
    let db = open_readonly(folder)?;
    let mut stmt = db.prepare(
        "SELECT path, ts, val FROM points
         WHERE path GLOB 'z3k_boiler_adapter/*' AND ts BETWEEN ?1 AND ?2 ORDER BY ts",
    )?;
    let rows = stmt.query_map(params![cut - 900, cut], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, i64>(1)?,
            r.get::<_, Option<f64>>(2)?,
        ))
    })?;

    let mut devices: BTreeMap<String, AdapterState> = BTreeMap::new();
    for row in rows {
        let (path, ts, val) = row?;
        let mut parts = path.splitn(3, '/');
        let _prefix = parts.next();
        let ident = match parts.next() {
            Some(s) => s,
            None => continue,
        };
        let key = match parts.next() {
            Some(s) => s,
            None => continue,
        };
        if !matches!(
            key,
            "s/ch" | "s/fl" | "s/dhw" | "s/f" | "bt" | "rwt" | "cs" | "rml"
        ) {
            continue;
        }
        let age = cut - ts;
        let fresh_val = if age <= 300 { val } else { None };
        let entry = devices.entry(ident.to_string()).or_default();
        let reading = AdapterReading {
            value: fresh_val,
            age,
        };
        match key {
            "s/ch" => entry.ch = Some(reading),
            "s/fl" => entry.flame = Some(reading),
            "s/dhw" => entry.dhw = Some(reading),
            "s/f" => entry.fault = Some(reading),
            "bt" => {
                if let Some(v) = val
                    && (600..=900).contains(&age)
                {
                    entry.previous_flow = Some(AdapterReading {
                        value: Some(v),
                        age,
                    });
                }
                entry.flow = Some(reading);
            }
            "rwt" => entry.ret = Some(reading),
            "cs" => entry.requested = Some(reading),
            "rml" => entry.modulation = Some(reading),
            _ => {}
        }
    }

    for row in devices.values_mut() {
        let ch = row.ch.as_ref().and_then(|r| r.value);
        let fl = row.flame.as_ref().and_then(|r| r.value);
        let dhw = row.dhw.as_ref().and_then(|r| r.value);
        let fault = row.fault.as_ref().and_then(|r| r.value);
        if let (Some(ch), Some(fl), Some(dhw), Some(fault)) = (ch, fl, dhw, fault)
            && dhw == 0.0
            && fault == 0.0
        {
            row.heating = Some(ch != 0.0 && fl != 0.0);
        }
        if let (Some(prev), Some(curr)) = (&row.previous_flow, &row.flow)
            && let (Some(pv), Some(cv)) = (prev.value, curr.value)
        {
            let dt = prev.age - curr.age;
            if dt != 0 {
                row.flow_rate_per_hour = Some((cv - pv) * 3600.0 / (dt as f64));
            }
        }
    }
    Ok(devices)
}

/// Aggregated actual boiler and applied-mode execution state for one 10-minute slot.
#[derive(Debug, Clone, Serialize)]
pub struct ExecutionBin {
    pub boiler_on: Option<bool>,
    pub boiler_flow: Option<f64>,
    pub boiler_req: Option<f64>,
    pub applied: String,
    pub applied_c: Option<f64>,
}

/// Read-only 10-minute boiler heating + applied ML/RL command timeline from `points.sqlite`.
/// Returns an empty map if `points.sqlite` does not exist (e.g. virtual simulator mode).
#[allow(clippy::too_many_arguments)]
pub fn read_recent_execution_bins(
    folder: &Path,
    start_ts: i64,
    end_ts: i64,
    ch_path: &str,
    bt_path: &str,
    cs_path: &str,
    air_mode_path: &str,
    mode_to_preset: &std::collections::HashMap<i64, i64>,
) -> Result<BTreeMap<i64, ExecutionBin>> {
    let db_path = folder.join("points.sqlite");
    if !db_path.is_file() || end_ts < start_ts {
        return Ok(BTreeMap::new());
    }
    let db = open_readonly(folder)?;
    let lo = start_ts.saturating_sub(1800);
    let mode_lo = start_ts.saturating_sub(7200);
    let hi = end_ts.saturating_add(600);
    let ch_rows = query_series(&db, ch_path, lo, hi)?;
    let fl_rows = match ch_path.strip_suffix("/s/ch") {
        Some(prefix) => query_series(&db, &format!("{prefix}/s/fl"), lo, hi)?,
        None => Vec::new(),
    };
    let dhw_rows = match ch_path.strip_suffix("/s/ch") {
        Some(prefix) => query_series(&db, &format!("{prefix}/s/dhw"), lo, hi)?,
        None => Vec::new(),
    };
    let bt_rows = query_series(&db, bt_path, lo, hi)?;
    let cs_rows = query_series(&db, cs_path, lo, hi)?;
    let mode_rows = if !mode_to_preset.is_empty() {
        query_series(&db, air_mode_path, mode_lo, hi)?
    } else {
        Vec::new()
    };

    let mut out = BTreeMap::new();
    let mut t = start_ts;
    let mut ch_idx = 0usize;
    let mut fl_idx = 0usize;
    let mut dhw_idx = 0usize;
    let mut bt_idx = 0usize;
    let mut cs_idx = 0usize;
    let mut m_idx = 0usize;
    let mut last_ch: Option<(i64, f64)> = None;
    let mut last_fl: Option<(i64, f64)> = None;
    let mut last_dhw: Option<(i64, f64)> = None;
    let mut last_bt: Option<(i64, f64)> = None;
    let mut last_cs: Option<(i64, f64)> = None;
    let mut last_mode: Option<(i64, i64)> = None;

    while t <= end_ts {
        let t_next = t.saturating_add(600);

        // Advance ch/fl/dhw cursors through [lo, t)
        while ch_idx < ch_rows.len() && ch_rows[ch_idx].0 < t {
            if let Some(v) = ch_rows[ch_idx].1
                && v.is_finite()
            {
                last_ch = Some((ch_rows[ch_idx].0, v));
            }
            ch_idx += 1;
        }
        while fl_idx < fl_rows.len() && fl_rows[fl_idx].0 < t {
            if let Some(v) = fl_rows[fl_idx].1
                && v.is_finite()
            {
                last_fl = Some((fl_rows[fl_idx].0, v));
            }
            fl_idx += 1;
        }
        while dhw_idx < dhw_rows.len() && dhw_rows[dhw_idx].0 < t {
            if let Some(v) = dhw_rows[dhw_idx].1
                && v.is_finite()
            {
                last_dhw = Some((dhw_rows[dhw_idx].0, v));
            }
            dhw_idx += 1;
        }
        let mut saw_ch = false;
        let mut ch_on = false;
        while ch_idx < ch_rows.len() && ch_rows[ch_idx].0 < t_next {
            let ts_c = ch_rows[ch_idx].0;
            while fl_idx < fl_rows.len() && fl_rows[fl_idx].0 <= ts_c {
                if let Some(v) = fl_rows[fl_idx].1
                    && v.is_finite()
                {
                    last_fl = Some((fl_rows[fl_idx].0, v));
                }
                fl_idx += 1;
            }
            while dhw_idx < dhw_rows.len() && dhw_rows[dhw_idx].0 <= ts_c {
                if let Some(v) = dhw_rows[dhw_idx].1
                    && v.is_finite()
                {
                    last_dhw = Some((dhw_rows[dhw_idx].0, v));
                }
                dhw_idx += 1;
            }
            if let Some(v) = ch_rows[ch_idx].1
                && v.is_finite()
            {
                saw_ch = true;
                let fl_ok = last_fl
                    .is_none_or(|(ft, fv)| ts_c.saturating_sub(ft) > 900 || fv > 0.5);
                let dhw_ok = !last_dhw
                    .is_some_and(|(dt, dv)| ts_c.saturating_sub(dt) <= 900 && dv > 0.5);
                if v > 0.5 && fl_ok && dhw_ok {
                    ch_on = true;
                }
                last_ch = Some((ts_c, v));
            }
            ch_idx += 1;
        }
        while fl_idx < fl_rows.len() && fl_rows[fl_idx].0 < t_next {
            if let Some(v) = fl_rows[fl_idx].1
                && v.is_finite()
            {
                last_fl = Some((fl_rows[fl_idx].0, v));
            }
            fl_idx += 1;
        }
        while dhw_idx < dhw_rows.len() && dhw_rows[dhw_idx].0 < t_next {
            if let Some(v) = dhw_rows[dhw_idx].1
                && v.is_finite()
            {
                last_dhw = Some((dhw_rows[dhw_idx].0, v));
            }
            dhw_idx += 1;
        }
        let boiler_on = if saw_ch {
            Some(ch_on)
        } else if let Some((ts, v)) = last_ch
            && t.saturating_sub(ts) <= 900
        {
            let fl_ok =
                last_fl.is_none_or(|(ft, fv)| t.saturating_sub(ft) > 900 || fv > 0.5);
            let dhw_ok =
                !last_dhw.is_some_and(|(dt, dv)| t.saturating_sub(dt) <= 900 && dv > 0.5);
            Some(v > 0.5 && fl_ok && dhw_ok)
        } else {
            None
        };

        // Advance bt_rows through [t, t_next)
        while bt_idx < bt_rows.len() && bt_rows[bt_idx].0 < t {
            if let Some(v) = bt_rows[bt_idx].1
                && v.is_finite()
            {
                last_bt = Some((bt_rows[bt_idx].0, v));
            }
            bt_idx += 1;
        }
        let mut bt_sum = 0.0;
        let mut bt_cnt = 0usize;
        while bt_idx < bt_rows.len() && bt_rows[bt_idx].0 < t_next {
            if let Some(v) = bt_rows[bt_idx].1
                && v.is_finite()
            {
                bt_sum += v;
                bt_cnt += 1;
                last_bt = Some((bt_rows[bt_idx].0, v));
            }
            bt_idx += 1;
        }
        let boiler_flow = if bt_cnt > 0 {
            Some(((bt_sum / (bt_cnt as f64)) * 10.0).round() / 10.0)
        } else if let Some((ts, v)) = last_bt
            && t.saturating_sub(ts) <= 900
        {
            Some((v * 10.0).round() / 10.0)
        } else {
            None
        };

        // Advance cs_rows through [t, t_next)
        while cs_idx < cs_rows.len() && cs_rows[cs_idx].0 < t_next {
            if let Some(v) = cs_rows[cs_idx].1
                && v.is_finite()
            {
                last_cs = Some((cs_rows[cs_idx].0, v));
            }
            cs_idx += 1;
        }
        let boiler_req = last_cs.and_then(|(ts, v)| {
            if t_next.saturating_sub(ts) <= 1500 {
                Some((v * 10.0).round() / 10.0)
            } else {
                None
            }
        });

        // Advance air_mode_rows through [t, t_next) to detect actual applied RL heat/pause commands
        while m_idx < mode_rows.len() && mode_rows[m_idx].0 < t {
            if let Some(v) = mode_rows[m_idx].1
                && v.is_finite()
            {
                last_mode = Some((mode_rows[m_idx].0, v.round() as i64));
            }
            m_idx += 1;
        }
        let mut heat_preset: Option<i64> = None;
        let mut saw_pause = false;
        let mut saw_mode = false;
        while m_idx < mode_rows.len() && mode_rows[m_idx].0 < t_next {
            if let Some(v) = mode_rows[m_idx].1
                && v.is_finite()
            {
                saw_mode = true;
                let mid = v.round() as i64;
                last_mode = Some((mode_rows[m_idx].0, mid));
                if let Some(&preset) = mode_to_preset.get(&mid) {
                    if preset > 0 {
                        heat_preset = Some(preset);
                    } else {
                        saw_pause = true;
                    }
                }
            }
            m_idx += 1;
        }
        let has_live_telemetry =
            boiler_on.is_some() || boiler_flow.is_some() || boiler_req.is_some();
        if !saw_mode
            && has_live_telemetry
            && let Some((ts, mid)) = last_mode
            && t.saturating_sub(ts) <= 7200
            && let Some(&preset) = mode_to_preset.get(&mid)
        {
            if preset > 0 {
                heat_preset = Some(preset);
            } else {
                saw_pause = true;
            }
        }
        let (applied, applied_c) = if let Some(p) = heat_preset {
            ("heat".to_string(), Some(p as f64))
        } else if saw_pause {
            ("pause".to_string(), Some(0.0))
        } else {
            ("none".to_string(), None)
        };

        out.insert(
            t,
            ExecutionBin {
                boiler_on,
                boiler_flow,
                boiler_req,
                applied,
                applied_c,
            },
        );
        t = t_next;
    }
    Ok(out)
}
