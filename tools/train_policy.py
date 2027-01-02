#!/usr/bin/env python3
"""Offline PZA-aware Cross-Entropy Method (CEM) RL policy trainer for ml-climate.

Pure NumPy + standard library. Zero hardware I/O, zero network calls.
Trains a 19-feature, 2-head linear water-supply policy (`supply-v2.json`) under
domain randomization and a real weather-compensated (PZA) preset actuator model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

STEP_SECS = 600
STEPS_PER_DAY = 144
WEEK_STEPS = 7 * STEPS_PER_DAY

DECAY_2 = np.exp(-1.0 / np.array([6.0, 24.0]))
DECAY_4 = np.exp(-1.0 / np.array([3.0, 12.0, 36.0, 72.0]))

DEFAULT_PZA_X = np.array([-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0])
DEFAULT_PZA_Y = np.array([64.0, 61.4, 56.9, 50.5, 42.4, 32.4, 20.6])
DEFAULT_PRESETS = np.array([36.0, 40.0, 44.0, 48.0, 50.0, 56.0])
DEFAULT_SCHEDULE = np.array([23.0 if (h < 6 or h >= 21) else 24.0 for h in range(24)], dtype=float)
DEFAULT_LIMITS = (30.0, 70.0)

FEATURES = (
    "offset",
    "error",
    "rate",
    "fast",
    "slow",
    "cold",
    "wind",
    "sun",
    "on",
    "residual",
    "next_hour",
    "hours_1_3",
    "hours_3_5",
    "hours_5_6",
    "weather_trend",
    "se_forecast",
    "nw_forecast",
    "water_excess",
    "stored_gradient",
)

FEATURES_V3 = FEATURES + (
    "gain_inv_delta",
    "rls_bias",
    "pza_headroom",
    "err_quad",
    "preheat_deficit",
)

INITIAL_WEIGHTS = np.array(
    [
        [-0.10, -1.00, -0.35, -0.10, -0.22, 0.28, 0.08, -0.10, 0.18, -0.35, 0.29, 0.65, 0.25, 0.04, 0.00, -0.12, -0.03, 0.00, 0.00],
        [48.0, -6.00, -3.00, -1.00, -2.00, 8.00, 1.00, -1.00, 0.00, -3.00, 2.00, 4.00, 2.00, 1.00, -1.00, -2.00, -1.00, 0.00, 0.00],
    ],
    dtype=float,
)

INITIAL_WEIGHTS_V3 = np.hstack(
    [
        INITIAL_WEIGHTS,
        np.array(
            [
                [0.40, -0.30, 0.00, -0.15, 0.20],
                [6.00, -2.50, 1.50, -1.50, 2.50],
            ],
            dtype=float,
        ),
    ]
)

BASE_SPREAD = np.array(
    [
        [0.20, 0.17, 0.17, 0.13, 0.14, 0.18, 0.09, 0.10, 0.09, 0.19, 0.18, 0.27, 0.18, 0.11, 0.10, 0.10, 0.06, 0.12, 0.10],
        [3.00, 3.00, 2.00, 1.00, 2.00, 3.00, 1.00, 1.00, 1.00, 2.00, 2.00, 3.00, 2.00, 1.00, 1.00, 2.00, 1.00, 1.50, 1.50],
    ],
    dtype=float,
)

BASE_SPREAD_V3 = np.hstack(
    [
        BASE_SPREAD,
        np.array(
            [
                [0.22, 0.18, 0.12, 0.15, 0.16],
                [2.80, 1.80, 1.50, 1.50, 1.80],
            ],
            dtype=float,
        ),
    ]
)


def load_site_params(config_path: Path | None) -> dict[str, Any]:
    """Load site schedule, timezone, PZA curve, presets, and safety bounds from config.json."""
    params: dict[str, Any] = {
        "tz_offset_hours": 0.0,
        "schedule": DEFAULT_SCHEDULE.copy(),
        "pza_x": DEFAULT_PZA_X.copy(),
        "pza_y": DEFAULT_PZA_Y.copy(),
        "presets": DEFAULT_PRESETS.copy(),
        "limits": DEFAULT_LIMITS,
        "room_min": 21.5,
        "room_max": 25.3,
    }
    if config_path is None:
        return params

    raw = json.loads(config_path.read_text(encoding="utf-8"))

    # Timezone offset
    for key in ("tz_offset_hours", "timezone_offset_hours"):
        if key in raw and isinstance(raw[key], (int, float)):
            params["tz_offset_hours"] = float(raw[key])
    sched_cfg = raw.get("schedule")
    if isinstance(sched_cfg, dict):
        if isinstance(sched_cfg.get("tz_offset_hours"), (int, float)):
            params["tz_offset_hours"] = float(sched_cfg["tz_offset_hours"])
        for key in ("hourly_target_c", "hourly_targets", "profile", "targets", "default_profile"):
            vals = sched_cfg.get(key)
            if isinstance(vals, list) and len(vals) == 24:
                params["schedule"] = np.asarray(vals, dtype=float)
    elif isinstance(sched_cfg, list) and len(sched_cfg) == 24:
        params["schedule"] = np.asarray(sched_cfg, dtype=float)

    # PZA curve and presets (check top-level, backend, sim, zont; prioritize active backend.kind last)
    containers = [raw]
    active_kind = raw.get("backend", {}).get("kind") if isinstance(raw.get("backend"), dict) else None
    for sub in ("backend", "zont", "sim", "heating", "boiler"):
        if isinstance(raw.get(sub), dict):
            containers.append(raw[sub])
            for nested in ("sim", "zont"):
                if nested != active_kind and isinstance(raw[sub].get(nested), dict):
                    containers.append(raw[sub][nested])
    if active_kind in ("sim", "zont") and isinstance(raw.get("backend"), dict):
        if isinstance(raw["backend"].get(active_kind), dict):
            containers.append(raw["backend"][active_kind])

    for obj in containers:
        pza = obj.get("pza_curve") or obj.get("pza")
        if isinstance(pza, dict):
            px = pza.get("outside_c") or pza.get("outdoor_c") or pza.get("x") or pza.get("outside")
            py = pza.get("supply_c") or pza.get("y") or pza.get("water")
            if isinstance(px, list) and isinstance(py, list) and len(px) == len(py) and len(px) >= 2:
                params["pza_x"] = np.asarray(px, dtype=float)
                params["pza_y"] = np.asarray(py, dtype=float)
        elif isinstance(pza, list) and pza and all(isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in pza):
            arr = np.asarray(pza, dtype=float)
            params["pza_x"] = arr[:, 0]
            params["pza_y"] = arr[:, 1]
        for key in ("supply_presets_c", "presets", "preset_temps", "supply_presets", "temperatures"):
            vals = obj.get(key)
            if isinstance(vals, list) and vals:
                params["presets"] = np.sort(np.asarray(vals, dtype=float))
        if isinstance(obj.get("limits"), list) and len(obj["limits"]) == 2:
            params["limits"] = (float(obj["limits"][0]), float(obj["limits"][1]))

    safety = raw.get("safety")
    if isinstance(safety, dict):
        if isinstance(safety.get("room_min_c"), (int, float)):
            params["room_min"] = float(safety["room_min_c"])
        if isinstance(safety.get("room_max_c"), (int, float)):
            params["room_max"] = float(safety["room_max_c"])

    return params


def pza_curve(air: np.ndarray | float, pza_x: np.ndarray, pza_y: np.ndarray) -> np.ndarray:
    return np.interp(air, pza_x, pza_y)


def pza_preset_cap(
    cap: np.ndarray,
    air: np.ndarray,
    call: np.ndarray,
    grid: np.ndarray,
    pza_x: np.ndarray,
    pza_y: np.ndarray,
) -> np.ndarray:
    """Real physical boiler actuator: weather-curve (PZA) ceiling + discrete controller presets.

    Selects the nearest available preset <= floor(pza(air) - 0.1). Exact ties break downward.
    Returns 0.0 when no preset fits below the weather curve, when call <= 0.5, or when the
    requested supply temperature is more than 6 C below the lowest preset.
    """
    cap_a, air_a, call_a = np.broadcast_arrays(
        np.asarray(cap, dtype=float),
        np.asarray(air, dtype=float),
        np.asarray(call, dtype=float),
    )
    grid_a = np.sort(np.asarray(grid, dtype=float))
    pza = np.floor(pza_curve(air_a, pza_x, pza_y) - 0.1)
    valid = grid_a <= pza[..., None]
    diff = np.where(valid, np.abs(grid_a - cap_a[..., None]), np.inf)
    idx = np.argmin(diff, axis=-1)
    chosen = grid_a[idx]
    usable = valid.any(axis=-1) & ((cap_a >= grid_a[0]) | (grid_a[0] - cap_a <= 6.0))
    return np.where((call_a > 0.5) & usable, chosen, 0.0)


def schedule_at(ts: np.ndarray, schedule: np.ndarray, tz_offset_hours: float) -> np.ndarray:
    hours = np.floor(ts / 3600.0 + tz_offset_hours).astype(np.int64) % 24
    return schedule[hours]


def build_context(
    ts: np.ndarray,
    weather: np.ndarray,
    schedule: np.ndarray,
    tz_offset_hours: float,
) -> np.ndarray:
    """Causal schedule and 4-hour day-ahead weather context (never future indoor temperatures)."""
    k = np.arange(len(ts))
    goals = schedule_at(ts[:, None] + STEP_SECS * np.arange(1, 37), schedule, tz_offset_hours)
    future = weather[k[:, None] + np.arange(1, 25)]
    return np.column_stack(
        (
            goals[:, 0],
            goals[:, :6].mean(axis=1),
            goals[:, 6:18].mean(axis=1),
            goals[:, 18:30].mean(axis=1),
            goals[:, 30:].mean(axis=1),
            future[:, :, 0].mean(axis=1) - weather[k, 0],
            future[:, :, 3].mean(axis=1),
            future[:, :, 4].mean(axis=1),
        )
    )


def rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    c = np.r_[0.0, np.cumsum(np.nan_to_num(x))]
    bad = np.r_[0, np.cumsum(~np.isfinite(x))]
    return np.r_[
        np.full(n - 1, np.nan),
        np.where(bad[n:] == bad[:-n], (c[n:] - c[:-n]) / n, np.nan),
    ][: len(x)]


def thermal_store(dose: np.ndarray, hours: float) -> np.ndarray:
    n = max(1, int(round(hours * 6.0)))
    weights = np.exp(-np.arange(n * 3) / float(n))
    weights /= weights.sum()
    return np.where(
        np.isfinite(rolling_mean(dose, len(weights))),
        np.convolve(np.nan_to_num(dose), weights)[: len(dose)],
        np.nan,
    )


def factors_2store(
    r: np.ndarray,
    fast: np.ndarray,
    slow: np.ndarray,
    air: np.ndarray,
    wind: np.ndarray,
    se: np.ndarray,
    nw: np.ndarray,
) -> np.ndarray:
    loss = (air - r) / 30.0
    ones = np.ones_like(r)
    return np.stack(
        [ones, loss, loss * wind / 12.0, fast / 24.0, slow / 24.0, ones * se / 300.0, ones * nw / 150.0],
        axis=-1,
    )


def identify_2store(
    room: np.ndarray,
    outside: np.ndarray,
    dose: np.ndarray,
    weather: np.ndarray,
    cut: int,
) -> np.ndarray:
    """Identify non-negative 2-store thermal transfer coefficients strictly on [:cut]."""
    fast = thermal_store(dose, 1.0)
    slow = thermal_store(dose, 4.0)
    i = np.arange(cut - 6)
    x = factors_2store(room[i], fast[i], slow[i], outside[i], weather[i + 1, 1], weather[i + 1, 3], weather[i + 1, 4])
    x = np.column_stack([rolling_mean(col, 6) for col in x.T])[5:]
    y = room[6:cut] - room[: cut - 6]
    y = y[: len(x)]
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 200:
        raise ValueError(f"Insufficient valid 1-hour samples to identify thermal model ({len(x)} < 200)")
    gram = x.T @ x + len(x) * 0.004 * np.eye(x.shape[1])
    rhs = x.T @ y
    coef = np.zeros(x.shape[1], dtype=float)
    for _ in range(250):
        for j in range(len(coef)):
            coef[j] = max(0.0, coef[j] + (rhs[j] - gram[j] @ coef) / gram[j, j])
    if coef[1] + coef[2] <= 0.0 or coef[3] + coef[4] <= 0.0:
        raise ValueError("Heat and envelope loss gains are not identifiable from training split")
    return coef


def ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float = 0.001) -> dict[str, Any]:
    mask = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 100:
        raise ValueError(f"Insufficient samples for ridge regression ({len(x)} < 100)")
    mu = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.01)
    a = np.clip((x - mu) / scale, -6.0, 6.0)
    coef = np.linalg.solve(a.T @ a + len(x) * penalty * np.eye(a.shape[1]), a.T @ (y - y.mean()))
    return {"mu": mu.tolist(), "scale": scale.tolist(), "coef": coef.tolist(), "bias": float(y.mean())}


def ridge_eval(fit: dict[str, Any], x: np.ndarray) -> np.ndarray:
    mu = np.asarray(fit["mu"], dtype=float)
    scale = np.asarray(fit["scale"], dtype=float)
    coef = np.asarray(fit["coef"], dtype=float)
    return np.clip((x - mu) / scale, -6.0, 6.0) @ coef + float(fit["bias"])


def boiler_features(water: np.ndarray, r: np.ndarray, call: np.ndarray, prev: np.ndarray, cs: np.ndarray) -> np.ndarray:
    excess = water - r
    gap = cs - water
    return np.stack(
        [
            call,
            call * gap,
            call * np.maximum(gap, 0.0),
            call * np.maximum(44.0 - cs, 0.0),
            call * np.maximum(39.0 - cs, 0.0),
            call * prev,
            call * prev * gap,
            (1.0 - call) * prev,
            (1.0 - call) * excess,
            (1.0 - call) * prev * excess,
            (1.0 - call) * np.maximum(excess - 9.0, 0.0),
        ],
        axis=-1,
    )


def identify_4store_plant(
    room: np.ndarray,
    outside: np.ndarray,
    water: np.ndarray,
    status: np.ndarray,
    call: np.ndarray,
    cs: np.ndarray,
    dhw: np.ndarray,
    dose: np.ndarray,
    weather: np.ndarray,
    cut: int,
    pza_x: np.ndarray,
    pza_y: np.ndarray,
) -> dict[str, Any]:
    """Identify 4-store plant dynamics (0.5h, 2h, 6h, 12h stores + boiler response) on [:cut]."""
    t = np.arange(cut - 1)
    r_t, bt_t, s_t, cs_t, call_t = room[t], water[t], status[t], cs[t], call[t]
    target = np.where(s_t > 0.5, np.where(call_t > 0.5, cs_t, np.floor(pza_curve(outside[t], pza_x, pza_y))), 40.0)
    bx = boiler_features(bt_t, r_t, s_t, (call_t > 0.5).astype(float), target)
    ok = (
        (target >= 31.0)
        & (target <= 63.0)
        & (dhw[t + 1] == 0.0)
        & (dhw[t] == 0.0)
        & np.isfinite(call_t)
        & (np.abs(call[t + 1] - s_t) < 0.35)
    )
    boiler = ridge_fit(bx[ok], (water[t + 1] - bt_t)[ok], penalty=0.001)

    mem = np.column_stack([thermal_store(dose, h) for h in (0.5, 2.0, 6.0, 12.0)])
    i = np.arange(cut - 1)
    loss = (outside[i] - room[i]) / 30.0
    ones = np.ones_like(loss)
    x = np.stack(
        [
            ones,
            loss,
            loss * weather[i + 1, 1] / 12.0,
            *(mem[i, k] / 24.0 for k in range(4)),
            ones * weather[i + 1, 3] / 300.0,
            ones * weather[i + 1, 4] / 150.0,
        ],
        axis=-1,
    )
    x = np.column_stack([rolling_mean(col, 6)[5:] for col in x.T])
    y = room[6:cut] - room[: cut - 6]
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 200:
        raise ValueError(f"Insufficient valid 1-hour samples for 4-store plant ({len(x)} < 200)")
    gram = x.T @ x + 0.002 * len(x) * np.eye(x.shape[1])
    rhs = x.T @ y
    gain = np.zeros(len(rhs), dtype=float)
    for _ in range(350):
        for j in range(len(rhs)):
            gain[j] = max(0.0, gain[j] + (rhs[j] - gram[j] @ gain) / gram[j, j])
    if gain[1] + gain[2] <= 0.0 or gain[3:7].sum() <= 0.0:
        raise ValueError("4-store thermal response is not identifiable")
    return {"boiler": boiler, "gain": gain.tolist()}


def advance_4store(
    plant: dict[str, Any],
    deep: np.ndarray,
    weather: np.ndarray,
    call: np.ndarray,
    limit: np.ndarray,
    eff: np.ndarray | float = 1.0,
) -> np.ndarray:
    r = deep[..., 0]
    mem = deep[..., 1:5]
    bt = deep[..., 5]
    prev = deep[..., 6]
    air, wind, _, se, nw = np.moveaxis(weather, -1, 0)
    bx = boiler_features(bt, r, call, prev, limit)
    hot = np.clip(bt + ridge_eval(plant["boiler"], bx), r - 2.0, 75.0)
    dose = np.maximum(0.0, 0.8 * hot + 0.2 * bt - r) * call
    old = mem * DECAY_4
    mem_raw = old + (1.0 - DECAY_4) * dose[..., None]
    next_mem = old + (mem_raw - old) * np.asarray(eff)[..., None]
    loss = (air - r) / 30.0
    ones = np.ones_like(r)
    drv = np.stack(
        [
            ones,
            loss,
            loss * wind / 12.0,
            *np.moveaxis(mem / 24.0, -1, 0),
            ones * se / 300.0,
            ones * nw / 150.0,
        ],
        axis=-1,
    )
    dr = drv @ np.asarray(plant["gain"], dtype=float) / 6.0
    return np.concatenate(
        [ (r + dr)[..., None], next_mem, hot[..., None], call[..., None] ],
        axis=-1,
    )


def observed_drift(s: np.ndarray, met: np.ndarray, coef: np.ndarray) -> np.ndarray:
    r, fast, slow = np.moveaxis(s[..., :3], -1, 0)
    air, wind, _, se, nw = np.moveaxis(met, -1, 0)
    return (
        coef[0]
        + (air - np.round(r, 1)) / 30.0 * (coef[1] + coef[2] * wind / 12.0)
        + (coef[3] * fast + coef[4] * slow) / 24.0
        + coef[5] * se / 300.0
        + coef[6] * nw / 150.0
    ) / 6.0


def update_observer(
    observer: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    met: np.ndarray,
    coef: np.ndarray,
) -> np.ndarray:
    """Causal residual heat-balance observer (degrees C per hour)."""
    innovation = np.round(after[..., 0], 1) - np.round(before[..., 0], 1) - observed_drift(before, met, coef)
    return np.clip(observer + (6.0 * np.clip(innovation, -0.25, 0.25) - observer) / 21.0, -0.32, 0.32)


def eval_policy(
    weights: np.ndarray,
    s: np.ndarray,
    lag_room: np.ndarray,
    met: np.ndarray,
    ctx: np.ndarray,
    obs: np.ndarray,
    prev_cap: np.ndarray,
    dwell: np.ndarray,
    limits: tuple[float, float] = DEFAULT_LIMITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 19-feature RL v2 policy (demand head + supply-temperature head)."""
    r, fast, slow, was, water = np.moveaxis(s, -1, 0)
    air, wind, _, se, _ = np.moveaxis(met, -1, 0)
    goal, h1, h3, h5, h6, trend, sun, nw = np.moveaxis(ctx, -1, 0)
    r_q = np.round(r, 1)
    feats = (
        1.0,
        r_q - goal,
        r_q - np.round(lag_room, 1),
        (fast - 12.0) / 12.0,
        (slow - 12.0) / 12.0,
        (-air - 5.0) / 15.0,
        (wind - 10.0) * (24.0 - air) / 360.0,
        se / 300.0,
        was - 0.5,
        obs / 0.12,
        h1 - goal,
        h3 - goal,
        h5 - goal,
        h6 - goal,
        trend / 5.0,
        sun / 300.0,
        nw / 120.0,
        (water - r_q - 20.0) / 20.0,
        (fast - slow) / 12.0,
    )

    def head(k: int) -> np.ndarray:
        return sum(v * x for v, x in zip(np.moveaxis(weights[..., k, :], -1, 0), feats, strict=True))

    ask = head(0)
    desired = head(1)
    was_on = was > 0.5
    on = np.where(dwell < 3, np.where(was_on & (dwell <= 1) & (ask < -0.85), False, was_on), ask >= 0.0)
    cap = np.rint(np.clip(desired, limits[0], limits[1]))
    last = np.rint(np.clip(prev_cap, limits[0], limits[1]))
    cap = np.where(was_on, np.clip(cap, last - 4.0, last + 4.0), cap)
    return on.astype(float), np.where(on, cap, 0.0)


def gas_energy_vec(call: np.ndarray, flow: np.ndarray, room: np.ndarray) -> np.ndarray:
    """Condensing/flue-loss gas burn proxy (identical to Rust climate_core::models::online_rl::gas_energy_step)."""
    dt = np.maximum(0.0, flow - room)
    eff_pen = 1.0 + 0.014 * np.maximum(0.0, flow - 40.0)
    return np.where(call > 0.5, dt * eff_pen, 0.0)


def update_rls_vec(
    gain_hat: np.ndarray,
    p_gain: np.ndarray,
    bias_hat: np.ndarray,
    p_bias: np.ndarray,
    h_1h: np.ndarray,
    b_1h: np.ndarray,
    r_1h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orthogonal 1-hour integral RLS (matches Rust OnlinePlantRls::apply_hour_block)."""
    act_mask = h_1h >= 0.25
    y_g = r_1h - b_1h - bias_hat
    innov_g = np.clip(y_g - gain_hat * h_1h, -0.45, 0.45)
    lam_g = 0.96
    k_g = (p_gain * h_1h) / (lam_g + p_gain * h_1h * h_1h)
    new_gain = np.clip(0.996 * gain_hat + 0.004 * 1.0 + k_g * innov_g, 0.68, 1.35)
    new_pg = np.clip((1.0 - k_g * h_1h) * p_gain / lam_g, 0.002, 0.08)
    gain_hat = np.where(act_mask, new_gain, gain_hat)
    p_gain = np.where(act_mask, new_pg, p_gain)

    idle_mask = h_1h <= 0.12
    y_b = r_1h - b_1h - gain_hat * h_1h
    innov_b = np.clip(y_b - bias_hat, -0.35, 0.35)
    lam_b = 0.94
    k_b = p_bias / (lam_b + p_bias)
    new_bias = np.clip(0.97 * bias_hat + k_b * innov_b, -0.28, 0.28)
    new_pb = np.clip((1.0 - k_b) * p_bias / lam_b, 0.001, 0.04)
    bias_hat = np.where(idle_mask, new_bias, bias_hat)
    p_bias = np.where(idle_mask, new_pb, p_bias)
    return gain_hat, p_gain, bias_hat, p_bias


def eval_policy_v3(
    weights: np.ndarray,
    s: np.ndarray,
    lag_room: np.ndarray,
    met: np.ndarray,
    ctx: np.ndarray,
    obs: np.ndarray,
    prev_cap: np.ndarray,
    dwell: np.ndarray,
    gain_hat: np.ndarray,
    bias_hat: np.ndarray,
    pza_c: np.ndarray,
    limits: tuple[float, float] = DEFAULT_LIMITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 24-feature RMA Online-Adaptive RL v3 policy (matches Rust eval_policy_v3)."""
    r, fast, slow, was, water = np.moveaxis(s, -1, 0)
    air, wind, _, se, _ = np.moveaxis(met, -1, 0)
    goal, h1, h3, h5, h6, trend, sun, nw = np.moveaxis(ctx, -1, 0)
    r_q = np.round(r, 1)
    err = r_q - goal
    g_safe = np.clip(gain_hat, 0.65, 1.40)
    g_inv = np.clip(1.0 / g_safe - 1.0, -0.35, 0.55)
    b_norm = np.clip(bias_hat / 0.15, -2.0, 2.0)
    pza_h = np.clip((pza_c - 48.0) / 12.0, -2.0, 2.0)
    err_q = np.clip(err * np.abs(err), -1.5, 1.5)
    pre_def = np.maximum(0.0, h3 - goal) * np.clip(1.0 / g_safe, 0.70, 1.45)
    eff_fast = fast * g_safe
    eff_slow = slow * g_safe

    feats = (
        1.0,
        err,
        r_q - np.round(lag_room, 1),
        (eff_fast - 12.0) / 12.0,
        (eff_slow - 12.0) / 12.0,
        (-air - 5.0) / 15.0,
        (wind - 10.0) * (24.0 - air) / 360.0,
        se / 300.0,
        was - 0.5,
        obs / 0.12,
        h1 - goal,
        h3 - goal,
        h5 - goal,
        h6 - goal,
        trend / 5.0,
        sun / 300.0,
        nw / 120.0,
        (water - r_q - 20.0) / 20.0,
        (eff_fast - eff_slow) / 12.0,
        g_inv,
        b_norm,
        pza_h,
        err_q,
        pre_def,
    )

    def head(k: int) -> np.ndarray:
        return sum(v * x for v, x in zip(np.moveaxis(weights[..., k, :], -1, 0), feats, strict=True))

    ask = head(0)
    desired = head(1)
    was_on = was > 0.5
    on = np.where(dwell < 3, np.where(was_on & (dwell <= 1) & (ask < -0.85), False, was_on), ask >= 0.0)
    cap = np.rint(np.clip(desired, limits[0], limits[1]))
    last = np.rint(np.clip(prev_cap, limits[0], limits[1]))
    cap = np.where(was_on, np.clip(cap, last - 4.0, last + 4.0), cap)
    return on.astype(float), np.where(on, cap, 0.0)


def step_delayed(
    s: np.ndarray,
    met: np.ndarray,
    call: np.ndarray,
    cap: np.ndarray,
    coef: np.ndarray,
    gain: np.ndarray | float,
    noise: np.ndarray | float,
    response: np.ndarray | float,
    pipe: np.ndarray,
    retention: np.ndarray | float,
    *,
    knee: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """2-store thermal plant with optional pipe transport delay and mixer saturation knee."""
    r, fast, slow, _, bt = np.moveaxis(s, -1, 0)
    air, wind, _, se, nw = np.moveaxis(met, -1, 0)
    water = np.where(call > 0.5, bt + response * (cap - bt), bt + 0.04 * (r - bt))
    supply = 0.8 * water + 0.2 * bt
    if knee is not None:
        supply = np.minimum(supply, knee)
    dose = np.maximum(0.0, supply - r) * call
    next_pipe = retention * pipe + (1.0 - retention) * dose
    loss = (air - r) / 30.0
    change = (
        coef[0]
        + loss * (coef[1] + coef[2] * wind / 12.0)
        + gain * (coef[3] * fast + coef[4] * slow) / 24.0
        + coef[5] * se / 300.0
        + coef[6] * nw / 150.0
    ) / 6.0
    next_s = np.stack(
        [
            r + change + noise,
            DECAY_2[0] * fast + (1.0 - DECAY_2[0]) * next_pipe,
            DECAY_2[1] * slow + (1.0 - DECAY_2[1]) * next_pipe,
            call,
            water,
        ],
        axis=-1,
    )
    return next_s, next_pipe


def valid_weights(w: np.ndarray) -> bool:
    """Enforce physical negative-feedback signs on demand and supply heads (v2 or v3)."""
    w_ask, w_cap = w[0], w[1]
    base_ok = bool(
        np.isfinite(w).all()
        and np.all(w_cap[1:5] < 0.0)
        and w_cap[9] < 0.0
        and 0.0 < w_cap[5] <= 9.5
        and np.all(w_ask[[1, 2, 4, 9]] < 0.0)
    )
    if not base_ok:
        return False
    if w.shape[-1] == len(FEATURES_V3):
        return bool(
            w_ask[8] >= 0.0
            and w_cap[19] >= -0.5
            and w_ask[19] >= -0.1
            and w_cap[20] <= 0.2
            and w_ask[20] <= 0.05
            and w_cap[22] <= 0.2
            and w_ask[22] <= 0.05
        )
    return w.shape[-1] == len(FEATURES)


def generate_synthetic_dataset(
    days: int = 42,
    seed: int = 2026,
    params: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Generate a realistic multi-week 10-min synthetic winter dataset for demos and CI tests."""
    p = params or load_site_params(None)
    rng = np.random.default_rng(seed)
    n = days * STEPS_PER_DAY + 48
    t0 = 1764547200  # 2025-12-01T00:00:00Z
    ts = t0 + STEP_SECS * np.arange(n, dtype=np.int64)
    hours = (np.arange(n) / 6.0) % 24.0
    day_idx = np.arange(n) / float(STEPS_PER_DAY)

    # Realistic winter weather with diurnal swing and a mid-winter cold snap below -26 C.
    cold_snap = -17.0 * np.exp(-0.5 * ((day_idx - (days * 0.55)) / 2.2) ** 2)
    outside = -9.5 + 3.2 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0) + 2.8 * np.sin(2.0 * np.pi * day_idx / 9.0) + cold_snap
    outside += rng.normal(0.0, 0.35, n)
    wind = np.clip(6.5 + 3.5 * np.sin(2.0 * np.pi * day_idx / 4.5) + rng.normal(0.0, 1.2, n), 0.5, 22.0)
    cloud = np.clip(55.0 + 35.0 * np.sin(2.0 * np.pi * day_idx / 3.7) + rng.normal(0.0, 10.0, n), 0.0, 100.0)
    sun_raw = np.maximum(0.0, np.sin(np.pi * (hours - 8.5) / 7.5)) * ((hours >= 8.5) & (hours <= 16.0))
    clear = 1.0 - 0.72 * (cloud / 100.0)
    se = 290.0 * sun_raw * clear
    nw = 95.0 * np.maximum(0.0, np.sin(np.pi * (hours - 11.0) / 6.0)) * ((hours >= 11.0) & (hours <= 17.0)) * clear
    weather = np.column_stack([outside + rng.normal(0.0, 0.5, n), wind, cloud, se, nw])

    true_coef = np.array([0.04, 0.38, 0.14, 0.42, 0.34, 0.22, 0.08], dtype=float)
    schedule = p["schedule"]
    tz = p["tz_offset_hours"]
    pza_x, pza_y = p["pza_x"], p["pza_y"]

    room = np.zeros(n, dtype=float)
    water = np.zeros(n, dtype=float)
    status = np.zeros(n, dtype=float)
    call = np.zeros(n, dtype=float)
    cs = np.zeros(n, dtype=float)
    dhw = np.zeros(n, dtype=float)
    dose = np.zeros(n, dtype=float)

    r, fast, slow, on, bt = 23.6, 8.0, 8.0, 0.0, 34.0
    for i in range(n):
        goal = float(schedule_at(np.array([ts[i]]), schedule, tz)[0])
        rq = round(r, 1)
        if rq <= goal - 0.3:
            on = 1.0
        elif rq >= goal + 0.3:
            on = 0.0
        target_w = float(np.clip(np.floor(pza_curve(outside[i], pza_x, pza_y)), 32.0, 62.0))
        bt_next = bt + 0.78 * (target_w - bt) if on > 0.5 else bt + 0.04 * (r - bt)
        d_i = max(0.0, 0.8 * bt_next + 0.2 * bt - r) * on
        loss = (outside[i] - r) / 30.0
        dr = (
            true_coef[0]
            + loss * (true_coef[1] + true_coef[2] * wind[i] / 12.0)
            + (true_coef[3] * fast + true_coef[4] * slow) / 24.0
            + true_coef[5] * se[i] / 300.0
            + true_coef[6] * nw[i] / 150.0
        ) / 6.0
        room[i] = r
        water[i] = bt
        status[i] = on
        call[i] = on
        cs[i] = target_w if on > 0.5 else 40.0
        dose[i] = d_i
        r = r + dr + rng.normal(0.0, 0.025)
        fast = DECAY_2[0] * fast + (1.0 - DECAY_2[0]) * d_i
        slow = DECAY_2[1] * slow + (1.0 - DECAY_2[1]) * d_i
        bt = bt_next

    return {
        "ts": ts,
        "room": room,
        "outside": outside,
        "water": water,
        "status": status,
        "call": call,
        "cs": cs,
        "dhw": dhw,
        "dose": dose,
        "weather": weather,
        "bad": np.zeros(n, dtype=bool),
    }


def load_dataset(dataset_path: Path | None, params: dict[str, Any], synthetic_days: int = 42) -> tuple[dict[str, Any], int]:
    """Load an .npz telemetry dataset (or generate synthetic demo data) and fit training plants."""
    if dataset_path is None:
        raw = generate_synthetic_dataset(days=synthetic_days, params=params)
    else:
        with np.load(dataset_path, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}

    ts = np.asarray(raw["ts"], dtype=np.int64)
    room = np.asarray(raw["room"], dtype=float)
    outside = np.asarray(raw["outside"], dtype=float)
    water = np.asarray(raw["water"], dtype=float)
    status = np.asarray(raw["status"], dtype=float)
    call = np.asarray(raw.get("call", status), dtype=float)
    cs = np.asarray(raw.get("cs", water), dtype=float)
    dhw = np.asarray(raw.get("dhw", np.zeros_like(room)), dtype=float)
    weather = np.asarray(raw["weather"], dtype=float)
    bad = np.asarray(raw.get("bad", np.zeros(len(ts), dtype=bool)), dtype=bool)

    if "dose" in raw:
        dose = np.asarray(raw["dose"], dtype=float)
    else:
        dose = np.maximum(0.0, water - room) * (call > 0.5)

    n = len(ts)
    min_required = 4 * WEEK_STEPS + 240
    if n < min_required:
        raise ValueError(f"Dataset too short: {n} 10-min bins (need at least {min_required} bins / ~29 days)")

    # Chronological split: training [:cut], validation [cut : cut + 2*WEEK], holdout [cut + 2*WEEK :]
    cut = max(2 * WEEK_STEPS + 240, n - 3 * WEEK_STEPS)
    if cut + 2 * WEEK_STEPS + 240 >= n:
        cut = n - 2 * WEEK_STEPS - 360

    coef = identify_2store(room, outside, dose, weather, cut)
    plant = identify_4store_plant(
        room, outside, water, status, call, cs, dhw, dose, weather, cut, params["pza_x"], params["pza_y"]
    )

    fast = thermal_store(dose, 1.0)
    slow = thermal_store(dose, 4.0)
    mem4 = np.column_stack([thermal_store(dose, h) for h in (0.5, 2.0, 6.0, 12.0)])
    # state columns: [room, water, status, fast, slow, m0.5, m2, m6, m12]
    state = np.column_stack([room, water, status, fast, slow, mem4])

    # Compute 1-step realized thermal residuals (noise2, noise4) strictly causally.
    s2 = state[:, [0, 3, 4, 2, 1]]
    noise2 = np.full(n - 1, np.nan, dtype=float)
    pred2 = s2[:-1, 0] + observed_drift(s2[:-1], weather[1:], coef)
    noise2[:] = room[1:] - pred2

    deep = state[:, [0, 5, 6, 7, 8, 1, 2]]
    pred4 = advance_4store(plant, deep[:-1], weather[1:], status[:-1], np.clip(cs[:-1], 31.0, 63.0), 1.0)[..., 0]
    noise4 = room[1:] - pred4

    real = s2.copy()
    real[bad] = np.nan

    bundle = {
        "ts": ts,
        "state": state,
        "real": real,
        "weather": weather,
        "outside": outside,
        "bad": bad,
        "noise2": noise2,
        "noise4": noise4,
        "coef": coef,
        "plant": plant,
    }
    return bundle, int(cut)


def run_cem_episode(
    pop: np.ndarray,
    starts: np.ndarray,
    bundle: dict[str, Any],
    ctx: np.ndarray,
    rng: np.random.Generator,
    steps: int,
    params: dict[str, Any],
    *,
    gas_weight: float = 0.0,
) -> np.ndarray:
    """Evaluate a CEM candidate population over randomized 24h episodes (supports v2 and v3 RMA)."""
    is_v3 = pop.shape[-1] == len(FEATURES_V3)
    real = bundle["real"]
    weather_all = bundle["weather"]
    noise = bundle["noise2"]
    coef = bundle["coef"]
    presets = params["presets"]
    pza_x, pza_y = params["pza_x"], params["pza_y"]
    limits = params["limits"]

    n = len(starts)
    s0 = real[starts].copy()
    s0[:, 0] += rng.normal(0.0, 0.4, n)
    s = np.broadcast_to(s0, (len(pop), n, 5))
    last = np.where(s[..., 3] > 0.5, np.clip(np.rint(s[..., 4]), limits[0], limits[1]), 0.0)
    dwell = np.full(last.shape, 3)

    gain = rng.uniform(0.75 if is_v3 else 0.78, 1.25 if is_v3 else 1.22, n)
    response = rng.uniform(0.50 if is_v3 else 0.52, 0.96, n)
    lag_min = np.where(rng.random(n) < 0.35, 0.001, rng.uniform(2.0, 45.0 if is_v3 else 32.0, n))
    retention = np.exp(-10.0 / lag_min)
    pipe = s[..., 1].copy()

    weather = weather_all[starts[:, None] + np.arange(steps + 1)].copy()
    weather[:, :, 0] = np.clip(weather[:, :, 0] + rng.uniform(-29.0, 3.0, (n, 1)), -37.0, 18.0)
    unmeasured = rng.uniform(-0.08 if is_v3 else -0.07, 0.07 if is_v3 else 0.055, n) / 6.0
    use_pza = rng.random(n) < (0.70 if is_v3 else 0.65)

    ring = [s[..., 0]] * 6
    obs = np.zeros_like(last)
    cost = np.zeros_like(last)
    bias = np.zeros_like(last)
    starts_cnt = np.zeros_like(last)

    if is_v3:
        init_warm = rng.random(n) < 0.5
        gain_hat = np.broadcast_to(
            np.where(init_warm, np.clip(gain + rng.normal(0.0, 0.04, n), 0.7, 1.3), 1.0),
            last.shape,
        ).copy()
        p_gain = np.full_like(last, 0.04)
        bias_hat = np.broadcast_to(
            np.where(init_warm, np.clip(unmeasured * 6.0 + rng.normal(0.0, 0.02, n), -0.25, 0.25), 0.0),
            last.shape,
        ).copy()
        p_bias = np.full_like(last, 0.015)
        h_acc = np.zeros_like(last)
        b_acc = np.zeros_like(last)
        r_acc = np.zeros_like(last)

    for j in range(steps):
        t = starts + j
        if is_v3:
            pza_j = np.floor(pza_curve(weather[:, j, 0], pza_x, pza_y) - 0.1)[None, :]
            call, cap = eval_policy_v3(
                pop[:, None], s, ring[j % 6], weather[:, j], ctx[t], obs, last, dwell,
                gain_hat, bias_hat, pza_j, limits,
            )
        else:
            call, cap = eval_policy(pop[:, None], s, ring[j % 6], weather[:, j], ctx[t], obs, last, dwell, limits)
        ring[j % 6] = s[..., 0]
        pza_cap = pza_preset_cap(cap, weather[:, j, 0], call, presets, pza_x, pza_y)
        eff_cap = np.where(use_pza[None, :], pza_cap, cap)
        eff_call = np.where(eff_cap > 0.0, call, 0.0)
        was = s[..., 3]
        before = s
        s, pipe = step_delayed(
            s, weather[:, j + 1], eff_call, eff_cap, coef, gain, noise[t] + unmeasured, response, pipe, retention
        )
        obs = update_observer(obs, before, s, weather[:, j + 1], coef)
        if is_v3:
            air_n, wind_n, _, se_n, nw_n = np.moveaxis(weather[:, j + 1], -1, 0)
            loss_n = (air_n - before[..., 0]) / 30.0
            dr_base = (
                coef[0]
                + loss_n * (coef[1] + coef[2] * wind_n / 12.0)
                + coef[5] * se_n / 300.0
                + coef[6] * nw_n / 150.0
            ) / 6.0
            dr_heat = (coef[3] * before[..., 1] + coef[4] * before[..., 2]) / 24.0 / 6.0
            h_acc += dr_heat
            b_acc += dr_base
            r_acc += s[..., 0] - before[..., 0]
            if (j + 1) % 6 == 0:
                gain_hat, p_gain, bias_hat, p_bias = update_rls_vec(
                    gain_hat, p_gain, bias_hat, p_bias, h_acc, b_acc, r_acc
                )
                h_acc.fill(0.0)
                b_acc.fill(0.0)
                r_acc.fill(0.0)

        err = s[..., 0] - ctx[t, 0]
        st = eff_call * (1.0 - was)
        starts_cnt += st
        g_burn = gas_energy_vec(eff_call, s[..., 4], s[..., 0]) if gas_weight > 0.0 else 0.0
        cost += (
            1.8 * np.abs(err)
            + 2.2 * err**2
            + 2.2 * np.maximum(np.abs(err) - 0.30, 0.0)
            + 1.15 * st
            + 0.018 * eff_call * was * np.abs(eff_cap - last)
            + 6.0 * np.maximum(s[..., 0] - 24.5, 0.0)
            + 30.0 * np.maximum(s[..., 0] - 24.9, 0.0)
            + 3.0 * np.maximum(22.3 - s[..., 0], 0.0)
            + call * (0.04 * np.maximum(cap - 60.0, 0.0) + 0.008 * np.maximum(cap - 58.0, 0.0) ** 2)
            + 0.18 * np.maximum(s[..., 4] - 64.0, 0.0)
            + gas_weight * g_burn
        )
        bias += err
        dwell = np.where(eff_call == was, dwell + 1, 1)
        last = eff_cap

    excess_starts = np.maximum(0.0, starts_cnt * (float(STEPS_PER_DAY) / steps) - 5.8)
    loss = (cost + 0.45 * np.abs(bias)) / steps + 0.35 * excess_starts
    sign_pen = (
        np.maximum(0.0, pop[:, 1, 1:5] + 0.05).sum(axis=1)
        + np.maximum(0.0, pop[:, 1, 9] + 0.05)
        + np.maximum(0.0, pop[:, 0, [1, 2, 4, 9]] + 0.01).sum(axis=1)
        + np.maximum(0.0, 0.5 - pop[:, 1, 5])
        + np.maximum(0.0, pop[:, 1, 5] - 9.2)
    )
    if is_v3:
        sign_pen = sign_pen + (
            np.maximum(0.0, -pop[:, 1, 19])
            + np.maximum(0.0, -pop[:, 0, 19])
            + np.maximum(0.0, pop[:, 1, 20])
            + np.maximum(0.0, pop[:, 0, 20])
            + np.maximum(0.0, pop[:, 0, 22])
            + np.maximum(0.0, pop[:, 1, 22])
        )
    return 0.8 * loss.mean(axis=1) + 0.2 * np.quantile(loss, 0.85, axis=1) + 1.0 * sign_pen


def train_seed(
    bundle: dict[str, Any],
    cut: int,
    seed: int,
    initial: np.ndarray,
    params: dict[str, Any],
    *,
    steps: int = STEPS_PER_DAY,
    rounds: int = 80,
    size: int = 96,
    batch: int = 28,
    gas_weight: float = 0.0,
) -> list[np.ndarray]:
    """Run one seeded episodic CEM optimization strictly inside [:cut]."""
    ts = bundle["ts"]
    real = bundle["real"]
    weather = bundle["weather"]
    noise = bundle["noise2"]

    ctx = build_context(ts[: cut - 24], weather[:cut], params["schedule"], params["tz_offset_hours"])
    valid = (np.isfinite(real[:-1]).all(axis=1) & np.isfinite(noise))[: len(ctx)]
    starts = np.flatnonzero(np.convolve(valid.astype(int), np.ones(steps, dtype=int), "valid") == steps)
    if len(starts) == 0:
        raise ValueError("No complete valid training episodes found before cut")

    rng = np.random.default_rng(seed)
    mu = initial.copy()
    is_v3 = mu.shape == (2, len(FEATURES_V3))
    if not is_v3 and mu.shape != (2, len(FEATURES)):
        raise ValueError(f"Initial weights must have shape (2, {len(FEATURES)}) or (2, {len(FEATURES_V3)}), got {mu.shape}")
    base_spread = BASE_SPREAD_V3 if is_v3 else BASE_SPREAD
    scale = base_spread * 0.74
    bank: list[np.ndarray] = []

    half = max(2, size // 2)
    elite_k = max(2, (2 * half) // 8)
    for g in range(rounds):
        delta = rng.normal(size=(half, *mu.shape)) * scale
        pop = mu + np.concatenate([delta, -delta], axis=0)
        loss = run_cem_episode(
            pop, rng.choice(starts, batch), bundle, ctx, rng, steps, params, gas_weight=gas_weight
        )
        if not np.isfinite(loss).all():
            raise ValueError("Non-finite episode loss encountered during CEM")
        elite = pop[loss.argsort()[:elite_k]]
        mu = 0.3 * mu + 0.7 * elite.mean(axis=0)
        scale = np.maximum(0.06 * base_spread, 0.5 * scale + 0.5 * elite.std(axis=0))
        if (g + 1) % 10 == 0 or g + 1 == rounds:
            bank.append(mu.copy())
    return bank


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PZA-aware RL v2 (19f) or Online-Adaptive RMA RL v3 (24f) heating supply policy via CEM."
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Path to 10-minute telemetry .npz archive.")
    parser.add_argument("--synthetic-demo", action="store_true", help="Generate a synthetic 42-day dataset for testing.")
    parser.add_argument("--config", type=Path, default=None, help="Path to ml-climate config.json (schedule, PZA, presets).")
    parser.add_argument("--init", type=Path, default=None, help="Optional initial supply-v2.json or supply-v3.json policy weights.")
    parser.add_argument("--version", type=int, choices=[2, 3], default=2, help="Policy version: 2 (19f) or 3 (24f RMA online-adaptive).")
    parser.add_argument("--gas-weight", type=float, default=None, help="Gas burn penalty weight (default: 0.001 for v3, 0.0 for v2; explicit values apply to both versions).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for supply-bank-v{2,3}.npy.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[479, 1831, 5281, 9127], help="CEM random seeds.")
    parser.add_argument("--rounds", type=int, default=80, help="CEM generations per seed (default: 80).")
    parser.add_argument("--size", type=int, default=96, help="Population size per generation (default: 96).")
    parser.add_argument("--batch", type=int, default=28, help="Episodes per generation (default: 28).")
    parser.add_argument("--steps", type=int, default=STEPS_PER_DAY, help="Episode horizon in 10-min bins (default: 144).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dataset is None and not args.synthetic_demo:
        raise SystemExit("Pass --dataset <archive.npz> or --synthetic-demo.")

    params = load_site_params(args.config)
    bundle, cut = load_dataset(args.dataset, params)

    target_feats = FEATURES_V3 if args.version == 3 else FEATURES
    initial = (INITIAL_WEIGHTS_V3 if args.version == 3 else INITIAL_WEIGHTS).copy()
    if args.init is not None:
        init_json = json.loads(args.init.read_text(encoding="utf-8"))
        arr = np.asarray(init_json["weights"], dtype=float)
        if arr.shape == (2, len(target_feats)):
            initial = arr
        elif args.version == 3 and arr.shape == (2, len(FEATURES)):
            initial = np.hstack([arr, INITIAL_WEIGHTS_V3[:, len(FEATURES) :]])
        elif args.version == 2 and arr.shape == (2, len(FEATURES) - 2):
            initial = np.pad(arr, ((0, 0), (0, 2)))
        else:
            raise ValueError(f"Unsupported init weights shape {arr.shape} for version {args.version}")

    gas_w = max(0.0, float(args.gas_weight)) if args.gas_weight is not None else (0.001 if args.version == 3 else 0.0)
    bank: list[np.ndarray] = []
    for seed in args.seeds:
        checkpoints = train_seed(
            bundle,
            cut,
            seed,
            initial,
            params,
            steps=args.steps,
            rounds=args.rounds,
            size=args.size,
            batch=args.batch,
            gas_weight=gas_w,
        )
        bank.extend(checkpoints)
        valid_count = sum(valid_weights(w) for w in checkpoints)
        print(f"seed={seed} checkpoints={len(checkpoints)} physical_valid={valid_count}/{len(checkpoints)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    bank_path = args.out / f"supply-bank-v{args.version}.npy"
    np.save(bank_path, np.asarray(bank, dtype=float))

    meta = {
        "version": args.version,
        "cut": cut,
        "candidates": len(bank),
        "physical_valid": int(sum(valid_weights(w) for w in bank)),
        "seeds": args.seeds,
        "rounds": args.rounds,
        "gas_weight": gas_w,
        "features": list(target_feats),
        "coef": bundle["coef"].tolist(),
        "limits": [int(params["limits"][0]), int(params["limits"][1])],
    }
    (args.out / "train-meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(bank)} v{args.version} candidates to {bank_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
