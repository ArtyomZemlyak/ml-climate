#!/usr/bin/env python3
"""Offline chronological policy selector and 18-scenario stress evaluator for ml-climate.

Pure NumPy + standard library. Selects the best physically valid candidate strictly
on the chronological validation window (zero holdout leakage), then evaluates the
selected policy across plant-mismatch, door-draft, pipe-delay, deep-frost, mixer-knee,
and sudden-sun stress scenarios under continuous, preset, and PZA+preset actuators.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_policy as tp  # noqa: E402


def format_local(ts: int, tz_offset_hours: float) -> str:
    tz = timezone(timedelta(hours=tz_offset_hours))
    return datetime.fromtimestamp(int(ts), tz).isoformat(timespec="minutes")


def valid_windows(bundle: dict[str, Any], start: int, end: int, steps: int) -> list[int]:
    state = bundle["state"]
    noise2 = bundle["noise2"]
    noise4 = bundle["noise4"]
    out: list[int] = []
    for i in range(max(216, start), min(end, len(state) - steps - 25)):
        if (
            np.isfinite(state[i - 6 : i + steps + 1]).all()
            and np.isfinite(noise2[i : i + steps]).all()
            and np.isfinite(noise4[i : i + steps]).all()
        ):
            out.append(i)
    return out


def night_door_gains(ts: np.ndarray, idx: np.ndarray, steps: int, seed: int, tz_offset_hours: float) -> np.ndarray:
    """Random night/day radiator-transfer gain disturbances (open door or draft)."""
    rng = np.random.default_rng(seed)
    n = len(idx)
    gains = np.ones((n, steps, 1), dtype=float)
    for k in range(n):
        t_seq = ts[idx[k] + np.arange(steps)]
        hours = np.floor(t_seq / 3600.0 + tz_offset_hours).astype(np.int64) % 24
        night_mask = (hours >= 22) | (hours < 7)
        night_gain = rng.uniform(0.75, 1.20)
        day_gain = rng.uniform(0.85, 1.15)
        gains[k, :, 0] = np.where(night_mask, night_gain, day_gain)
    return gains


def rollout_suite(
    bundle: dict[str, Any],
    idx: np.ndarray | list[int],
    steps: int,
    bank: np.ndarray,
    kind: str,
    gain: np.ndarray,
    params: dict[str, Any],
    *,
    limits_mode: str | None = None,
    weather_start: int | None = None,
    room_delta: float = 0.0,
    solar: float = 1.0,
    lag: float = 0.0,
    response: float = 0.88,
    actual: bool = False,
    knee: float | None = None,
    temp_shift: float = 0.0,
) -> list[dict[str, float]]:
    """Run paired multi-candidate rollouts on identical weather and disturbances."""
    ts = bundle["ts"]
    state = bundle["state"]
    w = bundle["weather"].copy()
    outside = bundle["outside"]
    noise2 = bundle["noise2"]
    noise4 = bundle["noise4"]
    coef = bundle["coef"]
    plant = bundle["plant"]

    presets = params["presets"]
    pza_x, pza_y = params["pza_x"], params["pza_y"]
    limits = params["limits"]
    schedule = params["schedule"]
    tz = params["tz_offset_hours"]

    idx_arr = np.asarray(idx, dtype=np.int64)
    count = len(bank)
    weather_idx = idx_arr if weather_start is None else np.full_like(idx_arr, weather_start)

    if temp_shift:
        w[:, 0] = np.clip(w[:, 0] + temp_shift, -37.0, 18.0)
    w[:, 3:] *= solar
    ctx = tp.build_context(ts[:-24], w, schedule, tz)

    forcing = w.copy()
    if actual:
        forcing[: len(outside), 0] = outside
        if temp_shift:
            forcing[: len(outside), 0] = np.clip(forcing[: len(outside), 0] + temp_shift, -37.0, 18.0)

    s = np.tile(state[idx_arr][:, [0, 3, 4, 2, 1]], (count, 1, 1))
    deep = np.tile(state[idx_arr][:, [0, 5, 6, 7, 8, 1, 2]], (count, 1, 1))
    s[..., 0] += room_delta
    deep[..., 0] += room_delta

    obs = np.zeros(s.shape[:2], dtype=float)
    dwell = np.full(obs.shape, 3, dtype=int)
    previous = np.where(s[..., 3] > 0.5, np.clip(np.rint(s[..., 4]), limits[0], limits[1]), 0.0)
    ring = [state[idx_arr - 6 + j, 0] + room_delta for j in range(6)]
    pipe = s[..., 1].copy()
    observed = s
    retention = np.exp(-10.0 / max(lag, 0.001))
    is_v3 = bank.shape[-1] == len(tp.FEATURES_V3)
    if is_v3:
        gain_hat = np.ones_like(obs)
        p_gain = np.full_like(obs, 0.04)
        bias_hat = np.zeros_like(obs)
        p_bias = np.full_like(obs, 0.015)
        h_acc = np.zeros_like(obs)
        b_acc = np.zeros_like(obs)
        r_acc = np.zeros_like(obs)
    rows = []

    for j in range(steps):
        t = idx_arr + j
        h = weather_idx + j
        was = s[..., 3]
        if is_v3:
            pza_j = np.floor(tp.pza_curve(w[h, 0], pza_x, pza_y) - 0.1)[None, :]
            call, cap = tp.eval_policy_v3(
                bank[:, None], observed, ring[j % 6], w[h], ctx[h], obs, previous, dwell,
                gain_hat, bias_hat, pza_j, limits,
            )
        else:
            call, cap = tp.eval_policy(bank[:, None], observed, ring[j % 6], w[h], ctx[h], obs, previous, dwell, limits)
        ring[j % 6] = s[..., 0]

        if limits_mode == "pza_presets":
            cap = tp.pza_preset_cap(cap, forcing[h, 0], call, presets, pza_x, pza_y)
            call = np.where(cap > 0.0, call, 0.0)
        elif limits_mode == "presets":
            cap = np.where(call > 0.5, presets[np.argmin(np.abs(cap[..., None] - presets), axis=-1)], 0.0)

        before = observed
        eff = gain[:, j, 0]
        if kind == "stores4":
            deep = tp.advance_4store(plant, deep, forcing[h + 1], call, cap, eff)
            deep[..., 0] += noise4[t]
            dose = np.maximum(0.0, 0.8 * deep[..., 5] + 0.2 * s[..., 4] - s[..., 0]) * call
            s = np.stack(
                [
                    deep[..., 0],
                    s[..., 1] * tp.DECAY_2[0] + (1.0 - tp.DECAY_2[0]) * dose,
                    s[..., 2] * tp.DECAY_2[1] + (1.0 - tp.DECAY_2[1]) * dose,
                    call,
                    deep[..., 5],
                ],
                axis=-1,
            )
        elif kind == "delay":
            s, pipe = tp.step_delayed(
                s, forcing[h + 1], call, cap, coef, eff, noise2[t], response, pipe, retention, knee=knee
            )
        else:
            s, _ = tp.step_delayed(s, forcing[h + 1], call, cap, coef, eff, noise2[t], 0.88, s[..., 1], 0.0)

        observed = s
        if knee is not None:
            # Hide mixer saturation from the policy observer (no post-mixer sensor).
            observed = s.copy()
            dose_obs = np.maximum(0.0, 0.8 * s[..., 4] + 0.2 * before[..., 4] - before[..., 0]) * call
            observed[..., 1] = tp.DECAY_2[0] * before[..., 1] + (1.0 - tp.DECAY_2[0]) * dose_obs
            observed[..., 2] = tp.DECAY_2[1] * before[..., 2] + (1.0 - tp.DECAY_2[1]) * dose_obs

        obs = tp.update_observer(obs, before, observed, w[h + 1], coef)
        if is_v3:
            air_n, wind_n, _, se_n, nw_n = np.moveaxis(w[h + 1], -1, 0)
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
            r_acc += observed[..., 0] - before[..., 0]
            if (j + 1) % 6 == 0:
                gain_hat, p_gain, bias_hat, p_bias = tp.update_rls_vec(
                    gain_hat, p_gain, bias_hat, p_bias, h_acc, b_acc, r_acc
                )
                h_acc.fill(0.0)
                b_acc.fill(0.0)
                r_acc.fill(0.0)

        err = s[..., 0] - ctx[h, 0]
        g_burn = tp.gas_energy_vec(call, s[..., 4], s[..., 0])
        rows.append(
            np.stack([err, call * (1.0 - was), was * call * np.abs(previous - cap), s[..., 0], cap, s[..., 4], g_burn], axis=-1)
        )
        dwell = np.where(was == call, dwell + 1, 1)
        previous = cap

    e, start_ev, change, temp, cap_arr, bt, g_arr = np.moveaxis(np.asarray(rows), -1, 0)
    if not np.isfinite(e + start_ev + change + temp + cap_arr + bt + g_arr).all():
        raise ValueError("Non-finite rollout metric encountered")

    step_cost = (
        1.8 * np.abs(e)
        + 2.2 * e**2
        + 2.2 * np.maximum(np.abs(e) - 0.30, 0.0)
        + 1.15 * start_ev
        + 0.018 * change
        + 6.0 * np.maximum(temp - 24.5, 0.0)
        + 30.0 * np.maximum(temp - 24.9, 0.0)
        + 3.0 * np.maximum(22.3 - temp, 0.0)
        + 0.04 * np.maximum(cap_arr - 60.0, 0.0)
        + 0.008 * np.maximum(cap_arr - 58.0, 0.0) ** 2
        + 0.18 * np.maximum(bt - 64.0, 0.0)
    )

    out: list[dict[str, float]] = []
    for i in range(count):
        x = e[:, i]
        water = cap_arr[:, i]
        sd = float(start_ev[:, i].mean() * tp.STEPS_PER_DAY)
        o25 = float(100.0 * (temp[:, i] > 25.0).mean())
        b22 = float(100.0 * (temp[:, i] < 22.0).mean())
        f65 = float(100.0 * (bt[:, i] >= 65.0).mean())
        sel_cost = float(step_cost[:, i].mean()) + max(0.0, sd - 5.8) * 0.35 + o25 * 0.5 + b22 * 0.5 + f65 * 0.02
        metrics = {
            "mae": float(np.abs(x).mean()),
            "rmse": float(np.sqrt((x**2).mean())),
            "p90": float(np.quantile(np.abs(x), 0.9)),
            "bias": float(x.mean()),
            "within20_pct": float(100.0 * (np.abs(x) <= 0.2).mean()),
            "within_pct": float(100.0 * (np.abs(x) <= 0.5).mean()),
            "cold_pct": float(100.0 * (x < -0.5).mean()),
            "hot_pct": float(100.0 * (x > 0.5).mean()),
            "over25_pct": o25,
            "below22_pct": b22,
            "maximum": float(temp[:, i].max()),
            "minimum": float(temp[:, i].min()),
            "starts_day": sd,
            "max_requested": float(water.max()),
            "max_flow": float(bt[:, i].max()),
            "flow_ge_65_pct": f65,
            "gas_index": float(g_arr[:, i].mean()),
            "cost": sel_cost,
        }
        out.append({k: round(v, 5) for k, v in metrics.items()})
    return out


def select_candidate(
    bundle: dict[str, Any],
    cut: int,
    bank: np.ndarray,
    params: dict[str, Any],
) -> tuple[int, int]:
    """Select the minimax-optimal physically valid policy strictly on validation [cut : cut + 2*WEEK]."""
    bad = bundle["bad"]
    days: list[int] = []
    for i in valid_windows(bundle, cut, cut + 2 * tp.WEEK_STEPS - 24, tp.STEPS_PER_DAY):
        if not bad[i - 216 : i + tp.STEPS_PER_DAY + 1].any() and (not days or i - days[-1] >= tp.STEPS_PER_DAY):
            days.append(i)
    if len(days) < 3:
        raise ValueError(f"Not enough clean validation days ({len(days)} < 3)")

    eligible = np.array([tp.valid_weights(w) for w in bank], dtype=bool)
    if not eligible.any():
        raise ValueError("No candidate satisfies physical weight sign constraints")

    idx = np.repeat(days, 4)
    gain = night_door_gains(bundle["ts"], idx, tp.STEPS_PER_DAY, 541, params["tz_offset_hours"])
    gain_lo = np.full((len(idx), tp.STEPS_PER_DAY, 1), 0.8)
    gain_1 = np.full((len(idx), tp.STEPS_PER_DAY, 1), 1.0)
    gain_hi = np.full((len(idx), tp.STEPS_PER_DAY, 1), 1.2)

    scenarios = (
        ("stores2", 0.0, "pza_presets", gain, 0.0, 1.0, 0.0),
        ("stores4", 0.0, "pza_presets", gain, 0.0, 1.0, 0.0),
        ("stores4", 0.0, "pza_presets", gain_lo, 0.0, 1.0, 0.0),
        ("stores4", 0.0, "pza_presets", gain_hi, 0.0, 1.0, 0.0),
        ("stores4", 0.0, None, gain_1, 0.0, 1.0, 0.0),
        ("stores4", 0.0, None, gain_lo, 0.0, 1.0, 0.0),
        ("stores4", 0.0, "pza_presets", gain, 0.0, 1.0, -22.0),
        ("stores4", 0.0, None, gain_1, 0.0, 1.0, -22.0),
        ("delay", 20.0, "pza_presets", gain, 0.0, 1.0, 0.0),
        ("delay", 40.0, "pza_presets", gain, 0.0, 1.0, 0.0),
        ("stores4", 0.0, "presets", gain, 0.0, 1.0, 0.0),
        ("delay", 30.0, "pza_presets", gain_hi, 0.5, 1.4, 0.0),
    )

    costs = []
    for kind, lag, lim, g_arr, rd, sol, tshift in scenarios:
        scores = rollout_suite(
            bundle,
            idx,
            tp.STEPS_PER_DAY,
            bank,
            kind,
            g_arr,
            params,
            limits_mode=lim,
            lag=lag,
            response=0.60,
            room_delta=rd,
            solar=sol,
            temp_shift=tshift,
        )
        costs.append([r["cost"] for r in scores])

    costs_arr = np.asarray(costs, dtype=float)
    best_per_scenario = np.maximum(1e-6, np.min(costs_arr[:, eligible], axis=1, keepdims=True))
    ratio = costs_arr / best_per_scenario
    score = np.where(eligible, 0.6 * ratio.mean(axis=0) + 0.4 * ratio.max(axis=0), np.inf)
    return int(np.argmin(score)), len(days)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chronologically select and stress-test an offline RL v2 heating policy."
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Path to 10-minute telemetry .npz archive.")
    parser.add_argument("--synthetic-demo", action="store_true", help="Evaluate on the deterministic 42-day synthetic dataset.")
    parser.add_argument("--config", type=Path, default=None, help="Path to ml-climate config.json.")
    parser.add_argument("--bank", type=Path, default=None, help="Path to supply-bank-v2.npy from train_policy.py.")
    parser.add_argument("--policy", type=Path, default=None, help="Path to a single supply-v2.json policy to evaluate directly.")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional baseline supply-v2.json policy for paired comparison.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for supply-results.json and supply-v2.json.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dataset is None and not args.synthetic_demo:
        raise SystemExit("Pass --dataset <archive.npz> or --synthetic-demo.")
    if args.bank is None and args.policy is None:
        raise SystemExit("Pass --bank <supply-bank-v2.npy> or --policy <supply-v2.json>.")

    params = tp.load_site_params(args.config)
    bundle, cut = tp.load_dataset(args.dataset, params)
    ts = bundle["ts"]
    bad = bundle["bad"]
    outside = bundle["outside"]
    tz = params["tz_offset_hours"]

    if args.bank is not None:
        bank = np.load(args.bank)
        selected, val_days = select_candidate(bundle, cut, bank, params)
        candidate = bank[selected]
    else:
        raw_pol = json.loads(args.policy.read_text(encoding="utf-8"))
        candidate = np.asarray(raw_pol["weights"], dtype=float)
        if not tp.valid_weights(candidate):
            raise SystemExit("Input policy fails physical weight sign constraints.")
        selected, val_days = 0, 0

    baseline = None
    if args.baseline is not None:
        baseline = np.asarray(json.loads(args.baseline.read_text(encoding="utf-8"))["weights"], dtype=float)

    bad_idx = np.flatnonzero(bad)
    start = max(cut + 2 * tp.WEEK_STEPS, (int(bad_idx[-1]) + 217) if len(bad_idx) else cut + 2 * tp.WEEK_STEPS)
    n_holdout = len(ts) - 25 - start
    if n_holdout < tp.STEPS_PER_DAY:
        raise ValueError(f"Holdout window too short ({n_holdout} bins)")

    result: dict[str, Any] = {
        "train_end": format_local(int(ts[cut]), tz),
        "validation_days": val_days,
        "selected_index": selected,
        "test_start": format_local(int(ts[start]), tz),
        "test_end": format_local(int(ts[start + n_holdout]), tz),
        "steps": int(n_holdout),
        "physical_valid": tp.valid_weights(candidate),
        "tests": {},
    }

    def run_named(name: str, idx: np.ndarray | list[int], steps: int, kind: str, gain: np.ndarray, **kwargs: Any) -> None:
        entries: list[tuple[str, np.ndarray, str | None]] = []
        if baseline is not None:
            entries.append(("baseline_pza", baseline, "pza_presets"))
        entries.extend(
            [
                ("unconstrained", candidate, None),
                ("presets", candidate, "presets"),
                ("pza_presets", candidate, "pza_presets"),
            ]
        )
        res = result["tests"][name] = {}
        for label, actor, lim_mode in entries:
            res[label] = rollout_suite(
                bundle, idx, steps, actor[None], kind, gain, params, limits_mode=lim_mode, actual=True, **kwargs
            )[0]
        summary = " | ".join(
            f"{lbl}: MAE={m['mae']:.3f} p90={m['p90']:.3f} starts={m['starts_day']:.2f} >25C={m['over25_pct']:.1f}%"
            for lbl, m in res.items()
        )
        print(f"{name:15s}  {summary}", flush=True)

    for kind in ("stores2", "stores4"):
        for g in (0.8, 1.0, 1.2):
            run_named(f"{kind}-{g}", [start], n_holdout, kind, np.full((1, n_holdout, 1), g))
        door_idx = np.repeat(start, 16)
        run_named(f"{kind}-door", door_idx, n_holdout, kind, night_door_gains(ts, door_idx, n_holdout, 9463, tz))

    for minutes in (10, 30, 60):
        run_named(f"pipe{minutes}", [start], n_holdout, "delay", np.ones((1, n_holdout, 1)), lag=float(minutes), response=0.58)
    run_named("response86", [start], n_holdout, "delay", np.ones((1, n_holdout, 1)), lag=30.0, response=0.86)

    cold = np.flatnonzero(outside <= -25.0)
    if len(cold) >= 12:
        origin = int(cold[0])
        max_frost = len(ts) - 25 - origin
        if max_frost >= 12:
            cold_steps = min(
                int(cold[-1] - origin + 1),
                max(tp.STEPS_PER_DAY // 2, n_holdout - 18),
                max_frost,
            )
            cold_starts = start + np.arange(0, max(1, n_holdout - cold_steps), 18)
            result["frost"] = {
                "origin": format_local(int(ts[origin]), tz),
                "end": format_local(int(ts[origin + cold_steps]), tz),
                "outside_min": round(float(outside[cold].min()), 2),
                "scenarios": int(len(cold_starts)),
            }
            for kind in ("stores2", "stores4", "delay"):
                run_named(
                    f"frost-{kind}",
                    cold_starts,
                    cold_steps,
                    kind,
                    night_door_gains(ts, np.full_like(cold_starts, origin), cold_steps, 510, tz),
                    weather_start=origin,
                    lag=30.0,
                    response=0.58,
                )
            for knee in (50.0, 56.0):
                run_named(
                    f"mixer{int(knee)}",
                    cold_starts,
                    cold_steps,
                    "delay",
                    night_door_gains(ts, np.full_like(cold_starts, origin), cold_steps, 510, tz),
                    weather_start=origin,
                    lag=30.0,
                    response=0.86,
                    knee=knee,
                )
            run_named(
                "hot-sun",
                cold_starts,
                cold_steps,
                "delay",
                np.full((len(cold_starts), cold_steps, 1), 1.2),
                room_delta=0.6,
                solar=1.6,
                lag=35.0,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "supply-results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    is_v3 = candidate.shape[-1] == len(tp.FEATURES_V3)
    ver = 3 if is_v3 else 2
    out_name = f"supply-v{ver}.json"
    policy_doc = {
        "weights": candidate.tolist(),
        "coef": bundle["coef"].tolist(),
        "version": ver,
        "features": list(tp.FEATURES_V3 if is_v3 else tp.FEATURES),
        "limits": [int(params["limits"][0]), int(params["limits"][1])],
        "step": 1,
    }
    (args.out / out_name).write_text(json.dumps(policy_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Selected candidate #{selected} (v{ver}) -> {args.out / out_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
