# Offline Policy Training & Audit Tools

This directory holds the offline Python tools for `ml-climate`. The live daemon runs purely in Rust and never executes Python. You run these scripts on your own computer to train a heating policy for your house, test it against tough winter edge cases, and check your repository for leaked secrets.

## Requirements

- Python 3.11 or newer
- `numpy>=1.26` (zero PyTorch or GPU dependencies)

Install dependencies:

```bash
pip install -r tools/requirements.txt
```

## 1. Quick Smoke Test (No Hardware Required)

Before collecting house telemetry, verify the trainer and stress evaluator on a built-in 42-day synthetic winter dataset:

```bash
# Train RL v3 (24-feature Online-Adaptive RMA + gas-efficiency objective)
python tools/train_policy.py --synthetic-demo --version 3 --gas-weight 0.001 --rounds 20 --size 32 --batch 8 --seeds 479 1831 --out /tmp/demo-out
python tools/evaluate_policy.py --synthetic-demo --bank /tmp/demo-out/supply-bank-v3.npy --out /tmp/demo-out

# Or train legacy RL v2 (19 features)
python tools/train_policy.py --synthetic-demo --version 2 --rounds 20 --size 32 --batch 8 --seeds 479 1831 --out /tmp/demo-v2
python tools/evaluate_policy.py --synthetic-demo --bank /tmp/demo-v2/supply-bank-v2.npy --out /tmp/demo-v2
```

This produces:

- `/tmp/demo-out/supply-bank-v3.npy` (or `supply-bank-v2.npy`) — candidate policy checkpoints from the Cross-Entropy Method (CEM) search.
- `/tmp/demo-out/supply-v3.json` (or `supply-v2.json`) — the winning physically valid policy ready for the Rust `ml-climate` daemon (`ModelBundle::load` prefers `supply-v3.json` and falls back to `supply-v2.json`).
- `/tmp/demo-out/supply-results.json` — full holdout metrics across plant-mismatch, draft, pipe-delay, deep-frost, mixer-knee, and sudden-sun stress tests, including `gas_index`.

For live on-device retraining without Python, use the pure-Rust gated retrainer: `ml-climate retrain --config config.json --state /var/lib/ml-climate --models /opt/ml-climate/models` (dry-run by default; add `--promote` only after reviewing gate metrics).

## 2. Train a Policy for Your Own House

Collect at least **29 days** of clean 10-minute telemetry from your runtime `points.sqlite` archive and pack it into an `.npz` file with these aligned 10-minute arrays:

| Array key | Shape | Description |
|---|---|---|
| `ts` | `(N,)` | Unix timestamps at the end of each 10-minute bin (600 s spacing) |
| `room` | `(N,)` | Indoor room temperature (°C) |
| `outside` | `(N,)` | Measured outdoor temperature (°C) |
| `water` | `(N,)` | Boiler supply flow temperature (°C) |
| `status` | `(N,)` | Heating circuit demand flag (`0.0` or `1.0`) |
| `call` | `(N,)` | Fraction of the 10-minute bin with active heating demand (`0.0..1.0`) |
| `cs` | `(N,)` | Boiler supply setpoint (°C) |
| `dhw` | `(N,)` | Domestic hot water (DHW) active fraction (`0.0..1.0`) |
| `weather` | `(N, 5)` | Forecast `[outdoor_c, wind_kmh, cloud_pct, solar_facade_1_wm2, solar_facade_2_wm2]` |
| `bad` | `(N,)` | Optional boolean mask for sensor outages or manual experiments |

Run the full multi-seed training and chronological evaluation:

```bash
python tools/train_policy.py \
  --dataset /path/to/house.npz \
  --config /path/to/config.json \
  --out /path/to/out

python tools/evaluate_policy.py \
  --dataset /path/to/house.npz \
  --config /path/to/config.json \
  --bank /path/to/out/supply-bank-v2.npy \
  --out /path/to/out
```

Inspect `/path/to/out/supply-results.json`. Confirm:

- `physical_valid` is `true` (all negative-feedback signs hold).
- `over25_pct` stays near `0.0%` on `frost-delay` and `stores4-1.0`.
- `starts_day` stays below `6.5` starts/day across all scenarios.

Copy `/path/to/out/supply-v2.json` into your server's `--models` directory, restart `ml-climate` in `--read-only` shadow mode first, and verify live decisions in the web dashboard before enabling actuation.

## 3. Zero-Leak Repository Audit

Before committing changes or opening a pull request, run:

```bash
python tools/check_no_leaks.py
```

The script exits non-zero if it detects any private key, live API token, non-RFC5737 IPv4 address, non-placeholder ZONT ID, personal home path, real email address, or committed runtime database/state file.
