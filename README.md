# ml-climate

**Safety-bounded reinforcement learning and thermal physics for hydronic home heating — written in Rust.**

`ml-climate` keeps water-heated homes (hydronic underfloor heating or radiators) steady around your daily schedule without boiler short-cycling or post-shutoff thermal overshoot. An online-adaptive reinforcement learning policy (**RL v3**, 24 features with live 1-hour orthogonal RLS plant identification; backward compatible with 19-feature **RL v2**) runs inside an independent 4-store machine learning (ML) thermal safety envelope and issues every command under a **10-minute hardware lease timer**, so your thermostat always falls back to its native schedule if the server stops or loses internet.

- **Online runtime:** Single static Rust binary (`#![forbid(unsafe_code)]`, **5.4 MiB RAM**, **< 2 µs** RL policy evaluation, **1.50 ms** full pipeline, **0.15 ms** core thermal step).
- **Two-timescale safe online RL:** Fast 1-hour orthogonal RLS tracks live heating gain (`gain_hat`) and idle thermal drift (`bias_hat`) while rejecting DHW and sensor gaps; slow pure-Rust `ml-climate retrain` runs gated offline-to-online CEM retraining against an 8-scenario physical safety gate before atomic model promotion.
- **Zero hardware needed to try:** Built-in 4-store virtual house simulator (`backend-sim`) with gas-burn proxy metrics and bilingual (**EN / RU**) web dashboard.
- **Modular backends:** Clean `HeatingBackend` and `TelemetrySource` traits with production **ZONT SMART 2.0 PRO** (`backend-zont`) and virtual simulator (`backend-sim`) implementations (ready for OpenTherm Gateway, Home Assistant, MQTT, or Modbus adapters).
- **Offline training:** Minimal Python + NumPy (`numpy>=1.26` only, zero PyTorch/GPU) trainer (`--version 2` or `--version 3`) and 18-scenario stress evaluator in [`tools/`](tools/README.md).

> **Full Documentation (GitHub Pages):** https://artyomzemlyak.github.io/ml-climate/
> ([Tutorials](docs/tutorials.html) · [How-To Guides](docs/how-to.html) · [Explanation](docs/explanation.html) · [Reference](docs/reference.html) · [13 Production Field Lessons](docs/troubleshooting.html))

---

## Why It Works

Hydronic radiators, pipes, and masonry walls have 45–80 minutes of thermal lag and zero active cooling. Even a tight ±0.1 °C thermostat turns the boiler off too late, letting stored radiator heat coast indoor air **+0.30 °C higher over the next 75 minutes**. `ml-climate` tracks fast and slow thermal stores, outdoor weather forecasts (Open-Meteo), and 3-hour schedule transitions to lower supply water or stop early before overshoot happens.

### Verified Winter Holdout Benchmarks (711 Ten-Minute Steps · 4-Store Plant)

| Control Strategy | Mean Error (MAE) | Within ±0.5 °C | Hot &gt; +0.5 °C | Starts / day | Frost &gt; 25 °C |
|---|---:|---:|---:|---:|---:|
| Standard relay thermostat + weather curve (PZA) | 0.560 °C | 54.0% | 28.0% | 4.20 | — |
| RL v1 baseline (continuous) | 0.316 °C | 79.2% | 12.7% | 5.40 | 1.9% |
| **RL v2 · continuous 30–70 °C (OpenTherm)** | **0.272 °C** | **85.0%** | **9.4%** | 6.08 | **0.0%** |
| **RL v2 · 6 discrete presets** | **0.280 °C** | **84.8%** | **8.3%** | 5.87 | **0.0%** |
| **RL v2 · 6 presets + PZA ceiling** | **0.293 °C** | **82.4%** | **7.7%** | **5.06** | **0.0%** |
| **RL v3 · online RMA + 6 presets + PZA** | **0.291 °C** | **85.8%** | **6.0%** | 5.87 | **0.0%** |

Across all 18 holdout stress scenarios (`±20%` gain mismatch, open-door drafts, 10–60 min underfloor/pipe lag, deep frost, mixer saturation knees, and sudden sun), **RL v3** outperforms frozen RL v2 on **16/18 scenarios**, cuts 60-minute hydronic lag MAE by **11.6%** (`0.386 -> 0.341 °C`), and keeps deep-frost 4-store overheating (`> 25 °C`) at `0.0%` (`≤ 0.05%` under 30-min frost lag).

---

## Architecture

```mermaid
flowchart LR
    subgraph Inputs["Telemetry & Forecast"]
        S["Sensors & OpenTherm Bus"]
        W["Open-Meteo Forecast"]
        C["config.json (Schedule & PZA)"]
    end

    subgraph Core["crates/climate-core (Zero unsafe Rust)"]
        RL["RL v3 RMA Policy (24f + 1h Orthogonal RLS, <2 us)"]
        ML["4-Store ML Safety Envelope + 16-Corner Gap Recovery"]
        Gate["Fail-Closed Gate (Room Bounds, PZA Cap, DHW, Manual)"]
    end

    subgraph Backends["Pluggable HeatingBackend"]
        Z["crates/backend-zont (SMART 2.0 PRO 10-min lease)"]
        SIM["crates/backend-sim (4-Store Virtual House)"]
        EXT["Custom (OTGW / Home Assistant / MQTT / Modbus)"]
    end

    UI["Loopback HTTP/1.1 Portal (127.0.0.1:8766 · EN / RU)"]

    S & W & C --> RL & ML
    RL & ML --> Gate
    Gate --> Z & SIM & EXT
    Core --> UI
```

---

## 30-Second Zero-Hardware Quickstart

Requires Rust 1.85+ (no boiler, API token, or Python required):

```bash
# 1. Run a 7-day winter simulation on the built-in 4-store virtual house
cargo run --release --bin ml-climate -- simulate --days 7

# 2. Run pure-Rust gated RL v3 retraining on a synthetic winter archive (dry-run)
cargo run --release --bin ml-climate -- retrain --synthetic-demo

# 3. Launch the local simulator daemon + EN/RU web dashboard on http://127.0.0.1:8766/
cargo run --release --bin ml-climate -- daemon \
  --config config.example.json \
  --state ./sim-state \
  --assets ./web
```

Open `http://127.0.0.1:8766/` in your browser (or `http://127.0.0.1:8766/?lang=ru` for Russian) and visit `/schedule.html` to test 24-hour schedules locally.

---

## Repository Layout

| Path | Description |
|---|---|
| `crates/climate-core` | Controller-agnostic core: `HeatingBackend` / `TelemetrySource` traits, RL v2/v3 RMA policy, 1h orthogonal RLS plant ID, pure-Rust gated CEM retrainer, 4-store ML safety envelope, 16-corner gap recovery, SQLite telemetry, Open-Meteo weather, `SiteConfig`, `ControllerLock`. |
| `crates/backend-zont` | Parameterized ZONT SMART 2.0 PRO / Widget v3 adapter with 10-minute hardware leases, two-tier 24s/90s restoration verification, flash memory guards, and `ReadOnlyTransport`. |
| `crates/backend-sim` | Zero-hardware 4-store virtual house + OpenTherm boiler + PZA + gas-burn proxy simulator. |
| `crates/ml-climate` | Production CLI & daemon binary (`daemon`, `restore-only`, `simulate`, `retrain`, `smoke`, `bench`) + loopback HTTP/1.1 server. |
| `web/` | Bilingual (`EN / RU`) live dashboard (`portal.html`) with live Online RL diagnostics, 24h schedule simulator (`schedule.html`, `replay.js`), and Node.js contract tests (`test-portal.js`). |
| `tools/` | Offline NumPy RL v2/v3 trainer (`train_policy.py`), 18-scenario stress evaluator (`evaluate_policy.py`), and automated secret/PII scanner (`check_no_leaks.py`). |
| `deploy/` | Parameterized `systemd` service, 2-minute backup restore timer, weekly shadow retrain timer, and Caddy reverse-proxy templates. |
| `docs/` | Complete static GitHub Pages documentation site (Diátaxis framework + 13 production field lessons). |

---

## Testing & Security Hygiene

Run the full local verification suite:

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
node web/test-portal.js
python tools/check_no_leaks.py
```

Before deploying to real hardware, read [SECURITY.md](SECURITY.md), keep `http.bind_host` on `127.0.0.1`, start in `--read-only` shadow mode, and review the [13 Real-World Heating & ZONT Field Lessons](docs/troubleshooting.html).

## License

[MIT](LICENSE)
