# Security Policy

## Scope and Threat Model

`ml-climate` controls physical hydronic heating hardware via a bounded software supervisor. Security in this project covers both **cybersecurity** (protecting credentials, preventing unauthorized web commands, validating untrusted external JSON) and **physical safety** (preventing overheating, freezing, flash wear, or loss of control when the server fails).

### Built-in Safeguards

1. **Loopback-only HTTP server**: The embedded web server binds strictly to `127.0.0.1` (never `0.0.0.0`). Expose it externally only behind an authenticating reverse proxy (such as Caddy with TLS and basic auth or a VPN like WireGuard/Tailscale).
2. **Strict request validation**: Every HTTP request is checked against exact `Host`, `Origin`, and `Sec-Fetch-Site` headers, a 512-byte POST body limit, an 8-second wall-clock connection deadline, mandatory `Connection: close`, and strict Content-Security-Policy (`frame-ancestors 'none'`).
3. **Fail-closed safety design**:
   - `#![forbid(unsafe_code)]` across every Rust crate.
   - Any missing, stale, `NaN`, non-numeric, or out-of-range sensor reading blocks active commands and yields immediately to the hardware thermostat's native schedule.
   - Active heating commands use short timed hardware leases (10 minutes) rather than permanent overrides. If the server crashes or loses network access, the controller restores its built-in schedule autonomously.
   - Domestic hot water (DHW) demand and manual thermostat changes always take precedence.
4. **Read-only shadow verification**: Running `ml-climate daemon --read-only` enforces an HTTP transport allowlist that blocks all write endpoints to the heating controller and prevents state-file mutation.
5. **Zero-leak hygiene**: Never commit `config.json`, API tokens, device IDs, GPS coordinates, or `points.sqlite` archives. Run `python tools/check_no_leaks.py` before pushing any commit.

## Reporting a Vulnerability or Safety Defect

Do **not** open a public GitHub issue for exploitable security vulnerabilities or physical boiler-safety bugs.

Instead, report privately via **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab). Include:

- Affected crate, file, and commit SHA.
- Exact reproduction steps or failing test case.
- Potential physical or security impact (for example: bypassed lease restoration, CSRF on `/api/automation`, or NaN bypassing a thermal limit).

We aim to acknowledge reports within 48 hours and publish a verified fix with regression tests before public disclosure.

## Operational Disclaimer

`ml-climate` is provided under the MIT License without warranty. Always keep your boiler's factory high-limit aquastat, pressure relief valve, freeze protection, and controller-native schedule active and tested. Test any new configuration in `--read-only` shadow mode before enabling live actuation.
