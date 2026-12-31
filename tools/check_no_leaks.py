#!/usr/bin/env python3
"""Strict zero-leak & PII scanner for the ml-climate repository.

Scans every tracked/unignored file in the repository for:
  - Private keys, ZONT tokens, Bearer tokens, and secret environment variables
  - Non-placeholder IPv4 addresses (only loopback and RFC 5737 documentation ranges allowed)
  - Non-placeholder ZONT device/circuit/sensor/adapter/mode IDs
  - Personal filesystem paths (Windows C:\\Users\\<name>, macOS /Users/<name>, Linux /home/<name>)
  - Real email addresses (only @example.com / @example.org / @example.net allowed)
  - Committed private/runtime archives (*.sqlite, *.npz, *.npy, config.json, native.json, etc.)

Exits non-zero if ANY violation is found. Optionally accepts --deny-file <path>
with additional local patterns (one regex per line) for private pre-push audits.
"""

from __future__ import annotations

import argparse
import ipaddress
import os
from pathlib import Path
import re
import sys

SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache"}

FORBIDDEN_FILENAMES = {
    "config.json",
    "native.json",
    "supervisor.json",
    "automation.json",
    "control-options.json",
    "schedule.json",
    "points.sqlite",
    "predictions.jsonl",
    "10min.csv",
    "history-10min.csv",
    ".env",
}

FORBIDDEN_SUFFIXES = {".sqlite", ".sqlite3", ".db", ".npz", ".npy", ".pem", ".key", ".p12", ".pfx"}

# Safe documentation/test placeholder IDs allowed in config.example.json, docs, and unit tests.
SAFE_PLACEHOLDER_IDS = (
    set(range(0, 100))
    | set(range(1000, 1100))
    | set(range(4000, 4050))
    | set(range(8000, 8110))
    | set(range(9000, 9100))
    | set(range(20000, 20120))
    | set(range(30000, 30100))
    | set(range(100000, 100020))
)

SAFE_PATH_USERS = {
    "you",
    "user",
    "username",
    "youruser",
    "ml-climate",
    "climate",
    "runner",
    "ubuntu",
    "debian",
    "admin",
    "example",
}

SAFE_EMAIL_DOMAINS = {"example.com", "example.org", "example.net", "users.noreply.github.com"}

SAFE_TOKEN_MARKERS = (
    "your_",
    "your-",
    "replace",
    "changeme",
    "placeholder",
    "example",
    "dummy",
    "test-token",
    "fake",
    "<token",
    "${",
    "{{",
)

# Regex patterns
RE_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
RE_IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
RE_WIN_USER_PATH = re.compile(r"(?i)[A-Z]:\\Users\\([A-Za-z0-9._-]+)")
RE_UNIX_USER_PATH = re.compile(r"(?<![A-Za-z0-9._-])/(?:Users|home)/([A-Za-z0-9._-]+)")
RE_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![A-Za-z0-9._%+-])")
RE_ZONT_PATH = re.compile(
    r"z3k_(?:heating_circuit|boiler_adapter|radio_sensor|temperature|mode)/(\d+)"
)
RE_ID_FIELD = re.compile(
    r'["\']?(?:device_id|air_circuit_id|boiler_circuit_id|dhw_circuit_id|water_circuit_id|adapter_id|bus_id|'
    r'room_sensor_id|radio_sensor_id|outside_sensor_id|boiler_room_sensor_id|normal_mode_id|'
    r'schedule_timetable_id|pza_curve_id|legacy_trim_mode_id|circuit_id)["\']?\s*[:=]\s*(?:Some\()?\s*(\d{3,8})\b'
)
RE_SECRET_ASSIGN = re.compile(
    r"(?i)(?:X-ZONT-Token|ZONT_TOKEN|Authorization\s*:\s*Bearer)\s*[:=]\s*['\"]?([A-Za-z0-9._\-/+]{12,})['\"]?"
)
RE_COORD_PAIR = re.compile(
    r'(?is)["\']?latitude["\']?\s*[:=]\s*(-?\d+(?:\.\d+)?)\s*[,;\s]+["\']?longitude["\']?\s*[:=]\s*(-?\d+(?:\.\d+)?)'
)

# Well-known public city/example coordinates allowed in config.example.json and docs.
SAFE_COORDS = {
    (0.0, 0.0),
    (51.5, -0.1),
    (51.5074, -0.1278),
    (52.52, 13.405),
    (48.8566, 2.3522),
    (40.7128, -74.006),
    (59.3293, 18.0686),
    (60.1699, 24.9384),
    (47.3769, 8.5417),
}


def is_safe_ipv4(ip_str: str) -> bool:
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ValueError:
        return True  # Not a valid IPv4 address (e.g., 256.x or version string)
    if addr.is_loopback or str(addr) == "0.0.0.0":
        return True
    # RFC 5737 documentation ranges: 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24
    for net in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24"):
        if addr in ipaddress.IPv4Network(net):
            return True
    return False


def is_version_context(line: str, match_start: int) -> bool:
    prefix = line[max(0, match_start - 16) : match_start].lower()
    return any(tok in prefix for tok in ("version", "v", "oid", "schema", "rfc"))


def is_safe_coord(lat: float, lon: float) -> bool:
    return any(abs(lat - slat) < 0.02 and abs(lon - slon) < 0.02 for slat, slon in SAFE_COORDS)


def scan_file(path: Path, rel: str, extra_patterns: list[re.Pattern[str]]) -> list[str]:
    findings: list[str] = []
    name_lower = path.name.lower()

    if name_lower in FORBIDDEN_FILENAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES:
        findings.append(f"{rel}: forbidden runtime/private artifact committed")
        return findings

    if "private" in path.parts:
        findings.append(f"{rel}: file inside forbidden private/ directory")
        return findings

    try:
        raw = path.read_bytes()
    except OSError as exc:
        findings.append(f"{rel}: unreadable ({exc})")
        return findings

    if b"\x00" in raw[:4096]:
        return findings  # Binary file

    text = raw.decode("utf-8", errors="replace")
    is_self = Path(rel).as_posix() == "tools/check_no_leaks.py"

    for lineno, line in enumerate(text.splitlines(), 1):
        if RE_PRIVATE_KEY.search(line) and not is_self:
            findings.append(f"{rel}:{lineno}: private key material detected")

        for m in RE_IPV4.finditer(line):
            ip_str = m.group(1)
            if not is_safe_ipv4(ip_str) and not is_version_context(line, m.start()):
                findings.append(f"{rel}:{lineno}: non-placeholder IPv4 address '{ip_str}'")

        for m in RE_WIN_USER_PATH.finditer(line):
            user = m.group(1)
            if user.lower() not in SAFE_PATH_USERS and not is_self:
                findings.append(f"{rel}:{lineno}: personal Windows path user '{user}'")

        for m in RE_UNIX_USER_PATH.finditer(line):
            user = m.group(1)
            if user.lower() not in SAFE_PATH_USERS and not is_self:
                findings.append(f"{rel}:{lineno}: personal Unix home path user '{user}'")

        for m in RE_EMAIL.finditer(line):
            email = m.group(1)
            domain = email.rsplit("@", 1)[-1].lower()
            if domain not in SAFE_EMAIL_DOMAINS:
                findings.append(f"{rel}:{lineno}: non-example email address '{email}'")

        for m in RE_ZONT_PATH.finditer(line):
            ident = int(m.group(1))
            if ident not in SAFE_PLACEHOLDER_IDS:
                findings.append(f"{rel}:{lineno}: non-placeholder ZONT path ID '{ident}'")

        for m in RE_ID_FIELD.finditer(line):
            ident = int(m.group(1))
            if ident not in SAFE_PLACEHOLDER_IDS:
                findings.append(f"{rel}:{lineno}: non-placeholder hardware/mode ID '{ident}'")

        for m in RE_SECRET_ASSIGN.finditer(line):
            token = m.group(1)
            low = token.lower()
            if not any(marker in low for marker in SAFE_TOKEN_MARKERS):
                findings.append(f"{rel}:{lineno}: possible live credential/token literal")

        for pat in extra_patterns:
            if pat.search(line) and not is_self:
                findings.append(f"{rel}:{lineno}: matched extra denylist pattern /{pat.pattern}/")

    # Multi-line latitude/longitude coordinate check
    for m in RE_COORD_PAIR.finditer(text):
        lat, lon = float(m.group(1)), float(m.group(2))
        if not is_safe_coord(lat, lon):
            lineno = text[: m.start()].count("\n") + 1
            findings.append(f"{rel}:{lineno}: non-placeholder GPS coordinates ({lat}, {lon})")

    return findings


def walk_repo(root: Path, extra_patterns: list[re.Pattern[str]]) -> tuple[int, list[str]]:
    scanned = 0
    findings: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()
            scanned += 1
            findings.extend(scan_file(full, rel, extra_patterns))
    return scanned, findings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit ml-climate repository for secrets, PII, and private artifacts.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root to scan (defaults to parent of tools/).",
    )
    parser.add_argument(
        "--deny-file",
        type=Path,
        default=None,
        help="Optional local file of extra regex patterns (one per line, # comments ignored).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    extra_patterns: list[re.Pattern[str]] = []
    if args.deny_file is not None:
        for raw_line in args.deny_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#"):
                extra_patterns.append(re.compile(line))

    scanned, findings = walk_repo(root, extra_patterns)
    if findings:
        print(f"FAIL: {len(findings)} potential leak(s) found across {scanned} files:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"OK: 0 leaks found across {scanned} files in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
