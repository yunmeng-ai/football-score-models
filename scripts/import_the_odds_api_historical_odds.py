from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from wc90.competition_profiles import load_competition_profile
from wc90.odds_snapshots import odds_snapshot_as_dict
from wc90.the_odds_api import (
    build_historical_odds_request_url,
    build_historical_odds_source_url,
    parse_historical_h2h_snapshots,
)


RAW_SNAPSHOT_FIELDS = (
    "competition_id",
    "team_a_id",
    "team_b_id",
    "kickoff_utc",
    "captured_at_utc",
    "provider",
    "source_url",
    "odds_a",
    "odds_draw",
    "odds_b",
    "raw_payload_sha256",
)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Import one auditable The Odds API historical 1X2 snapshot."
    )
    parser.add_argument("--profile", required=True)
    parser.add_argument("--sport-key", required=True)
    parser.add_argument("--regions", required=True)
    parser.add_argument(
        "--snapshot-at",
        required=True,
        help="Requested historical snapshot timestamp with UTC offset.",
    )
    parser.add_argument(
        "--bookmaker",
        required=True,
        help="One The Odds API bookmaker key; output never mixes bookmakers.",
    )
    parser.add_argument(
        "--aliases",
        required=True,
        help="JSON object mapping exact provider team names to stable internal team IDs.",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--raw-input",
        help="Previously saved raw The Odds API JSON response for offline reproducibility.",
    )
    input_group.add_argument(
        "--api-key-env",
        help="Environment variable holding a paid The Odds API key; the key is never written.",
    )
    parser.add_argument(
        "--raw-output",
        help="Required with --api-key-env; exclusive JSON destination for the raw response.",
    )
    parser.add_argument("--snapshots-output", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--max-snapshot-lag-minutes",
        type=float,
        default=10.0,
        help="Reject an API snapshot this many minutes older than --snapshot-at (default: 10).",
    )
    args = parser.parse_args(argv)
    if args.max_snapshot_lag_minutes < 0:
        raise ValueError("--max-snapshot-lag-minutes must be non-negative.")
    if args.api_key_env and not args.raw_output:
        raise ValueError("--raw-output is required when downloading with --api-key-env.")

    profile = load_competition_profile(args.profile)
    aliases = _read_aliases(Path(args.aliases))
    source_url = build_historical_odds_source_url(
        sport_key=args.sport_key,
        regions=args.regions,
        requested_at_utc=args.snapshot_at,
    )
    raw_path: Path
    if args.raw_input:
        raw_path = Path(args.raw_input)
        raw_payload = raw_path.read_bytes()
        input_mode = "offline_raw_input"
    else:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise ValueError(f"Environment variable {args.api_key_env!r} is not set.")
        raw_path = Path(args.raw_output)
        if raw_path.exists():
            raise FileExistsError(f"Refusing to overwrite raw response: {raw_path}")
        request_url = build_historical_odds_request_url(source_url=source_url, api_key=api_key)
        raw_payload = _download_raw_response(request_url)
        _write_bytes_new(raw_path, raw_payload)
        input_mode = "api_download"

    try:
        payload = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Raw The Odds API response must be UTF-8 JSON.") from error
    raw_payload_sha256 = hashlib.sha256(raw_payload).hexdigest()
    parsed = parse_historical_h2h_snapshots(
        payload,
        competition_id=profile.profile_id,
        sport_key=args.sport_key,
        bookmaker_key=args.bookmaker,
        team_aliases=aliases,
        source_url=source_url,
        raw_payload_sha256=raw_payload_sha256,
    )
    if not parsed.snapshots:
        raise ValueError(
            "No complete mapped 1X2 snapshots were found; inspect skipped_events before attaching data."
        )
    _validate_snapshot_freshness(
        payload,
        requested_at=args.snapshot_at,
        max_lag_minutes=args.max_snapshot_lag_minutes,
    )

    snapshots_output = Path(args.snapshots_output)
    manifest_path = Path(args.manifest)
    if snapshots_output.exists():
        raise FileExistsError(f"Refusing to overwrite raw odds CSV: {snapshots_output}")
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite import manifest: {manifest_path}")
    _write_snapshot_csv_new(snapshots_output, [odds_snapshot_as_dict(snapshot) for snapshot in parsed.snapshots])
    manifest = {
        "schema_version": 1,
        "record_type": "the_odds_api_historical_import",
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "competition_id": profile.profile_id,
        "source": {
            "provider": "the_odds_api",
            "request_url": source_url,
            "sport_key": args.sport_key,
            "regions": args.regions,
            "bookmaker": args.bookmaker,
            "requested_at_utc": _utc_iso(_parse_aware_utc(args.snapshot_at, "--snapshot-at")),
            "raw_payload_path": str(raw_path.resolve()),
            "raw_payload_sha256": raw_payload_sha256,
            "input_mode": input_mode,
            "api_key_stored": False,
            "license_note": "Paid historical API; do not redistribute raw data as a standalone data product.",
        },
        "mapping": {
            "aliases_path": str(Path(args.aliases).resolve()),
            "aliases_sha256": _sha256_file(Path(args.aliases)),
            "alias_count": len(aliases),
        },
        "validation": {
            "max_snapshot_lag_minutes": args.max_snapshot_lag_minutes,
            "skipped_event_count": len(parsed.skipped_events),
            "skipped_events": parsed.skipped_events,
        },
        "output": {
            "raw_snapshot_csv_path": str(snapshots_output.resolve()),
            "raw_snapshot_csv_sha256": _sha256_file(snapshots_output),
            "snapshot_count": len(parsed.snapshots),
        },
    }
    _write_json_new(manifest_path, manifest)
    print(snapshots_output)
    print(manifest_path)
    return 0


def _read_aliases(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError("--aliases must be a non-empty JSON object.")
    aliases: dict[str, str] = {}
    for source_name, team_id in payload.items():
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("Each provider team name in --aliases must be a non-empty string.")
        if not isinstance(team_id, str) or not team_id.strip():
            raise ValueError("Each internal team ID in --aliases must be a non-empty string.")
        aliases[source_name.strip()] = team_id.strip()
    return aliases


def _download_raw_response(request_url: str) -> bytes:
    request = Request(
        request_url,
        headers={"User-Agent": "wc90/0.1 the-odds-api-historical-import"},
    )
    with urlopen(request, timeout=30) as response:
        return response.read()


def _validate_snapshot_freshness(
    payload: object,
    *,
    requested_at: str,
    max_lag_minutes: float,
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Raw response is not a JSON object.")
    actual = _parse_aware_utc(payload.get("timestamp"), "response timestamp")
    requested = _parse_aware_utc(requested_at, "--snapshot-at")
    lag_seconds = (requested - actual).total_seconds()
    if lag_seconds < 0:
        raise ValueError("Historical response timestamp cannot be later than --snapshot-at.")
    if lag_seconds > max_lag_minutes * 60:
        raise ValueError(
            "Historical response timestamp is older than --max-snapshot-lag-minutes allows."
        )


def _write_snapshot_csv_new(path: Path, rows: list[dict[str, str | float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_SNAPSHOT_FIELDS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _write_bytes_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _parse_aware_utc(value: object, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO-8601 timestamp with a UTC offset.")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO-8601 timestamp with a UTC offset.") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} must include a UTC offset.")
    return parsed.astimezone(timezone.utc)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
