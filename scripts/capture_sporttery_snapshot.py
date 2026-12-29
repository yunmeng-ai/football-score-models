from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from wc90.competition_profiles import load_competition_profile
from wc90.sporttery import (
    SPORTTERY_SOURCE_URL,
    SportteryParseError,
    parse_sporttery_capture,
    write_sporttery_capture,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture auditable China Sport Lottery fixed-bonus pre-match data."
    )
    parser.add_argument("--profile", required=True, help="Existing isolated competition profile ID.")
    parser.add_argument("--league-id", required=True, help="Official Sporttery league ID.")
    parser.add_argument(
        "--aliases",
        required=True,
        help="JSON mapping from sporttery:<team-id> to the profile's stable team ID.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New output directory; it must not already exist.",
    )
    parser.add_argument(
        "--raw-input",
        help="Previously saved official JSON response for an offline, reproducible import.",
    )
    parser.add_argument(
        "--captured-at",
        help="Required UTC timestamp for --raw-input, in ISO-8601 format.",
    )
    args = parser.parse_args(argv)

    profile = load_competition_profile(args.profile)
    aliases = _read_aliases(Path(args.aliases))
    raw_payload, captured_at_utc = _load_or_download(args)
    try:
        payload = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SportteryParseError("Official Sporttery response must be UTF-8 JSON.") from error

    parsed = parse_sporttery_capture(
        payload,
        competition_id=profile.profile_id,
        league_id=args.league_id,
        team_aliases=aliases,
        captured_at_utc=captured_at_utc,
        source_url=SPORTTERY_SOURCE_URL,
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
    )
    paths = write_sporttery_capture(
        output_dir=args.output_dir,
        raw_payload=raw_payload,
        parsed=parsed,
        source_url=SPORTTERY_SOURCE_URL,
        captured_at_utc=captured_at_utc,
    )
    print(paths.manifest_json)
    return 0


def _load_or_download(args: argparse.Namespace) -> tuple[bytes, datetime]:
    if args.raw_input:
        if not args.captured_at:
            raise ValueError("--captured-at is required with --raw-input.")
        return Path(args.raw_input).read_bytes(), _parse_utc(args.captured_at, "--captured-at")
    if args.captured_at:
        raise ValueError("--captured-at is only allowed with --raw-input.")
    request = Request(SPORTTERY_SOURCE_URL, headers={"User-Agent": "wc90-research/0.1"})
    with urlopen(request, timeout=30) as response:  # nosec B310: fixed public source URL
        raw_payload = response.read()
    return raw_payload, datetime.now(timezone.utc)


def _read_aliases(path: Path) -> dict[str, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("--aliases must contain a JSON object.") from error
    if not isinstance(payload, dict):
        raise ValueError("--aliases must contain a JSON object.")
    return payload


def _parse_utc(value: str, label: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO-8601 timestamp with a UTC offset.") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} must be an ISO-8601 timestamp with a UTC offset.")
    return parsed.astimezone(timezone.utc)


if __name__ == "__main__":
    raise SystemExit(main())
