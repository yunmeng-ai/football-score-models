from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from wc90.competition_profiles import load_competition_profile
from wc90.sporttery_history import (
    SportteryHistoryParseError,
    parse_sporttery_match_history,
    sporttery_history_url,
    write_sporttery_match_history_capture,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture immutable official China Sport Lottery per-match fixed-bonus history."
    )
    parser.add_argument("--profile", required=True, help="Existing isolated competition profile ID.")
    parser.add_argument("--league-id", required=True, help="Official Sporttery league ID.")
    parser.add_argument(
        "--aliases",
        required=True,
        help="JSON mapping from sporttery:<team-id> to the profile's stable team ID.",
    )
    parser.add_argument("--match-id", required=True, type=int, help="Sporttery `mid` from the detail URL.")
    parser.add_argument(
        "--kickoff-utc",
        required=True,
        help="Official kickoff in ISO-8601 UTC form; historical rows at or after it are rejected.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New output directory; it must not already exist.",
    )
    parser.add_argument(
        "--raw-input",
        help="Previously saved official response for an offline, reproducible import.",
    )
    parser.add_argument(
        "--retrieved-at",
        help="Required UTC retrieval timestamp for --raw-input, in ISO-8601 form.",
    )
    args = parser.parse_args(argv)

    profile = load_competition_profile(args.profile)
    aliases = _read_aliases(Path(args.aliases))
    raw_payload, retrieved_at_utc = _load_or_download(args)
    try:
        payload = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SportteryHistoryParseError("Official Sporttery history response must be UTF-8 JSON.") from error

    source_url = sporttery_history_url(args.match_id)
    parsed = parse_sporttery_match_history(
        payload,
        competition_id=profile.profile_id,
        league_id=args.league_id,
        match_id=args.match_id,
        team_aliases=aliases,
        kickoff_utc=_parse_utc(args.kickoff_utc, "--kickoff-utc"),
        retrieved_at_utc=retrieved_at_utc,
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
    )
    paths = write_sporttery_match_history_capture(
        output_dir=args.output_dir,
        raw_payload=raw_payload,
        parsed=parsed,
        source_url=source_url,
        retrieved_at_utc=retrieved_at_utc,
    )
    print(paths.manifest_json)
    return 0


def _load_or_download(args: argparse.Namespace) -> tuple[bytes, datetime]:
    if args.raw_input:
        if not args.retrieved_at:
            raise ValueError("--retrieved-at is required with --raw-input.")
        return Path(args.raw_input).read_bytes(), _parse_utc(args.retrieved_at, "--retrieved-at")
    if args.retrieved_at:
        raise ValueError("--retrieved-at is only allowed with --raw-input.")
    request = Request(
        sporttery_history_url(args.match_id),
        headers={"User-Agent": "wc90-research/0.1"},
    )
    with urlopen(request, timeout=30) as response:  # nosec B310: fixed public source URL
        return response.read(), datetime.now(timezone.utc)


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
