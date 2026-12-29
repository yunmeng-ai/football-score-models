from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from wc90.competition_profiles import load_competition_profile
from wc90.io import read_fixtures
from wc90.sporttery import (
    SPORTTERY_SOURCE_URL,
    SportteryParseError,
    link_sporttery_capture_to_fixtures,
    parse_sporttery_capture,
)
from wc90.sporttery_history import (
    SportteryHistoryParseError,
    derive_total_goal_market_features,
    parse_sporttery_match_history,
    sporttery_history_url,
    write_sporttery_match_history_capture,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Link official upcoming fixtures to Sporttery mids and freeze complete market history."
    )
    parser.add_argument("--profile", required=True)
    parser.add_argument("--league-id", required=True, help="Official Sporttery league ID.")
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--fixtures", required=True, help="Verified official upcoming fixture CSV.")
    parser.add_argument("--output-dir", required=True, help="New immutable batch directory.")
    parser.add_argument("--raw-input", help="Saved official match-calculator JSON for offline replay.")
    parser.add_argument("--captured-at", help="Required UTC timestamp with --raw-input.")
    parser.add_argument(
        "--history-input-dir",
        help="Saved <mid>.json files for offline replay; requires --raw-input.",
    )
    parser.add_argument("--retrieved-at", help="Required UTC timestamp with --history-input-dir.")
    args = parser.parse_args(argv)

    profile = load_competition_profile(args.profile)
    fixtures_path = Path(args.fixtures)
    fixtures = read_fixtures(fixtures_path)
    aliases = _read_aliases(Path(args.aliases))
    overview_raw, captured_at_utc, offline_history_dir, retrieved_at_utc = _load_overview(args)
    overview_payload = _decode_json(overview_raw, "official Sporttery match-calculator response")
    parsed_overview = parse_sporttery_capture(
        overview_payload,
        competition_id=profile.profile_id,
        league_id=args.league_id,
        team_aliases=aliases,
        captured_at_utc=captured_at_utc,
        source_url=SPORTTERY_SOURCE_URL,
        raw_payload_sha256=hashlib.sha256(overview_raw).hexdigest(),
    )
    link_result = link_sporttery_capture_to_fixtures(parsed_overview, fixtures)

    # Fetch and parse every linked history before creating files for this immutable batch.
    resolved_histories: list[tuple[Any, bytes, Any, datetime, dict[str, Any] | None]] = []
    for link in link_result.links:
        raw_history, retrieved_at = _load_history(
            match_id=link.match_id,
            offline_history_dir=offline_history_dir,
            offline_retrieved_at_utc=retrieved_at_utc,
        )
        history_payload = _decode_json(raw_history, f"official Sporttery history for {link.match_id}")
        parsed_history = parse_sporttery_match_history(
            history_payload,
            competition_id=profile.profile_id,
            league_id=args.league_id,
            match_id=link.match_id,
            team_aliases=aliases,
            kickoff_utc=link.fixture.kickoff_utc,
            retrieved_at_utc=retrieved_at,
            raw_payload_sha256=hashlib.sha256(raw_history).hexdigest(),
        )
        if parsed_history.fixture["team_a_id"] != link.fixture.team_a_id or parsed_history.fixture[
            "team_b_id"
        ] != link.fixture.team_b_id:
            raise SportteryHistoryParseError(
                "Sporttery history stable teams do not match the linked official fixture."
            )
        total_goal_features = (
            derive_total_goal_market_features(
                parsed_history.market_history["ttg"],
                as_of_utc=retrieved_at,
                kickoff_utc=link.fixture.kickoff_utc,
            )
            if parsed_history.market_history["ttg"]
            else None
        )
        resolved_histories.append(
            (link, raw_history, parsed_history, retrieved_at, total_goal_features)
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    overview_path = output_dir / "overview_response.json"
    overview_path.write_bytes(overview_raw)
    link_payload: list[dict[str, Any]] = []
    for link, raw_history, parsed_history, retrieved_at, total_goal_features in resolved_histories:
        capture_paths = write_sporttery_match_history_capture(
            output_dir=output_dir / "matches" / str(link.match_id),
            raw_payload=raw_history,
            parsed=parsed_history,
            source_url=sporttery_history_url(link.match_id),
            retrieved_at_utc=retrieved_at,
        )
        link_payload.append(
            {
                "match_id": link.match_id,
                "fixture_index": link.fixture_index,
                "fixture": parsed_history.fixture,
                "total_goal_features": total_goal_features,
                "capture_manifest_path": str(capture_paths.manifest_json.relative_to(output_dir)),
                "capture_manifest_sha256": _sha256_file(capture_paths.manifest_json),
            }
        )

    manifest = {
        "schema_version": 1,
        "record_type": "sporttery_upcoming_history_batch_capture",
        "competition_id": profile.profile_id,
        "league_id": str(args.league_id),
        "captured_at_utc": _utc_iso(captured_at_utc),
        "sources": {
            "fixtures_path": str(fixtures_path.resolve()),
            "fixtures_sha256": _sha256_file(fixtures_path),
            "overview_source_url": SPORTTERY_SOURCE_URL,
            "overview_response_path": overview_path.name,
            "overview_response_sha256": _sha256_file(overview_path),
        },
        "coverage": {
            "fixture_input_count": len(fixtures),
            "linked_fixture_count": len(link_payload),
            "unlinked_fixture_count": len(fixtures) - len(link_payload),
            "rejected_market_count": len(link_result.rejected),
            "rejected_markets": link_result.rejected,
        },
        "links": link_payload,
    }
    _write_json_new(output_dir / "manifest.json", manifest)
    print(output_dir / "manifest.json")
    return 0


def _load_overview(
    args: argparse.Namespace,
) -> tuple[bytes, datetime, Path | None, datetime | None]:
    if args.raw_input:
        if not args.captured_at or not args.history_input_dir or not args.retrieved_at:
            raise ValueError(
                "--raw-input requires --captured-at, --history-input-dir, and --retrieved-at."
            )
        history_dir = Path(args.history_input_dir)
        if not history_dir.is_dir():
            raise ValueError("--history-input-dir must be an existing directory.")
        return (
            Path(args.raw_input).read_bytes(),
            _parse_utc(args.captured_at, "--captured-at"),
            history_dir,
            _parse_utc(args.retrieved_at, "--retrieved-at"),
        )
    if args.captured_at or args.history_input_dir or args.retrieved_at:
        raise ValueError(
            "--captured-at, --history-input-dir, and --retrieved-at are only allowed with --raw-input."
        )
    return _download(SPORTTERY_SOURCE_URL), datetime.now(timezone.utc), None, None


def _load_history(
    *,
    match_id: int,
    offline_history_dir: Path | None,
    offline_retrieved_at_utc: datetime | None,
) -> tuple[bytes, datetime]:
    if offline_history_dir is not None:
        assert offline_retrieved_at_utc is not None
        path = offline_history_dir / f"{match_id}.json"
        if not path.is_file():
            raise ValueError(f"Offline history input is missing required match file: {path}")
        return path.read_bytes(), offline_retrieved_at_utc
    return _download(sporttery_history_url(match_id)), datetime.now(timezone.utc)


def _download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "wc90-research/0.1"})
    with urlopen(request, timeout=30) as response:  # nosec B310: fixed public Sporttery URLs
        return response.read()


def _decode_json(raw_payload: bytes, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SportteryParseError(f"{label} must be UTF-8 JSON.") from error
    if not isinstance(payload, dict):
        raise SportteryParseError(f"{label} must be a JSON object.")
    return payload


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


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
