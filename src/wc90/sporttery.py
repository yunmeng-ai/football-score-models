from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from .odds_snapshots import OddsSnapshot, validate_odds_snapshots
from .schemas import MatchInput


SPORTTERY_PROVIDER = "china_sport_lottery_fixed_bonus"
SPORTTERY_SOURCE_URL = (
    "https://webapi.sporttery.cn/gateway/uniform/football/"
    "getMatchCalculatorV1.qry?channel=c&poolCode=had,hhad,crs,ttg,hafu"
)
_CHINA_TIMEZONE = ZoneInfo("Asia/Shanghai")
_SECONDARY_POOL_CODES = ("hhad", "crs", "ttg", "hafu")
_SNAPSHOT_COLUMNS = (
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


class SportteryParseError(ValueError):
    """Raised when an official Sporttery response cannot be retained safely."""


@dataclass(frozen=True)
class SportteryCaptureParseResult:
    competition_id: str
    league_id: str
    captured_at_utc: datetime
    raw_payload_sha256: str
    provider_last_update_at_utc: str | None
    snapshots: list[OddsSnapshot]
    secondary_markets: list[dict[str, Any]]
    skipped_matches: list[dict[str, Any]]


@dataclass(frozen=True)
class SportteryCapturePaths:
    output_dir: Path
    raw_payload_json: Path
    snapshots_csv: Path
    secondary_markets_json: Path
    manifest_json: Path


@dataclass(frozen=True)
class SportteryFixtureLink:
    """One official Sporttery match ID paired with one official fixture record."""

    match_id: int
    fixture_index: int
    fixture: MatchInput


@dataclass(frozen=True)
class SportteryFixtureLinkResult:
    links: list[SportteryFixtureLink]
    rejected: list[dict[str, Any]]


def parse_sporttery_capture(
    payload: object,
    *,
    competition_id: str,
    league_id: str | int,
    team_aliases: dict[str, str],
    captured_at_utc: datetime,
    source_url: str = SPORTTERY_SOURCE_URL,
    raw_payload_sha256: str,
) -> SportteryCaptureParseResult:
    """Parse one official response without guessing team names or post-kickoff data."""
    competition = _required_text(competition_id, "competition_id")
    target_league_id = _required_text(str(league_id), "league_id")
    captured_at = _as_utc(captured_at_utc, "captured_at_utc")
    _validate_source_url(source_url)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", raw_payload_sha256):
        raise SportteryParseError("raw_payload_sha256 must be a SHA-256 hex digest.")
    _validate_aliases(team_aliases)

    if not isinstance(payload, dict):
        raise SportteryParseError("Sporttery response must be a JSON object.")
    if payload.get("success") is not True:
        raise SportteryParseError("Sporttery response must report success=true.")
    if payload.get("errorCode") not in (None, "0", 0):
        raise SportteryParseError("Sporttery response has a non-zero errorCode.")
    value = payload.get("value")
    if not isinstance(value, dict):
        raise SportteryParseError("Sporttery response value must be an object.")
    match_date_groups = value.get("matchInfoList")
    if not isinstance(match_date_groups, list):
        raise SportteryParseError("Sporttery response value.matchInfoList must be a list.")

    snapshots: list[OddsSnapshot] = []
    secondary_markets: list[dict[str, Any]] = []
    skipped_matches: list[dict[str, Any]] = []
    for match in _matches_for_league(match_date_groups, target_league_id):
        match_id = _match_id(match)
        kickoff_utc = _parse_kickoff_utc(match)
        home = _team_record(match, "home")
        away = _team_record(match, "away")
        team_a_id = team_aliases.get(f"sporttery:{home['sporttery_team_id']}")
        team_b_id = team_aliases.get(f"sporttery:{away['sporttery_team_id']}")
        secondary_market = {
            "match_id": match_id,
            "league_id": target_league_id,
            "league_name": _optional_text(match.get("leagueAbbName")),
            "home_team": home,
            "away_team": away,
            "kickoff_utc": _utc_iso(kickoff_utc),
            "markets": {
                pool_code: _market_object(match.get(pool_code))
                for pool_code in _SECONDARY_POOL_CODES
            },
        }
        if team_a_id and team_b_id and team_a_id != team_b_id:
            # These IDs are copied only from an explicit alias map, never inferred from names.
            secondary_market["team_a_id"] = team_a_id
            secondary_market["team_b_id"] = team_b_id
        secondary_markets.append(secondary_market)

        odds = _complete_had_market(match.get("had"))
        if odds is None:
            skipped_matches.append({"match_id": match_id, "reason": "had_incomplete"})
            continue
        missing_aliases = [
            key
            for key in (home["sporttery_team_id"], away["sporttery_team_id"])
            if f"sporttery:{key}" not in team_aliases
        ]
        if missing_aliases:
            skipped_matches.append(
                {
                    "match_id": match_id,
                    "reason": "team_alias_missing",
                    "missing_aliases": [f"sporttery:{key}" for key in missing_aliases],
                }
            )
            continue
        assert team_a_id is not None and team_b_id is not None
        if team_a_id == team_b_id:
            skipped_matches.append({"match_id": match_id, "reason": "team_alias_collision"})
            continue
        if captured_at >= kickoff_utc:
            skipped_matches.append({"match_id": match_id, "reason": "snapshot_not_pre_kickoff"})
            continue
        snapshots.append(
            OddsSnapshot(
                competition_id=competition,
                team_a_id=team_a_id,
                team_b_id=team_b_id,
                kickoff_utc=kickoff_utc,
                captured_at_utc=captured_at,
                provider=SPORTTERY_PROVIDER,
                source_url=source_url,
                odds_a=odds[0],
                odds_draw=odds[1],
                odds_b=odds[2],
                raw_payload_sha256=raw_payload_sha256.lower(),
            )
        )

    if snapshots:
        validate_odds_snapshots(snapshots)
    return SportteryCaptureParseResult(
        competition_id=competition,
        league_id=target_league_id,
        captured_at_utc=captured_at,
        raw_payload_sha256=raw_payload_sha256.lower(),
        provider_last_update_at_utc=_parse_provider_last_update(value.get("lastUpdateTime")),
        snapshots=snapshots,
        secondary_markets=secondary_markets,
        skipped_matches=skipped_matches,
    )


def write_sporttery_capture(
    *,
    output_dir: str | Path,
    raw_payload: bytes,
    parsed: SportteryCaptureParseResult,
    source_url: str,
    captured_at_utc: datetime,
) -> SportteryCapturePaths:
    """Persist a raw response and derived files once; never replace prior evidence."""
    captured_at = _as_utc(captured_at_utc, "captured_at_utc")
    _validate_source_url(source_url)
    payload_sha256 = hashlib.sha256(raw_payload).hexdigest()
    if payload_sha256 != parsed.raw_payload_sha256:
        raise SportteryParseError("raw_payload does not match parsed raw_payload_sha256.")
    if captured_at != parsed.captured_at_utc:
        raise SportteryParseError("captured_at_utc does not match the parsed capture timestamp.")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    paths = SportteryCapturePaths(
        output_dir=root,
        raw_payload_json=root / "response.json",
        snapshots_csv=root / "had_1x2.csv",
        secondary_markets_json=root / "secondary_markets.json",
        manifest_json=root / "manifest.json",
    )
    paths.raw_payload_json.write_bytes(raw_payload)
    _write_snapshots_csv(paths.snapshots_csv, parsed.snapshots)
    secondary_payload = {
        "schema_version": 1,
        "record_type": "sporttery_secondary_fixed_bonus_markets",
        "provider": SPORTTERY_PROVIDER,
        "source_url": source_url,
        "captured_at_utc": _utc_iso(captured_at),
        "raw_payload_sha256": payload_sha256,
        "competition_id": parsed.competition_id,
        "league_id": parsed.league_id,
        "markets": parsed.secondary_markets,
    }
    _write_json_new(paths.secondary_markets_json, secondary_payload)
    manifest = {
        "schema_version": 1,
        "record_type": "sporttery_fixed_bonus_capture",
        "provider": SPORTTERY_PROVIDER,
        "source_url": source_url,
        "captured_at_utc": _utc_iso(captured_at),
        "provider_last_update_at_utc": parsed.provider_last_update_at_utc,
        "competition_id": parsed.competition_id,
        "league_id": parsed.league_id,
        "raw_payload": {
            "path": paths.raw_payload_json.name,
            "sha256": payload_sha256,
            "bytes": len(raw_payload),
        },
        "coverage": {
            "complete_had_1x2_count": len(parsed.snapshots),
            "secondary_market_match_count": len(parsed.secondary_markets),
            "skipped_match_count": len(parsed.skipped_matches),
            "skipped_matches": parsed.skipped_matches,
        },
        "artifacts": {
            "had_1x2_csv": {
                "path": paths.snapshots_csv.name,
                "sha256": _sha256_file(paths.snapshots_csv),
            },
            "secondary_markets_json": {
                "path": paths.secondary_markets_json.name,
                "sha256": _sha256_file(paths.secondary_markets_json),
            },
        },
    }
    _write_json_new(paths.manifest_json, manifest)
    return paths


def link_sporttery_capture_to_fixtures(
    parsed: SportteryCaptureParseResult,
    fixtures: list[MatchInput],
) -> SportteryFixtureLinkResult:
    """Link official Sporttery markets to fixtures with stable IDs and exact UTC kickoff.

    Source display names remain raw evidence only. The link is never inferred from
    names, which prevents accidental cross-team or cross-competition attachment.
    """
    fixture_indexes: dict[tuple[str, str, str, datetime], int] = {}
    for index, fixture in enumerate(fixtures):
        if fixture.competition_id != parsed.competition_id:
            raise SportteryParseError(
                "Fixture competition_id does not match the parsed Sporttery capture."
            )
        identity = _fixture_identity_from_input(fixture)
        if identity in fixture_indexes:
            raise SportteryParseError(
                "Fixture input contains duplicate stable identities; cannot link Sporttery markets."
            )
        fixture_indexes[identity] = index

    links: list[SportteryFixtureLink] = []
    rejected: list[dict[str, Any]] = []
    linked_fixture_indexes: set[int] = set()
    for market in parsed.secondary_markets:
        match_id = _match_id(market)
        team_a_id = market.get("team_a_id")
        team_b_id = market.get("team_b_id")
        if not isinstance(team_a_id, str) or not isinstance(team_b_id, str):
            rejected.append({"match_id": match_id, "reason": "team_alias_missing"})
            continue
        kickoff_utc = _parse_fixture_utc(market.get("kickoff_utc"), "Sporttery market kickoff_utc")
        identity = (parsed.competition_id, team_a_id, team_b_id, kickoff_utc)
        fixture_index = fixture_indexes.get(identity)
        if fixture_index is None:
            rejected.append({"match_id": match_id, "reason": "not_in_fixture_input"})
            continue
        if fixture_index in linked_fixture_indexes:
            raise SportteryParseError(
                "Multiple Sporttery match IDs resolve to the same official fixture identity."
            )
        linked_fixture_indexes.add(fixture_index)
        links.append(
            SportteryFixtureLink(
                match_id=match_id,
                fixture_index=fixture_index,
                fixture=fixtures[fixture_index],
            )
        )
    links.sort(key=lambda link: (_as_utc(link.fixture.kickoff_utc, "fixture kickoff_utc"), link.match_id))
    return SportteryFixtureLinkResult(links=links, rejected=rejected)


def _matches_for_league(groups: list[object], league_id: str) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, dict):
            raise SportteryParseError("Sporttery response matchInfoList contains an invalid group.")
        sub_matches = group.get("subMatchList")
        if not isinstance(sub_matches, list):
            raise SportteryParseError("Sporttery response subMatchList must be a list.")
        for match in sub_matches:
            if not isinstance(match, dict):
                raise SportteryParseError("Sporttery response contains an invalid match object.")
            if str(match.get("leagueId", "")).strip() == league_id:
                matches.append(match)
    return matches


def _match_id(match: dict[str, Any]) -> int:
    value = match.get("matchId", match.get("match_id"))
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise SportteryParseError("Sporttery matchId must be an integer.") from error
    if parsed <= 0:
        raise SportteryParseError("Sporttery matchId must be positive.")
    return parsed


def _fixture_identity_from_input(fixture: MatchInput) -> tuple[str, str, str, datetime]:
    if not fixture.team_a_id or not fixture.team_b_id or fixture.team_a_id == fixture.team_b_id:
        raise SportteryParseError("Fixture stable team IDs are required for Sporttery linkage.")
    return (
        fixture.competition_id,
        fixture.team_a_id,
        fixture.team_b_id,
        _as_utc(fixture.kickoff_utc, "fixture kickoff_utc"),
    )


def _parse_fixture_utc(value: object, label: str) -> datetime:
    if not isinstance(value, str):
        raise SportteryParseError(f"{label} must be an ISO-8601 timestamp with a UTC offset.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise SportteryParseError(f"{label} is invalid.") from error
    return _as_utc(parsed, label)


def _team_record(match: dict[str, Any], side: str) -> dict[str, str]:
    prefix = "home" if side == "home" else "away"
    team_id = _required_text(str(match.get(f"{prefix}TeamId", "")), f"{prefix}TeamId")
    team_name = _required_text(match.get(f"{prefix}TeamAllName"), f"{prefix}TeamAllName")
    return {"sporttery_team_id": team_id, "name": team_name}


def _parse_kickoff_utc(match: dict[str, Any]) -> datetime:
    match_date = _required_text(match.get("matchDate"), "matchDate")
    match_time = _required_text(match.get("matchTime"), "matchTime")
    try:
        local_time = datetime.strptime(f"{match_date} {match_time}", "%Y-%m-%d %H:%M:%S")
    except ValueError as error:
        raise SportteryParseError("Sporttery matchDate and matchTime are invalid.") from error
    return local_time.replace(tzinfo=_CHINA_TIMEZONE).astimezone(timezone.utc)


def _complete_had_market(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, dict):
        return None
    try:
        odds = tuple(float(value[key]) for key in ("h", "d", "a"))
    except (KeyError, TypeError, ValueError):
        return None
    if any(not math.isfinite(item) or item <= 1.0 for item in odds):
        return None
    return odds


def _market_object(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _parse_provider_last_update(value: object) -> str | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise SportteryParseError("Sporttery lastUpdateTime must be a text timestamp.")
    try:
        parsed = datetime.strptime(value.strip(), "%Y-%m-%d %H:%M:%S")
    except ValueError as error:
        raise SportteryParseError("Sporttery lastUpdateTime is invalid.") from error
    return _utc_iso(parsed.replace(tzinfo=_CHINA_TIMEZONE).astimezone(timezone.utc))


def _validate_aliases(team_aliases: dict[str, str]) -> None:
    if not isinstance(team_aliases, dict):
        raise SportteryParseError("team_aliases must be a JSON object.")
    for key, value in team_aliases.items():
        if not isinstance(key, str) or not re.fullmatch(r"sporttery:[0-9]+", key):
            raise SportteryParseError("Sporttery team alias keys must use sporttery:<numeric-id>.")
        if not isinstance(value, str) or not value.strip():
            raise SportteryParseError("Sporttery team alias values must be non-empty team IDs.")


def _validate_source_url(source_url: str) -> None:
    parsed = urlparse(source_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SportteryParseError("source_url must be an absolute HTTP(S) URL.")


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SportteryParseError(f"Sporttery {label} is required.")
    return value.strip()


def _optional_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _as_utc(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise SportteryParseError(f"{label} must include a UTC offset.")
    return value.astimezone(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return _as_utc(value, "timestamp").isoformat().replace("+00:00", "Z")


def _write_snapshots_csv(path: Path, snapshots: list[OddsSnapshot]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SNAPSHOT_COLUMNS)
        writer.writeheader()
        for snapshot in snapshots:
            writer.writerow(
                {
                    "competition_id": snapshot.competition_id,
                    "team_a_id": snapshot.team_a_id,
                    "team_b_id": snapshot.team_b_id,
                    "kickoff_utc": _utc_iso(snapshot.kickoff_utc),
                    "captured_at_utc": _utc_iso(snapshot.captured_at_utc),
                    "provider": snapshot.provider,
                    "source_url": snapshot.source_url,
                    "odds_a": format(snapshot.odds_a, ".15g"),
                    "odds_draw": format(snapshot.odds_draw, ".15g"),
                    "odds_b": format(snapshot.odds_b, ".15g"),
                    "raw_payload_sha256": snapshot.raw_payload_sha256,
                }
            )


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
