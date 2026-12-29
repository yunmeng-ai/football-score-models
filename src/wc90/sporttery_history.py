from __future__ import annotations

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


SPORTTERY_HISTORY_CLIENT_CODE = "3001"
SPORTTERY_HISTORY_PROVIDER = "china_sport_lottery_fixed_bonus_history"
SPORTTERY_HISTORY_URL_TEMPLATE = (
    "https://webapi.sporttery.cn/gateway/uniform/football/"
    "getFixedBonusV1.qry?clientCode={client_code}&matchId={match_id}"
)
_CHINA_TIMEZONE = ZoneInfo("Asia/Shanghai")
_THREE_WAY_KEYS = {"had": ("h", "d", "a"), "hhad": ("h", "d", "a")}


class SportteryHistoryParseError(ValueError):
    """Raised when official per-match fixed-bonus history is not safe to retain."""


@dataclass(frozen=True)
class SportteryMatchHistoryParseResult:
    competition_id: str
    league_id: str
    match_id: int
    fixture: dict[str, str]
    kickoff_utc: datetime
    retrieved_at_utc: datetime
    raw_payload_sha256: str
    market_history: dict[str, list[dict[str, Any]]]


@dataclass(frozen=True)
class SportteryMatchHistoryPaths:
    output_dir: Path
    raw_payload_json: Path
    market_history_json: Path
    manifest_json: Path


def sporttery_history_url(match_id: int) -> str:
    """Return the official URL used by the public fixed-bonus detail page."""
    parsed_match_id = _positive_int(match_id, "match_id")
    return SPORTTERY_HISTORY_URL_TEMPLATE.format(
        client_code=SPORTTERY_HISTORY_CLIENT_CODE,
        match_id=parsed_match_id,
    )


def parse_sporttery_match_history(
    payload: object,
    *,
    competition_id: str,
    league_id: str | int,
    match_id: int,
    team_aliases: dict[str, str],
    kickoff_utc: datetime,
    retrieved_at_utc: datetime,
    raw_payload_sha256: str,
) -> SportteryMatchHistoryParseResult:
    """Normalize one official `oddsHistory` response without name-based matching.

    Each history row carries its own official publication timestamp. Rows at or after
    kickoff are rejected, so later model code can select only information available
    at its prediction cutoff.
    """
    target_competition = _required_text(competition_id, "competition_id")
    target_league_id = _required_text(str(league_id), "league_id")
    target_match_id = _positive_int(match_id, "match_id")
    kickoff = _as_utc(kickoff_utc, "kickoff_utc")
    retrieved_at = _as_utc(retrieved_at_utc, "retrieved_at_utc")
    _validate_aliases(team_aliases)
    _validate_sha256(raw_payload_sha256)
    if not isinstance(payload, dict):
        raise SportteryHistoryParseError("Sporttery history response must be a JSON object.")
    if payload.get("success") is not True or payload.get("errorCode") not in (None, 0, "0"):
        raise SportteryHistoryParseError("Sporttery history response must report success with errorCode=0.")
    value = payload.get("value")
    if not isinstance(value, dict):
        raise SportteryHistoryParseError("Sporttery history response value must be an object.")
    history = value.get("oddsHistory")
    if not isinstance(history, dict):
        raise SportteryHistoryParseError("Sporttery history response oddsHistory must be an object.")
    if _positive_int(history.get("matchId"), "oddsHistory matchId") != target_match_id:
        raise SportteryHistoryParseError("Sporttery history matchId does not match the requested match_id.")
    if _required_text(str(history.get("leagueId", "")), "oddsHistory leagueId") != target_league_id:
        raise SportteryHistoryParseError("Sporttery history leagueId does not match the requested league_id.")

    home_sporttery_id = _required_text(str(history.get("homeTeamId", "")), "oddsHistory homeTeamId")
    away_sporttery_id = _required_text(str(history.get("awayTeamId", "")), "oddsHistory awayTeamId")
    home_alias_key = f"sporttery:{home_sporttery_id}"
    away_alias_key = f"sporttery:{away_sporttery_id}"
    missing_aliases = [key for key in (home_alias_key, away_alias_key) if key not in team_aliases]
    if missing_aliases:
        raise SportteryHistoryParseError(
            f"Sporttery history requires explicit team aliases: {', '.join(missing_aliases)}."
        )
    team_a_id = team_aliases[home_alias_key]
    team_b_id = team_aliases[away_alias_key]
    if team_a_id == team_b_id:
        raise SportteryHistoryParseError("Sporttery history team aliases must not resolve to the same team.")

    fixture = {
        "competition_id": target_competition,
        "team_a_id": team_a_id,
        "team_b_id": team_b_id,
        "kickoff_utc": _utc_iso(kickoff),
    }
    market_history = {
        "had": _parse_three_way_history(history.get("hadList"), "had", kickoff),
        "hhad": _parse_three_way_history(history.get("hhadList"), "hhad", kickoff),
        "ttg": _parse_total_goals_history(history.get("ttgList"), kickoff),
        "crs": _parse_generic_market_history(history.get("crsList"), "crs", kickoff),
        "hafu": _parse_generic_market_history(history.get("hafuList"), "hafu", kickoff),
    }
    return SportteryMatchHistoryParseResult(
        competition_id=target_competition,
        league_id=target_league_id,
        match_id=target_match_id,
        fixture=fixture,
        kickoff_utc=kickoff,
        retrieved_at_utc=retrieved_at,
        raw_payload_sha256=raw_payload_sha256.lower(),
        market_history=market_history,
    )


def write_sporttery_match_history_capture(
    *,
    output_dir: str | Path,
    raw_payload: bytes,
    parsed: SportteryMatchHistoryParseResult,
    source_url: str,
    retrieved_at_utc: datetime,
) -> SportteryMatchHistoryPaths:
    """Write one immutable raw response and normalized per-market publication history."""
    _validate_source_url(source_url)
    retrieved_at = _as_utc(retrieved_at_utc, "retrieved_at_utc")
    if retrieved_at != parsed.retrieved_at_utc:
        raise SportteryHistoryParseError("retrieved_at_utc does not match the parsed history.")
    raw_sha256 = hashlib.sha256(raw_payload).hexdigest()
    if raw_sha256 != parsed.raw_payload_sha256:
        raise SportteryHistoryParseError("raw_payload does not match parsed raw_payload_sha256.")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    paths = SportteryMatchHistoryPaths(
        output_dir=root,
        raw_payload_json=root / "response.json",
        market_history_json=root / "market_history.json",
        manifest_json=root / "manifest.json",
    )
    paths.raw_payload_json.write_bytes(raw_payload)
    normalized = {
        "schema_version": 1,
        "record_type": "sporttery_match_market_history",
        "provider": SPORTTERY_HISTORY_PROVIDER,
        "source_url": source_url,
        "retrieved_at_utc": _utc_iso(retrieved_at),
        "competition_id": parsed.competition_id,
        "league_id": parsed.league_id,
        "match_id": parsed.match_id,
        "fixture": parsed.fixture,
        "raw_payload_sha256": raw_sha256,
        "markets": parsed.market_history,
    }
    _write_json_new(paths.market_history_json, normalized)
    manifest = {
        "schema_version": 1,
        "record_type": "sporttery_match_market_history_capture",
        "provider": SPORTTERY_HISTORY_PROVIDER,
        "source_url": source_url,
        "retrieved_at_utc": _utc_iso(retrieved_at),
        "competition_id": parsed.competition_id,
        "league_id": parsed.league_id,
        "match_id": parsed.match_id,
        "fixture": parsed.fixture,
        "raw_payload": {
            "path": paths.raw_payload_json.name,
            "sha256": raw_sha256,
            "bytes": len(raw_payload),
        },
        "markets": {
            "path": paths.market_history_json.name,
            "sha256": _sha256_file(paths.market_history_json),
            "history_count_by_market": {
                market: len(records) for market, records in parsed.market_history.items()
            },
        },
    }
    _write_json_new(paths.manifest_json, manifest)
    return paths


def derive_total_goal_market_features(
    total_goal_history: list[dict[str, Any]],
    *,
    as_of_utc: datetime,
    kickoff_utc: datetime,
) -> dict[str, Any]:
    """Derive pre-kickoff total-goal candidate features from one official TTG timeline.

    China Sport Lottery's total-goal market has `0` through `6` and `7+` fixed-bonus
    categories. Inverse-bonus normalization is therefore a market proxy, not a true
    calibrated probability; treating `7+` as 7 deliberately makes the goal mean a
    lower bound.
    """
    as_of = _as_utc(as_of_utc, "as_of_utc")
    kickoff = _as_utc(kickoff_utc, "kickoff_utc")
    if as_of >= kickoff:
        raise SportteryHistoryParseError("as_of_utc must be earlier than kickoff_utc.")
    if not isinstance(total_goal_history, list):
        raise SportteryHistoryParseError("total_goal_history must be a list.")

    eligible: list[tuple[datetime, dict[str, Any]]] = []
    for row_number, record in enumerate(total_goal_history, start=1):
        if not isinstance(record, dict):
            raise SportteryHistoryParseError(f"total_goal_history row {row_number} must be an object.")
        published_at = _parse_history_timestamp(
            record.get("published_at_utc"),
            f"total_goal_history row {row_number} published_at_utc",
        )
        if published_at >= kickoff:
            raise SportteryHistoryParseError(
                f"total_goal_history row {row_number} is not earlier than kickoff_utc."
            )
        if published_at <= as_of:
            eligible.append((published_at, record))
    if not eligible:
        raise SportteryHistoryParseError("No total-goal market entry is available at or before as_of_utc.")

    selected_published_at, selected = max(eligible, key=lambda item: item[0])
    odds_payload = selected.get("odds")
    if not isinstance(odds_payload, dict):
        raise SportteryHistoryParseError("Selected total-goal market entry must contain an odds object.")
    categories = ("0", "1", "2", "3", "4", "5", "6", "7+")
    odds = {
        category: _decimal_odds(
            odds_payload.get(category),
            "total_goal_history",
            0,
            category,
        )
        for category in categories
    }
    inverse = {category: 1.0 / value for category, value in odds.items()}
    overround = sum(inverse.values())
    probabilities = {category: value / overround for category, value in inverse.items()}
    expected_goals_lower_bound = sum(
        (7 if category == "7+" else int(category)) * probability
        for category, probability in probabilities.items()
    )
    return {
        "selected_published_at_utc": _utc_iso(selected_published_at),
        "selection_as_of_utc": _utc_iso(as_of),
        "method": "normalized_inverse_fixed_bonus_0_to_6_and_7_plus",
        "category_probabilities": probabilities,
        "overround": overround,
        "p_3_plus_proxy": sum(
            probabilities[category] for category in ("3", "4", "5", "6", "7+")
        ),
        "p_4_plus_proxy": sum(probabilities[category] for category in ("4", "5", "6", "7+")),
        "expected_goals_lower_bound": expected_goals_lower_bound,
    }


def _parse_three_way_history(
    value: object,
    market: str,
    kickoff_utc: datetime,
) -> list[dict[str, Any]]:
    records = _market_list(value, f"{market}List")
    entries: list[dict[str, Any]] = []
    for row_number, record in enumerate(records, start=1):
        published_at = _published_at_utc(record, market, row_number, kickoff_utc)
        keys = _THREE_WAY_KEYS[market]
        odds = {
            "team_a": _decimal_odds(record.get(keys[0]), market, row_number, keys[0]),
            "draw": _decimal_odds(record.get(keys[1]), market, row_number, keys[1]),
            "team_b": _decimal_odds(record.get(keys[2]), market, row_number, keys[2]),
        }
        entry: dict[str, Any] = {"published_at_utc": _utc_iso(published_at), "odds": odds}
        if market == "hhad":
            entry["goal_line"] = _required_text(record.get("goalLine"), f"{market} row {row_number} goalLine")
        entries.append(entry)
    return _sort_and_reject_duplicate_timestamps(entries, market)


def _parse_total_goals_history(value: object, kickoff_utc: datetime) -> list[dict[str, Any]]:
    records = _market_list(value, "ttgList")
    entries: list[dict[str, Any]] = []
    for row_number, record in enumerate(records, start=1):
        published_at = _published_at_utc(record, "ttg", row_number, kickoff_utc)
        odds = {
            ("7+" if goal == 7 else str(goal)): _decimal_odds(
                record.get(f"s{goal}"), "ttg", row_number, f"s{goal}"
            )
            for goal in range(8)
        }
        entries.append({"published_at_utc": _utc_iso(published_at), "odds": odds})
    return _sort_and_reject_duplicate_timestamps(entries, "ttg")


def _parse_generic_market_history(
    value: object,
    market: str,
    kickoff_utc: datetime,
) -> list[dict[str, Any]]:
    records = _market_list(value, f"{market}List")
    entries: list[dict[str, Any]] = []
    for row_number, record in enumerate(records, start=1):
        published_at = _published_at_utc(record, market, row_number, kickoff_utc)
        odds = {
            key: parsed
            for key, raw_value in record.items()
            if _is_generic_odds_key(key)
            if (parsed := _optional_decimal_odds(raw_value)) is not None
        }
        if not odds:
            raise SportteryHistoryParseError(f"{market} row {row_number} has no valid odds.")
        entries.append({"published_at_utc": _utc_iso(published_at), "odds": odds})
    return _sort_and_reject_duplicate_timestamps(entries, market)


def _market_list(value: object, label: str) -> list[dict[str, Any]]:
    if value in (None, ""):
        return []
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise SportteryHistoryParseError(f"Sporttery history {label} must be a list of objects.")
    return value


def _published_at_utc(
    record: dict[str, Any],
    market: str,
    row_number: int,
    kickoff_utc: datetime,
) -> datetime:
    update_date = _required_text(record.get("updateDate"), f"{market} row {row_number} updateDate")
    update_time = _required_text(record.get("updateTime"), f"{market} row {row_number} updateTime")
    try:
        published_at = datetime.strptime(f"{update_date} {update_time}", "%Y-%m-%d %H:%M:%S")
    except ValueError as error:
        raise SportteryHistoryParseError(
            f"{market} row {row_number} publication timestamp is invalid."
        ) from error
    utc_value = published_at.replace(tzinfo=_CHINA_TIMEZONE).astimezone(timezone.utc)
    if utc_value >= kickoff_utc:
        raise SportteryHistoryParseError(
            f"{market} row {row_number} publication time must be earlier than kickoff."
        )
    return utc_value


def _sort_and_reject_duplicate_timestamps(
    entries: list[dict[str, Any]], market: str
) -> list[dict[str, Any]]:
    ordered = sorted(entries, key=lambda entry: str(entry["published_at_utc"]))
    timestamps = [str(entry["published_at_utc"]) for entry in ordered]
    if len(timestamps) != len(set(timestamps)):
        raise SportteryHistoryParseError(
            f"Sporttery history {market} contains duplicate publication timestamps."
        )
    return ordered


def _parse_history_timestamp(value: object, label: str) -> datetime:
    if not isinstance(value, str):
        raise SportteryHistoryParseError(f"{label} must be an ISO-8601 timestamp with a UTC offset.")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise SportteryHistoryParseError(
            f"{label} must be an ISO-8601 timestamp with a UTC offset."
        ) from error
    return _as_utc(parsed, label)


def _is_generic_odds_key(key: object) -> bool:
    if not isinstance(key, str):
        return False
    if key.endswith("f") or key in {"goalLine", "updateDate", "updateTime"}:
        return False
    return bool(re.fullmatch(r"s(?:[0-5][0-5])s(?:[0-5][0-5])|-[1]s[adh]|[adh]{2}", key))


def _decimal_odds(value: object, market: str, row_number: int, key: str) -> float:
    parsed = _optional_decimal_odds(value)
    if parsed is None:
        raise SportteryHistoryParseError(f"{market} row {row_number} {key} must be finite decimal odds above 1.")
    return parsed


def _optional_decimal_odds(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 1.0 else None


def _validate_aliases(team_aliases: dict[str, str]) -> None:
    if not isinstance(team_aliases, dict):
        raise SportteryHistoryParseError("team_aliases must be a JSON object.")
    for key, value in team_aliases.items():
        if not isinstance(key, str) or not re.fullmatch(r"sporttery:[0-9]+", key):
            raise SportteryHistoryParseError("Sporttery alias keys must use sporttery:<numeric-id>.")
        if not isinstance(value, str) or not value.strip():
            raise SportteryHistoryParseError("Sporttery alias values must be non-empty stable team IDs.")


def _validate_sha256(value: str) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise SportteryHistoryParseError("raw_payload_sha256 must be a SHA-256 hex digest.")


def _validate_source_url(source_url: str) -> None:
    parsed = urlparse(source_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SportteryHistoryParseError("source_url must be an absolute HTTP(S) URL.")


def _positive_int(value: object, label: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise SportteryHistoryParseError(f"{label} must be a positive integer.") from error
    if parsed <= 0:
        raise SportteryHistoryParseError(f"{label} must be a positive integer.")
    return parsed


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SportteryHistoryParseError(f"{label} is required.")
    return value.strip()


def _as_utc(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise SportteryHistoryParseError(f"{label} must include a UTC offset.")
    return value.astimezone(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return _as_utc(value, "timestamp").isoformat().replace("+00:00", "Z")


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
