from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable


QUALIFYING_TOURNAMENT_SLUG = "uefa-champions-league-qualification"
PROFILE_ID = "uefa_champions_league_qualifying"


def normalize_qualifying_events(
    events: Iterable[dict[str, Any]], season: str
) -> tuple[list[dict[str, str | int]], list[str]]:
    normalized_season = normalize_season(season)
    records: list[dict[str, str | int]] = []
    skipped: list[str] = []

    for event in events:
        event_id = str(event.get("id", "unknown"))
        if _nested_value(event, "tournament", "slug") != QUALIFYING_TOURNAMENT_SLUG:
            skipped.append(f"{event_id}:not_qualifying")
            continue
        if _nested_value(event, "status", "type") != "finished":
            skipped.append(f"{event_id}:not_finished")
            continue

        record = _normalize_event(event, normalized_season)
        if record is None:
            skipped.append(f"{event_id}:missing_score_fields")
            continue
        records.append(record)

    return records, skipped


def normalize_season(value: str) -> str:
    normalized = value.strip().replace("/", "-")
    if len(normalized) == 5 and normalized[2] == "-":
        return f"20{normalized[:2]}-{normalized[3:]}"
    if len(normalized) == 7 and normalized[4] == "-":
        return normalized
    raise ValueError(f"Unsupported season format: {value!r}")


def _normalize_event(
    event: dict[str, Any], season: str
) -> dict[str, str | int] | None:
    home_team = event.get("homeTeam")
    away_team = event.get("awayTeam")
    home_score = event.get("homeScore")
    away_score = event.get("awayScore")
    timestamp = event.get("startTimestamp")
    if not all(
        isinstance(value, dict) for value in (home_team, away_team, home_score, away_score)
    ):
        return None
    if not isinstance(timestamp, int):
        return None

    values = (
        home_team.get("id"),
        away_team.get("id"),
        home_team.get("name"),
        away_team.get("name"),
        home_score.get("normaltime"),
        away_score.get("normaltime"),
        home_score.get("period1"),
        away_score.get("period1"),
    )
    if any(value is None for value in values):
        return None
    if not all(isinstance(value, int) for value in values[:2] + values[4:]):
        return None
    if not all(isinstance(value, str) and value.strip() for value in values[2:4]):
        return None

    kickoff_utc = datetime.fromtimestamp(timestamp, timezone.utc)
    stage = _nested_value(event, "roundInfo", "slug") or "qualification"
    return {
        "date": kickoff_utc.date().isoformat(),
        "team_a": home_team["name"].strip(),
        "team_b": away_team["name"].strip(),
        "neutral": str(bool(event.get("isNeutralGround", False))).lower(),
        "stage": str(stage),
        "ft_a": home_score["normaltime"],
        "ft_b": away_score["normaltime"],
        "ht_a": home_score["period1"],
        "ht_b": away_score["period1"],
        "competition_id": PROFILE_ID,
        "season": season,
        "team_a_id": f"sofascore-{home_team['id']}",
        "team_b_id": f"sofascore-{away_team['id']}",
        "kickoff_utc": kickoff_utc.isoformat().replace("+00:00", "Z"),
        "result_scope": "ft90",
        "source_event_id": str(event.get("id", "")),
    }


def _nested_value(payload: dict[str, Any], *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current
