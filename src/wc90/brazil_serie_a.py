from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Mapping

from .schemas import TeamMatchRecord


BRAZIL_SERIE_A_COMPETITION_ID = "brazil_serie_a"


class BrazilSerieAImportError(ValueError):
    """Raised when an ESPN match payload cannot prove a valid ft90 result."""


def normalize_finished_event(
    event: Mapping[str, Any],
    detail: Mapping[str, Any],
    season: str,
    *,
    competition_id: str = BRAZIL_SERIE_A_COMPETITION_ID,
) -> TeamMatchRecord:
    """Build one validated 90-minute league record from ESPN payloads.

    The season scoreboard is authoritative for a completed fixture's identity and
    full-time score. The per-event summary is authoritative for the two regular
    periods. Both sources must agree before the record can enter the dataset.
    """

    event_id = _required_text(event.get("id"), "scoreboard event id")
    event_competition = _single_competition(event, "scoreboard event")
    if not _completed(event_competition):
        raise BrazilSerieAImportError(f"ESPN event {event_id} is not completed.")

    event_kickoff = _parse_utc_timestamp(
        _required_text(event_competition.get("date", event.get("date")), "scoreboard kickoff"),
        "scoreboard kickoff",
    )
    scoreboard_sides = _competitors(event_competition, "scoreboard")

    header = _mapping(detail.get("header"), "summary header")
    summary_event_id = _required_text(header.get("id"), "summary event id")
    if summary_event_id != event_id:
        raise BrazilSerieAImportError(
            f"ESPN summary event id {summary_event_id!r} does not match scoreboard {event_id!r}."
        )
    summary_competition = _single_competition(header, "summary header")
    summary_kickoff = _parse_utc_timestamp(
        _required_text(summary_competition.get("date"), "summary kickoff"),
        "summary kickoff",
    )
    if summary_kickoff != event_kickoff:
        raise BrazilSerieAImportError(
            f"ESPN event {event_id} kickoff differs between scoreboard and summary."
        )

    summary_sides = _competitors(summary_competition, "summary")
    for side in ("home", "away"):
        scoreboard_side = scoreboard_sides[side]
        summary_side = summary_sides[side]
        if summary_side["team_id"] != scoreboard_side["team_id"]:
            raise BrazilSerieAImportError(
                f"ESPN event {event_id} {side} team differs between scoreboard and summary."
            )
        if summary_side["score"] != scoreboard_side["score"]:
            raise BrazilSerieAImportError(
                f"ESPN event {event_id} {side} full-time score differs between scoreboard and summary."
            )

    home_periods = _two_regular_period_scores(summary_sides["home"], event_id, "home")
    away_periods = _two_regular_period_scores(summary_sides["away"], event_id, "away")
    if sum(home_periods) != scoreboard_sides["home"]["score"]:
        raise BrazilSerieAImportError(
            f"ESPN event {event_id} home period scores do not add up to full-time score."
        )
    if sum(away_periods) != scoreboard_sides["away"]["score"]:
        raise BrazilSerieAImportError(
            f"ESPN event {event_id} away period scores do not add up to full-time score."
        )

    home = scoreboard_sides["home"]
    away = scoreboard_sides["away"]
    return TeamMatchRecord(
        date=event_kickoff.date(),
        team_a=home["name"],
        team_b=away["name"],
        neutral=bool(event_competition.get("neutralSite", False)),
        stage="regular-season",
        ft_a=home["score"],
        ft_b=away["score"],
        ht_a=home_periods[0],
        ht_b=away_periods[0],
        competition_id=_competition_id(competition_id),
        season=_season(season),
        team_a_id=f"espn-{home['team_id']}",
        team_b_id=f"espn-{away['team_id']}",
        kickoff_utc=event_kickoff,
        result_scope="ft90",
    )


def record_to_csv_row(record: TeamMatchRecord) -> dict[str, str]:
    if record.kickoff_utc is None:
        raise BrazilSerieAImportError("Brazilian Serie A match record is missing kickoff_utc.")
    return {
        "date": record.date.isoformat(),
        "team_a": record.team_a,
        "team_b": record.team_b,
        "neutral": str(record.neutral).lower(),
        "stage": record.stage,
        "ft_a": str(record.ft_a),
        "ft_b": str(record.ft_b),
        "ht_a": str(record.ht_a),
        "ht_b": str(record.ht_b),
        "competition_id": record.competition_id,
        "season": record.season,
        "team_a_id": record.team_a_id,
        "team_b_id": record.team_b_id,
        "kickoff_utc": record.kickoff_utc.isoformat(),
        "result_scope": record.result_scope,
    }


def _completed(competition: Mapping[str, Any]) -> bool:
    status = _mapping(competition.get("status"), "scoreboard competition status")
    status_type = _mapping(status.get("type"), "scoreboard competition status type")
    return status_type.get("completed") is True


def _single_competition(payload: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    competitions = payload.get("competitions")
    if not isinstance(competitions, list) or len(competitions) != 1:
        raise BrazilSerieAImportError(f"{label} must contain exactly one competition.")
    return _mapping(competitions[0], f"{label} competition")


def _competitors(competition: Mapping[str, Any], label: str) -> dict[str, dict[str, Any]]:
    competitors = competition.get("competitors")
    if not isinstance(competitors, list) or len(competitors) != 2:
        raise BrazilSerieAImportError(f"{label} competition must contain exactly two competitors.")

    sides: dict[str, dict[str, Any]] = {}
    for raw_competitor in competitors:
        competitor = _mapping(raw_competitor, f"{label} competitor")
        side = _required_text(competitor.get("homeAway"), f"{label} competitor homeAway").casefold()
        if side not in {"home", "away"}:
            raise BrazilSerieAImportError(f"{label} competitor homeAway must be home or away.")
        if side in sides:
            raise BrazilSerieAImportError(f"{label} competition has duplicate {side} competitors.")
        team = _mapping(competitor.get("team"), f"{label} competitor team")
        name = team.get("displayName", team.get("name"))
        sides[side] = {
            "team_id": _required_text(team.get("id"), f"{label} team id"),
            "name": _required_text(name, f"{label} team name"),
            "score": _non_negative_int(competitor.get("score"), f"{label} competitor score"),
            "linescores": competitor.get("linescores"),
        }
    if set(sides) != {"home", "away"}:
        raise BrazilSerieAImportError(f"{label} competition must contain one home and one away team.")
    return sides


def _two_regular_period_scores(
    side: Mapping[str, Any], event_id: str, label: str
) -> tuple[int, int]:
    raw_linescores = side.get("linescores")
    if not isinstance(raw_linescores, list) or len(raw_linescores) != 2:
        raise BrazilSerieAImportError(
            f"ESPN event {event_id} {label} summary must contain exactly two regular period scores."
        )
    scores: list[int] = []
    for index, raw_score in enumerate(raw_linescores, start=1):
        line = _mapping(raw_score, f"{label} period {index}")
        value = line.get("displayValue", line.get("value"))
        scores.append(_non_negative_int(value, f"{label} period {index} score"))
    return scores[0], scores[1]


def _parse_utc_timestamp(value: str, field_name: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise BrazilSerieAImportError(f"{field_name} is not an ISO-8601 timestamp: {value!r}.") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise BrazilSerieAImportError(f"{field_name} must include a UTC offset.")
    return timestamp.astimezone(timezone.utc)


def _season(value: str) -> str:
    if isinstance(value, str):
        cross_year = re.fullmatch(r"(\d{4})-(\d{2})", value.strip())
        if cross_year is not None:
            year = int(cross_year.group(1))
            suffix = int(cross_year.group(2))
            if 1900 <= year <= 9999 and suffix == (year + 1) % 100:
                return value.strip()
    try:
        year = int(value)
    except (TypeError, ValueError) as exc:
        raise BrazilSerieAImportError(f"Brazilian Serie A season must be a four-digit year, got {value!r}.") from exc
    if not 1900 <= year <= 9999:
        raise BrazilSerieAImportError(f"Brazilian Serie A season is outside the supported range: {year}.")
    return f"{year}-{str(year + 1)[-2:]}"


def _competition_id(value: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise BrazilSerieAImportError("ESPN competition ID must be non-empty text.")
    return normalized


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise BrazilSerieAImportError(f"ESPN field {field_name!r} must be an object.")
    return value


def _required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BrazilSerieAImportError(f"ESPN field {field_name!r} must be non-empty text.")
    return value.strip()


def _non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise BrazilSerieAImportError(f"ESPN field {field_name!r} must be an integer.")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise BrazilSerieAImportError(f"ESPN field {field_name!r} must be an integer.") from exc
    if result < 0:
        raise BrazilSerieAImportError(f"ESPN field {field_name!r} cannot be negative.")
    return result
