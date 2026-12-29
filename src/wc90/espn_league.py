from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from .schemas import TeamMatchRecord


@dataclass(frozen=True)
class ESPNLeague:
    profile_id: str
    display_name: str
    sport_slug: str


TOP_FIVE_LEAGUES: dict[str, ESPNLeague] = {
    "english_premier_league": ESPNLeague(
        profile_id="english_premier_league",
        display_name="English Premier League",
        sport_slug="eng.1",
    ),
    "spanish_la_liga": ESPNLeague(
        profile_id="spanish_la_liga",
        display_name="Spanish La Liga",
        sport_slug="esp.1",
    ),
    "italian_serie_a": ESPNLeague(
        profile_id="italian_serie_a",
        display_name="Italian Serie A",
        sport_slug="ita.1",
    ),
    "german_bundesliga": ESPNLeague(
        profile_id="german_bundesliga",
        display_name="German Bundesliga",
        sport_slug="ger.1",
    ),
    "french_ligue_1": ESPNLeague(
        profile_id="french_ligue_1",
        display_name="French Ligue 1",
        sport_slug="fra.1",
    ),
}


class ESPNLeagueImportError(ValueError):
    """Raised when ESPN cannot prove one regular 90-minute league result."""


def get_top_five_league(profile_id: str) -> ESPNLeague:
    try:
        return TOP_FIVE_LEAGUES[profile_id]
    except KeyError as exc:
        raise ESPNLeagueImportError(f"Unsupported ESPN top-five profile: {profile_id!r}.") from exc


def normalize_finished_event(
    event: Mapping[str, Any], detail: Mapping[str, Any], league: ESPNLeague
) -> TeamMatchRecord:
    """Return a validated ft90 record using scoreboard identity and summary periods.

    The league scoreboard confirms the completed fixture and final score. The
    event summary must identify the same fixture and provide exactly two regular
    periods whose scores add to that final score. The summary season year defines
    the European season's starting year.
    """

    event_id = _required_text(event.get("id"), "scoreboard event id")
    event_competition = _single_competition(event, "scoreboard event")
    if not _completed(event_competition):
        raise ESPNLeagueImportError(f"ESPN event {event_id} is not completed.")
    kickoff_utc = _parse_utc_timestamp(
        _required_text(event_competition.get("date", event.get("date")), "scoreboard kickoff"),
        "scoreboard kickoff",
    )
    scoreboard_sides = _competitors(event_competition, "scoreboard")

    header = _mapping(detail.get("header"), "summary header")
    summary_event_id = _required_text(header.get("id"), "summary event id")
    if summary_event_id != event_id:
        raise ESPNLeagueImportError(
            f"ESPN summary event id {summary_event_id!r} does not match scoreboard {event_id!r}."
        )
    summary_competition = _single_competition(header, "summary header")
    summary_kickoff = _parse_utc_timestamp(
        _required_text(summary_competition.get("date"), "summary kickoff"),
        "summary kickoff",
    )
    if summary_kickoff != kickoff_utc:
        raise ESPNLeagueImportError(
            f"ESPN event {event_id} kickoff differs between scoreboard and summary."
        )
    summary_sides = _competitors(summary_competition, "summary")

    for side in ("home", "away"):
        scoreboard_side = scoreboard_sides[side]
        summary_side = summary_sides[side]
        if summary_side["team_id"] != scoreboard_side["team_id"]:
            raise ESPNLeagueImportError(
                f"ESPN event {event_id} {side} team differs between scoreboard and summary."
            )
        if summary_side["score"] != scoreboard_side["score"]:
            raise ESPNLeagueImportError(
                f"ESPN event {event_id} {side} full-time score differs between scoreboard and summary."
            )

    home_periods = _two_regular_period_scores(summary_sides["home"], event_id, "home")
    away_periods = _two_regular_period_scores(summary_sides["away"], event_id, "away")
    if sum(home_periods) != scoreboard_sides["home"]["score"]:
        raise ESPNLeagueImportError(
            f"ESPN event {event_id} home period scores do not add up to full-time score."
        )
    if sum(away_periods) != scoreboard_sides["away"]["score"]:
        raise ESPNLeagueImportError(
            f"ESPN event {event_id} away period scores do not add up to full-time score."
        )

    home = scoreboard_sides["home"]
    away = scoreboard_sides["away"]
    return TeamMatchRecord(
        date=kickoff_utc.date(),
        team_a=home["name"],
        team_b=away["name"],
        neutral=bool(event_competition.get("neutralSite", False)),
        stage="regular-season",
        ft_a=home["score"],
        ft_b=away["score"],
        ht_a=home_periods[0],
        ht_b=away_periods[0],
        competition_id=league.profile_id,
        season=_summary_season(header),
        team_a_id=f"espn-{home['team_id']}",
        team_b_id=f"espn-{away['team_id']}",
        kickoff_utc=kickoff_utc,
        result_scope="ft90",
    )


def record_to_csv_row(record: TeamMatchRecord) -> dict[str, str]:
    if record.kickoff_utc is None:
        raise ESPNLeagueImportError("ESPN league match record is missing kickoff_utc.")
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


def _summary_season(header: Mapping[str, Any]) -> str:
    season = _mapping(header.get("season"), "summary season")
    year = _non_negative_int(season.get("year"), "summary season year")
    if not 1900 <= year <= 9999:
        raise ESPNLeagueImportError(f"ESPN summary season year is outside the supported range: {year}.")
    return f"{year}-{str(year + 1)[-2:]}"


def _completed(competition: Mapping[str, Any]) -> bool:
    status = _mapping(competition.get("status"), "scoreboard competition status")
    status_type = _mapping(status.get("type"), "scoreboard competition status type")
    return status_type.get("completed") is True


def _single_competition(payload: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    competitions = payload.get("competitions")
    if not isinstance(competitions, list) or len(competitions) != 1:
        raise ESPNLeagueImportError(f"{label} must contain exactly one competition.")
    return _mapping(competitions[0], f"{label} competition")


def _competitors(competition: Mapping[str, Any], label: str) -> dict[str, dict[str, Any]]:
    competitors = competition.get("competitors")
    if not isinstance(competitors, list) or len(competitors) != 2:
        raise ESPNLeagueImportError(f"{label} competition must contain exactly two competitors.")
    sides: dict[str, dict[str, Any]] = {}
    for raw_competitor in competitors:
        competitor = _mapping(raw_competitor, f"{label} competitor")
        side = _required_text(competitor.get("homeAway"), f"{label} competitor homeAway").casefold()
        if side not in {"home", "away"}:
            raise ESPNLeagueImportError(f"{label} competitor homeAway must be home or away.")
        if side in sides:
            raise ESPNLeagueImportError(f"{label} competition has duplicate {side} competitors.")
        team = _mapping(competitor.get("team"), f"{label} competitor team")
        name = team.get("displayName", team.get("name"))
        sides[side] = {
            "team_id": _required_text(team.get("id"), f"{label} team id"),
            "name": _required_text(name, f"{label} team name"),
            "score": _non_negative_int(competitor.get("score"), f"{label} competitor score"),
            "linescores": competitor.get("linescores"),
        }
    if set(sides) != {"home", "away"}:
        raise ESPNLeagueImportError(f"{label} competition must contain one home and one away team.")
    return sides


def _two_regular_period_scores(
    side: Mapping[str, Any], event_id: str, label: str
) -> tuple[int, int]:
    raw_linescores = side.get("linescores")
    if not isinstance(raw_linescores, list) or len(raw_linescores) != 2:
        raise ESPNLeagueImportError(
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
        raise ESPNLeagueImportError(f"{field_name} is not an ISO-8601 timestamp: {value!r}.") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ESPNLeagueImportError(f"{field_name} must include a UTC offset.")
    return timestamp.astimezone(timezone.utc)


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ESPNLeagueImportError(f"ESPN field {field_name!r} must be an object.")
    return value


def _required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ESPNLeagueImportError(f"ESPN field {field_name!r} must be non-empty text.")
    return value.strip()


def _non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ESPNLeagueImportError(f"ESPN field {field_name!r} must be an integer.")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ESPNLeagueImportError(f"ESPN field {field_name!r} must be an integer.") from exc
    if result < 0:
        raise ESPNLeagueImportError(f"ESPN field {field_name!r} cannot be negative.")
    return result
