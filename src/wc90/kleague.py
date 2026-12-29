from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
import re
from typing import Any, Mapping

from .schemas import TeamMatchRecord


K_LEAGUE_1_COMPETITION_ID = "k_league_1"
KOREA_STANDARD_TIME = timezone(timedelta(hours=9))


class KLeagueImportError(ValueError):
    pass


def parse_match_info(payload: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Return first-half and full-time scores from an official K League event payload."""
    if str(payload.get("resultCode")) != "200":
        raise KLeagueImportError("K League match API did not return resultCode=200.")
    data = _mapping(payload.get("data"), "data")
    if data.get("gameStatus") != "FE":
        raise KLeagueImportError("K League match is not recorded as finished.")
    if _event_list(data, "EfirstHalf") or _event_list(data, "EsecondHalf"):
        raise KLeagueImportError("Extra-time events are not valid for a K League 1 ft90 record.")

    ht_home, ht_away = _goal_totals(_event_list(data, "firstHalf"))
    sh_home, sh_away = _goal_totals(_event_list(data, "secondHalf"))
    ft_home = ht_home + sh_home
    ft_away = ht_away + sh_away
    official_home = _non_negative_int(data.get("homeGoal"), "homeGoal")
    official_away = _non_negative_int(data.get("awayGoal"), "awayGoal")
    if (ft_home, ft_away) != (official_home, official_away):
        raise KLeagueImportError(
            "Timeline score does not match official full-time score: "
            f"timeline={ft_home}-{ft_away}, official={official_home}-{official_away}."
        )
    return ht_home, ht_away, ft_home, ft_away


def to_match_record(
    schedule_row: Mapping[str, Any], payload: Mapping[str, Any]
) -> TeamMatchRecord:
    ht_home, ht_away, ft_home, ft_away = parse_match_info(payload)
    schedule_home = _non_negative_int(schedule_row.get("home_goals"), "home_goals")
    schedule_away = _non_negative_int(schedule_row.get("away_goals"), "away_goals")
    if (ft_home, ft_away) != (schedule_home, schedule_away):
        raise KLeagueImportError(
            "Match-detail score does not match official schedule score: "
            f"detail={ft_home}-{ft_away}, schedule={schedule_home}-{schedule_away}."
        )

    year = _non_negative_int(schedule_row.get("year"), "year")
    local_date = _parse_kst_date(schedule_row.get("date_kst"))
    local_time = _parse_kst_time(schedule_row.get("time_kst"))
    home = _required_text(schedule_row.get("home"), "home")
    away = _required_text(schedule_row.get("away"), "away")
    round_value = schedule_row.get("round")
    round_name = round_value.strip() if isinstance(round_value, str) else ""
    kickoff_utc = datetime.combine(local_date, local_time, KOREA_STANDARD_TIME).astimezone(
        timezone.utc
    )
    return TeamMatchRecord(
        date=local_date,
        team_a=home,
        team_b=away,
        neutral=False,
        stage=(
            f"regular-season-{round_name.casefold()}"
            if round_name
            else "regular-season"
        ),
        ft_a=ft_home,
        ft_b=ft_away,
        ht_a=ht_home,
        ht_b=ht_away,
        competition_id=K_LEAGUE_1_COMPETITION_ID,
        season=_season(year),
        team_a_id=_team_id(home),
        team_b_id=_team_id(away),
        kickoff_utc=kickoff_utc,
        result_scope="ft90",
    )


def record_to_csv_row(record: TeamMatchRecord) -> dict[str, str]:
    kickoff = record.kickoff_utc
    if kickoff is None:
        raise KLeagueImportError("K League match record is missing kickoff_utc.")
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
        "kickoff_utc": kickoff.isoformat(),
        "result_scope": record.result_scope,
    }


def _goal_totals(events: list[Mapping[str, Any]]) -> tuple[int, int]:
    home_goals = 0
    away_goals = 0
    for event in events:
        name = event.get("eventName")
        if name not in {"득점", "자책골"}:
            continue
        side = event.get("homeOrAway")
        if side not in {"HOME", "AWAY"}:
            raise KLeagueImportError(f"Goal event has invalid homeOrAway value: {side!r}.")
        credited_to_home = side == "HOME"
        if name == "자책골":
            credited_to_home = not credited_to_home
        if credited_to_home:
            home_goals += 1
        else:
            away_goals += 1
    return home_goals, away_goals


def _event_list(data: Mapping[str, Any], field_name: str) -> list[Mapping[str, Any]]:
    value = data.get(field_name)
    if not isinstance(value, list):
        raise KLeagueImportError(f"K League match payload field {field_name!r} must be a list.")
    events: list[Mapping[str, Any]] = []
    for event in value:
        events.append(_mapping(event, field_name))
    return events


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise KLeagueImportError(f"K League match payload field {field_name!r} must be an object.")
    return value


def _non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise KLeagueImportError(f"K League field {field_name!r} must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise KLeagueImportError(f"K League field {field_name!r} must be an integer.") from exc
    if parsed < 0:
        raise KLeagueImportError(f"K League field {field_name!r} cannot be negative.")
    return parsed


def _required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise KLeagueImportError(f"K League field {field_name!r} must be non-empty text.")
    return value.strip()


def _parse_kst_date(value: Any) -> date:
    text = _required_text(value, "date_kst")
    try:
        return date.fromisoformat(text.replace(".", "-"))
    except ValueError as exc:
        raise KLeagueImportError(f"Invalid K League date_kst: {text!r}.") from exc


def _parse_kst_time(value: Any) -> time:
    text = _required_text(value, "time_kst")
    try:
        return time.fromisoformat(text)
    except ValueError as exc:
        raise KLeagueImportError(f"Invalid K League time_kst: {text!r}.") from exc


def _season(year: int) -> str:
    return f"{year}-{str(year + 1)[-2:]}"


def _team_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    if not slug:
        raise KLeagueImportError(f"Cannot create K League team ID from {name!r}.")
    return slug
