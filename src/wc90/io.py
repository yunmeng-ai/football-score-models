from __future__ import annotations

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from .schemas import MatchInput, TeamMatchRecord


def _parse_bool(value: str | bool | None, default: bool = True) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "y", "neutral"}


def _parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _parse_int(value: str | None, field_name: str) -> int:
    if value is None or value == "":
        raise ValueError(f"Missing required integer field: {field_name}")
    return int(value)


def _parse_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _parse_optional_date(value: str | None) -> date | None:
    if value is None or value.strip() == "":
        return None
    return date.fromisoformat(value.strip())


def _parse_datetime(value: str | None) -> datetime | None:
    if value is None or value.strip() == "":
        return None
    return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))


def read_matches(path: str | Path) -> list[TeamMatchRecord]:
    rows: list[TeamMatchRecord] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                TeamMatchRecord(
                    date=_parse_date(row["date"]),
                    team_a=row["team_a"].strip(),
                    team_b=row["team_b"].strip(),
                    neutral=_parse_bool(row.get("neutral"), True),
                    stage=row.get("stage", "group").strip() or "group",
                    ft_a=_parse_int(row.get("ft_a"), "ft_a"),
                    ft_b=_parse_int(row.get("ft_b"), "ft_b"),
                    ht_a=_parse_int(row.get("ht_a"), "ht_a"),
                    ht_b=_parse_int(row.get("ht_b"), "ht_b"),
                    team_a_elo=_parse_float(row.get("team_a_elo")),
                    team_b_elo=_parse_float(row.get("team_b_elo")),
                    elo_snapshot_date=_parse_optional_date(row.get("elo_snapshot_date")),
                    team_a_fifa_points=_parse_float(row.get("team_a_fifa_points")),
                    team_b_fifa_points=_parse_float(row.get("team_b_fifa_points")),
                    team_a_xg=_parse_float(row.get("team_a_xg")),
                    team_b_xg=_parse_float(row.get("team_b_xg")),
                    competition_id=row.get("competition_id", "").strip(),
                    season=row.get("season", "").strip(),
                    team_a_id=row.get("team_a_id", "").strip(),
                    team_b_id=row.get("team_b_id", "").strip(),
                    kickoff_utc=_parse_datetime(row.get("kickoff_utc")),
                    result_scope=row.get("result_scope", "ft90").strip() or "ft90",
                    odds_a=_parse_float(row.get("odds_a")),
                    odds_draw=_parse_float(row.get("odds_draw")),
                    odds_b=_parse_float(row.get("odds_b")),
                    odds_captured_at=_parse_datetime(row.get("odds_captured_at")),
                    odds_provider=row.get("odds_provider", "").strip(),
                    odds_source_url=row.get("odds_source_url", "").strip(),
                    odds_raw_payload_sha256=row.get("odds_raw_payload_sha256", "").strip(),
                )
            )
    return rows


def read_fixtures(path: str | Path) -> list[MatchInput]:
    rows: list[MatchInput] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                MatchInput(
                    date=_parse_date(row["date"]),
                    team_a=row["team_a"].strip(),
                    team_b=row["team_b"].strip(),
                    neutral=_parse_bool(row.get("neutral"), True),
                    venue=row.get("venue", "").strip(),
                    stage=row.get("stage", "group").strip() or "group",
                    team_a_rest_days=_parse_float(row.get("team_a_rest_days")),
                    team_b_rest_days=_parse_float(row.get("team_b_rest_days")),
                    team_a_elo=_parse_float(row.get("team_a_elo")),
                    team_b_elo=_parse_float(row.get("team_b_elo")),
                    elo_snapshot_date=_parse_optional_date(row.get("elo_snapshot_date")),
                    team_a_fifa_points=_parse_float(row.get("team_a_fifa_points")),
                    team_b_fifa_points=_parse_float(row.get("team_b_fifa_points")),
                    team_a_recent_form=_parse_float(row.get("team_a_recent_form")),
                    team_b_recent_form=_parse_float(row.get("team_b_recent_form")),
                    team_a_xg_form=_parse_float(row.get("team_a_xg_form")),
                    team_b_xg_form=_parse_float(row.get("team_b_xg_form")),
                    odds_a=_parse_float(row.get("odds_a")),
                    odds_draw=_parse_float(row.get("odds_draw")),
                    odds_b=_parse_float(row.get("odds_b")),
                    odds_captured_at=_parse_datetime(row.get("odds_captured_at")),
                    odds_provider=row.get("odds_provider", "").strip(),
                    odds_source_url=row.get("odds_source_url", "").strip(),
                    odds_raw_payload_sha256=row.get("odds_raw_payload_sha256", "").strip(),
                    competition_id=row.get("competition_id", "").strip(),
                    season=row.get("season", "").strip(),
                    team_a_id=row.get("team_a_id", "").strip(),
                    team_b_id=row.get("team_b_id", "").strip(),
                    kickoff_utc=_parse_datetime(row.get("kickoff_utc")),
                )
            )
    return rows


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def write_json_new(path: str | Path, payload: Any) -> None:
    """Write one audit record without allowing an existing record to be replaced."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def write_prediction_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    with target.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
