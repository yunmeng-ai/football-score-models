from __future__ import annotations

import csv
import io
import math
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone

from .schemas import TeamMatchRecord


@dataclass(frozen=True)
class ClubEloRating:
    club: str
    elo: float
    valid_from: date
    valid_to: date


def pre_match_snapshot_date(kickoff_utc: datetime | None) -> date:
    if kickoff_utc is None or kickoff_utc.tzinfo is None or kickoff_utc.utcoffset() is None:
        raise ValueError("An aware kickoff_utc is required for ClubElo snapshots.")
    return kickoff_utc.astimezone(timezone.utc).date() - timedelta(days=1)


def parse_snapshot_csv(
    payload: str,
    snapshot_date: date,
) -> dict[str, ClubEloRating | None]:
    reader = csv.DictReader(io.StringIO(payload))
    required_fields = {"Club", "Elo", "From", "To"}
    if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
        raise ValueError("ClubElo snapshot is missing required CSV fields.")

    ratings: dict[str, ClubEloRating | None] = {}
    for row_number, row in enumerate(reader, start=2):
        club = (row.get("Club") or "").strip()
        if not club:
            raise ValueError(f"Row {row_number}: ClubElo club name is required.")
        try:
            elo = float(row["Elo"])
            valid_from = date.fromisoformat(row["From"])
            valid_to = date.fromisoformat(row["To"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Row {row_number}: invalid ClubElo rating fields.") from error
        if not math.isfinite(elo) or elo <= 0:
            raise ValueError(f"Row {row_number}: ClubElo rating must be positive and finite.")
        if valid_from > valid_to:
            raise ValueError(f"Row {row_number}: ClubElo validity range is inverted.")
        if not valid_from <= snapshot_date <= valid_to:
            raise ValueError(
                f"Row {row_number}: validity range {valid_from} to {valid_to} "
                f"does not cover snapshot date {snapshot_date}."
            )

        key = normalize_club_name(club)
        if key in ratings:
            # A normalized collision must never select an arbitrary club rating.
            ratings[key] = None
            continue
        ratings[key] = ClubEloRating(club, elo, valid_from, valid_to)

    if not ratings:
        raise ValueError("ClubElo snapshot contains no ratings.")
    return ratings


def attach_pre_match_elo(
    matches: list[TeamMatchRecord],
    snapshots: dict[date, dict[str, ClubEloRating | None]],
    aliases: dict[str, str] | None = None,
) -> list[TeamMatchRecord]:
    aliases = aliases or {}
    enriched: list[TeamMatchRecord] = []
    for match in matches:
        snapshot_date = pre_match_snapshot_date(match.kickoff_utc)
        snapshot = snapshots.get(snapshot_date)
        if snapshot is None:
            raise ValueError(f"Missing ClubElo snapshot for {snapshot_date}.")
        team_a_elo = _resolve_rating(match.team_a_id, match.team_a, snapshot, aliases)
        team_b_elo = _resolve_rating(match.team_b_id, match.team_b, snapshot, aliases)
        enriched.append(
            replace(
                match,
                team_a_elo=team_a_elo,
                team_b_elo=team_b_elo,
                elo_snapshot_date=snapshot_date,
            )
        )
    return enriched


def normalize_club_name(value: str) -> str:
    transliterated = value.translate(
        str.maketrans(
            {
                "ø": "o",
                "Ø": "O",
                "ł": "l",
                "Ł": "L",
                "ð": "d",
                "Ð": "D",
                "ħ": "h",
                "Ħ": "H",
                "þ": "th",
                "Þ": "Th",
                "æ": "ae",
                "Æ": "Ae",
                "œ": "oe",
                "Œ": "Oe",
            }
        )
    )
    normalized = unicodedata.normalize("NFKD", transliterated).encode("ascii", "ignore").decode("ascii")
    ignored_tokens = {
        "ac",
        "afc",
        "bk",
        "bsc",
        "cf",
        "cs",
        "fc",
        "fci",
        "fcv",
        "ff",
        "fk",
        "gnk",
        "hsk",
        "if",
        "kf",
        "krc",
        "kv",
        "nk",
        "pfk",
        "sc",
        "sk",
        "ss",
        "tc",
        "ue",
    }
    tokens = re.findall(r"[a-z0-9]+", normalized.casefold())
    return "".join(token for token in tokens if token not in ignored_tokens)


def _resolve_rating(
    team_id: str,
    team_name: str,
    snapshot: dict[str, ClubEloRating | None],
    aliases: dict[str, str],
) -> float | None:
    source_name = aliases.get(team_id, team_name)
    rating = snapshot.get(normalize_club_name(source_name))
    return rating.elo if isinstance(rating, ClubEloRating) else None
