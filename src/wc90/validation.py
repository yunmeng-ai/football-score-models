from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
import re
from urllib.parse import urlparse

from .competition_profiles import CompetitionProfile
from .schemas import TeamMatchRecord


class DataValidationError(ValueError):
    pass


def validate_matches(matches: list[TeamMatchRecord]) -> None:
    if not matches:
        raise DataValidationError("At least one historical match is required.")

    keys = [
        (m.date.isoformat(), m.team_a.casefold(), m.team_b.casefold(), m.stage.casefold())
        for m in matches
    ]
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise DataValidationError(f"Duplicate match rows detected: {duplicates[:3]}")

    for idx, match in enumerate(matches, start=1):
        if match.team_a == match.team_b:
            raise DataValidationError(f"Row {idx}: team_a and team_b must differ.")
        if min(match.ft_a, match.ft_b, match.ht_a, match.ht_b) < 0:
            raise DataValidationError(f"Row {idx}: goals cannot be negative.")
        if match.ht_a > match.ft_a or match.ht_b > match.ft_b:
            raise DataValidationError(
                f"Row {idx}: half-time goals cannot exceed 90-minute goals."
            )
        if match.ft_a > 10 or match.ft_b > 10:
            raise DataValidationError(
                f"Row {idx}: unusually high score; verify that extra-time goals were excluded."
            )


def validate_no_future_leakage(matches: list[TeamMatchRecord]) -> None:
    ordered = sorted(matches, key=lambda m: m.date)
    if ordered != matches:
        raise DataValidationError("Matches must be sorted by date for rolling backtests.")


def validate_matches_for_profile(
    matches: list[TeamMatchRecord], profile: CompetitionProfile
) -> None:
    validate_matches(matches)
    for idx, match in enumerate(matches, start=1):
        if match.competition_id not in profile.allowed_training_competitions:
            raise DataValidationError(
                f"Row {idx}: competition_id {match.competition_id!r} does not belong to "
                f"profile {profile.profile_id!r}."
            )
        if not _valid_season(match.season):
            raise DataValidationError(
                f"Row {idx}: season must use the YYYY-YY format, got {match.season!r}."
            )
        if not match.team_a_id:
            raise DataValidationError(f"Row {idx}: team_a_id is required.")
        if not match.team_b_id:
            raise DataValidationError(f"Row {idx}: team_b_id is required.")
        if match.team_a_id == match.team_b_id:
            raise DataValidationError(f"Row {idx}: team IDs must differ.")
        if not _is_aware(match.kickoff_utc):
            raise DataValidationError(f"Row {idx}: kickoff_utc must include a UTC offset.")
        if match.result_scope != profile.result_scope:
            raise DataValidationError(
                f"Row {idx}: profile {profile.profile_id!r} must use "
                f"result_scope={profile.result_scope!r}."
            )
        _validate_odds_snapshot(match, idx)
        _validate_elo_snapshot(match, idx)


def _valid_season(value: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}", value))


def _is_aware(value: datetime | None) -> bool:
    return value is not None and value.tzinfo is not None and value.utcoffset() is not None


def _validate_odds_snapshot(match: TeamMatchRecord, row_number: int) -> None:
    validate_pre_match_odds(
        odds_a=match.odds_a,
        odds_draw=match.odds_draw,
        odds_b=match.odds_b,
        odds_captured_at=match.odds_captured_at,
        odds_provider=match.odds_provider,
        odds_source_url=match.odds_source_url,
        odds_raw_payload_sha256=match.odds_raw_payload_sha256,
        kickoff_utc=match.kickoff_utc,
        label=f"Row {row_number}",
    )


def validate_pre_match_odds(
    *,
    odds_a: float | None,
    odds_draw: float | None,
    odds_b: float | None,
    odds_captured_at: datetime | None,
    odds_provider: str,
    odds_source_url: str,
    odds_raw_payload_sha256: str,
    kickoff_utc: datetime | None,
    label: str,
    as_of_utc: datetime | None = None,
) -> None:
    odds = (odds_a, odds_draw, odds_b)
    provenance = (odds_captured_at, odds_provider, odds_source_url, odds_raw_payload_sha256)
    if all(value is None for value in odds):
        if any(value not in (None, "") for value in provenance):
            raise DataValidationError(f"{label}: odds provenance requires complete decimal odds.")
        return
    if any(value is None for value in odds):
        raise DataValidationError(
            f"{label}: odds_a, odds_draw and odds_b must be present together."
        )
    if any(not math.isfinite(value) or value <= 1.0 for value in odds if value is not None):
        raise DataValidationError(f"{label}: decimal odds must be finite and greater than 1.0.")
    if not _is_aware(odds_captured_at):
        raise DataValidationError(
            f"{label}: odds_captured_at must include a UTC offset when odds are present."
        )
    if not odds_provider.strip():
        raise DataValidationError(f"{label}: odds_provider is required when odds are present.")
    parsed_url = urlparse(odds_source_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise DataValidationError(f"{label}: odds_source_url must be an absolute HTTP(S) URL.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", odds_raw_payload_sha256):
        raise DataValidationError(f"{label}: odds_raw_payload_sha256 must be a SHA-256 hex digest.")
    if not _is_aware(kickoff_utc):
        raise DataValidationError(f"{label}: kickoff_utc must include a UTC offset before validating odds.")
    assert odds_captured_at is not None
    assert kickoff_utc is not None
    if odds_captured_at >= kickoff_utc:
        raise DataValidationError(f"{label}: odds_captured_at must be earlier than kickoff_utc.")
    if as_of_utc is not None:
        if not _is_aware(as_of_utc):
            raise DataValidationError(f"{label}: as_of_utc must include a UTC offset.")
        if odds_captured_at > as_of_utc:
            raise DataValidationError(f"{label}: odds_captured_at must not be later than --as-of.")


def _validate_elo_snapshot(match: TeamMatchRecord, row_number: int) -> None:
    ratings = (match.team_a_elo, match.team_b_elo)
    if all(value is None for value in ratings):
        if match.elo_snapshot_date is not None:
            raise DataValidationError(
                f"Row {row_number}: elo_snapshot_date requires both team Elo ratings."
            )
        return
    if any(value is None for value in ratings):
        raise DataValidationError(
            f"Row {row_number}: team_a_elo and team_b_elo must be present together."
        )
    if any(not math.isfinite(value) or value <= 0 for value in ratings if value is not None):
        raise DataValidationError(f"Row {row_number}: Elo ratings must be positive and finite.")
    if match.elo_snapshot_date is None:
        raise DataValidationError(f"Row {row_number}: elo_snapshot_date is required with Elo ratings.")
    if match.elo_snapshot_date >= match.date:
        raise DataValidationError(
            f"Row {row_number}: elo_snapshot_date must be earlier than the match date."
        )
