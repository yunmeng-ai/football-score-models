from datetime import date, datetime, timezone

import pytest

from wc90.schemas import TeamMatchRecord
from wc90.competition_profiles import load_competition_profile
from wc90.validation import DataValidationError, validate_matches, validate_matches_for_profile


def test_rejects_half_time_greater_than_full_time():
    rows = [
        TeamMatchRecord(
            date=date(2022, 12, 1),
            team_a="A",
            team_b="B",
            neutral=True,
            stage="group",
            ft_a=1,
            ft_b=0,
            ht_a=2,
            ht_b=0,
        )
    ]
    with pytest.raises(DataValidationError):
        validate_matches(rows)


def test_second_half_goals_are_derived_from_ft_minus_ht():
    row = TeamMatchRecord(
        date=date(2022, 12, 1),
        team_a="A",
        team_b="B",
        neutral=True,
        stage="group",
        ft_a=3,
        ft_b=2,
        ht_a=1,
        ht_b=1,
    )
    assert row.sh_a == 2
    assert row.sh_b == 1


def test_profile_rejects_elo_snapshot_that_is_not_strictly_before_kickoff():
    row = TeamMatchRecord(
        date=date(2025, 7, 2),
        team_a="A",
        team_b="B",
        neutral=True,
        stage="qualification",
        ft_a=1,
        ft_b=0,
        ht_a=0,
        ht_b=0,
        competition_id="uefa_champions_league_qualifying",
        season="2025-26",
        team_a_id="sofascore-1",
        team_b_id="sofascore-2",
        kickoff_utc=datetime(2025, 7, 2, 18, tzinfo=timezone.utc),
        team_a_elo=1600.0,
        team_b_elo=1500.0,
        elo_snapshot_date=date(2025, 7, 2),
    )

    with pytest.raises(DataValidationError, match="elo_snapshot_date"):
        validate_matches_for_profile(
            [row], load_competition_profile("uefa_champions_league_qualifying")
        )
