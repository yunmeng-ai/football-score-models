from datetime import date, datetime, timezone

import pytest

from scripts.import_clubelo_pre_match_snapshots import _unmatched_teams
from wc90.clubelo import attach_pre_match_elo, parse_snapshot_csv, pre_match_snapshot_date
from wc90.schemas import TeamMatchRecord


def test_parse_snapshot_validates_rating_window_and_resolves_stable_team_aliases():
    snapshot = parse_snapshot_csv(
        "Rank,Club,Country,Level,Elo,From,To\n"
        "1,Red Bull Salzburg,AUT,1,1800.5,2025-06-30,2025-07-02\n",
        snapshot_date=date(2025, 7, 1),
    )
    match = TeamMatchRecord(
        date=date(2025, 7, 2),
        team_a="RB Salzburg",
        team_b="Opponent",
        neutral=False,
        stage="qualification",
        ft_a=2,
        ft_b=0,
        ht_a=1,
        ht_b=0,
        team_a_id="sofascore-100",
        team_b_id="sofascore-200",
        kickoff_utc=datetime(2025, 7, 2, 18, tzinfo=timezone.utc),
    )

    enriched = attach_pre_match_elo(
        [match],
        snapshots={date(2025, 7, 1): snapshot},
        aliases={"sofascore-100": "Red Bull Salzburg"},
    )

    assert enriched[0].team_a_elo == 1800.5
    assert enriched[0].team_b_elo is None
    assert enriched[0].elo_snapshot_date == date(2025, 7, 1)
    assert pre_match_snapshot_date(match.kickoff_utc) == date(2025, 7, 1)


def test_parse_snapshot_rejects_rows_outside_requested_snapshot_date():
    with pytest.raises(ValueError, match="does not cover snapshot date"):
        parse_snapshot_csv(
            "Rank,Club,Country,Level,Elo,From,To\n"
            "1,Example,ENG,1,1700,2025-07-02,2025-07-10\n",
            snapshot_date=date(2025, 7, 1),
        )


def test_unmatched_manifest_lists_only_the_side_without_an_elo_rating():
    match = TeamMatchRecord(
        date=date(2025, 7, 2),
        team_a="Missing",
        team_b="Matched",
        neutral=False,
        stage="qualification",
        ft_a=1,
        ft_b=0,
        ht_a=1,
        ht_b=0,
        team_a_id="sofascore-missing",
        team_b_id="sofascore-matched",
        team_b_elo=1500.0,
        elo_snapshot_date=date(2025, 7, 1),
        kickoff_utc=datetime(2025, 7, 2, 18, tzinfo=timezone.utc),
    )

    assert _unmatched_teams([match]) == {"sofascore-missing": "Missing"}
