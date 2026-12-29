from datetime import date, datetime, timezone

import pytest

from wc90.domain_elo import DomainEloConfig, DomainEloError, attach_pre_match_domain_elo
from wc90.schemas import TeamMatchRecord


def test_domain_elo_snapshots_exclude_same_kickoff_results():
    kickoff_one = datetime(2024, 3, 1, 5, 0, tzinfo=timezone.utc)
    kickoff_two = datetime(2024, 3, 8, 5, 0, tzinfo=timezone.utc)
    matches = [
        _record("A", "B", 1, 0, kickoff_one),
        _record("C", "D", 0, 1, kickoff_one),
        _record("A", "C", 1, 0, kickoff_two),
    ]

    enriched = attach_pre_match_domain_elo(matches, competition_id="k_league_1")

    assert enriched[0].team_a_domain_elo == 1500.0
    assert enriched[0].team_b_domain_elo == 1500.0
    assert enriched[1].team_a_domain_elo == 1500.0
    assert enriched[1].team_b_domain_elo == 1500.0
    assert enriched[2].team_a_domain_elo > enriched[2].team_b_domain_elo
    assert enriched[2].domain_elo_as_of_utc == kickoff_one


def test_domain_elo_rejects_mixed_competitions():
    kickoff = datetime(2024, 3, 1, 5, 0, tzinfo=timezone.utc)
    matches = [
        _record("A", "B", 1, 0, kickoff),
        TeamMatchRecord(
            date=date(2024, 3, 2),
            team_a="C",
            team_b="D",
            neutral=False,
            stage="league",
            ft_a=1,
            ft_b=0,
            ht_a=0,
            ht_b=0,
            competition_id="allsvenskan",
            season="2024-25",
            team_a_id="C",
            team_b_id="D",
            kickoff_utc=datetime(2024, 3, 2, 5, 0, tzinfo=timezone.utc),
        ),
    ]

    with pytest.raises(DomainEloError, match="competition_id"):
        attach_pre_match_domain_elo(matches, competition_id="k_league_1")


def test_domain_elo_config_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="initial_rating"):
        DomainEloConfig(initial_rating=0.0)
    with pytest.raises(ValueError, match="k_factor"):
        DomainEloConfig(k_factor=0.0)


def _record(
    team_a: str,
    team_b: str,
    ft_a: int,
    ft_b: int,
    kickoff_utc: datetime,
) -> TeamMatchRecord:
    return TeamMatchRecord(
        date=kickoff_utc.date(),
        team_a=team_a,
        team_b=team_b,
        neutral=False,
        stage="league",
        ft_a=ft_a,
        ft_b=ft_b,
        ht_a=min(ft_a, 1),
        ht_b=min(ft_b, 1),
        competition_id="k_league_1",
        season="2024-25",
        team_a_id=team_a,
        team_b_id=team_b,
        kickoff_utc=kickoff_utc,
    )
