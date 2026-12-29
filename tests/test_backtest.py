from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from wc90.backtest import (
    clubelo_backtest,
    domain_elo_backtest,
    rolling_backtest,
    scoreline_bias_diagnostic,
    season_holdout_backtest,
)
from wc90.io import read_matches
from wc90.model import ModelConfig, TwoStageVenueScoreModel
from wc90.schemas import TeamMatchRecord


ROOT = Path(__file__).resolve().parents[1]


def test_rolling_backtest_reports_required_metrics():
    matches = read_matches(ROOT / "data/raw/sample_matches.csv")
    report = rolling_backtest(matches, min_train_matches=8)
    assert report["matches_evaluated"] == len(matches) - 8
    for model_name in [
        "poisson_baseline",
        "dixon_coles",
        "poisson_time_decay",
        "dixon_coles_time_decay",
    ]:
        metrics = report["metrics"][model_name]
        assert metrics["log_loss"] > 0
        assert metrics["brier_score"] >= 0
        assert metrics["ranked_probability_score"] >= 0
        assert metrics["scoreline_nll"] > 0
        assert metrics["goal_mae"] >= 0


def test_rolling_backtest_does_not_train_on_other_matches_with_the_same_kickoff(monkeypatch):
    kickoff_1 = datetime(2025, 2, 15, 4, 0, tzinfo=timezone.utc)
    kickoff_2 = datetime(2025, 2, 22, 4, 0, tzinfo=timezone.utc)
    matches = [
        replace(_record(date(2025, 2, 15), "2025-26", 1, 0), team_a="A", team_b="B", kickoff_utc=kickoff_1),
        replace(_record(date(2025, 2, 15), "2025-26", 0, 1), team_a="C", team_b="D", kickoff_utc=kickoff_1),
        replace(_record(date(2025, 2, 22), "2025-26", 2, 0), team_a="E", team_b="F", kickoff_utc=kickoff_2),
        replace(_record(date(2025, 2, 22), "2025-26", 1, 1), team_a="G", team_b="H", kickoff_utc=kickoff_2),
    ]
    training_sizes: list[int] = []

    def fake_append(metric_rows, train, actual, model_specs):
        training_sizes.append(len(train))
        row = {
            "log_loss": 1.0,
            "brier_score": 0.1,
            "ranked_probability_score": 0.1,
            "scoreline_nll": 1.0,
            "goal_mae": 0.5,
            "half_goal_mae": 0.5,
            "high_score_mass": 0.0,
        }
        for rows in metric_rows.values():
            rows.append(row)

    monkeypatch.setattr("wc90.backtest._append_metric_rows", fake_append)

    report = rolling_backtest(matches, min_train_matches=2, time_decay_half_life_days=None)

    assert report["matches_evaluated"] == 2
    assert report["same_kickoff_grouping"] is True
    assert training_sizes == [2, 2]


def test_season_holdout_only_uses_prior_seasons():
    matches = [
        _record(date(2021, 7, 1), "2021-22", 1, 0),
        _record(date(2021, 7, 2), "2021-22", 0, 1),
        _record(date(2022, 7, 1), "2022-23", 2, 0),
        _record(date(2022, 7, 2), "2022-23", 1, 1),
        _record(date(2023, 7, 1), "2023-24", 0, 2),
        _record(date(2023, 7, 2), "2023-24", 2, 1),
    ]

    report = season_holdout_backtest(matches, min_train_matches=2)

    assert report["matches_evaluated"] == 4
    assert report["seasons_evaluated"] == 2
    assert report["by_season"]["2022-23"]["training_seasons"] == ["2021-22"]
    assert report["by_season"]["2023-24"]["training_seasons"] == ["2021-22", "2022-23"]
    assert "2021-22" in report["skipped_seasons"]


def test_clubelo_backtest_uses_one_complete_elo_sample_for_control_and_candidate():
    matches = [
        _record_with_elo(date(2021, 7, 1), "2021-22", 1, 0, 1700.0, 1500.0),
        _record_with_elo(date(2021, 7, 2), "2021-22", 0, 1, 1550.0, 1650.0),
        _record_with_elo(date(2022, 7, 1), "2022-23", 2, 0, 1800.0, 1500.0),
        _record_with_elo(date(2022, 7, 2), "2022-23", 1, 1, 1600.0, 1600.0),
        _record(date(2023, 7, 1), "2023-24", 0, 2),
        _record(date(2023, 7, 2), "2023-24", 2, 1),
    ]

    report = clubelo_backtest(matches, min_train_matches=2, time_decay_half_life_days=None)
    control = rolling_backtest(
        [replace(match, team_a_elo=None, team_b_elo=None, elo_snapshot_date=None) for match in matches[:4]],
        min_train_matches=2,
        time_decay_half_life_days=None,
    )

    assert report["clubelo"] == {
        "source_matches": 6,
        "eligible_matches": 4,
        "coverage": 4 / 6,
        "excluded_missing_complete_elo": 2,
    }
    assert report["matches_evaluated"] == 2
    assert report["metrics"]["poisson_baseline"] == control["metrics"]["poisson_baseline"]
    assert "poisson_clubelo" in report["metrics"]
    assert "dixon_coles_clubelo" in report["metrics"]
    assert "clubelo_beats_poisson_by_metric" in report["acceptance"]


def test_domain_elo_backtest_uses_all_matches_for_control_and_candidate():
    matches = [
        _record_with_domain_kickoff(date(2023, 3, 1), "2023-24", 1, 0),
        _record_with_domain_kickoff(date(2023, 3, 8), "2023-24", 0, 1),
        _record_with_domain_kickoff(date(2023, 3, 15), "2023-24", 2, 0),
        _record_with_domain_kickoff(date(2024, 3, 1), "2024-25", 1, 1),
        _record_with_domain_kickoff(date(2024, 3, 8), "2024-25", 0, 2),
        _record_with_domain_kickoff(date(2024, 3, 15), "2024-25", 2, 1),
    ]

    report = domain_elo_backtest(matches, competition_id="k_league_1", min_train_matches=2)

    assert report["domain_elo"] == {
        "source_matches": 6,
        "eligible_matches": 6,
        "coverage": 1.0,
        "competition_id": "k_league_1",
    }
    assert report["matches_evaluated"] == 4
    assert "poisson_domain_elo" in report["metrics"]
    assert "dixon_coles_domain_elo" in report["metrics"]
    assert "domain_elo_beats_poisson_by_metric" in report["acceptance"]


def test_scoreline_bias_diagnostic_uses_nested_rolling_history_and_reports_bias():
    kickoff_2023_a = datetime(2023, 3, 1, 5, 0, tzinfo=timezone.utc)
    kickoff_2023_b = datetime(2023, 3, 8, 5, 0, tzinfo=timezone.utc)
    kickoff_2024_a = datetime(2024, 3, 1, 5, 0, tzinfo=timezone.utc)
    kickoff_2024_b = datetime(2024, 3, 8, 5, 0, tzinfo=timezone.utc)
    matches = [
        _diagnostic_record(kickoff_2023_a, "2023", "Alpha", "Beta", 1, 0),
        _diagnostic_record(kickoff_2023_a, "2023", "Gamma", "Delta", 0, 1),
        _diagnostic_record(kickoff_2023_b, "2023", "Alpha", "Gamma", 2, 1),
        _diagnostic_record(kickoff_2023_b, "2023", "Beta", "Delta", 1, 1),
        _diagnostic_record(kickoff_2024_a, "2024", "Alpha", "Beta", 4, 1),
        _diagnostic_record(kickoff_2024_a, "2024", "Gamma", "Delta", 0, 0),
        _diagnostic_record(kickoff_2024_b, "2024", "Alpha", "Gamma", 3, 2),
    ]

    report = scoreline_bias_diagnostic(
        matches,
        competition_id="k_league_1",
        min_train_matches=2,
        minimum_team_matches=1,
    )

    assert report["schema_version"] == 1
    assert report["record_type"] == "scoreline_bias_diagnostic"
    assert report["competition_id"] == "k_league_1"
    assert report["method"] == "nested_forward_config_selection_with_rolling_outer_prediction"
    assert report["matches_evaluated"] == 3
    assert "2023" in report["skipped_seasons"]
    assert report["outer_seasons"]["2024"]["training_seasons"] == ["2023"]
    assert [row["training_matches"] for row in report["match_diagnostics"]] == [4, 4, 6]
    assert set(report["by_season"]) == {"2024"}
    assert {row["team"] for row in report["by_team"]} == {
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
    }

    bands = report["total_goal_bands"]
    assert set(bands) == {"0-2", "3", "4", "5+"}
    assert sum(float(row["predicted_probability_mean"]) for row in bands.values()) == pytest.approx(1.0)
    assert sum(int(row["actual_count"]) for row in bands.values()) == 3
    assert report["overall"]["actual_total_goals_mean"] > report["overall"]["predicted_total_goals_mean"]
    assert 0.0 <= report["overall"]["display_scoreline_coverage_rate"] <= 1.0
    assert 0.0 <= report["overall"]["common_low_score_map_rate"] <= 1.0
    coverage = report["pre_match_feature_coverage"]
    assert coverage["source_matches"] == len(matches)
    assert coverage["pre_match_odds"]["complete_matches"] == 0
    assert coverage["xg_form"]["complete_matches"] == 0


def test_scoreline_bias_diagnostic_can_evaluate_two_stage_candidate_without_changing_default():
    matches = [
        _diagnostic_record(
            datetime(2023, 3, 1, 5, 0, tzinfo=timezone.utc),
            "2023",
            "Alpha",
            "Beta",
            1,
            0,
        ),
        _diagnostic_record(
            datetime(2023, 3, 8, 5, 0, tzinfo=timezone.utc),
            "2023",
            "Gamma",
            "Delta",
            2,
            1,
        ),
        _diagnostic_record(
            datetime(2023, 3, 15, 5, 0, tzinfo=timezone.utc),
            "2023",
            "Alpha",
            "Gamma",
            0,
            0,
        ),
        _diagnostic_record(
            datetime(2024, 3, 1, 5, 0, tzinfo=timezone.utc),
            "2024",
            "Alpha",
            "Beta",
            3,
            2,
        ),
    ]
    report = scoreline_bias_diagnostic(
        matches,
        competition_id="k_league_1",
        min_train_matches=2,
        minimum_team_matches=1,
        model_cls=TwoStageVenueScoreModel,
        candidate_configs={
            "candidate": ModelConfig(
                two_stage_low_weight=0.20,
                two_stage_high_weight=0.25,
                two_stage_low_multiplier=0.65,
            )
        },
    )

    assert report["model_family"] == "two-stage-venue-score-0.1.0"
    assert report["matches_evaluated"] == 1
    assert report["outer_seasons"]["2024"]["selected_candidate"] == "candidate"


def _record_with_domain_kickoff(
    match_date: date,
    season: str,
    ft_a: int,
    ft_b: int,
) -> TeamMatchRecord:
    return replace(
        _record(match_date, season, ft_a, ft_b),
        competition_id="k_league_1",
        team_a_id="A",
        team_b_id="B",
        kickoff_utc=datetime.combine(match_date, datetime.min.time(), tzinfo=timezone.utc),
    )


def _record_with_elo(
    match_date: date,
    season: str,
    ft_a: int,
    ft_b: int,
    team_a_elo: float,
    team_b_elo: float,
) -> TeamMatchRecord:
    return replace(
        _record(match_date, season, ft_a, ft_b),
        team_a_elo=team_a_elo,
        team_b_elo=team_b_elo,
        elo_snapshot_date=match_date - timedelta(days=1),
        kickoff_utc=datetime.combine(match_date, datetime.min.time(), tzinfo=timezone.utc),
    )


def _record(match_date: date, season: str, ft_a: int, ft_b: int) -> TeamMatchRecord:
    return TeamMatchRecord(
        date=match_date,
        team_a="A",
        team_b="B",
        neutral=True,
        stage="group",
        ft_a=ft_a,
        ft_b=ft_b,
        ht_a=min(ft_a, 1),
        ht_b=min(ft_b, 1),
        season=season,
    )


def _diagnostic_record(
    kickoff_utc: datetime,
    season: str,
    team_a: str,
    team_b: str,
    ft_a: int,
    ft_b: int,
) -> TeamMatchRecord:
    return replace(
        _record(kickoff_utc.date(), season, ft_a, ft_b),
        competition_id="k_league_1",
        team_a=team_a,
        team_b=team_b,
        team_a_id=team_a.casefold(),
        team_b_id=team_b.casefold(),
        kickoff_utc=kickoff_utc,
        neutral=False,
        stage="league",
    )
