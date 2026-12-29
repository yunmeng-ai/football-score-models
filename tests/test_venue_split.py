from datetime import date, datetime, timezone

from wc90.backtest import (
    nested_recent_total_pace_backtest,
    nested_recent_venue_split_backtest,
    nested_venue_split_backtest,
)
from wc90.features import estimate_venue_split_team_ratings
from wc90.model import ModelConfig, VenueSplitPoissonModel
from wc90.schemas import MatchInput, TeamMatchRecord


def test_venue_split_ratings_separate_home_and_away_attack_with_shrinkage():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 4, 0),
        _record(date(2023, 3, 8), "2023-24", "B", "A", 2, 0),
        _record(date(2023, 3, 15), "2023-24", "C", "D", 1, 1),
        _record(date(2023, 3, 22), "2023-24", "D", "C", 1, 1),
    ]

    ratings = estimate_venue_split_team_ratings(matches, venue_l2=8.0, venue_half_l2=12.0)

    assert ratings.home_attack["A"] > 1.0
    assert ratings.away_attack["A"] < 1.0
    assert ratings.home_attack["A"] < 4.0
    assert ratings.fallback.attack["A"] > 0.0


def test_venue_split_model_uses_home_and_away_ratings_for_non_neutral_fixture():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 4, 0),
        _record(date(2023, 3, 8), "2023-24", "B", "A", 2, 0),
        _record(date(2023, 3, 15), "2023-24", "C", "D", 1, 1),
        _record(date(2023, 3, 22), "2023-24", "D", "C", 1, 1),
    ]
    fixture = MatchInput(date=date(2023, 3, 29), team_a="A", team_b="B", neutral=False)

    prediction = VenueSplitPoissonModel(ModelConfig()).fit(matches).predict(fixture)

    assert prediction.expected_goals["team_a_ft90"] > prediction.expected_goals["team_b_ft90"]
    assert prediction.model_version.startswith("venue-split-poisson")


def test_recent_venue_state_is_shrunk_and_only_uses_pre_match_history():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 0, 1),
        _record(date(2023, 3, 2), "2023-24", "D", "E", 3, 1),
        _record(date(2023, 3, 8), "2023-24", "A", "C", 0, 1),
        _record(date(2023, 3, 9), "2023-24", "D", "E", 3, 1),
        _record(date(2025, 3, 1), "2025-26", "A", "B", 4, 0),
        _record(date(2025, 3, 2), "2025-26", "D", "E", 1, 1),
        _record(date(2025, 3, 8), "2025-26", "A", "C", 3, 0),
        _record(date(2025, 3, 9), "2025-26", "D", "E", 1, 1),
    ]
    fixture = MatchInput(date=date(2025, 3, 15), team_a="A", team_b="B", neutral=False)
    baseline = VenueSplitPoissonModel(ModelConfig()).fit(matches).predict(fixture)
    recent = VenueSplitPoissonModel(
        ModelConfig(
            recent_venue_half_life_days=60.0,
            recent_venue_max_weight=0.25,
            recent_venue_effective_matches=4.0,
        )
    ).fit(matches, reference_date=fixture.date).predict(fixture)

    assert recent.expected_goals["team_a_ft90"] > baseline.expected_goals["team_a_ft90"]
    assert recent.expected_goals["team_a_ft90"] < baseline.expected_goals["team_a_ft90"] * 1.5


def test_recent_total_pace_raises_only_the_fixture_total_for_recent_open_venue_profiles():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 1, 0),
        _record(date(2023, 3, 2), "2023-24", "C", "D", 1, 0),
        _record(date(2025, 3, 1), "2025-26", "A", "C", 3, 2),
        _record(date(2025, 3, 2), "2025-26", "D", "B", 2, 3),
    ]
    fixture = MatchInput(date=date(2025, 3, 15), team_a="A", team_b="B", neutral=False)
    baseline = VenueSplitPoissonModel(ModelConfig()).fit(matches).predict(fixture)
    pace = VenueSplitPoissonModel(
        ModelConfig(
            recent_total_pace_half_life_days=30.0,
            recent_total_pace_max_weight=0.8,
            recent_total_pace_effective_matches=1.0,
            recent_total_pace_l2=2.0,
        )
    ).fit(matches, reference_date=fixture.date).predict(fixture)

    baseline_total = baseline.expected_goals["team_a_ft90"] + baseline.expected_goals["team_b_ft90"]
    pace_total = pace.expected_goals["team_a_ft90"] + pace.expected_goals["team_b_ft90"]
    assert pace_total > baseline_total
    assert pace_total < baseline_total * 1.8
    assert pace.model_version.startswith("venue-split-poisson")
    assert "recent-pace-30d" in pace.model_version


def test_venue_split_model_uses_long_term_fallback_for_neutral_fixture():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 2, 0),
        _record(date(2023, 3, 8), "2023-24", "C", "D", 1, 1),
    ]

    prediction = VenueSplitPoissonModel(ModelConfig()).fit(matches).predict(
        MatchInput(date=date(2023, 3, 15), team_a="A", team_b="B", neutral=True)
    )

    assert prediction.expected_goals["team_a_ft90"] > 0.0
    assert prediction.expected_goals["team_b_ft90"] > 0.0


def test_nested_recent_venue_candidate_selects_only_from_prior_season_data():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 2, 0),
        _record(date(2023, 3, 8), "2023-24", "C", "D", 1, 0),
        _record(date(2023, 3, 15), "2023-24", "A", "C", 1, 1),
        _record(date(2024, 3, 1), "2024-25", "A", "B", 1, 0),
        _record(date(2024, 3, 8), "2024-25", "C", "D", 0, 1),
        _record(date(2024, 3, 15), "2024-25", "A", "C", 2, 1),
        _record(date(2025, 3, 1), "2025-26", "A", "B", 0, 1),
        _record(date(2025, 3, 8), "2025-26", "C", "D", 1, 0),
        _record(date(2025, 3, 15), "2025-26", "A", "C", 1, 1),
    ]
    candidates = {
        "recent60": ModelConfig(
            recent_venue_half_life_days=60.0,
            recent_venue_max_weight=0.15,
            recent_venue_effective_matches=3.0,
        ),
        "recent120": ModelConfig(
            recent_venue_half_life_days=120.0,
            recent_venue_max_weight=0.15,
            recent_venue_effective_matches=3.0,
        ),
    }

    report = nested_recent_venue_split_backtest(
        matches,
        min_train_matches=2,
        candidate_configs=candidates,
    )

    assert report["method"] == "nested_forward_selection_by_season"
    assert report["matches_evaluated"] == 6
    assert report["outer_seasons"]["2024-25"]["training_seasons"] == ["2023-24"]
    assert report["outer_seasons"]["2025-26"]["training_seasons"] == ["2023-24", "2024-25"]
    assert report["outer_seasons"]["2024-25"]["selected_recent_candidate"] in candidates
    assert "venue_split_baseline" in report["metrics"]
    assert "venue_split_recent_state" in report["metrics"]
    assert report["acceptance"]["recent_venue_stable_by_outer_season"] is False


def test_nested_recent_total_pace_candidate_selects_only_from_prior_season_data():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 2, 0),
        _record(date(2023, 3, 8), "2023-24", "C", "D", 1, 0),
        _record(date(2023, 3, 15), "2023-24", "A", "C", 1, 1),
        _record(date(2024, 3, 1), "2024-25", "A", "B", 1, 0),
        _record(date(2024, 3, 8), "2024-25", "C", "D", 0, 1),
        _record(date(2024, 3, 15), "2024-25", "A", "C", 2, 1),
        _record(date(2025, 3, 1), "2025-26", "A", "B", 0, 1),
        _record(date(2025, 3, 8), "2025-26", "C", "D", 1, 0),
        _record(date(2025, 3, 15), "2025-26", "A", "C", 1, 1),
    ]
    candidates = {
        "pace60": ModelConfig(
            recent_total_pace_half_life_days=60.0,
            recent_total_pace_max_weight=0.3,
            recent_total_pace_effective_matches=3.0,
        ),
        "pace120": ModelConfig(
            recent_total_pace_half_life_days=120.0,
            recent_total_pace_max_weight=0.3,
            recent_total_pace_effective_matches=3.0,
        ),
    }

    report = nested_recent_total_pace_backtest(
        matches,
        min_train_matches=2,
        candidate_configs=candidates,
    )

    assert report["method"] == "nested_forward_selection_by_season"
    assert report["matches_evaluated"] == 6
    assert report["outer_seasons"]["2024-25"]["training_seasons"] == ["2023-24"]
    assert report["outer_seasons"]["2025-26"]["training_seasons"] == ["2023-24", "2024-25"]
    assert report["outer_seasons"]["2024-25"]["selected_recent_total_pace_candidate"] in candidates
    assert "venue_split_baseline" in report["metrics"]
    assert "venue_split_recent_total_pace" in report["metrics"]
    assert report["acceptance"]["recent_total_pace_stable_by_outer_season"] is False


def test_nested_venue_split_backtest_selects_only_from_prior_season_data():
    matches = [
        _record(date(2023, 3, 1), "2023-24", "A", "B", 2, 0),
        _record(date(2023, 3, 8), "2023-24", "C", "D", 1, 0),
        _record(date(2023, 3, 15), "2023-24", "A", "C", 1, 1),
        _record(date(2024, 3, 1), "2024-25", "A", "B", 1, 0),
        _record(date(2024, 3, 8), "2024-25", "C", "D", 0, 1),
        _record(date(2024, 3, 15), "2024-25", "A", "C", 2, 1),
        _record(date(2025, 3, 1), "2025-26", "A", "B", 0, 1),
        _record(date(2025, 3, 8), "2025-26", "C", "D", 1, 0),
        _record(date(2025, 3, 15), "2025-26", "A", "C", 1, 1),
    ]
    candidates = {
        "unweighted": ModelConfig(time_decay_half_life_days=None),
        "decayed": ModelConfig(time_decay_half_life_days=365.0),
    }

    report = nested_venue_split_backtest(
        matches,
        min_train_matches=2,
        candidate_configs=candidates,
    )

    assert report["method"] == "nested_forward_selection_by_season"
    assert report["matches_evaluated"] == 6
    assert report["outer_seasons"]["2024-25"]["training_seasons"] == ["2023-24"]
    assert report["outer_seasons"]["2025-26"]["training_seasons"] == ["2023-24", "2024-25"]
    assert report["outer_seasons"]["2024-25"]["selected_candidate"] in candidates
    assert "poisson_matched_control" in report["metrics"]
    assert "venue_split_poisson" in report["metrics"]
    diagnostics = report["draw_calibration"]["venue_split_poisson"]
    assert diagnostics["matches_evaluated"] == 6
    assert 0.0 <= diagnostics["actual_draw_rate"] <= 1.0
    assert 0.0 <= diagnostics["mean_predicted_draw_probability"] <= 1.0
    assert diagnostics["draw_brier_score"] >= 0.0
    assert sum(bin_row["matches_evaluated"] for bin_row in diagnostics["bins"]) == 6
    total_goal_diagnostics = report["total_goal_calibration"]["venue_split_poisson"]
    assert total_goal_diagnostics["matches_evaluated"] == 6
    assert set(total_goal_diagnostics["thresholds"]) == {"3_plus", "4_plus", "5_plus"}
    assert all(
        0.0 <= threshold["mean_predicted_probability"] <= 1.0
        and 0.0 <= threshold["actual_rate"] <= 1.0
        and threshold["brier_score"] >= 0.0
        for threshold in total_goal_diagnostics["thresholds"].values()
    )
    assert report["acceptance"]["venue_split_stable_by_outer_season"] is False
    assert report["acceptance"]["venue_split_accepted"] is False


def _record(
    match_date: date,
    season: str,
    team_a: str,
    team_b: str,
    ft_a: int,
    ft_b: int,
) -> TeamMatchRecord:
    return TeamMatchRecord(
        date=match_date,
        team_a=team_a,
        team_b=team_b,
        neutral=False,
        stage="league",
        ft_a=ft_a,
        ft_b=ft_b,
        ht_a=min(ft_a, 1),
        ht_b=min(ft_b, 1),
        competition_id="k_league_1",
        season=season,
        team_a_id=team_a,
        team_b_id=team_b,
        kickoff_utc=datetime.combine(match_date, datetime.min.time(), tzinfo=timezone.utc),
    )
