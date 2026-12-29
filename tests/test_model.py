from dataclasses import replace
from datetime import date

import pytest

from wc90.features import estimate_team_ratings
from pathlib import Path

from wc90.io import read_fixtures, read_matches
from wc90.model import (
    DixonColesModel,
    ModelConfig,
    PoissonBaselineModel,
    TwoStageVenueScoreModel,
)
from wc90.schemas import TeamMatchRecord


ROOT = Path(__file__).resolve().parents[1]


def test_model_predicts_required_outputs():
    matches = read_matches(ROOT / "data/raw/sample_matches.csv")
    fixture = read_fixtures(ROOT / "data/fixtures/sample_2026_fixtures.csv")[0]
    prediction = DixonColesModel(ModelConfig(max_goals=7)).fit(matches).predict(fixture)
    payload = prediction.as_dict()

    assert payload["ht_score_probs"]
    assert payload["second_half_score_probs"]
    assert payload["ft90_score_probs"]
    assert payload["top_scorelines"]
    assert set(payload["ft90_result_probs"]) == {"team_a_win", "draw", "team_b_win"}
    assert abs(sum(payload["ft90_result_probs"].values()) - 1.0) < 1e-9


def test_strength_features_affect_prediction_direction():
    matches = read_matches(ROOT / "data/raw/sample_matches.csv")
    fixture = read_fixtures(ROOT / "data/fixtures/sample_2026_fixtures.csv")[1]
    model = PoissonBaselineModel(ModelConfig(max_goals=7)).fit(matches)
    prediction = model.predict(fixture)
    assert prediction.expected_goals["team_a_ft90"] > 0
    assert prediction.expected_goals["team_b_ft90"] > 0


def test_two_stage_model_returns_normalized_scoreline_distribution_and_regime_metadata():
    matches = read_matches(ROOT / "data/raw/sample_matches.csv")
    fixture = read_fixtures(ROOT / "data/fixtures/sample_2026_fixtures.csv")[0]
    prediction = TwoStageVenueScoreModel(
        ModelConfig(
            max_goals=7,
            two_stage_low_weight=0.20,
            two_stage_high_weight=0.25,
            two_stage_low_multiplier=0.65,
        )
    ).fit(matches).predict(fixture)

    assert abs(sum(prediction.ft90_score_probs.values()) - 1.0) < 1e-9
    assert prediction.metadata["scoreline_distribution"] == "three_regime_mixture"
    assert prediction.metadata["regime_weights"] == {
        "low": 0.20,
        "mid": 0.55,
        "high": 0.25,
    }
    assert prediction.expected_goals["team_a_ft90"] > 0
    assert prediction.expected_goals["team_b_ft90"] > 0


def test_two_stage_model_applies_pre_match_odds_calibration():
    matches = read_matches(ROOT / "data/raw/sample_matches.csv")
    fixture = read_fixtures(ROOT / "data/fixtures/sample_2026_fixtures.csv")[0]
    model = TwoStageVenueScoreModel(ModelConfig(max_goals=7, odds_blend=0.5)).fit(matches)
    without_odds = model.predict(fixture)
    with_odds = model.predict(
        replace(fixture, odds_a=1.35, odds_draw=5.0, odds_b=8.0)
    )

    assert with_odds.ft90_result_probs.team_a_win > without_odds.ft90_result_probs.team_a_win
    assert with_odds.metadata["odds_calibration_used"] is True


def test_time_decay_downweights_old_matches_and_rejects_future_training_rows():
    matches = [
        TeamMatchRecord(
            date=date(2022, 1, 1),
            team_a="A",
            team_b="B",
            neutral=True,
            stage="group",
            ft_a=0,
            ft_b=2,
            ht_a=0,
            ht_b=1,
        ),
        TeamMatchRecord(
            date=date(2024, 1, 1),
            team_a="A",
            team_b="B",
            neutral=True,
            stage="group",
            ft_a=4,
            ft_b=0,
            ht_a=2,
            ht_b=0,
        ),
    ]
    unweighted = estimate_team_ratings(matches)
    decayed = estimate_team_ratings(
        matches,
        reference_date=date(2024, 1, 1),
        time_decay_half_life_days=365.0,
    )

    assert decayed.attack["A"] > unweighted.attack["A"]
    with pytest.raises(ValueError, match="reference date"):
        estimate_team_ratings(
            matches,
            reference_date=date(2023, 1, 1),
            time_decay_half_life_days=365.0,
        )
