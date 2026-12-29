from __future__ import annotations

import math

from .probability import result_probabilities
from .schemas import PredictionOutput, TeamMatchRecord


def actual_result(match: TeamMatchRecord) -> str:
    if match.ft_a > match.ft_b:
        return "team_a_win"
    if match.ft_a == match.ft_b:
        return "draw"
    return "team_b_win"


def brier_score(prediction: PredictionOutput, match: TeamMatchRecord) -> float:
    probs = prediction.ft90_result_probs.as_dict()
    outcome = actual_result(match)
    return sum((probs[key] - (1.0 if key == outcome else 0.0)) ** 2 for key in probs)


def log_loss(prediction: PredictionOutput, match: TeamMatchRecord) -> float:
    prob = prediction.ft90_result_probs.as_dict()[actual_result(match)]
    return -math.log(max(prob, 1e-12))


def scoreline_negative_log_likelihood(prediction: PredictionOutput, match: TeamMatchRecord) -> float:
    score = f"{match.ft_a}-{match.ft_b}"
    prob = prediction.ft90_score_probs.get(score, 0.0)
    return -math.log(max(prob, 1e-12))


def goal_mae(prediction: PredictionOutput, match: TeamMatchRecord) -> float:
    expected = prediction.expected_goals
    return (
        abs(expected["team_a_ft90"] - match.ft_a)
        + abs(expected["team_b_ft90"] - match.ft_b)
    ) / 2.0


def half_goal_mae(prediction: PredictionOutput, match: TeamMatchRecord) -> float:
    expected = prediction.expected_goals
    ht_error = (
        abs(expected["team_a_ht"] - match.ht_a)
        + abs(expected["team_b_ht"] - match.ht_b)
    ) / 2.0
    sh_error = (
        abs(expected["team_a_second_half"] - match.sh_a)
        + abs(expected["team_b_second_half"] - match.sh_b)
    ) / 2.0
    return (ht_error + sh_error) / 2.0


def ranked_probability_score(prediction: PredictionOutput, match: TeamMatchRecord) -> float:
    probs = prediction.ft90_result_probs.as_dict()
    ordered = ["team_a_win", "draw", "team_b_win"]
    actual = actual_result(match)
    score = 0.0
    pred_cum = 0.0
    actual_cum = 0.0
    for key in ordered[:-1]:
        pred_cum += probs[key]
        actual_cum += 1.0 if key == actual else 0.0
        score += (pred_cum - actual_cum) ** 2
    return score / (len(ordered) - 1)


def matrix_high_score_mass(score_probs: dict[str, float], threshold: int = 5) -> float:
    mass = 0.0
    for score, prob in score_probs.items():
        a_goals, b_goals = [int(part) for part in score.split("-")]
        if a_goals + b_goals >= threshold:
            mass += prob
    return mass


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
