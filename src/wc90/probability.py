from __future__ import annotations

import math

from .schemas import ResultProbabilities


def poisson_pmf(k: int, lam: float) -> float:
    lam = max(lam, 1e-9)
    return math.exp(-lam) * (lam**k) / math.factorial(k)


def normalize_matrix(matrix: list[list[float]]) -> list[list[float]]:
    total = sum(sum(row) for row in matrix)
    if total <= 0:
        raise ValueError("Cannot normalize a zero probability matrix.")
    return [[value / total for value in row] for row in matrix]


def independent_score_matrix(lambda_a: float, lambda_b: float, max_goals: int) -> list[list[float]]:
    matrix = []
    for a_goals in range(max_goals + 1):
        row = []
        for b_goals in range(max_goals + 1):
            row.append(poisson_pmf(a_goals, lambda_a) * poisson_pmf(b_goals, lambda_b))
        matrix.append(row)
    return normalize_matrix(matrix)


def three_regime_score_matrix(
    lambda_a: float,
    lambda_b: float,
    max_goals: int,
    *,
    low_weight: float,
    high_weight: float,
    low_multiplier: float,
) -> list[list[float]]:
    """Mix low-, middle-, and high-pace Poisson score layers.

    The multipliers are constrained so the weighted mean pace remains one. This
    changes dispersion and regime shape without globally inflating expected goals.
    """
    if not 0.0 < low_weight < 1.0:
        raise ValueError("Low regime weight must be between zero and one.")
    if not 0.0 < high_weight < 1.0:
        raise ValueError("High regime weight must be between zero and one.")
    if low_weight + high_weight >= 1.0:
        raise ValueError("Low and high regime weights must leave positive middle weight.")
    if not 0.0 < low_multiplier < 1.0:
        raise ValueError("Low regime multiplier must be between zero and one.")
    middle_weight = 1.0 - low_weight - high_weight
    high_multiplier = (
        1.0 - low_weight * low_multiplier - middle_weight
    ) / high_weight
    if high_multiplier <= 1.0:
        raise ValueError("Regime parameters must produce a high multiplier above one.")

    matrix = [[0.0 for _ in range(max_goals + 1)] for _ in range(max_goals + 1)]
    regimes = (
        (low_weight, low_multiplier),
        (middle_weight, 1.0),
        (high_weight, high_multiplier),
    )
    for weight, multiplier in regimes:
        regime_matrix = independent_score_matrix(
            lambda_a * multiplier,
            lambda_b * multiplier,
            max_goals,
        )
        for a_goals, row in enumerate(regime_matrix):
            for b_goals, probability in enumerate(row):
                matrix[a_goals][b_goals] += weight * probability
    return normalize_matrix(matrix)


def dixon_coles_adjusted_matrix(
    lambda_a: float,
    lambda_b: float,
    rho: float,
    max_goals: int,
) -> list[list[float]]:
    matrix = independent_score_matrix(lambda_a, lambda_b, max_goals)
    for a_goals in range(min(max_goals, 1) + 1):
        for b_goals in range(min(max_goals, 1) + 1):
            adjustment = _dc_tau(a_goals, b_goals, lambda_a, lambda_b, rho)
            matrix[a_goals][b_goals] = max(matrix[a_goals][b_goals] * adjustment, 0.0)
    return normalize_matrix(matrix)


def _dc_tau(a_goals: int, b_goals: int, lambda_a: float, lambda_b: float, rho: float) -> float:
    if a_goals == 0 and b_goals == 0:
        return 1.0 - lambda_a * lambda_b * rho
    if a_goals == 0 and b_goals == 1:
        return 1.0 + lambda_a * rho
    if a_goals == 1 and b_goals == 0:
        return 1.0 + lambda_b * rho
    if a_goals == 1 and b_goals == 1:
        return 1.0 - rho
    return 1.0


def result_probabilities(matrix: list[list[float]]) -> ResultProbabilities:
    a_win = 0.0
    draw = 0.0
    b_win = 0.0
    for a_goals, row in enumerate(matrix):
        for b_goals, prob in enumerate(row):
            if a_goals > b_goals:
                a_win += prob
            elif a_goals == b_goals:
                draw += prob
            else:
                b_win += prob
    return ResultProbabilities(a_win, draw, b_win)


def matrix_to_score_probs(matrix: list[list[float]], min_probability: float = 0.0001) -> dict[str, float]:
    probs: dict[str, float] = {}
    for a_goals, row in enumerate(matrix):
        for b_goals, prob in enumerate(row):
            if prob >= min_probability:
                probs[f"{a_goals}-{b_goals}"] = prob
    return dict(sorted(probs.items(), key=lambda item: item[1], reverse=True))


def top_scorelines(matrix: list[list[float]], limit: int = 10) -> list[dict[str, float | str | int]]:
    rows = []
    for a_goals, row in enumerate(matrix):
        for b_goals, prob in enumerate(row):
            rows.append(
                {
                    "score": f"{a_goals}-{b_goals}",
                    "team_a_goals": a_goals,
                    "team_b_goals": b_goals,
                    "probability": prob,
                }
            )
    return sorted(rows, key=lambda item: float(item["probability"]), reverse=True)[:limit]


def expected_goals(matrix: list[list[float]]) -> tuple[float, float]:
    a_exp = 0.0
    b_exp = 0.0
    for a_goals, row in enumerate(matrix):
        for b_goals, prob in enumerate(row):
            a_exp += a_goals * prob
            b_exp += b_goals * prob
    return a_exp, b_exp


def convolve_score_matrices(
    first_half: list[list[float]],
    second_half: list[list[float]],
    max_goals: int,
) -> list[list[float]]:
    combined = [[0.0 for _ in range(max_goals + 1)] for _ in range(max_goals + 1)]
    for ht_a, row in enumerate(first_half):
        for ht_b, ht_prob in enumerate(row):
            if ht_prob == 0:
                continue
            for sh_a, sh_row in enumerate(second_half):
                for sh_b, sh_prob in enumerate(sh_row):
                    total_a = ht_a + sh_a
                    total_b = ht_b + sh_b
                    if total_a <= max_goals and total_b <= max_goals:
                        combined[total_a][total_b] += ht_prob * sh_prob
    return normalize_matrix(combined)
