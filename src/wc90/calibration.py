from __future__ import annotations

from .probability import normalize_matrix, result_probabilities


def implied_probs_from_decimal_odds(
    odds_a: float | None,
    odds_draw: float | None,
    odds_b: float | None,
) -> tuple[float, float, float] | None:
    if not odds_a or not odds_draw or not odds_b:
        return None
    if min(odds_a, odds_draw, odds_b) <= 1.0:
        return None
    raw = [1.0 / odds_a, 1.0 / odds_draw, 1.0 / odds_b]
    total = sum(raw)
    return raw[0] / total, raw[1] / total, raw[2] / total


def calibrate_matrix_to_result_probs(
    matrix: list[list[float]],
    target_probs: tuple[float, float, float] | None,
    blend: float = 0.35,
) -> list[list[float]]:
    if target_probs is None:
        return matrix

    current = result_probabilities(matrix)
    blended = (
        (1.0 - blend) * current.team_a_win + blend * target_probs[0],
        (1.0 - blend) * current.draw + blend * target_probs[1],
        (1.0 - blend) * current.team_b_win + blend * target_probs[2],
    )
    current_values = (current.team_a_win, current.draw, current.team_b_win)
    scale = [
        blended[i] / max(current_values[i], 1e-9)
        for i in range(3)
    ]

    calibrated: list[list[float]] = []
    for a_goals, row in enumerate(matrix):
        out_row = []
        for b_goals, prob in enumerate(row):
            if a_goals > b_goals:
                out_row.append(prob * scale[0])
            elif a_goals == b_goals:
                out_row.append(prob * scale[1])
            else:
                out_row.append(prob * scale[2])
        calibrated.append(out_row)
    return normalize_matrix(calibrated)
