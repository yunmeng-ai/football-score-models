from wc90.calibration import calibrate_matrix_to_result_probs, implied_probs_from_decimal_odds
from wc90.probability import (
    convolve_score_matrices,
    dixon_coles_adjusted_matrix,
    independent_score_matrix,
    result_probabilities,
    three_regime_score_matrix,
)


def test_independent_matrix_is_normalized():
    matrix = independent_score_matrix(1.4, 0.9, 7)
    assert abs(sum(sum(row) for row in matrix) - 1.0) < 1e-9


def test_three_regime_score_matrix_is_normalized():
    matrix = three_regime_score_matrix(
        1.4,
        1.1,
        max_goals=7,
        low_weight=0.20,
        high_weight=0.25,
        low_multiplier=0.65,
    )
    assert abs(sum(sum(row) for row in matrix) - 1.0) < 1e-9
    assert len(matrix) == 8
    assert all(len(row) == 8 for row in matrix)


def test_dixon_coles_keeps_matrix_normalized():
    matrix = dixon_coles_adjusted_matrix(1.2, 1.1, -0.08, 7)
    assert abs(sum(sum(row) for row in matrix) - 1.0) < 1e-9
    assert matrix[0][0] > 0


def test_convolution_combines_halves():
    ht = independent_score_matrix(0.5, 0.4, 7)
    sh = independent_score_matrix(0.8, 0.6, 7)
    ft = convolve_score_matrices(ht, sh, 7)
    assert abs(sum(sum(row) for row in ft) - 1.0) < 1e-9


def test_odds_calibration_moves_result_probability():
    matrix = independent_score_matrix(1.0, 1.0, 7)
    before = result_probabilities(matrix)
    target = implied_probs_from_decimal_odds(1.5, 4.0, 7.0)
    calibrated = calibrate_matrix_to_result_probs(matrix, target, blend=0.5)
    after = result_probabilities(calibrated)
    assert after.team_a_win > before.team_a_win
    assert abs(after.team_a_win + after.draw + after.team_b_win - 1.0) < 1e-9
