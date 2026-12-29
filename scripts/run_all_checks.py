from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wc90.backtest import rolling_backtest
from wc90.calibration import calibrate_matrix_to_result_probs, implied_probs_from_decimal_odds
from wc90.io import read_fixtures, read_matches
from wc90.model import DixonColesModel, ModelConfig
from wc90.probability import (
    convolve_score_matrices,
    dixon_coles_adjusted_matrix,
    independent_score_matrix,
    result_probabilities,
)
from wc90.schemas import TeamMatchRecord
from wc90.validation import DataValidationError, validate_matches


def assert_close(value: float, target: float = 1.0, tolerance: float = 1e-8) -> None:
    if abs(value - target) > tolerance:
        raise AssertionError(f"{value} is not within {tolerance} of {target}.")


def check_probability_math() -> None:
    matrix = independent_score_matrix(1.4, 0.9, 7)
    assert_close(sum(sum(row) for row in matrix))
    dc_matrix = dixon_coles_adjusted_matrix(1.2, 1.1, -0.08, 7)
    assert_close(sum(sum(row) for row in dc_matrix))
    combined = convolve_score_matrices(matrix, dc_matrix, 7)
    assert_close(sum(sum(row) for row in combined))

    before = result_probabilities(matrix)
    target = implied_probs_from_decimal_odds(1.5, 4.0, 7.0)
    calibrated = calibrate_matrix_to_result_probs(matrix, target, blend=0.5)
    after = result_probabilities(calibrated)
    if after.team_a_win <= before.team_a_win:
        raise AssertionError("Odds calibration did not move team_a_win upward.")
    assert_close(after.team_a_win + after.draw + after.team_b_win)


def check_validation() -> None:
    bad = [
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
    try:
        validate_matches(bad)
    except DataValidationError:
        pass
    else:
        raise AssertionError("Validation failed to reject HT > FT.")


def check_model_and_backtest() -> None:
    matches = read_matches(ROOT / "data/raw/sample_matches.csv")
    fixtures = read_fixtures(ROOT / "data/fixtures/sample_2026_fixtures.csv")
    model = DixonColesModel(ModelConfig(max_goals=7)).fit(matches)
    prediction = model.predict(fixtures[0])
    if not prediction.ht_score_probs or not prediction.second_half_score_probs:
        raise AssertionError("Prediction is missing half-level score probabilities.")
    if not prediction.ft90_score_probs or not prediction.top_scorelines:
        raise AssertionError("Prediction is missing FT90 score probabilities.")
    assert_close(sum(prediction.ft90_result_probs.as_dict().values()))

    report = rolling_backtest(matches, min_train_matches=8)
    for model_name in ["poisson_baseline", "dixon_coles"]:
        metrics = report["metrics"][model_name]
        for key in ["log_loss", "brier_score", "ranked_probability_score", "scoreline_nll", "goal_mae"]:
            if key not in metrics:
                raise AssertionError(f"Missing metric {model_name}.{key}.")
            if metrics[key] < 0:
                raise AssertionError(f"Metric {model_name}.{key} is negative.")
    acceptance = report["acceptance"]
    for key in ["strictly_beats_baseline", "high_score_mass_gate", "half_model_gate", "production_ready"]:
        if key not in acceptance:
            raise AssertionError(f"Missing acceptance gate {key}.")


def check_cli() -> None:
    output_dir = ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    commands = [
        [
            sys.executable,
            "-m",
            "wc90.cli",
            "predict",
            "--matches",
            str(ROOT / "data/raw/sample_matches.csv"),
            "--fixtures",
            str(ROOT / "data/fixtures/sample_2026_fixtures.csv"),
            "--output",
            str(output_dir / "sample_predictions.json"),
            "--csv-output",
            str(output_dir / "sample_predictions.csv"),
        ],
        [
            sys.executable,
            "-m",
            "wc90.cli",
            "backtest",
            "--matches",
            str(ROOT / "data/raw/sample_matches.csv"),
            "--output",
            str(output_dir / "sample_backtest.json"),
            "--min-train-matches",
            "8",
        ],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=False)
        if result.returncode != 0:
            raise AssertionError(result.stderr)

    predictions = json.loads((output_dir / "sample_predictions.json").read_text(encoding="utf-8"))
    backtest = json.loads((output_dir / "sample_backtest.json").read_text(encoding="utf-8"))
    if len(predictions) != 4:
        raise AssertionError("Prediction JSON should contain four sample fixtures.")
    if "dixon_coles" not in backtest["metrics"]:
        raise AssertionError("Backtest JSON is missing dixon_coles metrics.")


def check_notebook_executes() -> None:
    notebook_path = ROOT / "notebooks/world_cup_90min_model.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {"__name__": "__notebook_check__"}
    original_cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, str(notebook_path), "exec"), namespace)
    finally:
        os.chdir(original_cwd)


def main() -> int:
    checks = [
        check_probability_math,
        check_validation,
        check_model_and_backtest,
        check_cli,
        check_notebook_executes,
    ]
    for check in checks:
        check()
        print(f"OK {check.__name__}")
    print("ALL_CHECKS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
