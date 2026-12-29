from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from wc90.backtest import rolling_backtest
from wc90.cli import main
from wc90.io import read_fixtures, read_matches
from wc90.model import DixonColesModel, ModelConfig


def assert_close(value: float, target: float = 1.0, tolerance: float = 1e-8) -> None:
    if abs(value - target) > tolerance:
        raise AssertionError(f"Expected {value} to be within {tolerance} of {target}.")


def main_smoke() -> int:
    matches = read_matches(ROOT / "data/raw/sample_matches.csv")
    fixtures = read_fixtures(ROOT / "data/fixtures/sample_2026_fixtures.csv")
    model = DixonColesModel(ModelConfig(max_goals=7)).fit(matches)
    prediction = model.predict(fixtures[0])

    assert prediction.ht_score_probs
    assert prediction.second_half_score_probs
    assert prediction.ft90_score_probs
    assert prediction.top_scorelines
    assert_close(sum(prediction.ft90_result_probs.as_dict().values()))

    backtest_report = rolling_backtest(matches, min_train_matches=8)
    if backtest_report["matches_evaluated"] <= 0:
        raise AssertionError("Backtest did not evaluate any matches.")

    output_dir = ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_json = output_dir / "sample_predictions.json"
    predictions_csv = output_dir / "sample_predictions.csv"
    backtest_json = output_dir / "sample_backtest.json"

    predict_code = main(
        [
            "predict",
            "--matches",
            str(ROOT / "data/raw/sample_matches.csv"),
            "--fixtures",
            str(ROOT / "data/fixtures/sample_2026_fixtures.csv"),
            "--output",
            str(predictions_json),
            "--csv-output",
            str(predictions_csv),
        ]
    )
    backtest_code = main(
        [
            "backtest",
            "--matches",
            str(ROOT / "data/raw/sample_matches.csv"),
            "--output",
            str(backtest_json),
            "--min-train-matches",
            "8",
        ]
    )
    if predict_code != 0 or backtest_code != 0:
        raise AssertionError("CLI command returned non-zero status.")

    payload = json.loads(predictions_json.read_text(encoding="utf-8"))
    report = json.loads(backtest_json.read_text(encoding="utf-8"))
    if len(payload) != len(fixtures):
        raise AssertionError("Prediction output row count does not match fixtures.")
    if "dixon_coles" not in report["metrics"]:
        raise AssertionError("Backtest report is missing Dixon-Coles metrics.")

    print("SMOKE_CHECK_OK")
    print(f"predictions_json={predictions_json}")
    print(f"predictions_csv={predictions_csv}")
    print(f"backtest_json={backtest_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_smoke())
