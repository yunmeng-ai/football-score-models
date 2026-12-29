from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from wc90.cli import main
from wc90.monitoring import PerformanceMonitoringError, build_performance_monitor


def _prediction() -> dict[str, object]:
    return {
        "ft90_result_probs": {
            "team_a_win": 0.5,
            "draw": 0.3,
            "team_b_win": 0.2,
        },
        "ft90_score_probs": {
            "1-0": 0.4,
            "0-0": 0.2,
            "0-1": 0.1,
            "1-1": 0.1,
            "2-0": 0.1,
            "0-2": 0.05,
            "2-1": 0.025,
            "1-2": 0.025,
        },
        "expected_goals": {
            "team_a_ht": 0.5,
            "team_b_ht": 0.2,
            "team_a_second_half": 0.5,
            "team_b_second_half": 0.4,
            "team_a_ft90": 1.0,
            "team_b_ft90": 0.6,
        },
        "top_scorelines": [
            {"score": "1-0", "probability": 0.4},
            {"score": "0-0", "probability": 0.2},
            {"score": "0-1", "probability": 0.1},
            {"score": "1-1", "probability": 0.1},
        ],
        "model_version": "venue-split-poisson-0.1.0",
    }


def _metrics(prediction: dict[str, object], *, ht_a: int, ht_b: int, ft_a: int, ft_b: int) -> dict[str, float]:
    result = "team_a_win" if ft_a > ft_b else "draw" if ft_a == ft_b else "team_b_win"
    result_probs = prediction["ft90_result_probs"]
    score_probs = prediction["ft90_score_probs"]
    expected = prediction["expected_goals"]
    assert isinstance(result_probs, dict)
    assert isinstance(score_probs, dict)
    assert isinstance(expected, dict)
    brier = sum((float(result_probs[key]) - (1.0 if key == result else 0.0)) ** 2 for key in result_probs)
    cumulative = 0.0
    actual_cumulative = 0.0
    rps = 0.0
    for key in ("team_a_win", "draw"):
        cumulative += float(result_probs[key])
        actual_cumulative += 1.0 if key == result else 0.0
        rps += (cumulative - actual_cumulative) ** 2
    high_score_mass = sum(
        probability
        for score, probability in score_probs.items()
        if sum(int(part) for part in score.split("-")) >= 5
    )
    first_half_mae = (abs(float(expected["team_a_ht"]) - ht_a) + abs(float(expected["team_b_ht"]) - ht_b)) / 2.0
    second_half_mae = (
        abs(float(expected["team_a_second_half"]) - (ft_a - ht_a))
        + abs(float(expected["team_b_second_half"]) - (ft_b - ht_b))
    ) / 2.0
    return {
        "log_loss": -math.log(float(result_probs[result])),
        "brier_score": brier,
        "ranked_probability_score": rps / 2.0,
        "scoreline_nll": -math.log(float(score_probs[f"{ft_a}-{ft_b}"])),
        "goal_mae": (abs(float(expected["team_a_ft90"]) - ft_a) + abs(float(expected["team_b_ft90"]) - ft_b)) / 2.0,
        "half_goal_mae": (first_half_mae + second_half_mae) / 2.0,
        "high_score_mass": high_score_mass,
    }


def _write_evaluation(
    directory: Path,
    *,
    evaluation_id: str,
    fixture_key: str,
    competition_id: str = "k_league_1",
    kickoff_utc: str = "2026-07-22T10:30:00Z",
    ht_a: int = 1,
    ht_b: int = 0,
    ft_a: int = 1,
    ft_b: int = 0,
) -> Path:
    prediction = _prediction()
    fixture = {
        "competition_id": competition_id,
        "team_a_id": f"home-{fixture_key}",
        "team_b_id": f"away-{fixture_key}",
        "kickoff_utc": kickoff_utc,
    }
    snapshot_path = directory / f"snapshot-{evaluation_id}.json"
    snapshot = {
        "schema_version": 1,
        "record_type": "prediction_snapshot",
        "snapshot_id": f"snapshot-{evaluation_id}",
        "competition_id": competition_id,
        "as_of_utc": "2026-07-22T07:00:00Z",
        "model_strategy": {"model_type": "venue_split_poisson"},
        "model_config": {"max_goals": 7},
        "predictions": [
            {
                "fixture_key": fixture_key,
                "fixture": fixture,
                "prediction": prediction,
            }
        ],
    }
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    metrics = _metrics(prediction, ht_a=ht_a, ht_b=ht_b, ft_a=ft_a, ft_b=ft_b)
    actual_result = "team_a_win" if ft_a > ft_b else "draw" if ft_a == ft_b else "team_b_win"
    evaluation = {
        "schema_version": 1,
        "record_type": "prediction_archive_evaluation",
        "evaluation_id": evaluation_id,
        "competition_id": competition_id,
        "snapshot": {
            "path": str(snapshot_path),
            "snapshot_id": snapshot["snapshot_id"],
            "sha256": snapshot_sha256,
            "fixture_count": 1,
            "as_of_utc": snapshot["as_of_utc"],
            "model_strategy": snapshot["model_strategy"],
            "model_config": snapshot["model_config"],
        },
        "metrics": metrics,
        "outcome_summary": {
            "matches_evaluated": 1,
            "exact_score_hits": 1,
            "top4_score_hits": 1,
            "result_hits": 1,
            "result_accuracy": 1.0,
            "actual_result_counts": {"team_a_win": 1, "draw": 0, "team_b_win": 0},
            "predicted_result_counts": {"team_a_win": 1, "draw": 0, "team_b_win": 0},
        },
        "evaluations": [
            {
                "fixture_key": fixture_key,
                "fixture": fixture,
                "prediction": prediction,
                "actual": {
                    "result_scope": "ft90",
                    "ht_a": ht_a,
                    "ht_b": ht_b,
                    "ft_a": ft_a,
                    "ft_b": ft_b,
                    "result": actual_result,
                },
                "predicted_result": "team_a_win",
                "metrics": metrics,
            }
        ],
    }
    path = directory / f"{evaluation_id}.json"
    path.write_text(json.dumps(evaluation), encoding="utf-8")
    return path


def test_performance_monitor_aggregates_verified_evaluations_and_stays_monitoring_only(tmp_path):
    evaluations_dir = tmp_path / "evaluations"
    evaluations_dir.mkdir()
    _write_evaluation(evaluations_dir, evaluation_id="evaluation-a", fixture_key="fixture-a")
    _write_evaluation(
        evaluations_dir,
        evaluation_id="evaluation-b",
        fixture_key="fixture-b",
        kickoff_utc="2026-07-23T10:30:00Z",
        ht_a=0,
        ht_b=0,
        ft_a=0,
        ft_b=1,
    )
    output_path = tmp_path / "monitor.json"

    report = build_performance_monitor(
        profile_id="k_league_1",
        evaluations_dir=evaluations_dir,
        output_path=output_path,
        minimum_fixtures=2,
    )

    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    assert report["record_type"] == "prediction_performance_monitor"
    assert report["monitoring"]["matches_evaluated"] == 2
    assert report["monitoring"]["independent_snapshot_count"] == 2
    assert report["monitoring"]["outcome_summary"]["result_hits"] == 1
    assert report["upgrade_gate"]["minimum_sample_reached"] is True
    assert report["upgrade_gate"]["automatic_model_upgrade_allowed"] is False
    assert report["upgrade_gate"]["status"] == "independent_candidate_comparison_required"
    assert len(report["calibration"]["bins"]) == 5

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_performance_monitor(
            profile_id="k_league_1",
            evaluations_dir=evaluations_dir,
            output_path=output_path,
            minimum_fixtures=2,
        )


def test_performance_monitor_rejects_cross_competition_reports(tmp_path):
    evaluations_dir = tmp_path / "evaluations"
    evaluations_dir.mkdir()
    _write_evaluation(evaluations_dir, evaluation_id="k1", fixture_key="fixture-k1")
    _write_evaluation(
        evaluations_dir,
        evaluation_id="brazil",
        fixture_key="fixture-brazil",
        competition_id="brazil_serie_a",
    )

    with pytest.raises(PerformanceMonitoringError, match="does not belong to the selected profile"):
        build_performance_monitor(
            profile_id="k_league_1",
            evaluations_dir=evaluations_dir,
            output_path=tmp_path / "monitor.json",
        )


def test_performance_monitor_rejects_a_tampered_evaluation_metric(tmp_path):
    evaluations_dir = tmp_path / "evaluations"
    evaluations_dir.mkdir()
    evaluation_path = _write_evaluation(evaluations_dir, evaluation_id="tampered", fixture_key="fixture-a")
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["evaluations"][0]["metrics"]["log_loss"] = 999.0
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")

    with pytest.raises(PerformanceMonitoringError, match="metric log_loss does not match"):
        build_performance_monitor(
            profile_id="k_league_1",
            evaluations_dir=evaluations_dir,
            output_path=tmp_path / "monitor.json",
        )


def test_cli_monitor_performance_writes_an_immutable_report(tmp_path):
    evaluations_dir = tmp_path / "evaluations"
    evaluations_dir.mkdir()
    _write_evaluation(evaluations_dir, evaluation_id="cli", fixture_key="fixture-cli")
    output_path = tmp_path / "monitor.json"

    assert (
        main(
            [
                "monitor-performance",
                "--profile",
                "k_league_1",
                "--evaluations-dir",
                str(evaluations_dir),
                "--output",
                str(output_path),
                "--minimum-fixtures",
                "1",
            ]
        )
        == 0
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["monitoring"]["matches_evaluated"] == 1
    assert report["upgrade_gate"]["status"] == "independent_candidate_comparison_required"
