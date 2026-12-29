from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .competition_profiles import load_competition_profile
from .io import write_json_new
from .metrics import aggregate_metrics


RESULT_KEYS = ("team_a_win", "draw", "team_b_win")
METRIC_KEYS = (
    "log_loss",
    "brier_score",
    "ranked_probability_score",
    "scoreline_nll",
    "goal_mae",
    "half_goal_mae",
    "high_score_mass",
)
CALIBRATION_BIN_COUNT = 5


class PerformanceMonitoringError(ValueError):
    """Raised when archived evaluations are not safe to aggregate."""


def build_performance_monitor(
    *,
    profile_id: str,
    evaluations_dir: str | Path,
    output_path: str | Path,
    minimum_fixtures: int = 30,
) -> dict[str, Any]:
    """Build one immutable, profile-isolated report from verified snapshot evaluations."""
    load_competition_profile(profile_id)
    source_dir = Path(evaluations_dir)
    target = Path(output_path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite performance monitor: {target}")
    if minimum_fixtures < 1:
        raise PerformanceMonitoringError("minimum_fixtures must be at least one.")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Evaluation directory does not exist: {source_dir}")

    records: list[dict[str, Any]] = []
    for path in sorted(source_dir.glob("*.json")):
        raw = _read_json(path, "Evaluation report")
        if raw.get("record_type") != "prediction_archive_evaluation":
            continue
        records.append(_verified_evaluation_record(path, raw, profile_id))
    if not records:
        raise PerformanceMonitoringError("No prediction archive evaluations were found for monitoring.")

    seen_snapshot_hashes: set[str] = set()
    seen_fixture_keys: set[str] = set()
    metric_rows: list[dict[str, float]] = []
    evaluated_fixtures: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    for record in records:
        snapshot_sha256 = record["snapshot_sha256"]
        if snapshot_sha256 in seen_snapshot_hashes:
            raise PerformanceMonitoringError(
                f"Snapshot {record['snapshot_id']} appears in more than one evaluation report."
            )
        seen_snapshot_hashes.add(snapshot_sha256)
        source_records.append(record["source"])
        for item in record["fixtures"]:
            fixture_key = item["fixture_key"]
            if fixture_key in seen_fixture_keys:
                raise PerformanceMonitoringError(
                    f"Fixture {fixture_key} appears in more than one evaluation report."
                )
            seen_fixture_keys.add(fixture_key)
            metric_rows.append(item["metrics"])
            evaluated_fixtures.append(item)

    monitoring = _monitoring_summary(
        evaluated_fixtures,
        metric_rows,
        independent_snapshot_count=len(seen_snapshot_hashes),
    )
    report = {
        "schema_version": 1,
        "record_type": "prediction_performance_monitor",
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "competition_id": profile_id,
        "result_scope": "ft90",
        "source_evaluations": sorted(source_records, key=_source_sort_key),
        "monitoring": monitoring,
        "calibration": _calibration_summary(evaluated_fixtures),
        "upgrade_gate": _upgrade_gate(
            matches_evaluated=monitoring["matches_evaluated"],
            independent_snapshot_count=monitoring["independent_snapshot_count"],
            minimum_fixtures=minimum_fixtures,
        ),
        "validation": {
            "profile_isolation": True,
            "referenced_snapshot_sha256_verified": True,
            "evaluation_metrics_recomputed": True,
            "duplicate_snapshots_rejected": True,
            "duplicate_fixtures_rejected": True,
            "existing_outputs_refused": True,
            "automatic_model_upgrade_forbidden": True,
        },
    }
    write_json_new(target, report)
    return report


def _verified_evaluation_record(
    path: Path,
    evaluation: dict[str, Any],
    profile_id: str,
) -> dict[str, Any]:
    if evaluation.get("schema_version") != 1:
        raise PerformanceMonitoringError(f"Evaluation report is not schema version 1: {path}")
    if evaluation.get("competition_id") != profile_id:
        raise PerformanceMonitoringError(
            f"Evaluation report does not belong to the selected profile {profile_id!r}: {path}"
        )
    evaluation_id = _required_identifier(evaluation.get("evaluation_id"), "Evaluation ID")
    snapshot_ref = evaluation.get("snapshot")
    items = evaluation.get("evaluations")
    if not isinstance(snapshot_ref, dict) or not isinstance(items, list) or not items:
        raise PerformanceMonitoringError(f"Evaluation report is missing snapshot or fixture data: {path}")
    if snapshot_ref.get("fixture_count") != len(items):
        raise PerformanceMonitoringError(f"Evaluation report fixture count does not match its entries: {path}")

    snapshot_path = Path(str(snapshot_ref.get("path", "")))
    snapshot = _read_json(snapshot_path, "Referenced prediction snapshot")
    snapshot_sha256 = _sha256_file(snapshot_path)
    if snapshot_ref.get("sha256") != snapshot_sha256:
        raise PerformanceMonitoringError(f"Referenced prediction snapshot SHA-256 does not match: {path}")
    snapshot_id = _required_identifier(snapshot_ref.get("snapshot_id"), "Snapshot ID")
    if snapshot.get("schema_version") != 1 or snapshot.get("record_type") != "prediction_snapshot":
        raise PerformanceMonitoringError(f"Referenced record is not a version 1 prediction snapshot: {path}")
    if snapshot.get("competition_id") != profile_id or snapshot.get("snapshot_id") != snapshot_id:
        raise PerformanceMonitoringError(f"Evaluation snapshot identity does not match its referenced snapshot: {path}")

    snapshot_predictions = _snapshot_prediction_index(snapshot, path)
    model_type = _snapshot_model_type(snapshot, path)
    fixtures = [
        _verified_evaluated_fixture(
            item,
            snapshot_predictions=snapshot_predictions,
            profile_id=profile_id,
            model_type=model_type,
            path=path,
        )
        for item in items
    ]
    if len({item["fixture_key"] for item in fixtures}) != len(fixtures):
        raise PerformanceMonitoringError(f"Evaluation report has duplicate fixture keys: {path}")

    return {
        "snapshot_id": snapshot_id,
        "snapshot_sha256": snapshot_sha256,
        "source": {
            "path": str(path.resolve()),
            "sha256": _sha256_file(path),
            "evaluation_id": evaluation_id,
            "snapshot_id": snapshot_id,
            "snapshot_sha256": snapshot_sha256,
            "snapshot_as_of_utc": snapshot_ref.get("as_of_utc"),
            "fixture_count": len(fixtures),
        },
        "fixtures": fixtures,
    }


def _snapshot_prediction_index(snapshot: dict[str, Any], path: Path) -> dict[str, dict[str, Any]]:
    predictions = snapshot.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise PerformanceMonitoringError(f"Prediction snapshot has no predictions: {path}")
    indexed: dict[str, dict[str, Any]] = {}
    for item in predictions:
        if not isinstance(item, dict):
            raise PerformanceMonitoringError(f"Prediction snapshot contains an invalid prediction: {path}")
        fixture_key = _required_identifier(item.get("fixture_key"), "Fixture key")
        if fixture_key in indexed:
            raise PerformanceMonitoringError(f"Prediction snapshot has duplicate fixture keys: {path}")
        indexed[fixture_key] = item
    return indexed


def _verified_evaluated_fixture(
    item: object,
    *,
    snapshot_predictions: dict[str, dict[str, Any]],
    profile_id: str,
    model_type: str,
    path: Path,
) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise PerformanceMonitoringError(f"Evaluation entry is invalid: {path}")
    fixture_key = _required_identifier(item.get("fixture_key"), "Fixture key")
    snapshot_item = snapshot_predictions.get(fixture_key)
    if snapshot_item is None:
        raise PerformanceMonitoringError(f"Evaluation fixture is absent from its referenced snapshot: {path}")
    fixture = item.get("fixture")
    prediction = item.get("prediction")
    if fixture != snapshot_item.get("fixture") or prediction != snapshot_item.get("prediction"):
        raise PerformanceMonitoringError(f"Evaluation fixture or prediction differs from its snapshot: {path}")
    if not isinstance(fixture, dict) or fixture.get("competition_id") != profile_id:
        raise PerformanceMonitoringError(f"Evaluation fixture crosses the selected profile boundary: {path}")
    actual = _validated_actual(item.get("actual"), path)
    probabilities, score_probs, expected, top_scorelines = _validated_prediction(prediction, path)
    actual_result = _result_key(actual["ft_a"], actual["ft_b"])
    if actual["result"] != actual_result:
        raise PerformanceMonitoringError(f"Evaluation actual result label is inconsistent: {path}")
    predicted_result = max(probabilities, key=probabilities.get)
    if item.get("predicted_result") != predicted_result:
        raise PerformanceMonitoringError(f"Evaluation predicted result label is inconsistent: {path}")
    recomputed_metrics = _fixture_metrics(
        result_probs=probabilities,
        score_probs=score_probs,
        expected=expected,
        actual=actual,
    )
    _validate_metric_row(item.get("metrics"), recomputed_metrics, path)
    return {
        "fixture_key": fixture_key,
        "actual": actual,
        "predicted_result": predicted_result,
        "top_scorelines": top_scorelines,
        "result_probs": probabilities,
        "model_type": model_type,
        "model_version": _model_version(prediction),
        "metrics": recomputed_metrics,
    }


def _validated_actual(value: object, path: Path) -> dict[str, int | str]:
    if not isinstance(value, dict) or value.get("result_scope") != "ft90":
        raise PerformanceMonitoringError(f"Evaluation actual result is not ft90: {path}")
    scores = {key: value.get(key) for key in ("ht_a", "ht_b", "ft_a", "ft_b")}
    if any(not isinstance(goal, int) or isinstance(goal, bool) or goal < 0 or goal > 10 for goal in scores.values()):
        raise PerformanceMonitoringError(f"Evaluation actual goals are invalid: {path}")
    if scores["ht_a"] > scores["ft_a"] or scores["ht_b"] > scores["ft_b"]:
        raise PerformanceMonitoringError(f"Evaluation half-time goals exceed ft90 goals: {path}")
    return {
        "result_scope": "ft90",
        "ht_a": scores["ht_a"],
        "ht_b": scores["ht_b"],
        "ft_a": scores["ft_a"],
        "ft_b": scores["ft_b"],
        "result": value.get("result"),
    }


def _validated_prediction(
    value: object,
    path: Path,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], list[dict[str, Any]]]:
    if not isinstance(value, dict):
        raise PerformanceMonitoringError(f"Evaluation prediction is invalid: {path}")
    result_probs = _probability_map(value.get("ft90_result_probs"), "FT90 result probabilities", path)
    if set(result_probs) != set(RESULT_KEYS) or not math.isclose(sum(result_probs.values()), 1.0, abs_tol=1e-8):
        raise PerformanceMonitoringError(f"Evaluation FT90 result probabilities are invalid: {path}")
    score_probs = _score_probability_map(value.get("ft90_score_probs"), path)
    expected = _expected_goals(value.get("expected_goals"), path)
    top_scorelines = value.get("top_scorelines")
    if not isinstance(top_scorelines, list) or not top_scorelines:
        raise PerformanceMonitoringError(f"Evaluation top scorelines are invalid: {path}")
    if any(not isinstance(row, dict) or not isinstance(row.get("score"), str) for row in top_scorelines):
        raise PerformanceMonitoringError(f"Evaluation top scorelines are invalid: {path}")
    return result_probs, score_probs, expected, top_scorelines


def _probability_map(value: object, label: str, path: Path) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise PerformanceMonitoringError(f"{label} are invalid: {path}")
    parsed: dict[str, float] = {}
    for key, probability in value.items():
        if not isinstance(key, str) or not _is_finite_number(probability) or probability < 0.0 or probability > 1.0:
            raise PerformanceMonitoringError(f"{label} are invalid: {path}")
        parsed[key] = float(probability)
    return parsed


def _score_probability_map(value: object, path: Path) -> dict[str, float]:
    parsed = _probability_map(value, "FT90 score probabilities", path)
    for score in parsed:
        parts = score.split("-")
        if len(parts) != 2 or any(not part.isdigit() for part in parts):
            raise PerformanceMonitoringError(f"Evaluation FT90 score probabilities contain an invalid score: {path}")
    return parsed


def _expected_goals(value: object, path: Path) -> dict[str, float]:
    required = {
        "team_a_ht",
        "team_b_ht",
        "team_a_second_half",
        "team_b_second_half",
        "team_a_ft90",
        "team_b_ft90",
    }
    if not isinstance(value, dict) or not required <= set(value):
        raise PerformanceMonitoringError(f"Evaluation expected goals are incomplete: {path}")
    parsed = {key: value[key] for key in required}
    if any(not _is_finite_number(item) or item < 0.0 for item in parsed.values()):
        raise PerformanceMonitoringError(f"Evaluation expected goals are invalid: {path}")
    return {key: float(item) for key, item in parsed.items()}


def _fixture_metrics(
    *,
    result_probs: dict[str, float],
    score_probs: dict[str, float],
    expected: dict[str, float],
    actual: dict[str, int | str],
) -> dict[str, float]:
    actual_result = str(actual["result"])
    score = f"{actual['ft_a']}-{actual['ft_b']}"
    log = lambda probability: -math.log(max(probability, 1e-12))
    brier = sum(
        (result_probs[key] - (1.0 if key == actual_result else 0.0)) ** 2
        for key in RESULT_KEYS
    )
    cumulative_probability = 0.0
    cumulative_actual = 0.0
    rps = 0.0
    for key in RESULT_KEYS[:-1]:
        cumulative_probability += result_probs[key]
        cumulative_actual += 1.0 if key == actual_result else 0.0
        rps += (cumulative_probability - cumulative_actual) ** 2
    first_half_mae = (
        abs(expected["team_a_ht"] - int(actual["ht_a"]))
        + abs(expected["team_b_ht"] - int(actual["ht_b"]))
    ) / 2.0
    second_half_mae = (
        abs(expected["team_a_second_half"] - (int(actual["ft_a"]) - int(actual["ht_a"])))
        + abs(expected["team_b_second_half"] - (int(actual["ft_b"]) - int(actual["ht_b"])))
    ) / 2.0
    return {
        "log_loss": log(result_probs[actual_result]),
        "brier_score": brier,
        "ranked_probability_score": rps / (len(RESULT_KEYS) - 1),
        "scoreline_nll": log(score_probs.get(score, 0.0)),
        "goal_mae": (
            abs(expected["team_a_ft90"] - int(actual["ft_a"]))
            + abs(expected["team_b_ft90"] - int(actual["ft_b"]))
        ) / 2.0,
        "half_goal_mae": (first_half_mae + second_half_mae) / 2.0,
        "high_score_mass": sum(
            probability
            for scoreline, probability in score_probs.items()
            if sum(int(part) for part in scoreline.split("-")) >= 5
        ),
    }


def _validate_metric_row(value: object, expected: dict[str, float], path: Path) -> None:
    if not isinstance(value, dict) or set(value) != set(METRIC_KEYS):
        raise PerformanceMonitoringError(f"Evaluation metrics are incomplete: {path}")
    for key, expected_value in expected.items():
        observed = value.get(key)
        if not _is_finite_number(observed) or not math.isclose(float(observed), expected_value, abs_tol=1e-12):
            raise PerformanceMonitoringError(f"Evaluation metric {key} does not match its frozen prediction: {path}")


def _monitoring_summary(
    fixtures: list[dict[str, Any]],
    metric_rows: list[dict[str, float]],
    *,
    independent_snapshot_count: int,
) -> dict[str, Any]:
    outcome_summary = _outcome_summary(fixtures)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for fixture in fixtures:
        groups[(fixture["model_type"], fixture["model_version"])].append(fixture)
    model_groups = []
    for (model_type, model_version), group in sorted(groups.items()):
        model_groups.append(
            {
                "model_type": model_type,
                "model_version": model_version,
                "matches_evaluated": len(group),
                "metrics": aggregate_metrics([item["metrics"] for item in group]),
                "outcome_summary": _outcome_summary(group),
            }
        )
    return {
        "matches_evaluated": len(fixtures),
        "independent_snapshot_count": independent_snapshot_count,
        "metrics": aggregate_metrics(metric_rows),
        "outcome_summary": outcome_summary,
        "model_groups": model_groups,
    }


def _outcome_summary(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    actual_counts: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    exact_score_hits = 0
    top4_score_hits = 0
    result_hits = 0
    for item in fixtures:
        actual = item["actual"]
        actual_score = f"{actual['ft_a']}-{actual['ft_b']}"
        top_scorelines = item["top_scorelines"]
        exact_score_hits += top_scorelines[0]["score"] == actual_score
        top4_score_hits += any(row["score"] == actual_score for row in top_scorelines[:4])
        actual_counts[str(actual["result"])] += 1
        predicted_counts[item["predicted_result"]] += 1
        result_hits += item["predicted_result"] == actual["result"]
    count = len(fixtures)
    return {
        "exact_score_hits": exact_score_hits,
        "top4_score_hits": top4_score_hits,
        "result_hits": result_hits,
        "result_accuracy": result_hits / count,
        "actual_result_counts": {key: actual_counts[key] for key in RESULT_KEYS},
        "predicted_result_counts": {key: predicted_counts[key] for key in RESULT_KEYS},
    }


def _calibration_summary(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    observations = [
        (item["result_probs"][key], 1.0 if item["actual"]["result"] == key else 0.0)
        for item in fixtures
        for key in RESULT_KEYS
    ]
    bins = []
    for index in range(CALIBRATION_BIN_COUNT):
        lower = index / CALIBRATION_BIN_COUNT
        upper = (index + 1) / CALIBRATION_BIN_COUNT
        includes_upper = index == CALIBRATION_BIN_COUNT - 1
        values = [
            observation
            for observation in observations
            if lower <= observation[0] and (observation[0] <= upper if includes_upper else observation[0] < upper)
        ]
        if values:
            mean_probability = sum(value[0] for value in values) / len(values)
            observed_frequency = sum(value[1] for value in values) / len(values)
            absolute_gap: float | None = abs(mean_probability - observed_frequency)
        else:
            mean_probability = None
            observed_frequency = None
            absolute_gap = None
        bins.append(
            {
                "lower_inclusive": lower,
                "upper_inclusive": includes_upper,
                "upper": upper,
                "prediction_count": len(values),
                "mean_predicted_probability": mean_probability,
                "observed_frequency": observed_frequency,
                "absolute_gap": absolute_gap,
            }
        )
    return {
        "result_scope": "ft90",
        "class_order": list(RESULT_KEYS),
        "observation_count": len(observations),
        "bins": bins,
    }


def _upgrade_gate(
    *,
    matches_evaluated: int,
    independent_snapshot_count: int,
    minimum_fixtures: int,
) -> dict[str, Any]:
    minimum_sample_reached = matches_evaluated >= minimum_fixtures
    return {
        "minimum_independent_fixtures": minimum_fixtures,
        "evaluated_fixtures": matches_evaluated,
        "independent_snapshot_count": independent_snapshot_count,
        "minimum_sample_reached": minimum_sample_reached,
        "automatic_model_upgrade_allowed": False,
        "status": (
            "independent_candidate_comparison_required"
            if minimum_sample_reached
            else "insufficient_independent_evidence"
        ),
        "required_before_model_upgrade": [
            "A pre-declared candidate and matched control comparison.",
            "An independent time-forward evaluation window not used for parameter selection.",
            "Stable improvement on the selected profile's primary metrics.",
        ],
    }


def _snapshot_model_type(snapshot: dict[str, Any], path: Path) -> str:
    strategy = snapshot.get("model_strategy")
    if not isinstance(strategy, dict) or not isinstance(strategy.get("model_type"), str):
        raise PerformanceMonitoringError(f"Prediction snapshot model strategy is invalid: {path}")
    return strategy["model_type"]


def _model_version(prediction: object) -> str:
    if not isinstance(prediction, dict):
        return "unknown"
    return str(prediction.get("model_version", "unknown"))


def _result_key(ft_a: int, ft_b: int) -> str:
    if ft_a > ft_b:
        return "team_a_win"
    if ft_a == ft_b:
        return "draw"
    return "team_b_win"


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise PerformanceMonitoringError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise PerformanceMonitoringError(f"{label} must be a JSON object: {path}")
    return value


def _required_identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise PerformanceMonitoringError(f"{label} is missing or invalid.")
    return value


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_sort_key(source: dict[str, Any]) -> tuple[str, str]:
    return str(source.get("snapshot_as_of_utc") or ""), str(source["evaluation_id"])


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
