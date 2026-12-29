from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .odds_snapshots import (
    FixtureIdentity,
    OddsSnapshot,
    OddsSnapshotValidationError,
    read_odds_snapshots,
)
from .sporttery_history import derive_total_goal_market_features


class MarketMovementValidationError(ValueError):
    """Raised when immutable Sporttery capture artifacts cannot be audited safely."""


_TOTAL_GOAL_THRESHOLDS = (3, 4)
_CALIBRATION_BIN_COUNT = 5
_TIME_FORWARD_WINDOW_COUNT = 3


@dataclass(frozen=True)
class _CapturedFixture:
    capture_dir: Path
    manifest: dict[str, Any]
    snapshot: OddsSnapshot
    secondary_market: dict[str, Any] | None


def discover_sporttery_capture_directories(
    captures_root: str | Path,
    *,
    competition_id: str,
) -> list[Path]:
    """Find immutable Sporttery capture directories for exactly one competition profile."""
    root = Path(captures_root)
    if not root.is_dir():
        raise MarketMovementValidationError(f"Capture root does not exist or is not a directory: {root}")
    target_competition = _required_text(competition_id, "competition_id")
    captures: list[Path] = []
    for manifest_path in sorted(root.rglob("manifest.json")):
        manifest = _read_json_object(manifest_path, "capture manifest")
        if manifest.get("record_type") != "sporttery_fixed_bonus_capture":
            continue
        if manifest.get("competition_id") == target_competition:
            captures.append(manifest_path.parent)
    if not captures:
        raise MarketMovementValidationError(
            f"No Sporttery capture manifests were found for {target_competition}."
        )
    return captures


def build_sporttery_market_movement(
    capture_dirs: Iterable[str | Path],
    *,
    competition_id: str,
    created_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build an auditable, pre-kickoff-only market-movement candidate-feature report.

    The report intentionally contains market observations rather than model adjustments.
    It is suitable for later time-forward validation only after enough fully observed
    pre-match captures and results have accumulated.
    """
    target_competition = _required_text(competition_id, "competition_id")
    created_at = _as_utc(created_at_utc or datetime.now(timezone.utc), "created_at_utc")
    unique_dirs = sorted({Path(path).resolve() for path in capture_dirs}, key=str)
    if not unique_dirs:
        raise MarketMovementValidationError("At least one Sporttery capture directory is required.")

    captured_fixtures: list[_CapturedFixture] = []
    sources: list[dict[str, Any]] = []
    provider: str | None = None
    missing_secondary_identity_count = 0
    for capture_dir in unique_dirs:
        fixtures, source, capture_provider, missing_count = _read_capture(
            capture_dir,
            competition_id=target_competition,
        )
        if provider is None:
            provider = capture_provider
        elif provider != capture_provider:
            raise MarketMovementValidationError(
                "All Sporttery captures in one movement report must use the same provider."
            )
        captured_fixtures.extend(fixtures)
        sources.append(source)
        missing_secondary_identity_count += missing_count

    assert provider is not None
    _reject_duplicate_fixture_captures(captured_fixtures)
    grouped: dict[FixtureIdentity, list[_CapturedFixture]] = {}
    for captured in captured_fixtures:
        grouped.setdefault(captured.snapshot.fixture_identity, []).append(captured)

    fixture_payloads = [
        _summarize_fixture(identity, captures)
        for identity, captures in sorted(grouped.items(), key=lambda item: _fixture_sort_key(item[0]))
    ]
    return {
        "schema_version": 1,
        "record_type": "sporttery_market_movement_summary",
        "created_at_utc": _utc_iso(created_at),
        "competition_id": target_competition,
        "provider": provider,
        "methodology": {
            "pre_kickoff_only": True,
            "one_x_two_probability_method": "normalized_inverse_decimal_odds",
            "total_goals_method": (
                "normalized_inverse_fixed_bonus_by_0_to_6_and_7_plus_categories; "
                "expected_goals_lower_bound_treats_7_plus_as_7"
            ),
            "model_usage": "candidate_features_only_not_accepted_for_prediction",
        },
        "coverage": {
            "capture_count": len(unique_dirs),
            "raw_1x2_snapshot_count": len(captured_fixtures),
            "fixture_count": len(fixture_payloads),
            "secondary_market_without_stable_team_identity_count": missing_secondary_identity_count,
        },
        "sources": sources,
        "fixtures": fixture_payloads,
    }


def evaluate_sporttery_total_goal_candidates(
    market_batch_paths: Iterable[str | Path],
    evaluation_paths: Iterable[str | Path],
    *,
    competition_id: str,
    signal_threshold: float = 0.5,
    minimum_fixtures: int = 150,
    created_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Audit total-goal market proxies against verified archived ft90 outcomes.

    This is deliberately an evaluation layer, not a model adjustment.  It compares
    China Sport Lottery's pre-kickoff 3+ and 4+ total-goal market proxies with the
    frozen scoreline distribution already present in each prediction archive.
    A market record is used only when its raw response, normalized history, capture
    manifest, batch manifest, prediction snapshot, and ft90 result archive all
    verify successfully.
    """
    target_competition = _required_text(competition_id, "competition_id")
    threshold = _probability(signal_threshold, "signal_threshold")
    if minimum_fixtures < 1:
        raise MarketMovementValidationError("minimum_fixtures must be at least one.")
    created_at = _as_utc(created_at_utc or datetime.now(timezone.utc), "created_at_utc")

    market_observations, market_sources = _read_total_goal_market_batches(
        market_batch_paths,
        competition_id=target_competition,
    )
    evaluation_observations, evaluation_sources = _read_verified_total_goal_evaluations(
        evaluation_paths,
        competition_id=target_competition,
    )

    matched: list[dict[str, Any]] = []
    for identity in sorted(set(market_observations) & set(evaluation_observations), key=_fixture_sort_key):
        market = market_observations[identity]
        evaluation = evaluation_observations[identity]
        matched.append(
            {
                "fixture": _fixture_as_dict(identity),
                "actual_total_goals": evaluation["actual_total_goals"],
                "market": market["features"],
                "baseline": evaluation["baseline"],
                "sources": {
                    "market_batch": market["source"],
                    "evaluation": evaluation["source"],
                },
            }
        )

    if not matched:
        raise MarketMovementValidationError(
            "No immutable Sporttery market fixture has a matching verified ft90 evaluation."
        )

    threshold_reports = _total_goal_threshold_reports(matched, signal_threshold=threshold)
    time_forward_validation = _time_forward_total_goal_validation(
        matched,
        signal_threshold=threshold,
        minimum_windows=_TIME_FORWARD_WINDOW_COUNT,
    )

    return {
        "schema_version": 1,
        "record_type": "sporttery_total_goal_candidate_evaluation",
        "created_at_utc": _utc_iso(created_at),
        "competition_id": target_competition,
        "result_scope": "ft90",
        "methodology": {
            "market_probability": "normalized_inverse_fixed_bonus_total_goals_0_to_6_and_7_plus",
            "market_probability_role": "candidate_feature_only_not_a_model_prediction",
            "baseline_probability": "sum_of_the_frozen_prediction_snapshot_scoreline_probabilities",
            "thresholds": [f"{value}+" for value in _TOTAL_GOAL_THRESHOLDS],
            "signal_threshold": threshold,
            "decision_metric": "precision_and_recall_at_the_predeclared_signal_threshold",
            "log_loss_probability_floor": 1e-12,
        },
        "coverage": {
            "market_fixture_count": len(market_observations),
            "verified_evaluation_fixture_count": len(evaluation_observations),
            "matched_fixture_count": len(matched),
            "market_without_evaluation_count": len(set(market_observations) - set(evaluation_observations)),
            "evaluation_without_market_count": len(set(evaluation_observations) - set(market_observations)),
        },
        "sources": {
            "market_batches": market_sources,
            "evaluations": evaluation_sources,
        },
        "thresholds": threshold_reports,
        "time_forward_validation": time_forward_validation,
        "fixtures": matched,
        "upgrade_gate": _total_goal_candidate_upgrade_gate(
            matches_evaluated=len(matched),
            minimum_fixtures=minimum_fixtures,
            threshold_reports=threshold_reports,
            time_forward_validation=time_forward_validation,
        ),
        "validation": {
            "competition_profile_isolation": True,
            "pre_kickoff_market_history_verified": True,
            "market_batch_and_capture_hashes_verified": True,
            "prediction_snapshot_and_result_archive_hashes_verified": True,
            "duplicate_fixture_observations_rejected": True,
            "automatic_model_upgrade_forbidden": True,
        },
    }


def _total_goal_threshold_reports(
    matched: list[dict[str, Any]],
    *,
    signal_threshold: float,
) -> dict[str, dict[str, Any]]:
    """Compare the frozen baseline and market proxy on one chronologically fixed sample."""
    threshold_reports: dict[str, dict[str, Any]] = {}
    for total_goal_threshold in _TOTAL_GOAL_THRESHOLDS:
        rows = [
            {
                "actual": float(item["actual_total_goals"] >= total_goal_threshold),
                "market_probability": float(item["market"][f"p_{total_goal_threshold}_plus_proxy"]),
                "baseline_probability": float(item["baseline"][f"p_{total_goal_threshold}_plus"]),
            }
            for item in matched
        ]
        market_metrics = _binary_goal_metrics(
            rows,
            probability_key="market_probability",
            signal_threshold=signal_threshold,
        )
        baseline_metrics = _binary_goal_metrics(
            rows,
            probability_key="baseline_probability",
            signal_threshold=signal_threshold,
        )
        threshold_reports[f"{total_goal_threshold}_plus"] = {
            "market_proxy": market_metrics,
            "frozen_baseline_model": baseline_metrics,
            "market_minus_baseline": {
                "brier_score_improvement": baseline_metrics["brier_score"] - market_metrics["brier_score"],
                "log_loss_improvement": baseline_metrics["log_loss"] - market_metrics["log_loss"],
                "recall_improvement": market_metrics["recall"] - baseline_metrics["recall"],
                "precision_improvement": market_metrics["precision"] - baseline_metrics["precision"],
            },
        }
    return threshold_reports


def _time_forward_total_goal_validation(
    matched: list[dict[str, Any]],
    *,
    signal_threshold: float,
    minimum_windows: int,
) -> dict[str, Any]:
    """Require the same 3+/4+ improvements in every chronological holdout window."""
    if len(matched) < minimum_windows:
        return {
            "minimum_windows": minimum_windows,
            "evaluated_windows": 0,
            "stable_improvement": False,
            "reason": "insufficient_fixtures_for_time_forward_windows",
            "windows": [],
        }

    window_size = math.ceil(len(matched) / minimum_windows)
    windows: list[dict[str, Any]] = []
    for index, start in enumerate(range(0, len(matched), window_size), start=1):
        members = matched[start : start + window_size]
        reports = _total_goal_threshold_reports(members, signal_threshold=signal_threshold)
        windows.append(
            {
                "window_index": index,
                "fixture_count": len(members),
                "starts_at_utc": members[0]["fixture"]["kickoff_utc"],
                "ends_at_utc": members[-1]["fixture"]["kickoff_utc"],
                "thresholds": reports,
                "beats_frozen_baseline": _all_total_goal_thresholds_improve(reports),
            }
        )
    return {
        "minimum_windows": minimum_windows,
        "evaluated_windows": len(windows),
        "stable_improvement": len(windows) == minimum_windows
        and all(window["beats_frozen_baseline"] for window in windows),
        "reason": None,
        "windows": windows,
    }


def _all_total_goal_thresholds_improve(threshold_reports: dict[str, dict[str, Any]]) -> bool:
    return all(
        comparison["brier_score_improvement"] > 0.0
        and comparison["log_loss_improvement"] > 0.0
        and comparison["recall_improvement"] >= 0.0
        for report in threshold_reports.values()
        for comparison in [report["market_minus_baseline"]]
    )


def _read_total_goal_market_batches(
    batch_paths: Iterable[str | Path],
    *,
    competition_id: str,
) -> tuple[dict[FixtureIdentity, dict[str, Any]], list[dict[str, Any]]]:
    unique_paths = sorted({Path(path).resolve() for path in batch_paths}, key=str)
    if not unique_paths:
        raise MarketMovementValidationError("At least one Sporttery market batch manifest is required.")
    observations: dict[FixtureIdentity, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for batch_path in unique_paths:
        batch = _read_json_object(batch_path, "Sporttery market batch manifest")
        if batch.get("schema_version") != 1 or batch.get("record_type") != "sporttery_upcoming_history_batch_capture":
            raise MarketMovementValidationError(f"{batch_path}: invalid Sporttery market batch manifest.")
        if batch.get("competition_id") != competition_id:
            raise MarketMovementValidationError(
                f"{batch_path}: competition_id does not match {competition_id}."
            )
        links = batch.get("links")
        if not isinstance(links, list) or not links:
            raise MarketMovementValidationError(f"{batch_path}: links must be a non-empty list.")
        sources.append(
            {
                "path": str(batch_path),
                "sha256": _sha256_file(batch_path),
                "captured_at_utc": _utc_iso(_parse_utc(batch.get("captured_at_utc"), f"{batch_path} captured_at_utc")),
                "linked_fixture_count": len(links),
            }
        )
        for link_number, link in enumerate(links, start=1):
            observation = _read_total_goal_market_link(
                batch_path,
                link,
                competition_id=competition_id,
                label=f"{batch_path} link {link_number}",
            )
            identity = observation["identity"]
            if identity in observations:
                raise MarketMovementValidationError(
                    "A fixture appears in more than one supplied market batch; select exactly one "
                    "immutable pre-match batch per fixture for candidate evaluation."
                )
            observations[identity] = observation
    return observations, sources


def _read_total_goal_market_link(
    batch_path: Path,
    link: object,
    *,
    competition_id: str,
    label: str,
) -> dict[str, Any]:
    if not isinstance(link, dict):
        raise MarketMovementValidationError(f"{label}: link must be an object.")
    fixture = link.get("fixture")
    identity = _fixture_identity_from_payload(fixture, competition_id=competition_id, label=f"{label} fixture")
    match_id = _positive_integer(link.get("match_id"), f"{label} match_id")
    capture_manifest_path = _relative_artifact_path(
        batch_path.parent,
        link.get("capture_manifest_path"),
        f"{label} capture_manifest_path",
    )
    _verify_sha256(
        capture_manifest_path,
        link.get("capture_manifest_sha256"),
        f"{label} capture manifest",
    )
    capture_manifest = _read_json_object(capture_manifest_path, "Sporttery market capture manifest")
    if (
        capture_manifest.get("schema_version") != 1
        or capture_manifest.get("record_type") != "sporttery_match_market_history_capture"
        or capture_manifest.get("competition_id") != competition_id
        or _positive_integer(capture_manifest.get("match_id"), f"{label} capture match_id") != match_id
    ):
        raise MarketMovementValidationError(f"{label}: capture manifest identity is invalid.")
    if _fixture_identity_from_payload(
        capture_manifest.get("fixture"),
        competition_id=competition_id,
        label=f"{label} capture fixture",
    ) != identity:
        raise MarketMovementValidationError(f"{label}: capture manifest fixture does not match its batch link.")

    capture_dir = capture_manifest_path.parent
    raw_details = _required_object(capture_manifest.get("raw_payload"), f"{label} raw_payload")
    market_details = _required_object(capture_manifest.get("markets"), f"{label} markets")
    raw_path = _artifact_path(capture_dir, raw_details, f"{label} raw payload")
    market_path = _artifact_path(capture_dir, market_details, f"{label} market history")
    _verify_sha256(raw_path, raw_details.get("sha256"), f"{label} raw payload")
    _verify_sha256(market_path, market_details.get("sha256"), f"{label} market history")
    market_history = _read_json_object(market_path, "Sporttery normalized market history")
    if (
        market_history.get("schema_version") != 1
        or market_history.get("record_type") != "sporttery_match_market_history"
        or market_history.get("competition_id") != competition_id
        or _positive_integer(market_history.get("match_id"), f"{label} history match_id") != match_id
        or market_history.get("raw_payload_sha256") != raw_details.get("sha256")
    ):
        raise MarketMovementValidationError(f"{label}: normalized market history is inconsistent with its capture.")
    if _fixture_identity_from_payload(
        market_history.get("fixture"),
        competition_id=competition_id,
        label=f"{label} history fixture",
    ) != identity:
        raise MarketMovementValidationError(f"{label}: normalized market history fixture does not match its batch link.")

    features = _required_object(link.get("total_goal_features"), f"{label} total_goal_features")
    as_of = _parse_utc(features.get("selection_as_of_utc"), f"{label} selection_as_of_utc")
    kickoff = identity[3]
    history_markets = _required_object(market_history.get("markets"), f"{label} normalized markets")
    derived = derive_total_goal_market_features(
        history_markets.get("ttg"),
        as_of_utc=as_of,
        kickoff_utc=kickoff,
    )
    _validate_total_goal_features(features, derived, label=label)
    return {
        "identity": identity,
        "features": derived,
        "source": {
            "batch_manifest_path": str(batch_path),
            "batch_manifest_sha256": _sha256_file(batch_path),
            "capture_manifest_path": str(capture_manifest_path),
            "capture_manifest_sha256": _sha256_file(capture_manifest_path),
            "market_history_path": str(market_path),
            "market_history_sha256": _sha256_file(market_path),
            "match_id": match_id,
        },
    }


def _read_verified_total_goal_evaluations(
    evaluation_paths: Iterable[str | Path],
    *,
    competition_id: str,
) -> tuple[dict[FixtureIdentity, dict[str, Any]], list[dict[str, Any]]]:
    unique_paths = sorted({Path(path).resolve() for path in evaluation_paths}, key=str)
    if not unique_paths:
        raise MarketMovementValidationError("At least one prediction archive evaluation is required.")
    observations: dict[FixtureIdentity, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for evaluation_path in unique_paths:
        evaluation = _read_json_object(evaluation_path, "prediction archive evaluation")
        if (
            evaluation.get("schema_version") != 1
            or evaluation.get("record_type") != "prediction_archive_evaluation"
            or evaluation.get("competition_id") != competition_id
        ):
            raise MarketMovementValidationError(
                f"{evaluation_path}: evaluation is not a version 1 {competition_id} archive evaluation."
            )
        snapshot_ref = _required_object(evaluation.get("snapshot"), f"{evaluation_path} snapshot")
        snapshot_path = Path(_required_text(snapshot_ref.get("path"), f"{evaluation_path} snapshot path"))
        _verify_sha256(snapshot_path, snapshot_ref.get("sha256"), f"{evaluation_path} snapshot")
        snapshot = _read_json_object(snapshot_path, "referenced prediction snapshot")
        if (
            snapshot.get("schema_version") != 1
            or snapshot.get("record_type") != "prediction_snapshot"
            or snapshot.get("competition_id") != competition_id
            or snapshot.get("snapshot_id") != snapshot_ref.get("snapshot_id")
        ):
            raise MarketMovementValidationError(f"{evaluation_path}: referenced snapshot identity is invalid.")
        predictions = snapshot.get("predictions")
        entries = evaluation.get("evaluations")
        if not isinstance(predictions, list) or not isinstance(entries, list) or not entries:
            raise MarketMovementValidationError(f"{evaluation_path}: snapshot predictions or evaluations are invalid.")
        prediction_index: dict[str, dict[str, Any]] = {}
        for prediction in predictions:
            if not isinstance(prediction, dict):
                raise MarketMovementValidationError(f"{evaluation_path}: snapshot prediction is invalid.")
            fixture_key = _required_text(prediction.get("fixture_key"), f"{evaluation_path} snapshot fixture key")
            if fixture_key in prediction_index:
                raise MarketMovementValidationError(f"{evaluation_path}: snapshot has duplicate fixture keys.")
            prediction_index[fixture_key] = prediction
        sources.append(
            {
                "path": str(evaluation_path),
                "sha256": _sha256_file(evaluation_path),
                "evaluation_id": _required_text(evaluation.get("evaluation_id"), f"{evaluation_path} evaluation_id"),
                "snapshot_path": str(snapshot_path),
                "snapshot_sha256": _sha256_file(snapshot_path),
            }
        )
        for entry_number, entry in enumerate(entries, start=1):
            observation = _read_verified_total_goal_evaluation_entry(
                entry,
                prediction_index=prediction_index,
                evaluation_path=evaluation_path,
                competition_id=competition_id,
                snapshot_id=_required_text(snapshot.get("snapshot_id"), f"{evaluation_path} snapshot_id"),
                snapshot_sha256=_sha256_file(snapshot_path),
                label=f"{evaluation_path} evaluation {entry_number}",
            )
            identity = observation["identity"]
            if identity in observations:
                raise MarketMovementValidationError(
                    "A fixture appears in more than one supplied evaluation; select one verified "
                    "prediction snapshot result per fixture for candidate evaluation."
                )
            observations[identity] = observation
    return observations, sources


def _read_verified_total_goal_evaluation_entry(
    entry: object,
    *,
    prediction_index: dict[str, dict[str, Any]],
    evaluation_path: Path,
    competition_id: str,
    snapshot_id: str,
    snapshot_sha256: str,
    label: str,
) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise MarketMovementValidationError(f"{label}: evaluation entry must be an object.")
    fixture_key = _required_text(entry.get("fixture_key"), f"{label} fixture_key")
    snapshot_prediction = prediction_index.get(fixture_key)
    if snapshot_prediction is None:
        raise MarketMovementValidationError(f"{label}: fixture key is absent from the referenced snapshot.")
    fixture = entry.get("fixture")
    prediction = entry.get("prediction")
    if fixture != snapshot_prediction.get("fixture") or prediction != snapshot_prediction.get("prediction"):
        raise MarketMovementValidationError(f"{label}: evaluation differs from its immutable snapshot.")
    identity = _fixture_identity_from_payload(fixture, competition_id=competition_id, label=f"{label} fixture")
    baseline = _frozen_baseline_total_goal_probabilities(prediction, label=f"{label} prediction")
    actual = _required_object(entry.get("actual"), f"{label} actual")
    if actual.get("result_scope") != "ft90":
        raise MarketMovementValidationError(f"{label}: actual result scope must be ft90.")
    ft_a = _nonnegative_integer(actual.get("ft_a"), f"{label} actual ft_a")
    ft_b = _nonnegative_integer(actual.get("ft_b"), f"{label} actual ft_b")

    result_ref = _required_object(entry.get("result_archive"), f"{label} result_archive")
    result_path = Path(_required_text(result_ref.get("path"), f"{label} result archive path"))
    _verify_sha256(result_path, result_ref.get("sha256"), f"{label} result archive")
    result_archive = _read_json_object(result_path, "referenced ft90 result archive")
    if (
        result_archive.get("schema_version") != 1
        or result_archive.get("record_type") != "ft90_result_archive"
        or result_archive.get("competition_id") != competition_id
        or result_archive.get("snapshot_id") != snapshot_id
        or result_archive.get("snapshot_sha256") != snapshot_sha256
        or result_archive.get("fixture_key") != fixture_key
        or result_archive.get("fixture") != fixture
        or result_archive.get("result_scope") != "ft90"
    ):
        raise MarketMovementValidationError(f"{label}: result archive identity is invalid.")
    if _parse_utc(result_archive.get("recorded_at_utc"), f"{label} result recorded_at_utc") < identity[3]:
        raise MarketMovementValidationError(f"{label}: result archive was recorded before kickoff.")
    result = _required_object(result_archive.get("result"), f"{label} result archive result")
    if (
        _nonnegative_integer(result.get("ft_a"), f"{label} archive ft_a") != ft_a
        or _nonnegative_integer(result.get("ft_b"), f"{label} archive ft_b") != ft_b
    ):
        raise MarketMovementValidationError(f"{label}: result archive differs from the evaluation result.")
    return {
        "identity": identity,
        "actual_total_goals": ft_a + ft_b,
        "baseline": baseline,
        "source": {
            "evaluation_path": str(evaluation_path),
            "evaluation_sha256": _sha256_file(evaluation_path),
            "result_archive_path": str(result_path),
            "result_archive_sha256": _sha256_file(result_path),
            "fixture_key": fixture_key,
        },
    }


def _validate_total_goal_features(
    observed: dict[str, Any],
    expected: dict[str, Any],
    *,
    label: str,
) -> None:
    for key in (
        "selected_published_at_utc",
        "selection_as_of_utc",
        "method",
    ):
        if observed.get(key) != expected.get(key):
            raise MarketMovementValidationError(f"{label}: total-goal feature {key} does not match history.")
    for key in ("p_3_plus_proxy", "p_4_plus_proxy", "expected_goals_lower_bound"):
        value = observed.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isclose(
            float(value), float(expected[key]), abs_tol=1e-12
        ):
            raise MarketMovementValidationError(f"{label}: total-goal feature {key} does not match history.")
    if observed.get("category_probabilities") != expected.get("category_probabilities"):
        raise MarketMovementValidationError(f"{label}: total-goal category probabilities do not match history.")


def _frozen_baseline_total_goal_probabilities(prediction: object, *, label: str) -> dict[str, float]:
    if not isinstance(prediction, dict):
        raise MarketMovementValidationError(f"{label}: prediction must be an object.")
    score_probs = prediction.get("ft90_score_probs")
    if not isinstance(score_probs, dict) or not score_probs:
        raise MarketMovementValidationError(f"{label}: ft90_score_probs must be a non-empty object.")
    parsed: dict[tuple[int, int], float] = {}
    for score, probability in score_probs.items():
        if not isinstance(score, str) or score.count("-") != 1:
            raise MarketMovementValidationError(f"{label}: score probability key is invalid.")
        team_a, team_b = score.split("-", maxsplit=1)
        if not team_a.isdigit() or not team_b.isdigit():
            raise MarketMovementValidationError(f"{label}: score probability key is invalid.")
        parsed[(int(team_a), int(team_b))] = _probability(probability, f"{label} score probability")
    probabilities: dict[str, float] = {}
    for threshold in _TOTAL_GOAL_THRESHOLDS:
        low_total_mass = 0.0
        for team_a_goals in range(threshold):
            for team_b_goals in range(threshold - team_a_goals):
                try:
                    low_total_mass += parsed[(team_a_goals, team_b_goals)]
                except KeyError as error:
                    raise MarketMovementValidationError(
                        f"{label}: score distribution is missing {team_a_goals}-{team_b_goals}."
                    ) from error
        probability = 1.0 - low_total_mass
        if probability < -1e-8 or probability > 1.0 + 1e-8:
            raise MarketMovementValidationError(f"{label}: score distribution cannot form total-goal probabilities.")
        probabilities[f"p_{threshold}_plus"] = min(1.0, max(0.0, probability))
    return probabilities


def _binary_goal_metrics(
    rows: list[dict[str, float]],
    *,
    probability_key: str,
    signal_threshold: float,
) -> dict[str, Any]:
    if not rows:
        raise MarketMovementValidationError("At least one matched fixture is required for goal metrics.")
    values = [(_probability(row[probability_key], probability_key), row["actual"] == 1.0) for row in rows]
    brier = sum((probability - float(actual)) ** 2 for probability, actual in values) / len(values)
    log_loss = -sum(
        math.log(max(probability if actual else 1.0 - probability, 1e-12))
        for probability, actual in values
    ) / len(values)
    positive_signals = [(probability, actual) for probability, actual in values if probability >= signal_threshold]
    actual_positive_count = sum(actual for _, actual in values)
    true_positive_count = sum(actual for _, actual in positive_signals)
    return {
        "matches_evaluated": len(values),
        "actual_positive_count": actual_positive_count,
        "actual_rate": actual_positive_count / len(values),
        "mean_predicted_probability": sum(probability for probability, _ in values) / len(values),
        "calibration_gap": (actual_positive_count / len(values))
        - (sum(probability for probability, _ in values) / len(values)),
        "brier_score": brier,
        "log_loss": log_loss,
        "signal_threshold": signal_threshold,
        "positive_signal_count": len(positive_signals),
        "true_positive_count": true_positive_count,
        "false_positive_count": len(positive_signals) - true_positive_count,
        "false_negative_count": actual_positive_count - true_positive_count,
        "precision": true_positive_count / len(positive_signals) if positive_signals else 0.0,
        "recall": true_positive_count / actual_positive_count if actual_positive_count else 0.0,
        "calibration_bins": _binary_calibration_bins(values),
    }


def _binary_calibration_bins(values: list[tuple[float, bool]]) -> list[dict[str, Any]]:
    bins: list[dict[str, Any]] = []
    for index in range(_CALIBRATION_BIN_COUNT):
        lower = index / _CALIBRATION_BIN_COUNT
        upper = (index + 1) / _CALIBRATION_BIN_COUNT
        includes_upper = index == _CALIBRATION_BIN_COUNT - 1
        members = [
            (probability, actual)
            for probability, actual in values
            if lower <= probability and (probability <= upper if includes_upper else probability < upper)
        ]
        mean_probability = sum(value[0] for value in members) / len(members) if members else None
        observed_rate = sum(value[1] for value in members) / len(members) if members else None
        bins.append(
            {
                "lower_inclusive": lower,
                "upper": upper,
                "upper_inclusive": includes_upper,
                "prediction_count": len(members),
                "mean_predicted_probability": mean_probability,
                "observed_frequency": observed_rate,
                "absolute_gap": abs(mean_probability - observed_rate)
                if mean_probability is not None and observed_rate is not None
                else None,
            }
        )
    return bins


def _total_goal_candidate_upgrade_gate(
    *,
    matches_evaluated: int,
    minimum_fixtures: int,
    threshold_reports: dict[str, dict[str, Any]],
    time_forward_validation: dict[str, Any],
) -> dict[str, Any]:
    beats_baseline = {
        threshold: _all_total_goal_thresholds_improve({threshold: report})
        for threshold, report in threshold_reports.items()
    }
    minimum_sample_reached = matches_evaluated >= minimum_fixtures
    stable_improvement = bool(time_forward_validation.get("stable_improvement"))
    return {
        "minimum_independent_fixtures": minimum_fixtures,
        "evaluated_fixtures": matches_evaluated,
        "minimum_sample_reached": minimum_sample_reached,
        "market_proxy_beats_frozen_baseline_by_threshold": beats_baseline,
        "stable_time_forward_improvement": stable_improvement,
        "automatic_model_upgrade_allowed": False,
        "status": (
            "insufficient_independent_evidence"
            if not minimum_sample_reached
            else "time_forward_stability_not_demonstrated"
            if not stable_improvement
            else "requires_predeclared_time_forward_candidate_comparison"
        ),
        "required_before_model_upgrade": [
            "At least the stated number of independent pre-kickoff market fixtures.",
            "A pre-declared total-goal-pace candidate compared with the same frozen baseline.",
            "Stable time-forward validation with lower Brier and log loss in every window for both 3+ and 4+ goals.",
            "No loss of high-goal recall at the pre-declared decision threshold in every window.",
        ],
    }


def _read_capture(
    capture_dir: Path,
    *,
    competition_id: str,
) -> tuple[list[_CapturedFixture], dict[str, Any], str, int]:
    if not capture_dir.is_dir():
        raise MarketMovementValidationError(
            f"Sporttery capture directory does not exist or is not a directory: {capture_dir}"
        )
    manifest_path = capture_dir / "manifest.json"
    manifest = _read_json_object(manifest_path, "capture manifest")
    if manifest.get("record_type") != "sporttery_fixed_bonus_capture":
        raise MarketMovementValidationError(
            f"{manifest_path}: record_type must be sporttery_fixed_bonus_capture."
        )
    if manifest.get("competition_id") != competition_id:
        raise MarketMovementValidationError(
            f"{manifest_path}: competition_id does not match {competition_id}."
        )
    provider = _required_text(manifest.get("provider"), f"{manifest_path} provider")
    captured_at = _parse_utc(manifest.get("captured_at_utc"), f"{manifest_path} captured_at_utc")
    source_url = _required_text(manifest.get("source_url"), f"{manifest_path} source_url")

    raw_details = _required_object(manifest.get("raw_payload"), f"{manifest_path} raw_payload")
    artifacts = _required_object(manifest.get("artifacts"), f"{manifest_path} artifacts")
    had_details = _required_object(artifacts.get("had_1x2_csv"), f"{manifest_path} had_1x2_csv")
    secondary_details = _required_object(
        artifacts.get("secondary_markets_json"), f"{manifest_path} secondary_markets_json"
    )
    raw_path = _artifact_path(capture_dir, raw_details, f"{manifest_path} raw_payload")
    had_path = _artifact_path(capture_dir, had_details, f"{manifest_path} had_1x2_csv")
    secondary_path = _artifact_path(
        capture_dir, secondary_details, f"{manifest_path} secondary_markets_json"
    )
    _verify_sha256(raw_path, raw_details.get("sha256"), f"{manifest_path} raw payload")
    _verify_sha256(had_path, had_details.get("sha256"), f"{manifest_path} had_1x2 CSV")
    _verify_sha256(
        secondary_path,
        secondary_details.get("sha256"),
        f"{manifest_path} secondary markets",
    )

    snapshots = _read_capture_snapshots(had_path)
    try:
        for snapshot in snapshots:
            if snapshot.competition_id != competition_id:
                raise MarketMovementValidationError(
                    f"{had_path}: snapshot competition_id does not match {competition_id}."
                )
            if snapshot.provider != provider:
                raise MarketMovementValidationError(
                    f"{had_path}: snapshot provider does not match the capture manifest."
                )
            if snapshot.source_url != source_url:
                raise MarketMovementValidationError(
                    f"{had_path}: snapshot source_url does not match the capture manifest."
                )
            if _as_utc(snapshot.captured_at_utc, "snapshot captured_at_utc") != captured_at:
                raise MarketMovementValidationError(
                    f"{had_path}: snapshot captured_at_utc does not match the capture manifest."
                )
    except OddsSnapshotValidationError as error:
        raise MarketMovementValidationError(str(error)) from error

    secondary_payload = _read_json_object(secondary_path, "secondary markets")
    secondary_index, missing_identity_count = _secondary_market_index(
        secondary_payload,
        competition_id=competition_id,
        provider=provider,
        source_url=source_url,
        captured_at_utc=captured_at,
        raw_payload_sha256=_required_text(raw_details.get("sha256"), "raw_payload sha256"),
        label=str(secondary_path),
    )
    fixtures = [
        _CapturedFixture(
            capture_dir=capture_dir,
            manifest=manifest,
            snapshot=snapshot,
            secondary_market=secondary_index.get(snapshot.fixture_identity),
        )
        for snapshot in snapshots
    ]
    source = {
        "capture_dir": str(capture_dir),
        "captured_at_utc": _utc_iso(captured_at),
        "manifest_sha256": _sha256_file(manifest_path),
        "raw_payload_sha256": _sha256_file(raw_path),
        "had_1x2_csv_sha256": _sha256_file(had_path),
        "secondary_markets_sha256": _sha256_file(secondary_path),
        "raw_1x2_snapshot_count": len(snapshots),
    }
    return fixtures, source, provider, missing_identity_count


def _read_capture_snapshots(path: Path) -> list[OddsSnapshot]:
    # Empty official captures are valid evidence but contribute no candidate fixture feature.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        has_data_row = any(True for _ in handle)
    if not has_data_row:
        raise MarketMovementValidationError(f"{path}: had_1x2.csv must contain a header row.")
    try:
        return read_odds_snapshots(path)
    except OddsSnapshotValidationError as error:
        if str(error) == "At least one raw odds snapshot is required.":
            return []
        raise MarketMovementValidationError(str(error)) from error


def _secondary_market_index(
    payload: dict[str, Any],
    *,
    competition_id: str,
    provider: str,
    source_url: str,
    captured_at_utc: datetime,
    raw_payload_sha256: str,
    label: str,
) -> tuple[dict[FixtureIdentity, dict[str, Any]], int]:
    if payload.get("record_type") != "sporttery_secondary_fixed_bonus_markets":
        raise MarketMovementValidationError(f"{label}: invalid record_type.")
    if payload.get("competition_id") != competition_id:
        raise MarketMovementValidationError(f"{label}: competition_id does not match the manifest.")
    if payload.get("provider") != provider or payload.get("source_url") != source_url:
        raise MarketMovementValidationError(f"{label}: provider or source_url does not match the manifest.")
    if _parse_utc(payload.get("captured_at_utc"), f"{label} captured_at_utc") != captured_at_utc:
        raise MarketMovementValidationError(f"{label}: captured_at_utc does not match the manifest.")
    if payload.get("raw_payload_sha256") != raw_payload_sha256:
        raise MarketMovementValidationError(f"{label}: raw_payload_sha256 does not match the manifest.")
    records = payload.get("markets")
    if not isinstance(records, list):
        raise MarketMovementValidationError(f"{label}: markets must be a list.")

    indexed: dict[FixtureIdentity, dict[str, Any]] = {}
    missing_identity_count = 0
    for row_number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise MarketMovementValidationError(f"{label}: market row {row_number} must be an object.")
        team_a_id = record.get("team_a_id")
        team_b_id = record.get("team_b_id")
        if not isinstance(team_a_id, str) or not isinstance(team_b_id, str):
            missing_identity_count += 1
            continue
        if not team_a_id.strip() or not team_b_id.strip() or team_a_id == team_b_id:
            raise MarketMovementValidationError(
                f"{label}: market row {row_number} has invalid stable team IDs."
            )
        kickoff = _parse_utc(record.get("kickoff_utc"), f"{label} market row {row_number} kickoff_utc")
        identity = (competition_id, team_a_id.strip(), team_b_id.strip(), kickoff)
        if identity in indexed:
            raise MarketMovementValidationError(
                f"{label}: duplicate secondary market identity for one capture."
            )
        indexed[identity] = record
    return indexed, missing_identity_count


def _reject_duplicate_fixture_captures(captures: list[_CapturedFixture]) -> None:
    seen: set[tuple[FixtureIdentity, datetime]] = set()
    for captured in captures:
        key = (
            captured.snapshot.fixture_identity,
            _as_utc(captured.snapshot.captured_at_utc, "snapshot captured_at_utc"),
        )
        if key in seen:
            raise MarketMovementValidationError(
                "Duplicate fixture snapshot capture time across input directories."
            )
        seen.add(key)


def _summarize_fixture(
    identity: FixtureIdentity,
    captures: list[_CapturedFixture],
) -> dict[str, Any]:
    ordered = sorted(
        captures,
        key=lambda item: _as_utc(item.snapshot.captured_at_utc, "snapshot captured_at_utc"),
    )
    opening = ordered[0].snapshot
    latest = ordered[-1].snapshot
    one_x_two_opening = _one_x_two_summary(opening)
    one_x_two_latest = _one_x_two_summary(latest)
    kickoff = identity[3]
    return {
        "fixture": _fixture_as_dict(identity),
        "snapshot_count": len(ordered),
        "opening_captured_at_utc": _utc_iso(opening.captured_at_utc),
        "latest_captured_at_utc": _utc_iso(latest.captured_at_utc),
        "opening_hours_before_kickoff": _hours_before_kickoff(opening.captured_at_utc, kickoff),
        "latest_hours_before_kickoff": _hours_before_kickoff(latest.captured_at_utc, kickoff),
        "one_x_two": {
            "opening": one_x_two_opening,
            "latest": one_x_two_latest,
            "probability_change": _probability_change(
                one_x_two_opening["implied_probabilities"],
                one_x_two_latest["implied_probabilities"],
            ),
        },
        "handicap": _summarize_handicap(ordered),
        "total_goals": _summarize_total_goals(ordered),
    }


def _one_x_two_summary(snapshot: OddsSnapshot) -> dict[str, Any]:
    odds = {
        "team_a": snapshot.odds_a,
        "draw": snapshot.odds_draw,
        "team_b": snapshot.odds_b,
    }
    inverse_sum = sum(1.0 / value for value in odds.values())
    return {
        "odds": odds,
        "implied_probabilities": {key: (1.0 / value) / inverse_sum for key, value in odds.items()},
        "overround": inverse_sum,
    }


def _summarize_handicap(captures: list[_CapturedFixture]) -> dict[str, Any] | None:
    observations = [
        (_utc_iso(item.snapshot.captured_at_utc), _parse_handicap(item.secondary_market))
        for item in captures
    ]
    observations = [(captured_at, market) for captured_at, market in observations if market is not None]
    if not observations:
        return None
    opening_at, opening = observations[0]
    latest_at, latest = observations[-1]
    assert opening is not None and latest is not None
    return {
        "capture_count": len(observations),
        "opening_captured_at_utc": opening_at,
        "latest_captured_at_utc": latest_at,
        "opening": opening,
        "latest": latest,
        "goal_line_changed": opening["goal_line"] != latest["goal_line"],
        "odds_change": _numeric_change(opening["odds"], latest["odds"]),
    }


def _summarize_total_goals(captures: list[_CapturedFixture]) -> dict[str, Any] | None:
    observations = [
        (_utc_iso(item.snapshot.captured_at_utc), _parse_total_goals(item.secondary_market))
        for item in captures
    ]
    observations = [(captured_at, market) for captured_at, market in observations if market is not None]
    if not observations:
        return None
    opening_at, opening = observations[0]
    latest_at, latest = observations[-1]
    assert opening is not None and latest is not None
    return {
        "capture_count": len(observations),
        "opening_captured_at_utc": opening_at,
        "latest_captured_at_utc": latest_at,
        "opening": opening,
        "latest": latest,
        "expected_goals_lower_bound_change": (
            latest["expected_goals_lower_bound"] - opening["expected_goals_lower_bound"]
        ),
        "over_2_5_proxy_change": latest["over_2_5_proxy"] - opening["over_2_5_proxy"],
    }


def _parse_handicap(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    markets = record.get("markets")
    if not isinstance(markets, dict):
        return None
    raw = markets.get("hhad")
    if not isinstance(raw, dict):
        return None
    odds = {"team_a": _positive_decimal(raw.get("h")), "draw": _positive_decimal(raw.get("d")), "team_b": _positive_decimal(raw.get("a"))}
    if any(value is None for value in odds.values()):
        return None
    goal_line = raw.get("goalLine")
    if not isinstance(goal_line, (str, int, float)) or not str(goal_line).strip():
        return None
    return {"goal_line": str(goal_line).strip(), "odds": odds}


def _parse_total_goals(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    markets = record.get("markets")
    if not isinstance(markets, dict):
        return None
    raw = markets.get("ttg")
    if not isinstance(raw, dict):
        return None
    odds: dict[str, float] = {}
    for goal in range(8):
        value = _positive_decimal(raw.get(f"s{goal}"))
        if value is None:
            return None
        odds["7+" if goal == 7 else str(goal)] = value
    inverse_weights = {key: 1.0 / value for key, value in odds.items()}
    inverse_sum = sum(inverse_weights.values())
    implied = {key: value / inverse_sum for key, value in inverse_weights.items()}
    expected_goals_lower_bound = sum(
        (7 if key == "7+" else int(key)) * probability
        for key, probability in implied.items()
    )
    return {
        "odds": odds,
        "implied_category_probabilities": implied,
        "overround": inverse_sum,
        "expected_goals_lower_bound": expected_goals_lower_bound,
        "over_2_5_proxy": sum(
            probability for key, probability in implied.items() if key in {"3", "4", "5", "6", "7+"}
        ),
    }


def _probability_change(opening: dict[str, Any], latest: dict[str, Any]) -> dict[str, float]:
    return {key: float(latest[key]) - float(opening[key]) for key in ("team_a", "draw", "team_b")}


def _numeric_change(opening: dict[str, Any], latest: dict[str, Any]) -> dict[str, float]:
    return {key: float(latest[key]) - float(opening[key]) for key in ("team_a", "draw", "team_b")}


def _fixture_as_dict(identity: FixtureIdentity) -> dict[str, str]:
    competition_id, team_a_id, team_b_id, kickoff_utc = identity
    return {
        "competition_id": competition_id,
        "team_a_id": team_a_id,
        "team_b_id": team_b_id,
        "kickoff_utc": _utc_iso(kickoff_utc),
    }


def _fixture_sort_key(identity: FixtureIdentity) -> tuple[datetime, str, str]:
    _, team_a_id, team_b_id, kickoff_utc = identity
    return kickoff_utc, team_a_id, team_b_id


def _hours_before_kickoff(captured_at: datetime, kickoff: datetime) -> float:
    return (kickoff - _as_utc(captured_at, "captured_at_utc")).total_seconds() / 3600.0


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise MarketMovementValidationError(f"Missing {label}: {path}") from error
    except json.JSONDecodeError as error:
        raise MarketMovementValidationError(f"Invalid JSON in {label}: {path}") from error
    if not isinstance(payload, dict):
        raise MarketMovementValidationError(f"{label} must be a JSON object: {path}")
    return payload


def _required_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise MarketMovementValidationError(f"{label} must be an object.")
    return value


def _artifact_path(capture_dir: Path, details: dict[str, Any], label: str) -> Path:
    name = _required_text(details.get("path"), f"{label} path")
    path = (capture_dir / name).resolve()
    try:
        path.relative_to(capture_dir.resolve())
    except ValueError as error:
        raise MarketMovementValidationError(f"{label} escapes its capture directory.") from error
    return path


def _verify_sha256(path: Path, expected: Any, label: str) -> None:
    expected_digest = _required_text(expected, f"{label} SHA-256").lower()
    if len(expected_digest) != 64 or any(character not in "0123456789abcdef" for character in expected_digest):
        raise MarketMovementValidationError(f"{label}: SHA-256 must be a 64-character hex digest.")
    if not path.is_file():
        raise MarketMovementValidationError(f"Missing {label} artifact: {path}")
    if _sha256_file(path) != expected_digest:
        raise MarketMovementValidationError(f"{label}: SHA-256 does not match the immutable manifest.")


def _parse_utc(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise MarketMovementValidationError(f"{label} must be an ISO-8601 timestamp with a UTC offset.")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise MarketMovementValidationError(
            f"{label} must be an ISO-8601 timestamp with a UTC offset."
        ) from error
    return _as_utc(parsed, label)


def _as_utc(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise MarketMovementValidationError(f"{label} must include a UTC offset.")
    return value.astimezone(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return _as_utc(value, "timestamp").isoformat().replace("+00:00", "Z")


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MarketMovementValidationError(f"{label} is required.")
    return value.strip()


def _fixture_identity_from_payload(
    value: object,
    *,
    competition_id: str,
    label: str,
) -> FixtureIdentity:
    fixture = _required_object(value, label)
    fixture_competition_id = _required_text(fixture.get("competition_id"), f"{label} competition_id")
    if fixture_competition_id != competition_id:
        raise MarketMovementValidationError(f"{label}: competition_id does not match {competition_id}.")
    team_a_id = _required_text(fixture.get("team_a_id"), f"{label} team_a_id")
    team_b_id = _required_text(fixture.get("team_b_id"), f"{label} team_b_id")
    if team_a_id == team_b_id:
        raise MarketMovementValidationError(f"{label}: team IDs must be different.")
    return (
        fixture_competition_id,
        team_a_id,
        team_b_id,
        _parse_utc(fixture.get("kickoff_utc"), f"{label} kickoff_utc"),
    )


def _relative_artifact_path(root: Path, value: object, label: str) -> Path:
    relative = _required_text(value, label)
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise MarketMovementValidationError(f"{label} escapes its batch directory.") from error
    return path


def _positive_integer(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise MarketMovementValidationError(f"{label} must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise MarketMovementValidationError(f"{label} must be a positive integer.") from error
    if parsed <= 0:
        raise MarketMovementValidationError(f"{label} must be a positive integer.")
    return parsed


def _nonnegative_integer(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise MarketMovementValidationError(f"{label} must be a non-negative integer.")
    return value


def _probability(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise MarketMovementValidationError(f"{label} must be a finite probability.")
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise MarketMovementValidationError(f"{label} must be in [0, 1].")
    return parsed


def _positive_decimal(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 1.0 else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
