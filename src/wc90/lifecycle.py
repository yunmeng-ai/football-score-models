from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .competition_profiles import load_competition_profile
from .io import read_matches, write_json_new
from .schemas import TeamMatchRecord
from .validation import validate_matches_for_profile


class LifecycleVerificationError(ValueError):
    """Raised when evaluated results cannot be proven present in a curated training version."""


def verify_training_update(
    *,
    profile_id: str,
    evaluation_path: str | Path,
    matches_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Create an immutable checkpoint linking one fully evaluated snapshot to a curated dataset."""
    profile = load_competition_profile(profile_id)
    evaluation_file = Path(evaluation_path)
    matches_file = Path(matches_path)
    output_file = Path(output_path)
    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite lifecycle checkpoint: {output_file}")

    evaluation = _read_evaluation(evaluation_file, profile_id)
    snapshot = _validate_snapshot_reference(evaluation)
    matches = read_matches(matches_file)
    validate_matches_for_profile(matches, profile)
    indexed_matches = _index_matches(matches)

    verified_fixtures: list[dict[str, Any]] = []
    for item in evaluation["evaluations"]:
        fixture, actual = _validated_evaluation_item(item, profile_id)
        key = _fixture_identity(fixture)
        curated_match = indexed_matches.get(key)
        if curated_match is None:
            raise LifecycleVerificationError(
                f"Curated dataset does not contain evaluated fixture {fixture['team_a_id']} vs "
                f"{fixture['team_b_id']} at {fixture['kickoff_utc']}."
            )
        expected_score = (actual["ht_a"], actual["ht_b"], actual["ft_a"], actual["ft_b"])
        observed_score = (
            curated_match.ht_a,
            curated_match.ht_b,
            curated_match.ft_a,
            curated_match.ft_b,
        )
        if observed_score != expected_score:
            raise LifecycleVerificationError(
                f"Curated result differs from the evaluated ft90 result for {fixture['team_a_id']} vs "
                f"{fixture['team_b_id']} at {fixture['kickoff_utc']}."
            )
        verified_fixtures.append(
            {
                "fixture_key": item.get("fixture_key"),
                "kickoff_utc": fixture["kickoff_utc"],
                "team_a_id": fixture["team_a_id"],
                "team_b_id": fixture["team_b_id"],
                "result": {
                    "ht_a": actual["ht_a"],
                    "ht_b": actual["ht_b"],
                    "ft_a": actual["ft_a"],
                    "ft_b": actual["ft_b"],
                },
            }
        )

    checkpoint = {
        "schema_version": 1,
        "record_type": "prediction_lifecycle_checkpoint",
        "checkpoint_type": "evaluated_results_present_in_curated_training_data",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "competition_id": profile_id,
        "result_scope": "ft90",
        "evaluation": {
            "path": str(evaluation_file.resolve()),
            "sha256": _sha256_file(evaluation_file),
            "evaluation_id": evaluation["evaluation_id"],
            "snapshot_id": evaluation["snapshot"]["snapshot_id"],
            "snapshot_sha256": evaluation["snapshot"]["sha256"],
        },
        "snapshot": {
            "path": str(Path(evaluation["snapshot"]["path"]).resolve()),
            "sha256": evaluation["snapshot"]["sha256"],
            "model_strategy": snapshot.get("model_strategy"),
            "model_config": snapshot.get("model_config"),
        },
        "curated_training_data": {
            "path": str(matches_file.resolve()),
            "sha256": _sha256_file(matches_file),
            "match_count": len(matches),
        },
        "verified_evaluated_fixture_count": len(verified_fixtures),
        "verified_fixtures": verified_fixtures,
        "validation": {
            "profile_isolation": True,
            "all_evaluated_fixtures_present": True,
            "half_time_and_ft90_scores_match": True,
            "manual_result_archives_not_written_directly_to_training_data": True,
            "existing_outputs_refused": True,
        },
    }
    write_json_new(output_file, checkpoint)
    return checkpoint


def build_lifecycle_status(
    *,
    profile_id: str,
    archive_dir: str | Path,
    lifecycle_dir: str | Path,
    monitor_dir: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Create one immutable report of every snapshot's verified lifecycle state."""
    load_competition_profile(profile_id)
    archive_root = Path(archive_dir)
    lifecycle_root = Path(lifecycle_dir)
    monitor_root = Path(monitor_dir)
    output_file = Path(output_path)
    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite lifecycle status: {output_file}")

    profile_archive_dir = archive_root / profile_id
    snapshots = _read_snapshot_records(profile_archive_dir, profile_id)
    result_index = _read_result_records(profile_archive_dir / "results", profile_id, snapshots)
    evaluation_index = _read_evaluation_records(
        profile_archive_dir / "evaluations", profile_id, snapshots
    )
    checkpoint_index = _read_checkpoint_records(
        lifecycle_root / profile_id, profile_id, snapshots
    )
    monitor_records = _read_monitor_records(monitor_root / profile_id, profile_id)

    snapshot_rows = []
    for snapshot_id, snapshot in sorted(snapshots.items()):
        fixture_keys = snapshot["fixture_keys"]
        archived_results = result_index.get(snapshot_id, {})
        missing_fixture_keys = sorted(set(fixture_keys) - set(archived_results))
        evaluation = evaluation_index.get(snapshot_id)
        checkpoint = checkpoint_index.get(snapshot_id)
        if missing_fixture_keys:
            status = "waiting_for_ft90_results"
            next_action = "archive_missing_ft90_results"
        elif evaluation is None:
            status = "ready_for_evaluation"
            next_action = "run_evaluate_archive"
        elif checkpoint is None:
            status = "waiting_for_official_training_update"
            next_action = "import_official_results_and_verify_training_update"
        else:
            status = "closed_loop_verified"
            next_action = "prepare_next_pre_match_snapshot"
        snapshot_rows.append(
            {
                "snapshot_id": snapshot_id,
                "path": snapshot["path"],
                "sha256": snapshot["sha256"],
                "fixture_count": len(fixture_keys),
                "archived_ft90_result_count": len(archived_results),
                "missing_result_fixture_keys": missing_fixture_keys,
                "evaluation": evaluation,
                "training_update_checkpoint": checkpoint,
                "status": status,
                "next_action": next_action,
            }
        )

    summary = _lifecycle_status_summary(snapshot_rows, len(monitor_records))
    report = {
        "schema_version": 1,
        "record_type": "prediction_lifecycle_status",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "competition_id": profile_id,
        "result_scope": "ft90",
        "source_directories": {
            "prediction_archive": str(profile_archive_dir.resolve()),
            "lifecycle": str((lifecycle_root / profile_id).resolve()),
            "performance_monitor": str((monitor_root / profile_id).resolve()),
        },
        "snapshots": snapshot_rows,
        "performance_monitor_reports": monitor_records,
        "summary": summary,
        "validation": {
            "profile_isolation": True,
            "snapshot_sha256_verified_against_result_archives": True,
            "evaluation_snapshot_references_verified": True,
            "training_checkpoint_snapshot_references_verified": True,
            "existing_outputs_refused": True,
        },
    }
    write_json_new(output_file, report)
    return report


def _read_snapshot_records(profile_archive_dir: Path, profile_id: str) -> dict[str, dict[str, Any]]:
    if not profile_archive_dir.is_dir():
        return {}
    indexed: dict[str, dict[str, Any]] = {}
    for path in sorted(profile_archive_dir.glob("*.json")):
        record = _read_json_object(path, "Prediction snapshot")
        if record.get("schema_version") != 1 or record.get("record_type") != "prediction_snapshot":
            raise LifecycleVerificationError(f"Archive record is not a version 1 prediction snapshot: {path}")
        if record.get("competition_id") != profile_id:
            raise LifecycleVerificationError(f"Prediction snapshot crosses the selected profile: {path}")
        snapshot_id = _required_text(record.get("snapshot_id"), "Prediction snapshot ID")
        predictions = record.get("predictions")
        if not isinstance(predictions, list) or not predictions:
            raise LifecycleVerificationError(f"Prediction snapshot has no fixtures: {path}")
        fixture_keys = []
        for prediction in predictions:
            if not isinstance(prediction, dict):
                raise LifecycleVerificationError(f"Prediction snapshot has an invalid fixture: {path}")
            fixture_keys.append(_required_text(prediction.get("fixture_key"), "Prediction fixture key"))
        if len(set(fixture_keys)) != len(fixture_keys):
            raise LifecycleVerificationError(f"Prediction snapshot has duplicate fixture keys: {path}")
        if snapshot_id in indexed:
            raise LifecycleVerificationError(f"Duplicate prediction snapshot ID: {snapshot_id}")
        indexed[snapshot_id] = {
            "path": str(path.resolve()),
            "sha256": _sha256_file(path),
            "fixture_keys": fixture_keys,
        }
    return indexed


def _read_result_records(
    result_dir: Path,
    profile_id: str,
    snapshots: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, str]]]:
    indexed: dict[str, dict[str, dict[str, str]]] = {}
    if not result_dir.is_dir():
        return indexed
    for path in sorted(result_dir.glob("*.json")):
        record = _read_json_object(path, "Result archive")
        if record.get("schema_version") != 1 or record.get("record_type") != "ft90_result_archive":
            raise LifecycleVerificationError(f"Archive record is not a version 1 ft90 result archive: {path}")
        if record.get("competition_id") != profile_id:
            raise LifecycleVerificationError(f"Result archive crosses the selected profile: {path}")
        if record.get("result_scope") != "ft90":
            raise LifecycleVerificationError(f"Result archive is not scoped to ft90: {path}")
        snapshot_id = _required_text(record.get("snapshot_id"), "Result snapshot ID")
        snapshot = snapshots.get(snapshot_id)
        if snapshot is None:
            raise LifecycleVerificationError(f"Result archive references an unknown snapshot: {path}")
        if record.get("snapshot_sha256") != snapshot["sha256"]:
            raise LifecycleVerificationError(f"Result archive snapshot SHA-256 does not match: {path}")
        fixture_key = _required_text(record.get("fixture_key"), "Result fixture key")
        if fixture_key not in snapshot["fixture_keys"]:
            raise LifecycleVerificationError(f"Result archive references an unknown fixture: {path}")
        snapshot_results = indexed.setdefault(snapshot_id, {})
        if fixture_key in snapshot_results:
            raise LifecycleVerificationError(
                f"Duplicate result archive for snapshot {snapshot_id} fixture {fixture_key}."
            )
        snapshot_results[fixture_key] = {"path": str(path.resolve())}
    return indexed


def _read_evaluation_records(
    evaluation_dir: Path,
    profile_id: str,
    snapshots: dict[str, dict[str, Any]],
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    if not evaluation_dir.is_dir():
        return indexed
    for path in sorted(evaluation_dir.glob("*.json")):
        record = _read_json_object(path, "Evaluation report")
        if record.get("schema_version") != 1 or record.get("record_type") != "prediction_archive_evaluation":
            raise LifecycleVerificationError(f"Archive record is not a version 1 evaluation report: {path}")
        if record.get("competition_id") != profile_id:
            raise LifecycleVerificationError(f"Evaluation report crosses the selected profile: {path}")
        evaluation_id = _required_text(record.get("evaluation_id"), "Evaluation ID")
        snapshot_ref = record.get("snapshot")
        if not isinstance(snapshot_ref, dict):
            raise LifecycleVerificationError(f"Evaluation report has no snapshot reference: {path}")
        snapshot_id = _required_text(snapshot_ref.get("snapshot_id"), "Evaluation snapshot ID")
        snapshot = snapshots.get(snapshot_id)
        if snapshot is None:
            raise LifecycleVerificationError(f"Evaluation report references an unknown snapshot: {path}")
        if snapshot_ref.get("sha256") != snapshot["sha256"]:
            raise LifecycleVerificationError(f"Evaluation snapshot SHA-256 does not match: {path}")
        if snapshot_id in indexed:
            raise LifecycleVerificationError(f"Duplicate evaluation report for snapshot {snapshot_id}.")
        indexed[snapshot_id] = {
            "path": str(path.resolve()),
            "evaluation_id": evaluation_id,
        }
    return indexed


def _read_checkpoint_records(
    checkpoint_dir: Path,
    profile_id: str,
    snapshots: dict[str, dict[str, Any]],
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    if not checkpoint_dir.is_dir():
        return indexed
    for path in sorted(checkpoint_dir.glob("*.json")):
        record = _read_json_object(path, "Lifecycle checkpoint")
        if record.get("schema_version") != 1 or record.get("record_type") != "prediction_lifecycle_checkpoint":
            raise LifecycleVerificationError(f"Record is not a version 1 lifecycle checkpoint: {path}")
        if record.get("competition_id") != profile_id:
            raise LifecycleVerificationError(f"Lifecycle checkpoint crosses the selected profile: {path}")
        evaluation_ref = record.get("evaluation")
        if not isinstance(evaluation_ref, dict):
            raise LifecycleVerificationError(f"Lifecycle checkpoint has no evaluation reference: {path}")
        snapshot_id = _required_text(evaluation_ref.get("snapshot_id"), "Checkpoint snapshot ID")
        snapshot = snapshots.get(snapshot_id)
        if snapshot is None:
            raise LifecycleVerificationError(f"Lifecycle checkpoint references an unknown snapshot: {path}")
        if evaluation_ref.get("snapshot_sha256") != snapshot["sha256"]:
            raise LifecycleVerificationError(f"Lifecycle checkpoint snapshot SHA-256 does not match: {path}")
        if snapshot_id in indexed:
            raise LifecycleVerificationError(f"Duplicate lifecycle checkpoint for snapshot {snapshot_id}.")
        indexed[snapshot_id] = {"path": str(path.resolve())}
    return indexed


def _read_monitor_records(monitor_dir: Path, profile_id: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    if not monitor_dir.is_dir():
        return records
    for path in sorted(monitor_dir.glob("*.json")):
        record = _read_json_object(path, "Performance monitor")
        if record.get("schema_version") != 1 or record.get("record_type") != "prediction_performance_monitor":
            raise LifecycleVerificationError(f"Record is not a version 1 performance monitor: {path}")
        if record.get("competition_id") != profile_id:
            raise LifecycleVerificationError(f"Performance monitor crosses the selected profile: {path}")
        records.append({"path": str(path.resolve())})
    return records


def _lifecycle_status_summary(
    snapshots: list[dict[str, Any]],
    performance_monitor_report_count: int,
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for snapshot in snapshots:
        status = snapshot["status"]
        counts[status] = counts.get(status, 0) + 1
    if not snapshots:
        overall_status = "ready_for_pre_match_snapshot"
        next_action = "create_pre_match_snapshot_from_verified_future_fixtures"
    elif all(snapshot["status"] == "closed_loop_verified" for snapshot in snapshots):
        overall_status = "all_snapshots_closed_loop_verified"
        next_action = "prepare_next_pre_match_snapshot"
    else:
        overall_status = "action_required"
        next_action = "complete_pending_snapshot_lifecycle_steps"
    return {
        "snapshot_count": len(snapshots),
        "status_counts": counts,
        "performance_monitor_report_count": performance_monitor_report_count,
        "overall_status": overall_status,
        "next_action": next_action,
    }


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise LifecycleVerificationError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise LifecycleVerificationError(f"{label} must be a JSON object: {path}")
    return value


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise LifecycleVerificationError(f"{label} is missing or invalid.")
    return value


def _read_evaluation(path: Path, profile_id: str) -> dict[str, Any]:
    try:
        evaluation = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise LifecycleVerificationError(f"Evaluation report is not valid JSON: {path}") from error
    if not isinstance(evaluation, dict):
        raise LifecycleVerificationError("Evaluation report must be a JSON object.")
    if evaluation.get("schema_version") != 1 or evaluation.get("record_type") != "prediction_archive_evaluation":
        raise LifecycleVerificationError("Input must be a version 1 prediction archive evaluation.")
    if evaluation.get("competition_id") != profile_id:
        raise LifecycleVerificationError("Evaluation report does not belong to the selected profile.")
    if not isinstance(evaluation.get("evaluation_id"), str) or not evaluation["evaluation_id"]:
        raise LifecycleVerificationError("Evaluation report is missing evaluation_id.")
    snapshot = evaluation.get("snapshot")
    evaluations = evaluation.get("evaluations")
    if not isinstance(snapshot, dict) or not isinstance(evaluations, list) or not evaluations:
        raise LifecycleVerificationError("Evaluation report must include a snapshot reference and at least one fixture.")
    if snapshot.get("fixture_count") != len(evaluations):
        raise LifecycleVerificationError("Evaluation report fixture count does not match its evaluated fixtures.")
    return evaluation


def _validate_snapshot_reference(evaluation: dict[str, Any]) -> dict[str, Any]:
    reference = evaluation["snapshot"]
    snapshot_path = Path(str(reference.get("path", "")))
    if not snapshot_path.is_file():
        raise LifecycleVerificationError(f"Evaluated snapshot does not exist: {snapshot_path}")
    if reference.get("sha256") != _sha256_file(snapshot_path):
        raise LifecycleVerificationError("Evaluated snapshot SHA-256 does not match the referenced snapshot.")
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise LifecycleVerificationError("Evaluated snapshot is not valid JSON.") from error
    if not isinstance(snapshot, dict) or snapshot.get("record_type") != "prediction_snapshot":
        raise LifecycleVerificationError("Referenced snapshot is not a prediction snapshot.")
    if snapshot.get("snapshot_id") != reference.get("snapshot_id"):
        raise LifecycleVerificationError("Evaluation snapshot ID does not match the referenced snapshot.")
    return snapshot


def _index_matches(matches: list[TeamMatchRecord]) -> dict[tuple[str, str, str], TeamMatchRecord]:
    indexed: dict[tuple[str, str, str], TeamMatchRecord] = {}
    for match in matches:
        if match.kickoff_utc is None:
            raise LifecycleVerificationError("Curated training data has a match without kickoff_utc.")
        key = (
            match.kickoff_utc.isoformat().replace("+00:00", "Z"),
            match.team_a_id,
            match.team_b_id,
        )
        if key in indexed:
            raise LifecycleVerificationError("Curated training data contains duplicate fixture identities.")
        indexed[key] = match
    return indexed


def _validated_evaluation_item(item: object, profile_id: str) -> tuple[dict[str, Any], dict[str, int]]:
    if not isinstance(item, dict):
        raise LifecycleVerificationError("Evaluation report contains an invalid fixture entry.")
    fixture = item.get("fixture")
    actual = item.get("actual")
    if not isinstance(fixture, dict) or not isinstance(actual, dict):
        raise LifecycleVerificationError("Evaluation fixture or actual result is invalid.")
    required_fixture_keys = {
        "competition_id",
        "team_a_id",
        "team_b_id",
        "kickoff_utc",
    }
    if not required_fixture_keys <= set(fixture):
        raise LifecycleVerificationError("Evaluation fixture is missing stable identity fields.")
    if fixture["competition_id"] != profile_id:
        raise LifecycleVerificationError("Evaluation fixture crosses the selected profile boundary.")
    if actual.get("result_scope") != "ft90":
        raise LifecycleVerificationError("Evaluation actual result must be scoped to ft90.")
    values = {key: actual.get(key) for key in ("ht_a", "ht_b", "ft_a", "ft_b")}
    if any(not isinstance(value, int) for value in values.values()):
        raise LifecycleVerificationError("Evaluation actual result goals must be integers.")
    if values["ht_a"] > values["ft_a"] or values["ht_b"] > values["ft_b"]:
        raise LifecycleVerificationError("Evaluation actual half-time goals cannot exceed ft90 goals.")
    return fixture, values


def _fixture_identity(fixture: dict[str, Any]) -> tuple[str, str, str]:
    kickoff = str(fixture["kickoff_utc"])
    if kickoff.endswith("+00:00"):
        kickoff = f"{kickoff[:-6]}Z"
    return kickoff, str(fixture["team_a_id"]), str(fixture["team_b_id"])


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
