from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from wc90.cli import main
from wc90.lifecycle import LifecycleVerificationError, build_lifecycle_status


def _write_snapshot(archive_dir: Path, *, profile_id: str, snapshot_id: str, fixture_keys: list[str]) -> Path:
    profile_dir = archive_dir / profile_id
    profile_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = profile_dir / f"{snapshot_id}.json"
    snapshot_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "prediction_snapshot",
                "snapshot_id": snapshot_id,
                "competition_id": profile_id,
                "predictions": [
                    {
                        "fixture_key": fixture_key,
                        "fixture": {"competition_id": profile_id},
                        "prediction": {},
                    }
                    for fixture_key in fixture_keys
                ],
            }
        ),
        encoding="utf-8",
    )
    return snapshot_path


def _write_result(
    archive_dir: Path,
    *,
    profile_id: str,
    snapshot_id: str,
    snapshot_sha256: str,
    fixture_key: str,
) -> None:
    path = archive_dir / profile_id / "results" / f"{snapshot_id}__{fixture_key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "ft90_result_archive",
                "competition_id": profile_id,
                "snapshot_id": snapshot_id,
                "snapshot_sha256": snapshot_sha256,
                "fixture_key": fixture_key,
                "result_scope": "ft90",
            }
        ),
        encoding="utf-8",
    )


def _write_evaluation(
    archive_dir: Path,
    *,
    profile_id: str,
    snapshot_id: str,
    snapshot_sha256: str,
) -> Path:
    path = archive_dir / profile_id / "evaluations" / f"evaluation-{snapshot_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "prediction_archive_evaluation",
                "evaluation_id": f"evaluation-{snapshot_id}",
                "competition_id": profile_id,
                "snapshot": {
                    "snapshot_id": snapshot_id,
                    "sha256": snapshot_sha256,
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_checkpoint(
    lifecycle_dir: Path,
    *,
    profile_id: str,
    snapshot_id: str,
    snapshot_sha256: str,
    evaluation_path: Path,
) -> None:
    path = lifecycle_dir / profile_id / f"checkpoint-{snapshot_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "prediction_lifecycle_checkpoint",
                "competition_id": profile_id,
                "evaluation": {
                    "path": str(evaluation_path),
                    "snapshot_id": snapshot_id,
                    "snapshot_sha256": snapshot_sha256,
                },
            }
        ),
        encoding="utf-8",
    )


def _write_monitor(monitor_dir: Path, *, profile_id: str) -> None:
    path = monitor_dir / profile_id / "monitor.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "prediction_performance_monitor",
                "competition_id": profile_id,
            }
        ),
        encoding="utf-8",
    )


def test_lifecycle_status_marks_a_completed_snapshot_as_closed_loop_verified(tmp_path):
    archive_dir = tmp_path / "archive"
    lifecycle_dir = tmp_path / "lifecycle"
    monitor_dir = tmp_path / "monitor"
    snapshot_path = _write_snapshot(
        archive_dir,
        profile_id="k_league_1",
        snapshot_id="k1-snapshot",
        fixture_keys=["fixture-a"],
    )
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    _write_result(
        archive_dir,
        profile_id="k_league_1",
        snapshot_id="k1-snapshot",
        snapshot_sha256=snapshot_sha256,
        fixture_key="fixture-a",
    )
    evaluation_path = _write_evaluation(
        archive_dir,
        profile_id="k_league_1",
        snapshot_id="k1-snapshot",
        snapshot_sha256=snapshot_sha256,
    )
    _write_checkpoint(
        lifecycle_dir,
        profile_id="k_league_1",
        snapshot_id="k1-snapshot",
        snapshot_sha256=snapshot_sha256,
        evaluation_path=evaluation_path,
    )
    _write_monitor(monitor_dir, profile_id="k_league_1")
    output_path = tmp_path / "status.json"

    report = build_lifecycle_status(
        profile_id="k_league_1",
        archive_dir=archive_dir,
        lifecycle_dir=lifecycle_dir,
        monitor_dir=monitor_dir,
        output_path=output_path,
    )

    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    assert report["summary"]["overall_status"] == "all_snapshots_closed_loop_verified"
    assert report["summary"]["performance_monitor_report_count"] == 1
    assert report["snapshots"][0]["status"] == "closed_loop_verified"
    assert report["snapshots"][0]["next_action"] == "prepare_next_pre_match_snapshot"

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_lifecycle_status(
            profile_id="k_league_1",
            archive_dir=archive_dir,
            lifecycle_dir=lifecycle_dir,
            monitor_dir=monitor_dir,
            output_path=output_path,
        )


def test_lifecycle_status_marks_missing_ft90_archives_as_waiting_for_results(tmp_path):
    archive_dir = tmp_path / "archive"
    snapshot_path = _write_snapshot(
        archive_dir,
        profile_id="brazil_serie_a",
        snapshot_id="brazil-snapshot",
        fixture_keys=["fixture-a", "fixture-b"],
    )
    _write_result(
        archive_dir,
        profile_id="brazil_serie_a",
        snapshot_id="brazil-snapshot",
        snapshot_sha256=hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
        fixture_key="fixture-a",
    )

    report = build_lifecycle_status(
        profile_id="brazil_serie_a",
        archive_dir=archive_dir,
        lifecycle_dir=tmp_path / "lifecycle",
        monitor_dir=tmp_path / "monitor",
        output_path=tmp_path / "status.json",
    )

    assert report["summary"]["overall_status"] == "action_required"
    assert report["snapshots"][0]["status"] == "waiting_for_ft90_results"
    assert report["snapshots"][0]["missing_result_fixture_keys"] == ["fixture-b"]
    assert report["snapshots"][0]["next_action"] == "archive_missing_ft90_results"


def test_lifecycle_status_rejects_a_cross_competition_result_archive(tmp_path):
    archive_dir = tmp_path / "archive"
    snapshot_path = _write_snapshot(
        archive_dir,
        profile_id="k_league_1",
        snapshot_id="k1-snapshot",
        fixture_keys=["fixture-a"],
    )
    _write_result(
        archive_dir,
        profile_id="k_league_1",
        snapshot_id="k1-snapshot",
        snapshot_sha256=hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
        fixture_key="fixture-a",
    )
    result_path = archive_dir / "k_league_1" / "results" / "k1-snapshot__fixture-a.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["competition_id"] = "brazil_serie_a"
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(LifecycleVerificationError, match="Result archive crosses the selected profile"):
        build_lifecycle_status(
            profile_id="k_league_1",
            archive_dir=archive_dir,
            lifecycle_dir=tmp_path / "lifecycle",
            monitor_dir=tmp_path / "monitor",
            output_path=tmp_path / "status.json",
        )


def test_cli_lifecycle_status_writes_an_immutable_report(tmp_path):
    archive_dir = tmp_path / "archive"
    _write_snapshot(
        archive_dir,
        profile_id="k_league_1",
        snapshot_id="k1-snapshot",
        fixture_keys=["fixture-a"],
    )
    output_path = tmp_path / "status.json"

    assert (
        main(
            [
                "lifecycle-status",
                "--profile",
                "k_league_1",
                "--archive-dir",
                str(archive_dir),
                "--lifecycle-dir",
                str(tmp_path / "lifecycle"),
                "--monitor-dir",
                str(tmp_path / "monitor"),
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["summary"]["overall_status"] == "action_required"
    assert report["snapshots"][0]["status"] == "waiting_for_ft90_results"
