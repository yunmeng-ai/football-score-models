from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from wc90.catalog import CatalogIntegrityError, query_local_catalog, sync_local_catalog
from wc90.cli import main


def _write_record(path: Path, record: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _write_lifecycle_records(root: Path) -> dict[str, Path]:
    archive_dir = root / "archive"
    lifecycle_dir = root / "lifecycle"
    monitor_dir = root / "monitor"
    status_dir = root / "status"
    snapshot_path = _write_record(
        archive_dir / "k_league_1" / "snapshot-a.json",
        {
            "schema_version": 1,
            "record_type": "prediction_snapshot",
            "snapshot_id": "snapshot-a",
            "competition_id": "k_league_1",
            "created_at_utc": "2026-07-22T07:00:00Z",
            "as_of_utc": "2026-07-22T06:59:00Z",
            "predictions": [
                {
                    "fixture_key": "fixture-a",
                    "fixture": {
                        "competition_id": "k_league_1",
                        "team_a": "SEOUL",
                        "team_b": "POHANG",
                        "team_a_id": "seoul",
                        "team_b_id": "pohang",
                        "kickoff_utc": "2026-07-22T10:30:00Z",
                    },
                    "prediction": {"ft90_result_probs": {"team_a_win": 0.5, "draw": 0.3, "team_b_win": 0.2}},
                }
            ],
        },
    )
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    _write_record(
        archive_dir / "k_league_1" / "results" / "snapshot-a__fixture-a.json",
        {
            "schema_version": 1,
            "record_type": "ft90_result_archive",
            "snapshot_id": "snapshot-a",
            "snapshot_sha256": snapshot_sha256,
            "competition_id": "k_league_1",
            "fixture_key": "fixture-a",
            "result_scope": "ft90",
            "result": {"ht_a": 1, "ht_b": 0, "ft_a": 2, "ft_b": 1},
        },
    )
    evaluation_path = _write_record(
        archive_dir / "k_league_1" / "evaluations" / "evaluation-a.json",
        {
            "schema_version": 1,
            "record_type": "prediction_archive_evaluation",
            "evaluation_id": "evaluation-a",
            "competition_id": "k_league_1",
            "snapshot": {"snapshot_id": "snapshot-a", "sha256": snapshot_sha256},
        },
    )
    _write_record(
        lifecycle_dir / "k_league_1" / "checkpoint-a.json",
        {
            "schema_version": 1,
            "record_type": "prediction_lifecycle_checkpoint",
            "competition_id": "k_league_1",
            "evaluation": {
                "path": str(evaluation_path),
                "evaluation_id": "evaluation-a",
                "snapshot_id": "snapshot-a",
                "snapshot_sha256": snapshot_sha256,
            },
        },
    )
    _write_record(
        monitor_dir / "k_league_1" / "monitor-a.json",
        {
            "schema_version": 1,
            "record_type": "prediction_performance_monitor",
            "competition_id": "k_league_1",
            "monitoring": {"matches_evaluated": 1},
        },
    )
    _write_record(
        status_dir / "k_league_1" / "status-a.json",
        {
            "schema_version": 1,
            "record_type": "prediction_lifecycle_status",
            "competition_id": "k_league_1",
            "created_at_utc": "2026-07-22T07:30:00Z",
            "snapshots": [
                {
                    "snapshot_id": "snapshot-a",
                    "status": "closed_loop_verified",
                    "next_action": "prepare_next_pre_match_snapshot",
                }
            ],
            "summary": {"overall_status": "all_snapshots_closed_loop_verified"},
        },
    )
    return {
        "archive_dir": archive_dir,
        "lifecycle_dir": lifecycle_dir,
        "monitor_dir": monitor_dir,
        "status_dir": status_dir,
        "snapshot_path": snapshot_path,
    }


def test_sync_local_catalog_indexes_immutable_lifecycle_records(tmp_path):
    paths = _write_lifecycle_records(tmp_path)
    database_path = tmp_path / "catalog.sqlite"

    summary = sync_local_catalog(
        database_path=database_path,
        archive_dir=paths["archive_dir"],
        lifecycle_dir=paths["lifecycle_dir"],
        monitor_dir=paths["monitor_dir"],
        status_dir=paths["status_dir"],
    )

    assert summary["source_document_count"] == 6
    assert summary["inserted_document_count"] == 6
    assert summary["record_type_counts"]["prediction_snapshot"] == 1
    assert summary["competition_counts"] == {"k_league_1": 6}
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 6
        fixture = connection.execute(
            "SELECT team_a, team_b, team_a_win_probability FROM snapshot_fixtures"
        ).fetchone()
        assert fixture == ("SEOUL", "POHANG", 0.5)
        result = connection.execute("SELECT ft_a, ft_b FROM result_archives").fetchone()
        assert result == (2, 1)

    second_summary = sync_local_catalog(
        database_path=database_path,
        archive_dir=paths["archive_dir"],
        lifecycle_dir=paths["lifecycle_dir"],
        monitor_dir=paths["monitor_dir"],
        status_dir=paths["status_dir"],
    )
    assert second_summary["inserted_document_count"] == 0
    assert second_summary["existing_document_count"] == 6


def test_sync_local_catalog_rejects_a_changed_immutable_source_path(tmp_path):
    paths = _write_lifecycle_records(tmp_path)
    database_path = tmp_path / "catalog.sqlite"
    sync_local_catalog(
        database_path=database_path,
        archive_dir=paths["archive_dir"],
        lifecycle_dir=paths["lifecycle_dir"],
        monitor_dir=paths["monitor_dir"],
        status_dir=paths["status_dir"],
    )
    snapshot = json.loads(paths["snapshot_path"].read_text(encoding="utf-8"))
    snapshot["created_at_utc"] = "2026-07-22T07:01:00Z"
    paths["snapshot_path"].write_text(json.dumps(snapshot), encoding="utf-8")

    with pytest.raises(CatalogIntegrityError, match="Immutable source changed"):
        sync_local_catalog(
            database_path=database_path,
            archive_dir=paths["archive_dir"],
            lifecycle_dir=paths["lifecycle_dir"],
            monitor_dir=paths["monitor_dir"],
            status_dir=paths["status_dir"],
        )


def test_cli_sync_catalog_creates_a_queryable_local_database(tmp_path, capsys):
    paths = _write_lifecycle_records(tmp_path)
    database_path = tmp_path / "catalog.sqlite"

    assert main(
        [
            "sync-catalog",
            "--database",
            str(database_path),
            "--archive-dir",
            str(paths["archive_dir"]),
            "--lifecycle-dir",
            str(paths["lifecycle_dir"]),
            "--monitor-dir",
            str(paths["monitor_dir"]),
            "--status-dir",
            str(paths["status_dir"]),
        ]
    ) == 0

    assert capsys.readouterr().out.strip() == "6"
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 6


def test_query_local_catalog_returns_fixture_lifecycle_without_writing_database(tmp_path):
    paths = _write_lifecycle_records(tmp_path)
    database_path = tmp_path / "catalog.sqlite"
    sync_local_catalog(
        database_path=database_path,
        archive_dir=paths["archive_dir"],
        lifecycle_dir=paths["lifecycle_dir"],
        monitor_dir=paths["monitor_dir"],
        status_dir=paths["status_dir"],
    )
    database_before = database_path.read_bytes()

    payload = query_local_catalog(
        database_path=database_path,
        competition_id="k_league_1",
        lifecycle_status="closed_loop_verified",
    )

    assert payload["filters"] == {
        "competition_id": "k_league_1",
        "lifecycle_status": "closed_loop_verified",
    }
    assert payload["competitions"][0]["document_count"] == 6
    fixture = payload["fixtures"][0]
    assert fixture["fixture"]["team_a"] == "SEOUL"
    assert fixture["ft90_result_probabilities"] == {
        "team_a_win": 0.5,
        "draw": 0.3,
        "team_b_win": 0.2,
    }
    assert fixture["result_archive"]["ft_a"] == 2
    assert fixture["lifecycle"] == {
        "status": "closed_loop_verified",
        "next_action": "prepare_next_pre_match_snapshot",
    }
    assert database_path.read_bytes() == database_before


def test_cli_catalog_query_prints_read_only_fixture_data(tmp_path, capsys):
    paths = _write_lifecycle_records(tmp_path)
    database_path = tmp_path / "catalog.sqlite"
    sync_local_catalog(
        database_path=database_path,
        archive_dir=paths["archive_dir"],
        lifecycle_dir=paths["lifecycle_dir"],
        monitor_dir=paths["monitor_dir"],
        status_dir=paths["status_dir"],
    )

    assert main(
        [
            "catalog-query",
            "--database",
            str(database_path),
            "--competition-id",
            "k_league_1",
        ]
    ) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["fixtures"][0]["fixture_key"] == "fixture-a"
    assert payload["fixtures"][0]["lifecycle"]["status"] == "closed_loop_verified"
