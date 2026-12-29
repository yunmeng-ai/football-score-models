from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from wc90.lifecycle import LifecycleVerificationError, verify_training_update


FIELDS = [
    "date",
    "team_a",
    "team_b",
    "neutral",
    "stage",
    "ft_a",
    "ft_b",
    "ht_a",
    "ht_b",
    "competition_id",
    "season",
    "team_a_id",
    "team_b_id",
    "kickoff_utc",
    "result_scope",
]


def _write_matches(path: Path, *, ft_a: int = 2) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "date": "2026-07-22",
                "team_a": "SEOUL",
                "team_b": "POHANG",
                "neutral": "false",
                "stage": "regular-season",
                "ft_a": str(ft_a),
                "ft_b": "1",
                "ht_a": "1",
                "ht_b": "0",
                "competition_id": "k_league_1",
                "season": "2026-27",
                "team_a_id": "seoul",
                "team_b_id": "pohang",
                "kickoff_utc": "2026-07-22T10:30:00Z",
                "result_scope": "ft90",
            }
        )


def _write_evaluation(tmp_path: Path) -> tuple[Path, Path]:
    snapshot_path = tmp_path / "snapshot.json"
    snapshot = {
        "schema_version": 1,
        "record_type": "prediction_snapshot",
        "snapshot_id": "k1-test-snapshot",
        "competition_id": "k_league_1",
        "model_strategy": {"model_type": "venue_split_poisson"},
        "model_config": {"max_goals": 7},
    }
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    evaluation_path = tmp_path / "evaluation.json"
    evaluation = {
        "schema_version": 1,
        "record_type": "prediction_archive_evaluation",
        "evaluation_id": "k1-test-evaluation",
        "competition_id": "k_league_1",
        "snapshot": {
            "path": str(snapshot_path),
            "sha256": snapshot_sha256,
            "snapshot_id": "k1-test-snapshot",
            "fixture_count": 1,
        },
        "evaluations": [
            {
                "fixture_key": "fixture-1",
                "fixture": {
                    "competition_id": "k_league_1",
                    "team_a_id": "seoul",
                    "team_b_id": "pohang",
                    "kickoff_utc": "2026-07-22T10:30:00Z",
                },
                "actual": {
                    "result_scope": "ft90",
                    "ht_a": 1,
                    "ht_b": 0,
                    "ft_a": 2,
                    "ft_b": 1,
                },
            }
        ],
    }
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
    return snapshot_path, evaluation_path


def test_verify_training_update_writes_an_immutable_checkpoint(tmp_path):
    _, evaluation_path = _write_evaluation(tmp_path)
    matches_path = tmp_path / "curated.csv"
    output_path = tmp_path / "checkpoint.json"
    _write_matches(matches_path)

    checkpoint = verify_training_update(
        profile_id="k_league_1",
        evaluation_path=evaluation_path,
        matches_path=matches_path,
        output_path=output_path,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved == checkpoint
    assert checkpoint["record_type"] == "prediction_lifecycle_checkpoint"
    assert checkpoint["verified_evaluated_fixture_count"] == 1
    assert checkpoint["validation"]["manual_result_archives_not_written_directly_to_training_data"]

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        verify_training_update(
            profile_id="k_league_1",
            evaluation_path=evaluation_path,
            matches_path=matches_path,
            output_path=output_path,
        )


def test_verify_training_update_rejects_a_curated_score_that_differs_from_evaluation(tmp_path):
    _, evaluation_path = _write_evaluation(tmp_path)
    matches_path = tmp_path / "curated.csv"
    _write_matches(matches_path, ft_a=3)

    with pytest.raises(LifecycleVerificationError, match="differs from the evaluated ft90 result"):
        verify_training_update(
            profile_id="k_league_1",
            evaluation_path=evaluation_path,
            matches_path=matches_path,
            output_path=tmp_path / "checkpoint.json",
        )
