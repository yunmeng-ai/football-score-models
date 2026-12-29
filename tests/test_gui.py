from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from wc90 import cli
from wc90.catalog import sync_local_catalog
from wc90.gui import (
    DEFAULT_TEAM_DISPLAY_NAMES_PATH,
    _filter_experiment_predictions_to_active_sources,
    _filter_future_fixtures_to_active_sources,
    _latest_snapshot_per_fixture,
    _load_team_display_names,
    create_gui_server,
)


def _write_record(path: Path, record: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _create_catalog_database(root: Path) -> Path:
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
                    "prediction": {
                        "ft90_result_probs": {
                            "team_a_win": 0.5,
                            "draw": 0.3,
                            "team_b_win": 0.2,
                        }
                    },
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
    database_path = root / "catalog.sqlite"
    sync_local_catalog(
        database_path=database_path,
        archive_dir=archive_dir,
        lifecycle_dir=lifecycle_dir,
        monitor_dir=monitor_dir,
        status_dir=status_dir,
    )
    return database_path


def _read(url: str) -> tuple[int, str, bytes]:
    with urlopen(url, timeout=5) as response:
        return response.status, response.headers.get_content_type(), response.read()


def _post(url: str, payload: object = None) -> tuple[int, str, bytes]:
    data = json.dumps({} if payload is None else payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=5) as response:
        return response.status, response.headers.get_content_type(), response.read()


def _write_k1_match_csv(path: Path) -> None:
    fieldnames = [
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "date": "2026-07-22",
                "team_a": "SEOUL",
                "team_b": "POHANG",
                "neutral": "false",
                "stage": "regular-season",
                "ft_a": "2",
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


def _create_k1_action_catalog(
    root: Path,
    *,
    lifecycle_status: str,
    with_evaluation: bool = False,
) -> tuple[Path, Path, str]:
    data_root = root / "data"
    archive_dir = data_root / "prediction_archive"
    lifecycle_dir = data_root / "lifecycle"
    monitor_dir = data_root / "performance_monitor"
    status_dir = data_root / "lifecycle_status"
    database_path = data_root / "catalog" / "prediction_catalog.sqlite"
    snapshot_id = "k1-action-snapshot"
    fixture_key = "k1-action-fixture"
    fixture = {
        "competition_id": "k_league_1",
        "team_a": "SEOUL",
        "team_b": "POHANG",
        "team_a_id": "seoul",
        "team_b_id": "pohang",
        "kickoff_utc": "2026-07-22T10:30:00Z",
    }
    snapshot_path = _write_record(
        archive_dir / "k_league_1" / f"{snapshot_id}.json",
        {
            "schema_version": 1,
            "record_type": "prediction_snapshot",
            "snapshot_id": snapshot_id,
            "competition_id": "k_league_1",
            "created_at_utc": "2026-07-22T07:00:00Z",
            "model_strategy": {"model_type": "venue_split_poisson"},
            "model_config": {"max_goals": 7},
            "predictions": [
                {
                    "fixture_key": fixture_key,
                    "fixture": fixture,
                    "prediction": {
                        "ft90_result_probs": {
                            "team_a_win": 0.5,
                            "draw": 0.3,
                            "team_b_win": 0.2,
                        }
                    },
                }
            ],
        },
    )
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    if with_evaluation:
        _write_record(
            archive_dir / "k_league_1" / "results" / f"{snapshot_id}__{fixture_key}.json",
            {
                "schema_version": 1,
                "record_type": "ft90_result_archive",
                "snapshot_id": snapshot_id,
                "snapshot_sha256": snapshot_sha256,
                "competition_id": "k_league_1",
                "fixture_key": fixture_key,
                "result_scope": "ft90",
                "result": {"ht_a": 1, "ht_b": 0, "ft_a": 2, "ft_b": 1},
            },
        )
        _write_record(
            archive_dir / "k_league_1" / "evaluations" / "k1-action-evaluation.json",
            {
                "schema_version": 1,
                "record_type": "prediction_archive_evaluation",
                "evaluation_id": "k1-action-evaluation",
                "competition_id": "k_league_1",
                "snapshot": {
                    "path": str(snapshot_path),
                    "sha256": snapshot_sha256,
                    "snapshot_id": snapshot_id,
                    "fixture_count": 1,
                },
                "evaluations": [
                    {
                        "fixture_key": fixture_key,
                        "fixture": fixture,
                        "actual": {
                            "result_scope": "ft90",
                            "ht_a": 1,
                            "ht_b": 0,
                            "ft_a": 2,
                            "ft_b": 1,
                        },
                    }
                ],
            },
        )
    _write_record(
        status_dir / "k_league_1" / "initial.json",
        {
            "schema_version": 1,
            "record_type": "prediction_lifecycle_status",
            "competition_id": "k_league_1",
            "created_at_utc": "2026-07-23T07:30:00Z",
            "snapshots": [
                {
                    "snapshot_id": snapshot_id,
                    "status": lifecycle_status,
                    "next_action": "archive_missing_ft90_results",
                }
            ],
            "summary": {"overall_status": lifecycle_status},
        },
    )
    sync_local_catalog(
        database_path=database_path,
        archive_dir=archive_dir,
        lifecycle_dir=lifecycle_dir,
        monitor_dir=monitor_dir,
        status_dir=status_dir,
    )
    return data_root, database_path, snapshot_id


def _add_brazil_waiting_snapshot(data_root: Path, database_path: Path) -> str:
    archive_dir = data_root / "prediction_archive"
    lifecycle_dir = data_root / "lifecycle"
    monitor_dir = data_root / "performance_monitor"
    status_dir = data_root / "lifecycle_status"
    snapshot_id = "brazil-action-snapshot"
    fixture_key = "brazil-action-fixture"
    fixture = {
        "competition_id": "brazil_serie_a",
        "team_a": "Botafogo",
        "team_b": "Vitória",
        "team_a_id": "espn-6086",
        "team_b_id": "espn-3457",
        "kickoff_utc": "2026-07-23T22:30:00Z",
    }
    _write_record(
        archive_dir / "brazil_serie_a" / f"{snapshot_id}.json",
        {
            "schema_version": 1,
            "record_type": "prediction_snapshot",
            "snapshot_id": snapshot_id,
            "competition_id": "brazil_serie_a",
            "created_at_utc": "2026-07-23T03:33:01Z",
            "model_strategy": {"model_type": "venue_split_poisson"},
            "model_config": {"max_goals": 7},
            "predictions": [
                {
                    "fixture_key": fixture_key,
                    "fixture": fixture,
                    "prediction": {
                        "ft90_result_probs": {
                            "team_a_win": 0.6,
                            "draw": 0.2,
                            "team_b_win": 0.2,
                        }
                    },
                }
            ],
        },
    )
    _write_record(
        status_dir / "brazil_serie_a" / "initial.json",
        {
            "schema_version": 1,
            "record_type": "prediction_lifecycle_status",
            "competition_id": "brazil_serie_a",
            "created_at_utc": "2026-07-23T07:30:00Z",
            "snapshots": [
                {
                    "snapshot_id": snapshot_id,
                    "status": "waiting_for_ft90_results",
                    "next_action": "archive_missing_ft90_results",
                }
            ],
            "summary": {"overall_status": "action_required"},
        },
    )
    sync_local_catalog(
        database_path=database_path,
        archive_dir=archive_dir,
        lifecycle_dir=lifecycle_dir,
        monitor_dir=monitor_dir,
        status_dir=status_dir,
    )
    return snapshot_id


def _write_team_display_names(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "gui_team_display_names",
                "teams": {"k_league_1": {"seoul": "FC首尔", "pohang": "浦项制铁"}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def test_gui_server_uses_stable_ids_for_chinese_team_display_names(tmp_path):
    database_path = _create_catalog_database(tmp_path)
    display_names_path = _write_team_display_names(tmp_path / "team_display_names.json")
    server = create_gui_server(
        database_path=database_path,
        team_display_names_path=display_names_path,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _, _, api_body = _read(f"http://127.0.0.1:{server.server_port}/api/catalog")
        fixture = json.loads(api_body)["fixtures"][0]["fixture"]
        assert fixture["team_a"] == "SEOUL"
        assert fixture["team_a_display"] == "FC首尔"
        assert fixture["team_b_display"] == "浦项制铁"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_default_display_names_cover_current_brazil_serie_a_teams():
    names = _load_team_display_names(DEFAULT_TEAM_DISPLAY_NAMES_PATH)["brazil_serie_a"]

    assert {"espn-3458", "espn-1936", "espn-9967", "espn-874"}.issubset(names)
    assert names["espn-3458"] == "\u5df4\u62c9\u7eb3\u7ade\u6280"
    assert names["espn-1936"] == "\u5df4\u897f\u56fd\u9645"
    assert names["espn-9967"] == "\u5df4\u4f0a\u4e9a"
    assert names["espn-874"] == "\u79d1\u6797\u8482\u5b89"
    assert len(names) >= 20


def test_gui_hides_superseded_future_fixtures_but_keeps_history(tmp_path):
    source_dir = tmp_path / "fixture_sources" / "brazil_serie_a" / "current-capture"
    fixtures_csv = source_dir / "fixtures.csv"
    fixtures_csv.parent.mkdir(parents=True)
    fixtures_csv.write_text(
        "competition_id,team_a_id,team_b_id,kickoff_utc\n"
        "brazil_serie_a,home-active,away-active,2026-07-26T21:30:00Z\n",
        encoding="utf-8",
    )
    _write_record(
        source_dir / "manifest.json",
        {
            "schema_version": 2,
            "record_type": "upcoming_fixture_capture",
            "competition_id": "brazil_serie_a",
            "captured_at_utc": "2026-07-25T03:00:00Z",
            "coverage": {"accepted_fixture_count": 1},
            "artifacts": {
                "fixtures_csv": {
                    "path": "fixtures.csv",
                    "sha256": hashlib.sha256(fixtures_csv.read_bytes()).hexdigest(),
                }
            },
        },
    )
    fixtures = [
        {
            "fixture_key": "active",
            "competition_id": "brazil_serie_a",
            "fixture": {
                "team_a_id": "home-active",
                "team_b_id": "away-active",
                "kickoff_utc": "2026-07-26T21:30:00Z",
            },
        },
        {
            "fixture_key": "superseded-future",
            "competition_id": "brazil_serie_a",
            "fixture": {
                "team_a_id": "home-old",
                "team_b_id": "away-old",
                "kickoff_utc": "2026-07-26T21:30:00Z",
            },
        },
        {
            "fixture_key": "historic-audit",
            "competition_id": "brazil_serie_a",
            "fixture": {
                "team_a_id": "home-old",
                "team_b_id": "away-old",
                "kickoff_utc": "2026-07-24T21:30:00Z",
            },
        },
    ]

    visible = _filter_future_fixtures_to_active_sources(
        fixtures,
        tmp_path / "fixture_sources",
        now_utc=datetime(2026, 7, 25, tzinfo=timezone.utc),
    )

    assert [fixture["fixture_key"] for fixture in visible] == ["active", "historic-audit"]


def test_gui_hides_superseded_future_experiment_predictions(tmp_path):
    source_dir = tmp_path / "fixture_sources" / "brazil_serie_a" / "current-capture"
    fixtures_csv = source_dir / "fixtures.csv"
    fixtures_csv.parent.mkdir(parents=True)
    fixtures_csv.write_text(
        "competition_id,team_a_id,team_b_id,kickoff_utc\n"
        "brazil_serie_a,home-active,away-active,2026-07-26T21:30:00Z\n",
        encoding="utf-8",
    )
    _write_record(
        source_dir / "manifest.json",
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture",
            "competition_id": "brazil_serie_a",
            "captured_at_utc": "2026-07-25T03:00:00Z",
            "coverage": {"accepted_fixture_count": 1},
            "artifacts": {
                "fixtures_csv": {
                    "path": "fixtures.csv",
                    "sha256": hashlib.sha256(fixtures_csv.read_bytes()).hexdigest(),
                }
            },
        },
    )
    payload = {
        "experiments": [
            {
                "competition_id": "brazil_serie_a",
                "predictions": [
                    {
                        "fixture_key": "active",
                        "fixture": {
                            "team_a_id": "home-active",
                            "team_b_id": "away-active",
                            "kickoff_utc": "2026-07-26T21:30:00Z",
                        },
                    },
                    {
                        "fixture_key": "superseded-future",
                        "fixture": {
                            "team_a_id": "home-old",
                            "team_b_id": "away-old",
                            "kickoff_utc": "2026-07-26T21:30:00Z",
                        },
                    },
                ],
            }
        ]
    }

    _filter_experiment_predictions_to_active_sources(
        payload,
        tmp_path / "fixture_sources",
        now_utc=datetime(2026, 7, 25, tzinfo=timezone.utc),
    )

    assert [prediction["fixture_key"] for prediction in payload["experiments"][0]["predictions"]] == ["active"]


def test_gui_keeps_only_latest_experiment_for_each_current_fixture(tmp_path):
    source_dir = tmp_path / "fixture_sources" / "brazil_serie_a" / "current-capture"
    fixtures_csv = source_dir / "fixtures.csv"
    fixtures_csv.parent.mkdir(parents=True)
    fixtures_csv.write_text(
        "competition_id,team_a_id,team_b_id,kickoff_utc\n"
        "brazil_serie_a,home-active,away-active,2026-07-26T21:30:00Z\n",
        encoding="utf-8",
    )
    _write_record(
        source_dir / "manifest.json",
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture",
            "competition_id": "brazil_serie_a",
            "captured_at_utc": "2026-07-25T03:00:00Z",
            "coverage": {"accepted_fixture_count": 1},
            "artifacts": {
                "fixtures_csv": {
                    "path": "fixtures.csv",
                    "sha256": hashlib.sha256(fixtures_csv.read_bytes()).hexdigest(),
                }
            },
        },
    )
    fixture = {
        "team_a_id": "home-active",
        "team_b_id": "away-active",
        "kickoff_utc": "2026-07-26T21:30:00Z",
    }
    payload = {
        "experiments": [
            {
                "competition_id": "brazil_serie_a",
                "experiment_id": "old",
                "created_at_utc": "2026-07-24T03:00:00Z",
                "predictions": [{"fixture_key": "active", "fixture": fixture}],
            },
            {
                "competition_id": "brazil_serie_a",
                "experiment_id": "new",
                "created_at_utc": "2026-07-25T03:00:00Z",
                "predictions": [{"fixture_key": "active", "fixture": fixture}],
            },
        ]
    }

    _filter_experiment_predictions_to_active_sources(
        payload,
        tmp_path / "fixture_sources",
        now_utc=datetime(2026, 7, 25, tzinfo=timezone.utc),
    )

    assert [experiment["experiment_id"] for experiment in payload["experiments"]] == ["new"]


def test_gui_only_shows_the_latest_snapshot_for_the_same_fixture():
    older = {
        "competition_id": "k_league_1",
        "fixture_key": "fixture-a",
        "snapshot": {"snapshot_id": "older", "created_at_utc": "2026-07-24T03:45:00Z"},
    }
    newer = {
        "competition_id": "k_league_1",
        "fixture_key": "fixture-a",
        "snapshot": {"snapshot_id": "newer", "created_at_utc": "2026-07-24T04:43:00Z"},
    }
    different_fixture = {
        "competition_id": "k_league_1",
        "fixture_key": "fixture-b",
        "snapshot": {"snapshot_id": "other", "created_at_utc": "2026-07-24T04:43:00Z"},
    }

    fixtures = _latest_snapshot_per_fixture([older, different_fixture, newer])

    assert len(fixtures) == 2
    by_fixture_key = {fixture["fixture_key"]: fixture for fixture in fixtures}
    assert by_fixture_key["fixture-a"]["snapshot"]["snapshot_id"] == "newer"
    assert by_fixture_key["fixture-b"]["snapshot"]["snapshot_id"] == "other"


def test_gui_server_exposes_catalog_without_mutating_sqlite(tmp_path):
    database_path = _create_catalog_database(tmp_path)
    database_before = database_path.read_bytes()
    server = create_gui_server(database_path=database_path, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        health_status, health_type, health_body = _read(f"{base_url}/health")
        assert health_status == 200
        assert health_type == "application/json"
        assert json.loads(health_body) == {"status": "ok"}

        page_status, page_type, page_body = _read(f"{base_url}/")
        assert page_status == 200
        assert page_type == "text/html"
        assert b"90+" in page_body
        assert b'data-view="overview"' in page_body
        assert b'data-view="fixtures"' in page_body
        assert b'data-view="lifecycle"' in page_body
        assert b'data-view="experiments"' in page_body
        assert b'id="lifecycle-board"' in page_body
        assert b'class="pointer-trail-canvas"' in page_body

        asset_status, asset_type, asset_body = _read(f"{base_url}/assets/app.js")
        assert asset_status == 200
        assert asset_type in {"application/javascript", "text/javascript"}
        assert b"loadCatalog" in asset_body
        assert b"renderLifecycleBoard" in asset_body
        assert b"SCORELINE_DISPLAY_THRESHOLD" in asset_body
        assert b"scorelines_at_or_above_threshold" in asset_body
        assert b"ft90_score_probs" in asset_body
        assert b"totalGoalProbabilities" in asset_body
        assert b"scorelineBranchMarkup" in asset_body
        assert b"totalGoalsForScoreline" in asset_body
        assert b"scoreline-signal-grid" in asset_body
        assert b"animatePointerTrail" in asset_body
        assert b"drawPointerTrailRibbon" in asset_body
        assert b"pointerTrailSamples" in asset_body
        assert b"TRAIL_SAMPLE_LIFETIME" in asset_body
        assert b"createRadialGradient" in asset_body
        assert b"fixtureVerificationMarkup" in asset_body
        assert b"visibleScorelineResultProbabilities" in asset_body
        assert b"visibleScorelineProbabilityMass" in asset_body
        assert b"visible-scoreline-result-probabilities" in asset_body
        assert b"renderExperimentComparisons" in asset_body
        assert b"loadExperiments" in asset_body
        assert b"experimentResultMarkup" in asset_body
        assert b"EXPERIMENT_AUTO_REFRESH_MS" in asset_body
        assert b"reconcile-pending-results" in asset_body
        assert b"verify-training-updates" in asset_body
        assert b"data-lifecycle-action" in asset_body
        assert b"lifecycle-bulk-actions" in asset_body
        assert b"lifecycleBulkActionButtons" in asset_body
        assert b"lifecycleActionButton(fixture)" not in asset_body
        assert b"lifecycleActionPending" in asset_body
        assert (
            b'const resultLabel = resultPending ? "\\u5904\\u7406\\u4e2d..." : "\\u6279\\u91cf\\u9a8c\\u6536";'
            in asset_body
        )
        assert b"min-width: 881px" in asset_body

        css_status, css_type, css_body = _read(f"{base_url}/assets/app.css")
        assert css_status == 200
        assert css_type == "text/css"
        assert b".pointer-trail-canvas" in css_body
        assert b"z-index: 2" in css_body
        assert b"mix-blend-mode: screen" in css_body
        assert b".scoreline-signal-grid" in css_body
        assert b".scoreline-branch-grid" in css_body
        assert b".lifecycle-action-button" in css_body
        assert b".lifecycle-bulk-actions" in css_body
        assert b".lifecycle-action-feedback" in css_body
        assert b".experiment-final-score" in css_body
        assert b".experiment-pending-score" in css_body

        background_status, background_type, background_body = _read(
            f"{base_url}/assets/tactics.png"
        )
        assert background_status == 200
        assert background_type == "image/png"
        assert len(background_body) > 1000

        main_background_status, main_background_type, main_background_body = _read(
            f"{base_url}/assets/pitch.png"
        )
        assert main_background_status == 200
        assert main_background_type == "image/png"
        assert len(main_background_body) > 1000

        api_status, api_type, api_body = _read(
            f"{base_url}/api/catalog?competition_id=k_league_1&lifecycle_status=closed_loop_verified"
        )
        assert api_status == 200
        assert api_type == "application/json"
        payload = json.loads(api_body)
        assert payload["fixtures"][0]["fixture"]["team_a"] == "SEOUL"
        assert payload["fixtures"][0]["lifecycle"]["status"] == "closed_loop_verified"
        assert database_path.read_bytes() == database_before
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_gui_server_exposes_experiment_archives_without_mutating_sqlite(tmp_path):
    database_path = _create_catalog_database(tmp_path)
    database_before = database_path.read_bytes()
    experiments_dir = tmp_path / "experiments"
    _write_record(
        experiments_dir / "k_league_1" / "experiment-a.json",
        {
            "schema_version": 1,
            "record_type": "prediction_experiment_snapshot",
            "experiment_id": "experiment-a",
            "competition_id": "k_league_1",
            "created_at_utc": "2026-07-22T07:05:00Z",
            "experiment_status": "rejected_candidate_observation_only",
            "formal_baseline": {
                "snapshot_id": "snapshot-a",
                "snapshot_sha256": "a" * 64,
            },
            "model_strategy": {
                "model_type": "two_stage_venue_score",
                "model_class": "TwoStageVenueScoreModel",
            },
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
                    "baseline_prediction": {"ft90_result_probs": {"team_a_win": 0.5}},
                    "prediction": {"ft90_result_probs": {"team_a_win": 0.45}},
                }
            ],
        },
    )
    server = create_gui_server(
        database_path=database_path,
        experiments_dir=experiments_dir,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, content_type, body = _read(f"http://127.0.0.1:{server.server_port}/api/experiments")
        assert status == 200
        assert content_type == "application/json"
        payload = json.loads(body)
        assert payload["experiments"][0]["experiment_id"] == "experiment-a"
        fixture = payload["experiments"][0]["predictions"][0]["fixture"]
        assert fixture["team_a_display"] == "FC 首尔"
        assert database_path.read_bytes() == database_before
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_gui_server_rejects_invalid_catalog_filters(tmp_path):
    database_path = _create_catalog_database(tmp_path)
    server = create_gui_server(database_path=database_path, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(HTTPError) as error:
            _read(f"http://127.0.0.1:{server.server_port}/api/catalog?lifecycle_status=invalid")
        assert error.value.code == 400
        assert json.loads(error.value.read())["error"] == "invalid_request"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_gui_server_does_not_open_sqlite_for_writing(tmp_path):
    database_path = _create_catalog_database(tmp_path)
    server = create_gui_server(database_path=database_path, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _read(f"http://127.0.0.1:{server.server_port}/api/catalog")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    with sqlite3.connect(f"file:{database_path.as_posix()}?mode=ro", uri=True) as connection:
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 3


def test_gui_server_rejects_non_loopback_hosts(tmp_path):
    database_path = _create_catalog_database(tmp_path)

    with pytest.raises(ValueError, match="loopback"):
        create_gui_server(database_path=database_path, host="0.0.0.0", port=0)


def test_gui_close_action_invokes_only_due_waiting_k1_cycles(tmp_path, monkeypatch):
    data_root, database_path, snapshot_id = _create_k1_action_catalog(
        tmp_path,
        lifecycle_status="waiting_for_ft90_results",
    )
    snapshot_path = data_root / "prediction_archive" / "k_league_1" / f"{snapshot_id}.json"
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    _write_record(
        data_root / "cycles" / "k_league_1" / "k1-action-cycle.json",
        {
            "schema_version": 1,
            "record_type": "k_league_1_capture_cycle",
            "cycle_id": "k1-action-cycle",
            "competition_id": "k_league_1",
            "formal_snapshot": {
                "path": str(snapshot_path),
                "sha256": snapshot_sha256,
                "snapshot_id": snapshot_id,
                "archive_dir": str(data_root / "prediction_archive"),
            },
        },
    )
    close_calls = []

    def close_cycle(args):
        close_calls.append(args)
        return 0

    monkeypatch.setattr(cli, "_close_k1_cycle", close_cycle)
    server = create_gui_server(
        database_path=database_path,
        action_data_root=data_root,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, content_type, body = _post(
            f"http://127.0.0.1:{server.server_port}/api/actions/close-k1-cycles"
        )
        payload = json.loads(body)
        assert status == 200
        assert content_type == "application/json"
        assert payload["action"] == "close_k1_cycles"
        assert payload["outcomes"][0]["snapshot_id"] == snapshot_id
        assert payload["outcomes"][0]["status"] == "invoked"
        assert len(close_calls) == 1
        assert close_calls[0].cycle_manifest.endswith("k1-action-cycle.json")
        assert close_calls[0].close_id.startswith("gui-")
        assert close_calls[0].proxy_url is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_gui_batch_result_action_uses_complete_espn_reconciliation_for_brazil(tmp_path, monkeypatch):
    data_root, database_path, _ = _create_k1_action_catalog(
        tmp_path,
        lifecycle_status="closed_loop_verified",
    )
    brazil_snapshot_id = _add_brazil_waiting_snapshot(data_root, database_path)
    calls: list[argparse.Namespace] = []

    def reconcile_results(args: argparse.Namespace) -> int:
        calls.append(args)
        reconciliation_path = (
            Path(args.close_dir) / "brazil_serie_a" / f"{args.reconciliation_id}.json"
        )
        _write_record(
            reconciliation_path,
            {
                "schema_version": 1,
                "record_type": "brazil_serie_a_result_reconciliation",
                "competition_id": "brazil_serie_a",
                "summary": {
                    "archived_ft90_result_count": 1,
                    "new_evaluation_count": 1,
                    "verified_training_update_count": 1,
                },
            },
        )
        return 0

    monkeypatch.setattr(cli, "_reconcile_brazil_serie_a_results", reconcile_results)
    server = create_gui_server(
        database_path=database_path,
        action_data_root=data_root,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, content_type, body = _post(
            f"http://127.0.0.1:{server.server_port}/api/actions/reconcile-pending-results"
        )
        payload = json.loads(body)
        assert status == 200
        assert content_type == "application/json"
        assert payload["action"] == "reconcile_pending_results"
        assert payload["outcomes"] == [
            {
                "competition_id": "brazil_serie_a",
                "pending_snapshot_count": 1,
                "status": "completed",
                "summary": {
                    "archived_ft90_result_count": 1,
                    "new_evaluation_count": 1,
                    "verified_training_update_count": 1,
                },
            }
        ]
        assert len(calls) == 1
        assert calls[0].output.endswith(".csv")
        assert Path(calls[0].output).parent == data_root / "curated" / "brazil_serie_a"
        assert calls[0].archive_dir == str(data_root / "prediction_archive")
        assert calls[0].close_dir == str(data_root / "reconciliation")
        assert calls[0].proxy_url is None
        assert brazil_snapshot_id == "brazil-action-snapshot"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_gui_training_update_action_requires_verified_curated_results(tmp_path):
    data_root, database_path, snapshot_id = _create_k1_action_catalog(
        tmp_path,
        lifecycle_status="waiting_for_official_training_update",
        with_evaluation=True,
    )
    server = create_gui_server(
        database_path=database_path,
        action_data_root=data_root,
        host="127.0.0.1",
        port=0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(HTTPError) as error:
            _post(f"http://127.0.0.1:{server.server_port}/api/actions/verify-training-updates")
        assert error.value.code == 409
        failure = json.loads(error.value.read())
        assert failure["error"] == "training_data_not_ready"
        assert not list((data_root / "lifecycle" / "k_league_1").glob("*.json"))

        _write_k1_match_csv(data_root / "curated" / "k_league_1" / "matches_2026-07-22.csv")
        status, _, body = _post(
            f"http://127.0.0.1:{server.server_port}/api/actions/verify-training-updates"
        )
        payload = json.loads(body)
        assert status == 200
        assert payload["action"] == "verify_training_updates"
        assert payload["outcomes"] == [
            {
                "competition_id": "k_league_1",
                "evaluation_id": "k1-action-evaluation",
                "matches_path": str(
                    (data_root / "curated" / "k_league_1" / "matches_2026-07-22.csv").resolve()
                ),
                "snapshot_id": snapshot_id,
                "status": "verified",
                "verified_fixture_count": 1,
            }
        ]
        checkpoint_files = list((data_root / "lifecycle" / "k_league_1").glob("*.json"))
        assert len(checkpoint_files) == 1
        status, _, body = _read(f"http://127.0.0.1:{server.server_port}/api/catalog")
        assert status == 200
        fixture = json.loads(body)["fixtures"][0]
        assert fixture["snapshot"]["snapshot_id"] == snapshot_id
        assert fixture["lifecycle"]["status"] == "closed_loop_verified"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
