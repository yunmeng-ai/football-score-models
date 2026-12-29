import argparse
import hashlib
import json
import os
import subprocess
import sys
from email.message import Message
from pathlib import Path
from uuid import uuid4

import pytest

import wc90.cli as cli
from wc90.cli import main
from wc90.data_sources import DataSources


ROOT = Path(__file__).resolve().parents[1]
TEST_OUTPUT_DIR = ROOT / ".tmp" / "test_outputs"


def _env_with_src_path() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path if not existing else f"{src_path}{os.pathsep}{existing}"
    return env


class _FakeHttpResponse:
    def __init__(self, payload: bytes, charset: str | None = None) -> None:
        self._payload = payload
        self.headers = Message()
        if charset is not None:
            self.headers.add_header("Content-Type", "text/plain", charset=charset)

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    def read(self) -> bytes:
        return self._payload


def test_download_text_uses_declared_response_charset(monkeypatch):
    response = _FakeHttpResponse("caf\xe9".encode("cp1252"), charset="cp1252")
    monkeypatch.setattr("wc90.data_sources.urllib.request.urlopen", lambda *args, **kwargs: response)

    assert DataSources().download_text("https://example.test") == "caf\xe9"


def test_download_text_falls_back_to_utf8_for_unknown_charset(monkeypatch):
    response = _FakeHttpResponse("世界".encode("utf-8"), charset="unknown-charset")
    monkeypatch.setattr("wc90.data_sources.urllib.request.urlopen", lambda *args, **kwargs: response)

    assert DataSources().download_text("https://example.test") == "世界"


def test_cli_upcoming_fixture_commands_default_to_seventy_two_hours(monkeypatch):
    captured: list[argparse.Namespace] = []
    root = TEST_OUTPUT_DIR / f"upcoming-default-{uuid4().hex}"

    def capture_args(args: argparse.Namespace) -> int:
        captured.append(args)
        return 0

    monkeypatch.setattr(cli, "_fetch_upcoming_fixtures", capture_args)
    assert main(
        [
            "fetch-upcoming-fixtures",
            "--profile",
            "k_league_1",
            "--matches",
            str(root / "matches.csv"),
            "--output-dir",
            str(root / "source"),
        ]
    ) == 0

    assert captured[0].horizon_hours == 72


def test_cli_brazil_upcoming_fixture_command_uses_the_profile_specific_adapter(monkeypatch):
    captured: list[argparse.Namespace] = []
    root = TEST_OUTPUT_DIR / f"brazil-upcoming-{uuid4().hex}"

    def capture(args: argparse.Namespace):
        captured.append(args)
        return type("Paths", (), {"fixtures_csv": root / "fixtures.csv", "manifest_json": root / "manifest.json"})()

    monkeypatch.setattr(cli, "_capture_upcoming_fixtures", capture)
    assert main(
        [
            "fetch-upcoming-fixtures",
            "--profile",
            "brazil_serie_a",
            "--matches",
            str(root / "matches.csv"),
            "--output-dir",
            str(root / "source"),
        ]
    ) == 0

    assert captured[0].profile == "brazil_serie_a"
    assert captured[0].horizon_hours == 72
    assert captured[0].fixture_provider == "profile-default"
    assert captured[0].sporttery_aliases == "config/brazil_serie_a_sporttery_aliases.json"


def test_cli_english_premier_league_upcoming_fixture_command_uses_isolated_espn_adapter(
    monkeypatch, tmp_path
):
    matches_path = tmp_path / "epl-matches.csv"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2026-05-20,Chelsea,Manchester City,false,regular-season,1,1,0,1,english_premier_league,2025-26,espn-364,espn-382,2026-05-20T14:00:00Z,ft90\n",
        encoding="utf-8",
    )
    calls: list[dict[str, object]] = []

    def capture(**kwargs):
        calls.append(kwargs)
        return type(
            "Paths",
            (),
            {
                "fixtures_csv": tmp_path / "fixtures.csv",
                "manifest_json": tmp_path / "manifest.json",
            },
        )()

    monkeypatch.setattr(cli, "fetch_espn_league_upcoming_fixtures", capture)

    assert main(
        [
            "fetch-upcoming-fixtures",
            "--profile",
            "english_premier_league",
            "--matches",
            str(matches_path),
            "--output-dir",
            str(tmp_path / "source"),
        ]
    ) == 0

    assert calls[0]["competition_id"] == "english_premier_league"
    assert calls[0]["league_code"] == "eng.1"
    assert calls[0]["season_start_month"] == 8
    assert calls[0]["horizon_hours"] == 72


def test_cli_english_premier_league_import_command_keeps_the_profile_explicit(monkeypatch, tmp_path):
    captured: list[argparse.Namespace] = []

    def import_results(args: argparse.Namespace) -> int:
        captured.append(args)
        return 0

    monkeypatch.setattr(cli, "_import_espn_league_results", import_results)

    assert main(
        [
            "import-espn-league-results",
            "--profile",
            "english_premier_league",
            "--output",
            str(tmp_path / "epl.csv"),
            "--offline",
            "--capture-id",
            "epl-replay",
        ]
    ) == 0

    assert captured[0].profile == "english_premier_league"
    assert captured[0].years == [2023, 2024, 2025, 2026]
    assert captured[0].raw_dir is None
    assert captured[0].offline is True


def test_cli_brazil_snapshot_upcoming_keeps_the_experiment_archive_independent(monkeypatch, tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    fixtures_path = source_dir / "fixtures.csv"
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc\n"
        "2026-07-25,Athletico-PR,Internacional,false,regular-season,brazil_serie_a,2026-27,espn-3458,espn-1936,2026-07-25T21:30:00Z\n",
        encoding="utf-8",
    )
    manifest_path = source_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "coverage": {"accepted_fixture_count": 1},
                "window": {"starts_after_utc": "2026-07-24T14:00:00Z"},
            }
        ),
        encoding="utf-8",
    )
    captured: list[argparse.Namespace] = []
    snapshot_calls: list[argparse.Namespace] = []

    def capture(args: argparse.Namespace):
        captured.append(args)
        return type("Paths", (), {"fixtures_csv": fixtures_path, "manifest_json": manifest_path})()

    def snapshot(args: argparse.Namespace) -> int:
        snapshot_calls.append(args)
        return 0

    monkeypatch.setattr(cli, "_capture_upcoming_fixtures", capture)
    monkeypatch.setattr(cli, "_snapshot_predict", snapshot)
    experiments_dir = tmp_path / "experiments"

    assert main(
        [
            "snapshot-upcoming",
            "--profile",
            "brazil_serie_a",
            "--matches",
            str(tmp_path / "matches.csv"),
            "--source-output-dir",
            str(source_dir),
            "--archive-dir",
            str(tmp_path / "archive"),
            "--snapshot-id",
            "brazil-fixture-snapshot",
            "--experiments-dir",
            str(experiments_dir),
        ]
    ) == 0

    assert captured[0].profile == "brazil_serie_a"
    assert captured[0].horizon_hours == 72
    assert captured[0].fixture_provider == "profile-default"
    assert captured[0].sporttery_aliases == "config/brazil_serie_a_sporttery_aliases.json"
    assert snapshot_calls[0].profile == "brazil_serie_a"
    assert snapshot_calls[0].as_of == "2026-07-24T14:00:00Z"
    assert snapshot_calls[0].experiments_dir == str(experiments_dir)
    assert snapshot_calls[0].experiment_candidate == "regime_balanced"


def test_cli_brazil_result_reconciliation_archives_evaluates_and_verifies_training(
    monkeypatch, tmp_path
):
    archive_dir = tmp_path / "archive"
    fixture = {
        "date": "2020-07-25",
        "team_a": "Alpha",
        "team_b": "Beta",
        "neutral": False,
        "stage": "regular-season",
        "competition_id": "brazil_serie_a",
        "season": "2020-21",
        "team_a_id": "espn-1",
        "team_b_id": "espn-2",
        "kickoff_utc": "2020-07-25T10:30:00Z",
    }
    snapshot_path = archive_dir / "brazil_serie_a" / "formal-1.json"
    snapshot_path.parent.mkdir(parents=True)
    snapshot_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "prediction_snapshot",
                "snapshot_id": "formal-1",
                "competition_id": "brazil_serie_a",
                "predictions": [{"fixture_key": "fixture-1", "fixture": fixture, "prediction": {}}],
            }
        ),
        encoding="utf-8",
    )
    snapshot_before = snapshot_path.read_bytes()
    matches_path = tmp_path / "curated.csv"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope,source_event_id,source_url,source_payload_sha256\n"
        "2020-07-25,Alpha,Beta,false,regular-season,2,1,1,0,brazil_serie_a,2020-21,espn-1,espn-2,2020-07-25T10:30:00+00:00,ft90,9001,https://example.test/summary?event=9001,"
        + hashlib.sha256(b'{"official":true}').hexdigest()
        + "\n",
        encoding="utf-8",
    )
    raw_path = tmp_path / "summary_9001.json"
    raw_path.write_bytes(b'{"official":true}')
    manifest_path = tmp_path / "import.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "competition_id": "brazil_serie_a",
                "result_scope": "ft90",
                "output": {
                    "path": str(matches_path.resolve()),
                    "sha256": hashlib.sha256(matches_path.read_bytes()).hexdigest(),
                    "row_count": 1,
                },
                "sources": {
                    "event_summaries": [
                        {
                            "event_id": "9001",
                            "path": str(raw_path.resolve()),
                            "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    calls: dict[str, object] = {}

    monkeypatch.setattr(
        cli,
        "_refresh_brazil_serie_a_result_data",
        lambda args: {"output_path": matches_path, "manifest_path": manifest_path},
    )

    def evaluate(args: argparse.Namespace) -> int:
        calls["evaluation"] = args
        output = Path(args.archive_dir) / "brazil_serie_a" / "evaluations" / f"{args.evaluation_id}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "record_type": "prediction_archive_evaluation",
                    "evaluation_id": args.evaluation_id,
                    "competition_id": "brazil_serie_a",
                    "snapshot": {"snapshot_id": "formal-1"},
                }
            ),
            encoding="utf-8",
        )
        return 0

    def verify(args: argparse.Namespace) -> int:
        calls["training"] = args
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "record_type": "prediction_lifecycle_checkpoint",
                    "competition_id": "brazil_serie_a",
                    "evaluation": {"snapshot_id": "formal-1"},
                }
            ),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(cli, "_evaluate_archive", evaluate)
    monkeypatch.setattr(cli, "_verify_training_update", verify)

    assert main(
        [
            "reconcile-brazil-serie-a-results",
            "--output",
            str(matches_path),
            "--archive-dir",
            str(archive_dir),
            "--lifecycle-dir",
            str(tmp_path / "lifecycle"),
            "--close-dir",
            str(tmp_path / "close"),
            "--reconciliation-id",
            "reconcile-1",
        ]
    ) == 0

    result_path = archive_dir / "brazil_serie_a" / "results" / "formal-1__fixture-1.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["result"] == {"ht_a": 1, "ht_b": 0, "ft_a": 2, "ft_b": 1}
    assert result["official_source"]["source_event_id"] == "9001"
    assert Path(result["official_source"]["raw_payload_path"]).read_bytes() == b'{"official":true}'
    assert calls["evaluation"].snapshot == str(snapshot_path)
    assert calls["training"].matches == str(matches_path)
    assert snapshot_path.read_bytes() == snapshot_before

    reconciliation = json.loads(
        (tmp_path / "close" / "brazil_serie_a" / "reconcile-1.json").read_text(encoding="utf-8")
    )
    assert reconciliation["summary"]["archived_ft90_result_count"] == 1
    assert reconciliation["summary"]["verified_training_update_count"] == 1


def test_cli_daily_brazil_runner_reconciles_before_freezing_next_snapshot(monkeypatch, tmp_path):
    calls: dict[str, list[argparse.Namespace]] = {
        "reconcile": [],
        "snapshot": [],
        "lifecycle": [],
        "catalog": [],
    }

    def reconcile(args: argparse.Namespace) -> int:
        calls["reconcile"].append(args)
        output = Path(args.close_dir) / "brazil_serie_a" / f"{args.reconciliation_id}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}", encoding="utf-8")
        return 0

    def snapshot(args: argparse.Namespace) -> int:
        calls["snapshot"].append(args)
        return 0

    def lifecycle(args: argparse.Namespace) -> int:
        calls["lifecycle"].append(args)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}", encoding="utf-8")
        return 0

    def catalog(args: argparse.Namespace) -> int:
        calls["catalog"].append(args)
        return 0

    monkeypatch.setattr(cli, "_reconcile_brazil_serie_a_results", reconcile)
    monkeypatch.setattr(cli, "_snapshot_upcoming", snapshot)
    monkeypatch.setattr(cli, "_lifecycle_status", lifecycle)
    monkeypatch.setattr(cli, "_sync_catalog", catalog)

    assert main(
        [
            "run-brazil-serie-a-daily-cycle",
            "--run-id",
            "brazil-daily-1",
            "--curated-root",
            str(tmp_path / "curated"),
            "--fixture-source-root",
            str(tmp_path / "fixtures"),
            "--archive-dir",
            str(tmp_path / "archive"),
            "--experiments-dir",
            str(tmp_path / "experiments"),
            "--lifecycle-dir",
            str(tmp_path / "lifecycle"),
            "--close-dir",
            str(tmp_path / "close"),
            "--monitor-dir",
            str(tmp_path / "monitor"),
            "--status-dir",
            str(tmp_path / "status"),
            "--database",
            str(tmp_path / "catalog.sqlite"),
            "--run-dir",
            str(tmp_path / "runs"),
        ]
    ) == 0

    assert calls["reconcile"]
    assert calls["snapshot"]
    assert calls["snapshot"][0].profile == "brazil_serie_a"
    assert calls["snapshot"][0].fixture_provider == "profile-default"
    assert calls["snapshot"][0].horizon_hours == 72
    assert calls["snapshot"][0].matches.endswith("brazil-daily-1.csv")
    assert calls["lifecycle"]
    assert calls["catalog"]
    run = json.loads((tmp_path / "runs" / "brazil_serie_a" / "brazil-daily-1.json").read_text(encoding="utf-8"))
    assert run["daily_cycle"] == {
        "profile_id": "brazil_serie_a",
        "adapter_key": "brazil_serie_a_espn_sporttery",
        "fixture_provider": "sporttery_brazil_serie_a_schedule",
        "result_provider": "espn_brazil_serie_a",
        "market_provider": "sporttery_fixed_bonus_history",
        "horizon_hours": 72,
        "status": "enabled",
    }
    assert run["reconciliation"]["status"] == "completed"
    assert run["prediction_capture"]["status"] == "completed"
    assert run["overall_status"] == "completed"


def test_cli_kleague_capture_cycle_writes_one_immutable_orchestration_manifest(monkeypatch, tmp_path):
    fixtures_path = tmp_path / "source" / "fixtures.csv"
    fixtures_path.parent.mkdir()
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc,source_event_id\n"
        "2026-07-25,Alpha,Beta,false,regular-season,k_league_1,2026-27,alpha,beta,2026-07-25T10:30:00Z,kleague:2026:1:1:1\n",
        encoding="utf-8",
    )
    source_manifest = fixtures_path.parent / "manifest.json"
    source_manifest.write_text(
        json.dumps(
            {
                "window": {"starts_after_utc": "2026-07-24T08:00:00Z"},
                "coverage": {"accepted_fixture_count": 1},
            }
        ),
        encoding="utf-8",
    )
    market_manifest = tmp_path / "market" / "manifest.json"
    market_manifest.parent.mkdir()
    market_manifest.write_text(
        json.dumps(
            {
                "record_type": "sporttery_upcoming_history_batch_capture",
                "coverage": {"linked_fixture_count": 1, "unlinked_fixture_count": 0},
            }
        ),
        encoding="utf-8",
    )
    calls: dict[str, object] = {}

    def capture_fixture_source(args: argparse.Namespace):
        calls["capture"] = args
        return type(
            "Paths",
            (),
            {"fixtures_csv": fixtures_path, "manifest_json": source_manifest},
        )()

    def capture_market(args: argparse.Namespace) -> Path:
        calls["market"] = args
        return market_manifest

    def snapshot(args: argparse.Namespace) -> int:
        calls["snapshot"] = args
        output = Path(args.archive_dir) / "k_league_1" / f"{args.snapshot_id}.json"
        output.parent.mkdir(parents=True)
        output.write_text("{}", encoding="utf-8")
        experiment = cli._paired_experiments_root(args) / "k_league_1" / f"{args.snapshot_id}.json"
        experiment.parent.mkdir(parents=True)
        experiment.write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "_capture_kleague_upcoming_fixtures", capture_fixture_source)
    monkeypatch.setattr(cli, "_capture_sporttery_upcoming_history_batch", capture_market)
    monkeypatch.setattr(cli, "_snapshot_predict", snapshot)

    cycle_dir = tmp_path / "cycles"
    archive_dir = tmp_path / "archive"
    assert main(
        [
            "capture-k1-72h-cycle",
            "--matches",
            str(tmp_path / "matches.csv"),
            "--source-output-dir",
            str(tmp_path / "source"),
            "--market-output-dir",
            str(tmp_path / "market"),
            "--sporttery-aliases",
            str(tmp_path / "aliases.json"),
            "--archive-dir",
            str(archive_dir),
            "--snapshot-id",
            "formal-1",
            "--cycle-dir",
            str(cycle_dir),
            "--cycle-id",
            "cycle-1",
        ]
    ) == 0

    manifest = json.loads((cycle_dir / "k_league_1" / "cycle-1.json").read_text(encoding="utf-8"))
    assert manifest["record_type"] == "k_league_1_capture_cycle"
    assert manifest["window"]["horizon_hours"] == 72
    assert manifest["formal_snapshot"]["snapshot_id"] == "formal-1"
    assert manifest["observation_experiment"]["experiment_id"] == "formal-1"
    assert manifest["market_batch"]["manifest_path"] == str(market_manifest.resolve())
    assert calls["snapshot"].as_of == "2026-07-24T08:00:00Z"


def test_cli_kleague_close_cycle_archives_official_ft90_without_modifying_snapshot(monkeypatch, tmp_path):
    archive_dir = tmp_path / "archive"
    snapshot_path = archive_dir / "k_league_1" / "formal-1.json"
    snapshot_path.parent.mkdir(parents=True)
    fixture = {
        "date": "2020-07-25",
        "team_a": "Alpha",
        "team_b": "Beta",
        "neutral": False,
        "stage": "regular-season",
        "competition_id": "k_league_1",
        "season": "2020-21",
        "team_a_id": "alpha",
        "team_b_id": "beta",
        "kickoff_utc": "2020-07-25T10:30:00Z",
    }
    snapshot_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "prediction_snapshot",
                "snapshot_id": "formal-1",
                "competition_id": "k_league_1",
                "predictions": [{"fixture_key": "fixture-1", "fixture": fixture, "prediction": {}}],
            }
        ),
        encoding="utf-8",
    )
    snapshot_before = snapshot_path.read_bytes()
    cycle_path = tmp_path / "cycle.json"
    cycle_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "k_league_1_capture_cycle",
                "cycle_id": "cycle-1",
                "competition_id": "k_league_1",
                "fixture_sources": [
                    {"fixture_key": "fixture-1", "source_event_id": "kleague:2020:1:1:1"}
                ],
                "market_batch": {"batches_root": str(tmp_path / "markets")},
                "formal_snapshot": {
                    "path": str(snapshot_path),
                    "sha256": hashlib.sha256(snapshot_before).hexdigest(),
                    "snapshot_id": "formal-1",
                    "archive_dir": str(archive_dir),
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cli,
        "_fetch_kleague_ft90_result",
        lambda *args, **kwargs: {
            "ht_a": 1,
            "ht_b": 0,
            "ft_a": 2,
            "ft_b": 1,
            "source_event_id": "kleague:2020:1:1:1",
            "source_url": "https://official.test/match",
            "raw_payload": b'{"official":true}',
            "raw_payload_sha256": hashlib.sha256(b'{"official":true}').hexdigest(),
        },
    )

    def evaluate(args: argparse.Namespace) -> int:
        output = Path(args.archive_dir) / "k_league_1" / "evaluations" / f"{args.evaluation_id}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "_evaluate_archive", evaluate)

    assert main(
        [
            "close-k1-cycle",
            "--cycle-manifest",
            str(cycle_path),
            "--close-dir",
            str(tmp_path / "close"),
            "--close-id",
            "close-1",
        ]
    ) == 0

    result_path = archive_dir / "k_league_1" / "results" / "formal-1__fixture-1.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["result"] == {"ht_a": 1, "ht_b": 0, "ft_a": 2, "ft_b": 1}
    assert result["official_source"]["source_event_id"] == "kleague:2020:1:1:1"
    assert Path(result["official_source"]["raw_payload_path"]).read_bytes() == b'{"official":true}'
    assert snapshot_path.read_bytes() == snapshot_before
    close = json.loads((tmp_path / "close" / "k_league_1" / "close-1.json").read_text(encoding="utf-8"))
    assert close["evaluation"]["status"] == "completed"
    total_goal_report = close["total_goal_candidate_report"]
    assert total_goal_report["status"] == "waiting_for_verified_market_and_result_pairs"
    total_goal_payload = json.loads(Path(total_goal_report["path"]).read_text(encoding="utf-8"))
    assert total_goal_payload["record_type"] == "k_league_1_total_goal_cycle_status"
    assert close["invariants"]["training_dataset_not_modified"] is True


def test_cli_daily_k1_runner_closes_due_cycles_then_captures_and_syncs(monkeypatch, tmp_path):
    archive_dir = tmp_path / "archive"
    snapshot_path = archive_dir / "k_league_1" / "formal-1.json"
    snapshot_path.parent.mkdir(parents=True)
    snapshot_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "prediction_snapshot",
                "snapshot_id": "formal-1",
                "competition_id": "k_league_1",
                "predictions": [
                    {
                        "fixture_key": "fixture-1",
                        "fixture": {"kickoff_utc": "2020-07-25T10:30:00Z"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cycle_path = tmp_path / "cycles" / "k_league_1" / "cycle-1.json"
    cycle_path.parent.mkdir(parents=True)
    cycle_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "k_league_1_capture_cycle",
                "cycle_id": "cycle-1",
                "competition_id": "k_league_1",
                "formal_snapshot": {
                    "path": str(snapshot_path),
                    "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                    "snapshot_id": "formal-1",
                    "archive_dir": str(archive_dir),
                },
            }
        ),
        encoding="utf-8",
    )
    calls: dict[str, list[argparse.Namespace]] = {"close": [], "capture": [], "status": [], "catalog": []}

    def close(args: argparse.Namespace) -> int:
        calls["close"].append(args)
        return 0

    def capture(args: argparse.Namespace) -> int:
        calls["capture"].append(args)
        return 0

    def lifecycle_status(args: argparse.Namespace) -> int:
        calls["status"].append(args)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}", encoding="utf-8")
        return 0

    def sync_catalog(args: argparse.Namespace) -> int:
        calls["catalog"].append(args)
        return 0

    monkeypatch.setattr(cli, "_close_k1_cycle", close)
    monkeypatch.setattr(cli, "_capture_k1_72h_cycle", capture)
    monkeypatch.setattr(cli, "_lifecycle_status", lifecycle_status)
    monkeypatch.setattr(cli, "_sync_catalog", sync_catalog)

    run_dir = tmp_path / "runs"
    assert (
        main(
            [
                "run-k1-daily-cycle",
                "--run-id",
                "daily-1",
                "--matches",
                str(tmp_path / "matches.csv"),
                "--fixture-source-root",
                str(tmp_path / "fixtures"),
                "--market-root",
                str(tmp_path / "markets"),
                "--archive-dir",
                str(archive_dir),
                "--cycle-dir",
                str(tmp_path / "cycles"),
                "--close-dir",
                str(tmp_path / "close"),
                "--lifecycle-dir",
                str(tmp_path / "lifecycle"),
                "--monitor-dir",
                str(tmp_path / "monitor"),
                "--status-dir",
                str(tmp_path / "status"),
                "--database",
                str(tmp_path / "catalog.sqlite"),
                "--run-dir",
                str(run_dir),
            ]
        )
        == 0
    )

    assert calls["close"][0].cycle_manifest == str(cycle_path)
    assert calls["capture"][0].cycle_id == "daily-1-capture"
    assert calls["status"]
    assert calls["catalog"]
    report = json.loads((run_dir / "k_league_1" / "daily-1.json").read_text(encoding="utf-8"))
    assert report["daily_cycle"] == {
        "profile_id": "k_league_1",
        "adapter_key": "k_league_1_official_sporttery",
        "fixture_provider": "k_league_official_schedule",
        "result_provider": "k_league_official_ft90",
        "market_provider": "sporttery_fixed_bonus_history",
        "horizon_hours": 72,
        "status": "enabled",
    }
    assert report["capture"]["status"] == "completed"
    assert report["result_polling"]["closures"][0]["status"] == "completed"


def test_cli_predict_writes_json_and_csv():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    output = TEST_OUTPUT_DIR / f"predictions-{suffix}.json"
    csv_output = TEST_OUTPUT_DIR / f"predictions-{suffix}.csv"
    result = subprocess.run(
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
            str(output),
            "--csv-output",
            str(csv_output),
        ],
        cwd=ROOT,
        env=_env_with_src_path(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert len(payload) == 4
    assert csv_output.exists()


def test_cli_backtest_writes_report():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = TEST_OUTPUT_DIR / f"backtest-{uuid4().hex}.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "wc90.cli",
            "backtest",
            "--matches",
            str(ROOT / "data/raw/sample_matches.csv"),
            "--output",
            str(output),
            "--min-train-matches",
            "8",
        ],
        cwd=ROOT,
        env=_env_with_src_path(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["matches_evaluated"] > 0


def test_cli_domain_elo_backtest_requires_a_profile_and_writes_candidate_metrics():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"domain-elo-matches-{suffix}.csv"
    output = TEST_OUTPUT_DIR / f"domain-elo-backtest-{suffix}.json"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2024-03-01,Alpha,Beta,false,league,1,0,1,0,k_league_1,2024-25,alpha,beta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-01,Gamma,Delta,false,league,0,1,0,0,k_league_1,2024-25,gamma,delta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-08,Alpha,Gamma,false,league,2,0,1,0,k_league_1,2024-25,alpha,gamma,2024-03-08T05:00:00Z,ft90\n"
        "2024-03-08,Beta,Delta,false,league,1,1,0,1,k_league_1,2024-25,beta,delta,2024-03-08T05:00:00Z,ft90\n",
        encoding="utf-8",
    )

    assert main(
        [
            "backtest",
            "--profile",
            "k_league_1",
            "--domain-elo-comparison",
            "--matches",
            str(matches_path),
            "--output",
            str(output),
            "--min-train-matches",
            "2",
            "--time-decay-half-life-days",
            "365",
        ]
    ) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["domain_elo"]["competition_id"] == "k_league_1"
    assert "poisson_domain_elo" in report["metrics"]

    with pytest.raises(ValueError, match="requires --profile"):
        main(
            [
                "backtest",
                "--domain-elo-comparison",
                "--matches",
                str(matches_path),
                "--output",
                str(output),
                "--min-train-matches",
                "2",
            ]
        )


def test_cli_venue_split_backtest_runs_nested_forward_selection():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"venue-split-matches-{suffix}.csv"
    output = TEST_OUTPUT_DIR / f"venue-split-backtest-{suffix}.json"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2023-03-01,Alpha,Beta,false,league,2,0,1,0,k_league_1,2023-24,alpha,beta,2023-03-01T05:00:00Z,ft90\n"
        "2023-03-08,Gamma,Delta,false,league,1,0,0,0,k_league_1,2023-24,gamma,delta,2023-03-08T05:00:00Z,ft90\n"
        "2023-03-15,Alpha,Gamma,false,league,1,1,0,1,k_league_1,2023-24,alpha,gamma,2023-03-15T05:00:00Z,ft90\n"
        "2024-03-01,Alpha,Beta,false,league,1,0,1,0,k_league_1,2024-25,alpha,beta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-08,Gamma,Delta,false,league,0,1,0,0,k_league_1,2024-25,gamma,delta,2024-03-08T05:00:00Z,ft90\n"
        "2024-03-15,Alpha,Gamma,false,league,2,1,1,1,k_league_1,2024-25,alpha,gamma,2024-03-15T05:00:00Z,ft90\n",
        encoding="utf-8",
    )

    assert main(
        [
            "backtest",
            "--profile",
            "k_league_1",
            "--venue-split-comparison",
            "--matches",
            str(matches_path),
            "--output",
            str(output),
            "--min-train-matches",
            "2",
        ]
    ) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["method"] == "nested_forward_selection_by_season"
    assert "venue_split_poisson" in report["metrics"]


def test_cli_diagnose_scoreline_bias_writes_auditable_report():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"scoreline-bias-matches-{suffix}.csv"
    output = TEST_OUTPUT_DIR / f"scoreline-bias-{suffix}.json"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2023-03-01,Alpha,Beta,false,league,2,0,1,0,k_league_1,2023-24,alpha,beta,2023-03-01T05:00:00Z,ft90\n"
        "2023-03-01,Gamma,Delta,false,league,1,0,0,0,k_league_1,2023-24,gamma,delta,2023-03-01T05:00:00Z,ft90\n"
        "2023-03-08,Alpha,Gamma,false,league,1,1,0,1,k_league_1,2023-24,alpha,gamma,2023-03-08T05:00:00Z,ft90\n"
        "2023-03-08,Beta,Delta,false,league,0,1,0,0,k_league_1,2023-24,beta,delta,2023-03-08T05:00:00Z,ft90\n"
        "2024-03-01,Alpha,Beta,false,league,4,1,2,0,k_league_1,2024-25,alpha,beta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-01,Gamma,Delta,false,league,0,0,0,0,k_league_1,2024-25,gamma,delta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-08,Alpha,Gamma,false,league,3,2,1,1,k_league_1,2024-25,alpha,gamma,2024-03-08T05:00:00Z,ft90\n",
        encoding="utf-8",
    )

    assert main(
        [
            "diagnose-scoreline-bias",
            "--profile",
            "k_league_1",
            "--matches",
            str(matches_path),
            "--output",
            str(output),
            "--min-train-matches",
            "2",
            "--minimum-team-matches",
            "1",
        ]
    ) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["record_type"] == "scoreline_bias_diagnostic"
    assert report["competition_id"] == "k_league_1"
    assert report["matches_evaluated"] == 3
    assert report["minimum_team_matches"] == 1


def test_cli_recent_total_pace_backtest_runs_nested_forward_selection():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"recent-pace-matches-{suffix}.csv"
    output = TEST_OUTPUT_DIR / f"recent-pace-backtest-{suffix}.json"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2023-03-01,Alpha,Beta,false,league,2,0,1,0,k_league_1,2023-24,alpha,beta,2023-03-01T05:00:00Z,ft90\n"
        "2023-03-08,Gamma,Delta,false,league,1,0,0,0,k_league_1,2023-24,gamma,delta,2023-03-08T05:00:00Z,ft90\n"
        "2023-03-15,Alpha,Gamma,false,league,1,1,0,1,k_league_1,2023-24,alpha,gamma,2023-03-15T05:00:00Z,ft90\n"
        "2024-03-01,Alpha,Beta,false,league,1,0,1,0,k_league_1,2024-25,alpha,beta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-08,Gamma,Delta,false,league,0,1,0,0,k_league_1,2024-25,gamma,delta,2024-03-08T05:00:00Z,ft90\n"
        "2024-03-15,Alpha,Gamma,false,league,2,1,1,1,k_league_1,2024-25,alpha,gamma,2024-03-15T05:00:00Z,ft90\n",
        encoding="utf-8",
    )

    assert main(
        [
            "backtest",
            "--profile",
            "k_league_1",
            "--recent-total-pace-comparison",
            "--matches",
            str(matches_path),
            "--output",
            str(output),
            "--min-train-matches",
            "2",
        ]
    ) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["method"] == "nested_forward_selection_by_season"
    assert "venue_split_recent_total_pace" in report["metrics"]


def test_cli_prediction_snapshot_and_ft90_result_archive_are_immutable():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"snapshot-matches-{suffix}.csv"
    fixtures_path = TEST_OUTPUT_DIR / f"snapshot-fixtures-{suffix}.csv"
    archive_dir = TEST_OUTPUT_DIR / f"prediction-archive-{suffix}"
    snapshot_id = f"snapshot-{suffix}"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2025-07-01,Alpha,Beta,false,qualification,1,0,1,0,uefa_champions_league_qualifying,2025-26,team-alpha,team-beta,2025-07-01T18:00:00Z,ft90\n"
        "2025-07-02,Beta,Alpha,false,qualification,0,2,0,1,uefa_champions_league_qualifying,2025-26,team-beta,team-alpha,2025-07-02T18:00:00Z,ft90\n"
        "2025-07-11,Alpha,Beta,false,qualification,3,0,2,0,uefa_champions_league_qualifying,2025-26,team-alpha,team-beta,2025-07-11T18:00:00Z,ft90\n",
        encoding="utf-8",
    )
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc,team_a_elo,team_b_elo,elo_snapshot_date\n"
        "2025-07-10,Alpha,Beta,false,qualification,uefa_champions_league_qualifying,2025-26,team-alpha,team-beta,2025-07-10T18:00:00Z,1600,1500,2025-07-09\n",
        encoding="utf-8",
    )
    snapshot_command = [
        sys.executable,
        "-m",
        "wc90.cli",
        "snapshot-predict",
        "--profile",
        "uefa_champions_league_qualifying",
        "--matches",
        str(matches_path),
        "--fixtures",
        str(fixtures_path),
        "--as-of",
        "2025-07-09T12:00:00Z",
        "--archive-dir",
        str(archive_dir),
        "--snapshot-id",
        snapshot_id,
    ]
    result = subprocess.run(
        snapshot_command,
        cwd=ROOT,
        env=_env_with_src_path(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    snapshot_path = archive_dir / "uefa_champions_league_qualifying" / f"{snapshot_id}.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["record_type"] == "prediction_snapshot"
    assert snapshot["training"]["match_count"] == 2
    assert snapshot["training"]["source_sha256"]
    assert snapshot["model_strategy"]["model_type"] == "dixon_coles"
    assert snapshot["predictions"][0]["fixture"]["team_a_elo"] == 1600.0
    assert snapshot["predictions"][0]["prediction"]["model_version"].startswith("dixon-coles")
    assert len(snapshot["predictions"][0]["prediction"]["top_scorelines"]) == 4
    display_scorelines = snapshot["predictions"][0]["prediction"]["scorelines_at_or_above_threshold"]
    assert snapshot["predictions"][0]["prediction"]["scoreline_display_threshold"] == 0.05
    assert display_scorelines
    assert all(scoreline["probability"] >= 0.05 for scoreline in display_scorelines)
    assert subprocess.run(
        snapshot_command,
        cwd=ROOT,
        env=_env_with_src_path(),
        text=True,
        capture_output=True,
        check=False,
    ).returncode != 0

    fixture_key = snapshot["predictions"][0]["fixture_key"]
    result_command = [
        sys.executable,
        "-m",
        "wc90.cli",
        "archive-result",
        "--snapshot",
        str(snapshot_path),
        "--archive-dir",
        str(archive_dir),
        "--fixture-key",
        fixture_key,
        "--ht-a",
        "1",
        "--ht-b",
        "0",
        "--ft-a",
        "2",
        "--ft-b",
        "1",
        "--recorded-at",
        "2025-07-10T21:00:00Z",
    ]
    result = subprocess.run(
        result_command,
        cwd=ROOT,
        env=_env_with_src_path(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    result_path = (
        archive_dir
        / "uefa_champions_league_qualifying"
        / "results"
        / f"{snapshot_id}__{fixture_key}.json"
    )
    result_record = json.loads(result_path.read_text(encoding="utf-8"))
    assert result_record["record_type"] == "ft90_result_archive"
    assert result_record["result_scope"] == "ft90"
    assert result_record["snapshot_sha256"]
    assert result_record["result"] == {"ht_a": 1, "ht_b": 0, "ft_a": 2, "ft_b": 1}
    assert subprocess.run(
        result_command,
        cwd=ROOT,
        env=_env_with_src_path(),
        text=True,
        capture_output=True,
        check=False,
    ).returncode != 0

    evaluation_id = f"evaluation-{suffix}"
    evaluation_command = [
        "evaluate-archive",
        "--snapshot",
        str(snapshot_path),
        "--archive-dir",
        str(archive_dir),
        "--evaluation-id",
        evaluation_id,
    ]
    assert main(evaluation_command) == 0

    evaluation_path = (
        archive_dir
        / "uefa_champions_league_qualifying"
        / "evaluations"
        / f"{evaluation_id}.json"
    )
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert evaluation["record_type"] == "prediction_archive_evaluation"
    assert evaluation["snapshot"]["fixture_count"] == 1
    assert evaluation["result_archives"]["count"] == 1
    assert evaluation["outcome_summary"]["matches_evaluated"] == 1
    assert evaluation["outcome_summary"]["top4_score_hits"] in {0, 1}
    assert {"log_loss", "scoreline_nll", "goal_mae"} <= set(evaluation["metrics"])

    with pytest.raises(FileExistsError):
        main(evaluation_command)

    snapshot["created_at_utc"] = "2025-07-09T12:00:01Z"
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        main(
            [
                "evaluate-archive",
                "--snapshot",
                str(snapshot_path),
                "--archive-dir",
                str(archive_dir),
                "--evaluation-id",
                f"tampered-{suffix}",
            ]
        )


def test_cli_snapshot_rejects_elo_without_a_pre_match_snapshot_date():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"elo-boundary-matches-{suffix}.csv"
    fixtures_path = TEST_OUTPUT_DIR / f"elo-boundary-fixtures-{suffix}.csv"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2025-07-01,Alpha,Beta,false,qualification,1,0,1,0,uefa_champions_league_qualifying,2025-26,team-alpha,team-beta,2025-07-01T18:00:00Z,ft90\n",
        encoding="utf-8",
    )
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc,team_a_elo,team_b_elo\n"
        "2025-07-10,Alpha,Beta,false,qualification,uefa_champions_league_qualifying,2025-26,team-alpha,team-beta,2025-07-10T18:00:00Z,1600,1500\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "wc90.cli",
            "snapshot-predict",
            "--profile",
            "uefa_champions_league_qualifying",
            "--matches",
            str(matches_path),
            "--fixtures",
            str(fixtures_path),
            "--as-of",
            "2025-07-09T12:00:00Z",
            "--archive-dir",
            str(TEST_OUTPUT_DIR / f"elo-boundary-archive-{suffix}"),
            "--snapshot-id",
            f"elo-boundary-{suffix}",
        ],
        cwd=ROOT,
        env=_env_with_src_path(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert "elo_snapshot_date" in result.stderr


def test_cli_kleague_snapshot_uses_as_of_nested_venue_split_strategy():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"k1-snapshot-matches-{suffix}.csv"
    fixtures_path = TEST_OUTPUT_DIR / f"k1-snapshot-fixtures-{suffix}.csv"
    archive_dir = TEST_OUTPUT_DIR / f"k1-prediction-archive-{suffix}"
    snapshot_id = f"k1-snapshot-{suffix}"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2024-03-01,Alpha,Beta,false,league,2,0,1,0,k_league_1,2024-25,alpha,beta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-08,Gamma,Delta,false,league,1,0,0,0,k_league_1,2024-25,gamma,delta,2024-03-08T05:00:00Z,ft90\n"
        "2024-03-15,Alpha,Gamma,false,league,1,1,0,1,k_league_1,2024-25,alpha,gamma,2024-03-15T05:00:00Z,ft90\n"
        "2024-03-22,Beta,Delta,false,league,0,1,0,0,k_league_1,2024-25,beta,delta,2024-03-22T05:00:00Z,ft90\n"
        "2024-03-29,Alpha,Delta,false,league,3,1,1,1,k_league_1,2024-25,alpha,delta,2024-03-29T05:00:00Z,ft90\n"
        "2024-04-05,Beta,Gamma,false,league,1,2,1,1,k_league_1,2024-25,beta,gamma,2024-04-05T05:00:00Z,ft90\n"
        "2024-04-12,Alpha,Beta,false,league,9,0,5,0,k_league_1,2024-25,alpha,beta,2024-04-12T05:00:00Z,ft90\n",
        encoding="utf-8",
    )
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc\n"
        "2024-04-13,Alpha,Delta,false,league,k_league_1,2024-25,alpha,delta,2024-04-13T05:00:00Z\n",
        encoding="utf-8",
    )
    command = [
        "snapshot-predict",
        "--profile",
        "k_league_1",
        "--matches",
        str(matches_path),
        "--fixtures",
        str(fixtures_path),
        "--as-of",
        "2024-04-10T00:00:00Z",
        "--archive-dir",
        str(archive_dir),
        "--snapshot-id",
        snapshot_id,
        "--selection-min-train-matches",
        "2",
    ]

    assert main(command) == 0

    snapshot_path = archive_dir / "k_league_1" / f"{snapshot_id}.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    strategy = snapshot["model_strategy"]
    selection = strategy["selection"]
    prediction = snapshot["predictions"][0]["prediction"]

    assert strategy["model_type"] == "venue_split_poisson"
    assert strategy["selection_method"] == "rolling_time_forward_scoreline_nll"
    assert selection["training_match_count"] == 6
    assert selection["training_max_kickoff_utc"] == "2024-04-05T05:00:00Z"
    assert selection["min_train_matches"] == 2
    assert selection["selected_candidate"] in selection["candidate_configs"]
    assert set(selection["candidate_matches_evaluated"]) == set(selection["candidate_configs"])
    assert snapshot["model_config"] == selection["selected_config"]
    assert prediction["model_version"].startswith("venue-split-poisson")
    assert len(prediction["top_scorelines"]) == 4
    assert prediction["scorelines_at_or_above_threshold"]
    assert all(scoreline["probability"] >= 0.05 for scoreline in prediction["scorelines_at_or_above_threshold"])
    assert all(record["ft_a"] != 9 for record in snapshot["training"]["records"])

    with pytest.raises(FileExistsError):
        main(command)


def test_cli_experiment_snapshot_replays_one_formal_snapshot_without_replacing_it():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    archive_dir = TEST_OUTPUT_DIR / f"experiment-baseline-{suffix}"
    experiments_dir = TEST_OUTPUT_DIR / f"experiments-{suffix}"
    snapshot_id = f"formal-{suffix}"
    baseline_command = [
        "snapshot-predict",
        "--profile",
        "k_league_1",
        "--matches",
        str(ROOT / "tests/fixtures/demo_league_matches.csv"),
        "--fixtures",
        str(ROOT / "tests/fixtures/demo_league_fixtures.csv"),
        "--as-of",
        "2026-07-21T12:00:00Z",
        "--archive-dir",
        str(archive_dir),
        "--snapshot-id",
        snapshot_id,
    ]
    assert main(baseline_command) == 0
    baseline_path = archive_dir / "k_league_1" / f"{snapshot_id}.json"
    baseline_bytes = baseline_path.read_bytes()

    experiment_id = f"two-stage-{suffix}"
    assert main(
        [
            "snapshot-experiment",
            "--baseline-snapshot",
            str(baseline_path),
            "--experiments-dir",
            str(experiments_dir),
            "--experiment-id",
            experiment_id,
        ]
    ) == 0

    experiment_path = experiments_dir / "k_league_1" / f"{experiment_id}.json"
    payload = json.loads(experiment_path.read_text(encoding="utf-8"))
    assert payload["record_type"] == "prediction_experiment_snapshot"
    assert payload["experiment_status"] == "rejected_candidate_observation_only"
    assert payload["formal_baseline"]["snapshot_id"] == snapshot_id
    assert payload["formal_baseline"]["snapshot_sha256"]
    assert payload["model_strategy"]["model_class"] == "TwoStageVenueScoreModel"
    assert payload["predictions"]
    assert payload["predictions"][0]["baseline_prediction"]
    assert payload["predictions"][0]["prediction"]["model_version"].startswith("two-stage-venue-score")
    assert baseline_path.read_bytes() == baseline_bytes

    with pytest.raises(FileExistsError):
        main(
            [
                "snapshot-experiment",
                "--baseline-snapshot",
                str(baseline_path),
                "--experiments-dir",
                str(experiments_dir),
                "--experiment-id",
                experiment_id,
            ]
        )


def test_cli_snapshot_predict_automatically_writes_a_side_by_side_experiment():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    archive_dir = TEST_OUTPUT_DIR / f"paired-experiment-baseline-{suffix}"
    snapshot_id = f"paired-formal-{suffix}"

    assert main(
        [
            "snapshot-predict",
            "--profile",
            "k_league_1",
            "--matches",
            str(ROOT / "tests/fixtures/demo_league_matches.csv"),
            "--fixtures",
            str(ROOT / "tests/fixtures/demo_league_fixtures.csv"),
            "--as-of",
            "2026-07-21T12:00:00Z",
            "--archive-dir",
            str(archive_dir),
            "--snapshot-id",
            snapshot_id,
        ]
    ) == 0

    baseline_path = archive_dir / "k_league_1" / f"{snapshot_id}.json"
    experiment_path = archive_dir.parent / "prediction_experiments" / "k_league_1" / f"{snapshot_id}.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))

    assert baseline_path.is_file()
    assert experiment["experiment_status"] == "rejected_candidate_observation_only"
    assert experiment["formal_baseline"]["snapshot_id"] == snapshot_id
    assert experiment["formal_baseline"]["snapshot_sha256"]
    assert experiment["predictions"]
    assert experiment["predictions"][0]["prediction"]["model_version"].startswith("two-stage-venue-score")


def test_snapshot_strategy_only_allows_accepted_top_five_profiles():
    args = argparse.Namespace(
        max_goals=7,
        time_decay_half_life_days=None,
        selection_min_train_matches=100,
    )

    model_class, config, strategy = cli._select_snapshot_model_strategy(
        "italian_serie_a",
        [],
        args,
    )

    assert model_class.__name__ == "DixonColesModel"
    assert config.time_decay_half_life_days is None
    assert strategy["selection_method"] == "independent_forward_backtest_acceptance"
    assert "passed" in strategy["eligibility"]

    for profile_id in (
        "english_premier_league",
        "spanish_la_liga",
        "german_bundesliga",
        "french_ligue_1",
    ):
        with pytest.raises(ValueError, match="independent forward-backtest acceptance gate"):
            cli._select_snapshot_model_strategy(profile_id, [], args)

    with pytest.raises(ValueError, match="validated fixed Dixon-Coles configuration"):
        cli._select_snapshot_model_strategy(
            "italian_serie_a",
            [],
            argparse.Namespace(
                max_goals=7,
                time_decay_half_life_days=365.0,
                selection_min_train_matches=100,
            ),
        )


def test_cli_serie_a_snapshot_uses_the_accepted_dixon_coles_strategy():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"serie-a-snapshot-matches-{suffix}.csv"
    fixtures_path = TEST_OUTPUT_DIR / f"serie-a-snapshot-fixtures-{suffix}.csv"
    archive_dir = TEST_OUTPUT_DIR / f"serie-a-prediction-archive-{suffix}"
    snapshot_id = f"serie-a-snapshot-{suffix}"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2025-08-01,Alpha,Beta,false,league,1,0,0,0,italian_serie_a,2025-26,alpha,beta,2025-08-01T18:00:00Z,ft90\n"
        "2025-08-08,Beta,Alpha,false,league,1,1,0,1,italian_serie_a,2025-26,beta,alpha,2025-08-08T18:00:00Z,ft90\n"
        "2025-08-15,Alpha,Beta,false,league,2,1,1,0,italian_serie_a,2025-26,alpha,beta,2025-08-15T18:00:00Z,ft90\n",
        encoding="utf-8",
    )
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc\n"
        "2025-08-22,Alpha,Beta,false,league,italian_serie_a,2025-26,alpha,beta,2025-08-22T18:00:00Z\n",
        encoding="utf-8",
    )

    assert main(
        [
            "snapshot-predict",
            "--profile",
            "italian_serie_a",
            "--matches",
            str(matches_path),
            "--fixtures",
            str(fixtures_path),
            "--as-of",
            "2025-08-20T00:00:00Z",
            "--archive-dir",
            str(archive_dir),
            "--snapshot-id",
            snapshot_id,
        ]
    ) == 0

    snapshot_path = archive_dir / "italian_serie_a" / f"{snapshot_id}.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))

    assert snapshot["training"]["source_sha256"]
    assert snapshot["model_strategy"]["model_type"] == "dixon_coles"
    assert snapshot["model_strategy"]["selection_method"] == "independent_forward_backtest_acceptance"
    assert len(snapshot["predictions"][0]["prediction"]["top_scorelines"]) == 4


def test_cli_kleague_historical_replay_is_auditable_and_immutable():
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    matches_path = TEST_OUTPUT_DIR / f"k1-replay-matches-{suffix}.csv"
    archive_dir = TEST_OUTPUT_DIR / f"k1-replay-archive-{suffix}"
    replay_id = f"k1-replay-{suffix}"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2024-03-01,Alpha,Beta,false,league,2,0,1,0,k_league_1,2024-25,alpha,beta,2024-03-01T05:00:00Z,ft90\n"
        "2024-03-08,Gamma,Delta,false,league,1,0,0,0,k_league_1,2024-25,gamma,delta,2024-03-08T05:00:00Z,ft90\n"
        "2024-03-15,Alpha,Gamma,false,league,1,1,0,1,k_league_1,2024-25,alpha,gamma,2024-03-15T05:00:00Z,ft90\n"
        "2024-03-22,Beta,Delta,false,league,0,1,0,0,k_league_1,2024-25,beta,delta,2024-03-22T05:00:00Z,ft90\n"
        "2024-03-29,Alpha,Delta,false,league,3,1,1,1,k_league_1,2024-25,alpha,delta,2024-03-29T05:00:00Z,ft90\n"
        "2024-04-05,Beta,Gamma,false,league,1,2,1,1,k_league_1,2024-25,beta,gamma,2024-04-05T05:00:00Z,ft90\n"
        "2024-04-12,Alpha,Beta,false,league,9,0,5,0,k_league_1,2024-25,alpha,beta,2024-04-12T05:00:00Z,ft90\n"
        "2024-04-12,Gamma,Delta,false,league,0,2,0,1,k_league_1,2024-25,gamma,delta,2024-04-12T05:00:00Z,ft90\n",
        encoding="utf-8",
    )
    command = [
        "replay-validate",
        "--profile",
        "k_league_1",
        "--matches",
        str(matches_path),
        "--start-date",
        "2024-04-12",
        "--end-date",
        "2024-04-12",
        "--archive-dir",
        str(archive_dir),
        "--replay-id",
        replay_id,
        "--selection-min-train-matches",
        "2",
    ]

    assert main(command) == 0

    report_path = archive_dir / "k_league_1" / "replays" / f"{replay_id}.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    group = report["kickoff_groups"][0]

    assert report["record_type"] == "historical_replay_validation"
    assert report["source"]["sha256"]
    assert report["replay_window"] == {
        "start_date": "2024-04-12",
        "end_date": "2024-04-12",
        "target_match_count": 2,
        "kickoff_group_count": 1,
    }
    assert group["as_of_utc"] == "2024-04-12T05:00:00Z"
    assert group["training"]["match_count"] == 6
    assert group["training"]["max_kickoff_utc"] == "2024-04-05T05:00:00Z"
    assert group["training"]["records_sha256"]
    assert group["model_strategy"]["model_type"] == "venue_split_poisson"
    assert len(report["predictions"]) == 2
    assert all(len(item["prediction"]["top_scorelines"]) == 4 for item in report["predictions"])
    assert all(item["actual"]["result_scope"] == "ft90" for item in report["predictions"])
    assert {"log_loss", "scoreline_nll", "goal_mae"} <= set(report["metrics"])
    assert report["outcome_summary"]["matches_evaluated"] == 2

    with pytest.raises(FileExistsError):
        main(command)
