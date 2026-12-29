import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from wc90.cli import main
from wc90.market_movement import (
    MarketMovementValidationError,
    build_sporttery_market_movement,
    evaluate_sporttery_total_goal_candidates,
)
from wc90.sporttery import parse_sporttery_capture, write_sporttery_capture
from wc90.sporttery_history import (
    derive_total_goal_market_features,
    parse_sporttery_match_history,
    sporttery_history_url,
    write_sporttery_match_history_capture,
)


SOURCE_URL = (
    "https://webapi.sporttery.cn/gateway/uniform/football/"
    "getMatchCalculatorV1.qry?channel=c&poolCode=had,hhad,crs,ttg,hafu"
)


def _payload(*, had: tuple[str, str, str], handicap_home: str, ttg_three: str) -> dict:
    return {
        "success": True,
        "errorCode": "0",
        "value": {
            "lastUpdateTime": "2026-07-22 17:51:04",
            "matchInfoList": [
                {
                    "subMatchList": [
                        {
                            "matchId": 2040584,
                            "leagueId": 48,
                            "leagueAbbName": "K1",
                            "homeTeamId": 929,
                            "homeTeamAllName": "Seoul",
                            "awayTeamId": 1088,
                            "awayTeamAllName": "Pohang",
                            "matchDate": "2026-07-26",
                            "matchTime": "18:30:00",
                            "had": {"h": had[0], "d": had[1], "a": had[2]},
                            "hhad": {
                                "goalLine": "-1",
                                "h": handicap_home,
                                "d": "3.20",
                                "a": "2.10",
                            },
                            "ttg": {
                                "s0": "21.00",
                                "s1": "7.25",
                                "s2": "4.50",
                                "s3": ttg_three,
                                "s4": "4.20",
                                "s5": "6.50",
                                "s6": "12.00",
                                "s7": "15.00",
                            },
                            "crs": {},
                            "hafu": {},
                        }
                    ]
                }
            ],
        },
    }


def _write_capture(tmp_path, name: str, captured_at: datetime, payload: dict):
    raw_payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    parsed = parse_sporttery_capture(
        json.loads(raw_payload),
        competition_id="k_league_1",
        league_id="48",
        team_aliases={"sporttery:929": "seoul", "sporttery:1088": "pohang"},
        captured_at_utc=captured_at,
        source_url=SOURCE_URL,
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
    )
    return write_sporttery_capture(
        output_dir=tmp_path / name,
        raw_payload=raw_payload,
        parsed=parsed,
        source_url=SOURCE_URL,
        captured_at_utc=captured_at,
    ).output_dir


def test_market_movement_uses_time_order_and_keeps_1x2_handicap_and_total_goal_changes(tmp_path):
    opening = _write_capture(
        tmp_path,
        "opening",
        datetime(2026, 7, 22, 8, 0, tzinfo=timezone.utc),
        _payload(had=("2.00", "3.00", "4.00"), handicap_home="3.40", ttg_three="3.70"),
    )
    latest = _write_capture(
        tmp_path,
        "latest",
        datetime(2026, 7, 25, 8, 0, tzinfo=timezone.utc),
        _payload(had=("1.80", "3.50", "4.50"), handicap_home="3.00", ttg_three="3.20"),
    )

    report = build_sporttery_market_movement(
        [latest, opening],
        competition_id="k_league_1",
        created_at_utc=datetime(2026, 7, 25, 8, 5, tzinfo=timezone.utc),
    )

    assert report["coverage"]["fixture_count"] == 1
    fixture = report["fixtures"][0]
    assert fixture["snapshot_count"] == 2
    assert fixture["one_x_two"]["opening"]["odds"] == {
        "team_a": 2.0,
        "draw": 3.0,
        "team_b": 4.0,
    }
    assert fixture["one_x_two"]["latest"]["odds"]["team_a"] == 1.8
    assert fixture["one_x_two"]["probability_change"]["team_a"] == pytest.approx(0.06085, abs=1e-6)
    assert fixture["handicap"]["opening"]["goal_line"] == "-1"
    assert fixture["handicap"]["latest"]["odds"]["team_a"] == 3.0
    assert fixture["total_goals"]["capture_count"] == 2
    assert fixture["total_goals"]["latest"]["over_2_5_proxy"] > fixture["total_goals"]["opening"]["over_2_5_proxy"]


def test_market_movement_cli_discovers_captures_and_refuses_to_replace_report(tmp_path):
    _write_capture(
        tmp_path,
        "only-capture",
        datetime(2026, 7, 22, 8, 0, tzinfo=timezone.utc),
        _payload(had=("2.00", "3.00", "4.00"), handicap_home="3.40", ttg_three="3.70"),
    )
    output_path = tmp_path / "reports" / "k1-market-movement.json"
    command = [
        "summarize-sporttery-market-movement",
        "--profile",
        "k_league_1",
        "--captures-root",
        str(tmp_path),
        "--output",
        str(output_path),
        "--created-at",
        "2026-07-22T08:05:00Z",
    ]

    assert main(command) == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["record_type"] == "sporttery_market_movement_summary"
    assert report["coverage"]["capture_count"] == 1
    with pytest.raises(FileExistsError):
        main(command)


def test_market_movement_rejects_tampered_capture_artifact(tmp_path):
    capture_dir = _write_capture(
        tmp_path,
        "capture",
        datetime(2026, 7, 22, 8, 0, tzinfo=timezone.utc),
        _payload(had=("2.00", "3.00", "4.00"), handicap_home="3.40", ttg_three="3.70"),
    )
    snapshots_path = capture_dir / "had_1x2.csv"
    snapshots_path.write_text(snapshots_path.read_text(encoding="utf-8").replace("2", "9", 1), encoding="utf-8")

    with pytest.raises(MarketMovementValidationError, match="SHA-256"):
        build_sporttery_market_movement(
            [capture_dir],
            competition_id="k_league_1",
            created_at_utc=datetime(2026, 7, 22, 8, 5, tzinfo=timezone.utc),
        )


def _history_payload() -> dict:
    return {
        "success": True,
        "errorCode": "0",
        "value": {
            "oddsHistory": {
                "matchId": 2040612,
                "leagueId": "48",
                "homeTeamId": 1084,
                "awayTeamId": 1083,
                "hadList": [],
                "hhadList": [],
                "ttgList": [
                    {
                        "updateDate": "2026-07-23",
                        "updateTime": "13:22:33",
                        "s0": "20.00",
                        "s1": "7.00",
                        "s2": "4.50",
                        "s3": "3.10",
                        "s4": "4.10",
                        "s5": "6.50",
                        "s6": "12.00",
                        "s7": "18.00",
                    }
                ],
                "crsList": [],
                "hafuList": [],
            }
        },
    }


def _write_goal_market_batch(tmp_path: Path) -> tuple[Path, dict]:
    raw_payload = json.dumps(_history_payload(), ensure_ascii=False).encode("utf-8")
    kickoff = datetime(2026, 7, 25, 10, 30, tzinfo=timezone.utc)
    parsed = parse_sporttery_match_history(
        json.loads(raw_payload),
        competition_id="k_league_1",
        league_id="48",
        match_id=2040612,
        team_aliases={"sporttery:1084": "gimcheon", "sporttery:1083": "daejeon-hana"},
        kickoff_utc=kickoff,
        retrieved_at_utc=datetime(2026, 7, 24, 8, 0, tzinfo=timezone.utc),
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
    )
    batch_dir = tmp_path / "batch"
    capture = write_sporttery_match_history_capture(
        output_dir=batch_dir / "matches" / "2040612",
        raw_payload=raw_payload,
        parsed=parsed,
        source_url=sporttery_history_url(2040612),
        retrieved_at_utc=datetime(2026, 7, 24, 8, 0, tzinfo=timezone.utc),
    )
    features = derive_total_goal_market_features(
        parsed.market_history["ttg"],
        as_of_utc=datetime(2026, 7, 24, 8, 0, tzinfo=timezone.utc),
        kickoff_utc=kickoff,
    )
    manifest_path = batch_dir / "manifest.json"
    manifest = {
        "schema_version": 1,
        "record_type": "sporttery_upcoming_history_batch_capture",
        "competition_id": "k_league_1",
        "captured_at_utc": "2026-07-24T08:00:00Z",
        "links": [
            {
                "match_id": 2040612,
                "fixture": parsed.fixture,
                "total_goal_features": features,
                "capture_manifest_path": "matches/2040612/manifest.json",
                "capture_manifest_sha256": hashlib.sha256(capture.manifest_json.read_bytes()).hexdigest(),
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, parsed.fixture


def _score_probabilities() -> dict[str, float]:
    return {
        f"{home}-{away}": 1.0 / 64.0
        for home in range(8)
        for away in range(8)
    }


def _write_goal_evaluation(tmp_path: Path, fixture: dict) -> Path:
    fixture_key = "fixture-k1-goals"
    prediction = {"ft90_score_probs": _score_probabilities()}
    snapshot_path = tmp_path / "snapshot.json"
    snapshot = {
        "schema_version": 1,
        "record_type": "prediction_snapshot",
        "snapshot_id": "snapshot-k1-goals",
        "competition_id": "k_league_1",
        "predictions": [{"fixture_key": fixture_key, "fixture": fixture, "prediction": prediction}],
    }
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    result_path = tmp_path / "result.json"
    result = {
        "schema_version": 1,
        "record_type": "ft90_result_archive",
        "snapshot_id": "snapshot-k1-goals",
        "snapshot_sha256": snapshot_sha256,
        "competition_id": "k_league_1",
        "fixture_key": fixture_key,
        "fixture": fixture,
        "result_scope": "ft90",
        "recorded_at_utc": "2026-07-25T13:00:00Z",
        "result": {"ht_a": 1, "ht_b": 1, "ft_a": 2, "ft_b": 2},
    }
    result_path.write_text(json.dumps(result), encoding="utf-8")
    evaluation_path = tmp_path / "evaluation.json"
    evaluation = {
        "schema_version": 1,
        "record_type": "prediction_archive_evaluation",
        "evaluation_id": "evaluation-k1-goals",
        "competition_id": "k_league_1",
        "snapshot": {
            "path": str(snapshot_path),
            "snapshot_id": "snapshot-k1-goals",
            "sha256": snapshot_sha256,
        },
        "evaluations": [
            {
                "fixture_key": fixture_key,
                "fixture": fixture,
                "prediction": prediction,
                "result_archive": {
                    "path": str(result_path),
                    "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
                },
                "actual": {"result_scope": "ft90", "ft_a": 2, "ft_b": 2},
            }
        ],
    }
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
    return evaluation_path


def test_total_goal_candidate_evaluation_compares_pre_kickoff_market_to_frozen_baseline(tmp_path):
    batch_path, fixture = _write_goal_market_batch(tmp_path)
    evaluation_path = _write_goal_evaluation(tmp_path, fixture)

    report = evaluate_sporttery_total_goal_candidates(
        [batch_path],
        [evaluation_path],
        competition_id="k_league_1",
        minimum_fixtures=2,
        created_at_utc=datetime(2026, 7, 25, 13, 5, tzinfo=timezone.utc),
    )

    assert report["record_type"] == "sporttery_total_goal_candidate_evaluation"
    assert report["coverage"]["matched_fixture_count"] == 1
    assert report["thresholds"]["3_plus"]["market_proxy"]["actual_positive_count"] == 1
    assert report["thresholds"]["4_plus"]["frozen_baseline_model"]["actual_positive_count"] == 1
    assert report["upgrade_gate"]["status"] == "insufficient_independent_evidence"
    assert report["time_forward_validation"]["minimum_windows"] == 3
    assert report["time_forward_validation"]["stable_improvement"] is False
    assert report["validation"]["automatic_model_upgrade_forbidden"] is True


def test_total_goal_candidate_evaluation_rejects_tampered_market_history(tmp_path):
    batch_path, fixture = _write_goal_market_batch(tmp_path)
    evaluation_path = _write_goal_evaluation(tmp_path, fixture)
    market_history = batch_path.parent / "matches" / "2040612" / "market_history.json"
    market_history.write_text("{}", encoding="utf-8")

    with pytest.raises(MarketMovementValidationError, match="SHA-256"):
        evaluate_sporttery_total_goal_candidates(
            [batch_path],
            [evaluation_path],
            competition_id="k_league_1",
        )


def test_total_goal_candidate_cli_writes_an_immutable_report(tmp_path):
    batch_path, fixture = _write_goal_market_batch(tmp_path)
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    evaluation_path = _write_goal_evaluation(source_dir, fixture)
    evaluations_dir = tmp_path / "evaluations"
    evaluations_dir.mkdir()
    archived_evaluation = evaluations_dir / evaluation_path.name
    evaluation_path.replace(archived_evaluation)
    output_path = tmp_path / "reports" / "k1-total-goals.json"
    command = [
        "evaluate-sporttery-total-goals",
        "--profile",
        "k_league_1",
        "--market-batch",
        str(batch_path),
        "--evaluations-dir",
        str(evaluations_dir),
        "--output",
        str(output_path),
        "--minimum-fixtures",
        "1",
        "--created-at",
        "2026-07-25T13:05:00Z",
    ]

    assert main(command) == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["coverage"]["matched_fixture_count"] == 1
    assert report["upgrade_gate"]["automatic_model_upgrade_allowed"] is False
    with pytest.raises(FileExistsError):
        main(command)
