import hashlib
import json
from datetime import datetime, timezone

import pytest

from wc90.sporttery_history import (
    SPORTTERY_HISTORY_CLIENT_CODE,
    SportteryHistoryParseError,
    derive_total_goal_market_features,
    parse_sporttery_match_history,
    sporttery_history_url,
    write_sporttery_match_history_capture,
)


def _payload() -> dict:
    return {
        "success": True,
        "errorCode": "0",
        "value": {
            "oddsHistory": {
                "matchId": 2040612,
                "leagueId": "48",
                "homeTeamId": 1084,
                "awayTeamId": 1234,
                "hadList": [
                    {"updateDate": "2026-07-23", "updateTime": "13:22:33", "h": "1.90", "d": "3.20", "a": "3.90"},
                    {"updateDate": "2026-07-24", "updateTime": "12:25:35", "h": "1.80", "d": "3.30", "a": "4.10"},
                ],
                "hhadList": [
                    {"updateDate": "2026-07-23", "updateTime": "13:22:33", "goalLine": "-1", "h": "3.40", "d": "3.30", "a": "1.95"}
                ],
                "ttgList": [
                    {
                        "updateDate": "2026-07-23",
                        "updateTime": "13:22:33",
                        "s0": "19.00", "s1": "6.50", "s2": "4.00", "s3": "3.45",
                        "s4": "4.55", "s5": "7.00", "s6": "12.00", "s7": "16.00",
                    }
                ],
                "crsList": [{"updateDate": "2026-07-23", "updateTime": "13:22:33", "s01s00": "8.50"}],
                "hafuList": [{"updateDate": "2026-07-23", "updateTime": "13:22:33", "hh": "2.15"}],
            }
        },
    }


def _parse(payload: dict | None = None):
    raw_payload = json.dumps(payload or _payload(), ensure_ascii=False).encode("utf-8")
    return parse_sporttery_match_history(
        json.loads(raw_payload),
        competition_id="k_league_1",
        league_id="48",
        match_id=2040612,
        team_aliases={"sporttery:1084": "gimcheon", "sporttery:1234": "daejeon-hana"},
        kickoff_utc=datetime(2026, 7, 25, 10, 30, tzinfo=timezone.utc),
        retrieved_at_utc=datetime(2026, 7, 24, 8, 0, tzinfo=timezone.utc),
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
    )


def test_parses_official_match_history_with_pre_kickoff_only_market_timelines():
    parsed = _parse()

    assert parsed.fixture == {
        "competition_id": "k_league_1",
        "team_a_id": "gimcheon",
        "team_b_id": "daejeon-hana",
        "kickoff_utc": "2026-07-25T10:30:00Z",
    }
    assert parsed.match_id == 2040612
    assert parsed.market_history["had"][0]["published_at_utc"] == "2026-07-23T05:22:33Z"
    assert parsed.market_history["had"][-1]["odds"] == {
        "team_a": 1.8,
        "draw": 3.3,
        "team_b": 4.1,
    }
    assert parsed.market_history["hhad"][0]["goal_line"] == "-1"
    assert parsed.market_history["ttg"][0]["odds"]["7+"] == 16.0
    assert parsed.market_history["crs"][0]["odds"]["s01s00"] == 8.5


def test_rejects_any_post_kickoff_history_record():
    payload = _payload()
    payload["value"]["oddsHistory"]["hadList"][-1]["updateDate"] = "2026-07-25"
    payload["value"]["oddsHistory"]["hadList"][-1]["updateTime"] = "18:30:00"

    with pytest.raises(SportteryHistoryParseError, match="earlier than kickoff"):
        _parse(payload)


def test_writes_immutable_raw_and_normalized_history_artifacts(tmp_path):
    raw_payload = json.dumps(_payload(), ensure_ascii=False).encode("utf-8")
    paths = write_sporttery_match_history_capture(
        output_dir=tmp_path / "capture",
        raw_payload=raw_payload,
        parsed=_parse(),
        source_url=sporttery_history_url(2040612),
        retrieved_at_utc=datetime(2026, 7, 24, 8, 0, tzinfo=timezone.utc),
    )

    assert paths.raw_payload_json.read_bytes() == raw_payload
    normalized = json.loads(paths.market_history_json.read_text(encoding="utf-8"))
    assert normalized["record_type"] == "sporttery_match_market_history"
    assert normalized["markets"]["had"][1]["odds"]["team_a"] == 1.8
    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert manifest["source_url"] == sporttery_history_url(2040612)
    assert manifest["raw_payload"]["sha256"] == hashlib.sha256(raw_payload).hexdigest()
    with pytest.raises(FileExistsError):
        write_sporttery_match_history_capture(
            output_dir=paths.output_dir,
            raw_payload=raw_payload,
            parsed=_parse(),
            source_url=sporttery_history_url(2040612),
            retrieved_at_utc=datetime(2026, 7, 24, 8, 0, tzinfo=timezone.utc),
        )


def test_history_url_uses_the_same_client_code_as_the_official_page():
    assert SPORTTERY_HISTORY_CLIENT_CODE == "3001"
    assert sporttery_history_url(2040612).endswith("clientCode=3001&matchId=2040612")


def test_total_goal_features_use_the_latest_pre_cutoff_history_and_keep_7_plus_as_a_lower_bound():
    parsed = _parse()

    features = derive_total_goal_market_features(
        parsed.market_history["ttg"],
        as_of_utc=datetime(2026, 7, 24, 8, 0, tzinfo=timezone.utc),
        kickoff_utc=parsed.kickoff_utc,
    )

    assert features["selected_published_at_utc"] == "2026-07-23T05:22:33Z"
    assert features["category_probabilities"]["7+"] > 0
    assert features["p_3_plus_proxy"] > features["p_4_plus_proxy"]
    assert features["expected_goals_lower_bound"] < 7


def test_history_capture_script_replays_a_saved_official_response(tmp_path):
    from scripts.capture_sporttery_match_history import main

    raw_path = tmp_path / "response.json"
    aliases_path = tmp_path / "aliases.json"
    output_dir = tmp_path / "capture"
    raw_path.write_text(json.dumps(_payload(), ensure_ascii=False), encoding="utf-8")
    aliases_path.write_text(
        json.dumps({"sporttery:1084": "gimcheon", "sporttery:1234": "daejeon-hana"}),
        encoding="utf-8",
    )

    assert main(
        [
            "--profile",
            "k_league_1",
            "--league-id",
            "48",
            "--aliases",
            str(aliases_path),
            "--match-id",
            "2040612",
            "--kickoff-utc",
            "2026-07-25T10:30:00Z",
            "--raw-input",
            str(raw_path),
            "--retrieved-at",
            "2026-07-24T08:00:00Z",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0
    assert (output_dir / "market_history.json").is_file()
