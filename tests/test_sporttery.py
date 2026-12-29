import csv
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from wc90.sporttery import (
    SPORTTERY_PROVIDER,
    SportteryParseError,
    link_sporttery_capture_to_fixtures,
    parse_sporttery_capture,
    write_sporttery_capture,
)
from wc90.schemas import MatchInput


SOURCE_URL = (
    "https://webapi.sporttery.cn/gateway/uniform/football/"
    "getMatchCalculatorV1.qry?channel=c&poolCode=had,hhad,crs,ttg,hafu"
)
CAPTURED_AT = datetime(2026, 7, 22, 8, 0, tzinfo=timezone.utc)


def _payload() -> dict:
    return {
        "success": True,
        "errorCode": "0",
        "value": {
            "lastUpdateTime": "2026-07-22 17:51:04",
            "matchInfoList": [
                {
                    "businessDate": "2026-07-22",
                    "subMatchList": [
                        {
                            "matchId": 2040584,
                            "leagueId": 48,
                            "leagueAbbName": "韩职",
                            "homeTeamId": 929,
                            "homeTeamAllName": "首尔FC",
                            "awayTeamId": 1088,
                            "awayTeamAllName": "浦项制铁",
                            "matchDate": "2026-07-26",
                            "matchTime": "18:30:00",
                            "had": {"h": "1.63", "d": "3.25", "a": "4.80"},
                            "hhad": {"goalLine": "-1", "h": "3.38", "d": "3.00", "a": "2.00"},
                            "crs": {"s00s00": "21.00", "s01s01": "7.50"},
                            "ttg": {"s0": "21.00", "s1": "7.25"},
                            "hafu": {"hh": "4.75", "dd": "6.75"},
                        }
                    ],
                }
            ],
        },
    }


def _parsed(payload: dict | None = None):
    raw_payload = json.dumps(payload or _payload(), ensure_ascii=False).encode("utf-8")
    return parse_sporttery_capture(
        json.loads(raw_payload),
        competition_id="k_league_1",
        league_id="48",
        team_aliases={"sporttery:929": "seoul", "sporttery:1088": "pohang"},
        captured_at_utc=CAPTURED_AT,
        source_url=SOURCE_URL,
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
    )


def test_complete_had_market_creates_auditable_1x2_snapshot_and_secondary_markets():
    parsed = _parsed()

    assert len(parsed.snapshots) == 1
    snapshot = parsed.snapshots[0]
    assert snapshot.provider == SPORTTERY_PROVIDER
    assert snapshot.team_a_id == "seoul"
    assert snapshot.team_b_id == "pohang"
    assert snapshot.kickoff_utc.isoformat() == "2026-07-26T10:30:00+00:00"
    assert (snapshot.odds_a, snapshot.odds_draw, snapshot.odds_b) == (1.63, 3.25, 4.8)
    assert parsed.provider_last_update_at_utc == "2026-07-22T09:51:04Z"
    assert parsed.skipped_matches == []
    assert parsed.secondary_markets == [
        {
            "match_id": 2040584,
            "league_id": "48",
            "league_name": "韩职",
            "home_team": {"sporttery_team_id": "929", "name": "首尔FC"},
            "away_team": {"sporttery_team_id": "1088", "name": "浦项制铁"},
            "team_a_id": "seoul",
            "team_b_id": "pohang",
            "kickoff_utc": "2026-07-26T10:30:00Z",
            "markets": {
                "hhad": {"goalLine": "-1", "h": "3.38", "d": "3.00", "a": "2.00"},
                "crs": {"s00s00": "21.00", "s01s01": "7.50"},
                "ttg": {"s0": "21.00", "s1": "7.25"},
                "hafu": {"hh": "4.75", "dd": "6.75"},
            },
        }
    ]


def test_incomplete_had_or_missing_team_alias_is_rejected_without_fuzzy_matching():
    payload = _payload()
    unavailable = deepcopy(payload["value"]["matchInfoList"][0]["subMatchList"][0])
    unavailable["matchId"] = 2040585
    unavailable["had"] = {"h": "--", "d": "--", "a": "--"}
    payload["value"]["matchInfoList"][0]["subMatchList"].append(unavailable)

    parsed = _parsed(payload)
    missing_alias = parse_sporttery_capture(
        payload,
        competition_id="k_league_1",
        league_id="48",
        team_aliases={},
        captured_at_utc=CAPTURED_AT,
        source_url=SOURCE_URL,
        raw_payload_sha256="a" * 64,
    )

    assert len(parsed.snapshots) == 1
    assert parsed.skipped_matches == [{"match_id": 2040585, "reason": "had_incomplete"}]
    assert missing_alias.snapshots == []
    assert missing_alias.skipped_matches == [
        {
            "match_id": 2040584,
            "reason": "team_alias_missing",
            "missing_aliases": ["sporttery:929", "sporttery:1088"],
        },
        {"match_id": 2040585, "reason": "had_incomplete"},
    ]


def test_invalid_official_response_is_rejected():
    payload = _payload()
    payload["success"] = False

    with pytest.raises(SportteryParseError, match="success"):
        _parsed(payload)


def test_capture_artifacts_are_immutable_and_contain_raw_hash_and_secondary_markets(tmp_path):
    raw_payload = json.dumps(_payload(), ensure_ascii=False).encode("utf-8")
    parsed = _parsed()
    output_dir = tmp_path / "capture"

    paths = write_sporttery_capture(
        output_dir=output_dir,
        raw_payload=raw_payload,
        parsed=parsed,
        source_url=SOURCE_URL,
        captured_at_utc=CAPTURED_AT,
    )

    with paths.snapshots_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {
            "competition_id": "k_league_1",
            "team_a_id": "seoul",
            "team_b_id": "pohang",
            "kickoff_utc": "2026-07-26T10:30:00Z",
            "captured_at_utc": "2026-07-22T08:00:00Z",
            "provider": SPORTTERY_PROVIDER,
            "source_url": SOURCE_URL,
            "odds_a": "1.63",
            "odds_draw": "3.25",
            "odds_b": "4.8",
            "raw_payload_sha256": hashlib.sha256(raw_payload).hexdigest(),
        }
    ]
    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert manifest["record_type"] == "sporttery_fixed_bonus_capture"
    assert manifest["provider"] == SPORTTERY_PROVIDER
    assert manifest["raw_payload"]["sha256"] == hashlib.sha256(raw_payload).hexdigest()
    assert manifest["provider_last_update_at_utc"] == "2026-07-22T09:51:04Z"
    supplemental = json.loads(paths.secondary_markets_json.read_text(encoding="utf-8"))
    assert supplemental["record_type"] == "sporttery_secondary_fixed_bonus_markets"
    assert supplemental["markets"] == parsed.secondary_markets

    with pytest.raises(FileExistsError):
        write_sporttery_capture(
            output_dir=output_dir,
            raw_payload=raw_payload,
            parsed=parsed,
            source_url=SOURCE_URL,
            captured_at_utc=CAPTURED_AT,
        )


def test_capture_script_can_replay_an_offline_raw_response(tmp_path):
    from scripts.capture_sporttery_snapshot import main

    raw_path = tmp_path / "response.json"
    aliases_path = tmp_path / "aliases.json"
    output_dir = tmp_path / "capture"
    raw_path.write_text(json.dumps(_payload(), ensure_ascii=False), encoding="utf-8")
    aliases_path.write_text(
        json.dumps({"sporttery:929": "seoul", "sporttery:1088": "pohang"}),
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
            "--raw-input",
            str(raw_path),
            "--captured-at",
            "2026-07-22T08:00:00Z",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0
    assert (output_dir / "response.json").read_bytes() == raw_path.read_bytes()
    assert (output_dir / "had_1x2.csv").is_file()


def test_links_a_verified_sporttery_market_to_one_official_fixture_without_name_matching():
    parsed = _parsed()
    fixture = MatchInput(
        date=datetime(2026, 7, 26, tzinfo=timezone.utc).date(),
        team_a="SEOUL",
        team_b="POHANG",
        neutral=False,
        stage="regular-season-r20",
        competition_id="k_league_1",
        season="2026-27",
        team_a_id="seoul",
        team_b_id="pohang",
        kickoff_utc=datetime(2026, 7, 26, 10, 30, tzinfo=timezone.utc),
    )

    result = link_sporttery_capture_to_fixtures(parsed, [fixture])

    assert len(result.links) == 1
    assert result.links[0].match_id == 2040584
    assert result.links[0].fixture_index == 0
    assert result.rejected == []
