import hashlib
import json
from datetime import datetime, timezone


def _overview_payload() -> dict:
    return {
        "success": True,
        "errorCode": "0",
        "value": {
            "matchInfoList": [
                {
                    "subMatchList": [
                        {
                            "matchId": 2040612,
                            "leagueId": 48,
                            "leagueAbbName": "K1",
                            "homeTeamId": 1084,
                            "homeTeamAllName": "Gimcheon",
                            "awayTeamId": 1083,
                            "awayTeamAllName": "Daejeon",
                            "matchDate": "2026-07-25",
                            "matchTime": "18:30:00",
                            "had": {"h": "2.82", "d": "3.10", "a": "2.21"},
                            "hhad": {"goalLine": "0", "h": "2.20", "d": "3.00", "a": "2.75"},
                            "ttg": {"s0": "19.0", "s1": "6.5"},
                            "crs": {},
                            "hafu": {},
                        }
                    ]
                }
            ]
        },
    }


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
                "hadList": [
                    {"updateDate": "2026-07-24", "updateTime": "09:22:39", "h": "2.82", "d": "3.10", "a": "2.21"}
                ],
                "hhadList": [
                    {"updateDate": "2026-07-24", "updateTime": "09:22:39", "goalLine": "0", "h": "2.20", "d": "3.00", "a": "2.75"}
                ],
                "ttgList": [
                    {
                        "updateDate": "2026-07-24", "updateTime": "09:22:39",
                        "s0": "19.0", "s1": "6.5", "s2": "4.0", "s3": "3.4",
                        "s4": "4.6", "s5": "7.0", "s6": "12.0", "s7": "16.0",
                    }
                ],
                "crsList": [],
                "hafuList": [],
            }
        },
    }


def test_upcoming_history_capture_links_official_fixture_to_mid_and_writes_one_immutable_batch(tmp_path):
    from scripts.capture_sporttery_upcoming_history import main

    fixtures_path = tmp_path / "fixtures.csv"
    aliases_path = tmp_path / "aliases.json"
    overview_path = tmp_path / "overview.json"
    history_dir = tmp_path / "histories"
    output_dir = tmp_path / "batch"
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc\n"
        "2026-07-25,GIMCHEON,DAEJEON,false,regular-season,k_league_1,2026-27,gimcheon,daejeon-hana,2026-07-25T10:30:00Z\n",
        encoding="utf-8",
    )
    aliases_path.write_text(
        json.dumps({"sporttery:1084": "gimcheon", "sporttery:1083": "daejeon-hana"}),
        encoding="utf-8",
    )
    overview_path.write_text(json.dumps(_overview_payload()), encoding="utf-8")
    history_dir.mkdir()
    (history_dir / "2040612.json").write_text(json.dumps(_history_payload()), encoding="utf-8")

    assert main(
        [
            "--profile", "k_league_1",
            "--league-id", "48",
            "--aliases", str(aliases_path),
            "--fixtures", str(fixtures_path),
            "--raw-input", str(overview_path),
            "--captured-at", "2026-07-24T08:00:00Z",
            "--history-input-dir", str(history_dir),
            "--retrieved-at", "2026-07-24T08:01:00Z",
            "--output-dir", str(output_dir),
        ]
    ) == 0

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["record_type"] == "sporttery_upcoming_history_batch_capture"
    assert manifest["coverage"]["linked_fixture_count"] == 1
    assert manifest["links"][0]["match_id"] == 2040612
    assert manifest["links"][0]["total_goal_features"]["p_3_plus_proxy"] > 0
    assert (output_dir / "matches" / "2040612" / "market_history.json").is_file()
    assert manifest["sources"]["fixtures_sha256"] == hashlib.sha256(fixtures_path.read_bytes()).hexdigest()
