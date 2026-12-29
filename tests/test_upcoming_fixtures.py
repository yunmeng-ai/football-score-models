from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json

import pytest

import wc90.upcoming_fixtures as upcoming_fixtures
from wc90.upcoming_fixtures import (
    ESPN_BRAZIL_SERIE_A_SCOREBOARD_ENDPOINT,
    ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT,
    KLEAGUE_SCHEDULE_API_URL,
    SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL,
    SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_URL,
    UpcomingFixtureFetchError,
    fetch_espn_league_upcoming_fixtures,
    fetch_kleague_upcoming_fixtures,
    parse_espn_league_schedule_json,
    fetch_sporttery_brazil_serie_a_upcoming_fixtures,
    parse_espn_brazil_serie_a_schedule_json,
    parse_kleague_schedule_json,
    parse_kleague_schedule_html,
    parse_sporttery_brazil_serie_a_schedule_json,
    parse_sporttery_brazil_serie_a_schedule_html,
    write_espn_brazil_serie_a_schedule_capture,
    write_espn_league_schedule_capture,
    write_kleague_upcoming_capture,
    write_sporttery_brazil_serie_a_schedule_capture,
)
from wc90.schemas import TeamMatchRecord


SOURCE_HTML = """
<table><tbody>
<tr>
  <td>2026.07.25 <span>R20</span></td><td>19:30</td>
  <td>
    <a href="/club/club.do?teamId=K03" title="POHANG">POHANG</a>
    <span class="vs">VS</span>
    <a href="/club/club.do?teamId=K05" title="JEONBUK">JEONBUK</a>
    <span class="label blue">Before Match</span>
    <button onclick="onMatchCenterClicked(2026, 1, 115, 1, 3);">Match Center</button>
  </td>
</tr>
<tr>
  <td>19:30</td>
  <td>
    <a href="/club/club.do?teamId=K35" title="GIMCHEON">GIMCHEON</a>
    <span class="vs">VS</span>
    <a href="/club/club.do?teamId=K10" title="DAEJEON HANA">DAEJEON HANA</a>
    <span class="label blue">Before Match</span>
    <button onclick="onMatchCenterClicked(2026, 1, 116, 1, 3);">Match Center</button>
  </td>
</tr>
<tr>
  <td>2026.07.26 <span>R20</span></td><td>19:30</td>
  <td>
    <a href="/club/club.do?teamId=K27" title="ANYANG">ANYANG</a>
    <span class="vs">VS</span>
    <a href="/club/club.do?teamId=K21" title="GANGWON">GANGWON</a>
    <span class="label blue">Before Match</span>
    <button onclick="onMatchCenterClicked(2026, 1, 117, 1, 3);">Match Center</button>
  </td>
</tr>
</tbody></table>
"""

KNOWN_TEAMS = {
    "pohang": "pohang",
    "jeonbuk": "jeonbuk",
    "gimcheon": "gimcheon",
    "daejeonhana": "daejeon-hana",
    "anyang": "anyang",
    "gangwon": "gangwon",
}

CANONICAL_TEAM_NAMES = {
    "pohang": "POHANG",
    "jeonbuk": "JEONBUK",
    "gimcheon": "GIMCHEON",
    "daejeon-hana": "DAEJEON HANA",
    "anyang": "ANYANG",
    "gangwon": "GANGWON",
}

SCHEDULE_JSON = {
    "resultCode": "200",
    "data": {
        "scheduleList": [
            {
                "year": 2026,
                "leagueId": 1,
                "roundId": 20,
                "gameId": 115,
                "meetSeq": 1,
                "gameDate": "2026.07.25",
                "gameTime": "19:30",
                "gameStatus": "",
                "homeTeam": "K03",
                "homeTeamName": "포항",
                "awayTeam": "K05",
                "awayTeamName": "전북",
            },
            {
                "year": 2026,
                "leagueId": 1,
                "roundId": 20,
                "gameId": 116,
                "meetSeq": 1,
                "gameDate": "2026.07.26",
                "gameTime": "19:30",
                "gameStatus": "",
                "homeTeam": "K27",
                "homeTeamName": "안양",
                "awayTeam": "K21",
                "awayTeamName": "강원",
            },
            {
                "year": 2026,
                "leagueId": 1,
                "roundId": 19,
                "gameId": 114,
                "meetSeq": 1,
                "gameDate": "2026.07.20",
                "gameTime": "19:30",
                "gameStatus": "FE",
                "homeTeam": "K03",
                "homeTeamName": "포항",
                "awayTeam": "K05",
                "awayTeamName": "전북",
            },
        ]
    },
}

ESPN_BRAZIL_SERIE_A_SCOREBOARD = {
    "events": [
        {
            "id": "401999001",
            "date": "2026-07-25T21:30Z",
            "status": {"type": {"state": "pre"}},
            "competitions": [
                {
                    "date": "2026-07-25T21:30Z",
                    "neutralSite": False,
                    "competitors": [
                        {"homeAway": "home", "team": {"id": "3458", "displayName": "Athletico-PR"}},
                        {"homeAway": "away", "team": {"id": "1936", "displayName": "Internacional"}},
                    ],
                }
            ],
        },
        {
            "id": "401999002",
            "date": "2026-07-26T19:00Z",
            "status": {"type": {"state": "pre"}},
            "competitions": [
                {
                    "date": "2026-07-26T19:00Z",
                    "neutralSite": False,
                    "competitors": [
                        {"homeAway": "home", "team": {"id": "9967", "displayName": "Bahia"}},
                        {"homeAway": "away", "team": {"id": "874", "displayName": "Corinthians"}},
                    ],
                }
            ],
        },
    ]
}

ESPN_BRAZIL_TEAM_IDS = {"espn-3458", "espn-1936", "espn-874", "espn-9967"}
ESPN_BRAZIL_CANONICAL_NAMES = {
    "espn-3458": "Athletico-PR",
    "espn-1936": "Internacional",
    "espn-874": "Corinthians",
    "espn-9967": "Bahia",
}

ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD = {
    "events": [
        {
            "id": "402000001",
            "date": "2026-08-15T14:00Z",
            "status": {"type": {"state": "pre"}},
            "competitions": [
                {
                    "date": "2026-08-15T14:00Z",
                    "neutralSite": False,
                    "competitors": [
                        {"homeAway": "home", "team": {"id": "364", "displayName": "Chelsea"}},
                        {"homeAway": "away", "team": {"id": "382", "displayName": "Manchester City"}},
                    ],
                }
            ],
        }
    ]
}

ESPN_ENGLISH_PREMIER_LEAGUE_TEAM_IDS = {"espn-364", "espn-382"}
ESPN_ENGLISH_PREMIER_LEAGUE_CANONICAL_NAMES = {
    "espn-364": "Chelsea",
    "espn-382": "Manchester City",
}

SPORTTERY_BRAZIL_SCHEDULE_HTML = """
<table><tbody>
<tr windex="1" lindex="6">
  <td>周六208</td>
  <td title="巴西甲级联赛"><div class="league-bg">巴甲</div></td>
  <td>
    <img onclick="jcSzsc.subscribeTeam('564', '巴拉纳竞技', true, '6')">
    <a href="https://www.sporttery.cn/jc/zqdz/index.html?showType=2&amp;mid=2040619">
      <span class="zhu_gz">巴拉纳竞技</span><span>VS</span><span class="ke_gz">巴西国际</span>
    </a>
    <img onclick="jcSzsc.subscribeTeam('575', '巴西国际', false, '6')">
  </td>
  <td>2026-07-26 05:30</td><td>待开售</td>
</tr>
<tr windex="1" lindex="6">
  <td>周日217</td>
  <td title="巴西甲级联赛"><div class="league-bg">巴甲</div></td>
  <td>
    <img onclick="jcSzsc.subscribeTeam('571', '弗拉门戈', true, '6')">
    <a href="https://www.sporttery.cn/jc/zqdz/index.html?showType=2&amp;mid=2040639">
      <span class="zhu_gz">弗拉门戈</span><span>VS</span><span class="ke_gz">圣保罗</span>
    </a>
    <img onclick="jcSzsc.subscribeTeam('583', '圣保罗', false, '6')">
  </td>
  <td>2026-07-27 05:30</td><td>待开售</td>
</tr>
<tr><td><div class="league-bg">瑞超</div></td><td>not a Brazil fixture</td></tr>
</tbody></table>
"""

SPORTTERY_BRAZIL_TEAM_ALIASES = {
    "sporttery:564": "espn-3458",
    "sporttery:575": "espn-1936",
    "sporttery:571": "espn-819",
    "sporttery:583": "espn-2026",
}

SPORTTERY_BRAZIL_TEAM_IDS = ESPN_BRAZIL_TEAM_IDS | {"espn-819", "espn-2026"}
SPORTTERY_BRAZIL_CANONICAL_NAMES = {
    **ESPN_BRAZIL_CANONICAL_NAMES,
    "espn-819": "Flamengo",
    "espn-2026": "São Paulo",
}

SPORTTERY_BRAZIL_SCHEDULE_JSON = {
    "errorCode": 0,
    "success": True,
    "value": {
        "matchInfoList": [
            {
                "subMatchList": [
                    {
                        "matchId": 2040619,
                        "leagueId": "6",
                        "homeTeamId": 564,
                        "awayTeamId": 575,
                        "matchDate": "2026-07-26",
                        "matchTime": "05:30",
                    },
                    {
                        "matchId": 2040639,
                        "leagueId": "6",
                        "homeTeamId": 571,
                        "awayTeamId": 583,
                        "matchDate": "2026-07-27",
                        "matchTime": "05:30",
                    },
                    {
                        "matchId": 999001,
                        "leagueId": "58",
                        "homeTeamId": 1,
                        "awayTeamId": 2,
                        "matchDate": "2026-07-26",
                        "matchTime": "18:00",
                    },
                ]
            }
        ]
    },
}


def test_parse_kleague_schedule_keeps_only_verified_fixture_window():
    parsed = parse_kleague_schedule_html(
        SOURCE_HTML,
        as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=48,
        known_teams=KNOWN_TEAMS,
    )

    assert parsed.source_candidate_count == 3
    assert [(fixture.team_a_id, fixture.team_b_id) for fixture in parsed.fixtures] == [
        ("pohang", "jeonbuk"),
        ("gimcheon", "daejeon-hana"),
    ]
    assert [fixture.kickoff_utc for fixture in parsed.fixtures] == [
        "2026-07-25T10:30:00Z",
        "2026-07-25T10:30:00Z",
    ]
    assert all(fixture.stage == "regular-season-r20" for fixture in parsed.fixtures)
    assert all(fixture.source_event_id.startswith("kleague:2026:1:") for fixture in parsed.fixtures)


def test_parse_kleague_schedule_rejects_unresolved_team_identity():
    source = SOURCE_HTML.replace('title="JEONBUK"', 'title="UNKNOWN FC"')

    parsed = parse_kleague_schedule_html(
        source,
        as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=48,
        known_teams=KNOWN_TEAMS,
    )

    assert len(parsed.fixtures) == 1
    assert parsed.rejected[0]["reason"] == "team_identity_not_resolved_from_training_data"


def test_parse_kleague_schedule_json_uses_official_team_ids_and_future_window():
    parsed = parse_kleague_schedule_json(
        SCHEDULE_JSON,
        as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        known_teams=KNOWN_TEAMS,
        canonical_team_names=CANONICAL_TEAM_NAMES,
        source_url=KLEAGUE_SCHEDULE_API_URL,
    )

    assert parsed.source_candidate_count == 2
    assert [(fixture.team_a, fixture.team_b) for fixture in parsed.fixtures] == [
        ("POHANG", "JEONBUK"),
        ("ANYANG", "GANGWON"),
    ]
    assert [fixture.kickoff_utc for fixture in parsed.fixtures] == [
        "2026-07-25T10:30:00Z",
        "2026-07-26T10:30:00Z",
    ]
    assert all(fixture.source_url == KLEAGUE_SCHEDULE_API_URL for fixture in parsed.fixtures)
    assert all(fixture.source_event_id.startswith("kleague:2026:1:") for fixture in parsed.fixtures)


def test_parse_kleague_schedule_json_rejects_an_unmapped_official_team_id():
    source = json.loads(json.dumps(SCHEDULE_JSON))
    source["data"]["scheduleList"][0]["homeTeam"] = "K99"

    parsed = parse_kleague_schedule_json(
        source,
        as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        known_teams=KNOWN_TEAMS,
        canonical_team_names=CANONICAL_TEAM_NAMES,
    )

    assert len(parsed.fixtures) == 1
    assert parsed.rejected[0]["reason"] == "official_team_id_not_mapped_to_training_team"


def test_parse_espn_brazil_schedule_requires_pre_match_events_and_stable_team_ids():
    parsed = parse_espn_brazil_serie_a_schedule_json(
        ESPN_BRAZIL_SERIE_A_SCOREBOARD,
        as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        known_team_ids=ESPN_BRAZIL_TEAM_IDS,
        canonical_team_names=ESPN_BRAZIL_CANONICAL_NAMES,
        source_url=ESPN_BRAZIL_SERIE_A_SCOREBOARD_ENDPOINT,
        source_payload_sha256="fixture-source-sha",
    )

    assert parsed.source_candidate_count == 2
    assert [(fixture.team_a, fixture.team_b) for fixture in parsed.fixtures] == [
        ("Athletico-PR", "Internacional"),
        ("Bahia", "Corinthians"),
    ]
    assert [(fixture.team_a_id, fixture.team_b_id) for fixture in parsed.fixtures] == [
        ("espn-3458", "espn-1936"),
        ("espn-9967", "espn-874"),
    ]
    assert all(fixture.competition_id == "brazil_serie_a" for fixture in parsed.fixtures)
    assert all(fixture.source_event_id.startswith("espn:bra.1:") for fixture in parsed.fixtures)


def test_parse_espn_brazil_schedule_rejects_teams_missing_from_training_boundary():
    parsed = parse_espn_brazil_serie_a_schedule_json(
        ESPN_BRAZIL_SERIE_A_SCOREBOARD,
        as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        known_team_ids=ESPN_BRAZIL_TEAM_IDS - {"espn-9967"},
        canonical_team_names=ESPN_BRAZIL_CANONICAL_NAMES,
    )

    assert len(parsed.fixtures) == 1
    assert parsed.rejected[0]["reason"] == "official_team_id_not_mapped_to_training_team"


def test_parse_generic_espn_schedule_preserves_english_premier_league_boundary_and_season():
    parsed = parse_espn_league_schedule_json(
        ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD,
        competition_id="english_premier_league",
        league_code="eng.1",
        season_start_month=8,
        as_of_utc=datetime(2026, 8, 14, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        known_team_ids=ESPN_ENGLISH_PREMIER_LEAGUE_TEAM_IDS,
        canonical_team_names=ESPN_ENGLISH_PREMIER_LEAGUE_CANONICAL_NAMES,
        source_url=ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT,
        source_payload_sha256="english-fixture-source-sha",
    )

    assert len(parsed.fixtures) == 1
    fixture = parsed.fixtures[0]
    assert fixture.competition_id == "english_premier_league"
    assert fixture.season == "2026-27"
    assert fixture.source_event_id == "espn:eng.1:402000001"
    assert fixture.team_a_id == "espn-364"
    assert fixture.team_b_id == "espn-382"


def test_parse_sporttery_brazil_schedule_retains_official_mid_and_stable_team_ids():
    parsed = parse_sporttery_brazil_serie_a_schedule_html(
        SPORTTERY_BRAZIL_SCHEDULE_HTML,
        as_of_utc=datetime(2026, 7, 24, 15, 30, tzinfo=timezone.utc),
        horizon_hours=72,
        team_aliases=SPORTTERY_BRAZIL_TEAM_ALIASES,
        known_team_ids=SPORTTERY_BRAZIL_TEAM_IDS,
        canonical_team_names=SPORTTERY_BRAZIL_CANONICAL_NAMES,
        source_url=SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_URL,
        source_payload_sha256="sporttery-fixture-source-sha",
    )

    assert parsed.source_candidate_count == 2
    assert [(fixture.team_a, fixture.team_b) for fixture in parsed.fixtures] == [
        ("Athletico-PR", "Internacional"),
        ("Flamengo", "São Paulo"),
    ]
    assert [fixture.kickoff_utc for fixture in parsed.fixtures] == [
        "2026-07-25T21:30:00Z",
        "2026-07-26T21:30:00Z",
    ]
    assert [fixture.source_event_id for fixture in parsed.fixtures] == [
        "sporttery:football:2040619",
        "sporttery:football:2040639",
    ]
    assert [(fixture.source_team_a_id, fixture.source_team_b_id) for fixture in parsed.fixtures] == [
        ("564", "575"),
        ("571", "583"),
    ]


def test_parse_sporttery_brazil_schedule_rejects_unmapped_official_team_id():
    aliases = dict(SPORTTERY_BRAZIL_TEAM_ALIASES)
    aliases.pop("sporttery:583")

    parsed = parse_sporttery_brazil_serie_a_schedule_html(
        SPORTTERY_BRAZIL_SCHEDULE_HTML,
        as_of_utc=datetime(2026, 7, 24, 15, 30, tzinfo=timezone.utc),
        horizon_hours=72,
        team_aliases=aliases,
        known_team_ids=SPORTTERY_BRAZIL_TEAM_IDS,
        canonical_team_names=SPORTTERY_BRAZIL_CANONICAL_NAMES,
    )

    assert len(parsed.fixtures) == 1
    assert parsed.rejected == [
        {
            "reason": "official_team_id_not_mapped_to_training_team",
            "match_id": "2040639",
            "source_team_ids": ["571", "583"],
        }
    ]


def test_parse_sporttery_brazil_schedule_json_retains_official_mid_and_filters_non_brazil_rows():
    parsed = parse_sporttery_brazil_serie_a_schedule_json(
        SPORTTERY_BRAZIL_SCHEDULE_JSON,
        as_of_utc=datetime(2026, 7, 24, 15, 30, tzinfo=timezone.utc),
        horizon_hours=72,
        team_aliases=SPORTTERY_BRAZIL_TEAM_ALIASES,
        known_team_ids=SPORTTERY_BRAZIL_TEAM_IDS,
        canonical_team_names=SPORTTERY_BRAZIL_CANONICAL_NAMES,
        source_url=SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL,
        source_payload_sha256="sporttery-json-source-sha",
    )

    assert parsed.source_candidate_count == 2
    assert [(fixture.team_a_id, fixture.team_b_id) for fixture in parsed.fixtures] == [
        ("espn-3458", "espn-1936"),
        ("espn-819", "espn-2026"),
    ]
    assert [fixture.source_event_id for fixture in parsed.fixtures] == [
        "sporttery:football:2040619",
        "sporttery:football:2040639",
    ]
    assert all(fixture.source_url == SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL for fixture in parsed.fixtures)


def test_fetch_sporttery_brazil_capture_uses_api_json_and_preserves_raw_source(tmp_path, monkeypatch):
    raw_source = json.dumps(SPORTTERY_BRAZIL_SCHEDULE_JSON).encode("utf-8")
    monkeypatch.setattr(
        upcoming_fixtures,
        "_get_sporttery_json_bytes",
        lambda *_args, **_kwargs: raw_source,
    )
    matches = [
        TeamMatchRecord(
            date=date(2026, 7, 20),
            team_a="Athletico-PR",
            team_b="Internacional",
            neutral=False,
            stage="regular-season",
            ft_a=1,
            ft_b=0,
            ht_a=0,
            ht_b=0,
            competition_id="brazil_serie_a",
            season="2026-27",
            team_a_id="espn-3458",
            team_b_id="espn-1936",
        ),
        TeamMatchRecord(
            date=date(2026, 7, 21),
            team_a="Flamengo",
            team_b="Sao Paulo",
            neutral=False,
            stage="regular-season",
            ft_a=2,
            ft_b=1,
            ht_a=1,
            ht_b=0,
            competition_id="brazil_serie_a",
            season="2026-27",
            team_a_id="espn-819",
            team_b_id="espn-2026",
        ),
    ]

    paths = fetch_sporttery_brazil_serie_a_upcoming_fixtures(
        matches=matches,
        output_dir=tmp_path / "capture",
        team_aliases=SPORTTERY_BRAZIL_TEAM_ALIASES,
        as_of_utc=datetime(2026, 7, 24, 15, 30, tzinfo=timezone.utc),
        horizon_hours=72,
    )

    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert paths.raw_source.name == "official_schedule.json"
    assert manifest["coverage"]["accepted_fixture_count"] == 2
    assert manifest["sources"]["responses"][0]["raw_sha256"] == hashlib.sha256(raw_source).hexdigest()


def test_write_espn_brazil_capture_keeps_raw_response_and_refuses_replacement(tmp_path):
    raw_source = json.dumps(ESPN_BRAZIL_SERIE_A_SCOREBOARD).encode("utf-8")
    parsed = parse_espn_brazil_serie_a_schedule_json(
        ESPN_BRAZIL_SERIE_A_SCOREBOARD,
        as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        known_team_ids=ESPN_BRAZIL_TEAM_IDS,
        canonical_team_names=ESPN_BRAZIL_CANONICAL_NAMES,
    )

    paths = write_espn_brazil_serie_a_schedule_capture(
        output_dir=tmp_path / "capture",
        source_payloads=[(2026, raw_source, ESPN_BRAZIL_SERIE_A_SCOREBOARD)],
        parsed=parsed,
        captured_at_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
    )

    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert manifest["competition_id"] == "brazil_serie_a"
    assert manifest["sources"]["name"] == "ESPN Brazilian Serie A scoreboard"
    assert manifest["coverage"]["accepted_fixture_count"] == 2
    assert hashlib.sha256(raw_source).hexdigest() in paths.fixtures_csv.read_text(encoding="utf-8-sig")

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        write_espn_brazil_serie_a_schedule_capture(
            output_dir=tmp_path / "capture",
            source_payloads=[(2026, raw_source, ESPN_BRAZIL_SERIE_A_SCOREBOARD)],
            parsed=parsed,
            captured_at_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
            horizon_hours=72,
        )


def test_write_generic_espn_capture_records_english_premier_league_provenance(tmp_path):
    raw_source = json.dumps(ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD).encode("utf-8")
    parsed = parse_espn_league_schedule_json(
        ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD,
        competition_id="english_premier_league",
        league_code="eng.1",
        season_start_month=8,
        as_of_utc=datetime(2026, 8, 14, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        known_team_ids=ESPN_ENGLISH_PREMIER_LEAGUE_TEAM_IDS,
        canonical_team_names=ESPN_ENGLISH_PREMIER_LEAGUE_CANONICAL_NAMES,
        source_url=ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT,
    )

    paths = write_espn_league_schedule_capture(
        output_dir=tmp_path / "epl-capture",
        competition_id="english_premier_league",
        source_name="ESPN English Premier League scoreboard",
        source_payloads=[(2026, raw_source, ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD)],
        parsed=parsed,
        captured_at_utc=datetime(2026, 8, 14, 10, 0, tzinfo=timezone.utc),
        horizon_hours=72,
        source_url=ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT,
    )

    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert manifest["competition_id"] == "english_premier_league"
    assert manifest["sources"]["name"] == "ESPN English Premier League scoreboard"
    assert manifest["coverage"]["accepted_fixture_count"] == 1


def test_fetch_generic_espn_schedule_filters_to_the_english_premier_league_training_boundary(
    tmp_path, monkeypatch
):
    raw_source = json.dumps(ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD).encode("utf-8")
    monkeypatch.setattr(
        upcoming_fixtures,
        "_get_espn_json_bytes",
        lambda *_args, **_kwargs: raw_source,
    )
    matches = [
        TeamMatchRecord(
            date=date(2026, 5, 20),
            team_a="Chelsea",
            team_b="Manchester City",
            neutral=False,
            stage="regular-season",
            ft_a=1,
            ft_b=1,
            ht_a=0,
            ht_b=1,
            competition_id="english_premier_league",
            season="2025-26",
            team_a_id="espn-364",
            team_b_id="espn-382",
            kickoff_utc=datetime(2026, 5, 20, 14, 0, tzinfo=timezone.utc),
            result_scope="ft90",
        )
    ]

    paths = fetch_espn_league_upcoming_fixtures(
        matches=matches,
        output_dir=tmp_path / "epl-fetch-capture",
        competition_id="english_premier_league",
        league_code="eng.1",
        source_name="ESPN English Premier League scoreboard",
        source_url=ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT,
        season_start_month=8,
        as_of_utc=datetime(2026, 8, 14, 10, 0, tzinfo=timezone.utc),
    )

    fixture_rows = paths.fixtures_csv.read_text(encoding="utf-8-sig")
    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert "espn:eng.1:402000001" in fixture_rows
    assert manifest["competition_id"] == "english_premier_league"
    assert manifest["coverage"]["accepted_fixture_count"] == 1


def test_write_sporttery_brazil_capture_keeps_raw_html_and_refuses_replacement(tmp_path):
    raw_source = SPORTTERY_BRAZIL_SCHEDULE_HTML.encode("utf-8")
    parsed = parse_sporttery_brazil_serie_a_schedule_html(
        SPORTTERY_BRAZIL_SCHEDULE_HTML,
        as_of_utc=datetime(2026, 7, 24, 15, 30, tzinfo=timezone.utc),
        horizon_hours=72,
        team_aliases=SPORTTERY_BRAZIL_TEAM_ALIASES,
        known_team_ids=SPORTTERY_BRAZIL_TEAM_IDS,
        canonical_team_names=SPORTTERY_BRAZIL_CANONICAL_NAMES,
    )

    paths = write_sporttery_brazil_serie_a_schedule_capture(
        output_dir=tmp_path / "capture",
        raw_source=raw_source,
        parsed=parsed,
        captured_at_utc=datetime(2026, 7, 24, 15, 30, tzinfo=timezone.utc),
        horizon_hours=72,
    )

    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert manifest["competition_id"] == "brazil_serie_a"
    assert manifest["sources"]["name"] == "China Sport Lottery football schedule"
    assert manifest["coverage"]["accepted_fixture_count"] == 2
    assert hashlib.sha256(raw_source).hexdigest() in paths.fixtures_csv.read_text(encoding="utf-8-sig")

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        write_sporttery_brazil_serie_a_schedule_capture(
            output_dir=tmp_path / "capture",
            raw_source=raw_source,
            parsed=parsed,
            captured_at_utc=datetime(2026, 7, 24, 15, 30, tzinfo=timezone.utc),
            horizon_hours=72,
        )


def test_write_kleague_capture_records_raw_hash_and_refuses_replacement(tmp_path):
    raw_source = SOURCE_HTML.encode("utf-8")
    captured_at = datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc)
    parsed = parse_kleague_schedule_html(
        SOURCE_HTML,
        as_of_utc=captured_at,
        horizon_hours=48,
        known_teams=KNOWN_TEAMS,
    )

    paths = write_kleague_upcoming_capture(
        output_dir=tmp_path / "capture",
        raw_source=raw_source,
        parsed=parsed,
        captured_at_utc=captured_at,
        horizon_hours=48,
    )

    manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert manifest["source"]["raw_sha256"] == hashlib.sha256(raw_source).hexdigest()
    assert manifest["coverage"]["accepted_fixture_count"] == 2
    fixture_csv = paths.fixtures_csv.read_text(encoding="utf-8-sig")
    assert "kleague:2026:1:115:1" in fixture_csv
    assert hashlib.sha256(raw_source).hexdigest() in fixture_csv

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        write_kleague_upcoming_capture(
            output_dir=tmp_path / "capture",
            raw_source=raw_source,
            parsed=parsed,
            captured_at_utc=captured_at,
            horizon_hours=48,
        )


def test_parse_kleague_schedule_rejects_naive_cutoff_time():
    with pytest.raises(UpcomingFixtureFetchError, match="UTC offset"):
        parse_kleague_schedule_html(
            SOURCE_HTML,
            as_of_utc=datetime(2026, 7, 24, 10, 0),
            horizon_hours=48,
            known_teams=KNOWN_TEAMS,
        )


def test_fetch_failure_writes_an_immutable_network_audit_record(tmp_path, monkeypatch):
    def fail_download(*_args, **_kwargs):
        raise UpcomingFixtureFetchError("Unable to retrieve official K League schedule: proxy refused")

    monkeypatch.setattr(upcoming_fixtures, "_post_kleague_schedule_json", fail_download)
    output_dir = tmp_path / "failed-capture"

    with pytest.raises(UpcomingFixtureFetchError, match="proxy refused"):
        fetch_kleague_upcoming_fixtures(
            matches=[],
            output_dir=output_dir,
            as_of_utc=datetime(2026, 7, 24, 10, 0, tzinfo=timezone.utc),
        )

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["record_type"] == "upcoming_fixture_capture_failure"
    assert manifest["outcome"] == "network_unavailable"
    assert "proxy refused" in manifest["error"]
