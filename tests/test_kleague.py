from datetime import date, datetime, timezone

import pytest

from wc90.kleague import KLeagueImportError, parse_match_info, to_match_record


def _event(name: str, side: str) -> dict[str, object]:
    return {"eventName": name, "homeOrAway": side}


def _payload() -> dict[str, object]:
    return {
        "resultCode": "200",
        "data": {
            "gameStatus": "FE",
            "homeGoal": 1,
            "awayGoal": 2,
            "firstHalf": [_event("득점", "HOME"), _event("자책골", "HOME")],
            "secondHalf": [_event("득점", "AWAY")],
            "EfirstHalf": [],
            "EsecondHalf": [],
        },
    }


def test_parse_match_info_counts_regular_and_own_goals_in_the_correct_team_total():
    assert parse_match_info(_payload()) == (1, 1, 1, 2)


def test_parse_match_info_rejects_timeline_that_disagrees_with_official_full_time_score():
    payload = _payload()
    payload["data"]["awayGoal"] = 1  # type: ignore[index]

    with pytest.raises(KLeagueImportError, match="does not match"):
        parse_match_info(payload)


def test_to_match_record_converts_korean_kickoff_time_to_utc_and_sets_k1_contract_fields():
    schedule_row = {
        "year": 2025,
        "match_id": 1,
        "date_kst": "2025-02-15",
        "time_kst": "13:00",
        "round": "R1",
        "home": "POHANG",
        "away": "DAEJEON HANA",
        "home_goals": 1,
        "away_goals": 2,
    }

    record = to_match_record(schedule_row, _payload())

    assert record.date == date(2025, 2, 15)
    assert record.kickoff_utc == datetime(2025, 2, 15, 4, 0, tzinfo=timezone.utc)
    assert (record.ht_a, record.ht_b, record.ft_a, record.ft_b) == (1, 1, 1, 2)
    assert record.competition_id == "k_league_1"
    assert record.season == "2025-26"
    assert record.team_a_id == "pohang"
    assert record.team_b_id == "daejeon-hana"


def test_to_match_record_accepts_a_schedule_row_without_a_repeated_round_label():
    schedule_row = {
        "year": 2025,
        "match_id": 2,
        "date_kst": "2025-02-15",
        "time_kst": "15:30",
        "home": "JEJU",
        "away": "SEOUL",
        "home_goals": 1,
        "away_goals": 2,
    }

    record = to_match_record(schedule_row, _payload())

    assert record.stage == "regular-season"
