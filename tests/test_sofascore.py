from datetime import datetime, timezone

from wc90.sofascore import normalize_qualifying_events


def _qualifying_event() -> dict[str, object]:
    return {
        "id": 1001,
        "startTimestamp": 1628100000,
        "status": {"type": "finished"},
        "tournament": {"slug": "uefa-champions-league-qualification"},
        "roundInfo": {"slug": "qualification-round-3"},
        "homeTeam": {"id": 1925, "name": "Ferencvaros TC"},
        "awayTeam": {"id": 2216, "name": "SK Slavia Praha"},
        "homeScore": {"current": 3, "period1": 1, "normaltime": 2},
        "awayScore": {"current": 1, "period1": 0, "normaltime": 0},
    }


def test_normalize_qualifying_events_uses_normal_time_not_extra_time_score():
    records, skipped = normalize_qualifying_events([_qualifying_event()], "21/22")

    assert skipped == []
    assert records == [
        {
            "date": "2021-08-04",
            "team_a": "Ferencvaros TC",
            "team_b": "SK Slavia Praha",
            "neutral": "false",
            "stage": "qualification-round-3",
            "ft_a": 2,
            "ft_b": 0,
            "ht_a": 1,
            "ht_b": 0,
            "competition_id": "uefa_champions_league_qualifying",
            "season": "2021-22",
            "team_a_id": "sofascore-1925",
            "team_b_id": "sofascore-2216",
            "kickoff_utc": datetime.fromtimestamp(1628100000, timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "result_scope": "ft90",
            "source_event_id": "1001",
        }
    ]


def test_normalize_qualifying_events_skips_non_qualifying_and_incomplete_events():
    non_qualifying = _qualifying_event()
    non_qualifying["tournament"] = {"slug": "uefa-champions-league"}
    missing_normal_time = _qualifying_event()
    missing_normal_time["homeScore"] = {"current": 2, "period1": 1}

    records, skipped = normalize_qualifying_events(
        [non_qualifying, missing_normal_time], "21/22"
    )

    assert records == []
    assert skipped == ["1001:not_qualifying", "1001:missing_score_fields"]
