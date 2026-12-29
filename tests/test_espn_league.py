from datetime import datetime, timezone

import pytest

from wc90.espn_league import (
    ESPNLeagueImportError,
    get_top_five_league,
    normalize_finished_event,
)


def _competitor(
    side: str,
    team_id: str,
    name: str,
    score: int,
    linescores: list[int] | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "homeAway": side,
        "team": {"id": team_id, "displayName": name},
        "score": str(score),
    }
    if linescores is not None:
        result["linescores"] = [{"displayValue": str(value)} for value in linescores]
    return result


def _event() -> dict[str, object]:
    return {
        "id": "1001",
        "competitions": [
            {
                "date": "2025-01-01T17:30:00Z",
                "neutralSite": False,
                "status": {"type": {"completed": True}},
                "competitors": [
                    _competitor("home", "10", "Home", 1),
                    _competitor("away", "20", "Away", 3),
                ],
            }
        ],
    }


def _summary() -> dict[str, object]:
    return {
        "header": {
            "id": "1001",
            "season": {"year": 2024, "name": "2024-25 League"},
            "competitions": [
                {
                    "date": "2025-01-01T17:30:00Z",
                    "competitors": [
                        _competitor("home", "10", "Home", 1, [1, 0]),
                        _competitor("away", "20", "Away", 3, [1, 2]),
                    ],
                }
            ],
        }
    }


def test_normalize_finished_event_uses_the_summary_season_start_year():
    league = get_top_five_league("english_premier_league")

    record = normalize_finished_event(_event(), _summary(), league)

    assert record.season == "2024-25"
    assert record.competition_id == "english_premier_league"
    assert record.kickoff_utc == datetime(2025, 1, 1, 17, 30, tzinfo=timezone.utc)
    assert (record.ht_a, record.ht_b, record.ft_a, record.ft_b) == (1, 1, 1, 3)


def test_normalize_finished_event_rejects_a_period_sum_that_disagrees_with_full_time():
    summary = _summary()
    summary["header"]["competitions"][0]["competitors"][1]["linescores"] = [  # type: ignore[index]
        {"displayValue": "1"},
        {"displayValue": "1"},
    ]

    with pytest.raises(ESPNLeagueImportError, match="do not add up"):
        normalize_finished_event(_event(), summary, get_top_five_league("italian_serie_a"))


def test_get_top_five_league_rejects_a_profile_outside_the_defined_boundary():
    with pytest.raises(ESPNLeagueImportError, match="Unsupported"):
        get_top_five_league("brazil_serie_a")
