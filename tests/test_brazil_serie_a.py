from datetime import datetime, timezone

import pytest

from wc90.brazil_serie_a import BrazilSerieAImportError, normalize_finished_event


def _competitor(
    side: str,
    team_id: str,
    name: str,
    score: int,
    linescores: list[int] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "homeAway": side,
        "team": {"id": team_id, "displayName": name},
        "score": str(score),
    }
    if linescores is not None:
        payload["linescores"] = [{"displayValue": str(value)} for value in linescores]
    return payload


def _event() -> dict[str, object]:
    return {
        "id": "9001",
        "date": "2025-05-18T19:00:00Z",
        "competitions": [
            {
                "date": "2025-05-18T19:00:00Z",
                "neutralSite": False,
                "status": {"type": {"completed": True}},
                "competitors": [
                    _competitor("home", "121", "Palmeiras", 2),
                    _competitor("away", "122", "Flamengo", 1),
                ],
            }
        ],
    }


def _summary() -> dict[str, object]:
    return {
        "header": {
            "id": "9001",
            "competitions": [
                {
                    "date": "2025-05-18T19:00:00Z",
                    "competitors": [
                        _competitor("home", "121", "Palmeiras", 2, [1, 1]),
                        _competitor("away", "122", "Flamengo", 1, [0, 1]),
                    ],
                }
            ],
        }
    }


def test_normalize_finished_event_builds_an_isolated_validated_ft90_record():
    record = normalize_finished_event(_event(), _summary(), "2025")

    assert record.date.isoformat() == "2025-05-18"
    assert record.kickoff_utc == datetime(2025, 5, 18, 19, 0, tzinfo=timezone.utc)
    assert (record.ht_a, record.ht_b, record.ft_a, record.ft_b) == (1, 0, 2, 1)
    assert record.competition_id == "brazil_serie_a"
    assert record.season == "2025-26"
    assert (record.team_a_id, record.team_b_id) == ("espn-121", "espn-122")


def test_normalize_finished_event_rejects_period_scores_that_do_not_add_to_full_time():
    summary = _summary()
    summary["header"]["competitions"][0]["competitors"][0]["linescores"] = [  # type: ignore[index]
        {"displayValue": "1"},
        {"displayValue": "0"},
    ]

    with pytest.raises(BrazilSerieAImportError, match="do not add up"):
        normalize_finished_event(_event(), summary, "2025")


def test_normalize_finished_event_rejects_summary_without_two_regular_periods():
    summary = _summary()
    summary["header"]["competitions"][0]["competitors"][1]["linescores"] = [  # type: ignore[index]
        {"displayValue": "1"}
    ]

    with pytest.raises(BrazilSerieAImportError, match="exactly two regular period scores"):
        normalize_finished_event(_event(), summary, "2025")


def test_normalize_finished_event_rejects_different_home_team_between_sources():
    summary = _summary()
    summary["header"]["competitions"][0]["competitors"][0]["team"]["id"] = "999"  # type: ignore[index]

    with pytest.raises(BrazilSerieAImportError, match="home team differs"):
        normalize_finished_event(_event(), summary, "2025")
