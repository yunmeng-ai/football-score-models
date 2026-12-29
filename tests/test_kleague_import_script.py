from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMPORTER_PATH = ROOT / "scripts" / "import_kleague_1_official.py"


def _load_importer_module():
    spec = importlib.util.spec_from_file_location("kleague_import_script", IMPORTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payload() -> dict[str, object]:
    return {
        "resultCode": "200",
        "data": {
            "gameStatus": "FE",
            "homeGoal": 1,
            "awayGoal": 2,
            "firstHalf": [
                {"eventName": "득점", "homeOrAway": "HOME"},
                {"eventName": "자책골", "homeOrAway": "HOME"},
            ],
            "secondHalf": [{"eventName": "득점", "homeOrAway": "AWAY"}],
            "EfirstHalf": [],
            "EsecondHalf": [],
        },
    }


def test_importer_reuses_and_revalidates_existing_official_event_payload(tmp_path, monkeypatch):
    importer = _load_importer_module()
    raw_events = tmp_path / "match_info"
    raw_events.mkdir()
    (raw_events / "2025_001.json").write_text(
        json.dumps(_payload(), ensure_ascii=False), encoding="utf-8"
    )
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

    monkeypatch.setattr(
        importer,
        "_download_match_info",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("network request was not expected")),
    )

    imported = importer._fetch_all(
        [schedule_row],
        workers=1,
        timeout_seconds=1.0,
        retries=0,
        raw_events_dir=raw_events,
    )

    assert imported[0]["raw_event_cached"] is True
    assert imported[0]["record"].ft_a == 1
    assert imported[0]["record"].ft_b == 2
