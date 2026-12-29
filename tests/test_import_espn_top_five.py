from __future__ import annotations

import importlib.util
from http.client import IncompleteRead
import json
from pathlib import Path
from uuid import uuid4

from wc90.espn_league import get_top_five_league


ROOT = Path(__file__).resolve().parents[1]
IMPORTER_PATH = ROOT / "scripts" / "import_espn_top_five.py"
TEST_OUTPUT_DIR = ROOT / ".tmp" / "test_outputs"


def _load_importer_module():
    spec = importlib.util.spec_from_file_location("top_five_import_script", IMPORTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _event() -> dict[str, object]:
    return {
        "id": "1001",
        "competitions": [
            {
                "date": "2025-01-01T17:30:00Z",
                "status": {"type": {"completed": True}},
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {"id": "10", "displayName": "Home"},
                        "score": "1",
                    },
                    {
                        "homeAway": "away",
                        "team": {"id": "20", "displayName": "Away"},
                        "score": "3",
                    },
                ],
            }
        ],
    }


def _summary() -> dict[str, object]:
    return {
        "header": {
            "id": "1001",
            "season": {"year": 2024},
            "competitions": [
                {
                    "date": "2025-01-01T17:30:00Z",
                    "competitors": [
                        {
                            "homeAway": "home",
                            "team": {"id": "10", "displayName": "Home"},
                            "score": "1",
                            "linescores": [{"displayValue": "1"}, {"displayValue": "0"}],
                        },
                        {
                            "homeAway": "away",
                            "team": {"id": "20", "displayName": "Away"},
                            "score": "3",
                            "linescores": [{"displayValue": "1"}, {"displayValue": "2"}],
                        },
                    ],
                }
            ],
        }
    }


def test_importer_reuses_and_revalidates_cached_summary_without_network(monkeypatch):
    importer = _load_importer_module()
    raw_dir = TEST_OUTPUT_DIR / f"top-five-import-{uuid4().hex}" / "espn"
    raw_dir.mkdir(parents=True)
    (raw_dir / "summary_1001.json").write_text(
        json.dumps(_summary(), ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr(
        importer,
        "_download_bytes",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network request was not expected")),
    )

    imported, rejected = importer._fetch_all_summaries(
        league=get_top_five_league("english_premier_league"),
        events=[(2025, _event())],
        raw_dir=raw_dir,
        workers=1,
        offline=True,
        allow_rejected_events=False,
        timeout_seconds=1.0,
        retries=0,
    )

    assert rejected == []
    assert imported[0]["raw_cached"] is True
    assert imported[0]["record"].season == "2024-25"
    assert imported[0]["record"].ft_b == 3


def test_importer_retries_a_truncated_http_response(monkeypatch):
    importer = _load_importer_module()
    attempts = {"count": 0}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return None

        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise IncompleteRead(b"partial", 20)
        return Response()

    monkeypatch.setattr(importer, "urlopen", fake_urlopen)
    monkeypatch.setattr(importer.time, "sleep", lambda value: None)

    assert importer._download_bytes("https://example.test/payload", timeout_seconds=1.0, retries=1) == b'{"ok": true}'
    assert attempts["count"] == 2


def test_importer_records_an_explicit_rejection_when_opted_in(monkeypatch):
    importer = _load_importer_module()
    raw_dir = TEST_OUTPUT_DIR / f"top-five-rejection-{uuid4().hex}" / "espn"
    raw_dir.mkdir(parents=True)
    rejected_summary = _summary()
    rejected_summary["header"]["competitions"][0]["competitors"][0]["linescores"] = [  # type: ignore[index]
        {"displayValue": "0"},
        {"displayValue": "0"},
    ]
    (raw_dir / "summary_1001.json").write_text(
        json.dumps(rejected_summary, ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr(
        importer,
        "_download_bytes",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network request was not expected")),
    )

    imported, rejected = importer._fetch_all_summaries(
        league=get_top_five_league("english_premier_league"),
        events=[(2025, _event())],
        raw_dir=raw_dir,
        workers=1,
        offline=True,
        allow_rejected_events=True,
        timeout_seconds=1.0,
        retries=0,
    )

    assert imported == []
    assert rejected[0]["event_id"] == "1001"
    assert "do not add up" in rejected[0]["reason"]
    assert rejected[0]["sha256"]
