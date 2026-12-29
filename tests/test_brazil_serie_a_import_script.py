from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
IMPORTER_PATH = ROOT / "scripts" / "import_brazil_serie_a_espn.py"
TEST_OUTPUT_DIR = ROOT / ".tmp" / "test_outputs"


def _load_importer_module():
    spec = importlib.util.spec_from_file_location("brazil_serie_a_import_script", IMPORTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _event() -> dict[str, object]:
    return {
        "id": "9001",
        "date": "2025-05-18T19:00:00Z",
        "competitions": [
            {
                "date": "2025-05-18T19:00:00Z",
                "status": {"type": {"completed": True}},
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {"id": "121", "displayName": "Palmeiras"},
                        "score": "2",
                    },
                    {
                        "homeAway": "away",
                        "team": {"id": "122", "displayName": "Flamengo"},
                        "score": "1",
                    },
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
                        {
                            "homeAway": "home",
                            "team": {"id": "121", "displayName": "Palmeiras"},
                            "score": "2",
                            "linescores": [{"displayValue": "1"}, {"displayValue": "1"}],
                        },
                        {
                            "homeAway": "away",
                            "team": {"id": "122", "displayName": "Flamengo"},
                            "score": "1",
                            "linescores": [{"displayValue": "0"}, {"displayValue": "1"}],
                        },
                    ],
                }
            ],
        }
    }


def test_importer_reuses_and_revalidates_cached_summary_without_network(monkeypatch):
    importer = _load_importer_module()
    raw_dir = TEST_OUTPUT_DIR / f"brazil-serie-a-import-{uuid4().hex}" / "espn"
    raw_dir.mkdir(parents=True)
    (raw_dir / "summary_9001.json").write_text(
        json.dumps(_summary(), ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr(
        importer,
        "_download_bytes",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network request was not expected")),
    )

    imported = importer._fetch_all_summaries(
        events=[(2025, _event())],
        raw_dir=raw_dir,
        workers=1,
        offline=True,
        timeout_seconds=1.0,
        retries=0,
    )

    assert imported[0]["raw_cached"] is True
    assert imported[0]["record"].team_a == "Palmeiras"
    assert imported[0]["record"].ft_b == 1


def test_refresh_capture_ignores_legacy_cache_and_keeps_it_immutable(monkeypatch):
    importer = _load_importer_module()
    root = TEST_OUTPUT_DIR / f"brazil-serie-a-refresh-{uuid4().hex}"
    raw_dir = root / "espn"
    raw_dir.mkdir(parents=True)
    legacy_scoreboard = raw_dir / "scoreboard_2025.json"
    legacy_scoreboard.write_text('{"events": []}', encoding="utf-8")
    legacy_bytes = legacy_scoreboard.read_bytes()
    output = root / "curated" / "matches.csv"

    scoreboard = {"events": [_event()]}

    def download(url: str, **_kwargs) -> bytes:
        if "scoreboard" in url:
            return json.dumps(scoreboard).encode("utf-8")
        if "summary" in url:
            return json.dumps(_summary()).encode("utf-8")
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(importer, "_download_bytes", download)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "import_brazil_serie_a_espn.py",
            "--years",
            "2025",
            "--raw-dir",
            str(raw_dir),
            "--output",
            str(output),
            "--capture-id",
            "refresh-20250723",
            "--workers",
            "1",
            "--retries",
            "0",
        ],
    )

    assert importer.main() == 0

    capture_dir = raw_dir / "captures" / "refresh-20250723"
    manifest = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert legacy_scoreboard.read_bytes() == legacy_bytes
    assert (capture_dir / "scoreboard_2025.json").exists()
    assert (capture_dir / "summary_9001.json").exists()
    assert manifest["capture"]["capture_id"] == "refresh-20250723"
    assert manifest["capture"]["mode"] == "online_refresh"
    assert manifest["sources"]["scoreboards"][0]["path"] == str(
        (capture_dir / "scoreboard_2025.json").resolve()
    )


def test_download_bytes_uses_explicit_proxy_instead_of_process_environment(monkeypatch):
    importer = _load_importer_module()
    calls: dict[str, object] = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return None

        def read(self) -> bytes:
            return b'{"events": []}'

    class Opener:
        def open(self, request, timeout):
            calls["url"] = request.full_url
            calls["timeout"] = timeout
            return Response()

    monkeypatch.setattr(importer, "build_opener", lambda handler: Opener())
    monkeypatch.setattr(
        importer,
        "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("direct request was not expected")),
    )

    payload = importer._download_bytes(
        "https://site.api.espn.com/example",
        timeout_seconds=3.0,
        retries=0,
        proxy_url="http://127.0.0.1:7897",
    )

    assert payload == b'{"events": []}'
    assert calls == {"url": "https://site.api.espn.com/example", "timeout": 3.0}


def test_refresh_reuses_a_valid_prior_immutable_summary_before_downloading(monkeypatch):
    importer = _load_importer_module()
    root = TEST_OUTPUT_DIR / f"brazil-serie-a-prior-summary-{uuid4().hex}"
    raw_root = root / "espn"
    prior_summary = raw_root / "captures" / "prior-capture" / "summary_9001.json"
    prior_summary.parent.mkdir(parents=True)
    prior_summary.write_text(json.dumps(_summary()), encoding="utf-8")
    output = root / "curated" / "matches.csv"
    calls: list[str] = []

    def download(url: str, **_kwargs) -> bytes:
        calls.append(url)
        if "scoreboard" in url:
            return json.dumps({"events": [_event()]}).encode("utf-8")
        raise AssertionError("A valid prior immutable event summary should be reused, not downloaded.")

    monkeypatch.setattr(importer, "_download_bytes", download)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "import_brazil_serie_a_espn.py",
            "--years",
            "2025",
            "--raw-dir",
            str(raw_root),
            "--output",
            str(output),
            "--capture-id",
            "refresh-with-prior-summary",
            "--workers",
            "1",
            "--retries",
            "0",
        ],
    )

    assert importer.main() == 0

    capture_dir = raw_root / "captures" / "refresh-with-prior-summary"
    manifest = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert len(calls) == 1
    assert not (capture_dir / "summary_9001.json").exists()
    assert manifest["sources"]["event_summaries"][0]["path"] == str(prior_summary.resolve())
