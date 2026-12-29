from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
IMPORTER_PATH = ROOT / "scripts" / "import_espn_league_results.py"


def _load_importer_module():
    spec = importlib.util.spec_from_file_location("espn_league_import_script", IMPORTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _event() -> dict[str, object]:
    return {
        "id": "402000001",
        "date": "2025-08-16T14:00:00Z",
        "competitions": [
            {
                "date": "2025-08-16T14:00:00Z",
                "status": {"type": {"completed": True}},
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {"id": "364", "displayName": "Chelsea"},
                        "score": "2",
                    },
                    {
                        "homeAway": "away",
                        "team": {"id": "382", "displayName": "Manchester City"},
                        "score": "1",
                    },
                ],
            }
        ],
    }


def _summary() -> dict[str, object]:
    return {
        "header": {
            "id": "402000001",
            "competitions": [
                {
                    "date": "2025-08-16T14:00:00Z",
                    "competitors": [
                        {
                            "homeAway": "home",
                            "team": {"id": "364", "displayName": "Chelsea"},
                            "score": "2",
                            "linescores": [{"displayValue": "1"}, {"displayValue": "1"}],
                        },
                        {
                            "homeAway": "away",
                            "team": {"id": "382", "displayName": "Manchester City"},
                            "score": "1",
                            "linescores": [{"displayValue": "1"}, {"displayValue": "0"}],
                        },
                    ],
                }
            ],
        }
    }


def test_offline_english_premier_league_import_keeps_source_and_season_isolation(tmp_path):
    importer = _load_importer_module()
    raw_root = tmp_path / "raw"
    capture = raw_root / "captures" / "epl-replay"
    capture.mkdir(parents=True)
    (capture / "scoreboard_2025.json").write_text(
        json.dumps({"events": [_event()]}), encoding="utf-8"
    )
    (capture / "summary_402000001.json").write_text(json.dumps(_summary()), encoding="utf-8")
    output = tmp_path / "curated" / "epl.csv"

    result = importer.import_espn_league_results(
        profile_id="english_premier_league",
        years=[2025],
        raw_dir=raw_root,
        capture_id="epl-replay",
        output=output,
        manifest=None,
        workers=1,
        timeout_seconds=1.0,
        retries=0,
        offline=True,
    )

    row = output.read_text(encoding="utf-8-sig").splitlines()[1].split(",")
    manifest = json.loads(output.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert result["match_count"] == 1
    assert row[9:14] == [
        "english_premier_league",
        "2025-26",
        "espn-364",
        "espn-382",
        "2025-08-16T14:00:00+00:00",
    ]
    assert manifest["competition_id"] == "english_premier_league"
    assert manifest["sources"]["league_code"] == "eng.1"
    assert manifest["validation"]["scoreboard_and_summary_full_time_scores_match"] is True
