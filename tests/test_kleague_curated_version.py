from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = ROOT / "scripts" / "build_kleague_curated_version.py"

FIELDS = [
    "date",
    "team_a",
    "team_b",
    "neutral",
    "stage",
    "ft_a",
    "ft_b",
    "ht_a",
    "ht_b",
    "competition_id",
    "season",
    "team_a_id",
    "team_b_id",
    "kickoff_utc",
    "result_scope",
    "source_url",
    "source_payload_sha256",
]


def _load_builder_module():
    spec = importlib.util.spec_from_file_location("kleague_curated_version", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _row(*, date: str, kickoff_utc: str, home: str, away: str) -> dict[str, str]:
    return {
        "date": date,
        "team_a": home.upper(),
        "team_b": away.upper(),
        "neutral": "false",
        "stage": "regular-season-r19",
        "ft_a": "2",
        "ft_b": "1",
        "ht_a": "1",
        "ht_b": "0",
        "competition_id": "k_league_1",
        "season": "2026-27",
        "team_a_id": home,
        "team_b_id": away,
        "kickoff_utc": kickoff_utc,
        "result_scope": "ft90",
        "source_url": "https://www.kleague.com/api/ddf/match/matchInfo.do",
        "source_payload_sha256": "a" * 64,
    }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_build_version_writes_auditable_append_only_k1_dataset(tmp_path):
    builder = _load_builder_module()
    baseline = tmp_path / "baseline.csv"
    increment = tmp_path / "increment.csv"
    output = tmp_path / "version.csv"
    manifest_path = tmp_path / "version.manifest.json"
    _write_csv(
        baseline,
        [_row(date="2026-07-21", kickoff_utc="2026-07-21T10:30:00+00:00", home="seoul", away="ulsan")],
    )
    _write_csv(
        increment,
        [_row(date="2026-07-22", kickoff_utc="2026-07-22T10:30:00+00:00", home="bucheon", away="anyang")],
    )
    baseline_before = baseline.read_bytes()

    manifest = builder.build_version(
        baseline_path=baseline,
        increment_path=increment,
        output_path=output,
        manifest_path=manifest_path,
    )

    assert baseline.read_bytes() == baseline_before
    with output.open("r", encoding="utf-8-sig", newline="") as handle:
        assert list(csv.DictReader(handle)) == [
            _row(date="2026-07-21", kickoff_utc="2026-07-21T10:30:00+00:00", home="seoul", away="ulsan"),
            _row(date="2026-07-22", kickoff_utc="2026-07-22T10:30:00+00:00", home="bucheon", away="anyang"),
        ]
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved_manifest == manifest
    assert manifest["record_type"] == "k_league_1_curated_data_version"
    assert manifest["inputs"]["baseline"]["sha256"] == hashlib.sha256(baseline_before).hexdigest()
    assert manifest["output"]["match_count"] == 2
    assert manifest["version"]["maximum_kickoff_utc"] == "2026-07-22T10:30:00+00:00"


def test_build_version_rejects_an_increment_that_duplicates_the_baseline_fixture(tmp_path):
    builder = _load_builder_module()
    baseline = tmp_path / "baseline.csv"
    increment = tmp_path / "increment.csv"
    _write_csv(
        baseline,
        [_row(date="2026-07-21", kickoff_utc="2026-07-21T10:30:00+00:00", home="seoul", away="ulsan")],
    )
    _write_csv(
        increment,
        [_row(date="2026-07-21", kickoff_utc="2026-07-21T10:30:00+00:00", home="seoul", away="ulsan")],
    )

    with pytest.raises(ValueError, match="duplicate fixture"):
        builder.build_version(
            baseline_path=baseline,
            increment_path=increment,
            output_path=tmp_path / "version.csv",
            manifest_path=tmp_path / "version.manifest.json",
        )


def test_build_version_rejects_an_increment_before_the_baseline_cutoff(tmp_path):
    builder = _load_builder_module()
    baseline = tmp_path / "baseline.csv"
    increment = tmp_path / "increment.csv"
    _write_csv(
        baseline,
        [_row(date="2026-07-22", kickoff_utc="2026-07-22T10:30:00+00:00", home="seoul", away="ulsan")],
    )
    _write_csv(
        increment,
        [_row(date="2026-07-21", kickoff_utc="2026-07-21T10:30:00+00:00", home="bucheon", away="anyang")],
    )

    with pytest.raises(ValueError, match="must not precede"):
        builder.build_version(
            baseline_path=baseline,
            increment_path=increment,
            output_path=tmp_path / "version.csv",
            manifest_path=tmp_path / "version.manifest.json",
        )


def test_build_version_refuses_to_replace_an_existing_output(tmp_path):
    builder = _load_builder_module()
    baseline = tmp_path / "baseline.csv"
    increment = tmp_path / "increment.csv"
    output = tmp_path / "version.csv"
    _write_csv(
        baseline,
        [_row(date="2026-07-21", kickoff_utc="2026-07-21T10:30:00+00:00", home="seoul", away="ulsan")],
    )
    _write_csv(
        increment,
        [_row(date="2026-07-22", kickoff_utc="2026-07-22T10:30:00+00:00", home="bucheon", away="anyang")],
    )
    output.write_text("do not replace\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        builder.build_version(
            baseline_path=baseline,
            increment_path=increment,
            output_path=output,
            manifest_path=tmp_path / "version.manifest.json",
        )
