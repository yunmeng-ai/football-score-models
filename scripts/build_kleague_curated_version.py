from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Any

from wc90.competition_profiles import load_competition_profile
from wc90.io import read_matches
from wc90.schemas import TeamMatchRecord
from wc90.validation import validate_matches_for_profile


PROFILE_ID = "k_league_1"
OFFICIAL_MATCH_INFO_URL = "https://www.kleague.com/api/ddf/match/matchInfo.do"
CSV_FIELDS = [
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
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CuratedDataset:
    path: Path
    rows: list[dict[str, str]]
    matches: list[TeamMatchRecord]

    @property
    def maximum_kickoff_utc(self) -> str:
        return max(_require_kickoff(match) for match in self.matches).isoformat()

    @property
    def minimum_kickoff_utc(self) -> str:
        return min(_require_kickoff(match) for match in self.matches).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build an immutable K League 1 curated dataset version from an official increment."
    )
    parser.add_argument("--baseline", required=True, help="Frozen K League 1 curated baseline CSV")
    parser.add_argument("--increment", required=True, help="Validated official K League 1 increment CSV")
    parser.add_argument("--output", required=True, help="New curated dataset CSV path")
    parser.add_argument("--manifest", required=True, help="New immutable audit manifest path")
    args = parser.parse_args()

    manifest = build_version(
        baseline_path=Path(args.baseline),
        increment_path=Path(args.increment),
        output_path=Path(args.output),
        manifest_path=Path(args.manifest),
    )
    print(
        f"Built K League 1 curated version with {manifest['output']['match_count']} matches: "
        f"{Path(args.output)}"
    )
    return 0


def build_version(
    *,
    baseline_path: Path,
    increment_path: Path,
    output_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing K League curated version or manifest.")

    baseline = _read_and_validate_dataset(baseline_path, label="baseline")
    increment = _read_and_validate_dataset(increment_path, label="increment")
    _validate_append_only(baseline, increment)

    combined_rows = [*baseline.rows, *increment.rows]
    combined_matches = [*baseline.matches, *increment.matches]
    _ensure_chronological(combined_matches, label="combined dataset")
    validate_matches_for_profile(combined_matches, load_competition_profile(PROFILE_ID))

    _write_csv_new(output_path, combined_rows)
    manifest = _build_manifest(
        baseline=baseline,
        increment=increment,
        output_path=output_path,
        combined_matches=combined_matches,
    )
    _write_text_new(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def _read_and_validate_dataset(path: Path, *, label: str) -> CuratedDataset:
    rows = _read_csv_rows(path, label=label)
    try:
        matches = read_matches(path)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} cannot be parsed as a K League curated CSV: {exc}") from exc

    if len(matches) != len(rows):
        raise ValueError(f"{label} has an inconsistent number of parsed rows.")
    validate_matches_for_profile(matches, load_competition_profile(PROFILE_ID))
    _validate_official_provenance(rows, label=label)
    _ensure_chronological(matches, label=label)
    return CuratedDataset(path=path, rows=rows, matches=matches)


def _read_csv_rows(path: Path, *, label: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} CSV does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(
                f"{label} CSV fields must exactly match the K League curated data contract."
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"{label} CSV must contain at least one match.")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{label} CSV contains malformed rows.")
    return rows


def _validate_official_provenance(rows: list[dict[str, str]], *, label: str) -> None:
    for row_number, row in enumerate(rows, start=2):
        if row["source_url"] != OFFICIAL_MATCH_INFO_URL:
            raise ValueError(
                f"{label} row {row_number} must cite the K League official match-detail endpoint."
            )
        if not SHA256_PATTERN.fullmatch(row["source_payload_sha256"]):
            raise ValueError(f"{label} row {row_number} requires a valid official payload SHA-256.")


def _ensure_chronological(matches: list[TeamMatchRecord], *, label: str) -> None:
    kickoffs = [_require_kickoff(match) for match in matches]
    if kickoffs != sorted(kickoffs):
        raise ValueError(f"{label} must be sorted by kickoff_utc.")


def _validate_append_only(baseline: CuratedDataset, increment: CuratedDataset) -> None:
    baseline_keys = {_fixture_key(match) for match in baseline.matches}
    increment_keys = {_fixture_key(match) for match in increment.matches}
    duplicate_keys = baseline_keys & increment_keys
    if duplicate_keys:
        raise ValueError(f"increment contains duplicate fixture(s) already present in baseline: {list(duplicate_keys)[:3]}")

    baseline_cutoff = max(_require_kickoff(match) for match in baseline.matches)
    increment_start = min(_require_kickoff(match) for match in increment.matches)
    if increment_start < baseline_cutoff:
        raise ValueError(
            "increment kickoff_utc must not precede the baseline cutoff "
            f"({baseline_cutoff.isoformat()})."
        )


def _fixture_key(match: TeamMatchRecord) -> tuple[str, frozenset[str]]:
    return (
        _require_kickoff(match).isoformat(),
        frozenset({match.team_a_id.casefold(), match.team_b_id.casefold()}),
    )


def _require_kickoff(match: TeamMatchRecord) -> datetime:
    if match.kickoff_utc is None:
        raise ValueError("K League curated record is missing kickoff_utc.")
    return match.kickoff_utc


def _build_manifest(
    *,
    baseline: CuratedDataset,
    increment: CuratedDataset,
    output_path: Path,
    combined_matches: list[TeamMatchRecord],
) -> dict[str, Any]:
    maximum_kickoff_utc = max(_require_kickoff(match) for match in combined_matches).isoformat()
    return {
        "schema_version": 1,
        "record_type": "k_league_1_curated_data_version",
        "competition_id": PROFILE_ID,
        "result_scope": "ft90",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": {
            "match_count": len(combined_matches),
            "maximum_kickoff_utc": maximum_kickoff_utc,
        },
        "inputs": {
            "baseline": _dataset_manifest_entry(baseline),
            "official_increment": _dataset_manifest_entry(increment),
        },
        "output": {
            "path": str(output_path.resolve()),
            "sha256": _sha256_file(output_path),
            "match_count": len(combined_matches),
            "maximum_kickoff_utc": maximum_kickoff_utc,
        },
        "validation": {
            "profile": PROFILE_ID,
            "official_match_detail_provenance_required": True,
            "duplicate_fixtures_rejected": True,
            "chronological_append_only": True,
            "existing_outputs_refused": True,
        },
    }


def _dataset_manifest_entry(dataset: CuratedDataset) -> dict[str, Any]:
    return {
        "path": str(dataset.path.resolve()),
        "sha256": _sha256_file(dataset.path),
        "match_count": len(dataset.matches),
        "minimum_kickoff_utc": dataset.minimum_kickoff_utc,
        "maximum_kickoff_utc": dataset.maximum_kickoff_utc,
    }


def _write_csv_new(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", delete=False, dir=path.parent
    ) as temporary:
        writer = csv.DictWriter(temporary, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(temporary.name)
    try:
        if path.exists():
            raise FileExistsError(f"Refusing to replace an existing K League curated version: {path}")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _write_text_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
