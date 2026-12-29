from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from wc90.competition_profiles import load_competition_profile
from wc90.io import read_matches
from wc90.sofascore import normalize_qualifying_events
from wc90.validation import validate_matches_for_profile


API_ROOT = "https://www.sofascore.com/api/v1"
DEFAULT_SEASONS = ("21/22", "22/23", "23/24", "24/25", "25/26")
FIELDNAMES = (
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
    "source_event_id",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import SofaScore UEFA Champions League qualifying events as FT90 records."
    )
    parser.add_argument("--seasons", nargs="+", default=DEFAULT_SEASONS)
    parser.add_argument(
        "--raw-dir", default="data/raw/uefa_champions_league_qualifying/sofascore"
    )
    parser.add_argument(
        "--output",
        default="data/curated/uefa_champions_league_qualifying/matches_2021-22_to_2025-26.csv",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Build the CSV from previously cached raw event pages without network access.",
    )
    args = parser.parse_args(argv)

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    season_ids = {} if args.offline else _season_ids()
    records: list[dict[str, str | int]] = []
    skipped: list[str] = []
    manifest_seasons: list[dict[str, object]] = []

    for season in args.seasons:
        if args.offline:
            events, page_payloads = _cached_season_events(raw_dir, season)
            season_id = None
        else:
            season_id = season_ids.get(season)
            if season_id is None:
                raise ValueError(f"SofaScore season not found: {season}")
            events, page_payloads = _season_events(season_id)
            for page_number, payload in enumerate(page_payloads):
                (raw_dir / f"events_{season.replace('/', '-')}_page_{page_number}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        season_records, season_skipped = normalize_qualifying_events(events, season)
        records.extend(season_records)
        skipped.extend(season_skipped)
        manifest_seasons.append(
            {
                "season": season,
                "season_id": season_id,
                "pages": len(page_payloads),
                "events_received": len(events),
                "qualifying_records": len(season_records),
                "skipped_events": len(season_skipped),
            }
        )

    unique_records = _deduplicate_records(records)
    unique_records.sort(key=lambda record: str(record["kickoff_utc"]))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(unique_records)

    profile = load_competition_profile("uefa_champions_league_qualifying")
    validate_matches_for_profile(read_matches(output_path), profile)

    manifest = {
        "source": "SofaScore public event endpoint",
        "api_root": API_ROOT,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seasons": manifest_seasons,
        "records_written": len(unique_records),
        "skipped_events": skipped,
        "output": str(output_path).replace("\\", "/"),
    }
    (raw_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _season_ids() -> dict[str, int]:
    payload = _fetch_json(f"{API_ROOT}/unique-tournament/7/seasons")
    seasons: dict[str, int] = {}
    for entry in payload.get("seasons", []):
        year = entry.get("year")
        season_id = entry.get("id")
        if isinstance(year, str) and isinstance(season_id, int):
            seasons[year] = season_id
    return seasons


def _season_events(season_id: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    page = 0
    while True:
        payload = _fetch_json(
            f"{API_ROOT}/unique-tournament/7/season/{season_id}/events/last/{page}"
        )
        payloads.append(payload)
        page_events = payload.get("events", [])
        if not isinstance(page_events, list):
            raise ValueError(f"Malformed events payload for season ID {season_id}, page {page}.")
        events.extend(event for event in page_events if isinstance(event, dict))
        if not payload.get("hasNextPage"):
            break
        page += 1
        if page > 100:
            raise ValueError(f"Too many pages returned for season ID {season_id}.")
    return events, payloads


def _cached_season_events(
    raw_dir: Path, season: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache_prefix = f"events_{season.replace('/', '-')}_page_"
    paths = sorted(
        raw_dir.glob(f"{cache_prefix}*.json"),
        key=lambda path: int(path.stem.rsplit("_", maxsplit=1)[-1]),
    )
    if not paths:
        raise ValueError(f"No cached event pages found for season {season} in {raw_dir}.")

    payloads: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
            raise ValueError(f"Malformed cached event page: {path}")
        payloads.append(payload)
        events.extend(event for event in payload["events"] if isinstance(event, dict))
    return events, payloads


def _fetch_json(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "wc90/0.1 historical-data-import"})
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object from {url}")
    return payload


def _deduplicate_records(records: list[dict[str, str | int]]) -> list[dict[str, str | int]]:
    unique: dict[str, dict[str, str | int]] = {}
    for record in records:
        source_event_id = str(record["source_event_id"])
        if source_event_id in unique:
            raise ValueError(f"Duplicate source event ID: {source_event_id}")
        unique[source_event_id] = record
    return list(unique.values())


if __name__ == "__main__":
    raise SystemExit(main())
