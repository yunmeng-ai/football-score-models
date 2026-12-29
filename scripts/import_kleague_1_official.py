from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from wc90.kleague import KLeagueImportError, record_to_csv_row, to_match_record


MATCH_INFO_ENDPOINT = "https://www.kleague.com/api/ddf/match/matchInfo.do"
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import validated K League 1 ft90 and half-time scores from official sources."
    )
    parser.add_argument("--schedule", required=True, help="Official schedule manifest JSON")
    parser.add_argument("--output", required=True, help="Curated match CSV output path")
    parser.add_argument("--raw-events-dir", required=True, help="Raw official event JSON directory")
    parser.add_argument("--manifest", required=True, help="Import audit manifest output path")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4.")
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be greater than zero.")
    if args.retries < 0:
        parser.error("--retries cannot be negative.")

    schedule_path = Path(args.schedule)
    schedule = _load_schedule(schedule_path)
    imported = _fetch_all(
        schedule["matches"],
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        raw_events_dir=Path(args.raw_events_dir),
    )
    _write_import(
        imported=imported,
        schedule_path=schedule_path,
        output_path=Path(args.output),
        raw_events_dir=Path(args.raw_events_dir),
        manifest_path=Path(args.manifest),
    )
    print(f"Imported {len(imported)} K League 1 matches to {Path(args.output)}")
    return 0


def _load_schedule(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise KLeagueImportError("K League schedule manifest must be a JSON object.")
    if payload.get("competition_id") != "k_league_1":
        raise KLeagueImportError("K League schedule manifest has the wrong competition_id.")
    if payload.get("result_scope") != "ft90":
        raise KLeagueImportError("K League schedule manifest must use result_scope=ft90.")
    matches = payload.get("matches")
    if not isinstance(matches, list) or not matches:
        raise KLeagueImportError("K League schedule manifest requires non-empty matches.")
    if any(not isinstance(match, dict) for match in matches):
        raise KLeagueImportError("K League schedule entries must be JSON objects.")
    ordered = sorted(
        matches,
        key=lambda item: (
            str(item.get("date_kst", "")),
            str(item.get("time_kst", "")),
            int(item.get("year", 0)),
            int(item.get("match_id", 0)),
        ),
    )
    keys = {(entry.get("year"), entry.get("match_id")) for entry in ordered}
    if len(keys) != len(ordered):
        raise KLeagueImportError("K League schedule manifest has duplicate year and match_id pairs.")
    return {**payload, "matches": ordered}


def _fetch_all(
    schedule_matches: list[dict[str, Any]],
    *,
    workers: int,
    timeout_seconds: float,
    retries: int,
    raw_events_dir: Path,
) -> list[dict[str, Any]]:
    raw_events_dir.mkdir(parents=True, exist_ok=True)
    imported: list[dict[str, Any] | None] = [None] * len(schedule_matches)
    failures: list[str] = []
    missing: list[tuple[int, dict[str, Any]]] = []
    for index, schedule_row in enumerate(schedule_matches):
        event_path = _raw_event_path(raw_events_dir, schedule_row)
        if not event_path.exists():
            missing.append((index, schedule_row))
            continue
        try:
            payload = json.loads(event_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise KLeagueImportError("Raw event payload must be a JSON object.")
            record = to_match_record(schedule_row, payload)
            imported[index] = {
                "index": index,
                "schedule": dict(schedule_row),
                "payload": payload,
                "record": record,
                "raw_event_cached": True,
            }
        except (OSError, json.JSONDecodeError, KLeagueImportError) as exc:
            failures.append(
                f"{schedule_row.get('year')}/{schedule_row.get('match_id')} "
                f"{schedule_row.get('home')} vs {schedule_row.get('away')}: "
                f"cached event validation failed: {exc}"
            )
    if failures:
        detail = "\n".join(failures[:10])
        raise KLeagueImportError(
            f"K League import aborted; {len(failures)} cached official records failed validation.\n{detail}"
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _fetch_one,
                index,
                schedule_row,
                timeout_seconds=timeout_seconds,
                retries=retries,
            ): index
            for index, schedule_row in missing
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                imported[index] = future.result()
            except Exception as exc:  # noqa: BLE001 - retain every row-level failure.
                row = schedule_matches[index]
                failures.append(
                    f"{row.get('year')}/{row.get('match_id')} "
                    f"{row.get('home')} vs {row.get('away')}: {exc}"
                )
    if failures:
        detail = "\n".join(failures[:10])
        raise KLeagueImportError(
            f"K League import aborted; {len(failures)} official records failed validation.\n{detail}"
        )
    return [item for item in imported if item is not None]


def _fetch_one(
    index: int,
    schedule_row: Mapping[str, Any],
    *,
    timeout_seconds: float,
    retries: int,
) -> dict[str, Any]:
    payload = _download_match_info(
        year=_required_int(schedule_row, "year"),
        match_id=_required_int(schedule_row, "match_id"),
        timeout_seconds=timeout_seconds,
        retries=retries,
    )
    record = to_match_record(schedule_row, payload)
    return {
        "index": index,
        "schedule": dict(schedule_row),
        "payload": payload,
        "record": record,
        "raw_event_cached": False,
    }


def _download_match_info(
    *, year: int, match_id: int, timeout_seconds: float, retries: int
) -> dict[str, Any]:
    encoded = urlencode({"year": year, "meetSeq": 1, "gameId": match_id}).encode("utf-8")
    request = Request(
        MATCH_INFO_ENDPOINT,
        data=encoded,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "User-Agent": "wc90-research-importer/1.0",
        },
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - fixed official URL.
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise KLeagueImportError("K League match API returned a non-object JSON payload.")
            return payload
        except (URLError, TimeoutError, json.JSONDecodeError, KLeagueImportError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    assert last_error is not None
    raise KLeagueImportError(
        f"Unable to retrieve official match detail for {year}/{match_id}: {last_error}"
    )


def _write_import(
    *,
    imported: list[dict[str, Any]],
    schedule_path: Path,
    output_path: Path,
    raw_events_dir: Path,
    manifest_path: Path,
) -> None:
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing K League curated output or manifest.")
    rows: list[dict[str, str]] = []
    event_hashes: list[dict[str, Any]] = []
    for item in imported:
        schedule_row = item["schedule"]
        payload = item["payload"]
        record = item["record"]
        event_path = _raw_event_path(raw_events_dir, schedule_row)
        if item["raw_event_cached"]:
            payload_hash = _sha256_file(event_path)
        else:
            if event_path.exists():
                raise FileExistsError(f"Refusing to replace raw K League event payload: {event_path}")
            event_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            _write_text_new(event_path, event_text)
            payload_hash = _sha256_text(event_text)
        row = record_to_csv_row(record)
        row["source_url"] = MATCH_INFO_ENDPOINT
        row["source_payload_sha256"] = payload_hash
        rows.append(row)
        event_hashes.append(
            {
                "year": schedule_row["year"],
                "match_id": schedule_row["match_id"],
                "path": str(event_path),
                "sha256": payload_hash,
            }
        )

    _write_csv_new(output_path, rows)
    manifest = {
        "schema_version": 1,
        "competition_id": "k_league_1",
        "result_scope": "ft90",
        "source": {
            "schedule_path": str(schedule_path.resolve()),
            "schedule_sha256": _sha256_file(schedule_path),
            "match_info_endpoint": MATCH_INFO_ENDPOINT,
        },
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "match_count": len(rows),
        "output_path": str(output_path.resolve()),
        "output_sha256": _sha256_file(output_path),
        "event_payloads": event_hashes,
        "validation": {
            "timeline_scores_match_official_match_detail": True,
            "match_detail_scores_match_official_schedule": True,
            "extra_time_events_rejected": True,
        },
    }
    _write_text_new(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def _write_csv_new(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise KLeagueImportError("Cannot write an empty K League curated CSV.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", delete=False, dir=path.parent
    ) as temporary:
        writer = csv.DictWriter(temporary, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _write_text_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _required_int(row: Mapping[str, Any], field_name: str) -> int:
    try:
        return int(row[field_name])
    except (KeyError, TypeError, ValueError) as exc:
        raise KLeagueImportError(f"Schedule row requires integer field {field_name!r}.") from exc


def _raw_event_path(raw_events_dir: Path, schedule_row: Mapping[str, Any]) -> Path:
    return raw_events_dir / (
        f"{_required_int(schedule_row, 'year')}_{_required_int(schedule_row, 'match_id'):03d}.json"
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
