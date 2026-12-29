from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Mapping
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from wc90.espn_league import (
    ESPNLeague,
    ESPNLeagueImportError,
    TOP_FIVE_LEAGUES,
    get_top_five_league,
    normalize_finished_event,
    record_to_csv_row,
)
from wc90.schemas import TeamMatchRecord


ESPN_SITE_ENDPOINT = "https://site.api.espn.com/apis/site/v2/sports/soccer"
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
    "source_event_id",
    "source_url",
    "source_payload_sha256",
]
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import one validated, isolated top-five European league dataset from ESPN JSON."
    )
    parser.add_argument("--profile", required=True, choices=sorted(TOP_FIVE_LEAGUES))
    parser.add_argument("--calendar-years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    parser.add_argument(
        "--raw-dir",
        help="Raw ESPN JSON cache directory. Defaults to the selected profile's data/raw directory.",
    )
    parser.add_argument(
        "--output",
        help="New curated CSV path. Existing files are never replaced.",
    )
    parser.add_argument(
        "--manifest",
        help="New import manifest path. Defaults to the output path with .manifest.json suffix.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use raw cached JSON only; fail if a required payload is missing.",
    )
    parser.add_argument(
        "--allow-rejected-events",
        action="store_true",
        help=(
            "Explicitly exclude events whose ESPN summary cannot prove a valid ft90 score; "
            "write every exclusion and raw payload hash to the manifest."
        ),
    )
    args = parser.parse_args()

    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4.")
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be greater than zero.")
    if args.retries < 0:
        parser.error("--retries cannot be negative.")
    if not args.calendar_years:
        parser.error("--calendar-years requires at least one year.")
    if len(set(args.calendar_years)) != len(args.calendar_years):
        parser.error("--calendar-years cannot contain duplicates.")
    if any(not 1900 <= year <= 9999 for year in args.calendar_years):
        parser.error("--calendar-years must contain four-digit years.")

    league = get_top_five_league(args.profile)
    calendar_years = sorted(args.calendar_years)
    today = datetime.now(timezone.utc).date().isoformat()
    raw_dir = Path(args.raw_dir) if args.raw_dir else ROOT / "data" / "raw" / league.profile_id / "espn"
    default_output = (
        ROOT
        / "data"
        / "curated"
        / league.profile_id
        / f"matches_calendar_{calendar_years[0]}_to_{calendar_years[-1]}_{today}.csv"
    )
    output_path = Path(args.output) if args.output else default_output
    manifest_path = Path(args.manifest) if args.manifest else output_path.with_suffix(".manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing ESPN league output or manifest.")

    scoreboards = _load_scoreboards(
        league=league,
        calendar_years=calendar_years,
        raw_dir=raw_dir,
        offline=args.offline,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
    )
    events = _finished_events(scoreboards)
    imported, rejected = _fetch_all_summaries(
        league=league,
        events=events,
        raw_dir=raw_dir,
        workers=args.workers,
        offline=args.offline,
        allow_rejected_events=args.allow_rejected_events,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
    )
    _write_import(
        league=league,
        imported=imported,
        rejected=rejected,
        scoreboards=scoreboards,
        raw_dir=raw_dir,
        output_path=output_path,
        manifest_path=manifest_path,
    )
    print(
        f"Imported {len(imported)} {league.display_name} matches "
        f"with {len(rejected)} explicit rejections to {output_path}"
    )
    return 0


def _load_scoreboards(
    *,
    league: ESPNLeague,
    calendar_years: list[int],
    raw_dir: Path,
    offline: bool,
    timeout_seconds: float,
    retries: int,
) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for calendar_year in calendar_years:
        result[calendar_year] = _load_or_download_json(
            path=raw_dir / f"scoreboard_{calendar_year}.json",
            url=_scoreboard_url(league, calendar_year),
            offline=offline,
            timeout_seconds=timeout_seconds,
            retries=retries,
        )
    return result


def _finished_events(scoreboards: Mapping[int, Mapping[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    result: list[tuple[int, dict[str, Any]]] = []
    seen_event_ids: set[str] = set()
    for calendar_year in sorted(scoreboards):
        events = scoreboards[calendar_year].get("events")
        if not isinstance(events, list) or not events:
            raise ESPNLeagueImportError(f"ESPN scoreboard {calendar_year} has no event list.")
        for event in events:
            if not isinstance(event, dict):
                raise ESPNLeagueImportError(f"ESPN scoreboard {calendar_year} contains a non-object event.")
            if not _event_is_completed(event):
                continue
            event_id = _event_id(event)
            if event_id in seen_event_ids:
                raise ESPNLeagueImportError(f"ESPN scoreboards contain duplicate completed event {event_id}.")
            seen_event_ids.add(event_id)
            result.append((calendar_year, event))
    if not result:
        raise ESPNLeagueImportError("No completed league events were found.")
    return result


def _event_is_completed(event: Mapping[str, Any]) -> bool:
    competitions = event.get("competitions")
    if not isinstance(competitions, list) or len(competitions) != 1:
        raise ESPNLeagueImportError("ESPN event must contain exactly one competition.")
    competition = competitions[0]
    if not isinstance(competition, Mapping):
        raise ESPNLeagueImportError("ESPN competition must be an object.")
    status = competition.get("status")
    if not isinstance(status, Mapping):
        raise ESPNLeagueImportError("ESPN competition status must be an object.")
    status_type = status.get("type")
    if not isinstance(status_type, Mapping):
        raise ESPNLeagueImportError("ESPN competition status type must be an object.")
    return status_type.get("completed") is True


def _fetch_all_summaries(
    *,
    league: ESPNLeague,
    events: list[tuple[int, dict[str, Any]]],
    raw_dir: Path,
    workers: int,
    offline: bool,
    allow_rejected_events: bool,
    timeout_seconds: float,
    retries: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    imported: list[dict[str, Any] | None] = [None] * len(events)
    missing: list[tuple[int, int, dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    failures: list[str] = []
    for index, (calendar_year, event) in enumerate(events):
        event_id = _event_id(event)
        path = _summary_path(raw_dir, event_id)
        if not path.exists():
            missing.append((index, calendar_year, event))
            continue
        try:
            imported[index] = _normalize_import(league, calendar_year, event, _read_json(path), path, True)
        except ESPNLeagueImportError as exc:
            if allow_rejected_events:
                rejected.append(_rejected_event(calendar_year, event, path, exc))
            else:
                failures.append(f"{calendar_year}/{event_id}: cached summary validation failed: {exc}")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            failures.append(f"{calendar_year}/{event_id}: cached summary validation failed: {exc}")
    if failures:
        _raise_failures(failures)
    if offline and missing:
        ids = ", ".join(_event_id(event) for _, _, event in missing[:10])
        raise ESPNLeagueImportError(
            f"Offline import requires {len(missing)} missing ESPN summaries; first ids: {ids}."
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _download_and_normalize,
                league=league,
                calendar_year=calendar_year,
                event=event,
                raw_dir=raw_dir,
                timeout_seconds=timeout_seconds,
                retries=retries,
            ): index
            for index, calendar_year, event in missing
        }
        for future in as_completed(futures):
            index = futures[future]
            calendar_year, event = events[index]
            try:
                imported[index] = future.result()
            except ESPNLeagueImportError as exc:
                if allow_rejected_events:
                    rejected.append(
                        _rejected_event(calendar_year, event, _summary_path(raw_dir, _event_id(event)), exc)
                    )
                else:
                    failures.append(f"{calendar_year}/{_event_id(event)}: {exc}")
            except Exception as exc:  # noqa: BLE001 - retain every failed event identity.
                failures.append(f"{calendar_year}/{_event_id(event)}: {exc}")
    if failures:
        _raise_failures(failures)
    return (
        sorted(
            (item for item in imported if item is not None),
            key=lambda item: (item["record"].kickoff_utc, item["event_id"]),
        ),
        sorted(rejected, key=lambda item: (item["calendar_year"], item["event_id"])),
    )


def _download_and_normalize(
    *,
    league: ESPNLeague,
    calendar_year: int,
    event: Mapping[str, Any],
    raw_dir: Path,
    timeout_seconds: float,
    retries: int,
) -> dict[str, Any]:
    event_id = _event_id(event)
    path = _summary_path(raw_dir, event_id)
    payload_bytes = _download_bytes(
        _summary_url(league, event_id), timeout_seconds=timeout_seconds, retries=retries
    )
    payload = _parse_json_bytes(payload_bytes, f"ESPN summary {event_id}")
    _write_bytes_new(path, payload_bytes)
    return _normalize_import(league, calendar_year, event, payload, path, False)


def _normalize_import(
    league: ESPNLeague,
    calendar_year: int,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
    raw_path: Path,
    raw_cached: bool,
) -> dict[str, Any]:
    return {
        "calendar_year": calendar_year,
        "event_id": _event_id(event),
        "record": normalize_finished_event(event, payload, league),
        "raw_path": raw_path,
        "raw_cached": raw_cached,
    }


def _rejected_event(
    calendar_year: int,
    event: Mapping[str, Any],
    raw_path: Path,
    error: ESPNLeagueImportError,
) -> dict[str, Any]:
    if not raw_path.exists():
        raise ESPNLeagueImportError("Rejected ESPN event has no cached raw summary payload.")
    return {
        "calendar_year": calendar_year,
        "event_id": _event_id(event),
        "reason": str(error),
        "path": str(raw_path.resolve()),
        "sha256": _sha256_file(raw_path),
    }


def _write_import(
    *,
    league: ESPNLeague,
    imported: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    scoreboards: Mapping[int, Mapping[str, Any]],
    raw_dir: Path,
    output_path: Path,
    manifest_path: Path,
) -> None:
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing ESPN league output or manifest.")
    rows: list[dict[str, str]] = []
    summaries: list[dict[str, Any]] = []
    for item in imported:
        record = item["record"]
        raw_path = item["raw_path"]
        if not isinstance(record, TeamMatchRecord) or not isinstance(raw_path, Path) or not raw_path.exists():
            raise ESPNLeagueImportError("Internal importer error: a normalized event is incomplete.")
        event_id = item["event_id"]
        payload_sha256 = _sha256_file(raw_path)
        row = record_to_csv_row(record)
        row.update(
            {
                "source_event_id": event_id,
                "source_url": _summary_url(league, event_id),
                "source_payload_sha256": payload_sha256,
            }
        )
        rows.append(row)
        summaries.append(
            {
                "calendar_year": item["calendar_year"],
                "event_id": event_id,
                "path": str(raw_path.resolve()),
                "sha256": payload_sha256,
            }
        )
    if not rows:
        raise ESPNLeagueImportError("Cannot write an empty ESPN league curated CSV.")

    _write_csv_new(output_path, rows)
    scoreboard_sources = []
    for calendar_year in sorted(scoreboards):
        raw_path = raw_dir / f"scoreboard_{calendar_year}.json"
        if not raw_path.exists():
            raise ESPNLeagueImportError("Internal importer error: scoreboard payload was not cached.")
        raw_events = scoreboards[calendar_year].get("events")
        scoreboard_sources.append(
            {
                "calendar_year": calendar_year,
                "url": _scoreboard_url(league, calendar_year),
                "path": str(raw_path.resolve()),
                "sha256": _sha256_file(raw_path),
                "event_count": len(raw_events) if isinstance(raw_events, list) else None,
            }
        )
    manifest = {
        "schema_version": 1,
        "competition_id": league.profile_id,
        "result_scope": "ft90",
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "match_count": len(rows),
        "sources": {
            "scoreboard_endpoint": ESPN_SITE_ENDPOINT,
            "summary_endpoint": ESPN_SITE_ENDPOINT,
            "sport_slug": league.sport_slug,
            "scoreboards": scoreboard_sources,
            "event_summaries": summaries,
            "rejected_events": rejected,
        },
        "output": {
            "path": str(output_path.resolve()),
            "sha256": _sha256_file(output_path),
            "row_count": len(rows),
        },
        "validation": {
            "completed_scoreboard_events_only": True,
            "summary_season_year_is_used_for_european_season": True,
            "scoreboard_and_summary_identity_match": True,
            "scoreboard_and_summary_full_time_scores_match": True,
            "exactly_two_regular_period_scores_required": True,
            "period_scores_must_sum_to_full_time": True,
            "extra_time_and_penalty_results_not_imported": True,
            "rejected_events_explicitly_allowed": bool(rejected),
        },
        "license_notice": (
            "ESPN public endpoints are used only to create a local research dataset. "
            "Endpoint availability does not grant redistribution or commercial-use rights."
        ),
    }
    _write_text_new(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def _load_or_download_json(
    *,
    path: Path,
    url: str,
    offline: bool,
    timeout_seconds: float,
    retries: int,
) -> dict[str, Any]:
    if path.exists():
        return _read_json(path)
    if offline:
        raise ESPNLeagueImportError(f"Offline import is missing cached ESPN payload: {path}")
    payload_bytes = _download_bytes(url, timeout_seconds=timeout_seconds, retries=retries)
    payload = _parse_json_bytes(payload_bytes, url)
    _write_bytes_new(path, payload_bytes)
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    return _parse_json_bytes(path.read_bytes(), str(path))


def _parse_json_bytes(payload_bytes: bytes, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ESPNLeagueImportError(f"{label} is not valid UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise ESPNLeagueImportError(f"{label} must be a JSON object.")
    return payload


def _download_bytes(url: str, *, timeout_seconds: float, retries: int) -> bytes:
    request = Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "wc90-research-importer/1.0"},
    )
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - fixed ESPN URL.
                return response.read()
        except (URLError, TimeoutError, OSError, IncompleteRead) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    assert last_error is not None
    raise ESPNLeagueImportError(f"Unable to retrieve ESPN JSON {url}: {last_error}")


def _scoreboard_url(league: ESPNLeague, calendar_year: int) -> str:
    query = urlencode({"dates": str(calendar_year), "limit": "1000"})
    return f"{ESPN_SITE_ENDPOINT}/{league.sport_slug}/scoreboard?{query}"


def _summary_url(league: ESPNLeague, event_id: str) -> str:
    return f"{ESPN_SITE_ENDPOINT}/{league.sport_slug}/summary?{urlencode({'event': event_id})}"


def _summary_path(raw_dir: Path, event_id: str) -> Path:
    return raw_dir / f"summary_{event_id}.json"


def _event_id(event: Mapping[str, Any]) -> str:
    value = event.get("id")
    if not isinstance(value, str) or not value.strip():
        raise ESPNLeagueImportError("ESPN event is missing a non-empty id.")
    return value.strip()


def _raise_failures(failures: list[str]) -> None:
    detail = "\n".join(failures[:10])
    raise ESPNLeagueImportError(
        f"ESPN league import aborted; {len(failures)} event summaries failed validation.\n{detail}"
    )


def _write_bytes_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def _write_text_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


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
            raise FileExistsError(f"Refusing to replace existing ESPN league CSV: {path}")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
