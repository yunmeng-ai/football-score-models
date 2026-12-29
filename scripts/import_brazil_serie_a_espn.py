from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Mapping
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from wc90.brazil_serie_a import (
    BrazilSerieAImportError,
    normalize_finished_event,
    record_to_csv_row,
)
from wc90.schemas import TeamMatchRecord


SCOREBOARD_ENDPOINT = "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.1/scoreboard"
SUMMARY_ENDPOINT = "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.1/summary"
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


def main(argv: list[str] | None = None) -> int:
    today = datetime.now(timezone.utc).date().isoformat()
    parser = argparse.ArgumentParser(
        description=(
            "Import validated Brazilian Serie A ft90 and half-time scores from ESPN public JSON."
        )
    )
    parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    parser.add_argument(
        "--raw-dir",
        default=str(ROOT / "data" / "raw" / "brazil_serie_a" / "espn"),
        help="Root directory containing immutable ESPN capture batches.",
    )
    parser.add_argument(
        "--capture-id",
        help=(
            "Immutable raw-capture batch ID. Online runs generate one when omitted; "
            "offline replays require an existing capture ID."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(
            ROOT / "data" / "curated" / "brazil_serie_a" / f"matches_2023_to_{today}.csv"
        ),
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
        "--proxy-url",
        help="Optional local HTTP proxy URL, such as http://127.0.0.1:7897.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Replay one existing immutable capture batch without network access.",
    )
    args = parser.parse_args(argv)

    result = import_brazil_serie_a_results(
        years=args.years,
        raw_dir=args.raw_dir,
        capture_id=args.capture_id,
        output=args.output,
        manifest=args.manifest,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        offline=args.offline,
        proxy_url=args.proxy_url,
    )
    print(f"Imported {result['match_count']} Brazilian Serie A matches to {result['output_path']}")
    return 0


def import_brazil_serie_a_results(
    *,
    years: list[int],
    raw_dir: str | Path,
    capture_id: str | None,
    output: str | Path,
    manifest: str | Path | None,
    workers: int,
    timeout_seconds: float,
    retries: int,
    offline: bool,
    proxy_url: str | None = None,
) -> dict[str, Any]:
    """Create one immutable, validated Brazilian Serie A result-data version."""

    if not 1 <= workers <= 4:
        raise ValueError("--workers must be between 1 and 4.")
    if timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be greater than zero.")
    if retries < 0:
        raise ValueError("--retries cannot be negative.")
    if not years:
        raise ValueError("--years requires at least one season year.")
    if len(set(years)) != len(years):
        raise ValueError("--years cannot contain duplicates.")
    if offline and not capture_id:
        raise ValueError("--offline requires --capture-id for an immutable raw-capture replay.")

    raw_root = Path(raw_dir)
    raw_dir, capture_id, capture_mode = _resolve_capture_dir(
        raw_root=raw_root,
        capture_id=capture_id,
        offline=offline,
    )
    output_path = Path(output)
    manifest_path = Path(manifest) if manifest else output_path.with_suffix(".manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing Brazilian Serie A output or manifest.")

    scoreboard_payloads = _load_scoreboards(
        years=sorted(years),
        raw_dir=raw_dir,
        offline=offline,
        timeout_seconds=timeout_seconds,
        retries=retries,
        proxy_url=proxy_url,
    )
    events = _finished_events(scoreboard_payloads)
    imported = _fetch_all_summaries(
        events=events,
        raw_dir=raw_dir,
        workers=workers,
        offline=offline,
        timeout_seconds=timeout_seconds,
        retries=retries,
        proxy_url=proxy_url,
        raw_root=raw_root,
    )
    _write_import(
        imported=imported,
        scoreboard_payloads=scoreboard_payloads,
        raw_dir=raw_dir,
        output_path=output_path,
        manifest_path=manifest_path,
        capture_id=capture_id,
        capture_mode=capture_mode,
        proxy_url=proxy_url,
    )
    return {
        "output_path": output_path,
        "manifest_path": manifest_path,
        "capture_id": capture_id,
        "capture_mode": capture_mode,
        "match_count": len(imported),
    }


def _load_scoreboards(
    *,
    years: list[int],
    raw_dir: Path,
    offline: bool,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None = None,
) -> dict[int, dict[str, Any]]:
    payloads: dict[int, dict[str, Any]] = {}
    for year in years:
        if not 1900 <= year <= 9999:
            raise BrazilSerieAImportError(f"Season year is outside the supported range: {year}.")
        path = raw_dir / f"scoreboard_{year}.json"
        payloads[year] = _load_or_download_json(
            path=path,
            url=_scoreboard_url(year),
            offline=offline,
            timeout_seconds=timeout_seconds,
            retries=retries,
            proxy_url=proxy_url,
        )
    return payloads


def _finished_events(scoreboards: Mapping[int, Mapping[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    events: list[tuple[int, dict[str, Any]]] = []
    seen_event_ids: set[str] = set()
    for year, scoreboard in scoreboards.items():
        raw_events = scoreboard.get("events")
        if not isinstance(raw_events, list) or not raw_events:
            raise BrazilSerieAImportError(f"ESPN scoreboard {year} has no event list.")
        for raw_event in raw_events:
            if not isinstance(raw_event, dict):
                raise BrazilSerieAImportError(f"ESPN scoreboard {year} contains a non-object event.")
            if not _event_is_completed(raw_event):
                continue
            event_id = raw_event.get("id")
            if not isinstance(event_id, str) or not event_id.strip():
                raise BrazilSerieAImportError(f"ESPN scoreboard {year} completed event has no id.")
            if event_id in seen_event_ids:
                raise BrazilSerieAImportError(f"ESPN scoreboards contain duplicate completed event {event_id}.")
            seen_event_ids.add(event_id)
            events.append((year, raw_event))
    if not events:
        raise BrazilSerieAImportError("No completed Brazilian Serie A events were found.")
    return events


def _event_is_completed(event: Mapping[str, Any]) -> bool:
    competitions = event.get("competitions")
    if not isinstance(competitions, list) or len(competitions) != 1:
        raise BrazilSerieAImportError("ESPN event must contain exactly one competition.")
    competition = competitions[0]
    if not isinstance(competition, Mapping):
        raise BrazilSerieAImportError("ESPN competition must be an object.")
    status = competition.get("status")
    if not isinstance(status, Mapping):
        raise BrazilSerieAImportError("ESPN competition status must be an object.")
    status_type = status.get("type")
    if not isinstance(status_type, Mapping):
        raise BrazilSerieAImportError("ESPN competition status type must be an object.")
    return status_type.get("completed") is True


def _fetch_all_summaries(
    *,
    events: list[tuple[int, dict[str, Any]]],
    raw_dir: Path,
    workers: int,
    offline: bool,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None = None,
    raw_root: Path | None = None,
) -> list[dict[str, Any]]:
    imported: list[dict[str, Any] | None] = [None] * len(events)
    missing: list[tuple[int, int, dict[str, Any]]] = []
    failures: list[str] = []

    for index, (year, event) in enumerate(events):
        event_id = _event_id(event)
        path = _summary_path(raw_dir, event_id)
        if not path.exists():
            if not offline and raw_root is not None:
                reused = _reuse_prior_immutable_summary(
                    year=year,
                    event=event,
                    raw_root=raw_root,
                    current_capture_dir=raw_dir,
                )
                if reused is not None:
                    imported[index] = reused
                    continue
            missing.append((index, year, event))
            continue
        try:
            payload = _read_json(path)
            imported[index] = _normalize_import(year, event, payload, path, raw_cached=True)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, BrazilSerieAImportError) as exc:
            failures.append(f"{year}/{event_id}: cached summary validation failed: {exc}")
    if failures:
        _raise_failures(failures)
    if offline and missing:
        missing_ids = ", ".join(_event_id(event) for _, _, event in missing[:10])
        raise BrazilSerieAImportError(
            f"Offline import requires {len(missing)} missing ESPN event summaries; first ids: {missing_ids}."
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _download_and_normalize,
                year=year,
                event=event,
                raw_dir=raw_dir,
                timeout_seconds=timeout_seconds,
                retries=retries,
                proxy_url=proxy_url,
            ): index
            for index, year, event in missing
        }
        for future in as_completed(futures):
            index = futures[future]
            year, event = events[index]
            try:
                imported[index] = future.result()
            except Exception as exc:  # noqa: BLE001 - retain all event-specific failures.
                failures.append(f"{year}/{_event_id(event)}: {exc}")
    if failures:
        _raise_failures(failures)
    return sorted(
        (item for item in imported if item is not None),
        key=lambda item: (item["record"].kickoff_utc, item["event_id"]),
    )


def _reuse_prior_immutable_summary(
    *,
    year: int,
    event: Mapping[str, Any],
    raw_root: Path,
    current_capture_dir: Path,
) -> dict[str, Any] | None:
    """Reuse only prior summary JSON that still validates against this fresh scoreboard event."""
    captures_dir = raw_root / "captures"
    if not captures_dir.is_dir():
        return None
    event_id = _event_id(event)
    current_resolved = current_capture_dir.resolve()
    for capture_dir in sorted(captures_dir.iterdir(), reverse=True):
        if not capture_dir.is_dir() or capture_dir.resolve() == current_resolved:
            continue
        candidate = _summary_path(capture_dir, event_id)
        if not candidate.is_file():
            continue
        try:
            payload = _read_json(candidate)
            return _normalize_import(year, event, payload, candidate, raw_cached=True)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, BrazilSerieAImportError):
            continue
    return None


def _download_and_normalize(
    *,
    year: int,
    event: Mapping[str, Any],
    raw_dir: Path,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None = None,
) -> dict[str, Any]:
    event_id = _event_id(event)
    path = _summary_path(raw_dir, event_id)
    payload_bytes = _download_bytes(
        _summary_url(event_id),
        timeout_seconds=timeout_seconds,
        retries=retries,
        proxy_url=proxy_url,
    )
    payload = _parse_json_bytes(payload_bytes, f"ESPN summary {event_id}")
    imported = _normalize_import(year, event, payload, path, raw_cached=False)
    _write_bytes_new(path, payload_bytes)
    return imported


def _normalize_import(
    year: int,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
    raw_path: Path,
    *,
    raw_cached: bool,
) -> dict[str, Any]:
    record = normalize_finished_event(event, payload, str(year))
    return {
        "event_id": _event_id(event),
        "record": record,
        "raw_path": raw_path,
        "raw_cached": raw_cached,
    }


def _write_import(
    *,
    imported: list[dict[str, Any]],
    scoreboard_payloads: Mapping[int, Mapping[str, Any]],
    raw_dir: Path,
    output_path: Path,
    manifest_path: Path,
    capture_id: str,
    capture_mode: str,
    proxy_url: str | None,
) -> None:
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing Brazilian Serie A output or manifest.")
    rows: list[dict[str, str]] = []
    event_payloads: list[dict[str, str]] = []
    for item in imported:
        record = item["record"]
        if not isinstance(record, TeamMatchRecord):
            raise BrazilSerieAImportError("Internal importer error: missing normalized match record.")
        raw_path = item["raw_path"]
        if not isinstance(raw_path, Path) or not raw_path.exists():
            raise BrazilSerieAImportError("Internal importer error: summary payload was not cached.")
        event_id = item["event_id"]
        payload_sha256 = _sha256_file(raw_path)
        row = record_to_csv_row(record)
        row.update(
            {
                "source_event_id": event_id,
                "source_url": _summary_url(event_id),
                "source_payload_sha256": payload_sha256,
            }
        )
        rows.append(row)
        event_payloads.append(
            {
                "event_id": event_id,
                "path": str(raw_path.resolve()),
                "sha256": payload_sha256,
            }
        )
    if not rows:
        raise BrazilSerieAImportError("Cannot write an empty Brazilian Serie A curated CSV.")

    _write_csv_new(output_path, rows)
    scoreboard_payload_list = []
    for year in sorted(scoreboard_payloads):
        raw_path = raw_dir / f"scoreboard_{year}.json"
        if not raw_path.exists():
            raise BrazilSerieAImportError("Internal importer error: scoreboard payload was not cached.")
        scoreboard_payload_list.append(
            {
                "season_year": year,
                "url": _scoreboard_url(year),
                "path": str(raw_path.resolve()),
                "sha256": _sha256_file(raw_path),
                "event_count": len(scoreboard_payloads[year].get("events", [])),
            }
        )
    manifest = {
        "schema_version": 1,
        "competition_id": "brazil_serie_a",
        "result_scope": "ft90",
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "match_count": len(rows),
        "capture": {
            "capture_id": capture_id,
            "mode": capture_mode,
            "raw_directory": str(raw_dir.resolve()),
            "immutability": "new capture directories and output artifacts are never replaced",
            "transport": {
                "explicit_proxy_configured": bool(proxy_url),
            },
        },
        "sources": {
            "scoreboard_endpoint": SCOREBOARD_ENDPOINT,
            "summary_endpoint": SUMMARY_ENDPOINT,
            "scoreboards": scoreboard_payload_list,
            "event_summaries": event_payloads,
        },
        "output": {
            "path": str(output_path.resolve()),
            "sha256": _sha256_file(output_path),
            "row_count": len(rows),
        },
        "validation": {
            "completed_scoreboard_events_only": True,
            "scoreboard_and_summary_identity_match": True,
            "scoreboard_and_summary_full_time_scores_match": True,
            "exactly_two_regular_period_scores_required": True,
            "period_scores_must_sum_to_full_time": True,
            "extra_time_and_penalty_results_not_imported": True,
        },
        "license_notice": (
            "ESPN public endpoints are used only to create a local research dataset. "
            "Endpoint availability does not grant redistribution or commercial-use rights."
        ),
    }
    _write_text_new(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def _resolve_capture_dir(
    *,
    raw_root: Path,
    capture_id: str | None,
    offline: bool,
) -> tuple[Path, str, str]:
    """Select an immutable ESPN raw-evidence batch without reusing legacy flat caches."""
    resolved_id = _validate_capture_id(capture_id) if capture_id else _new_capture_id()
    capture_dir = raw_root / "captures" / resolved_id
    if offline:
        if not capture_dir.is_dir():
            raise BrazilSerieAImportError(
                f"Offline import requires an existing immutable ESPN capture: {capture_dir}"
            )
        return capture_dir, resolved_id, "offline_replay"
    if capture_dir.exists():
        raise FileExistsError(f"Refusing to replace existing ESPN capture batch: {capture_dir}")
    return capture_dir, resolved_id, "online_refresh"


def _validate_capture_id(value: str) -> str:
    normalized = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", normalized):
        raise BrazilSerieAImportError(
            "--capture-id must contain only letters, digits, dots, underscores, or hyphens."
        )
    return normalized


def _new_capture_id() -> str:
    return datetime.now(timezone.utc).strftime("espn-%Y%m%dT%H%M%S%fZ")


def _load_or_download_json(
    *,
    path: Path,
    url: str,
    offline: bool,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None,
) -> dict[str, Any]:
    if path.exists():
        return _read_json(path)
    if offline:
        raise BrazilSerieAImportError(f"Offline import is missing cached ESPN payload: {path}")
    payload_bytes = _download_bytes(
        url,
        timeout_seconds=timeout_seconds,
        retries=retries,
        proxy_url=proxy_url,
    )
    payload = _parse_json_bytes(payload_bytes, url)
    _write_bytes_new(path, payload_bytes)
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    return _parse_json_bytes(path.read_bytes(), str(path))


def _parse_json_bytes(payload_bytes: bytes, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BrazilSerieAImportError(f"{label} is not valid UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise BrazilSerieAImportError(f"{label} must be a JSON object.")
    return payload


def _download_bytes(
    url: str,
    *,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None = None,
) -> bytes:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "wc90-research-importer/1.0",
        },
    )
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            if proxy_url:
                opener = build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
                with opener.open(request, timeout=timeout_seconds) as response:
                    return response.read()
            with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - fixed ESPN URL.
                return response.read()
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    assert last_error is not None
    raise BrazilSerieAImportError(f"Unable to retrieve ESPN JSON {url}: {last_error}")


def _scoreboard_url(year: int) -> str:
    return f"{SCOREBOARD_ENDPOINT}?{urlencode({'dates': str(year), 'limit': '1000'})}"


def _summary_url(event_id: str) -> str:
    return f"{SUMMARY_ENDPOINT}?{urlencode({'event': event_id})}"


def _summary_path(raw_dir: Path, event_id: str) -> Path:
    return raw_dir / f"summary_{event_id}.json"


def _event_id(event: Mapping[str, Any]) -> str:
    value = event.get("id")
    if not isinstance(value, str) or not value.strip():
        raise BrazilSerieAImportError("ESPN event is missing a non-empty id.")
    return value.strip()


def _raise_failures(failures: list[str]) -> None:
    detail = "\n".join(failures[:10])
    raise BrazilSerieAImportError(
        f"Brazilian Serie A import aborted; {len(failures)} event summaries failed validation.\n{detail}"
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
            raise FileExistsError(f"Refusing to replace existing Brazilian Serie A CSV: {path}")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
