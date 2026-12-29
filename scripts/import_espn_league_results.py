from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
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

from wc90.brazil_serie_a import BrazilSerieAImportError, normalize_finished_event, record_to_csv_row
from wc90.schemas import TeamMatchRecord


@dataclass(frozen=True)
class ESPNLeagueSource:
    profile_id: str
    league_code: str
    display_name: str
    season_start_month: int = 8

    @property
    def scoreboard_endpoint(self) -> str:
        return f"https://site.api.espn.com/apis/site/v2/sports/soccer/{self.league_code}/scoreboard"

    @property
    def summary_endpoint(self) -> str:
        return f"https://site.api.espn.com/apis/site/v2/sports/soccer/{self.league_code}/summary"


LEAGUE_SOURCES = {
    "english_premier_league": ESPNLeagueSource(
        profile_id="english_premier_league",
        league_code="eng.1",
        display_name="English Premier League",
    ),
    "spanish_la_liga": ESPNLeagueSource(
        profile_id="spanish_la_liga",
        league_code="esp.1",
        display_name="Spanish La Liga",
    ),
    "italian_serie_a": ESPNLeagueSource(
        profile_id="italian_serie_a",
        league_code="ita.1",
        display_name="Italian Serie A",
    ),
    "german_bundesliga": ESPNLeagueSource(
        profile_id="german_bundesliga",
        league_code="ger.1",
        display_name="German Bundesliga",
    ),
    "french_ligue_1": ESPNLeagueSource(
        profile_id="french_ligue_1",
        league_code="fra.1",
        display_name="French Ligue 1",
    ),
}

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


def import_espn_league_results(
    *,
    profile_id: str,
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
    """Create one immutable, validated FT90 result-data version for a European league."""
    source = _source_for_profile(profile_id)
    _validate_arguments(
        years=years,
        workers=workers,
        timeout_seconds=timeout_seconds,
        retries=retries,
        offline=offline,
        capture_id=capture_id,
    )
    raw_root = Path(raw_dir)
    capture_dir, resolved_capture_id, capture_mode = _resolve_capture_dir(
        raw_root=raw_root,
        capture_id=capture_id,
        offline=offline,
    )
    output_path = Path(output)
    manifest_path = Path(manifest) if manifest else output_path.with_suffix(".manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace an existing ESPN league output or manifest.")

    scoreboards = _load_scoreboards(
        source=source,
        years=sorted(years),
        capture_dir=capture_dir,
        offline=offline,
        timeout_seconds=timeout_seconds,
        retries=retries,
        proxy_url=proxy_url,
    )
    events = _finished_events(scoreboards)
    imported = _load_summaries(
        source=source,
        events=events,
        capture_dir=capture_dir,
        workers=workers,
        offline=offline,
        timeout_seconds=timeout_seconds,
        retries=retries,
        proxy_url=proxy_url,
    )
    _write_import(
        source=source,
        imported=imported,
        scoreboards=scoreboards,
        capture_dir=capture_dir,
        output_path=output_path,
        manifest_path=manifest_path,
        capture_id=resolved_capture_id,
        capture_mode=capture_mode,
        proxy_url=proxy_url,
    )
    return {
        "output_path": output_path,
        "manifest_path": manifest_path,
        "capture_id": resolved_capture_id,
        "capture_mode": capture_mode,
        "match_count": len(imported),
    }


def _source_for_profile(profile_id: str) -> ESPNLeagueSource:
    try:
        return LEAGUE_SOURCES[profile_id]
    except KeyError as exc:
        raise ValueError(f"Unsupported ESPN league profile: {profile_id!r}.") from exc


def _validate_arguments(
    *,
    years: list[int],
    workers: int,
    timeout_seconds: float,
    retries: int,
    offline: bool,
    capture_id: str | None,
) -> None:
    if not 1 <= workers <= 4:
        raise ValueError("--workers must be between 1 and 4.")
    if timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be greater than zero.")
    if retries < 0:
        raise ValueError("--retries cannot be negative.")
    if not years or len(set(years)) != len(years):
        raise ValueError("--years requires unique season years.")
    if any(not 1900 <= year <= 9999 for year in years):
        raise ValueError("Season year is outside the supported range.")
    if offline and not capture_id:
        raise ValueError("--offline requires --capture-id for an immutable raw-capture replay.")


def _resolve_capture_dir(
    *, raw_root: Path, capture_id: str | None, offline: bool
) -> tuple[Path, str, str]:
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


def _load_scoreboards(
    *,
    source: ESPNLeagueSource,
    years: list[int],
    capture_dir: Path,
    offline: bool,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None,
) -> dict[int, dict[str, Any]]:
    payloads: dict[int, dict[str, Any]] = {}
    for year in years:
        path = capture_dir / f"scoreboard_{year}.json"
        payloads[year] = _load_or_download_json(
            path=path,
            url=_scoreboard_url(source, year),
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
            event_id = _event_id(raw_event)
            if event_id in seen_event_ids:
                raise BrazilSerieAImportError(f"ESPN scoreboards contain duplicate completed event {event_id}.")
            seen_event_ids.add(event_id)
            events.append((year, raw_event))
    if not events:
        raise BrazilSerieAImportError("No completed league events were found.")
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


def _load_summaries(
    *,
    source: ESPNLeagueSource,
    events: list[tuple[int, dict[str, Any]]],
    capture_dir: Path,
    workers: int,
    offline: bool,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None,
) -> list[dict[str, Any]]:
    imported: list[dict[str, Any] | None] = [None] * len(events)
    failures: list[str] = []
    missing: list[tuple[int, int, dict[str, Any]]] = []
    for index, (year, event) in enumerate(events):
        event_id = _event_id(event)
        path = _summary_path(capture_dir, event_id)
        if not path.exists():
            missing.append((index, year, event))
            continue
        try:
            imported[index] = _normalize_event(source, year, event, _read_json(path), path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, BrazilSerieAImportError) as exc:
            failures.append(f"{year}/{event_id}: cached summary validation failed: {exc}")
    if offline and missing:
        missing_ids = ", ".join(_event_id(event) for _, _, event in missing[:10])
        raise BrazilSerieAImportError(
            f"Offline import requires {len(missing)} missing ESPN event summaries; first ids: {missing_ids}."
        )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _download_and_normalize,
                source=source,
                year=year,
                event=event,
                capture_dir=capture_dir,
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
            except Exception as exc:  # noqa: BLE001 - retain event-specific validation detail.
                failures.append(f"{year}/{_event_id(event)}: {exc}")
    if failures:
        raise BrazilSerieAImportError(
            "ESPN league import aborted; "
            f"{len(failures)} event summaries failed validation.\n" + "\n".join(failures[:10])
        )
    return sorted(
        (item for item in imported if item is not None),
        key=lambda item: (item["record"].kickoff_utc, item["event_id"]),
    )


def _download_and_normalize(
    *,
    source: ESPNLeagueSource,
    year: int,
    event: Mapping[str, Any],
    capture_dir: Path,
    timeout_seconds: float,
    retries: int,
    proxy_url: str | None,
) -> dict[str, Any]:
    event_id = _event_id(event)
    path = _summary_path(capture_dir, event_id)
    payload = _parse_json_bytes(
        _download_bytes(
            _summary_url(source, event_id),
            timeout_seconds=timeout_seconds,
            retries=retries,
            proxy_url=proxy_url,
        ),
        f"ESPN summary {event_id}",
    )
    imported = _normalize_event(source, year, event, payload, path)
    _write_bytes_new(path, json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return imported


def _normalize_event(
    source: ESPNLeagueSource,
    year: int,
    event: Mapping[str, Any],
    detail: Mapping[str, Any],
    raw_path: Path,
) -> dict[str, Any]:
    record = normalize_finished_event(
        event,
        detail,
        _season_for_event(event, source.season_start_month, year),
        competition_id=source.profile_id,
    )
    return {"event_id": _event_id(event), "record": record, "raw_path": raw_path}


def _season_for_event(event: Mapping[str, Any], season_start_month: int, fallback_year: int) -> str:
    value = event.get("date")
    if not isinstance(value, str):
        return f"{fallback_year}-{str(fallback_year + 1)[-2:]}"
    try:
        kickoff = datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return f"{fallback_year}-{str(fallback_year + 1)[-2:]}"
    start_year = kickoff.year if kickoff.month >= season_start_month else kickoff.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def _write_import(
    *,
    source: ESPNLeagueSource,
    imported: list[dict[str, Any]],
    scoreboards: Mapping[int, Mapping[str, Any]],
    capture_dir: Path,
    output_path: Path,
    manifest_path: Path,
    capture_id: str,
    capture_mode: str,
    proxy_url: str | None,
) -> None:
    rows: list[dict[str, str]] = []
    summary_records: list[dict[str, str]] = []
    for item in imported:
        record = item["record"]
        if not isinstance(record, TeamMatchRecord):
            raise BrazilSerieAImportError("Internal importer error: missing normalized match record.")
        raw_path = item["raw_path"]
        if not isinstance(raw_path, Path) or not raw_path.exists():
            raise BrazilSerieAImportError("Internal importer error: summary payload was not cached.")
        event_id = item["event_id"]
        raw_sha256 = _sha256_file(raw_path)
        row = record_to_csv_row(record)
        row.update(
            {
                "source_event_id": event_id,
                "source_url": _summary_url(source, event_id),
                "source_payload_sha256": raw_sha256,
            }
        )
        rows.append(row)
        summary_records.append(
            {"event_id": event_id, "path": str(raw_path.resolve()), "sha256": raw_sha256}
        )
    if not rows:
        raise BrazilSerieAImportError("Cannot write an empty league curated CSV.")
    _write_csv_new(output_path, rows)
    scoreboard_records = []
    for year, payload in sorted(scoreboards.items()):
        raw_path = capture_dir / f"scoreboard_{year}.json"
        scoreboard_records.append(
            {
                "season_year": year,
                "url": _scoreboard_url(source, year),
                "path": str(raw_path.resolve()),
                "sha256": _sha256_file(raw_path),
                "event_count": len(payload.get("events", [])),
            }
        )
    manifest = {
        "schema_version": 1,
        "competition_id": source.profile_id,
        "result_scope": "ft90",
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "match_count": len(rows),
        "capture": {
            "capture_id": capture_id,
            "mode": capture_mode,
            "raw_directory": str(capture_dir.resolve()),
            "immutability": "new capture directories and output artifacts are never replaced",
            "transport": {"explicit_proxy_configured": bool(proxy_url)},
        },
        "sources": {
            "provider": "ESPN public JSON",
            "league_code": source.league_code,
            "scoreboard_endpoint": source.scoreboard_endpoint,
            "summary_endpoint": source.summary_endpoint,
            "scoreboards": scoreboard_records,
            "event_summaries": summary_records,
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
    payload = _parse_json_bytes(
        _download_bytes(url, timeout_seconds=timeout_seconds, retries=retries, proxy_url=proxy_url), url
    )
    _write_bytes_new(path, json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return payload


def _scoreboard_url(source: ESPNLeagueSource, year: int) -> str:
    return f"{source.scoreboard_endpoint}?{urlencode({'dates': str(year), 'limit': '1000'})}"


def _summary_url(source: ESPNLeagueSource, event_id: str) -> str:
    return f"{source.summary_endpoint}?{urlencode({'event': event_id})}"


def _summary_path(capture_dir: Path, event_id: str) -> Path:
    return capture_dir / f"summary_{event_id}.json"


def _event_id(event: Mapping[str, Any]) -> str:
    value = event.get("id")
    if not isinstance(value, str) or not value.strip():
        raise BrazilSerieAImportError("ESPN event is missing a non-empty id.")
    return value.strip()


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
    url: str, *, timeout_seconds: float, retries: int, proxy_url: str | None
) -> bytes:
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "wc90-league-importer/1.0"})
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            if proxy_url:
                opener = build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
                with opener.open(request, timeout=timeout_seconds) as response:
                    return response.read()
            with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - fixed ESPN endpoint.
                return response.read()
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    assert last_error is not None
    raise BrazilSerieAImportError(f"Unable to retrieve ESPN JSON {url}: {last_error}")


def _validate_capture_id(value: str) -> str:
    normalized = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", normalized):
        raise ValueError("--capture-id must contain only letters, digits, dots, underscores, or hyphens.")
    return normalized


def _new_capture_id() -> str:
    return datetime.now(timezone.utc).strftime("espn-%Y%m%dT%H%M%S%fZ")


def _write_bytes_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def _write_text_new(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(content)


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
            raise FileExistsError(f"Refusing to replace existing league CSV: {path}")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
