from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from .schemas import TeamMatchRecord


class OddsSnapshotValidationError(ValueError):
    """Raised when a raw odds snapshot cannot be safely used before kickoff."""


FixtureIdentity = tuple[str, str, str, datetime]


@dataclass(frozen=True)
class OddsSnapshot:
    competition_id: str
    team_a_id: str
    team_b_id: str
    kickoff_utc: datetime
    captured_at_utc: datetime
    provider: str
    source_url: str
    odds_a: float
    odds_draw: float
    odds_b: float
    raw_payload_sha256: str

    @property
    def fixture_identity(self) -> FixtureIdentity:
        return _fixture_identity(
            self.competition_id,
            self.team_a_id,
            self.team_b_id,
            self.kickoff_utc,
        )


@dataclass(frozen=True)
class OddsAttachment:
    match_index: int
    fixture_identity: FixtureIdentity
    snapshot: OddsSnapshot


@dataclass(frozen=True)
class OddsAttachmentResult:
    matches: list[TeamMatchRecord]
    attachments: list[OddsAttachment]
    selected_snapshot_count: int
    unmatched_snapshot_count: int
    skipped_after_cutoff_count: int
    provider: str


_REQUIRED_COLUMNS = (
    "competition_id",
    "team_a_id",
    "team_b_id",
    "kickoff_utc",
    "captured_at_utc",
    "provider",
    "source_url",
    "odds_a",
    "odds_draw",
    "odds_b",
    "raw_payload_sha256",
)


def read_odds_snapshots(path: str | Path) -> list[OddsSnapshot]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [column for column in _REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise OddsSnapshotValidationError(
                f"Raw odds CSV is missing required columns: {', '.join(missing)}."
            )
        snapshots = [_snapshot_from_row(row, row_number) for row_number, row in enumerate(reader, start=2)]
    validate_odds_snapshots(snapshots)
    return snapshots


def validate_odds_snapshots(snapshots: list[OddsSnapshot]) -> None:
    if not snapshots:
        raise OddsSnapshotValidationError("At least one raw odds snapshot is required.")

    providers: set[str] = set()
    seen: set[tuple[FixtureIdentity, datetime]] = set()
    for row_number, snapshot in enumerate(snapshots, start=1):
        label = f"Snapshot row {row_number}"
        if not snapshot.competition_id.strip():
            raise OddsSnapshotValidationError(f"{label}: competition_id is required.")
        if not snapshot.team_a_id.strip() or not snapshot.team_b_id.strip():
            raise OddsSnapshotValidationError(f"{label}: both team IDs are required.")
        if snapshot.team_a_id == snapshot.team_b_id:
            raise OddsSnapshotValidationError(f"{label}: team IDs must differ.")
        kickoff_utc = _as_utc(snapshot.kickoff_utc, f"{label} kickoff_utc")
        captured_at_utc = _as_utc(snapshot.captured_at_utc, f"{label} captured_at_utc")
        if captured_at_utc >= kickoff_utc:
            raise OddsSnapshotValidationError(
                f"{label}: captured_at_utc must be earlier than kickoff_utc."
            )
        if not snapshot.provider.strip():
            raise OddsSnapshotValidationError(f"{label}: provider is required.")
        parsed_url = urlparse(snapshot.source_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise OddsSnapshotValidationError(
                f"{label}: source_url must be an absolute HTTP(S) URL."
            )
        if any(
            not math.isfinite(value) or value <= 1.0
            for value in (snapshot.odds_a, snapshot.odds_draw, snapshot.odds_b)
        ):
            raise OddsSnapshotValidationError(
                f"{label}: decimal odds must be finite and greater than 1.0."
            )
        if not re.fullmatch(r"[0-9a-fA-F]{64}", snapshot.raw_payload_sha256):
            raise OddsSnapshotValidationError(
                f"{label}: raw_payload_sha256 must be a SHA-256 hex digest."
            )
        duplicate_key = (snapshot.fixture_identity, captured_at_utc)
        if duplicate_key in seen:
            raise OddsSnapshotValidationError(
                f"{label}: duplicate snapshot for the same fixture and capture time."
            )
        seen.add(duplicate_key)
        providers.add(snapshot.provider.strip())

    if len(providers) != 1:
        raise OddsSnapshotValidationError(
            "A raw odds import must contain snapshots from exactly one provider."
        )


def select_latest_pre_kickoff_snapshots(
    snapshots: list[OddsSnapshot],
    *,
    cutoff_utc: datetime | None = None,
) -> dict[FixtureIdentity, OddsSnapshot]:
    validate_odds_snapshots(snapshots)
    normalized_cutoff = _as_utc(cutoff_utc, "cutoff_utc") if cutoff_utc is not None else None
    selected: dict[FixtureIdentity, OddsSnapshot] = {}
    for snapshot in snapshots:
        captured_at_utc = _as_utc(snapshot.captured_at_utc, "snapshot captured_at_utc")
        if normalized_cutoff is not None and captured_at_utc > normalized_cutoff:
            continue
        identity = snapshot.fixture_identity
        current = selected.get(identity)
        if current is None or captured_at_utc > _as_utc(current.captured_at_utc, "snapshot captured_at_utc"):
            selected[identity] = snapshot
    return selected


def attach_odds_snapshots(
    matches: list[TeamMatchRecord],
    snapshots: list[OddsSnapshot],
    *,
    cutoff_utc: datetime | None = None,
) -> OddsAttachmentResult:
    selected = select_latest_pre_kickoff_snapshots(snapshots, cutoff_utc=cutoff_utc)
    all_snapshot_captures = {
        (snapshot.fixture_identity, _as_utc(snapshot.captured_at_utc, "snapshot captured_at_utc"))
        for snapshot in snapshots
    }
    selected_captures = {
        (snapshot.fixture_identity, _as_utc(snapshot.captured_at_utc, "snapshot captured_at_utc"))
        for snapshot in selected.values()
    }
    provider = snapshots[0].provider.strip()
    match_keys: dict[FixtureIdentity, int] = {}
    for index, match in enumerate(matches):
        identity = _fixture_identity(
            match.competition_id,
            match.team_a_id,
            match.team_b_id,
            match.kickoff_utc,
        )
        if identity in match_keys:
            raise OddsSnapshotValidationError(
                "Historical matches contain duplicate fixture identities; cannot attach odds safely."
            )
        if _has_existing_odds(match):
            raise OddsSnapshotValidationError(
                "Historical matches already contain odds; refusing to replace or mix provenance."
            )
        match_keys[identity] = index

    updated_matches = list(matches)
    attachments: list[OddsAttachment] = []
    for identity, snapshot in selected.items():
        index = match_keys.get(identity)
        if index is None:
            continue
        updated_matches[index] = replace(
            updated_matches[index],
            odds_a=snapshot.odds_a,
            odds_draw=snapshot.odds_draw,
            odds_b=snapshot.odds_b,
            odds_captured_at=_as_utc(snapshot.captured_at_utc, "snapshot captured_at_utc"),
            odds_provider=snapshot.provider.strip(),
            odds_source_url=snapshot.source_url.strip(),
            odds_raw_payload_sha256=snapshot.raw_payload_sha256.lower(),
        )
        attachments.append(OddsAttachment(index, identity, snapshot))

    unmatched_snapshot_count = sum(identity not in match_keys for identity in selected)
    return OddsAttachmentResult(
        matches=updated_matches,
        attachments=attachments,
        selected_snapshot_count=len(selected),
        unmatched_snapshot_count=unmatched_snapshot_count,
        skipped_after_cutoff_count=len(all_snapshot_captures - selected_captures),
        provider=provider,
    )


def odds_snapshot_as_dict(snapshot: OddsSnapshot) -> dict[str, str | float]:
    return {
        "competition_id": snapshot.competition_id,
        "team_a_id": snapshot.team_a_id,
        "team_b_id": snapshot.team_b_id,
        "kickoff_utc": _utc_iso(snapshot.kickoff_utc),
        "captured_at_utc": _utc_iso(snapshot.captured_at_utc),
        "provider": snapshot.provider,
        "source_url": snapshot.source_url,
        "odds_a": snapshot.odds_a,
        "odds_draw": snapshot.odds_draw,
        "odds_b": snapshot.odds_b,
        "raw_payload_sha256": snapshot.raw_payload_sha256.lower(),
    }


def fixture_identity_as_dict(identity: FixtureIdentity) -> dict[str, str]:
    competition_id, team_a_id, team_b_id, kickoff_utc = identity
    return {
        "competition_id": competition_id,
        "team_a_id": team_a_id,
        "team_b_id": team_b_id,
        "kickoff_utc": _utc_iso(kickoff_utc),
    }


def _snapshot_from_row(row: dict[str, str | None], row_number: int) -> OddsSnapshot:
    def required(column: str) -> str:
        value = (row.get(column) or "").strip()
        if not value:
            raise OddsSnapshotValidationError(f"Raw odds row {row_number}: {column} is required.")
        return value

    try:
        return OddsSnapshot(
            competition_id=required("competition_id"),
            team_a_id=required("team_a_id"),
            team_b_id=required("team_b_id"),
            kickoff_utc=_parse_aware_datetime(required("kickoff_utc"), "kickoff_utc", row_number),
            captured_at_utc=_parse_aware_datetime(
                required("captured_at_utc"), "captured_at_utc", row_number
            ),
            provider=required("provider"),
            source_url=required("source_url"),
            odds_a=float(required("odds_a")),
            odds_draw=float(required("odds_draw")),
            odds_b=float(required("odds_b")),
            raw_payload_sha256=required("raw_payload_sha256"),
        )
    except ValueError as error:
        if isinstance(error, OddsSnapshotValidationError):
            raise
        raise OddsSnapshotValidationError(
            f"Raw odds row {row_number}: invalid decimal odds value."
        ) from error


def _parse_aware_datetime(value: str, column: str, row_number: int) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise OddsSnapshotValidationError(
            f"Raw odds row {row_number}: {column} must be an ISO-8601 timestamp with a UTC offset."
        ) from error
    return _as_utc(parsed, f"Raw odds row {row_number} {column}")


def _fixture_identity(
    competition_id: str,
    team_a_id: str,
    team_b_id: str,
    kickoff_utc: datetime | None,
) -> FixtureIdentity:
    if not competition_id.strip():
        raise OddsSnapshotValidationError("Fixture competition_id is required for odds matching.")
    if not team_a_id.strip() or not team_b_id.strip() or team_a_id == team_b_id:
        raise OddsSnapshotValidationError("Distinct fixture team IDs are required for odds matching.")
    return (
        competition_id.strip(),
        team_a_id.strip(),
        team_b_id.strip(),
        _as_utc(kickoff_utc, "fixture kickoff_utc"),
    )


def _as_utc(value: datetime | None, label: str) -> datetime:
    if value is None or value.tzinfo is None or value.utcoffset() is None:
        raise OddsSnapshotValidationError(f"{label} must include a UTC offset.")
    return value.astimezone(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return _as_utc(value, "timestamp").isoformat().replace("+00:00", "Z")


def _has_existing_odds(match: TeamMatchRecord) -> bool:
    return any(
        value not in (None, "")
        for value in (
            match.odds_a,
            match.odds_draw,
            match.odds_b,
            match.odds_captured_at,
            match.odds_provider,
            match.odds_source_url,
            match.odds_raw_payload_sha256,
        )
    )
