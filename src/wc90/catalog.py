from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


CATALOG_SCHEMA_VERSION = "1"
SNAPSHOT_LIFECYCLE_STATUSES = frozenset(
    {
        "waiting_for_ft90_results",
        "ready_for_evaluation",
        "waiting_for_official_training_update",
        "closed_loop_verified",
    }
)
SUPPORTED_RECORD_TYPES = frozenset(
    {
        "prediction_snapshot",
        "ft90_result_archive",
        "prediction_archive_evaluation",
        "prediction_lifecycle_checkpoint",
        "prediction_performance_monitor",
        "prediction_lifecycle_status",
    }
)


class CatalogIntegrityError(ValueError):
    """Raised when source archives cannot safely enter the local catalog."""


@dataclass(frozen=True)
class CatalogDocument:
    path: Path
    source_path: str
    sha256: str
    record_type: str
    competition_id: str
    record_id: str
    created_at_utc: str | None
    payload: dict[str, Any]


def sync_local_catalog(
    *,
    database_path: str | Path,
    archive_dir: str | Path,
    lifecycle_dir: str | Path,
    monitor_dir: str | Path,
    status_dir: str | Path,
) -> dict[str, Any]:
    """Index immutable prediction artifacts in SQLite without replacing their JSON sources."""
    database = Path(database_path)
    documents = _collect_documents((archive_dir, lifecycle_dir, monitor_dir, status_dir))
    database.parent.mkdir(parents=True, exist_ok=True)
    inserted_count = 0
    existing_count = 0
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        _ensure_schema(connection)
        for document in documents:
            prior = connection.execute(
                "SELECT sha256 FROM documents WHERE source_path = ?", (document.source_path,)
            ).fetchone()
            if prior is None:
                inserted_count += 1
            elif prior[0] != document.sha256:
                raise CatalogIntegrityError(
                    f"Immutable source changed at {document.source_path}; create a new archive record instead."
                )
            else:
                existing_count += 1

        # A changed source path is the primary integrity violation. Check it before
        # validating cross-document references, which may naturally become stale.
        _validate_document_links(documents)
        for document in documents:
            _upsert_document(connection, document)
            _refresh_derived_rows(connection, document)

    record_type_counts = Counter(document.record_type for document in documents)
    competition_counts = Counter(document.competition_id for document in documents)
    return {
        "schema_version": 1,
        "record_type": "local_catalog_sync",
        "catalog_schema_version": int(CATALOG_SCHEMA_VERSION),
        "synchronized_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "database_path": str(database.resolve()),
        "source_document_count": len(documents),
        "inserted_document_count": inserted_count,
        "existing_document_count": existing_count,
        "record_type_counts": dict(sorted(record_type_counts.items())),
        "competition_counts": dict(sorted(competition_counts.items())),
    }


def query_local_catalog(
    *,
    database_path: str | Path,
    competition_id: str | None = None,
    lifecycle_status: str | None = None,
) -> dict[str, Any]:
    """Return GUI-oriented catalog data through a SQLite read-only connection."""
    if competition_id is not None and not competition_id:
        raise ValueError("competition_id must not be empty when provided.")
    if lifecycle_status is not None and lifecycle_status not in SNAPSHOT_LIFECYCLE_STATUSES:
        allowed = ", ".join(sorted(SNAPSHOT_LIFECYCLE_STATUSES))
        raise ValueError(f"lifecycle_status must be one of: {allowed}.")

    database = Path(database_path).resolve()
    if not database.is_file():
        raise FileNotFoundError(f"Catalog database does not exist: {database}")

    with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        _validate_query_schema(connection)
        documents = _query_documents(connection, competition_id)
        lifecycle_by_snapshot = _latest_lifecycle_by_snapshot(documents)
        fixtures = _query_snapshot_fixtures(connection, competition_id, lifecycle_by_snapshot)

    if lifecycle_status is not None:
        fixtures = [
            fixture
            for fixture in fixtures
            if fixture["lifecycle"]["status"] == lifecycle_status
        ]
    return {
        "schema_version": 1,
        "record_type": "local_catalog_query",
        "catalog_schema_version": int(CATALOG_SCHEMA_VERSION),
        "database_path": str(database),
        "filters": {
            "competition_id": competition_id,
            "lifecycle_status": lifecycle_status,
        },
        "competitions": _competition_summaries(documents),
        "fixtures": fixtures,
    }


def _collect_documents(source_roots: Iterable[str | Path]) -> list[CatalogDocument]:
    documents: list[CatalogDocument] = []
    seen_paths: set[Path] = set()
    for source_root in source_roots:
        root = Path(source_root)
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.json")):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            payload = _read_json_object(resolved)
            record_type = _required_text(payload.get("record_type"), "record_type", resolved)
            if payload.get("schema_version") != 1 or record_type not in SUPPORTED_RECORD_TYPES:
                raise CatalogIntegrityError(f"Unsupported catalog source record at {resolved}.")
            competition_id = _required_text(payload.get("competition_id"), "competition_id", resolved)
            documents.append(
                CatalogDocument(
                    path=resolved,
                    source_path=str(resolved),
                    sha256=_sha256_file(resolved),
                    record_type=record_type,
                    competition_id=competition_id,
                    record_id=_record_id(payload, record_type, resolved),
                    created_at_utc=_optional_text(payload.get("created_at_utc")),
                    payload=payload,
                )
            )
    return sorted(documents, key=lambda document: document.source_path)


def _validate_document_links(documents: list[CatalogDocument]) -> None:
    snapshots: dict[tuple[str, str], CatalogDocument] = {}
    for document in documents:
        if document.record_type != "prediction_snapshot":
            continue
        key = (document.competition_id, document.record_id)
        if key in snapshots:
            raise CatalogIntegrityError(
                f"Duplicate snapshot ID {document.record_id} for {document.competition_id}."
            )
        snapshots[key] = document

    for document in documents:
        payload = document.payload
        if document.record_type == "ft90_result_archive":
            snapshot_id = _required_text(payload.get("snapshot_id"), "result snapshot_id", document.path)
            _validate_snapshot_reference(
                snapshots,
                competition_id=document.competition_id,
                snapshot_id=snapshot_id,
                snapshot_sha256=payload.get("snapshot_sha256"),
                document_path=document.path,
            )
        elif document.record_type == "prediction_archive_evaluation":
            snapshot = payload.get("snapshot")
            if not isinstance(snapshot, dict):
                raise CatalogIntegrityError(f"Evaluation has no snapshot reference: {document.path}")
            _validate_snapshot_reference(
                snapshots,
                competition_id=document.competition_id,
                snapshot_id=_required_text(snapshot.get("snapshot_id"), "evaluation snapshot_id", document.path),
                snapshot_sha256=snapshot.get("sha256"),
                document_path=document.path,
            )
        elif document.record_type == "prediction_lifecycle_checkpoint":
            evaluation = payload.get("evaluation")
            if not isinstance(evaluation, dict):
                raise CatalogIntegrityError(f"Lifecycle checkpoint has no evaluation reference: {document.path}")
            _validate_snapshot_reference(
                snapshots,
                competition_id=document.competition_id,
                snapshot_id=_required_text(evaluation.get("snapshot_id"), "checkpoint snapshot_id", document.path),
                snapshot_sha256=evaluation.get("snapshot_sha256"),
                document_path=document.path,
            )


def _validate_snapshot_reference(
    snapshots: dict[tuple[str, str], CatalogDocument],
    *,
    competition_id: str,
    snapshot_id: str,
    snapshot_sha256: object,
    document_path: Path,
) -> None:
    snapshot = snapshots.get((competition_id, snapshot_id))
    if snapshot is None:
        raise CatalogIntegrityError(
            f"Catalog record references an unknown same-profile snapshot {snapshot_id}: {document_path}"
        )
    if snapshot_sha256 != snapshot.sha256:
        raise CatalogIntegrityError(f"Catalog snapshot SHA-256 does not match: {document_path}")


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS catalog_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            source_path TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            record_type TEXT NOT NULL,
            competition_id TEXT NOT NULL,
            record_id TEXT NOT NULL,
            created_at_utc TEXT,
            payload_json TEXT NOT NULL,
            indexed_at_utc TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS documents_competition_type_idx
            ON documents (competition_id, record_type);
        CREATE TABLE IF NOT EXISTS snapshot_fixtures (
            source_path TEXT NOT NULL REFERENCES documents(source_path),
            fixture_key TEXT NOT NULL,
            snapshot_id TEXT NOT NULL,
            competition_id TEXT NOT NULL,
            date_utc TEXT,
            kickoff_utc TEXT,
            team_a TEXT,
            team_b TEXT,
            team_a_id TEXT,
            team_b_id TEXT,
            prediction_json TEXT NOT NULL,
            team_a_win_probability REAL,
            draw_probability REAL,
            team_b_win_probability REAL,
            PRIMARY KEY (source_path, fixture_key)
        );
        CREATE INDEX IF NOT EXISTS snapshot_fixtures_competition_kickoff_idx
            ON snapshot_fixtures (competition_id, kickoff_utc);
        CREATE TABLE IF NOT EXISTS result_archives (
            source_path TEXT PRIMARY KEY REFERENCES documents(source_path),
            snapshot_id TEXT NOT NULL,
            fixture_key TEXT NOT NULL,
            competition_id TEXT NOT NULL,
            ht_a INTEGER,
            ht_b INTEGER,
            ft_a INTEGER,
            ft_b INTEGER,
            result_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS result_archives_snapshot_fixture_idx
            ON result_archives (competition_id, snapshot_id, fixture_key);
        CREATE TABLE IF NOT EXISTS evaluation_reports (
            source_path TEXT PRIMARY KEY REFERENCES documents(source_path),
            evaluation_id TEXT NOT NULL,
            snapshot_id TEXT NOT NULL,
            competition_id TEXT NOT NULL,
            metrics_json TEXT,
            outcome_summary_json TEXT
        );
        CREATE TABLE IF NOT EXISTS lifecycle_checkpoints (
            source_path TEXT PRIMARY KEY REFERENCES documents(source_path),
            snapshot_id TEXT NOT NULL,
            evaluation_id TEXT,
            competition_id TEXT NOT NULL,
            curated_training_data_json TEXT
        );
        CREATE TABLE IF NOT EXISTS performance_monitors (
            source_path TEXT PRIMARY KEY REFERENCES documents(source_path),
            competition_id TEXT NOT NULL,
            monitoring_json TEXT,
            upgrade_gate_json TEXT
        );
        CREATE TABLE IF NOT EXISTS lifecycle_status_reports (
            source_path TEXT PRIMARY KEY REFERENCES documents(source_path),
            competition_id TEXT NOT NULL,
            summary_json TEXT NOT NULL
        );
        """
    )
    existing = connection.execute(
        "SELECT value FROM catalog_metadata WHERE key = 'catalog_schema_version'"
    ).fetchone()
    if existing is None:
        connection.execute(
            "INSERT INTO catalog_metadata (key, value) VALUES ('catalog_schema_version', ?)",
            (CATALOG_SCHEMA_VERSION,),
        )
    elif existing[0] != CATALOG_SCHEMA_VERSION:
        raise CatalogIntegrityError(
            f"Unsupported catalog schema version {existing[0]!r}; migration is required."
        )


def _validate_query_schema(connection: sqlite3.Connection) -> None:
    try:
        existing = connection.execute(
            "SELECT value FROM catalog_metadata WHERE key = 'catalog_schema_version'"
        ).fetchone()
    except sqlite3.OperationalError as error:
        raise CatalogIntegrityError("Catalog database has no recognized schema.") from error
    if existing is None or existing[0] != CATALOG_SCHEMA_VERSION:
        version = None if existing is None else existing[0]
        raise CatalogIntegrityError(
            f"Unsupported catalog schema version {version!r}; migration is required."
        )


def _query_documents(
    connection: sqlite3.Connection,
    competition_id: str | None,
) -> list[sqlite3.Row]:
    where = ""
    parameters: tuple[str, ...] = ()
    if competition_id is not None:
        where = "WHERE competition_id = ?"
        parameters = (competition_id,)
    return connection.execute(
        f"""
        SELECT source_path, sha256, record_type, competition_id, record_id, created_at_utc, payload_json
        FROM documents
        {where}
        ORDER BY competition_id, created_at_utc DESC, source_path DESC
        """,
        parameters,
    ).fetchall()


def _latest_lifecycle_by_snapshot(
    documents: list[sqlite3.Row],
) -> dict[tuple[str, str], dict[str, str | None]]:
    latest_by_competition: dict[str, dict[str, Any]] = {}
    for document in documents:
        if document["record_type"] != "prediction_lifecycle_status":
            continue
        competition_id = str(document["competition_id"])
        if competition_id in latest_by_competition:
            continue
        payload = _parse_catalog_payload(document["payload_json"], str(document["source_path"]))
        latest_by_competition[competition_id] = payload

    lifecycle_by_snapshot: dict[tuple[str, str], dict[str, str | None]] = {}
    for competition_id, payload in latest_by_competition.items():
        snapshots = payload.get("snapshots")
        if not isinstance(snapshots, list):
            continue
        for snapshot in snapshots:
            if not isinstance(snapshot, dict):
                continue
            snapshot_id = snapshot.get("snapshot_id")
            status = snapshot.get("status")
            if not isinstance(snapshot_id, str) or not isinstance(status, str):
                continue
            lifecycle_by_snapshot[(competition_id, snapshot_id)] = {
                "status": status,
                "next_action": _optional_text(snapshot.get("next_action")),
            }
    return lifecycle_by_snapshot


def _query_snapshot_fixtures(
    connection: sqlite3.Connection,
    competition_id: str | None,
    lifecycle_by_snapshot: dict[tuple[str, str], dict[str, str | None]],
) -> list[dict[str, Any]]:
    where = ""
    parameters: tuple[str, ...] = ()
    if competition_id is not None:
        where = "WHERE fixture.competition_id = ?"
        parameters = (competition_id,)
    rows = connection.execute(
        f"""
        SELECT
            fixture.source_path AS snapshot_source_path,
            fixture.fixture_key,
            fixture.snapshot_id,
            fixture.competition_id,
            fixture.date_utc,
            fixture.kickoff_utc,
            fixture.team_a,
            fixture.team_b,
            fixture.team_a_id,
            fixture.team_b_id,
            fixture.prediction_json,
            fixture.team_a_win_probability,
            fixture.draw_probability,
            fixture.team_b_win_probability,
            snapshot.sha256 AS snapshot_sha256,
            snapshot.created_at_utc AS snapshot_created_at_utc,
            result.source_path AS result_source_path,
            result.ht_a,
            result.ht_b,
            result.ft_a,
            result.ft_b,
            result_document.sha256 AS result_sha256
        FROM snapshot_fixtures AS fixture
        INNER JOIN documents AS snapshot ON snapshot.source_path = fixture.source_path
        LEFT JOIN result_archives AS result
            ON result.competition_id = fixture.competition_id
            AND result.snapshot_id = fixture.snapshot_id
            AND result.fixture_key = fixture.fixture_key
        LEFT JOIN documents AS result_document ON result_document.source_path = result.source_path
        {where}
        ORDER BY fixture.kickoff_utc, fixture.competition_id, fixture.snapshot_id, fixture.fixture_key
        """,
        parameters,
    ).fetchall()

    fixtures: list[dict[str, Any]] = []
    for row in rows:
        prediction = _parse_catalog_payload(row["prediction_json"], str(row["snapshot_source_path"]))
        competition = str(row["competition_id"])
        snapshot_id = str(row["snapshot_id"])
        lifecycle = lifecycle_by_snapshot.get(
            (competition, snapshot_id),
            {"status": None, "next_action": None},
        )
        result_archive = None
        if row["result_source_path"] is not None:
            result_archive = {
                "source_path": row["result_source_path"],
                "sha256": row["result_sha256"],
                "ht_a": row["ht_a"],
                "ht_b": row["ht_b"],
                "ft_a": row["ft_a"],
                "ft_b": row["ft_b"],
            }
        fixtures.append(
            {
                "fixture_key": row["fixture_key"],
                "competition_id": competition,
                "snapshot": {
                    "snapshot_id": snapshot_id,
                    "source_path": row["snapshot_source_path"],
                    "sha256": row["snapshot_sha256"],
                    "created_at_utc": row["snapshot_created_at_utc"],
                },
                "fixture": {
                    "date": row["date_utc"],
                    "kickoff_utc": row["kickoff_utc"],
                    "team_a": row["team_a"],
                    "team_b": row["team_b"],
                    "team_a_id": row["team_a_id"],
                    "team_b_id": row["team_b_id"],
                },
                "ft90_result_probabilities": {
                    "team_a_win": row["team_a_win_probability"],
                    "draw": row["draw_probability"],
                    "team_b_win": row["team_b_win_probability"],
                },
                "prediction": prediction,
                "result_archive": result_archive,
                "lifecycle": lifecycle,
            }
        )
    return fixtures


def _competition_summaries(documents: list[sqlite3.Row]) -> list[dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for document in documents:
        competition_id = str(document["competition_id"])
        summary = summaries.setdefault(
            competition_id,
            {
                "competition_id": competition_id,
                "document_count": 0,
                "record_type_counts": {},
                "latest_lifecycle_status": None,
            },
        )
        summary["document_count"] += 1
        record_type = str(document["record_type"])
        summary["record_type_counts"][record_type] = (
            summary["record_type_counts"].get(record_type, 0) + 1
        )
        if record_type != "prediction_lifecycle_status" or summary["latest_lifecycle_status"] is not None:
            continue
        payload = _parse_catalog_payload(document["payload_json"], str(document["source_path"]))
        summary_payload = payload.get("summary")
        if not isinstance(summary_payload, dict):
            summary_payload = {}
        summary["latest_lifecycle_status"] = {
            "source_path": document["source_path"],
            "created_at_utc": document["created_at_utc"],
            "overall_status": _optional_text(summary_payload.get("overall_status")),
            "next_action": _optional_text(summary_payload.get("next_action")),
            "status_counts": summary_payload.get("status_counts"),
        }
    return [summaries[key] for key in sorted(summaries)]


def _parse_catalog_payload(value: object, source_path: str) -> dict[str, Any]:
    if not isinstance(value, str):
        raise CatalogIntegrityError(f"Catalog payload is invalid: {source_path}")
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as error:
        raise CatalogIntegrityError(f"Catalog payload is not valid JSON: {source_path}") from error
    if not isinstance(payload, dict):
        raise CatalogIntegrityError(f"Catalog payload must be an object: {source_path}")
    return payload


def _upsert_document(connection: sqlite3.Connection, document: CatalogDocument) -> None:
    connection.execute(
        """
        INSERT INTO documents (
            source_path, sha256, record_type, competition_id, record_id,
            created_at_utc, payload_json, indexed_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_path) DO UPDATE SET
            indexed_at_utc = excluded.indexed_at_utc
        """,
        (
            document.source_path,
            document.sha256,
            document.record_type,
            document.competition_id,
            document.record_id,
            document.created_at_utc,
            _json_text(document.payload),
            _utc_iso(datetime.now(timezone.utc)),
        ),
    )


def _refresh_derived_rows(connection: sqlite3.Connection, document: CatalogDocument) -> None:
    source_path = document.source_path
    for table in (
        "snapshot_fixtures",
        "result_archives",
        "evaluation_reports",
        "lifecycle_checkpoints",
        "performance_monitors",
        "lifecycle_status_reports",
    ):
        connection.execute(f"DELETE FROM {table} WHERE source_path = ?", (source_path,))
    payload = document.payload
    if document.record_type == "prediction_snapshot":
        _index_snapshot_fixtures(connection, document)
    elif document.record_type == "ft90_result_archive":
        result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
        connection.execute(
            """
            INSERT INTO result_archives (
                source_path, snapshot_id, fixture_key, competition_id,
                ht_a, ht_b, ft_a, ft_b, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_path,
                _required_text(payload.get("snapshot_id"), "result snapshot_id", document.path),
                _required_text(payload.get("fixture_key"), "result fixture_key", document.path),
                document.competition_id,
                _optional_int(result.get("ht_a")),
                _optional_int(result.get("ht_b")),
                _optional_int(result.get("ft_a")),
                _optional_int(result.get("ft_b")),
                _json_text(result),
            ),
        )
    elif document.record_type == "prediction_archive_evaluation":
        snapshot = payload["snapshot"]
        connection.execute(
            """
            INSERT INTO evaluation_reports (
                source_path, evaluation_id, snapshot_id, competition_id, metrics_json, outcome_summary_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                source_path,
                _required_text(payload.get("evaluation_id"), "evaluation_id", document.path),
                _required_text(snapshot.get("snapshot_id"), "evaluation snapshot_id", document.path),
                document.competition_id,
                _json_text(payload.get("metrics")),
                _json_text(payload.get("outcome_summary")),
            ),
        )
    elif document.record_type == "prediction_lifecycle_checkpoint":
        evaluation = payload["evaluation"]
        connection.execute(
            """
            INSERT INTO lifecycle_checkpoints (
                source_path, snapshot_id, evaluation_id, competition_id, curated_training_data_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                source_path,
                _required_text(evaluation.get("snapshot_id"), "checkpoint snapshot_id", document.path),
                _optional_text(evaluation.get("evaluation_id")),
                document.competition_id,
                _json_text(payload.get("curated_training_data")),
            ),
        )
    elif document.record_type == "prediction_performance_monitor":
        connection.execute(
            """
            INSERT INTO performance_monitors (
                source_path, competition_id, monitoring_json, upgrade_gate_json
            ) VALUES (?, ?, ?, ?)
            """,
            (
                source_path,
                document.competition_id,
                _json_text(payload.get("monitoring")),
                _json_text(payload.get("upgrade_gate")),
            ),
        )
    elif document.record_type == "prediction_lifecycle_status":
        connection.execute(
            """
            INSERT INTO lifecycle_status_reports (source_path, competition_id, summary_json)
            VALUES (?, ?, ?)
            """,
            (source_path, document.competition_id, _json_text(payload.get("summary"))),
        )


def _index_snapshot_fixtures(connection: sqlite3.Connection, document: CatalogDocument) -> None:
    predictions = document.payload.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise CatalogIntegrityError(f"Prediction snapshot has no predictions: {document.path}")
    for item in predictions:
        if not isinstance(item, dict):
            raise CatalogIntegrityError(f"Prediction snapshot has an invalid fixture: {document.path}")
        fixture = item.get("fixture") if isinstance(item.get("fixture"), dict) else {}
        prediction = item.get("prediction") if isinstance(item.get("prediction"), dict) else {}
        result_probs = prediction.get("ft90_result_probs")
        if not isinstance(result_probs, dict):
            result_probs = {}
        connection.execute(
            """
            INSERT INTO snapshot_fixtures (
                source_path, fixture_key, snapshot_id, competition_id,
                date_utc, kickoff_utc, team_a, team_b, team_a_id, team_b_id,
                prediction_json, team_a_win_probability, draw_probability, team_b_win_probability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document.source_path,
                _required_text(item.get("fixture_key"), "fixture_key", document.path),
                _required_text(document.payload.get("snapshot_id"), "snapshot_id", document.path),
                document.competition_id,
                _optional_text(fixture.get("date")),
                _optional_text(fixture.get("kickoff_utc")),
                _optional_text(fixture.get("team_a")),
                _optional_text(fixture.get("team_b")),
                _optional_text(fixture.get("team_a_id")),
                _optional_text(fixture.get("team_b_id")),
                _json_text(prediction),
                _optional_float(result_probs.get("team_a_win")),
                _optional_float(result_probs.get("draw")),
                _optional_float(result_probs.get("team_b_win")),
            ),
        )


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CatalogIntegrityError(f"Catalog source is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise CatalogIntegrityError(f"Catalog source must be a JSON object: {path}")
    return value


def _record_id(payload: dict[str, Any], record_type: str, path: Path) -> str:
    if record_type == "prediction_snapshot":
        return _required_text(payload.get("snapshot_id"), "snapshot_id", path)
    if record_type == "ft90_result_archive":
        snapshot_id = _required_text(payload.get("snapshot_id"), "result snapshot_id", path)
        fixture_key = _required_text(payload.get("fixture_key"), "result fixture_key", path)
        return f"{snapshot_id}__{fixture_key}"
    if record_type == "prediction_archive_evaluation":
        return _required_text(payload.get("evaluation_id"), "evaluation_id", path)
    return path.name


def _required_text(value: object, label: str, path: Path) -> str:
    if not isinstance(value, str) or not value:
        raise CatalogIntegrityError(f"Missing {label} in catalog source: {path}")
    return value


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
