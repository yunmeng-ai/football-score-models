from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
import mimetypes
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from .catalog import query_local_catalog, sync_local_catalog
from .lifecycle import LifecycleVerificationError, build_lifecycle_status, verify_training_update


GUI_STATIC_DIR = Path(__file__).with_name("gui")
DEFAULT_TEAM_DISPLAY_NAMES_PATH = GUI_STATIC_DIR / "team_display_names.json"
MAX_ACTION_REQUEST_BYTES = 2_048


@dataclass(frozen=True)
class GuiActionPaths:
    """Project-local locations used by the guarded competition-specific lifecycle actions."""

    data_root: Path
    archive_dir: Path
    cycle_dir: Path
    close_dir: Path
    reconciliation_dir: Path
    lifecycle_dir: Path
    monitor_dir: Path
    status_dir: Path
    curated_dir: Path
    fixture_sources_dir: Path

    @classmethod
    def from_data_root(cls, data_root: Path) -> "GuiActionPaths":
        root = data_root.resolve()
        return cls(
            data_root=root,
            archive_dir=root / "prediction_archive",
            cycle_dir=root / "cycles",
            close_dir=root / "cycle_closures",
            reconciliation_dir=root / "reconciliation",
            lifecycle_dir=root / "lifecycle",
            monitor_dir=root / "performance_monitor",
            status_dir=root / "lifecycle_status",
            curated_dir=root / "curated",
            fixture_sources_dir=root / "fixture_sources",
        )


class CatalogGuiServer(ThreadingHTTPServer):
    """Local catalog server with guarded, competition-specific lifecycle actions."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        database_path: Path,
        team_display_names: dict[str, dict[str, str]],
        experiments_dir: Path | None,
        action_paths: GuiActionPaths,
        action_proxy_url: str | None,
        action_timeout_seconds: float,
    ) -> None:
        self.database_path = database_path
        self.team_display_names = team_display_names
        self.experiments_dir = experiments_dir
        self.action_paths = action_paths
        self.action_proxy_url = action_proxy_url
        self.action_timeout_seconds = action_timeout_seconds
        self.action_lock = threading.Lock()
        super().__init__(server_address, CatalogGuiRequestHandler)


class CatalogGuiRequestHandler(BaseHTTPRequestHandler):
    server: CatalogGuiServer

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._write_json(HTTPStatus.OK, {"status": "ok"})
            return
        if parsed.path == "/api/catalog":
            self._handle_catalog_query(parsed.query)
            return
        if parsed.path == "/api/experiments":
            self._handle_experiment_query()
            return
        if parsed.path == "/":
            self._serve_static_file(GUI_STATIC_DIR / "index.html")
            return
        if parsed.path.startswith("/assets/"):
            self._serve_requested_asset(parsed.path.removeprefix("/assets/"))
            return
        self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if not _is_loopback_address(self.client_address[0]):
            self._write_json(HTTPStatus.FORBIDDEN, {"error": "local_client_required"})
            return
        try:
            payload = self._read_action_payload()
        except ValueError as error:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_action_request", "detail": str(error)})
            return
        if payload:
            self._write_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "invalid_action_request",
                    "detail": "Action requests must use an empty JSON object.",
                },
            )
            return

        request_path = urlparse(self.path).path
        try:
            with self.server.action_lock:
                if request_path == "/api/actions/close-k1-cycles":
                    status, response = _close_k1_cycles_from_gui(self.server)
                elif request_path == "/api/actions/reconcile-brazil-serie-a-results":
                    status, response = _reconcile_brazil_serie_a_results_from_gui(self.server)
                elif request_path == "/api/actions/reconcile-pending-results":
                    status, response = _reconcile_pending_results_from_gui(self.server)
                elif request_path == "/api/actions/verify-training-updates":
                    status, response = _verify_training_updates_from_gui(self.server)
                else:
                    self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
        except (LifecycleVerificationError, ValueError, FileNotFoundError, OSError) as error:
            self._write_json(HTTPStatus.CONFLICT, {"error": "action_not_ready", "detail": str(error)})
            return
        self._write_json(status, response)

    def do_PUT(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._write_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "read_only"})

    def do_DELETE(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._write_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "read_only"})

    def log_message(self, format: str, *args: object) -> None:
        """Keep local GUI requests from polluting the command output."""

    def _handle_catalog_query(self, query: str) -> None:
        try:
            values = parse_qs(query, keep_blank_values=True)
            competition_id = _query_value(values, "competition_id")
            lifecycle_status = _query_value(values, "lifecycle_status")
            payload = query_local_catalog(
                database_path=self.server.database_path,
                competition_id=competition_id,
                lifecycle_status=lifecycle_status,
            )
            fixtures = payload.get("fixtures")
            if isinstance(fixtures, list):
                current_fixtures = _latest_snapshot_per_fixture(fixtures)
                payload["fixtures"] = _filter_future_fixtures_to_active_sources(
                    current_fixtures,
                    self.server.action_paths.fixture_sources_dir,
                    now_utc=datetime.now(timezone.utc),
                )
            _apply_team_display_names(payload, self.server.team_display_names)
        except (ValueError, FileNotFoundError) as error:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(error)})
            return
        self._write_json(HTTPStatus.OK, payload)

    def _handle_experiment_query(self) -> None:
        try:
            payload = {"experiments": _read_experiment_archives(self.server.experiments_dir)}
            _filter_experiment_predictions_to_active_sources(
                payload,
                self.server.action_paths.fixture_sources_dir,
                now_utc=datetime.now(timezone.utc),
            )
            _apply_experiment_team_display_names(payload, self.server.team_display_names)
        except (ValueError, FileNotFoundError) as error:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(error)})
            return
        self._write_json(HTTPStatus.OK, payload)

    def _serve_requested_asset(self, requested_path: str) -> None:
        candidate = (GUI_STATIC_DIR / requested_path).resolve()
        static_dir = GUI_STATIC_DIR.resolve()
        if not candidate.is_relative_to(static_dir):
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        if not candidate.is_file():
            candidate = (GUI_STATIC_DIR / "assets" / requested_path).resolve()
            if not candidate.is_relative_to(static_dir):
                self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                return
        self._serve_static_file(candidate)

    def _serve_static_file(self, path: Path) -> None:
        if not path.is_file():
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_action_payload(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Content-Length is required for action requests.")
        try:
            content_length = int(raw_length)
        except ValueError as error:
            raise ValueError("Content-Length must be an integer.") from error
        if content_length < 0 or content_length > MAX_ACTION_REQUEST_BYTES:
            raise ValueError(f"Action request body must be between 0 and {MAX_ACTION_REQUEST_BYTES} bytes.")
        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Action request body must be valid UTF-8 JSON.") from error
        if not isinstance(payload, dict):
            raise ValueError("Action request JSON must be an object.")
        return payload

    def _write_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def create_gui_server(
    *,
    database_path: str | Path,
    team_display_names_path: str | Path | None = None,
    experiments_dir: str | Path | None = None,
    action_data_root: str | Path | None = None,
    action_proxy_url: str | None = None,
    action_timeout_seconds: float = 20.0,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> CatalogGuiServer:
    """Create the local-only GUI server and its guarded project-local actions."""
    database = Path(database_path).resolve()
    if not database.is_file():
        raise FileNotFoundError(f"Catalog database does not exist: {database}")
    if not GUI_STATIC_DIR.is_dir():
        raise FileNotFoundError(f"GUI static directory does not exist: {GUI_STATIC_DIR}")
    if port < 0 or port > 65535:
        raise ValueError("port must be between 0 and 65535.")
    if not _is_loopback_host(host):
        raise ValueError("GUI actions require a loopback host such as 127.0.0.1 or ::1.")
    if action_timeout_seconds <= 0:
        raise ValueError("action_timeout_seconds must be greater than zero.")
    display_names = _load_team_display_names(
        DEFAULT_TEAM_DISPLAY_NAMES_PATH if team_display_names_path is None else Path(team_display_names_path)
    )
    experiment_root = Path(experiments_dir).resolve() if experiments_dir is not None else None
    if experiment_root is not None and not experiment_root.is_dir():
        raise FileNotFoundError(f"Experiment archive directory does not exist: {experiment_root}")
    default_data_root = database.parent.parent if database.parent.name == "catalog" else database.parent
    paths = GuiActionPaths.from_data_root(
        default_data_root if action_data_root is None else Path(action_data_root)
    )
    proxy_url = action_proxy_url.strip() if action_proxy_url is not None else None
    return CatalogGuiServer(
        (host, port),
        database,
        display_names,
        experiment_root,
        paths,
        proxy_url or None,
        action_timeout_seconds,
    )


def serve_gui(
    *,
    database_path: str | Path,
    team_display_names_path: str | Path | None = None,
    experiments_dir: str | Path | None = None,
    action_data_root: str | Path | None = None,
    action_proxy_url: str | None = None,
    action_timeout_seconds: float = 20.0,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Serve the local GUI until interrupted."""
    server = create_gui_server(
        database_path=database_path,
        team_display_names_path=team_display_names_path,
        experiments_dir=experiments_dir,
        action_data_root=action_data_root,
        action_proxy_url=action_proxy_url,
        action_timeout_seconds=action_timeout_seconds,
        host=host,
        port=port,
    )
    print(f"http://{host}:{server.server_port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_loopback_address(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


def _close_k1_cycles_from_gui(server: CatalogGuiServer) -> tuple[HTTPStatus, dict[str, Any]]:
    pending_snapshot_ids = _snapshot_ids_with_lifecycle_status(
        server.database_path,
        "k_league_1",
        "waiting_for_ft90_results",
    )
    if not pending_snapshot_ids:
        return HTTPStatus.CONFLICT, {
            "error": "no_pending_k1_result_acceptance",
            "detail": "当前没有等待官方 FT90 赛果的韩职 K1 预测快照。",
        }

    from . import cli

    due_cycles = cli._due_k1_cycle_manifests(
        server.action_paths.cycle_dir,
        due_before=datetime.now(timezone.utc),
    )
    selected_cycles = [
        path
        for path in due_cycles
        if _cycle_snapshot_id(path) in pending_snapshot_ids
    ]
    if not selected_cycles:
        return HTTPStatus.CONFLICT, {
            "error": "no_due_k1_result_acceptance",
            "detail": "待验收的韩职 K1 比赛尚未到官方 FT90 赛果查询时点。",
        }

    action_id = _new_gui_action_id("close")
    outcomes: list[dict[str, Any]] = []
    for index, cycle_path in enumerate(selected_cycles, start=1):
        snapshot_id = _cycle_snapshot_id(cycle_path)
        close_id = f"{action_id}-{index}"
        try:
            cli._close_k1_cycle(
                argparse.Namespace(
                    cycle_manifest=str(cycle_path),
                    close_dir=str(server.action_paths.close_dir),
                    close_id=close_id,
                    timeout_seconds=server.action_timeout_seconds,
                    proxy_url=server.action_proxy_url,
                )
            )
        except (ValueError, FileNotFoundError, OSError) as error:
            outcomes.append(
                {
                    "snapshot_id": snapshot_id,
                    "status": "failed",
                    "detail": str(error),
                }
            )
            continue
        outcomes.append(_close_outcome(server.action_paths.close_dir, close_id, snapshot_id))

    refresh = _refresh_lifecycle_and_catalog(server, ["k_league_1"], action_id)
    return HTTPStatus.OK, {
        "action": "close_k1_cycles",
        "outcomes": outcomes,
        "lifecycle_refresh": refresh,
    }


def _reconcile_brazil_serie_a_results_from_gui(
    server: CatalogGuiServer,
) -> tuple[HTTPStatus, dict[str, Any]]:
    """Use the complete ESPN result path for every eligible Brazilian Serie A snapshot."""
    pending_snapshot_ids = _snapshot_ids_with_lifecycle_status(
        server.database_path,
        "brazil_serie_a",
        "waiting_for_ft90_results",
    )
    if not pending_snapshot_ids:
        return HTTPStatus.CONFLICT, {
            "error": "no_pending_brazil_serie_a_result_acceptance",
            "detail": "当前没有等待 ESPN FT90 赛果的巴甲预测快照。",
        }

    from . import cli

    action_id = _new_gui_action_id("brazil-results")
    started_at = datetime.now(timezone.utc)
    output_path = (
        server.action_paths.curated_dir
        / "brazil_serie_a"
        / f"matches_2023_to_{started_at.date().isoformat()}-{action_id}.csv"
    )
    reconciliation_id = f"{action_id}-reconcile"
    reconciliation_path = (
        server.action_paths.reconciliation_dir
        / "brazil_serie_a"
        / f"{reconciliation_id}.json"
    )
    cli._reconcile_brazil_serie_a_results(
        argparse.Namespace(
            years=list(range(2023, started_at.year + 1)),
            raw_dir=str(server.action_paths.data_root / "raw" / "brazil_serie_a" / "espn"),
            capture_id=None,
            output=str(output_path),
            manifest=None,
            workers=4,
            timeout_seconds=server.action_timeout_seconds,
            retries=3,
            proxy_url=server.action_proxy_url,
            offline=False,
            archive_dir=str(server.action_paths.archive_dir),
            lifecycle_dir=str(server.action_paths.lifecycle_dir),
            close_dir=str(server.action_paths.reconciliation_dir),
            reconciliation_id=reconciliation_id,
        )
    )
    record = _read_json_object(reconciliation_path, "Brazilian Serie A GUI reconciliation")
    summary = record.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Brazilian Serie A reconciliation did not produce a summary.")

    refresh = _refresh_lifecycle_and_catalog(server, ["brazil_serie_a"], action_id)
    return HTTPStatus.OK, {
        "action": "reconcile_brazil_serie_a_results",
        "pending_snapshot_count": len(pending_snapshot_ids),
        "reconciliation": {
            "path": str(reconciliation_path.resolve()),
            "training_candidate_path": str(output_path.resolve()),
        },
        "summary": summary,
        "lifecycle_refresh": refresh,
    }


def _reconcile_pending_results_from_gui(server: CatalogGuiServer) -> tuple[HTTPStatus, dict[str, Any]]:
    """Run each available result adapter once while preserving competition-specific sources."""
    pending_by_competition = _snapshot_ids_by_lifecycle_status(
        server.database_path,
        "waiting_for_ft90_results",
    )
    supported_profiles = ("k_league_1", "brazil_serie_a")
    if not any(pending_by_competition.get(profile_id) for profile_id in supported_profiles):
        return HTTPStatus.CONFLICT, {
            "error": "no_pending_result_acceptance",
            "detail": "当前没有可由已配置赛事适配器处理的待验收预测快照。",
        }

    actions = {
        "k_league_1": _close_k1_cycles_from_gui,
        "brazil_serie_a": _reconcile_brazil_serie_a_results_from_gui,
    }
    outcomes: list[dict[str, Any]] = []
    completed_count = 0
    for profile_id in supported_profiles:
        pending_count = len(pending_by_competition.get(profile_id, set()))
        if not pending_count:
            continue
        try:
            status, response = actions[profile_id](server)
        except (LifecycleVerificationError, ValueError, FileNotFoundError, OSError) as error:
            outcomes.append(
                {
                    "competition_id": profile_id,
                    "pending_snapshot_count": pending_count,
                    "status": "failed",
                    "detail": str(error),
                }
            )
            continue
        if status == HTTPStatus.OK:
            completed_count += 1
            outcomes.append(
                {
                    "competition_id": profile_id,
                    "pending_snapshot_count": pending_count,
                    "status": "completed",
                    "summary": response.get("summary"),
                }
            )
        else:
            outcomes.append(
                {
                    "competition_id": profile_id,
                    "pending_snapshot_count": pending_count,
                    "status": "not_ready",
                    "detail": response.get("detail", "当前赛果尚不能验收。"),
                }
            )

    if completed_count == 0:
        return HTTPStatus.CONFLICT, {
            "error": "pending_result_acceptance_not_ready",
            "detail": "已检查待验收赛事，但官方赛果尚未全部就绪或数据源暂不可用。",
            "outcomes": outcomes,
        }
    return HTTPStatus.OK, {
        "action": "reconcile_pending_results",
        "outcomes": outcomes,
    }


def _verify_training_updates_from_gui(
    server: CatalogGuiServer,
) -> tuple[HTTPStatus, dict[str, Any]]:
    pending_by_competition = _snapshot_ids_by_lifecycle_status(
        server.database_path,
        "waiting_for_official_training_update",
    )
    if not pending_by_competition:
        return HTTPStatus.CONFLICT, {
            "error": "no_pending_training_update",
            "detail": "当前没有等待训练更新核验的预测快照。",
        }

    outcomes: list[dict[str, Any]] = []
    verified_count = 0
    refreshed_profiles: list[str] = []
    for profile_id, snapshot_ids in sorted(pending_by_competition.items()):
        matches_paths = _curated_matches_paths(server.action_paths.curated_dir, profile_id)
        evaluations = _evaluations_for_snapshots(
            server.action_paths.archive_dir,
            profile_id,
            snapshot_ids,
        )
        if not matches_paths:
            for snapshot_id, _, evaluation_id in evaluations:
                outcomes.append(
                    {
                        "competition_id": profile_id,
                        "snapshot_id": snapshot_id,
                        "evaluation_id": evaluation_id,
                        "status": "training_data_not_ready",
                        "detail": "尚未找到可核验的官方训练 CSV；不会从赛果档案生成训练数据。",
                    }
                )
                continue
            if not evaluations:
                outcomes.append(
                    {
                        "competition_id": profile_id,
                        "status": "evaluation_not_ready",
                        "detail": "生命周期状态等待训练更新，但未找到对应的预测档案验收报告。",
                    }
                )
            continue
        if not evaluations:
            outcomes.append(
                {
                    "competition_id": profile_id,
                    "status": "evaluation_not_ready",
                    "detail": "生命周期状态等待训练更新，但未找到对应的预测档案验收报告。",
                }
            )
            continue
        for snapshot_id, evaluation_path, evaluation_id in evaluations:
            checkpoint_path = (
                server.action_paths.lifecycle_dir
                / profile_id
                / f"{evaluation_id}-training-update.json"
            )
            candidate_errors: list[str] = []
            for matches_path in matches_paths:
                try:
                    checkpoint = verify_training_update(
                        profile_id=profile_id,
                        evaluation_path=evaluation_path,
                        matches_path=matches_path,
                        output_path=checkpoint_path,
                    )
                except (LifecycleVerificationError, ValueError, FileNotFoundError) as error:
                    candidate_errors.append(f"{matches_path.name}: {error}")
                    continue
                except FileExistsError as error:
                    candidate_errors.append(f"{matches_path.name}: {error}")
                    continue
                outcomes.append(
                    {
                        "competition_id": profile_id,
                        "snapshot_id": snapshot_id,
                        "evaluation_id": evaluation_id,
                        "status": "verified",
                        "matches_path": str(matches_path.resolve()),
                        "verified_fixture_count": checkpoint["verified_evaluated_fixture_count"],
                    }
                )
                verified_count += 1
                refreshed_profiles.append(profile_id)
                break
            else:
                outcomes.append(
                    {
                        "competition_id": profile_id,
                        "snapshot_id": snapshot_id,
                        "evaluation_id": evaluation_id,
                        "status": "training_data_not_ready",
                        "detail": "；".join(candidate_errors),
                    }
                )

    if verified_count == 0:
        return HTTPStatus.CONFLICT, {
            "error": "training_data_not_ready",
            "detail": "现有训练 CSV 尚未同时包含对应的官方 FT90 赛果。",
            "outcomes": outcomes,
        }
    action_id = _new_gui_action_id("training")
    refresh = _refresh_lifecycle_and_catalog(server, sorted(set(refreshed_profiles)), action_id)
    return HTTPStatus.OK, {
        "action": "verify_training_updates",
        "outcomes": outcomes,
        "lifecycle_refresh": refresh,
    }


def _snapshot_ids_with_lifecycle_status(
    database_path: Path,
    competition_id: str,
    lifecycle_status: str,
) -> set[str]:
    return _snapshot_ids_by_lifecycle_status(database_path, lifecycle_status).get(competition_id, set())


def _snapshot_ids_by_lifecycle_status(
    database_path: Path,
    lifecycle_status: str,
) -> dict[str, set[str]]:
    payload = query_local_catalog(database_path=database_path)
    fixtures = payload.get("fixtures")
    if not isinstance(fixtures, list):
        return {}
    by_competition: dict[str, set[str]] = {}
    for fixture in fixtures:
        if not isinstance(fixture, dict) or not isinstance(fixture.get("snapshot"), dict):
            continue
        competition_id = fixture.get("competition_id")
        snapshot_id = fixture["snapshot"].get("snapshot_id")
        lifecycle = fixture.get("lifecycle")
        if (
            not isinstance(competition_id, str)
            or not isinstance(snapshot_id, str)
            or not isinstance(lifecycle, dict)
            or lifecycle.get("status") != lifecycle_status
        ):
            continue
        by_competition.setdefault(competition_id, set()).add(snapshot_id)
    return by_competition


def _cycle_snapshot_id(cycle_path: Path) -> str:
    cycle = _read_json_object(cycle_path, "K League 1 cycle manifest")
    if cycle.get("schema_version") != 1 or cycle.get("record_type") != "k_league_1_capture_cycle":
        raise ValueError(f"Unsupported K League 1 cycle manifest: {cycle_path}")
    formal_snapshot = cycle.get("formal_snapshot")
    if not isinstance(formal_snapshot, dict):
        raise ValueError(f"K League 1 cycle has no formal snapshot: {cycle_path}")
    snapshot_id = formal_snapshot.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise ValueError(f"K League 1 cycle has no formal snapshot ID: {cycle_path}")
    return snapshot_id


def _close_outcome(close_dir: Path, close_id: str, snapshot_id: str) -> dict[str, Any]:
    close_path = close_dir / "k_league_1" / f"{close_id}.json"
    if not close_path.is_file():
        return {"snapshot_id": snapshot_id, "status": "invoked"}
    close = _read_json_object(close_path, "K League 1 close record")
    pending = close.get("pending_fixtures")
    evaluation = close.get("evaluation")
    if isinstance(pending, list) and pending:
        return {
            "snapshot_id": snapshot_id,
            "status": "waiting_for_official_ft90",
            "pending_fixture_count": len(pending),
        }
    if isinstance(evaluation, dict) and evaluation.get("status") == "completed":
        return {"snapshot_id": snapshot_id, "status": "evaluated"}
    return {"snapshot_id": snapshot_id, "status": "official_results_archived"}


def _curated_matches_paths(curated_dir: Path, profile_id: str) -> list[Path]:
    root = curated_dir / profile_id
    if not root.is_dir():
        return []
    return sorted(
        root.glob("matches*.csv"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )


def _evaluations_for_snapshots(
    archive_dir: Path,
    profile_id: str,
    snapshot_ids: set[str],
) -> list[tuple[str, Path, str]]:
    root = archive_dir / profile_id / "evaluations"
    if not root.is_dir():
        return []
    found: list[tuple[str, Path, str]] = []
    for path in sorted(root.glob("*.json")):
        record = _read_json_object(path, "prediction archive evaluation")
        if (
            record.get("schema_version") != 1
            or record.get("record_type") != "prediction_archive_evaluation"
            or record.get("competition_id") != profile_id
        ):
            continue
        snapshot = record.get("snapshot")
        evaluation_id = record.get("evaluation_id")
        if not isinstance(snapshot, dict) or not isinstance(evaluation_id, str) or not evaluation_id:
            continue
        snapshot_id = snapshot.get("snapshot_id")
        if isinstance(snapshot_id, str) and snapshot_id in snapshot_ids:
            found.append((snapshot_id, path, evaluation_id))
    return found


def _refresh_lifecycle_and_catalog(
    server: CatalogGuiServer,
    profile_ids: list[str],
    action_id: str,
) -> dict[str, list[str]]:
    status_paths: list[str] = []
    for profile_id in profile_ids:
        status_path = server.action_paths.status_dir / profile_id / f"{action_id}-status.json"
        build_lifecycle_status(
            profile_id=profile_id,
            archive_dir=server.action_paths.archive_dir,
            lifecycle_dir=server.action_paths.lifecycle_dir,
            monitor_dir=server.action_paths.monitor_dir,
            output_path=status_path,
        )
        status_paths.append(str(status_path.resolve()))
    sync_local_catalog(
        database_path=server.database_path,
        archive_dir=server.action_paths.archive_dir,
        lifecycle_dir=server.action_paths.lifecycle_dir,
        monitor_dir=server.action_paths.monitor_dir,
        status_dir=server.action_paths.status_dir,
    )
    return {"status_paths": status_paths}


def _new_gui_action_id(action: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    return f"gui-{action}-{timestamp}-{uuid4().hex[:8]}"


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Missing {label}: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _query_value(values: dict[str, list[str]], name: str) -> str | None:
    entries = values.get(name)
    if entries is None:
        return None
    if len(entries) != 1:
        raise ValueError(f"{name} must occur at most once.")
    return entries[0]


def _load_team_display_names(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Team display-name configuration does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Team display-name configuration is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Team display-name configuration must be an object: {path}")
    if payload.get("schema_version") != 1 or payload.get("record_type") != "gui_team_display_names":
        raise ValueError(f"Team display-name configuration has an unsupported schema: {path}")
    teams = payload.get("teams")
    if not isinstance(teams, dict):
        raise ValueError(f"Team display-name configuration is missing teams: {path}")

    validated: dict[str, dict[str, str]] = {}
    for competition_id, names in teams.items():
        if not isinstance(competition_id, str) or not competition_id or not isinstance(names, dict):
            raise ValueError(f"Team display-name configuration has an invalid competition entry: {path}")
        validated[competition_id] = {}
        for team_id, display_name in names.items():
            if not isinstance(team_id, str) or not team_id or not isinstance(display_name, str) or not display_name:
                raise ValueError(f"Team display-name configuration has an invalid team entry: {path}")
            validated[competition_id][team_id] = display_name
    return validated


def _apply_team_display_names(
    payload: dict[str, Any],
    team_display_names: dict[str, dict[str, str]],
) -> None:
    fixtures = payload.get("fixtures")
    if not isinstance(fixtures, list):
        return
    for item in fixtures:
        if not isinstance(item, dict):
            continue
        fixture = item.get("fixture")
        competition_id = item.get("competition_id")
        if not isinstance(fixture, dict) or not isinstance(competition_id, str):
            continue
        _apply_display_names_to_fixture(fixture, competition_id, team_display_names)


def _apply_experiment_team_display_names(
    payload: dict[str, Any],
    team_display_names: dict[str, dict[str, str]],
) -> None:
    experiments = payload.get("experiments")
    if not isinstance(experiments, list):
        return
    for experiment in experiments:
        if not isinstance(experiment, dict):
            continue
        competition_id = experiment.get("competition_id")
        predictions = experiment.get("predictions")
        if not isinstance(competition_id, str) or not isinstance(predictions, list):
            continue
        for prediction in predictions:
            fixture = prediction.get("fixture") if isinstance(prediction, dict) else None
            if isinstance(fixture, dict):
                _apply_display_names_to_fixture(fixture, competition_id, team_display_names)


def _apply_display_names_to_fixture(
    fixture: dict[str, Any],
    competition_id: str,
    team_display_names: dict[str, dict[str, str]],
) -> None:
    names = team_display_names.get(competition_id, {})
    for side in ("team_a", "team_b"):
        team_id = fixture.get(f"{side}_id")
        raw_name = fixture.get(side)
        if isinstance(team_id, str) and team_id in names:
            fixture[f"{side}_display"] = names[team_id]
        elif isinstance(raw_name, str):
            fixture[f"{side}_display"] = raw_name


def _read_experiment_archives(experiments_dir: Path | None) -> list[dict[str, Any]]:
    """Read immutable observation-only experiment records without SQLite writes."""
    if experiments_dir is None:
        return []
    experiments: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted(experiments_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Experiment archive is not valid JSON: {path}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"Experiment archive must be an object: {path}")
        if payload.get("schema_version") != 1 or payload.get("record_type") != "prediction_experiment_snapshot":
            continue
        if payload.get("experiment_status") != "rejected_candidate_observation_only":
            raise ValueError(f"Experiment archive has an unsupported status: {path}")
        if payload.get("cannot_be_used_for_formal_evaluation_or_model_upgrade") not in (None, True):
            raise ValueError(f"Experiment archive has an unsafe formal-use flag: {path}")
        competition_id = payload.get("competition_id")
        experiment_id = payload.get("experiment_id")
        predictions = payload.get("predictions")
        if not isinstance(competition_id, str) or not competition_id:
            raise ValueError(f"Experiment archive is missing competition_id: {path}")
        if not isinstance(experiment_id, str) or not experiment_id:
            raise ValueError(f"Experiment archive is missing experiment_id: {path}")
        if not isinstance(predictions, list):
            raise ValueError(f"Experiment archive is missing predictions: {path}")
        identity = (competition_id, experiment_id)
        if identity in seen:
            raise ValueError(f"Duplicate experiment archive identity: {competition_id}/{experiment_id}")
        seen.add(identity)
        payload["source_path"] = str(path.resolve())
        payload["source_sha256"] = _sha256_file(path)
        experiments.append(payload)
    return sorted(
        experiments,
        key=lambda item: (
            str(item.get("created_at_utc", "")),
            str(item.get("competition_id", "")),
            str(item.get("experiment_id", "")),
        ),
        reverse=True,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _latest_snapshot_per_fixture(fixtures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the newest immutable snapshot in the GUI's current-fixture view."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    unkeyed: list[dict[str, Any]] = []
    for fixture in fixtures:
        competition_id = fixture.get("competition_id")
        fixture_key = fixture.get("fixture_key")
        if not isinstance(competition_id, str) or not isinstance(fixture_key, str):
            unkeyed.append(fixture)
            continue
        identity = (competition_id, fixture_key)
        previous = latest.get(identity)
        if previous is None or _snapshot_order_key(fixture) > _snapshot_order_key(previous):
            latest[identity] = fixture
    return [*latest.values(), *unkeyed]


def _snapshot_order_key(fixture: dict[str, Any]) -> tuple[str, str, str]:
    snapshot = fixture.get("snapshot")
    if not isinstance(snapshot, dict):
        return ("", "", "")
    created_at_utc = snapshot.get("created_at_utc")
    snapshot_id = snapshot.get("snapshot_id")
    source_path = snapshot.get("source_path")
    return (
        created_at_utc if isinstance(created_at_utc, str) else "",
        snapshot_id if isinstance(snapshot_id, str) else "",
        source_path if isinstance(source_path, str) else "",
    )


@dataclass(frozen=True)
class ActiveFixtureCapture:
    """The most recent verified pre-match fixture set for one competition."""

    captured_at_utc: datetime
    fixture_identities: frozenset[tuple[str, str, str]]


def _filter_future_fixtures_to_active_sources(
    fixtures: list[dict[str, Any]],
    fixture_sources_dir: Path,
    *,
    now_utc: datetime,
) -> list[dict[str, Any]]:
    """Hide superseded future predictions without mutating immutable archives.

    A current official capture defines which not-yet-started fixtures are eligible
    for display. Historical fixtures and fixtures without a valid active capture
    remain visible so audit and result-acceptance workflows are never discarded.
    """
    active_captures = _latest_active_fixture_captures(fixture_sources_dir)
    visible: list[dict[str, Any]] = []
    for item in fixtures:
        competition_id = item.get("competition_id")
        capture = active_captures.get(competition_id) if isinstance(competition_id, str) else None
        kickoff_utc = _catalog_fixture_kickoff(item)
        identity = _catalog_fixture_identity(item)
        if (
            capture is not None
            and kickoff_utc is not None
            and kickoff_utc > now_utc
            and identity is not None
            and identity not in capture.fixture_identities
        ):
            continue
        visible.append(item)
    return visible


def _filter_experiment_predictions_to_active_sources(
    payload: dict[str, Any],
    fixture_sources_dir: Path,
    *,
    now_utc: datetime,
) -> None:
    """Apply the current-fixture rule to observation-only predictions too."""
    experiments = payload.get("experiments")
    if not isinstance(experiments, list):
        return
    active_captures = _latest_active_fixture_captures(fixture_sources_dir)
    for experiment in experiments:
        if not isinstance(experiment, dict):
            continue
        competition_id = experiment.get("competition_id")
        predictions = experiment.get("predictions")
        capture = active_captures.get(competition_id) if isinstance(competition_id, str) else None
        if capture is None or not isinstance(predictions, list):
            continue
        visible_predictions: list[dict[str, Any]] = []
        for prediction in predictions:
            if not isinstance(prediction, dict):
                continue
            item = {"competition_id": competition_id, "fixture": prediction.get("fixture")}
            kickoff_utc = _catalog_fixture_kickoff(item)
            identity = _catalog_fixture_identity(item)
            if (
                kickoff_utc is not None
                and kickoff_utc > now_utc
                and identity is not None
                and identity not in capture.fixture_identities
            ):
                continue
            visible_predictions.append(prediction)
        experiment["predictions"] = visible_predictions
    _keep_latest_experiment_prediction_per_fixture(payload)


def _keep_latest_experiment_prediction_per_fixture(payload: dict[str, Any]) -> None:
    """Keep one observation record per fixture, matching the formal GUI view."""
    experiments = payload.get("experiments")
    if not isinstance(experiments, list):
        return
    latest: dict[tuple[str, tuple[str, str, str]], tuple[tuple[str, str, str], int, int]] = {}
    for experiment_index, experiment in enumerate(experiments):
        if not isinstance(experiment, dict):
            continue
        competition_id = experiment.get("competition_id")
        predictions = experiment.get("predictions")
        if not isinstance(competition_id, str) or not isinstance(predictions, list):
            continue
        order_key = _experiment_order_key(experiment)
        for prediction_index, prediction in enumerate(predictions):
            fixture = prediction.get("fixture") if isinstance(prediction, dict) else None
            identity = _source_fixture_identity(fixture) if isinstance(fixture, dict) else None
            if identity is None:
                continue
            key = (competition_id, identity)
            prior = latest.get(key)
            if prior is None or order_key > prior[0]:
                latest[key] = (order_key, experiment_index, prediction_index)

    retained_indices: dict[int, set[int]] = {}
    for _, experiment_index, prediction_index in latest.values():
        retained_indices.setdefault(experiment_index, set()).add(prediction_index)
    kept_experiments: list[dict[str, Any]] = []
    for experiment_index, experiment in enumerate(experiments):
        if not isinstance(experiment, dict):
            continue
        predictions = experiment.get("predictions")
        if not isinstance(predictions, list):
            continue
        retained = retained_indices.get(experiment_index)
        if retained is None:
            # Fixtures without a safe identity retain their original audit visibility.
            if any(not isinstance(prediction, dict) for prediction in predictions):
                kept_experiments.append(experiment)
            continue
        experiment["predictions"] = [
            prediction for prediction_index, prediction in enumerate(predictions) if prediction_index in retained
        ]
        if experiment["predictions"]:
            kept_experiments.append(experiment)
    payload["experiments"] = kept_experiments


def _experiment_order_key(experiment: dict[str, Any]) -> tuple[str, str, str]:
    created_at_utc = experiment.get("created_at_utc")
    experiment_id = experiment.get("experiment_id")
    source_path = experiment.get("source_path")
    return (
        created_at_utc if isinstance(created_at_utc, str) else "",
        experiment_id if isinstance(experiment_id, str) else "",
        source_path if isinstance(source_path, str) else "",
    )


def _latest_active_fixture_captures(
    fixture_sources_dir: Path,
) -> dict[str, ActiveFixtureCapture]:
    if not fixture_sources_dir.is_dir():
        return {}
    latest: dict[str, tuple[datetime, str, ActiveFixtureCapture]] = {}
    for manifest_path in sorted(fixture_sources_dir.rglob("manifest.json")):
        capture = _read_active_fixture_capture(manifest_path)
        if capture is None:
            continue
        payload = _read_json_object(manifest_path, "fixture source manifest")
        competition_id = payload.get("competition_id")
        if not isinstance(competition_id, str) or not competition_id:
            continue
        sort_key = (capture.captured_at_utc, str(manifest_path.resolve()), capture)
        previous = latest.get(competition_id)
        if previous is None or sort_key[:2] > previous[:2]:
            latest[competition_id] = sort_key
    return {competition_id: entry[2] for competition_id, entry in latest.items()}


def _read_active_fixture_capture(manifest_path: Path) -> ActiveFixtureCapture | None:
    """Read a valid capture manifest, ignoring incomplete or legacy source folders."""
    try:
        payload = _read_json_object(manifest_path, "fixture source manifest")
    except ValueError:
        return None
    if payload.get("schema_version") not in {1, 2} or payload.get("record_type") != "upcoming_fixture_capture":
        return None
    competition_id = payload.get("competition_id")
    captured_at = payload.get("captured_at_utc")
    artifacts = payload.get("artifacts")
    if (
        not isinstance(competition_id, str)
        or not competition_id
        or not isinstance(captured_at, str)
        or not isinstance(artifacts, dict)
    ):
        return None
    try:
        captured_at_utc = _parse_utc_timestamp(captured_at)
    except ValueError:
        return None
    fixture_artifact = artifacts.get("fixtures_csv")
    if not isinstance(fixture_artifact, dict):
        return None
    relative_path = fixture_artifact.get("path")
    expected_sha256 = fixture_artifact.get("sha256")
    if not isinstance(relative_path, str) or not isinstance(expected_sha256, str):
        return None
    fixture_path = (manifest_path.parent / relative_path).resolve()
    if not fixture_path.is_relative_to(manifest_path.parent.resolve()) or not fixture_path.is_file():
        return None
    if _sha256_file(fixture_path) != expected_sha256:
        return None
    try:
        with fixture_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    identities: set[tuple[str, str, str]] = set()
    for row in rows:
        if row.get("competition_id") != competition_id:
            return None
        identity = _source_fixture_identity(row)
        if identity is None or identity in identities:
            return None
        identities.add(identity)
    coverage = payload.get("coverage")
    accepted_count = coverage.get("accepted_fixture_count") if isinstance(coverage, dict) else None
    if not isinstance(accepted_count, int) or accepted_count != len(identities):
        return None
    return ActiveFixtureCapture(
        captured_at_utc=captured_at_utc,
        fixture_identities=frozenset(identities),
    )


def _catalog_fixture_identity(item: dict[str, Any]) -> tuple[str, str, str] | None:
    fixture = item.get("fixture")
    return _source_fixture_identity(fixture) if isinstance(fixture, dict) else None


def _source_fixture_identity(fixture: dict[str, Any]) -> tuple[str, str, str] | None:
    kickoff_utc = fixture.get("kickoff_utc")
    team_a_id = fixture.get("team_a_id")
    team_b_id = fixture.get("team_b_id")
    if not all(isinstance(value, str) and value for value in (kickoff_utc, team_a_id, team_b_id)):
        return None
    try:
        normalized_kickoff = _parse_utc_timestamp(kickoff_utc).isoformat().replace("+00:00", "Z")
    except ValueError:
        return None
    return normalized_kickoff, team_a_id, team_b_id


def _catalog_fixture_kickoff(item: dict[str, Any]) -> datetime | None:
    fixture = item.get("fixture")
    kickoff_utc = fixture.get("kickoff_utc") if isinstance(fixture, dict) else None
    if not isinstance(kickoff_utc, str):
        return None
    try:
        return _parse_utc_timestamp(kickoff_utc)
    except ValueError:
        return None


def _parse_utc_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return parsed.astimezone(timezone.utc)
