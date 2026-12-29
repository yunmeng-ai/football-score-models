from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DailyCycleProfile:
    """Declared sources and lifecycle limits for one independently verified automation path."""

    adapter_key: str
    fixture_provider: str
    result_provider: str
    market_provider: str
    horizon_hours: int
    status: str


@dataclass(frozen=True)
class CompetitionProfile:
    profile_id: str
    display_name: str
    team_type: str
    result_scope: str
    allowed_training_competitions: frozenset[str]
    allowed_feature_sources: frozenset[str]
    required_match_fields: frozenset[str]
    daily_cycle: DailyCycleProfile | None


def load_competition_profiles(path: str | Path | None = None) -> dict[str, CompetitionProfile]:
    profile_path = Path(path) if path is not None else _default_profile_path()
    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported competition profile schema version.")

    profiles: dict[str, CompetitionProfile] = {}
    for raw_profile in payload.get("profiles", []):
        profile = CompetitionProfile(
            profile_id=_required_string(raw_profile, "profile_id"),
            display_name=_required_string(raw_profile, "display_name"),
            team_type=_required_string(raw_profile, "team_type"),
            result_scope=_required_string(raw_profile, "result_scope"),
            allowed_training_competitions=_string_set(
                raw_profile, "allowed_training_competitions"
            ),
            allowed_feature_sources=_string_set(raw_profile, "allowed_feature_sources"),
            required_match_fields=_string_set(raw_profile, "required_match_fields"),
            daily_cycle=_daily_cycle_profile(raw_profile),
        )
        if profile.profile_id in profiles:
            raise ValueError(f"Duplicate competition profile: {profile.profile_id}")
        if profile.profile_id not in profile.allowed_training_competitions:
            raise ValueError(
                f"Profile {profile.profile_id} must allow its own training competition."
            )
        profiles[profile.profile_id] = profile

    if not profiles:
        raise ValueError("At least one competition profile is required.")
    return profiles


def load_competition_profile(
    profile_id: str, path: str | Path | None = None
) -> CompetitionProfile:
    try:
        return load_competition_profiles(path)[profile_id]
    except KeyError as exc:
        raise ValueError(f"Unknown competition profile: {profile_id}") from exc


def daily_cycle_capabilities(path: str | Path | None = None) -> dict[str, dict[str, object]]:
    """Return GUI-safe lifecycle availability without claiming unverified profiles are runnable."""
    capabilities: dict[str, dict[str, object]] = {}
    for profile_id, profile in load_competition_profiles(path).items():
        cycle = profile.daily_cycle
        if cycle is None:
            capabilities[profile_id] = {
                "status": "not_configured",
                "reason": "No isolated fixture/result adapter and acceptance record are configured.",
            }
            continue
        capabilities[profile_id] = {
            "status": cycle.status,
            "adapter_key": cycle.adapter_key,
            "fixture_provider": cycle.fixture_provider,
            "result_provider": cycle.result_provider,
            "market_provider": cycle.market_provider,
            "horizon_hours": cycle.horizon_hours,
        }
    return capabilities


def _default_profile_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "competition_profiles.json"


def _daily_cycle_profile(payload: dict[str, object]) -> DailyCycleProfile | None:
    raw_cycle = payload.get("daily_cycle")
    if raw_cycle is None:
        return None
    if not isinstance(raw_cycle, dict):
        raise ValueError("Competition profile field 'daily_cycle' must be an object when configured.")
    horizon_hours = raw_cycle.get("horizon_hours")
    if not isinstance(horizon_hours, int) or isinstance(horizon_hours, bool) or horizon_hours != 72:
        raise ValueError("Competition daily_cycle horizon_hours must be the fixed 72-hour window.")
    status = _required_string(raw_cycle, "status")
    if status != "enabled":
        raise ValueError("Competition daily_cycle status must be 'enabled'.")
    return DailyCycleProfile(
        adapter_key=_required_string(raw_cycle, "adapter_key"),
        fixture_provider=_required_string(raw_cycle, "fixture_provider"),
        result_provider=_required_string(raw_cycle, "result_provider"),
        market_provider=_required_string(raw_cycle, "market_provider"),
        horizon_hours=horizon_hours,
        status=status,
    )


def _required_string(payload: dict[str, object], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Competition profile field {field_name!r} must be a non-empty string.")
    return value.strip()


def _string_set(payload: dict[str, object], field_name: str) -> frozenset[str]:
    value = payload.get(field_name)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Competition profile field {field_name!r} must be a non-empty list.")
    items = frozenset(item.strip() for item in value if isinstance(item, str) and item.strip())
    if not items or len(items) != len(value):
        raise ValueError(f"Competition profile field {field_name!r} must contain strings only.")
    return items
