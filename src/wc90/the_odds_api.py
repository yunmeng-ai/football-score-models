from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode, urlparse

from .odds_snapshots import OddsSnapshot


API_ROOT = "https://api.the-odds-api.com/v4/historical/sports"


class TheOddsApiParseError(ValueError):
    """Raised when a historical The Odds API response cannot be audited safely."""


@dataclass(frozen=True)
class ParsedHistoricalOdds:
    snapshots: list[OddsSnapshot]
    skipped_events: list[dict[str, str]]


def build_historical_odds_source_url(
    *,
    sport_key: str,
    regions: str,
    requested_at_utc: str,
) -> str:
    """Build the redacted provenance URL. The API key is never included here."""
    if not sport_key.strip():
        raise TheOddsApiParseError("sport_key is required.")
    if not regions.strip():
        raise TheOddsApiParseError("regions is required.")
    requested_at = _parse_aware_utc(requested_at_utc, "requested_at_utc")
    query = urlencode(
        {
            "regions": regions.strip(),
            "markets": "h2h",
            "oddsFormat": "decimal",
            "date": _utc_iso(requested_at),
        }
    )
    return f"{API_ROOT}/{sport_key.strip()}/odds?{query}"


def build_historical_odds_request_url(
    *,
    source_url: str,
    api_key: str,
) -> str:
    """Add an API key only to an in-memory request URL, never to a manifest."""
    if not api_key.strip():
        raise TheOddsApiParseError("The Odds API key is required.")
    separator = "&" if "?" in source_url else "?"
    return f"{source_url}{separator}{urlencode({'apiKey': api_key.strip()})}"


def parse_historical_h2h_snapshots(
    payload: object,
    *,
    competition_id: str,
    sport_key: str,
    bookmaker_key: str,
    team_aliases: dict[str, str],
    source_url: str,
    raw_payload_sha256: str,
) -> ParsedHistoricalOdds:
    if not competition_id.strip():
        raise TheOddsApiParseError("competition_id is required.")
    if not sport_key.strip() or not bookmaker_key.strip():
        raise TheOddsApiParseError("sport_key and bookmaker_key are required.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", raw_payload_sha256):
        raise TheOddsApiParseError("raw_payload_sha256 must be a SHA-256 hex digest.")
    _validate_source_url(source_url)
    if not isinstance(payload, dict):
        raise TheOddsApiParseError("The Odds API response must be a JSON object.")
    captured_at_utc = _parse_aware_utc(payload.get("timestamp"), "response timestamp")
    events = payload.get("data")
    if not isinstance(events, list):
        raise TheOddsApiParseError("The Odds API response data must be a list.")

    snapshots: list[OddsSnapshot] = []
    skipped_events: list[dict[str, str]] = []
    for event in events:
        if not isinstance(event, dict):
            raise TheOddsApiParseError("The Odds API response contains an invalid event object.")
        event_sport_key = _required_text(event.get("sport_key"), "event sport_key")
        if event_sport_key != sport_key:
            raise TheOddsApiParseError(
                f"Response sport key {event_sport_key!r} does not match requested {sport_key!r}."
            )
        event_id = _required_text(event.get("id"), "event id")
        home_team = _required_text(event.get("home_team"), "event home_team")
        away_team = _required_text(event.get("away_team"), "event away_team")
        event_record = {
            "event_id": event_id,
            "home_team": home_team,
            "away_team": away_team,
        }
        team_a_id = team_aliases.get(home_team)
        team_b_id = team_aliases.get(away_team)
        if not team_a_id or not team_b_id:
            skipped_events.append({**event_record, "reason": "team_alias_missing"})
            continue
        if team_a_id == team_b_id:
            skipped_events.append({**event_record, "reason": "team_alias_collision"})
            continue
        market = _target_h2h_market(event, bookmaker_key)
        if market is None:
            skipped_events.append({**event_record, "reason": "bookmaker_h2h_missing"})
            continue
        try:
            odds_a, odds_draw, odds_b = _extract_h2h_decimal_odds(market, home_team, away_team)
            kickoff_utc = _parse_aware_utc(event.get("commence_time"), "event commence_time")
        except TheOddsApiParseError as error:
            skipped_events.append({**event_record, "reason": str(error)})
            continue
        if captured_at_utc >= kickoff_utc:
            skipped_events.append({**event_record, "reason": "snapshot_not_pre_kickoff"})
            continue
        snapshots.append(
            OddsSnapshot(
                competition_id=competition_id.strip(),
                team_a_id=team_a_id.strip(),
                team_b_id=team_b_id.strip(),
                kickoff_utc=kickoff_utc,
                captured_at_utc=captured_at_utc,
                provider=f"the_odds_api:{bookmaker_key.strip()}",
                source_url=source_url,
                odds_a=odds_a,
                odds_draw=odds_draw,
                odds_b=odds_b,
                raw_payload_sha256=raw_payload_sha256.lower(),
            )
        )
    return ParsedHistoricalOdds(snapshots=snapshots, skipped_events=skipped_events)


def _target_h2h_market(event: dict[str, Any], bookmaker_key: str) -> dict[str, Any] | None:
    bookmakers = event.get("bookmakers")
    if not isinstance(bookmakers, list):
        raise TheOddsApiParseError("event bookmakers must be a list")
    selected = [
        bookmaker
        for bookmaker in bookmakers
        if isinstance(bookmaker, dict) and bookmaker.get("key") == bookmaker_key
    ]
    if len(selected) > 1:
        raise TheOddsApiParseError("event contains duplicate target bookmakers")
    if not selected:
        return None
    markets = selected[0].get("markets")
    if not isinstance(markets, list):
        raise TheOddsApiParseError("target bookmaker markets must be a list")
    selected_markets = [
        market for market in markets if isinstance(market, dict) and market.get("key") == "h2h"
    ]
    if len(selected_markets) > 1:
        raise TheOddsApiParseError("target bookmaker contains duplicate h2h markets")
    return selected_markets[0] if selected_markets else None


def _extract_h2h_decimal_odds(
    market: dict[str, Any],
    home_team: str,
    away_team: str,
) -> tuple[float, float, float]:
    outcomes = market.get("outcomes")
    if not isinstance(outcomes, list):
        raise TheOddsApiParseError("h2h outcomes must be a list")
    prices: dict[str, float] = {}
    for outcome in outcomes:
        if not isinstance(outcome, dict):
            raise TheOddsApiParseError("h2h outcome must be an object")
        name = _required_text(outcome.get("name"), "h2h outcome name")
        if name in prices:
            raise TheOddsApiParseError("h2h outcomes contain duplicate names")
        try:
            price = float(outcome.get("price"))
        except (TypeError, ValueError) as error:
            raise TheOddsApiParseError("h2h outcome price is invalid") from error
        if not math.isfinite(price) or price <= 1.0:
            raise TheOddsApiParseError("h2h outcome price is not a valid decimal odd")
        prices[name] = price
    draw_names = [name for name in prices if name.casefold() == "draw"]
    if len(draw_names) != 1 or home_team not in prices or away_team not in prices:
        raise TheOddsApiParseError("h2h outcomes are not a complete home/draw/away market")
    if len(prices) != 3:
        raise TheOddsApiParseError("h2h market contains outcomes other than home/draw/away")
    return prices[home_team], prices[draw_names[0]], prices[away_team]


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TheOddsApiParseError(f"{label} is required")
    return value.strip()


def _parse_aware_utc(value: object, label: str) -> datetime:
    if not isinstance(value, str):
        raise TheOddsApiParseError(f"{label} must be an ISO-8601 timestamp with a UTC offset")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise TheOddsApiParseError(
            f"{label} must be an ISO-8601 timestamp with a UTC offset"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise TheOddsApiParseError(f"{label} must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _validate_source_url(source_url: str) -> None:
    parsed = urlparse(source_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise TheOddsApiParseError("source_url must be an absolute HTTP(S) URL")
    if "apikey=" in source_url.casefold():
        raise TheOddsApiParseError("source_url must not contain an API key")


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
