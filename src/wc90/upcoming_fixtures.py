from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import html
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen
from zoneinfo import ZoneInfo

from .schemas import TeamMatchRecord


KLEAGUE_SCHEDULE_URL = "https://www.kleague.com/schedule.do"
KLEAGUE_SCHEDULE_API_URL = "https://www.kleague.com/getScheduleList.do"
KLEAGUE_SOURCE_NAME = "K League official schedule API"
ESPN_BRAZIL_SERIE_A_SCOREBOARD_ENDPOINT = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.1/scoreboard"
)
ESPN_BRAZIL_SERIE_A_SOURCE_NAME = "ESPN Brazilian Serie A scoreboard"
ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard"
)
ESPN_ENGLISH_PREMIER_LEAGUE_SOURCE_NAME = "ESPN English Premier League scoreboard"
SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_URL = "https://www.sporttery.cn/jc/zqszsc/"
SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL = (
    "https://webapi.sporttery.cn/gateway/uniform/football/getMatchListV1.qry?clientCode=3001"
)
SPORTTERY_BRAZIL_SERIE_A_SOURCE_NAME = "China Sport Lottery football schedule"
_KST = ZoneInfo("Asia/Seoul")
_CHINA_TIMEZONE = ZoneInfo("Asia/Shanghai")
_TR_PATTERN = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_DATE_PATTERN = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})")
_ROUND_PATTERN = re.compile(r"\bR(\d+)\b", re.IGNORECASE)
_TIME_PATTERN = re.compile(r"(?<!\d)([01]\d|2[0-3]):([0-5]\d)(?!\d)")
_TEAM_PATTERN = re.compile(
    r"teamId=([^\"&]+)[^>]*\btitle=\"([^\"]+)\"", re.IGNORECASE
)
_MATCH_CENTER_PATTERN = re.compile(
    r"onMatchCenterClicked\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)",
    re.IGNORECASE,
)
_TAG_PATTERN = re.compile(r"<[^>]+>")
_SPORTTERY_TEAM_ID_PATTERN = re.compile(r"subscribeTeam\(\s*'([0-9]+)'")
_SPORTTERY_KICKOFF_PATTERN = re.compile(
    r"(?<!\d)(\d{4})-(\d{2})-(\d{2})\s+([01]\d|2[0-3]):([0-5]\d)(?!\d)"
)

# K League's official schedule API identifies clubs by these stable club IDs.
# The target IDs are validated against the local competition training data at runtime.
KLEAGUE_SOURCE_TEAM_IDS = {
    "K01": "ulsan",
    "K03": "pohang",
    "K04": "jeju",
    "K05": "jeonbuk",
    "K09": "seoul",
    "K10": "daejeon-hana",
    "K18": "incheon",
    "K21": "gangwon",
    "K22": "gwangju",
    "K26": "bucheon",
    "K27": "anyang",
    "K35": "gimcheon",
}

FIXTURE_FIELDS = (
    "date",
    "team_a",
    "team_b",
    "neutral",
    "stage",
    "competition_id",
    "season",
    "team_a_id",
    "team_b_id",
    "kickoff_utc",
    "source_event_id",
    "source_team_a_id",
    "source_team_b_id",
    "source_url",
    "source_payload_sha256",
)


class UpcomingFixtureFetchError(ValueError):
    """Raised when an upcoming-fixture source cannot safely produce prediction inputs."""


@dataclass(frozen=True)
class UpcomingFixture:
    date: str
    team_a: str
    team_b: str
    neutral: bool
    stage: str
    competition_id: str
    season: str
    team_a_id: str
    team_b_id: str
    kickoff_utc: str
    source_event_id: str
    source_team_a_id: str
    source_team_b_id: str
    source_url: str
    source_payload_sha256: str


@dataclass(frozen=True)
class ParsedUpcomingFixtures:
    fixtures: list[UpcomingFixture]
    rejected: list[dict[str, object]]
    source_candidate_count: int


@dataclass(frozen=True)
class UpcomingFixtureCapturePaths:
    output_dir: Path
    raw_source: Path
    fixtures_csv: Path
    rejected_json: Path
    manifest_json: Path


class _SportteryScheduleTableParser(HTMLParser):
    """Collect the stable fields rendered by the official Sporttery schedule table."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, object]] = []
        self._row: dict[str, object] | None = None
        self._capture: str | None = None
        self._capture_tag: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or "" for name, value in attrs}
        if tag == "tr":
            if self._row is not None:
                raise UpcomingFixtureFetchError("Sporttery schedule contains nested table rows.")
            self._row = {
                "text": [],
                "league": [],
                "home": [],
                "away": [],
                "mid": None,
                "source_team_ids": [],
            }
            self._capture = None
            self._capture_tag = None
            return
        if self._row is None:
            return
        classes = set(attributes.get("class", "").split())
        if tag == "div" and "league-bg" in classes:
            self._capture = "league"
            self._capture_tag = tag
        elif tag == "span" and "zhu_gz" in classes:
            self._capture = "home"
            self._capture_tag = tag
        elif tag == "span" and "ke_gz" in classes:
            self._capture = "away"
            self._capture_tag = tag
        elif tag == "a":
            match_id = _sporttery_match_id_from_url(attributes.get("href", ""))
            if match_id is not None:
                previous = self._row["mid"]
                if previous is not None and previous != match_id:
                    raise UpcomingFixtureFetchError(
                        "Sporttery schedule row contains conflicting official match IDs."
                    )
                self._row["mid"] = match_id
        elif tag == "img":
            match = _SPORTTERY_TEAM_ID_PATTERN.search(attributes.get("onclick", ""))
            if match is not None:
                source_team_ids = self._row["source_team_ids"]
                assert isinstance(source_team_ids, list)
                source_team_ids.append(match.group(1))

    def handle_endtag(self, tag: str) -> None:
        if tag == "tr":
            if self._row is not None:
                self.rows.append(self._row)
            self._row = None
            self._capture = None
            self._capture_tag = None
            return
        if self._capture_tag == tag:
            self._capture = None
            self._capture_tag = None

    def handle_data(self, data: str) -> None:
        if self._row is None:
            return
        text = data.strip()
        if not text:
            return
        row_text = self._row["text"]
        assert isinstance(row_text, list)
        row_text.append(text)
        if self._capture is not None:
            captured = self._row[self._capture]
            assert isinstance(captured, list)
            captured.append(text)


def parse_sporttery_brazil_serie_a_schedule_html(
    source_html: str,
    *,
    as_of_utc: datetime,
    horizon_hours: int,
    team_aliases: Mapping[str, str],
    known_team_ids: set[str],
    canonical_team_names: Mapping[str, str],
    source_url: str = SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_URL,
    source_payload_sha256: str = "",
) -> ParsedUpcomingFixtures:
    """Parse verified Brazilian Serie A fixtures from the official Sporttery schedule page.

    Sporttery's display names are intentionally not used as model identities.  A row is
    accepted only when its official match and team IDs resolve through the caller-supplied
    alias map to a team present in the isolated Brazilian Serie A training data.
    """
    if not source_html.strip():
        raise UpcomingFixtureFetchError("Sporttery football schedule HTML is empty.")
    cutoff = _window_cutoff(as_of_utc, horizon_hours)
    parser = _SportteryScheduleTableParser()
    try:
        parser.feed(source_html)
        parser.close()
    except UpcomingFixtureFetchError:
        raise
    except Exception as exc:  # HTMLParser errors vary by Python version.
        raise UpcomingFixtureFetchError("Sporttery football schedule HTML could not be parsed.") from exc

    fixtures: list[UpcomingFixture] = []
    rejected: list[dict[str, object]] = []
    candidates = 0
    for row in parser.rows:
        league = _sporttery_row_text(row, "league")
        if not _is_sporttery_brazil_serie_a_league(league):
            continue
        candidates += 1
        match_id = row.get("mid")
        source_team_ids = row.get("source_team_ids")
        home_display = _sporttery_row_text(row, "home")
        away_display = _sporttery_row_text(row, "away")
        row_text = _sporttery_row_text(row, "text")
        if (
            not isinstance(match_id, str)
            or not isinstance(source_team_ids, list)
            or len(source_team_ids) != 2
            or not home_display
            or not away_display
        ):
            rejected.append(
                {
                    "reason": "official_schedule_row_missing_required_fixture_fields",
                    "row_text": row_text,
                }
            )
            continue
        home_source_id, away_source_id = source_team_ids
        if not isinstance(home_source_id, str) or not isinstance(away_source_id, str):
            raise UpcomingFixtureFetchError("Sporttery schedule parser produced a non-string team ID.")
        home_id = team_aliases.get(f"sporttery:{home_source_id}")
        away_id = team_aliases.get(f"sporttery:{away_source_id}")
        if (
            home_id is None
            or away_id is None
            or home_id == away_id
            or home_id not in known_team_ids
            or away_id not in known_team_ids
        ):
            rejected.append(
                {
                    "reason": "official_team_id_not_mapped_to_training_team",
                    "match_id": match_id,
                    "source_team_ids": [home_source_id, away_source_id],
                }
            )
            continue
        home_name = canonical_team_names.get(home_id)
        away_name = canonical_team_names.get(away_id)
        if not home_name or not away_name:
            rejected.append(
                {
                    "reason": "training_team_display_name_not_available",
                    "match_id": match_id,
                    "model_team_ids": [home_id, away_id],
                }
            )
            continue
        kickoff_match = _SPORTTERY_KICKOFF_PATTERN.search(row_text)
        if kickoff_match is None:
            rejected.append(
                {
                    "reason": "official_schedule_row_missing_kickoff_time",
                    "match_id": match_id,
                    "row_text": row_text,
                }
            )
            continue
        kickoff_utc = datetime(
            int(kickoff_match.group(1)),
            int(kickoff_match.group(2)),
            int(kickoff_match.group(3)),
            int(kickoff_match.group(4)),
            int(kickoff_match.group(5)),
            tzinfo=_CHINA_TIMEZONE,
        ).astimezone(timezone.utc)
        if not (_as_utc(as_of_utc) < kickoff_utc <= cutoff):
            continue
        fixtures.append(
            UpcomingFixture(
                date=kickoff_utc.date().isoformat(),
                team_a=home_name,
                team_b=away_name,
                neutral=False,
                stage="regular-season",
                competition_id="brazil_serie_a",
                season=f"{kickoff_utc.year}-{str(kickoff_utc.year + 1)[-2:]}",
                team_a_id=home_id,
                team_b_id=away_id,
                kickoff_utc=_utc_iso(kickoff_utc),
                source_event_id=f"sporttery:football:{match_id}",
                source_team_a_id=home_source_id,
                source_team_b_id=away_source_id,
                source_url=source_url,
                source_payload_sha256=source_payload_sha256,
            )
        )

    _validate_unique_fixture_identities(fixtures)
    return ParsedUpcomingFixtures(
        fixtures=sorted(fixtures, key=lambda item: (item.kickoff_utc, item.source_event_id)),
        rejected=rejected,
        source_candidate_count=candidates,
    )


def parse_sporttery_brazil_serie_a_schedule_json(
    payload: Mapping[str, object],
    *,
    as_of_utc: datetime,
    horizon_hours: int,
    team_aliases: Mapping[str, str],
    known_team_ids: set[str],
    canonical_team_names: Mapping[str, str],
    source_url: str = SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL,
    source_payload_sha256: str = "",
) -> ParsedUpcomingFixtures:
    """Parse Brazilian Serie A fixtures from Sporttery's rendered-page JSON source."""
    if str(payload.get("errorCode", "")).strip() != "0" or payload.get("success") is not True:
        raise UpcomingFixtureFetchError("Sporttery football schedule API did not return a successful response.")
    value = payload.get("value")
    if not isinstance(value, Mapping):
        raise UpcomingFixtureFetchError("Sporttery football schedule API has no value object.")
    match_groups = value.get("matchInfoList")
    if not isinstance(match_groups, list):
        raise UpcomingFixtureFetchError("Sporttery football schedule API has no matchInfoList array.")

    cutoff = _window_cutoff(as_of_utc, horizon_hours)
    fixtures: list[UpcomingFixture] = []
    rejected: list[dict[str, object]] = []
    candidates = 0
    for group in match_groups:
        if not isinstance(group, Mapping):
            raise UpcomingFixtureFetchError("Sporttery football schedule API contains a non-object match group.")
        matches = group.get("subMatchList")
        if not isinstance(matches, list):
            raise UpcomingFixtureFetchError("Sporttery football schedule API group has no subMatchList array.")
        for item in matches:
            if not isinstance(item, Mapping):
                raise UpcomingFixtureFetchError("Sporttery football schedule API contains a non-object match item.")
            if str(item.get("leagueId", "")).strip() != "6":
                continue
            candidates += 1
            try:
                match_id = _sporttery_required_numeric_text(item, "matchId")
                home_source_id = _sporttery_required_numeric_text(item, "homeTeamId")
                away_source_id = _sporttery_required_numeric_text(item, "awayTeamId")
                kickoff_utc = _sporttery_kickoff_utc(item)
            except UpcomingFixtureFetchError as exc:
                rejected.append(
                    {
                        "reason": "official_schedule_item_missing_required_fixture_fields",
                        "error": str(exc),
                    }
                )
                continue
            home_id = team_aliases.get(f"sporttery:{home_source_id}")
            away_id = team_aliases.get(f"sporttery:{away_source_id}")
            if (
                home_id is None
                or away_id is None
                or home_id == away_id
                or home_id not in known_team_ids
                or away_id not in known_team_ids
            ):
                rejected.append(
                    {
                        "reason": "official_team_id_not_mapped_to_training_team",
                        "match_id": match_id,
                        "source_team_ids": [home_source_id, away_source_id],
                    }
                )
                continue
            home_name = canonical_team_names.get(home_id)
            away_name = canonical_team_names.get(away_id)
            if not home_name or not away_name:
                rejected.append(
                    {
                        "reason": "training_team_display_name_not_available",
                        "match_id": match_id,
                        "model_team_ids": [home_id, away_id],
                    }
                )
                continue
            if not (_as_utc(as_of_utc) < kickoff_utc <= cutoff):
                continue
            fixtures.append(
                UpcomingFixture(
                    date=kickoff_utc.date().isoformat(),
                    team_a=home_name,
                    team_b=away_name,
                    neutral=False,
                    stage="regular-season",
                    competition_id="brazil_serie_a",
                    season=f"{kickoff_utc.year}-{str(kickoff_utc.year + 1)[-2:]}",
                    team_a_id=home_id,
                    team_b_id=away_id,
                    kickoff_utc=_utc_iso(kickoff_utc),
                    source_event_id=f"sporttery:football:{match_id}",
                    source_team_a_id=home_source_id,
                    source_team_b_id=away_source_id,
                    source_url=source_url,
                    source_payload_sha256=source_payload_sha256,
                )
            )

    _validate_unique_fixture_identities(fixtures)
    return ParsedUpcomingFixtures(
        fixtures=sorted(fixtures, key=lambda item: (item.kickoff_utc, item.source_event_id)),
        rejected=rejected,
        source_candidate_count=candidates,
    )


def _sporttery_required_numeric_text(item: Mapping[str, object], field: str) -> str:
    value = str(item.get(field, "")).strip()
    if not value.isdigit():
        raise UpcomingFixtureFetchError(
            f"Sporttery football schedule field {field} must be a numeric identifier."
        )
    return value


def _sporttery_kickoff_utc(item: Mapping[str, object]) -> datetime:
    match_date = item.get("matchDate")
    match_time = item.get("matchTime")
    if not isinstance(match_date, str) or not isinstance(match_time, str):
        raise UpcomingFixtureFetchError(
            "Sporttery football schedule must provide string matchDate and matchTime fields."
        )
    matched = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", match_date.strip())
    time_matched = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", match_time.strip())
    if matched is None or time_matched is None:
        raise UpcomingFixtureFetchError(
            "Sporttery football schedule kickoff must use YYYY-MM-DD and HH:MM fields."
        )
    return datetime(
        int(matched.group(1)),
        int(matched.group(2)),
        int(matched.group(3)),
        int(time_matched.group(1)),
        int(time_matched.group(2)),
        tzinfo=_CHINA_TIMEZONE,
    ).astimezone(timezone.utc)


def _sporttery_match_id_from_url(href: str) -> str | None:
    if not href:
        return None
    query = parse_qs(urlparse(html.unescape(href)).query)
    match_ids = query.get("mid")
    if match_ids is None or len(match_ids) != 1:
        return None
    match_id = match_ids[0].strip()
    return match_id if match_id.isdigit() else None


def _sporttery_row_text(row: Mapping[str, object], key: str) -> str:
    values = row.get(key)
    if not isinstance(values, list):
        return ""
    return " ".join(value.strip() for value in values if isinstance(value, str) and value.strip())


def _is_sporttery_brazil_serie_a_league(value: str) -> bool:
    normalized = re.sub(r"\s+", "", value)
    labels = {"\u5df4\u7532", "\u5df4\u897f\u7532\u7ea7\u8054\u8d5b", "\u5df4\u897f\u7532\u7ea7"}
    if normalized in labels:
        return True
    # A browser DOM export may occasionally expose UTF-8 Chinese text decoded as GBK.
    # Reinterpret only when the round trip is valid; the original bytes remain untouched.
    try:
        repaired = value.encode("gbk").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return False
    return re.sub(r"\s+", "", repaired) in labels


def team_name_index(matches: Iterable[TeamMatchRecord]) -> dict[str, str]:
    """Build a one-to-one normalized source-name to stable training-team-ID index."""
    index: dict[str, str] = {}
    for match in matches:
        for name, team_id in ((match.team_a, match.team_a_id), (match.team_b, match.team_b_id)):
            normalized_name = _normalize_team_name(name)
            normalized_id = team_id.strip()
            if not normalized_name or not normalized_id:
                continue
            previous = index.get(normalized_name)
            if previous is not None and previous != normalized_id:
                raise UpcomingFixtureFetchError(
                    "Historical training data maps one K League display name to multiple stable IDs: "
                    f"{name!r}."
                )
            index[normalized_name] = normalized_id
    if not index:
        raise UpcomingFixtureFetchError("Historical training data contains no usable team identity mapping.")
    return index


def team_display_name_index(matches: Iterable[TeamMatchRecord]) -> dict[str, str]:
    """Select the most frequent historical display name for each stable team ID."""
    counts: dict[str, dict[str, int]] = {}
    for match in matches:
        for name, team_id in ((match.team_a, match.team_a_id), (match.team_b, match.team_b_id)):
            normalized_id = team_id.strip()
            normalized_name = name.strip()
            if normalized_id and normalized_name:
                names = counts.setdefault(normalized_id, {})
                names[normalized_name] = names.get(normalized_name, 0) + 1
    if not counts:
        raise UpcomingFixtureFetchError("Historical training data contains no usable team display names.")
    return {
        team_id: min(
            names,
            key=lambda name: (-names[name], name.casefold()),
        )
        for team_id, names in counts.items()
    }


def parse_kleague_schedule_html(
    source_html: str,
    *,
    as_of_utc: datetime,
    horizon_hours: int,
    known_teams: dict[str, str],
    source_url: str = KLEAGUE_SCHEDULE_URL,
) -> ParsedUpcomingFixtures:
    """Parse only official, future K League 1 rows and reject unresolved team identities."""
    cutoff = _window_cutoff(as_of_utc, horizon_hours)
    current_date: date | None = None
    current_round: int | None = None
    candidates = 0
    fixtures: list[UpcomingFixture] = []
    rejected: list[dict[str, object]] = []

    for row_html in _TR_PATTERN.findall(source_html):
        row_text = _row_text(row_html)
        date_match = _DATE_PATTERN.search(row_text)
        if date_match is not None:
            current_date = date(
                int(date_match.group(1)), int(date_match.group(2)), int(date_match.group(3))
            )
            round_match = _ROUND_PATTERN.search(row_text)
            current_round = int(round_match.group(1)) if round_match is not None else None

        if "before match" not in row_text.casefold():
            continue
        candidates += 1
        if current_date is None or current_round is None:
            rejected.append({"reason": "missing_schedule_date_or_round", "row_text": row_text})
            continue
        time_match = _TIME_PATTERN.search(row_text)
        teams = _TEAM_PATTERN.findall(row_html)
        event_match = _MATCH_CENTER_PATTERN.search(row_html)
        if time_match is None or len(teams) != 2 or event_match is None:
            rejected.append(
                {
                    "reason": "official_row_missing_time_teams_or_match_id",
                    "row_text": row_text,
                }
            )
            continue
        source_home_id, source_home_name = _decoded_team(teams[0])
        source_away_id, source_away_name = _decoded_team(teams[1])
        model_home_id = known_teams.get(_normalize_team_name(source_home_name))
        model_away_id = known_teams.get(_normalize_team_name(source_away_name))
        if model_home_id is None or model_away_id is None or model_home_id == model_away_id:
            rejected.append(
                {
                    "reason": "team_identity_not_resolved_from_training_data",
                    "row_text": row_text,
                    "source_teams": [
                        {"source_team_id": source_home_id, "name": source_home_name},
                        {"source_team_id": source_away_id, "name": source_away_name},
                    ],
                }
            )
            continue

        event_year, league_id, game_id, meet_sequence = event_match.groups()
        if int(event_year) != current_date.year or league_id != "1":
            rejected.append(
                {
                    "reason": "official_row_has_unexpected_competition_identity",
                    "row_text": row_text,
                    "event_year": event_year,
                    "league_id": league_id,
                }
            )
            continue
        kickoff_utc = datetime.combine(
            current_date,
            time(int(time_match.group(1)), int(time_match.group(2))),
            tzinfo=_KST,
        ).astimezone(timezone.utc)
        if not (_as_utc(as_of_utc) < kickoff_utc <= cutoff):
            continue
        fixtures.append(
            UpcomingFixture(
                date=current_date.isoformat(),
                team_a=source_home_name,
                team_b=source_away_name,
                neutral=False,
                stage=f"regular-season-r{current_round}",
                competition_id="k_league_1",
                season=f"{current_date.year}-{str(current_date.year + 1)[-2:]}",
                team_a_id=model_home_id,
                team_b_id=model_away_id,
                kickoff_utc=_utc_iso(kickoff_utc),
                source_event_id=(
                    f"kleague:{event_year}:{league_id}:{game_id}:{meet_sequence}"
                ),
                source_team_a_id=source_home_id,
                source_team_b_id=source_away_id,
                source_url=source_url,
                source_payload_sha256="",
            )
        )

    fixture_keys = {
        (fixture.kickoff_utc, fixture.team_a_id, fixture.team_b_id) for fixture in fixtures
    }
    if len(fixture_keys) != len(fixtures):
        raise UpcomingFixtureFetchError("Official schedule contains duplicate upcoming fixture identities.")
    return ParsedUpcomingFixtures(
        fixtures=sorted(fixtures, key=lambda item: (item.kickoff_utc, item.source_event_id)),
        rejected=rejected,
        source_candidate_count=candidates,
    )


def parse_kleague_schedule_json(
    payload: Mapping[str, object],
    *,
    as_of_utc: datetime,
    horizon_hours: int,
    known_teams: Mapping[str, str],
    canonical_team_names: Mapping[str, str] | None = None,
    source_url: str = KLEAGUE_SCHEDULE_API_URL,
    source_payload_sha256: str = "",
) -> ParsedUpcomingFixtures:
    """Parse future K League 1 fixtures from the official dynamic schedule response."""
    if payload.get("resultCode") != "200":
        raise UpcomingFixtureFetchError("K League official schedule API did not return resultCode 200.")
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise UpcomingFixtureFetchError("K League official schedule API response has no data object.")
    schedule_list = data.get("scheduleList")
    if not isinstance(schedule_list, list):
        raise UpcomingFixtureFetchError("K League official schedule API response has no scheduleList array.")

    verified_team_ids = set(known_teams.values())
    display_names = dict(canonical_team_names or {})
    cutoff = _window_cutoff(as_of_utc, horizon_hours)
    candidates = 0
    fixtures: list[UpcomingFixture] = []
    rejected: list[dict[str, object]] = []

    for item in schedule_list:
        if not isinstance(item, Mapping):
            raise UpcomingFixtureFetchError("K League official schedule API contains a non-object schedule item.")
        if _schedule_int(item, "leagueId") != 1 or str(item.get("gameStatus", "")) != "":
            continue
        candidates += 1
        try:
            game_date = _schedule_date(item)
            game_time = _schedule_time(item)
            event_year = _schedule_int(item, "year")
            game_id = _schedule_int(item, "gameId")
            meet_sequence = _schedule_int(item, "meetSeq")
            round_id = _schedule_int(item, "roundId")
            source_home_id = _schedule_text(item, "homeTeam")
            source_away_id = _schedule_text(item, "awayTeam")
        except UpcomingFixtureFetchError as exc:
            rejected.append({"reason": "official_schedule_item_missing_required_identity", "error": str(exc)})
            continue

        model_home_id = KLEAGUE_SOURCE_TEAM_IDS.get(source_home_id)
        model_away_id = KLEAGUE_SOURCE_TEAM_IDS.get(source_away_id)
        if (
            model_home_id is None
            or model_away_id is None
            or model_home_id == model_away_id
            or model_home_id not in verified_team_ids
            or model_away_id not in verified_team_ids
        ):
            rejected.append(
                {
                    "reason": "official_team_id_not_mapped_to_training_team",
                    "source_team_ids": [source_home_id, source_away_id],
                }
            )
            continue
        home_name = display_names.get(model_home_id)
        away_name = display_names.get(model_away_id)
        if not home_name or not away_name:
            rejected.append(
                {
                    "reason": "training_team_display_name_not_available",
                    "model_team_ids": [model_home_id, model_away_id],
                }
            )
            continue
        if event_year != game_date.year:
            rejected.append(
                {
                    "reason": "official_schedule_item_year_does_not_match_date",
                    "event_year": event_year,
                    "game_date": game_date.isoformat(),
                }
            )
            continue

        kickoff_utc = datetime.combine(game_date, game_time, tzinfo=_KST).astimezone(timezone.utc)
        if not (_as_utc(as_of_utc) < kickoff_utc <= cutoff):
            continue
        fixtures.append(
            UpcomingFixture(
                date=game_date.isoformat(),
                team_a=home_name,
                team_b=away_name,
                neutral=False,
                stage=f"regular-season-r{round_id}",
                competition_id="k_league_1",
                season=f"{game_date.year}-{str(game_date.year + 1)[-2:]}",
                team_a_id=model_home_id,
                team_b_id=model_away_id,
                kickoff_utc=_utc_iso(kickoff_utc),
                source_event_id=f"kleague:{event_year}:1:{game_id}:{meet_sequence}",
                source_team_a_id=source_home_id,
                source_team_b_id=source_away_id,
                source_url=source_url,
                source_payload_sha256=source_payload_sha256,
            )
        )

    _validate_unique_fixture_identities(fixtures)
    return ParsedUpcomingFixtures(
        fixtures=sorted(fixtures, key=lambda item: (item.kickoff_utc, item.source_event_id)),
        rejected=rejected,
        source_candidate_count=candidates,
    )


def parse_espn_league_schedule_json(
    payload: Mapping[str, object],
    *,
    competition_id: str,
    league_code: str,
    season_start_month: int,
    as_of_utc: datetime,
    horizon_hours: int,
    known_team_ids: set[str],
    canonical_team_names: Mapping[str, str],
    source_url: str,
    source_payload_sha256: str = "",
) -> ParsedUpcomingFixtures:
    """Parse only verified future fixtures for one isolated league from an ESPN scoreboard."""
    if not competition_id.strip():
        raise UpcomingFixtureFetchError("ESPN league fixture capture requires a competition ID.")
    if not league_code.strip():
        raise UpcomingFixtureFetchError("ESPN league fixture capture requires a league code.")
    if not 1 <= season_start_month <= 12:
        raise UpcomingFixtureFetchError("ESPN league season start month must be between 1 and 12.")
    cutoff = _window_cutoff(as_of_utc, horizon_hours)
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        raise UpcomingFixtureFetchError("ESPN league scoreboard has no events array.")

    fixtures: list[UpcomingFixture] = []
    rejected: list[dict[str, object]] = []
    candidates = 0
    for raw_event in raw_events:
        if not isinstance(raw_event, Mapping):
            raise UpcomingFixtureFetchError("ESPN league scoreboard contains a non-object event.")
        try:
            event_id = _espn_required_text(raw_event.get("id"), "ESPN event id")
            competition = _espn_single_competition(raw_event)
            status_state = _espn_event_status_state(competition, raw_event)
        except UpcomingFixtureFetchError as exc:
            rejected.append({"reason": "official_event_missing_required_identity", "error": str(exc)})
            continue
        if status_state != "pre":
            continue
        candidates += 1
        try:
            kickoff_utc = _parse_espn_utc_timestamp(
                _espn_required_text(
                    competition.get("date", raw_event.get("date")), "ESPN event kickoff"
                )
            )
            sides = _espn_upcoming_competitors(competition)
        except UpcomingFixtureFetchError as exc:
            rejected.append(
                {
                    "reason": "official_event_missing_required_fixture_fields",
                    "event_id": event_id,
                    "error": str(exc),
                }
            )
            continue

        home_id = f"espn-{sides['home']['team_id']}"
        away_id = f"espn-{sides['away']['team_id']}"
        if home_id == away_id or home_id not in known_team_ids or away_id not in known_team_ids:
            rejected.append(
                {
                    "reason": "official_team_id_not_mapped_to_training_team",
                    "event_id": event_id,
                    "source_team_ids": [home_id, away_id],
                }
            )
            continue
        home_name = canonical_team_names.get(home_id)
        away_name = canonical_team_names.get(away_id)
        if not home_name or not away_name:
            rejected.append(
                {
                    "reason": "training_team_display_name_not_available",
                    "event_id": event_id,
                    "model_team_ids": [home_id, away_id],
                }
            )
            continue
        if not (_as_utc(as_of_utc) < kickoff_utc <= cutoff):
            continue

        fixtures.append(
            UpcomingFixture(
                date=kickoff_utc.date().isoformat(),
                team_a=home_name,
                team_b=away_name,
                neutral=bool(competition.get("neutralSite", False)),
                stage="regular-season",
                competition_id=competition_id,
                season=_season_for_kickoff(kickoff_utc, season_start_month),
                team_a_id=home_id,
                team_b_id=away_id,
                kickoff_utc=_utc_iso(kickoff_utc),
                source_event_id=f"espn:{league_code}:{event_id}",
                source_team_a_id=sides["home"]["team_id"],
                source_team_b_id=sides["away"]["team_id"],
                source_url=source_url,
                source_payload_sha256=source_payload_sha256,
            )
        )

    _validate_unique_fixture_identities(fixtures)
    return ParsedUpcomingFixtures(
        fixtures=sorted(fixtures, key=lambda item: (item.kickoff_utc, item.source_event_id)),
        rejected=rejected,
        source_candidate_count=candidates,
    )


def parse_espn_brazil_serie_a_schedule_json(
    payload: Mapping[str, object],
    *,
    as_of_utc: datetime,
    horizon_hours: int,
    known_team_ids: set[str],
    canonical_team_names: Mapping[str, str],
    source_url: str = ESPN_BRAZIL_SERIE_A_SCOREBOARD_ENDPOINT,
    source_payload_sha256: str = "",
) -> ParsedUpcomingFixtures:
    """Backward-compatible Brazilian Serie A wrapper around the generic ESPN parser."""
    return parse_espn_league_schedule_json(
        payload,
        competition_id="brazil_serie_a",
        league_code="bra.1",
        season_start_month=1,
        as_of_utc=as_of_utc,
        horizon_hours=horizon_hours,
        known_team_ids=known_team_ids,
        canonical_team_names=canonical_team_names,
        source_url=source_url,
        source_payload_sha256=source_payload_sha256,
    )


def fetch_kleague_upcoming_fixtures(
    *,
    matches: Iterable[TeamMatchRecord],
    output_dir: str | Path,
    horizon_hours: int = 72,
    source_url: str = KLEAGUE_SCHEDULE_API_URL,
    timeout_seconds: float = 20.0,
    as_of_utc: datetime | None = None,
    proxy_url: str | None = None,
) -> UpcomingFixtureCapturePaths:
    """Fetch one immutable K League schedule capture and derive only verified prediction fixtures."""
    if timeout_seconds <= 0:
        raise UpcomingFixtureFetchError("timeout_seconds must be greater than zero.")
    captured_at = _as_utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
    source_payloads: list[tuple[int, int, bytes, dict[str, object]]] = []
    parsed_parts: list[ParsedUpcomingFixtures] = []
    training_matches = list(matches)
    try:
        for year, month in _schedule_months(captured_at, horizon_hours):
            request_payload = {
                "leagueId": 1,
                "teamId": "",
                "year": str(year),
                "month": f"{month:02d}",
                "ticketYn": "",
            }
            raw_source = _post_kleague_schedule_json(
                source_url,
                request_payload=request_payload,
                timeout_seconds=timeout_seconds,
                proxy_url=proxy_url,
            )
            response = _parse_json_bytes(raw_source, "K League official schedule API response")
            source_payloads.append((year, month, raw_source, request_payload))
            parsed_parts.append(
                parse_kleague_schedule_json(
                    response,
                    as_of_utc=captured_at,
                    horizon_hours=horizon_hours,
                    known_teams=team_name_index(training_matches),
                    canonical_team_names=team_display_name_index(training_matches),
                    source_url=source_url,
                    source_payload_sha256=hashlib.sha256(raw_source).hexdigest(),
                )
            )
    except UpcomingFixtureFetchError as exc:
        _write_failed_kleague_capture(
            output_dir=output_dir,
            captured_at_utc=captured_at,
            horizon_hours=horizon_hours,
            source_url=source_url,
            error=str(exc),
        )
        raise
    parsed = _merge_parsed_upcoming_fixtures(parsed_parts)
    return write_kleague_schedule_json_capture(
        output_dir=output_dir,
        source_payloads=source_payloads,
        parsed=parsed,
        captured_at_utc=captured_at,
        horizon_hours=horizon_hours,
        source_url=source_url,
    )


def fetch_espn_brazil_serie_a_upcoming_fixtures(
    *,
    matches: Iterable[TeamMatchRecord],
    output_dir: str | Path,
    horizon_hours: int = 72,
    source_url: str = ESPN_BRAZIL_SERIE_A_SCOREBOARD_ENDPOINT,
    timeout_seconds: float = 20.0,
    as_of_utc: datetime | None = None,
    proxy_url: str | None = None,
) -> UpcomingFixtureCapturePaths:
    """Capture immutable ESPN future-fixture evidence for the isolated Brazilian Serie A profile."""
    if timeout_seconds <= 0:
        raise UpcomingFixtureFetchError("timeout_seconds must be greater than zero.")
    captured_at = _as_utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
    training_matches = list(matches)
    known_team_ids = {
        team_id.strip()
        for match in training_matches
        for team_id in (match.team_a_id, match.team_b_id)
        if team_id.strip()
    }
    if not known_team_ids:
        raise UpcomingFixtureFetchError("Historical training data contains no usable team identity mapping.")
    canonical_team_names = team_display_name_index(training_matches)
    source_payloads: list[tuple[int, bytes, Mapping[str, object]]] = []
    parsed_parts: list[ParsedUpcomingFixtures] = []
    try:
        for year in _calendar_years(captured_at, horizon_hours):
            request_url = _espn_scoreboard_url(source_url, year)
            raw_source = _get_espn_json_bytes(
                request_url,
                timeout_seconds=timeout_seconds,
                proxy_url=proxy_url,
            )
            response = _parse_json_bytes(raw_source, "ESPN Brazilian Serie A scoreboard response")
            source_payloads.append((year, raw_source, response))
            parsed_parts.append(
                parse_espn_brazil_serie_a_schedule_json(
                    response,
                    as_of_utc=captured_at,
                    horizon_hours=horizon_hours,
                    known_team_ids=known_team_ids,
                    canonical_team_names=canonical_team_names,
                    source_url=request_url,
                    source_payload_sha256=hashlib.sha256(raw_source).hexdigest(),
                )
            )
    except UpcomingFixtureFetchError as exc:
        _write_failed_espn_brazil_serie_a_capture(
            output_dir=output_dir,
            captured_at_utc=captured_at,
            horizon_hours=horizon_hours,
            source_url=source_url,
            error=str(exc),
        )
        raise
    return write_espn_brazil_serie_a_schedule_capture(
        output_dir=output_dir,
        source_payloads=source_payloads,
        parsed=_merge_parsed_upcoming_fixtures(parsed_parts),
        captured_at_utc=captured_at,
        horizon_hours=horizon_hours,
        source_url=source_url,
    )


def fetch_espn_league_upcoming_fixtures(
    *,
    matches: Iterable[TeamMatchRecord],
    output_dir: str | Path,
    competition_id: str,
    league_code: str,
    source_name: str,
    source_url: str,
    season_start_month: int,
    horizon_hours: int = 72,
    timeout_seconds: float = 20.0,
    as_of_utc: datetime | None = None,
    proxy_url: str | None = None,
) -> UpcomingFixtureCapturePaths:
    """Capture immutable ESPN future-fixture evidence for one isolated league profile."""
    if timeout_seconds <= 0:
        raise UpcomingFixtureFetchError("timeout_seconds must be greater than zero.")
    captured_at = _as_utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
    training_matches = list(matches)
    known_team_ids = {
        team_id.strip()
        for match in training_matches
        for team_id in (match.team_a_id, match.team_b_id)
        if team_id.strip()
    }
    if not known_team_ids:
        raise UpcomingFixtureFetchError("Historical training data contains no usable team identity mapping.")
    canonical_team_names = team_display_name_index(training_matches)
    source_payloads: list[tuple[int, bytes, Mapping[str, object]]] = []
    parsed_parts: list[ParsedUpcomingFixtures] = []
    try:
        for year in _calendar_years(captured_at, horizon_hours):
            request_url = _espn_scoreboard_url(source_url, year)
            raw_source = _get_espn_json_bytes(
                request_url,
                timeout_seconds=timeout_seconds,
                proxy_url=proxy_url,
            )
            response = _parse_json_bytes(raw_source, f"{source_name} response")
            source_payloads.append((year, raw_source, response))
            parsed_parts.append(
                parse_espn_league_schedule_json(
                    response,
                    competition_id=competition_id,
                    league_code=league_code,
                    season_start_month=season_start_month,
                    as_of_utc=captured_at,
                    horizon_hours=horizon_hours,
                    known_team_ids=known_team_ids,
                    canonical_team_names=canonical_team_names,
                    source_url=request_url,
                    source_payload_sha256=hashlib.sha256(raw_source).hexdigest(),
                )
            )
    except UpcomingFixtureFetchError as exc:
        _write_failed_espn_league_capture(
            output_dir=output_dir,
            competition_id=competition_id,
            source_name=source_name,
            captured_at_utc=captured_at,
            horizon_hours=horizon_hours,
            source_url=source_url,
            error=str(exc),
        )
        raise
    return write_espn_league_schedule_capture(
        output_dir=output_dir,
        competition_id=competition_id,
        source_name=source_name,
        source_payloads=source_payloads,
        parsed=_merge_parsed_upcoming_fixtures(parsed_parts),
        captured_at_utc=captured_at,
        horizon_hours=horizon_hours,
        source_url=source_url,
    )


def fetch_sporttery_brazil_serie_a_upcoming_fixtures(
    *,
    matches: Iterable[TeamMatchRecord],
    output_dir: str | Path,
    team_aliases: Mapping[str, str],
    horizon_hours: int = 72,
    source_url: str = SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL,
    timeout_seconds: float = 20.0,
    as_of_utc: datetime | None = None,
    proxy_url: str | None = None,
) -> UpcomingFixtureCapturePaths:
    """Capture only Sporttery-listed Brazilian Serie A fixtures for prediction.

    The historical training set remains independent of this market-coverage filter.
    This function limits *future predictions* to fixtures published by China Sport
    Lottery and never invents a source match ID for an omitted fixture.
    """
    if timeout_seconds <= 0:
        raise UpcomingFixtureFetchError("timeout_seconds must be greater than zero.")
    captured_at = _as_utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
    training_matches = list(matches)
    known_team_ids = {
        team_id.strip()
        for match in training_matches
        for team_id in (match.team_a_id, match.team_b_id)
        if team_id.strip()
    }
    if not known_team_ids:
        raise UpcomingFixtureFetchError("Historical training data contains no usable team identity mapping.")
    try:
        raw_source = _get_sporttery_json_bytes(
            source_url,
            timeout_seconds=timeout_seconds,
            proxy_url=proxy_url,
        )
        parsed = parse_sporttery_brazil_serie_a_schedule_json(
            _parse_json_bytes(raw_source, "Sporttery football schedule API response"),
            as_of_utc=captured_at,
            horizon_hours=horizon_hours,
            team_aliases=team_aliases,
            known_team_ids=known_team_ids,
            canonical_team_names=team_display_name_index(training_matches),
            source_url=source_url,
            source_payload_sha256=hashlib.sha256(raw_source).hexdigest(),
        )
    except UpcomingFixtureFetchError as exc:
        _write_failed_sporttery_brazil_serie_a_capture(
            output_dir=output_dir,
            captured_at_utc=captured_at,
            horizon_hours=horizon_hours,
            source_url=source_url,
            error=str(exc),
        )
        raise
    return write_sporttery_brazil_serie_a_schedule_capture(
        output_dir=output_dir,
        raw_source=raw_source,
        parsed=parsed,
        captured_at_utc=captured_at,
        horizon_hours=horizon_hours,
        source_url=source_url,
        raw_filename="official_schedule.json",
    )


def write_kleague_upcoming_capture(
    *,
    output_dir: str | Path,
    raw_source: bytes,
    parsed: ParsedUpcomingFixtures,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str = KLEAGUE_SCHEDULE_URL,
) -> UpcomingFixtureCapturePaths:
    """Persist raw official evidence, accepted fixtures and rejections without replacement."""
    captured_at = _as_utc(captured_at_utc)
    cutoff = _window_cutoff(captured_at, horizon_hours)
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    root.mkdir(parents=True)
    paths = UpcomingFixtureCapturePaths(
        output_dir=root,
        raw_source=root / "official_schedule.html",
        fixtures_csv=root / "fixtures.csv",
        rejected_json=root / "rejected.json",
        manifest_json=root / "manifest.json",
    )
    raw_sha256 = hashlib.sha256(raw_source).hexdigest()
    paths.raw_source.write_bytes(raw_source)
    fixtures = [
        UpcomingFixture(**{**asdict(fixture), "source_payload_sha256": raw_sha256})
        for fixture in parsed.fixtures
    ]
    _write_fixtures_csv(paths.fixtures_csv, fixtures)
    _write_json_new(
        paths.rejected_json,
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_rejections",
            "competition_id": "k_league_1",
            "captured_at_utc": _utc_iso(captured_at),
            "rejected": parsed.rejected,
        },
    )
    _write_json_new(
        paths.manifest_json,
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture",
            "competition_id": "k_league_1",
            "result_scope": "ft90",
            "source": {
                "name": KLEAGUE_SOURCE_NAME,
                "url": source_url,
                "raw_path": paths.raw_source.name,
                "raw_sha256": raw_sha256,
                "raw_bytes": len(raw_source),
            },
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(cutoff),
            },
            "coverage": {
                "official_before_match_candidate_count": parsed.source_candidate_count,
                "accepted_fixture_count": len(fixtures),
                "rejected_fixture_count": len(parsed.rejected),
            },
            "artifacts": {
                "fixtures_csv": {
                    "path": paths.fixtures_csv.name,
                    "sha256": _sha256_file(paths.fixtures_csv),
                },
                "rejected_json": {
                    "path": paths.rejected_json.name,
                    "sha256": _sha256_file(paths.rejected_json),
                },
            },
            "validation": {
                "official_kleague1_event_ids_required": True,
                "official_team_ids_retained": True,
                "training_team_identity_must_resolve_uniquely": True,
                "only_future_matches_within_window": True,
                "existing_outputs_refused": True,
            },
        },
    )
    return paths


def write_kleague_schedule_json_capture(
    *,
    output_dir: str | Path,
    source_payloads: list[tuple[int, int, bytes, dict[str, object]]],
    parsed: ParsedUpcomingFixtures,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str = KLEAGUE_SCHEDULE_API_URL,
) -> UpcomingFixtureCapturePaths:
    """Persist immutable official JSON responses and validated future fixtures."""
    captured_at = _as_utc(captured_at_utc)
    cutoff = _window_cutoff(captured_at, horizon_hours)
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    root.mkdir(parents=True)
    if not source_payloads:
        raise UpcomingFixtureFetchError("K League schedule capture has no official JSON response payloads.")
    first_year, first_month, first_raw, _ = source_payloads[0]
    paths = UpcomingFixtureCapturePaths(
        output_dir=root,
        raw_source=root / f"official_schedule_{first_year}_{first_month:02d}.json",
        fixtures_csv=root / "fixtures.csv",
        rejected_json=root / "rejected.json",
        manifest_json=root / "manifest.json",
    )
    source_records: list[dict[str, object]] = []
    for year, month, raw_source, request_payload in source_payloads:
        raw_path = root / f"official_schedule_{year}_{month:02d}.json"
        raw_path.write_bytes(raw_source)
        source_records.append(
            {
                "url": source_url,
                "request": request_payload,
                "raw_path": raw_path.name,
                "raw_sha256": hashlib.sha256(raw_source).hexdigest(),
                "raw_bytes": len(raw_source),
            }
        )
    _write_fixtures_csv(paths.fixtures_csv, parsed.fixtures)
    _write_json_new(
        paths.rejected_json,
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_rejections",
            "competition_id": "k_league_1",
            "captured_at_utc": _utc_iso(captured_at),
            "rejected": parsed.rejected,
        },
    )
    _write_json_new(
        paths.manifest_json,
        {
            "schema_version": 2,
            "record_type": "upcoming_fixture_capture",
            "competition_id": "k_league_1",
            "result_scope": "ft90",
            "sources": {
                "name": KLEAGUE_SOURCE_NAME,
                "responses": source_records,
            },
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(cutoff),
            },
            "coverage": {
                "official_before_match_candidate_count": parsed.source_candidate_count,
                "accepted_fixture_count": len(parsed.fixtures),
                "rejected_fixture_count": len(parsed.rejected),
            },
            "artifacts": {
                "fixtures_csv": {
                    "path": paths.fixtures_csv.name,
                    "sha256": _sha256_file(paths.fixtures_csv),
                },
                "rejected_json": {
                    "path": paths.rejected_json.name,
                    "sha256": _sha256_file(paths.rejected_json),
                },
            },
            "validation": {
                "official_kleague1_event_ids_required": True,
                "official_team_ids_retained": True,
                "training_team_identity_must_resolve_uniquely": True,
                "only_future_matches_within_window": True,
                "existing_outputs_refused": True,
            },
        },
    )
    return paths


def write_espn_league_schedule_capture(
    *,
    output_dir: str | Path,
    competition_id: str,
    source_name: str,
    source_payloads: list[tuple[int, bytes, Mapping[str, object]]],
    parsed: ParsedUpcomingFixtures,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str,
) -> UpcomingFixtureCapturePaths:
    """Persist immutable ESPN scoreboard evidence for one isolated competition."""
    if not source_payloads:
        raise UpcomingFixtureFetchError("ESPN league capture has no scoreboard response payloads.")
    if not competition_id.strip() or not source_name.strip():
        raise UpcomingFixtureFetchError("ESPN league capture requires a competition ID and source name.")
    captured_at = _as_utc(captured_at_utc)
    cutoff = _window_cutoff(captured_at, horizon_hours)
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    root.mkdir(parents=True)

    raw_hashes = {year: hashlib.sha256(raw_source).hexdigest() for year, raw_source, _ in source_payloads}
    first_year, _, _ = source_payloads[0]
    paths = UpcomingFixtureCapturePaths(
        output_dir=root,
        raw_source=root / f"espn_scoreboard_{first_year}.json",
        fixtures_csv=root / "fixtures.csv",
        rejected_json=root / "rejected.json",
        manifest_json=root / "manifest.json",
    )
    source_records: list[dict[str, object]] = []
    for year, raw_source, _ in source_payloads:
        raw_path = root / f"espn_scoreboard_{year}.json"
        raw_path.write_bytes(raw_source)
        source_records.append(
            {
                "url": _espn_scoreboard_url(source_url, year),
                "raw_path": raw_path.name,
                "raw_sha256": raw_hashes[year],
                "raw_bytes": len(raw_source),
            }
        )
    fixtures = [
        UpcomingFixture(
            **{
                **asdict(fixture),
                "source_payload_sha256": fixture.source_payload_sha256
                or raw_hashes[int(fixture.kickoff_utc[:4])],
            }
        )
        for fixture in parsed.fixtures
    ]
    _write_fixtures_csv(paths.fixtures_csv, fixtures)
    _write_json_new(
        paths.rejected_json,
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_rejections",
            "competition_id": competition_id,
            "captured_at_utc": _utc_iso(captured_at),
            "rejected": parsed.rejected,
        },
    )
    _write_json_new(
        paths.manifest_json,
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture",
            "competition_id": competition_id,
            "result_scope": "ft90",
            "sources": {"name": source_name, "responses": source_records},
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(cutoff),
            },
            "coverage": {
                "official_pre_match_candidate_count": parsed.source_candidate_count,
                "accepted_fixture_count": len(fixtures),
                "rejected_fixture_count": len(parsed.rejected),
            },
            "artifacts": {
                "fixtures_csv": {
                    "path": paths.fixtures_csv.name,
                    "sha256": _sha256_file(paths.fixtures_csv),
                },
                "rejected_json": {
                    "path": paths.rejected_json.name,
                    "sha256": _sha256_file(paths.rejected_json),
                },
            },
            "validation": {
                "espn_event_ids_required": True,
                "official_team_ids_retained": True,
                "training_team_identity_must_resolve_uniquely": True,
                "only_pre_match_events_within_window": True,
                "existing_outputs_refused": True,
            },
        },
    )
    return paths


def write_espn_brazil_serie_a_schedule_capture(
    *,
    output_dir: str | Path,
    source_payloads: list[tuple[int, bytes, Mapping[str, object]]],
    parsed: ParsedUpcomingFixtures,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str = ESPN_BRAZIL_SERIE_A_SCOREBOARD_ENDPOINT,
) -> UpcomingFixtureCapturePaths:
    """Backward-compatible Brazilian Serie A wrapper around the generic ESPN writer."""
    return write_espn_league_schedule_capture(
        output_dir=output_dir,
        competition_id="brazil_serie_a",
        source_name=ESPN_BRAZIL_SERIE_A_SOURCE_NAME,
        source_payloads=source_payloads,
        parsed=parsed,
        captured_at_utc=captured_at_utc,
        horizon_hours=horizon_hours,
        source_url=source_url,
    )


def write_sporttery_brazil_serie_a_schedule_capture(
    *,
    output_dir: str | Path,
    raw_source: bytes,
    parsed: ParsedUpcomingFixtures,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str = SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_URL,
    raw_filename: str = "official_schedule.html",
) -> UpcomingFixtureCapturePaths:
    """Persist one immutable official Sporttery schedule capture for Brazilian Serie A."""
    if not raw_source:
        raise UpcomingFixtureFetchError("Sporttery Brazilian Serie A capture has an empty raw HTML source.")
    captured_at = _as_utc(captured_at_utc)
    cutoff = _window_cutoff(captured_at, horizon_hours)
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    if raw_filename not in {"official_schedule.html", "official_schedule.json"}:
        raise UpcomingFixtureFetchError("Sporttery capture raw filename must identify HTML or JSON evidence.")
    root.mkdir(parents=True)
    raw_sha256 = hashlib.sha256(raw_source).hexdigest()
    paths = UpcomingFixtureCapturePaths(
        output_dir=root,
        raw_source=root / raw_filename,
        fixtures_csv=root / "fixtures.csv",
        rejected_json=root / "rejected.json",
        manifest_json=root / "manifest.json",
    )
    paths.raw_source.write_bytes(raw_source)
    fixtures = [
        UpcomingFixture(
            **{
                **asdict(fixture),
                "source_payload_sha256": fixture.source_payload_sha256 or raw_sha256,
            }
        )
        for fixture in parsed.fixtures
    ]
    _write_fixtures_csv(paths.fixtures_csv, fixtures)
    _write_json_new(
        paths.rejected_json,
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_rejections",
            "competition_id": "brazil_serie_a",
            "captured_at_utc": _utc_iso(captured_at),
            "rejected": parsed.rejected,
        },
    )
    _write_json_new(
        paths.manifest_json,
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture",
            "competition_id": "brazil_serie_a",
            "result_scope": "ft90",
            "sources": {
                "name": SPORTTERY_BRAZIL_SERIE_A_SOURCE_NAME,
                "responses": [
                    {
                        "url": source_url,
                        "raw_path": paths.raw_source.name,
                        "raw_sha256": raw_sha256,
                        "raw_bytes": len(raw_source),
                    }
                ],
            },
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(cutoff),
            },
            "coverage": {
                "official_brazil_serie_a_candidate_count": parsed.source_candidate_count,
                "accepted_fixture_count": len(fixtures),
                "rejected_fixture_count": len(parsed.rejected),
            },
            "artifacts": {
                "fixtures_csv": {
                    "path": paths.fixtures_csv.name,
                    "sha256": _sha256_file(paths.fixtures_csv),
                },
                "rejected_json": {
                    "path": paths.rejected_json.name,
                    "sha256": _sha256_file(paths.rejected_json),
                },
            },
            "validation": {
                "official_sporttery_match_ids_required": True,
                "official_team_ids_retained": True,
                "training_team_identity_must_resolve_uniquely": True,
                "only_future_matches_within_window": True,
                "existing_outputs_refused": True,
            },
        },
    )
    return paths


def _espn_required_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UpcomingFixtureFetchError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _espn_single_competition(event: Mapping[str, object]) -> Mapping[str, object]:
    competitions = event.get("competitions")
    if not isinstance(competitions, list) or len(competitions) != 1:
        raise UpcomingFixtureFetchError("ESPN event must contain exactly one competition.")
    competition = competitions[0]
    if not isinstance(competition, Mapping):
        raise UpcomingFixtureFetchError("ESPN event competition must be an object.")
    return competition


def _espn_event_status_state(
    competition: Mapping[str, object], event: Mapping[str, object]
) -> str:
    raw_status = competition.get("status", event.get("status"))
    if not isinstance(raw_status, Mapping):
        raise UpcomingFixtureFetchError("ESPN event status must be an object.")
    status_type = raw_status.get("type")
    if not isinstance(status_type, Mapping):
        raise UpcomingFixtureFetchError("ESPN event status type must be an object.")
    return _espn_required_text(status_type.get("state"), "ESPN event status state").casefold()


def _espn_upcoming_competitors(competition: Mapping[str, object]) -> dict[str, dict[str, str]]:
    competitors = competition.get("competitors")
    if not isinstance(competitors, list) or len(competitors) != 2:
        raise UpcomingFixtureFetchError("ESPN event must contain exactly two competitors.")
    sides: dict[str, dict[str, str]] = {}
    for raw_competitor in competitors:
        if not isinstance(raw_competitor, Mapping):
            raise UpcomingFixtureFetchError("ESPN competitor must be an object.")
        side = _espn_required_text(raw_competitor.get("homeAway"), "ESPN competitor homeAway").casefold()
        if side not in {"home", "away"} or side in sides:
            raise UpcomingFixtureFetchError("ESPN event must contain one home and one away competitor.")
        team = raw_competitor.get("team")
        if not isinstance(team, Mapping):
            raise UpcomingFixtureFetchError("ESPN competitor team must be an object.")
        sides[side] = {
            "team_id": _espn_required_text(team.get("id"), "ESPN competitor team id"),
            "name": _espn_required_text(
                team.get("displayName", team.get("name")), "ESPN competitor team name"
            ),
        }
    if set(sides) != {"home", "away"}:
        raise UpcomingFixtureFetchError("ESPN event must contain one home and one away competitor.")
    return sides


def _parse_espn_utc_timestamp(value: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise UpcomingFixtureFetchError(f"ESPN event kickoff is not ISO-8601: {value!r}.") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise UpcomingFixtureFetchError("ESPN event kickoff must include a UTC offset.")
    return timestamp.astimezone(timezone.utc)


def _calendar_years(as_of_utc: datetime, horizon_hours: int) -> list[int]:
    start = _as_utc(as_of_utc).year
    end = _window_cutoff(as_of_utc, horizon_hours).year
    return list(range(start, end + 1))


def _season_for_kickoff(kickoff_utc: datetime, season_start_month: int) -> str:
    if not 1 <= season_start_month <= 12:
        raise UpcomingFixtureFetchError("ESPN league season start month must be between 1 and 12.")
    kickoff = _as_utc(kickoff_utc)
    start_year = kickoff.year if kickoff.month >= season_start_month else kickoff.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def _espn_scoreboard_url(source_url: str, year: int) -> str:
    separator = "&" if "?" in source_url else "?"
    return f"{source_url}{separator}dates={year}&limit=1000"


def _get_espn_json_bytes(
    source_url: str,
    *,
    timeout_seconds: float,
    proxy_url: str | None,
) -> bytes:
    request = Request(
        source_url,
        headers={"Accept": "application/json", "User-Agent": "wc90-upcoming-fixture-capture/1.0"},
    )
    try:
        if proxy_url:
            opener = build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
            with opener.open(request, timeout=timeout_seconds) as response:
                return response.read()
        with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - fixed ESPN endpoint.
            return response.read()
    except (URLError, TimeoutError, OSError) as exc:
        raise UpcomingFixtureFetchError(
            f"Unable to retrieve ESPN Brazilian Serie A scoreboard {source_url}: {exc}"
        ) from exc


def _get_sporttery_json_bytes(
    source_url: str,
    *,
    timeout_seconds: float,
    proxy_url: str | None,
) -> bytes:
    request = Request(
        source_url,
        headers={
            "Accept": "application/json",
            "User-Agent": "wc90-upcoming-fixture-capture/1.0",
        },
    )
    try:
        proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else {}
        opener = build_opener(ProxyHandler(proxies))
        with opener.open(request, timeout=timeout_seconds) as response:
            return response.read()
    except (URLError, TimeoutError, OSError) as exc:
        raise UpcomingFixtureFetchError(
            f"Unable to retrieve China Sport Lottery football schedule API {source_url}: {exc}"
        ) from exc


def _write_failed_sporttery_brazil_serie_a_capture(
    *,
    output_dir: str | Path,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str,
    error: str,
) -> None:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    root.mkdir(parents=True)
    captured_at = _as_utc(captured_at_utc)
    _write_json_new(
        root / "manifest.json",
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture_failure",
            "competition_id": "brazil_serie_a",
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(_window_cutoff(captured_at, horizon_hours)),
            },
            "source": {"name": SPORTTERY_BRAZIL_SERIE_A_SOURCE_NAME, "url": source_url},
            "outcome": "network_unavailable",
            "error": error,
            "validation": {"existing_outputs_refused": True},
        },
    )


def _write_failed_espn_brazil_serie_a_capture(
    *,
    output_dir: str | Path,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str,
    error: str,
) -> None:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    root.mkdir(parents=True)
    captured_at = _as_utc(captured_at_utc)
    _write_json_new(
        root / "manifest.json",
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture_failure",
            "competition_id": "brazil_serie_a",
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(_window_cutoff(captured_at, horizon_hours)),
            },
            "source": {"name": ESPN_BRAZIL_SERIE_A_SOURCE_NAME, "url": source_url},
            "outcome": "network_unavailable",
            "error": error,
            "validation": {"existing_outputs_refused": True},
        },
    )


def _write_failed_espn_league_capture(
    *,
    output_dir: str | Path,
    competition_id: str,
    source_name: str,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str,
    error: str,
) -> None:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    root.mkdir(parents=True)
    captured_at = _as_utc(captured_at_utc)
    _write_json_new(
        root / "manifest.json",
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture_failure",
            "competition_id": competition_id,
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(_window_cutoff(captured_at, horizon_hours)),
            },
            "source": {"name": source_name, "url": source_url},
            "outcome": "network_unavailable",
            "error": error,
            "validation": {"existing_outputs_refused": True},
        },
    )


def _download_bytes(source_url: str, *, timeout_seconds: float) -> bytes:
    request = Request(
        source_url,
        headers={"Accept": "text/html", "User-Agent": "wc90-upcoming-fixture-capture/1.0"},
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - supplied source URL is audited.
            return response.read()
    except (URLError, TimeoutError, OSError) as exc:
        raise UpcomingFixtureFetchError(
            f"Unable to retrieve official K League schedule {source_url}: {exc}"
        ) from exc


def _post_kleague_schedule_json(
    source_url: str,
    *,
    request_payload: dict[str, object],
    timeout_seconds: float,
    proxy_url: str | None,
) -> bytes:
    encoded = json.dumps(request_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    request = Request(
        source_url,
        data=encoded,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "wc90-upcoming-fixture-capture/1.0",
        },
        method="POST",
    )
    try:
        if proxy_url:
            opener = build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
            with opener.open(request, timeout=timeout_seconds) as response:
                return response.read()
        with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 - official fixed endpoint.
            return response.read()
    except (URLError, TimeoutError, OSError) as exc:
        raise UpcomingFixtureFetchError(
            f"Unable to retrieve official K League schedule API {source_url}: {exc}"
        ) from exc


def _write_failed_kleague_capture(
    *,
    output_dir: str | Path,
    captured_at_utc: datetime,
    horizon_hours: int,
    source_url: str,
    error: str,
) -> None:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to replace an upcoming-fixture capture: {root}")
    root.mkdir(parents=True)
    captured_at = _as_utc(captured_at_utc)
    _write_json_new(
        root / "manifest.json",
        {
            "schema_version": 1,
            "record_type": "upcoming_fixture_capture_failure",
            "competition_id": "k_league_1",
            "captured_at_utc": _utc_iso(captured_at),
            "window": {
                "horizon_hours": horizon_hours,
                "starts_after_utc": _utc_iso(captured_at),
                "ends_at_or_before_utc": _utc_iso(_window_cutoff(captured_at, horizon_hours)),
            },
            "source": {"name": KLEAGUE_SOURCE_NAME, "url": source_url},
            "outcome": "network_unavailable",
            "error": error,
            "validation": {"existing_outputs_refused": True},
        },
    )


def _decoded_team(raw_team: tuple[str, str]) -> tuple[str, str]:
    source_id, name = raw_team
    decoded_id = html.unescape(source_id).strip()
    decoded_name = html.unescape(name).strip()
    if not decoded_id or not decoded_name:
        raise UpcomingFixtureFetchError("Official schedule contains an empty team ID or name.")
    return decoded_id, decoded_name


def _schedule_months(as_of_utc: datetime, horizon_hours: int) -> list[tuple[int, int]]:
    start = _as_utc(as_of_utc).astimezone(_KST).date()
    end = _window_cutoff(as_of_utc, horizon_hours).astimezone(_KST).date()
    months: list[tuple[int, int]] = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        months.append((cursor.year, cursor.month))
        cursor = date(cursor.year + 1, 1, 1) if cursor.month == 12 else date(cursor.year, cursor.month + 1, 1)
    return months


def _schedule_int(item: Mapping[str, object], field: str) -> int:
    value = item.get(field)
    if isinstance(value, bool):
        raise UpcomingFixtureFetchError(f"K League schedule field {field} must be an integer.")
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise UpcomingFixtureFetchError(f"K League schedule field {field} must be an integer.") from exc


def _schedule_text(item: Mapping[str, object], field: str) -> str:
    value = item.get(field)
    if not isinstance(value, str) or not value.strip():
        raise UpcomingFixtureFetchError(f"K League schedule field {field} must be a non-empty string.")
    return value.strip()


def _schedule_date(item: Mapping[str, object]) -> date:
    value = _schedule_text(item, "gameDate")
    matched = re.fullmatch(r"(\d{4})\.(\d{2})\.(\d{2})", value)
    if matched is None:
        raise UpcomingFixtureFetchError("K League schedule field gameDate must use YYYY.MM.DD format.")
    return date(int(matched.group(1)), int(matched.group(2)), int(matched.group(3)))


def _schedule_time(item: Mapping[str, object]) -> time:
    value = _schedule_text(item, "gameTime")
    matched = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", value)
    if matched is None:
        raise UpcomingFixtureFetchError("K League schedule field gameTime must use HH:MM format.")
    return time(int(matched.group(1)), int(matched.group(2)))


def _parse_json_bytes(payload_bytes: bytes, label: str) -> dict[str, object]:
    try:
        parsed = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UpcomingFixtureFetchError(f"{label} is not valid UTF-8 JSON.") from exc
    if not isinstance(parsed, dict):
        raise UpcomingFixtureFetchError(f"{label} must be a JSON object.")
    return parsed


def _merge_parsed_upcoming_fixtures(parts: Iterable[ParsedUpcomingFixtures]) -> ParsedUpcomingFixtures:
    fixtures: list[UpcomingFixture] = []
    rejected: list[dict[str, object]] = []
    candidates = 0
    for part in parts:
        fixtures.extend(part.fixtures)
        rejected.extend(part.rejected)
        candidates += part.source_candidate_count
    _validate_unique_fixture_identities(fixtures)
    return ParsedUpcomingFixtures(
        fixtures=sorted(fixtures, key=lambda item: (item.kickoff_utc, item.source_event_id)),
        rejected=rejected,
        source_candidate_count=candidates,
    )


def _validate_unique_fixture_identities(fixtures: Iterable[UpcomingFixture]) -> None:
    fixture_list = list(fixtures)
    fixture_keys = {
        (fixture.kickoff_utc, fixture.team_a_id, fixture.team_b_id) for fixture in fixture_list
    }
    if len(fixture_keys) != len(fixture_list):
        raise UpcomingFixtureFetchError("Official schedule contains duplicate upcoming fixture identities.")


def _normalize_team_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", html.unescape(value).casefold())


def _row_text(row_html: str) -> str:
    text = _TAG_PATTERN.sub(" ", row_html)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _window_cutoff(as_of_utc: datetime, horizon_hours: int) -> datetime:
    if horizon_hours <= 0:
        raise UpcomingFixtureFetchError("horizon_hours must be greater than zero.")
    return _as_utc(as_of_utc) + timedelta(hours=horizon_hours)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise UpcomingFixtureFetchError("as_of_utc must include a UTC offset.")
    return value.astimezone(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return _as_utc(value).isoformat().replace("+00:00", "Z")


def _write_fixtures_csv(path: Path, fixtures: list[UpcomingFixture]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIXTURE_FIELDS)
        writer.writeheader()
        for fixture in fixtures:
            row = asdict(fixture)
            row["neutral"] = "false"
            writer.writerow(row)


def _write_json_new(path: Path, payload: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
