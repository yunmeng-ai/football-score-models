from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math

from .schemas import TeamMatchRecord


class DomainEloError(ValueError):
    pass


@dataclass(frozen=True)
class DomainEloConfig:
    initial_rating: float = 1500.0
    k_factor: float = 20.0
    home_advantage_elo: float = 55.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_rating) or self.initial_rating <= 0:
            raise ValueError("initial_rating must be positive and finite.")
        if not math.isfinite(self.k_factor) or self.k_factor <= 0:
            raise ValueError("k_factor must be positive and finite.")
        if not math.isfinite(self.home_advantage_elo):
            raise ValueError("home_advantage_elo must be finite.")


def attach_pre_match_domain_elo(
    matches: list[TeamMatchRecord],
    *,
    competition_id: str,
    config: DomainEloConfig | None = None,
) -> list[TeamMatchRecord]:
    """Attach ratings formed only from results before each kickoff group."""
    if not competition_id:
        raise DomainEloError("competition_id is required for domain Elo.")
    if not matches:
        raise DomainEloError("At least one match is required for domain Elo.")
    if any(match.competition_id != competition_id for match in matches):
        raise DomainEloError("Every domain Elo match must match the requested competition_id.")

    settings = config or DomainEloConfig()
    ordered = sorted(enumerate(matches), key=lambda item: (_kickoff(item[1]), item[0]))
    enriched: list[TeamMatchRecord | None] = [None] * len(matches)
    ratings: dict[str, float] = {}
    prior_kickoff: datetime | None = None

    for group in _kickoff_groups(ordered):
        team_keys = [key for _, match in group for key in (_team_key(match.team_a_id), _team_key(match.team_b_id))]
        if len(team_keys) != len(set(team_keys)):
            raise DomainEloError("A team cannot appear more than once in a domain Elo kickoff group.")

        snapshots: list[tuple[int, TeamMatchRecord, str, str, float, float]] = []
        for index, match in group:
            team_a_key = _team_key(match.team_a_id)
            team_b_key = _team_key(match.team_b_id)
            rating_a = ratings.get(team_a_key, settings.initial_rating)
            rating_b = ratings.get(team_b_key, settings.initial_rating)
            enriched[index] = replace(
                match,
                team_a_domain_elo=rating_a,
                team_b_domain_elo=rating_b,
                domain_elo_as_of_utc=prior_kickoff,
            )
            snapshots.append((index, match, team_a_key, team_b_key, rating_a, rating_b))

        for _, match, team_a_key, team_b_key, rating_a, rating_b in snapshots:
            expected_a = _expected_home_result(match, rating_a, rating_b, settings.home_advantage_elo)
            actual_a = _actual_home_result(match)
            delta = settings.k_factor * (actual_a - expected_a)
            ratings[team_a_key] = rating_a + delta
            ratings[team_b_key] = rating_b - delta
        prior_kickoff = _kickoff(group[0][1])

    return [match for match in enriched if match is not None]


def _kickoff_groups(
    ordered: list[tuple[int, TeamMatchRecord]],
) -> list[list[tuple[int, TeamMatchRecord]]]:
    groups: list[list[tuple[int, TeamMatchRecord]]] = []
    for item in ordered:
        if not groups or _kickoff(groups[-1][0][1]) != _kickoff(item[1]):
            groups.append([item])
        else:
            groups[-1].append(item)
    return groups


def _kickoff(match: TeamMatchRecord) -> datetime:
    kickoff = match.kickoff_utc
    if kickoff is None or kickoff.tzinfo is None or kickoff.utcoffset() is None:
        raise DomainEloError("Domain Elo requires aware kickoff_utc for every match.")
    return kickoff.astimezone(timezone.utc)


def _team_key(team_id: str) -> str:
    if not team_id.strip():
        raise DomainEloError("Domain Elo requires team IDs.")
    return team_id.strip()


def _expected_home_result(
    match: TeamMatchRecord,
    rating_a: float,
    rating_b: float,
    home_advantage_elo: float,
) -> float:
    adjusted_a = rating_a if match.neutral else rating_a + home_advantage_elo
    return 1.0 / (1.0 + math.pow(10.0, (rating_b - adjusted_a) / 400.0))


def _actual_home_result(match: TeamMatchRecord) -> float:
    if match.ft_a > match.ft_b:
        return 1.0
    if match.ft_a < match.ft_b:
        return 0.0
    return 0.5
