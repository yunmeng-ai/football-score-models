from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from .schemas import MatchInput, TeamMatchRecord


@dataclass
class TeamRatings:
    attack: dict[str, float] = field(default_factory=dict)
    defence: dict[str, float] = field(default_factory=dict)
    half_attack: dict[str, float] = field(default_factory=dict)
    half_defence: dict[str, float] = field(default_factory=dict)
    second_half_attack: dict[str, float] = field(default_factory=dict)
    second_half_defence: dict[str, float] = field(default_factory=dict)
    average_goals: float = 1.25
    average_ht_goals: float = 0.55
    average_sh_goals: float = 0.70
    last_match_date: date | None = None


@dataclass
class VenueSplitTeamRatings:
    fallback: TeamRatings
    home_attack: dict[str, float] = field(default_factory=dict)
    home_defence: dict[str, float] = field(default_factory=dict)
    away_attack: dict[str, float] = field(default_factory=dict)
    away_defence: dict[str, float] = field(default_factory=dict)
    home_half_attack: dict[str, float] = field(default_factory=dict)
    home_half_defence: dict[str, float] = field(default_factory=dict)
    away_half_attack: dict[str, float] = field(default_factory=dict)
    away_half_defence: dict[str, float] = field(default_factory=dict)
    home_second_half_attack: dict[str, float] = field(default_factory=dict)
    home_second_half_defence: dict[str, float] = field(default_factory=dict)
    away_second_half_attack: dict[str, float] = field(default_factory=dict)
    away_second_half_defence: dict[str, float] = field(default_factory=dict)
    average_home_goals: float = 1.25
    average_away_goals: float = 1.25
    average_home_ht_goals: float = 0.55
    average_away_ht_goals: float = 0.55
    average_home_sh_goals: float = 0.70
    average_away_sh_goals: float = 0.70

    @property
    def last_match_date(self) -> date | None:
        return self.fallback.last_match_date


@dataclass
class RecentVenueSplitState:
    """Recent home/away ratings and their time-decayed effective sample sizes."""

    ratings: VenueSplitTeamRatings
    home_effective_matches: dict[str, float] = field(default_factory=dict)
    away_effective_matches: dict[str, float] = field(default_factory=dict)


@dataclass
class RecentVenueTotalPaceState:
    """Recent venue-specific total-goal pace and its time-decayed sample sizes."""

    home_pace: dict[str, float] = field(default_factory=dict)
    away_pace: dict[str, float] = field(default_factory=dict)
    home_effective_matches: dict[str, float] = field(default_factory=dict)
    away_effective_matches: dict[str, float] = field(default_factory=dict)
    average_total_goals: float = 2.5


def estimate_team_ratings(
    matches: list[TeamMatchRecord],
    l2: float = 4.0,
    half_l2: float = 6.0,
    reference_date: date | None = None,
    time_decay_half_life_days: float | None = None,
) -> TeamRatings:
    if not matches:
        raise ValueError("At least one match is required to estimate team ratings.")
    if time_decay_half_life_days is not None and time_decay_half_life_days <= 0:
        raise ValueError("Time-decay half-life must be greater than zero.")

    rating_date = reference_date or max(match.date for match in matches)
    if any(match.date > rating_date for match in matches):
        raise ValueError("Training matches cannot be later than the reference date.")

    weights = [
        _time_decay_weight(match.date, rating_date, time_decay_half_life_days)
        for match in matches
    ]
    teams = sorted({m.team_a for m in matches} | {m.team_b for m in matches})
    total_team_games = max(sum(weights) * 2, 1e-9)
    avg_goals = sum(weight * (m.ft_a + m.ft_b) for m, weight in zip(matches, weights)) / total_team_games
    avg_ht_goals = sum(weight * (m.ht_a + m.ht_b) for m, weight in zip(matches, weights)) / total_team_games
    avg_sh_goals = sum(weight * (m.sh_a + m.sh_b) for m, weight in zip(matches, weights)) / total_team_games

    attack: dict[str, float] = {}
    defence: dict[str, float] = {}
    half_attack: dict[str, float] = {}
    half_defence: dict[str, float] = {}
    second_half_attack: dict[str, float] = {}
    second_half_defence: dict[str, float] = {}

    for team in teams:
        played = [
            (match, weight)
            for match, weight in zip(matches, weights)
            if match.team_a == team or match.team_b == team
        ]
        goals_for = sum(weight * (m.ft_a if m.team_a == team else m.ft_b) for m, weight in played)
        goals_against = sum(weight * (m.ft_b if m.team_a == team else m.ft_a) for m, weight in played)
        ht_for = sum(weight * (m.ht_a if m.team_a == team else m.ht_b) for m, weight in played)
        ht_against = sum(weight * (m.ht_b if m.team_a == team else m.ht_a) for m, weight in played)
        sh_for = sum(weight * (m.sh_a if m.team_a == team else m.sh_b) for m, weight in played)
        sh_against = sum(weight * (m.sh_b if m.team_a == team else m.sh_a) for m, weight in played)

        games = sum(weight for _, weight in played)
        attack[team] = _ratio_with_shrinkage(goals_for, games, avg_goals, l2)
        defence[team] = _ratio_with_shrinkage(goals_against, games, avg_goals, l2)
        half_attack[team] = _ratio_with_shrinkage(ht_for, games, avg_ht_goals, half_l2)
        half_defence[team] = _ratio_with_shrinkage(ht_against, games, avg_ht_goals, half_l2)
        second_half_attack[team] = _ratio_with_shrinkage(sh_for, games, avg_sh_goals, half_l2)
        second_half_defence[team] = _ratio_with_shrinkage(sh_against, games, avg_sh_goals, half_l2)

    return TeamRatings(
        attack=attack,
        defence=defence,
        half_attack=half_attack,
        half_defence=half_defence,
        second_half_attack=second_half_attack,
        second_half_defence=second_half_defence,
        average_goals=max(avg_goals, 0.05),
        average_ht_goals=max(avg_ht_goals, 0.03),
        average_sh_goals=max(avg_sh_goals, 0.03),
        last_match_date=max(m.date for m in matches),
    )


def estimate_venue_split_team_ratings(
    matches: list[TeamMatchRecord],
    venue_l2: float = 8.0,
    venue_half_l2: float = 12.0,
    reference_date: date | None = None,
    time_decay_half_life_days: float | None = None,
) -> VenueSplitTeamRatings:
    if venue_l2 <= 0 or venue_half_l2 <= 0:
        raise ValueError("Venue split shrinkage values must be greater than zero.")
    fallback = estimate_team_ratings(
        matches,
        l2=venue_l2 / 2.0,
        half_l2=venue_half_l2 / 2.0,
        reference_date=reference_date,
        time_decay_half_life_days=time_decay_half_life_days,
    )
    rating_date = reference_date or max(match.date for match in matches)
    weights = [
        _time_decay_weight(match.date, rating_date, time_decay_half_life_days)
        for match in matches
    ]
    teams = sorted({match.team_a for match in matches} | {match.team_b for match in matches})
    total_weight = max(sum(weights), 1e-9)

    average_home_goals = _weighted_average(matches, weights, lambda match: match.ft_a, total_weight)
    average_away_goals = _weighted_average(matches, weights, lambda match: match.ft_b, total_weight)
    average_home_ht_goals = _weighted_average(matches, weights, lambda match: match.ht_a, total_weight)
    average_away_ht_goals = _weighted_average(matches, weights, lambda match: match.ht_b, total_weight)
    average_home_sh_goals = _weighted_average(matches, weights, lambda match: match.sh_a, total_weight)
    average_away_sh_goals = _weighted_average(matches, weights, lambda match: match.sh_b, total_weight)

    home_attack, home_defence, away_attack, away_defence = _venue_ratios(
        matches,
        weights,
        teams,
        home_for=lambda match: match.ft_a,
        home_against=lambda match: match.ft_b,
        away_for=lambda match: match.ft_b,
        away_against=lambda match: match.ft_a,
        average_home=average_home_goals,
        average_away=average_away_goals,
        shrinkage=venue_l2,
    )
    home_half_attack, home_half_defence, away_half_attack, away_half_defence = _venue_ratios(
        matches,
        weights,
        teams,
        home_for=lambda match: match.ht_a,
        home_against=lambda match: match.ht_b,
        away_for=lambda match: match.ht_b,
        away_against=lambda match: match.ht_a,
        average_home=average_home_ht_goals,
        average_away=average_away_ht_goals,
        shrinkage=venue_half_l2,
    )
    (
        home_second_half_attack,
        home_second_half_defence,
        away_second_half_attack,
        away_second_half_defence,
    ) = _venue_ratios(
        matches,
        weights,
        teams,
        home_for=lambda match: match.sh_a,
        home_against=lambda match: match.sh_b,
        away_for=lambda match: match.sh_b,
        away_against=lambda match: match.sh_a,
        average_home=average_home_sh_goals,
        average_away=average_away_sh_goals,
        shrinkage=venue_half_l2,
    )

    return VenueSplitTeamRatings(
        fallback=fallback,
        home_attack=home_attack,
        home_defence=home_defence,
        away_attack=away_attack,
        away_defence=away_defence,
        home_half_attack=home_half_attack,
        home_half_defence=home_half_defence,
        away_half_attack=away_half_attack,
        away_half_defence=away_half_defence,
        home_second_half_attack=home_second_half_attack,
        home_second_half_defence=home_second_half_defence,
        away_second_half_attack=away_second_half_attack,
        away_second_half_defence=away_second_half_defence,
        average_home_goals=max(average_home_goals, 0.05),
        average_away_goals=max(average_away_goals, 0.05),
        average_home_ht_goals=max(average_home_ht_goals, 0.03),
        average_away_ht_goals=max(average_away_ht_goals, 0.03),
        average_home_sh_goals=max(average_home_sh_goals, 0.03),
        average_away_sh_goals=max(average_away_sh_goals, 0.03),
    )


def estimate_recent_venue_split_state(
    matches: list[TeamMatchRecord],
    *,
    venue_l2: float = 8.0,
    venue_half_l2: float = 12.0,
    reference_date: date | None = None,
    time_decay_half_life_days: float,
) -> RecentVenueSplitState:
    """Estimate a recent, venue-separated state using only data available by the cutoff."""
    if time_decay_half_life_days <= 0:
        raise ValueError("Recent venue half-life must be greater than zero.")
    ratings = estimate_venue_split_team_ratings(
        matches,
        venue_l2=venue_l2,
        venue_half_l2=venue_half_l2,
        reference_date=reference_date,
        time_decay_half_life_days=time_decay_half_life_days,
    )
    rating_date = reference_date or max(match.date for match in matches)
    weights = [
        _time_decay_weight(match.date, rating_date, time_decay_half_life_days)
        for match in matches
    ]
    teams = sorted({match.team_a for match in matches} | {match.team_b for match in matches})
    home_effective_matches = {
        team: sum(
            weight
            for match, weight in zip(matches, weights)
            if match.team_a == team
        )
        for team in teams
    }
    away_effective_matches = {
        team: sum(
            weight
            for match, weight in zip(matches, weights)
            if match.team_b == team
        )
        for team in teams
    }
    return RecentVenueSplitState(
        ratings=ratings,
        home_effective_matches=home_effective_matches,
        away_effective_matches=away_effective_matches,
    )


def estimate_recent_venue_total_pace_state(
    matches: list[TeamMatchRecord],
    *,
    pace_l2: float = 6.0,
    reference_date: date | None = None,
    time_decay_half_life_days: float,
) -> RecentVenueTotalPaceState:
    """Estimate recent match tempo without changing either side's scoring share."""
    if not matches:
        raise ValueError("At least one match is required to estimate recent total-goal pace.")
    if pace_l2 <= 0:
        raise ValueError("Recent total-goal pace shrinkage must be greater than zero.")
    if time_decay_half_life_days <= 0:
        raise ValueError("Recent total-goal pace half-life must be greater than zero.")

    rating_date = reference_date or max(match.date for match in matches)
    if any(match.date > rating_date for match in matches):
        raise ValueError("Training matches cannot be later than the reference date.")
    weights = [
        _time_decay_weight(match.date, rating_date, time_decay_half_life_days)
        for match in matches
    ]
    total_weight = max(sum(weights), 1e-9)
    average_total_goals = max(
        sum(weight * (match.ft_a + match.ft_b) for match, weight in zip(matches, weights))
        / total_weight,
        0.05,
    )
    teams = sorted({match.team_a for match in matches} | {match.team_b for match in matches})

    def venue_pace(team: str, venue: str) -> tuple[float, float]:
        played = [
            (match, weight)
            for match, weight in zip(matches, weights)
            if (match.team_a if venue == "home" else match.team_b) == team
        ]
        effective_matches = sum(weight for _, weight in played)
        total_goals = sum(weight * (match.ft_a + match.ft_b) for match, weight in played)
        return (
            _ratio_with_shrinkage(total_goals, effective_matches, average_total_goals, pace_l2),
            effective_matches,
        )

    home_pairs = {team: venue_pace(team, "home") for team in teams}
    away_pairs = {team: venue_pace(team, "away") for team in teams}
    return RecentVenueTotalPaceState(
        home_pace={team: pace for team, (pace, _) in home_pairs.items()},
        away_pace={team: pace for team, (pace, _) in away_pairs.items()},
        home_effective_matches={team: matches for team, (_, matches) in home_pairs.items()},
        away_effective_matches={team: matches for team, (_, matches) in away_pairs.items()},
        average_total_goals=average_total_goals,
    )


def _time_decay_weight(
    match_date: date,
    reference_date: date,
    half_life_days: float | None,
) -> float:
    if half_life_days is None:
        return 1.0
    age_days = (reference_date - match_date).days
    return math.pow(0.5, age_days / half_life_days)


def _ratio_with_shrinkage(goals: float, games: float, average: float, l2: float) -> float:
    numerator = goals + l2 * average
    denominator = max(games + l2, 1e-9) * max(average, 1e-9)
    return max(numerator / denominator, 0.2)


def _weighted_average(
    matches: list[TeamMatchRecord],
    weights: list[float],
    scorer: Callable[[TeamMatchRecord], int],
    total_weight: float,
) -> float:
    return sum(weight * scorer(match) for match, weight in zip(matches, weights)) / total_weight


def _venue_ratios(
    matches: list[TeamMatchRecord],
    weights: list[float],
    teams: list[str],
    *,
    home_for: Callable[[TeamMatchRecord], int],
    home_against: Callable[[TeamMatchRecord], int],
    away_for: Callable[[TeamMatchRecord], int],
    away_against: Callable[[TeamMatchRecord], int],
    average_home: float,
    average_away: float,
    shrinkage: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    home_attack: dict[str, float] = {}
    home_defence: dict[str, float] = {}
    away_attack: dict[str, float] = {}
    away_defence: dict[str, float] = {}
    for team in teams:
        home_rows = [
            (match, weight)
            for match, weight in zip(matches, weights)
            if match.team_a == team
        ]
        away_rows = [
            (match, weight)
            for match, weight in zip(matches, weights)
            if match.team_b == team
        ]
        home_games = sum(weight for _, weight in home_rows)
        away_games = sum(weight for _, weight in away_rows)
        home_attack[team] = _ratio_with_shrinkage(
            sum(weight * home_for(match) for match, weight in home_rows),
            home_games,
            average_home,
            shrinkage,
        )
        home_defence[team] = _ratio_with_shrinkage(
            sum(weight * home_against(match) for match, weight in home_rows),
            home_games,
            average_away,
            shrinkage,
        )
        away_attack[team] = _ratio_with_shrinkage(
            sum(weight * away_for(match) for match, weight in away_rows),
            away_games,
            average_away,
            shrinkage,
        )
        away_defence[team] = _ratio_with_shrinkage(
            sum(weight * away_against(match) for match, weight in away_rows),
            away_games,
            average_home,
            shrinkage,
        )
    return home_attack, home_defence, away_attack, away_defence


def feature_strength_adjustment(match: MatchInput) -> tuple[float, float]:
    diff = 0.0
    if match.team_a_domain_elo is not None and match.team_b_domain_elo is not None:
        diff += (match.team_a_domain_elo - match.team_b_domain_elo) / 450.0
    elif match.team_a_elo is not None and match.team_b_elo is not None:
        diff += (match.team_a_elo - match.team_b_elo) / 450.0
    if match.team_a_fifa_points is not None and match.team_b_fifa_points is not None:
        diff += (match.team_a_fifa_points - match.team_b_fifa_points) / 1200.0
    if match.team_a_recent_form is not None and match.team_b_recent_form is not None:
        diff += (match.team_a_recent_form - match.team_b_recent_form) / 12.0
    if match.team_a_xg_form is not None and match.team_b_xg_form is not None:
        diff += (match.team_a_xg_form - match.team_b_xg_form) / 3.0

    adjustment_a = math.exp(max(min(diff, 0.5), -0.5))
    adjustment_b = math.exp(max(min(-diff, 0.5), -0.5))
    return adjustment_a, adjustment_b


def rest_adjustment(match: MatchInput) -> tuple[float, float]:
    if match.team_a_rest_days is None or match.team_b_rest_days is None:
        return 1.0, 1.0
    diff = max(min(match.team_a_rest_days - match.team_b_rest_days, 4.0), -4.0)
    factor = math.exp(diff * 0.025)
    return factor, 1.0 / factor
