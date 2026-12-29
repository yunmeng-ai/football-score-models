from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

from .calibration import calibrate_matrix_to_result_probs, implied_probs_from_decimal_odds
from .features import (
    RecentVenueTotalPaceState,
    RecentVenueSplitState,
    TeamRatings,
    VenueSplitTeamRatings,
    estimate_recent_venue_split_state,
    estimate_recent_venue_total_pace_state,
    estimate_team_ratings,
    estimate_venue_split_team_ratings,
    feature_strength_adjustment,
    rest_adjustment,
)
from .probability import (
    convolve_score_matrices,
    dixon_coles_adjusted_matrix,
    expected_goals,
    independent_score_matrix,
    matrix_to_score_probs,
    result_probabilities,
    three_regime_score_matrix,
    top_scorelines,
)
from .schemas import MatchInput, PredictionOutput, TeamMatchRecord
from .validation import validate_matches


class ScoreModel(Protocol):
    def fit(
        self,
        matches: list[TeamMatchRecord],
        reference_date: date | None = None,
    ) -> "ScoreModel":
        ...

    def predict(self, match: MatchInput) -> PredictionOutput:
        ...


@dataclass
class ModelConfig:
    max_goals: int = 7
    rho: float = -0.08
    l2: float = 4.0
    half_l2: float = 6.0
    venue_l2: float = 8.0
    venue_half_l2: float = 12.0
    odds_blend: float = 0.35
    home_advantage_goals: float = 0.10
    knockout_goal_discount: float = 0.94
    time_decay_half_life_days: float | None = None
    recent_venue_half_life_days: float | None = None
    recent_venue_max_weight: float = 0.25
    recent_venue_effective_matches: float = 4.0
    recent_total_pace_half_life_days: float | None = None
    recent_total_pace_max_weight: float = 0.30
    recent_total_pace_effective_matches: float = 4.0
    recent_total_pace_l2: float = 6.0
    two_stage_low_weight: float = 0.20
    two_stage_high_weight: float = 0.25
    two_stage_low_multiplier: float = 0.65


class PoissonBaselineModel:
    model_version = "poisson-baseline-0.1.0"

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self.ratings: TeamRatings | None = None

    def fit(
        self,
        matches: list[TeamMatchRecord],
        reference_date: date | None = None,
    ) -> "PoissonBaselineModel":
        validate_matches(matches)
        self.ratings = estimate_team_ratings(
            matches,
            self.config.l2,
            self.config.half_l2,
            reference_date=reference_date,
            time_decay_half_life_days=self.config.time_decay_half_life_days,
        )
        return self

    def predict(self, match: MatchInput) -> PredictionOutput:
        if self.ratings is None:
            raise RuntimeError("Model must be fitted before prediction.")
        ht_lambda_a, ht_lambda_b = self._lambdas(match, period="ht")
        sh_lambda_a, sh_lambda_b = self._lambdas(match, period="sh")

        ht_matrix = independent_score_matrix(ht_lambda_a, ht_lambda_b, self.config.max_goals)
        sh_matrix = independent_score_matrix(sh_lambda_a, sh_lambda_b, self.config.max_goals)
        ft_matrix = convolve_score_matrices(ht_matrix, sh_matrix, self.config.max_goals)
        ft_matrix = calibrate_matrix_to_result_probs(
            ft_matrix,
            implied_probs_from_decimal_odds(match.odds_a, match.odds_draw, match.odds_b),
            blend=self.config.odds_blend,
        )
        return self._prediction(match, ht_matrix, sh_matrix, ft_matrix)

    def _lambdas(self, match: MatchInput, period: str) -> tuple[float, float]:
        assert self.ratings is not None
        ratings = self.ratings
        if period == "ht":
            base = ratings.average_ht_goals
            attack = ratings.half_attack
            defence = ratings.half_defence
        elif period == "sh":
            base = ratings.average_sh_goals
            attack = ratings.second_half_attack
            defence = ratings.second_half_defence
        else:
            base = ratings.average_goals
            attack = ratings.attack
            defence = ratings.defence

        lambda_a = base * attack.get(match.team_a, 1.0) * defence.get(match.team_b, 1.0)
        lambda_b = base * attack.get(match.team_b, 1.0) * defence.get(match.team_a, 1.0)
        strength_a, strength_b = feature_strength_adjustment(match)
        rest_a, rest_b = rest_adjustment(match)
        lambda_a *= strength_a * rest_a
        lambda_b *= strength_b * rest_b

        if not match.neutral:
            lambda_a += self.config.home_advantage_goals
        if match.stage.lower() in {"round_of_16", "quarter_final", "semi_final", "final", "knockout"}:
            lambda_a *= self.config.knockout_goal_discount
            lambda_b *= self.config.knockout_goal_discount
        return max(lambda_a, 0.03), max(lambda_b, 0.03)

    def _prediction(
        self,
        match: MatchInput,
        ht_matrix: list[list[float]],
        sh_matrix: list[list[float]],
        ft_matrix: list[list[float]],
    ) -> PredictionOutput:
        assert self.ratings is not None
        ht_exp_a, ht_exp_b = expected_goals(ht_matrix)
        sh_exp_a, sh_exp_b = expected_goals(sh_matrix)
        ft_exp_a, ft_exp_b = expected_goals(ft_matrix)
        return PredictionOutput(
            ht_score_probs=matrix_to_score_probs(ht_matrix),
            ht_result_probs=result_probabilities(ht_matrix),
            second_half_score_probs=matrix_to_score_probs(sh_matrix),
            second_half_result_probs=result_probabilities(sh_matrix),
            ft90_score_probs=matrix_to_score_probs(ft_matrix),
            ft90_result_probs=result_probabilities(ft_matrix),
            expected_goals={
                "team_a_ht": ht_exp_a,
                "team_b_ht": ht_exp_b,
                "team_a_second_half": sh_exp_a,
                "team_b_second_half": sh_exp_b,
                "team_a_ft90": ft_exp_a,
                "team_b_ft90": ft_exp_b,
            },
            top_scorelines=top_scorelines(ft_matrix, limit=10),
            model_version=self._model_version(),
            data_as_of=(self.ratings.last_match_date or date.today()).isoformat(),
            metadata={
                "team_a": match.team_a,
                "team_b": match.team_b,
                "date": match.date.isoformat(),
                "stage": match.stage,
                "neutral": match.neutral,
                "time_decay_half_life_days": self.config.time_decay_half_life_days,
            },
        )

    def _model_version(self) -> str:
        half_life_days = self.config.time_decay_half_life_days
        if half_life_days is None:
            return self.model_version
        return f"{self.model_version}+time-decay-{half_life_days:g}d"


class DixonColesModel(PoissonBaselineModel):
    model_version = "dixon-coles-half-split-0.1.0"

    def predict(self, match: MatchInput) -> PredictionOutput:
        if self.ratings is None:
            raise RuntimeError("Model must be fitted before prediction.")
        ht_lambda_a, ht_lambda_b = self._lambdas(match, period="ht")
        sh_lambda_a, sh_lambda_b = self._lambdas(match, period="sh")

        ht_matrix = dixon_coles_adjusted_matrix(
            ht_lambda_a,
            ht_lambda_b,
            self.config.rho,
            self.config.max_goals,
        )
        sh_matrix = dixon_coles_adjusted_matrix(
            sh_lambda_a,
            sh_lambda_b,
            self.config.rho * 0.6,
            self.config.max_goals,
        )
        ft_matrix = convolve_score_matrices(ht_matrix, sh_matrix, self.config.max_goals)
        ft_matrix = calibrate_matrix_to_result_probs(
            ft_matrix,
            implied_probs_from_decimal_odds(match.odds_a, match.odds_draw, match.odds_b),
            blend=self.config.odds_blend,
        )
        return self._prediction(match, ht_matrix, sh_matrix, ft_matrix)


class VenueSplitPoissonModel(PoissonBaselineModel):
    model_version = "venue-split-poisson-0.1.0"

    def fit(
        self,
        matches: list[TeamMatchRecord],
        reference_date: date | None = None,
    ) -> "VenueSplitPoissonModel":
        validate_matches(matches)
        self.recent_venue_state: RecentVenueSplitState | None = None
        self.recent_total_pace_state: RecentVenueTotalPaceState | None = None
        self.ratings = estimate_venue_split_team_ratings(
            matches,
            venue_l2=self.config.venue_l2,
            venue_half_l2=self.config.venue_half_l2,
            reference_date=reference_date,
            time_decay_half_life_days=self.config.time_decay_half_life_days,
        )
        if self.config.recent_venue_half_life_days is not None:
            if not 0.0 <= self.config.recent_venue_max_weight <= 1.0:
                raise ValueError("Recent venue maximum weight must be between zero and one.")
            if self.config.recent_venue_effective_matches <= 0:
                raise ValueError("Recent venue effective matches must be greater than zero.")
            self.recent_venue_state = estimate_recent_venue_split_state(
                matches,
                venue_l2=self.config.venue_l2,
                venue_half_l2=self.config.venue_half_l2,
                reference_date=reference_date,
                time_decay_half_life_days=self.config.recent_venue_half_life_days,
            )
        if self.config.recent_total_pace_half_life_days is not None:
            if not 0.0 <= self.config.recent_total_pace_max_weight <= 1.0:
                raise ValueError("Recent total-goal pace maximum weight must be between zero and one.")
            if self.config.recent_total_pace_effective_matches <= 0:
                raise ValueError("Recent total-goal pace effective matches must be greater than zero.")
            self.recent_total_pace_state = estimate_recent_venue_total_pace_state(
                matches,
                pace_l2=self.config.recent_total_pace_l2,
                reference_date=reference_date,
                time_decay_half_life_days=self.config.recent_total_pace_half_life_days,
            )
        return self

    def _lambdas(self, match: MatchInput, period: str) -> tuple[float, float]:
        if match.neutral:
            return self._neutral_lambdas(match, period)
        if not isinstance(self.ratings, VenueSplitTeamRatings):
            raise RuntimeError("Venue split model must be fitted before prediction.")
        ratings = self.ratings
        if period == "ht":
            base_a = ratings.average_home_ht_goals
            base_b = ratings.average_away_ht_goals
            attack_a = ratings.home_half_attack
            defence_a = ratings.home_half_defence
            attack_b = ratings.away_half_attack
            defence_b = ratings.away_half_defence
        elif period == "sh":
            base_a = ratings.average_home_sh_goals
            base_b = ratings.average_away_sh_goals
            attack_a = ratings.home_second_half_attack
            defence_a = ratings.home_second_half_defence
            attack_b = ratings.away_second_half_attack
            defence_b = ratings.away_second_half_defence
        else:
            base_a = ratings.average_home_goals
            base_b = ratings.average_away_goals
            attack_a = ratings.home_attack
            defence_a = ratings.home_defence
            attack_b = ratings.away_attack
            defence_b = ratings.away_defence

        lambda_a = base_a * self._blended_venue_rating(
            attack_a,
            match.team_a,
            period,
            venue="home",
            rating_kind="attack",
        ) * self._blended_venue_rating(
            defence_b,
            match.team_b,
            period,
            venue="away",
            rating_kind="defence",
        )
        lambda_b = base_b * self._blended_venue_rating(
            attack_b,
            match.team_b,
            period,
            venue="away",
            rating_kind="attack",
        ) * self._blended_venue_rating(
            defence_a,
            match.team_a,
            period,
            venue="home",
            rating_kind="defence",
        )
        strength_a, strength_b = feature_strength_adjustment(match)
        rest_a, rest_b = rest_adjustment(match)
        lambda_a *= strength_a * rest_a
        lambda_b *= strength_b * rest_b
        pace_multiplier = self._recent_total_pace_multiplier(match)
        lambda_a *= pace_multiplier
        lambda_b *= pace_multiplier
        if match.stage.lower() in {"round_of_16", "quarter_final", "semi_final", "final", "knockout"}:
            lambda_a *= self.config.knockout_goal_discount
            lambda_b *= self.config.knockout_goal_discount
        return max(lambda_a, 0.03), max(lambda_b, 0.03)

    def _neutral_lambdas(self, match: MatchInput, period: str) -> tuple[float, float]:
        if not isinstance(self.ratings, VenueSplitTeamRatings):
            raise RuntimeError("Venue split model must be fitted before prediction.")
        ratings = self.ratings.fallback
        if period == "ht":
            base = ratings.average_ht_goals
            attack = ratings.half_attack
            defence = ratings.half_defence
        elif period == "sh":
            base = ratings.average_sh_goals
            attack = ratings.second_half_attack
            defence = ratings.second_half_defence
        else:
            base = ratings.average_goals
            attack = ratings.attack
            defence = ratings.defence
        lambda_a = base * attack.get(match.team_a, 1.0) * defence.get(match.team_b, 1.0)
        lambda_b = base * attack.get(match.team_b, 1.0) * defence.get(match.team_a, 1.0)
        strength_a, strength_b = feature_strength_adjustment(match)
        rest_a, rest_b = rest_adjustment(match)
        lambda_a *= strength_a * rest_a
        lambda_b *= strength_b * rest_b
        if match.stage.lower() in {"round_of_16", "quarter_final", "semi_final", "final", "knockout"}:
            lambda_a *= self.config.knockout_goal_discount
            lambda_b *= self.config.knockout_goal_discount
        return max(lambda_a, 0.03), max(lambda_b, 0.03)

    def _blended_venue_rating(
        self,
        long_ratings: dict[str, float],
        team: str,
        period: str,
        *,
        venue: str,
        rating_kind: str,
    ) -> float:
        long_rating = long_ratings.get(team, 1.0)
        recent_state = self.recent_venue_state
        if recent_state is None:
            return long_rating
        recent_ratings = _recent_venue_rating_map(
            recent_state.ratings,
            period,
            venue=venue,
            rating_kind=rating_kind,
        )
        recent_rating = recent_ratings.get(team, 1.0)
        effective_matches = (
            recent_state.home_effective_matches
            if venue == "home"
            else recent_state.away_effective_matches
        ).get(team, 0.0)
        weight = self.config.recent_venue_max_weight * effective_matches / (
            effective_matches + self.config.recent_venue_effective_matches
        )
        return long_rating * (max(recent_rating, 1e-9) / max(long_rating, 1e-9)) ** weight

    def _recent_total_pace_multiplier(self, match: MatchInput) -> float:
        state = self.recent_total_pace_state
        if state is None or match.neutral:
            return 1.0
        home_pace = state.home_pace.get(match.team_a, 1.0)
        away_pace = state.away_pace.get(match.team_b, 1.0)
        home_effective_matches = state.home_effective_matches.get(match.team_a, 0.0)
        away_effective_matches = state.away_effective_matches.get(match.team_b, 0.0)
        home_weight = self.config.recent_total_pace_max_weight * home_effective_matches / (
            home_effective_matches + self.config.recent_total_pace_effective_matches
        )
        away_weight = self.config.recent_total_pace_max_weight * away_effective_matches / (
            away_effective_matches + self.config.recent_total_pace_effective_matches
        )
        home_adjustment = max(home_pace, 1e-9) ** home_weight
        away_adjustment = max(away_pace, 1e-9) ** away_weight
        return (home_adjustment * away_adjustment) ** 0.5

    def _model_version(self) -> str:
        version = super()._model_version()
        if self.config.recent_venue_half_life_days is not None:
            version = (
                f"{version}+recent-venue-{self.config.recent_venue_half_life_days:g}d"
                f"-w{self.config.recent_venue_max_weight:g}"
                f"-e{self.config.recent_venue_effective_matches:g}"
            )
        if self.config.recent_total_pace_half_life_days is not None:
            version = (
                f"{version}+recent-pace-{self.config.recent_total_pace_half_life_days:g}d"
                f"-w{self.config.recent_total_pace_max_weight:g}"
                f"-e{self.config.recent_total_pace_effective_matches:g}"
            )
        return version


class TwoStageVenueScoreModel(VenueSplitPoissonModel):
    """Venue model with a three-regime 90-minute scoreline layer."""

    model_version = "two-stage-venue-score-0.1.0"

    def predict(self, match: MatchInput) -> PredictionOutput:
        base_prediction = super().predict(match)
        lambda_a, lambda_b = self._lambdas(match, period="ft")
        ft_matrix = three_regime_score_matrix(
            lambda_a,
            lambda_b,
            self.config.max_goals,
            low_weight=self.config.two_stage_low_weight,
            high_weight=self.config.two_stage_high_weight,
            low_multiplier=self.config.two_stage_low_multiplier,
        )
        odds_target = implied_probs_from_decimal_odds(
            match.odds_a,
            match.odds_draw,
            match.odds_b,
        )
        ft_matrix = calibrate_matrix_to_result_probs(
            ft_matrix,
            odds_target,
            blend=self.config.odds_blend,
        )
        expected_a, expected_b = expected_goals(ft_matrix)
        metadata = dict(base_prediction.metadata)
        metadata.update(
            {
                "scoreline_distribution": "three_regime_mixture",
                "regime_weights": {
                    "low": self.config.two_stage_low_weight,
                    "mid": 1.0
                    - self.config.two_stage_low_weight
                    - self.config.two_stage_high_weight,
                    "high": self.config.two_stage_high_weight,
                },
                "low_regime_multiplier": self.config.two_stage_low_multiplier,
                "odds_calibration_used": odds_target is not None,
            }
        )
        return PredictionOutput(
            ht_score_probs=base_prediction.ht_score_probs,
            ht_result_probs=base_prediction.ht_result_probs,
            second_half_score_probs=base_prediction.second_half_score_probs,
            second_half_result_probs=base_prediction.second_half_result_probs,
            ft90_score_probs=matrix_to_score_probs(ft_matrix, min_probability=0.0),
            ft90_result_probs=result_probabilities(ft_matrix),
            expected_goals={
                **base_prediction.expected_goals,
                "team_a_ft90": expected_a,
                "team_b_ft90": expected_b,
            },
            top_scorelines=top_scorelines(ft_matrix, limit=10),
            model_version=self._model_version(),
            data_as_of=base_prediction.data_as_of,
            metadata=metadata,
        )

    def _model_version(self) -> str:
        return (
            f"{self.model_version}+low{self.config.two_stage_low_weight:g}"
            f"-high{self.config.two_stage_high_weight:g}"
            f"-mult{self.config.two_stage_low_multiplier:g}"
        )


def _recent_venue_rating_map(
    ratings: VenueSplitTeamRatings,
    period: str,
    *,
    venue: str,
    rating_kind: str,
) -> dict[str, float]:
    if period == "ht":
        maps = {
            ("home", "attack"): ratings.home_half_attack,
            ("home", "defence"): ratings.home_half_defence,
            ("away", "attack"): ratings.away_half_attack,
            ("away", "defence"): ratings.away_half_defence,
        }
    elif period == "sh":
        maps = {
            ("home", "attack"): ratings.home_second_half_attack,
            ("home", "defence"): ratings.home_second_half_defence,
            ("away", "attack"): ratings.away_second_half_attack,
            ("away", "defence"): ratings.away_second_half_defence,
        }
    else:
        maps = {
            ("home", "attack"): ratings.home_attack,
            ("home", "defence"): ratings.home_defence,
            ("away", "attack"): ratings.away_attack,
            ("away", "defence"): ratings.away_defence,
        }
    return maps[(venue, rating_kind)]
