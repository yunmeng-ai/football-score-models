from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any


@dataclass(frozen=True)
class TeamMatchRecord:
    date: date
    team_a: str
    team_b: str
    neutral: bool
    stage: str
    ft_a: int
    ft_b: int
    ht_a: int
    ht_b: int
    team_a_elo: float | None = None
    team_b_elo: float | None = None
    elo_snapshot_date: date | None = None
    team_a_domain_elo: float | None = None
    team_b_domain_elo: float | None = None
    domain_elo_as_of_utc: datetime | None = None
    team_a_fifa_points: float | None = None
    team_b_fifa_points: float | None = None
    team_a_xg: float | None = None
    team_b_xg: float | None = None
    competition_id: str = ""
    season: str = ""
    team_a_id: str = ""
    team_b_id: str = ""
    kickoff_utc: datetime | None = None
    result_scope: str = "ft90"
    odds_a: float | None = None
    odds_draw: float | None = None
    odds_b: float | None = None
    odds_captured_at: datetime | None = None
    odds_provider: str = ""
    odds_source_url: str = ""
    odds_raw_payload_sha256: str = ""

    @property
    def sh_a(self) -> int:
        return self.ft_a - self.ht_a

    @property
    def sh_b(self) -> int:
        return self.ft_b - self.ht_b


@dataclass(frozen=True)
class MatchInput:
    date: date
    team_a: str
    team_b: str
    neutral: bool = True
    venue: str = ""
    stage: str = "group"
    team_a_rest_days: float | None = None
    team_b_rest_days: float | None = None
    team_a_elo: float | None = None
    team_b_elo: float | None = None
    elo_snapshot_date: date | None = None
    team_a_domain_elo: float | None = None
    team_b_domain_elo: float | None = None
    domain_elo_as_of_utc: datetime | None = None
    team_a_fifa_points: float | None = None
    team_b_fifa_points: float | None = None
    team_a_recent_form: float | None = None
    team_b_recent_form: float | None = None
    team_a_xg_form: float | None = None
    team_b_xg_form: float | None = None
    odds_a: float | None = None
    odds_draw: float | None = None
    odds_b: float | None = None
    odds_captured_at: datetime | None = None
    odds_provider: str = ""
    odds_source_url: str = ""
    odds_raw_payload_sha256: str = ""
    competition_id: str = ""
    season: str = ""
    team_a_id: str = ""
    team_b_id: str = ""
    kickoff_utc: datetime | None = None


@dataclass(frozen=True)
class ResultProbabilities:
    team_a_win: float
    draw: float
    team_b_win: float

    def as_dict(self) -> dict[str, float]:
        return {
            "team_a_win": self.team_a_win,
            "draw": self.draw,
            "team_b_win": self.team_b_win,
        }


@dataclass(frozen=True)
class PredictionOutput:
    ht_score_probs: dict[str, float]
    ht_result_probs: ResultProbabilities
    second_half_score_probs: dict[str, float]
    second_half_result_probs: ResultProbabilities
    ft90_score_probs: dict[str, float]
    ft90_result_probs: ResultProbabilities
    expected_goals: dict[str, float]
    top_scorelines: list[dict[str, Any]]
    model_version: str
    data_as_of: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ht_score_probs": self.ht_score_probs,
            "ht_result_probs": self.ht_result_probs.as_dict(),
            "second_half_score_probs": self.second_half_score_probs,
            "second_half_result_probs": self.second_half_result_probs.as_dict(),
            "ft90_score_probs": self.ft90_score_probs,
            "ft90_result_probs": self.ft90_result_probs.as_dict(),
            "expected_goals": self.expected_goals,
            "top_scorelines": self.top_scorelines,
            "model_version": self.model_version,
            "data_as_of": self.data_as_of,
            "metadata": self.metadata,
        }
