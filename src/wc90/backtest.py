from __future__ import annotations

from dataclasses import replace
from datetime import datetime, time, timezone

from .domain_elo import attach_pre_match_domain_elo
from .metrics import (
    aggregate_metrics,
    brier_score,
    goal_mae,
    half_goal_mae,
    log_loss,
    matrix_high_score_mass,
    ranked_probability_score,
    scoreline_negative_log_likelihood,
)
from .model import (
    DixonColesModel,
    ModelConfig,
    PoissonBaselineModel,
    TwoStageVenueScoreModel,
    VenueSplitPoissonModel,
)
from .schemas import MatchInput, PredictionOutput, TeamMatchRecord
from .validation import validate_matches


_COMPARISON_METRICS = (
    "log_loss",
    "brier_score",
    "ranked_probability_score",
    "scoreline_nll",
    "goal_mae",
    "half_goal_mae",
)
_NESTED_SELECTION_METRIC = "scoreline_nll"
_DRAW_CALIBRATION_BIN_EDGES = (0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 1.0)
_TOTAL_GOAL_THRESHOLDS = (3, 4, 5)
_TOTAL_GOAL_BANDS = ("0-2", "3", "4", "5+")
_COMMON_LOW_SCORELINES = frozenset({"1-1", "1-0", "0-1"})
_DISPLAY_SCORELINE_MIN_PROBABILITY = 0.05


def rolling_backtest(
    matches: list[TeamMatchRecord],
    min_train_matches: int = 8,
    config: ModelConfig | None = None,
    time_decay_half_life_days: float | None = 365.0,
    compare_clubelo: bool = False,
    compare_domain_elo: bool = False,
) -> dict[str, object]:
    validate_matches(matches)
    ordered = sorted(matches, key=_match_sort_key)
    if len(ordered) <= min_train_matches:
        raise ValueError("Not enough matches for rolling backtest.")

    model_specs = _model_specs(
        config or ModelConfig(),
        time_decay_half_life_days,
        compare_clubelo=compare_clubelo,
        compare_domain_elo=compare_domain_elo,
    )
    metric_rows: dict[str, list[dict[str, float]]] = {name: [] for name in model_specs}

    train: list[TeamMatchRecord] = []
    matches_evaluated = 0
    evaluation_groups = 0
    for group in _same_kickoff_groups(ordered):
        if len(train) >= min_train_matches:
            for actual in group:
                _append_metric_rows(metric_rows, train, actual, model_specs)
            matches_evaluated += len(group)
            evaluation_groups += 1
        train.extend(group)

    if matches_evaluated == 0:
        raise ValueError("Not enough prior matches before any kickoff group for rolling backtest.")

    report = {
        "matches_evaluated": matches_evaluated,
        "evaluation_groups": evaluation_groups,
        "same_kickoff_grouping": True,
        "min_train_matches": min_train_matches,
        "time_decay_half_life_days": time_decay_half_life_days,
        "metrics": _aggregate_model_metrics(metric_rows),
        "total_goal_calibration": _total_goal_calibration_report(metric_rows),
        "acceptance": _acceptance(metric_rows),
    }
    season_report = season_holdout_backtest(
        ordered,
        min_train_matches=min_train_matches,
        config=config,
        time_decay_half_life_days=time_decay_half_life_days,
        compare_clubelo=compare_clubelo,
        compare_domain_elo=compare_domain_elo,
    )
    report["season_holdout"] = season_report
    report["acceptance"]["time_decay_stable_by_season"] = _time_decay_is_stable(
        report["acceptance"],
        season_report["acceptance"],
    )
    return report


def clubelo_backtest(
    matches: list[TeamMatchRecord],
    min_train_matches: int = 8,
    config: ModelConfig | None = None,
    time_decay_half_life_days: float | None = 365.0,
) -> dict[str, object]:
    """Compare ClubElo candidates with no-Elo controls on the same eligible matches."""
    validate_matches(matches)
    _validate_clubelo_inputs(matches)
    eligible = [
        match
        for match in matches
        if match.team_a_elo is not None
        and match.team_b_elo is not None
        and match.elo_snapshot_date is not None
    ]
    report = rolling_backtest(
        eligible,
        min_train_matches=min_train_matches,
        config=config,
        time_decay_half_life_days=time_decay_half_life_days,
        compare_clubelo=True,
    )
    source_matches = len(matches)
    eligible_matches = len(eligible)
    report["clubelo"] = {
        "source_matches": source_matches,
        "eligible_matches": eligible_matches,
        "coverage": eligible_matches / source_matches if source_matches else 0.0,
        "excluded_missing_complete_elo": source_matches - eligible_matches,
    }
    rolling_acceptance = report["acceptance"]
    season_acceptance = report["season_holdout"]["acceptance"]
    rolling_acceptance["clubelo_stable_by_season"] = _clubelo_is_stable(
        rolling_acceptance,
        season_acceptance,
    )
    rolling_acceptance["clubelo_accepted"] = bool(
        rolling_acceptance["clubelo_stable_by_season"]
    )
    return report


def domain_elo_backtest(
    matches: list[TeamMatchRecord],
    *,
    competition_id: str,
    min_train_matches: int = 8,
    config: ModelConfig | None = None,
    time_decay_half_life_days: float | None = 365.0,
) -> dict[str, object]:
    """Compare same-competition, pre-kickoff Elo candidates with no-Elo controls."""
    validate_matches(matches)
    enriched = attach_pre_match_domain_elo(matches, competition_id=competition_id)
    report = rolling_backtest(
        enriched,
        min_train_matches=min_train_matches,
        config=config,
        time_decay_half_life_days=time_decay_half_life_days,
        compare_domain_elo=True,
    )
    report["domain_elo"] = {
        "source_matches": len(matches),
        "eligible_matches": len(enriched),
        "coverage": len(enriched) / len(matches) if matches else 0.0,
        "competition_id": competition_id,
    }
    rolling_acceptance = report["acceptance"]
    season_acceptance = report["season_holdout"]["acceptance"]
    rolling_acceptance["domain_elo_stable_by_season"] = _domain_elo_is_stable(
        rolling_acceptance,
        season_acceptance,
    )
    rolling_acceptance["domain_elo_accepted"] = bool(
        rolling_acceptance["domain_elo_stable_by_season"]
    )
    return report


def nested_venue_split_backtest(
    matches: list[TeamMatchRecord],
    *,
    min_train_matches: int = 8,
    candidate_configs: dict[str, ModelConfig] | None = None,
) -> dict[str, object]:
    """Evaluate a venue-split candidate with nested time-forward configuration selection."""
    validate_matches(matches)
    candidates = candidate_configs or _default_venue_split_candidates()
    if not candidates:
        raise ValueError("At least one venue split candidate configuration is required.")
    if any(not label.strip() for label in candidates):
        raise ValueError("Venue split candidate labels must be non-empty.")

    ordered = sorted(matches, key=_match_sort_key)
    seasonal_matches = _matches_by_season(ordered)
    metric_rows: dict[str, list[dict[str, float]]] = {
        "poisson_matched_control": [],
        "venue_split_poisson": [],
    }
    outer_seasons: dict[str, dict[str, object]] = {}
    skipped_seasons: dict[str, str] = {}
    train: list[TeamMatchRecord] = []
    training_seasons: list[str] = []
    matches_evaluated = 0

    for season, held_out_matches in seasonal_matches:
        if len(train) < min_train_matches:
            skipped_seasons[season] = (
                f"requires {min_train_matches} prior matches; only {len(train)} available"
            )
            train.extend(held_out_matches)
            training_seasons.append(season)
            continue

        selected_label, selected_config, inner_selection = _select_venue_split_config(
            train,
            candidates,
            min_train_matches=min_train_matches,
        )
        season_rows: dict[str, list[dict[str, float]]] = {
            "poisson_matched_control": [],
            "venue_split_poisson": [],
        }
        selected_specs = {
            "poisson_matched_control": (PoissonBaselineModel, selected_config, False, False),
            "venue_split_poisson": (VenueSplitPoissonModel, selected_config, False, False),
        }
        for actual in held_out_matches:
            _append_metric_rows(season_rows, train, actual, selected_specs)
        for name, rows in season_rows.items():
            metric_rows[name].extend(rows)
        outer_seasons[season] = {
            "matches_evaluated": len(held_out_matches),
            "training_matches": len(train),
            "training_seasons": list(training_seasons),
            "selected_candidate": selected_label,
            "selected_config": _model_config_dict(selected_config),
            "inner_selection": inner_selection,
            "metrics": _aggregate_model_metrics(season_rows),
            "draw_calibration": _draw_calibration_report(season_rows),
            "total_goal_calibration": _total_goal_calibration_report(season_rows),
        }
        matches_evaluated += len(held_out_matches)
        train.extend(held_out_matches)
        training_seasons.append(season)

    if matches_evaluated == 0:
        raise ValueError("Not enough prior matches before any outer season evaluation.")
    acceptance = _venue_split_acceptance(metric_rows)
    acceptance["venue_split_stable_by_outer_season"] = _venue_split_is_stable_by_outer_season(
        outer_seasons
    )
    acceptance["venue_split_accepted"] = bool(
        acceptance["venue_split_accepted"]
        and acceptance["venue_split_stable_by_outer_season"]
    )
    return {
        "method": "nested_forward_selection_by_season",
        "selection_metric": _NESTED_SELECTION_METRIC,
        "candidate_configs": {
            label: _model_config_dict(config) for label, config in sorted(candidates.items())
        },
        "matches_evaluated": matches_evaluated,
        "outer_seasons": outer_seasons,
        "skipped_seasons": skipped_seasons,
        "metrics": _aggregate_model_metrics(metric_rows),
        "draw_calibration": _draw_calibration_report(metric_rows),
        "total_goal_calibration": _total_goal_calibration_report(metric_rows),
        "acceptance": acceptance,
    }


def scoreline_bias_diagnostic(
    matches: list[TeamMatchRecord],
    *,
    competition_id: str,
    min_train_matches: int = 100,
    minimum_team_matches: int = 10,
    candidate_configs: dict[str, ModelConfig] | None = None,
    model_cls: type[VenueSplitPoissonModel] = VenueSplitPoissonModel,
) -> dict[str, object]:
    """Diagnose scoreline bias with nested selection and rolling outer predictions."""
    validate_matches(matches)
    if not competition_id.strip():
        raise ValueError("Competition ID is required for an isolated scoreline diagnostic.")
    if min_train_matches <= 0:
        raise ValueError("Minimum training matches must be greater than zero.")
    if minimum_team_matches <= 0:
        raise ValueError("Minimum team matches must be greater than zero.")
    mismatched = sorted(
        {
            match.competition_id
            for match in matches
            if match.competition_id and match.competition_id != competition_id
        }
    )
    if mismatched:
        raise ValueError(
            f"Scoreline diagnostic is isolated to {competition_id}; found {', '.join(mismatched)}."
        )

    candidates = candidate_configs or (
        _default_two_stage_candidates()
        if model_cls is TwoStageVenueScoreModel
        else _default_venue_split_candidates()
    )
    if not candidates:
        raise ValueError("At least one venue split candidate configuration is required.")
    ordered = sorted(matches, key=_match_sort_key)
    seasonal_matches = _matches_by_season(ordered)
    train: list[TeamMatchRecord] = []
    training_seasons: list[str] = []
    match_rows: list[dict[str, object]] = []
    outer_seasons: dict[str, dict[str, object]] = {}
    skipped_seasons: dict[str, str] = {}

    for season, held_out_matches in seasonal_matches:
        selection_train = list(train)
        if len(selection_train) < min_train_matches:
            skipped_seasons[season] = (
                f"requires {min_train_matches} prior matches; only {len(selection_train)} available"
            )
            train.extend(held_out_matches)
            training_seasons.append(season)
            continue
        try:
            selected_label, selected_config, inner_selection = _select_venue_split_config(
                selection_train,
                candidates,
                min_train_matches=min_train_matches,
                model_cls=model_cls,
            )
        except ValueError as exc:
            skipped_seasons[season] = str(exc)
            train.extend(held_out_matches)
            training_seasons.append(season)
            continue

        season_rows: list[dict[str, object]] = []
        evaluation_groups = 0
        for group in _same_kickoff_groups(held_out_matches):
            model = model_cls(selected_config).fit(
                train,
                reference_date=group[0].date,
            )
            training_matches = len(train)
            for actual in group:
                prediction = model.predict(_diagnostic_fixture(actual))
                row = _scoreline_diagnostic_row(
                    actual,
                    prediction,
                    season=season,
                    selected_candidate=selected_label,
                    training_matches=training_matches,
                )
                season_rows.append(row)
                match_rows.append(row)
            train.extend(group)
            evaluation_groups += 1

        outer_seasons[season] = {
            "matches_evaluated": len(season_rows),
            "evaluation_groups": evaluation_groups,
            "training_matches_at_selection": len(selection_train),
            "training_seasons": list(training_seasons),
            "selected_candidate": selected_label,
            "selected_config": _model_config_dict(selected_config),
            "inner_selection": inner_selection,
            "diagnostic": _scoreline_bias_summary(season_rows),
        }
        training_seasons.append(season)

    if not match_rows:
        raise ValueError("Not enough prior matches before any outer season scoreline diagnostic.")

    by_season = {
        season: _scoreline_bias_summary(
            [row for row in match_rows if row["season"] == season]
        )
        for season in outer_seasons
    }
    by_team = _team_scoreline_bias_report(match_rows)
    eligible_teams = [
        row for row in by_team if int(row["matches_evaluated"]) >= minimum_team_matches
    ]
    return {
        "schema_version": 1,
        "record_type": "scoreline_bias_diagnostic",
        "competition_id": competition_id,
        "method": "nested_forward_config_selection_with_rolling_outer_prediction",
        "model_family": model_cls.model_version,
        "selection_metric": _NESTED_SELECTION_METRIC,
        "same_kickoff_grouping": True,
        "min_train_matches": min_train_matches,
        "minimum_team_matches": minimum_team_matches,
        "candidate_configs": {
            label: _model_config_dict(config) for label, config in sorted(candidates.items())
        },
        "source_matches": len(ordered),
        "source_seasons": [season for season, _ in seasonal_matches],
        "pre_match_feature_coverage": _pre_match_feature_coverage(ordered),
        "matches_evaluated": len(match_rows),
        "overall": _scoreline_bias_summary(match_rows),
        "by_team": by_team,
        "by_season": by_season,
        "total_goal_bands": _total_goal_band_summary(match_rows),
        "outer_seasons": outer_seasons,
        "skipped_seasons": skipped_seasons,
        "rankings": {
            "minimum_team_matches": minimum_team_matches,
            "goals_for_underestimated": _rank_team_bias(eligible_teams, "goals_for_bias"),
            "goals_against_underestimated": _rank_team_bias(
                eligible_teams, "goals_against_bias"
            ),
            "total_goals_underestimated": _rank_team_bias(eligible_teams, "total_goals_bias"),
            "three_plus_underestimated": _rank_team_bias(eligible_teams, "three_plus_rate_gap"),
        },
        "match_diagnostics": match_rows,
    }


def nested_recent_venue_split_backtest(
    matches: list[TeamMatchRecord],
    *,
    min_train_matches: int = 8,
    candidate_configs: dict[str, ModelConfig] | None = None,
) -> dict[str, object]:
    """Evaluate a recent venue-state candidate against the selected long-term venue model."""
    validate_matches(matches)
    recent_candidates = candidate_configs or _default_recent_venue_candidates()
    if not recent_candidates:
        raise ValueError("At least one recent venue candidate configuration is required.")
    if any(not label.strip() for label in recent_candidates):
        raise ValueError("Recent venue candidate labels must be non-empty.")

    ordered = sorted(matches, key=_match_sort_key)
    seasonal_matches = _matches_by_season(ordered)
    metric_rows: dict[str, list[dict[str, float]]] = {
        "venue_split_baseline": [],
        "venue_split_recent_state": [],
    }
    outer_seasons: dict[str, dict[str, object]] = {}
    skipped_seasons: dict[str, str] = {}
    train: list[TeamMatchRecord] = []
    training_seasons: list[str] = []
    matches_evaluated = 0

    for season, held_out_matches in seasonal_matches:
        if len(train) < min_train_matches:
            skipped_seasons[season] = (
                f"requires {min_train_matches} prior matches; only {len(train)} available"
            )
            train.extend(held_out_matches)
            training_seasons.append(season)
            continue

        (
            selected_baseline_label,
            selected_baseline_config,
            baseline_inner_selection,
        ) = _select_venue_split_config(
            train,
            _default_venue_split_candidates(),
            min_train_matches=min_train_matches,
        )
        merged_recent_candidates = {
            label: _recent_candidate_with_baseline(selected_baseline_config, config)
            for label, config in recent_candidates.items()
        }
        (
            selected_recent_label,
            selected_recent_config,
            recent_inner_selection,
        ) = _select_venue_split_config(
            train,
            merged_recent_candidates,
            min_train_matches=min_train_matches,
        )
        season_rows: dict[str, list[dict[str, float]]] = {
            "venue_split_baseline": [],
            "venue_split_recent_state": [],
        }
        selected_specs = {
            "venue_split_baseline": (VenueSplitPoissonModel, selected_baseline_config, False, False),
            "venue_split_recent_state": (
                VenueSplitPoissonModel,
                selected_recent_config,
                False,
                False,
            ),
        }
        for actual in held_out_matches:
            _append_metric_rows(season_rows, train, actual, selected_specs)
        for name, rows in season_rows.items():
            metric_rows[name].extend(rows)
        outer_seasons[season] = {
            "matches_evaluated": len(held_out_matches),
            "training_matches": len(train),
            "training_seasons": list(training_seasons),
            "selected_baseline_candidate": selected_baseline_label,
            "selected_baseline_config": _model_config_dict(selected_baseline_config),
            "baseline_inner_selection": baseline_inner_selection,
            "selected_recent_candidate": selected_recent_label,
            "selected_recent_config": _model_config_dict(selected_recent_config),
            "recent_inner_selection": recent_inner_selection,
            "metrics": _aggregate_model_metrics(season_rows),
            "draw_calibration": _draw_calibration_report(season_rows),
            "total_goal_calibration": _total_goal_calibration_report(season_rows),
        }
        matches_evaluated += len(held_out_matches)
        train.extend(held_out_matches)
        training_seasons.append(season)

    if matches_evaluated == 0:
        raise ValueError("Not enough prior matches before any outer season evaluation.")
    acceptance = _recent_venue_acceptance(metric_rows)
    acceptance["recent_venue_stable_by_outer_season"] = _recent_venue_is_stable_by_outer_season(
        outer_seasons
    )
    acceptance["recent_venue_accepted"] = bool(
        acceptance["recent_venue_accepted"]
        and acceptance["recent_venue_stable_by_outer_season"]
    )
    return {
        "method": "nested_forward_selection_by_season",
        "selection_metric": _NESTED_SELECTION_METRIC,
        "candidate_configs": {
            label: _model_config_dict(config) for label, config in sorted(recent_candidates.items())
        },
        "matches_evaluated": matches_evaluated,
        "outer_seasons": outer_seasons,
        "skipped_seasons": skipped_seasons,
        "metrics": _aggregate_model_metrics(metric_rows),
        "draw_calibration": _draw_calibration_report(metric_rows),
        "total_goal_calibration": _total_goal_calibration_report(metric_rows),
        "acceptance": acceptance,
    }


def nested_recent_total_pace_backtest(
    matches: list[TeamMatchRecord],
    *,
    min_train_matches: int = 8,
    candidate_configs: dict[str, ModelConfig] | None = None,
) -> dict[str, object]:
    """Evaluate a shrunk recent total-goal pace candidate against the venue baseline."""
    validate_matches(matches)
    pace_candidates = candidate_configs or _default_recent_total_pace_candidates()
    if not pace_candidates:
        raise ValueError("At least one recent total-goal pace candidate configuration is required.")
    if any(not label.strip() for label in pace_candidates):
        raise ValueError("Recent total-goal pace candidate labels must be non-empty.")

    ordered = sorted(matches, key=_match_sort_key)
    seasonal_matches = _matches_by_season(ordered)
    metric_rows: dict[str, list[dict[str, float]]] = {
        "venue_split_baseline": [],
        "venue_split_recent_total_pace": [],
    }
    outer_seasons: dict[str, dict[str, object]] = {}
    skipped_seasons: dict[str, str] = {}
    train: list[TeamMatchRecord] = []
    training_seasons: list[str] = []
    matches_evaluated = 0

    for season, held_out_matches in seasonal_matches:
        if len(train) < min_train_matches:
            skipped_seasons[season] = (
                f"requires {min_train_matches} prior matches; only {len(train)} available"
            )
            train.extend(held_out_matches)
            training_seasons.append(season)
            continue

        (
            selected_baseline_label,
            selected_baseline_config,
            baseline_inner_selection,
        ) = _select_venue_split_config(
            train,
            _default_venue_split_candidates(),
            min_train_matches=min_train_matches,
        )
        merged_pace_candidates = {
            label: _recent_total_pace_candidate_with_baseline(selected_baseline_config, config)
            for label, config in pace_candidates.items()
        }
        (
            selected_pace_label,
            selected_pace_config,
            pace_inner_selection,
        ) = _select_venue_split_config(
            train,
            merged_pace_candidates,
            min_train_matches=min_train_matches,
        )
        season_rows: dict[str, list[dict[str, float]]] = {
            "venue_split_baseline": [],
            "venue_split_recent_total_pace": [],
        }
        selected_specs = {
            "venue_split_baseline": (VenueSplitPoissonModel, selected_baseline_config, False, False),
            "venue_split_recent_total_pace": (
                VenueSplitPoissonModel,
                selected_pace_config,
                False,
                False,
            ),
        }
        for actual in held_out_matches:
            _append_metric_rows(season_rows, train, actual, selected_specs)
        for name, rows in season_rows.items():
            metric_rows[name].extend(rows)
        outer_seasons[season] = {
            "matches_evaluated": len(held_out_matches),
            "training_matches": len(train),
            "training_seasons": list(training_seasons),
            "selected_baseline_candidate": selected_baseline_label,
            "selected_baseline_config": _model_config_dict(selected_baseline_config),
            "baseline_inner_selection": baseline_inner_selection,
            "selected_recent_total_pace_candidate": selected_pace_label,
            "selected_recent_total_pace_config": _model_config_dict(selected_pace_config),
            "recent_total_pace_inner_selection": pace_inner_selection,
            "metrics": _aggregate_model_metrics(season_rows),
            "draw_calibration": _draw_calibration_report(season_rows),
            "total_goal_calibration": _total_goal_calibration_report(season_rows),
        }
        matches_evaluated += len(held_out_matches)
        train.extend(held_out_matches)
        training_seasons.append(season)

    if matches_evaluated == 0:
        raise ValueError("Not enough prior matches before any outer season evaluation.")
    acceptance = _recent_total_pace_acceptance(metric_rows)
    acceptance["recent_total_pace_stable_by_outer_season"] = (
        _recent_total_pace_is_stable_by_outer_season(outer_seasons)
    )
    acceptance["recent_total_pace_accepted"] = bool(
        acceptance["recent_total_pace_accepted"]
        and acceptance["recent_total_pace_stable_by_outer_season"]
    )
    return {
        "method": "nested_forward_selection_by_season",
        "selection_metric": _NESTED_SELECTION_METRIC,
        "candidate_configs": {
            label: _model_config_dict(config) for label, config in sorted(pace_candidates.items())
        },
        "matches_evaluated": matches_evaluated,
        "outer_seasons": outer_seasons,
        "skipped_seasons": skipped_seasons,
        "metrics": _aggregate_model_metrics(metric_rows),
        "draw_calibration": _draw_calibration_report(metric_rows),
        "total_goal_calibration": _total_goal_calibration_report(metric_rows),
        "acceptance": acceptance,
    }


def select_venue_split_snapshot_config(
    matches: list[TeamMatchRecord],
    *,
    min_train_matches: int = 100,
    max_goals: int = 7,
    candidate_configs: dict[str, ModelConfig] | None = None,
) -> tuple[str, ModelConfig, dict[str, object]]:
    """Select one pre-declared venue-split configuration from historical matches only."""
    validate_matches(matches)
    if min_train_matches < 1:
        raise ValueError("min_train_matches must be at least 1.")
    candidates = candidate_configs or {
        label: replace(config, max_goals=max_goals)
        for label, config in _default_venue_split_candidates().items()
    }
    selected_label, selected_config, inner_selection = _select_venue_split_config(
        matches,
        candidates,
        min_train_matches=min_train_matches,
    )
    ordered = sorted(matches, key=_match_sort_key)
    selection = {
        **inner_selection,
        "candidate_configs": {
            label: _model_config_dict(config) for label, config in sorted(candidates.items())
        },
        "selected_candidate": selected_label,
        "selected_config": _model_config_dict(selected_config),
        "training_match_count": len(ordered),
        "training_max_kickoff_utc": _kickoff_key(ordered[-1]).isoformat().replace("+00:00", "Z"),
        "min_train_matches": min_train_matches,
        "same_kickoff_grouping": True,
    }
    return selected_label, selected_config, selection


def season_holdout_backtest(
    matches: list[TeamMatchRecord],
    min_train_matches: int = 8,
    config: ModelConfig | None = None,
    time_decay_half_life_days: float | None = 365.0,
    compare_clubelo: bool = False,
    compare_domain_elo: bool = False,
) -> dict[str, object]:
    validate_matches(matches)
    ordered = sorted(matches, key=_match_sort_key)
    model_specs = _model_specs(
        config or ModelConfig(),
        time_decay_half_life_days,
        compare_clubelo=compare_clubelo,
        compare_domain_elo=compare_domain_elo,
    )
    metric_rows: dict[str, list[dict[str, float]]] = {name: [] for name in model_specs}
    by_season: dict[str, dict[str, object]] = {}
    skipped_seasons: dict[str, str] = {}
    seasonal_matches = _matches_by_season(ordered)
    train: list[TeamMatchRecord] = []
    training_seasons: list[str] = []
    matches_evaluated = 0

    for season, held_out_matches in seasonal_matches:
        if len(train) < min_train_matches:
            skipped_seasons[season] = (
                f"requires {min_train_matches} prior matches; only {len(train)} available"
            )
            train.extend(held_out_matches)
            training_seasons.append(season)
            continue

        season_rows: dict[str, list[dict[str, float]]] = {name: [] for name in model_specs}
        for actual in held_out_matches:
            _append_metric_rows(season_rows, train, actual, model_specs)
        for name, rows in season_rows.items():
            metric_rows[name].extend(rows)
        by_season[season] = {
            "matches_evaluated": len(held_out_matches),
            "training_matches": len(train),
            "training_seasons": list(training_seasons),
            "metrics": _aggregate_model_metrics(season_rows),
            "total_goal_calibration": _total_goal_calibration_report(season_rows),
        }
        matches_evaluated += len(held_out_matches)
        train.extend(held_out_matches)
        training_seasons.append(season)

    return {
        "method": "forward_chaining_by_season",
        "matches_evaluated": matches_evaluated,
        "seasons_evaluated": len(by_season),
        "min_train_matches": min_train_matches,
        "time_decay_half_life_days": time_decay_half_life_days,
        "metrics": _aggregate_model_metrics(metric_rows),
        "total_goal_calibration": _total_goal_calibration_report(metric_rows),
        "by_season": by_season,
        "skipped_seasons": skipped_seasons,
        "acceptance": _acceptance(metric_rows),
    }


def _model_specs(
    config: ModelConfig,
    time_decay_half_life_days: float | None,
    compare_clubelo: bool = False,
    compare_domain_elo: bool = False,
) -> dict[str, tuple[type[PoissonBaselineModel], ModelConfig, bool, bool]]:
    if time_decay_half_life_days is not None and time_decay_half_life_days <= 0:
        raise ValueError("Time-decay half-life must be greater than zero.")
    if compare_clubelo and compare_domain_elo:
        raise ValueError("ClubElo and domain Elo comparisons must be run separately.")

    unweighted_config = replace(config, time_decay_half_life_days=None)
    specs: dict[str, tuple[type[PoissonBaselineModel], ModelConfig, bool, bool]] = {
        "poisson_baseline": (PoissonBaselineModel, unweighted_config, not compare_clubelo, False),
        "dixon_coles": (DixonColesModel, unweighted_config, not compare_clubelo, False),
    }
    if compare_clubelo:
        specs["poisson_clubelo"] = (PoissonBaselineModel, unweighted_config, True, False)
        specs["dixon_coles_clubelo"] = (DixonColesModel, unweighted_config, True, False)
    if compare_domain_elo:
        specs["poisson_domain_elo"] = (PoissonBaselineModel, unweighted_config, False, True)
        specs["dixon_coles_domain_elo"] = (DixonColesModel, unweighted_config, False, True)
    if time_decay_half_life_days is not None:
        decayed_config = replace(config, time_decay_half_life_days=time_decay_half_life_days)
        specs["poisson_time_decay"] = (
            PoissonBaselineModel,
            decayed_config,
            not compare_clubelo,
            False,
        )
        specs["dixon_coles_time_decay"] = (
            DixonColesModel,
            decayed_config,
            not compare_clubelo,
            False,
        )
        if compare_clubelo:
            specs["poisson_time_decay_clubelo"] = (
                PoissonBaselineModel,
                decayed_config,
                True,
                False,
            )
            specs["dixon_coles_time_decay_clubelo"] = (
                DixonColesModel,
                decayed_config,
                True,
                False,
            )
        if compare_domain_elo:
            specs["poisson_time_decay_domain_elo"] = (
                PoissonBaselineModel,
                decayed_config,
                False,
                True,
            )
            specs["dixon_coles_time_decay_domain_elo"] = (
                DixonColesModel,
                decayed_config,
                False,
                True,
            )
    return specs


def _default_venue_split_candidates() -> dict[str, ModelConfig]:
    return {
        "unweighted_v8_h12": ModelConfig(
            time_decay_half_life_days=None,
            venue_l2=8.0,
            venue_half_l2=12.0,
        ),
        "decay365_v8_h12": ModelConfig(
            time_decay_half_life_days=365.0,
            venue_l2=8.0,
            venue_half_l2=12.0,
        ),
        "decay365_v12_h18": ModelConfig(
            time_decay_half_life_days=365.0,
            venue_l2=12.0,
            venue_half_l2=18.0,
        ),
        "decay730_v12_h18": ModelConfig(
            time_decay_half_life_days=730.0,
            venue_l2=12.0,
            venue_half_l2=18.0,
        ),
    }


def _default_two_stage_candidates() -> dict[str, ModelConfig]:
    return {
        "regime_narrow": ModelConfig(
            time_decay_half_life_days=365.0,
            venue_l2=8.0,
            venue_half_l2=12.0,
            two_stage_low_weight=0.15,
            two_stage_high_weight=0.18,
            two_stage_low_multiplier=0.70,
        ),
        "regime_balanced": ModelConfig(
            time_decay_half_life_days=365.0,
            venue_l2=8.0,
            venue_half_l2=12.0,
            two_stage_low_weight=0.20,
            two_stage_high_weight=0.25,
            two_stage_low_multiplier=0.65,
        ),
        "regime_wide": ModelConfig(
            time_decay_half_life_days=365.0,
            venue_l2=8.0,
            venue_half_l2=12.0,
            two_stage_low_weight=0.25,
            two_stage_high_weight=0.30,
            two_stage_low_multiplier=0.60,
        ),
    }


def _default_recent_venue_candidates() -> dict[str, ModelConfig]:
    return {
        "recent60_w015_e3": ModelConfig(
            recent_venue_half_life_days=60.0,
            recent_venue_max_weight=0.15,
            recent_venue_effective_matches=3.0,
        ),
        "recent120_w015_e3": ModelConfig(
            recent_venue_half_life_days=120.0,
            recent_venue_max_weight=0.15,
            recent_venue_effective_matches=3.0,
        ),
        "recent60_w025_e4": ModelConfig(
            recent_venue_half_life_days=60.0,
            recent_venue_max_weight=0.25,
            recent_venue_effective_matches=4.0,
        ),
        "recent120_w025_e4": ModelConfig(
            recent_venue_half_life_days=120.0,
            recent_venue_max_weight=0.25,
            recent_venue_effective_matches=4.0,
        ),
    }


def _default_recent_total_pace_candidates() -> dict[str, ModelConfig]:
    return {
        "pace60_w03_e3": ModelConfig(
            recent_total_pace_half_life_days=60.0,
            recent_total_pace_max_weight=0.30,
            recent_total_pace_effective_matches=3.0,
            recent_total_pace_l2=6.0,
        ),
        "pace120_w03_e3": ModelConfig(
            recent_total_pace_half_life_days=120.0,
            recent_total_pace_max_weight=0.30,
            recent_total_pace_effective_matches=3.0,
            recent_total_pace_l2=6.0,
        ),
        "pace60_w05_e4": ModelConfig(
            recent_total_pace_half_life_days=60.0,
            recent_total_pace_max_weight=0.50,
            recent_total_pace_effective_matches=4.0,
            recent_total_pace_l2=6.0,
        ),
        "pace120_w05_e4": ModelConfig(
            recent_total_pace_half_life_days=120.0,
            recent_total_pace_max_weight=0.50,
            recent_total_pace_effective_matches=4.0,
            recent_total_pace_l2=6.0,
        ),
    }


def _recent_candidate_with_baseline(
    baseline_config: ModelConfig,
    recent_candidate: ModelConfig,
) -> ModelConfig:
    if recent_candidate.recent_venue_half_life_days is None:
        raise ValueError("Recent venue candidate must define a recent half-life.")
    return replace(
        baseline_config,
        recent_venue_half_life_days=recent_candidate.recent_venue_half_life_days,
        recent_venue_max_weight=recent_candidate.recent_venue_max_weight,
        recent_venue_effective_matches=recent_candidate.recent_venue_effective_matches,
    )


def _recent_total_pace_candidate_with_baseline(
    baseline_config: ModelConfig,
    pace_candidate: ModelConfig,
) -> ModelConfig:
    if pace_candidate.recent_total_pace_half_life_days is None:
        raise ValueError("Recent total-goal pace candidate must define a recent half-life.")
    return replace(
        baseline_config,
        recent_total_pace_half_life_days=pace_candidate.recent_total_pace_half_life_days,
        recent_total_pace_max_weight=pace_candidate.recent_total_pace_max_weight,
        recent_total_pace_effective_matches=pace_candidate.recent_total_pace_effective_matches,
        recent_total_pace_l2=pace_candidate.recent_total_pace_l2,
    )


def _select_venue_split_config(
    train: list[TeamMatchRecord],
    candidates: dict[str, ModelConfig],
    *,
    min_train_matches: int,
    model_cls: type[VenueSplitPoissonModel] = VenueSplitPoissonModel,
) -> tuple[str, ModelConfig, dict[str, object]]:
    candidate_metrics: dict[str, dict[str, float]] = {}
    candidate_evaluations: dict[str, int] = {}
    ordered = sorted(train, key=_match_sort_key)
    for label, config in candidates.items():
        rows: dict[str, list[dict[str, float]]] = {"candidate": []}
        inner_train: list[TeamMatchRecord] = []
        for group in _same_kickoff_groups(ordered):
            if len(inner_train) >= min_train_matches:
                specs = {"candidate": (model_cls, config, False, False)}
                for actual in group:
                    _append_metric_rows(rows, inner_train, actual, specs)
            inner_train.extend(group)
        if not rows["candidate"]:
            continue
        candidate_metrics[label] = aggregate_metrics(rows["candidate"])
        candidate_evaluations[label] = len(rows["candidate"])
    if not candidate_metrics:
        raise ValueError("Inner selection requires enough prior kickoff groups for evaluation.")
    selected_label = min(
        candidate_metrics,
        key=lambda label: (candidate_metrics[label][_NESTED_SELECTION_METRIC], label),
    )
    return selected_label, candidates[selected_label], {
        "selection_metric": _NESTED_SELECTION_METRIC,
        "matches_evaluated": candidate_evaluations[selected_label],
        "candidate_metrics": candidate_metrics,
        "candidate_matches_evaluated": candidate_evaluations,
    }


def _matches_by_season(matches: list[TeamMatchRecord]) -> list[tuple[str, list[TeamMatchRecord]]]:
    grouped: dict[str, list[TeamMatchRecord]] = {}
    for match in matches:
        if not match.season:
            continue
        grouped.setdefault(match.season, []).append(match)
    return sorted(
        ((season, sorted(rows, key=_match_sort_key)) for season, rows in grouped.items()),
        key=lambda item: (_match_sort_key(item[1][0]), item[0]),
    )


def _same_kickoff_groups(matches: list[TeamMatchRecord]) -> list[list[TeamMatchRecord]]:
    groups: list[list[TeamMatchRecord]] = []
    for match in matches:
        if not groups or _kickoff_key(groups[-1][0]) != _kickoff_key(match):
            groups.append([match])
        else:
            groups[-1].append(match)
    return groups


def _match_sort_key(match: TeamMatchRecord) -> tuple[datetime, str, str, str]:
    return (
        _kickoff_key(match),
        match.team_a.casefold(),
        match.team_b.casefold(),
        match.stage.casefold(),
    )


def _kickoff_key(match: TeamMatchRecord) -> datetime:
    if match.kickoff_utc is not None:
        return match.kickoff_utc.astimezone(timezone.utc)
    return datetime.combine(match.date, time.min, tzinfo=timezone.utc)


def _diagnostic_fixture(actual: TeamMatchRecord) -> MatchInput:
    return MatchInput(
        date=actual.date,
        team_a=actual.team_a,
        team_b=actual.team_b,
        neutral=actual.neutral,
        stage=actual.stage,
        team_a_elo=actual.team_a_elo,
        team_b_elo=actual.team_b_elo,
        elo_snapshot_date=actual.elo_snapshot_date,
        team_a_domain_elo=actual.team_a_domain_elo,
        team_b_domain_elo=actual.team_b_domain_elo,
        domain_elo_as_of_utc=actual.domain_elo_as_of_utc,
        team_a_fifa_points=actual.team_a_fifa_points,
        team_b_fifa_points=actual.team_b_fifa_points,
        team_a_xg_form=actual.team_a_xg,
        team_b_xg_form=actual.team_b_xg,
        odds_a=actual.odds_a,
        odds_draw=actual.odds_draw,
        odds_b=actual.odds_b,
        odds_captured_at=actual.odds_captured_at,
        odds_provider=actual.odds_provider,
        odds_source_url=actual.odds_source_url,
        odds_raw_payload_sha256=actual.odds_raw_payload_sha256,
        competition_id=actual.competition_id,
        season=actual.season,
        team_a_id=actual.team_a_id,
        team_b_id=actual.team_b_id,
        kickoff_utc=actual.kickoff_utc,
    )


def _pre_match_feature_coverage(
    matches: list[TeamMatchRecord],
) -> dict[str, object]:
    source_matches = len(matches)

    def report(complete_matches: int) -> dict[str, float | int]:
        return {
            "complete_matches": complete_matches,
            "coverage_rate": complete_matches / source_matches if source_matches else 0.0,
        }

    complete_odds = sum(
        1
        for match in matches
        if match.odds_a is not None
        and match.odds_draw is not None
        and match.odds_b is not None
        and match.odds_captured_at is not None
        and bool(match.odds_provider)
        and bool(match.odds_source_url)
        and bool(match.odds_raw_payload_sha256)
        and match.odds_captured_at < _kickoff_key(match)
    )
    return {
        "source_matches": source_matches,
        "clubelo": report(
            sum(
                1
                for match in matches
                if match.team_a_elo is not None
                and match.team_b_elo is not None
                and match.elo_snapshot_date is not None
            )
        ),
        "domain_elo": report(
            sum(
                1
                for match in matches
                if match.team_a_domain_elo is not None
                and match.team_b_domain_elo is not None
                and match.domain_elo_as_of_utc is not None
            )
        ),
        "xg_form": report(
            sum(
                1
                for match in matches
                if match.team_a_xg is not None and match.team_b_xg is not None
            )
        ),
        "pre_match_odds": report(complete_odds),
    }


def _scoreline_diagnostic_row(
    actual: TeamMatchRecord,
    prediction: PredictionOutput,
    *,
    season: str,
    selected_candidate: str,
    training_matches: int,
) -> dict[str, object]:
    score_probs = prediction.ft90_score_probs
    probability_mass = sum(score_probs.values())
    if probability_mass <= 0:
        raise ValueError("Predicted scoreline probability mass must be positive.")
    normalized = {score: probability / probability_mass for score, probability in score_probs.items()}
    expected_goals = prediction.expected_goals
    predicted_a = float(expected_goals["team_a_ft90"])
    predicted_b = float(expected_goals["team_b_ft90"])
    actual_score = f"{actual.ft_a}-{actual.ft_b}"
    map_score, map_probability = max(
        normalized.items(),
        key=lambda item: (item[1], item[0]),
    )
    band_probabilities = {band: 0.0 for band in _TOTAL_GOAL_BANDS}
    for scoreline, probability in normalized.items():
        total = sum(int(value) for value in scoreline.split("-"))
        band_probabilities[_total_goal_band(total)] += probability
    actual_total = actual.ft_a + actual.ft_b
    threshold_probabilities = {
        f"{threshold}+": sum(
            probability
            for scoreline, probability in normalized.items()
            if sum(int(value) for value in scoreline.split("-")) >= threshold
        )
        for threshold in _TOTAL_GOAL_THRESHOLDS
    }
    return {
        "season": season,
        "kickoff_utc": _kickoff_key(actual).isoformat().replace("+00:00", "Z"),
        "team_a": actual.team_a,
        "team_b": actual.team_b,
        "actual_score": actual_score,
        "actual_team_a_goals": actual.ft_a,
        "actual_team_b_goals": actual.ft_b,
        "actual_total_goals": actual_total,
        "predicted_team_a_goals": predicted_a,
        "predicted_team_b_goals": predicted_b,
        "predicted_total_goals": predicted_a + predicted_b,
        "team_a_goal_bias": actual.ft_a - predicted_a,
        "team_b_goal_bias": actual.ft_b - predicted_b,
        "total_goal_bias": actual_total - predicted_a - predicted_b,
        "actual_score_probability": normalized.get(actual_score, 0.0),
        "scoreline_nll": scoreline_negative_log_likelihood(prediction, actual),
        "map_score": map_score,
        "map_probability": map_probability,
        "map_is_common_low_score": map_score in _COMMON_LOW_SCORELINES,
        "display_scoreline_covered": (
            normalized.get(actual_score, 0.0) >= _DISPLAY_SCORELINE_MIN_PROBABILITY
        ),
        "display_scoreline_min_probability": _DISPLAY_SCORELINE_MIN_PROBABILITY,
        "actual_total_goal_band": _total_goal_band(actual_total),
        "total_goal_band_probabilities": band_probabilities,
        "total_goal_threshold_probabilities": threshold_probabilities,
        "selected_candidate": selected_candidate,
        "model_version": prediction.model_version,
        "training_matches": training_matches,
    }


def _scoreline_bias_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"matches_evaluated": 0}
    count = len(rows)

    def mean(key: str) -> float:
        return sum(float(row[key]) for row in rows) / count

    map_counts: dict[str, int] = {}
    for row in rows:
        score = str(row["map_score"])
        map_counts[score] = map_counts.get(score, 0) + 1
    thresholds: dict[str, dict[str, float]] = {}
    for threshold in _TOTAL_GOAL_THRESHOLDS:
        label = f"{threshold}+"
        predicted = sum(
            float(row["total_goal_threshold_probabilities"][label]) for row in rows
        ) / count
        actual_rate = sum(
            1.0 if int(row["actual_total_goals"]) >= threshold else 0.0 for row in rows
        ) / count
        brier = sum(
            (
                float(row["total_goal_threshold_probabilities"][label])
                - (1.0 if int(row["actual_total_goals"]) >= threshold else 0.0)
            )
            ** 2
            for row in rows
        ) / count
        thresholds[label] = {
            "predicted_probability_mean": predicted,
            "actual_rate": actual_rate,
            "rate_gap": actual_rate - predicted,
            "brier_score": brier,
        }
    return {
        "matches_evaluated": count,
        "actual_team_a_goals_mean": mean("actual_team_a_goals"),
        "predicted_team_a_goals_mean": mean("predicted_team_a_goals"),
        "team_a_goal_bias": mean("team_a_goal_bias"),
        "actual_team_b_goals_mean": mean("actual_team_b_goals"),
        "predicted_team_b_goals_mean": mean("predicted_team_b_goals"),
        "team_b_goal_bias": mean("team_b_goal_bias"),
        "actual_total_goals_mean": mean("actual_total_goals"),
        "predicted_total_goals_mean": mean("predicted_total_goals"),
        "total_goal_bias": mean("total_goal_bias"),
        "scoreline_nll": mean("scoreline_nll"),
        "display_scoreline_coverage_rate": sum(
            1.0 if bool(row["display_scoreline_covered"]) else 0.0 for row in rows
        )
        / count,
        "common_low_score_map_rate": sum(
            1.0 if bool(row["map_is_common_low_score"]) else 0.0 for row in rows
        )
        / count,
        "map_score_frequencies": dict(
            sorted(map_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "total_goal_thresholds": thresholds,
    }


def _total_goal_band(total_goals: int) -> str:
    if total_goals <= 2:
        return "0-2"
    if total_goals == 3:
        return "3"
    if total_goals == 4:
        return "4"
    return "5+"


def _total_goal_band_summary(rows: list[dict[str, object]]) -> dict[str, dict[str, float | int]]:
    count = len(rows)
    report: dict[str, dict[str, float | int]] = {}
    for band in _TOTAL_GOAL_BANDS:
        predicted = sum(
            float(row["total_goal_band_probabilities"][band]) for row in rows
        ) / count
        actual_count = sum(1 for row in rows if row["actual_total_goal_band"] == band)
        actual_rate = actual_count / count
        brier = sum(
            (
                float(row["total_goal_band_probabilities"][band])
                - (1.0 if row["actual_total_goal_band"] == band else 0.0)
            )
            ** 2
            for row in rows
        ) / count
        report[band] = {
            "matches_evaluated": count,
            "predicted_probability_mean": predicted,
            "actual_count": actual_count,
            "actual_rate": actual_rate,
            "rate_gap": actual_rate - predicted,
            "brier_score": brier,
        }
    return report


def _team_scoreline_bias_report(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    accumulators: dict[str, dict[str, float]] = {}
    for row in rows:
        for side in ("a", "b"):
            other = "b" if side == "a" else "a"
            team = str(row[f"team_{side}"])
            values = accumulators.setdefault(
                team,
                {
                    "matches": 0.0,
                    "actual_for": 0.0,
                    "predicted_for": 0.0,
                    "actual_against": 0.0,
                    "predicted_against": 0.0,
                    "actual_total": 0.0,
                    "predicted_total": 0.0,
                    "three_plus_actual": 0.0,
                    "three_plus_predicted": 0.0,
                },
            )
            values["matches"] += 1.0
            values["actual_for"] += float(row[f"actual_team_{side}_goals"])
            values["predicted_for"] += float(row[f"predicted_team_{side}_goals"])
            values["actual_against"] += float(row[f"actual_team_{other}_goals"])
            values["predicted_against"] += float(row[f"predicted_team_{other}_goals"])
            values["actual_total"] += float(row["actual_total_goals"])
            values["predicted_total"] += float(row["predicted_total_goals"])
            values["three_plus_actual"] += (
                1.0 if int(row["actual_total_goals"]) >= 3 else 0.0
            )
            values["three_plus_predicted"] += float(
                row["total_goal_threshold_probabilities"]["3+"]
            )

    report: list[dict[str, object]] = []
    for team, values in sorted(accumulators.items()):
        count = values["matches"]
        actual_for = values["actual_for"] / count
        predicted_for = values["predicted_for"] / count
        actual_against = values["actual_against"] / count
        predicted_against = values["predicted_against"] / count
        actual_total = values["actual_total"] / count
        predicted_total = values["predicted_total"] / count
        actual_three_plus = values["three_plus_actual"] / count
        predicted_three_plus = values["three_plus_predicted"] / count
        report.append(
            {
                "team": team,
                "matches_evaluated": int(count),
                "actual_goals_for_mean": actual_for,
                "predicted_goals_for_mean": predicted_for,
                "goals_for_bias": actual_for - predicted_for,
                "actual_goals_against_mean": actual_against,
                "predicted_goals_against_mean": predicted_against,
                "goals_against_bias": actual_against - predicted_against,
                "actual_total_goals_mean": actual_total,
                "predicted_total_goals_mean": predicted_total,
                "total_goals_bias": actual_total - predicted_total,
                "actual_three_plus_rate": actual_three_plus,
                "predicted_three_plus_probability_mean": predicted_three_plus,
                "three_plus_rate_gap": actual_three_plus - predicted_three_plus,
            }
        )
    return report


def _rank_team_bias(
    rows: list[dict[str, object]],
    metric: str,
) -> list[dict[str, object]]:
    return [
        {
            "team": row["team"],
            "matches_evaluated": row["matches_evaluated"],
            metric: row[metric],
        }
        for row in sorted(rows, key=lambda row: (-float(row[metric]), str(row["team"])))
    ]


def _append_metric_rows(
    metric_rows: dict[str, list[dict[str, float]]],
    train: list[TeamMatchRecord],
    actual: TeamMatchRecord,
    model_specs: dict[str, tuple[type[PoissonBaselineModel], ModelConfig, bool, bool]],
) -> None:
    fixture = MatchInput(
        date=actual.date,
        team_a=actual.team_a,
        team_b=actual.team_b,
        neutral=actual.neutral,
        stage=actual.stage,
        team_a_fifa_points=actual.team_a_fifa_points,
        team_b_fifa_points=actual.team_b_fifa_points,
        team_a_xg_form=actual.team_a_xg,
        team_b_xg_form=actual.team_b_xg,
    )
    for name, (model_cls, model_config, use_clubelo, use_domain_elo) in model_specs.items():
        candidate_fixture = replace(
            fixture,
            team_a_elo=actual.team_a_elo if use_clubelo else None,
            team_b_elo=actual.team_b_elo if use_clubelo else None,
            team_a_domain_elo=actual.team_a_domain_elo if use_domain_elo else None,
            team_b_domain_elo=actual.team_b_domain_elo if use_domain_elo else None,
        )
        model = model_cls(model_config).fit(train, reference_date=actual.date)
        prediction = model.predict(candidate_fixture)
        draw_probability = prediction.ft90_result_probs.draw
        draw_outcome = 1.0 if actual.ft_a == actual.ft_b else 0.0
        row = {
            "log_loss": log_loss(prediction, actual),
            "brier_score": brier_score(prediction, actual),
            "ranked_probability_score": ranked_probability_score(prediction, actual),
            "scoreline_nll": scoreline_negative_log_likelihood(prediction, actual),
            "goal_mae": goal_mae(prediction, actual),
            "half_goal_mae": half_goal_mae(prediction, actual),
            "high_score_mass": matrix_high_score_mass(prediction.ft90_score_probs),
            "draw_probability": draw_probability,
            "draw_outcome": draw_outcome,
            "draw_brier_score": (draw_probability - draw_outcome) ** 2,
        }
        actual_total_goals = actual.ft_a + actual.ft_b
        for threshold in _TOTAL_GOAL_THRESHOLDS:
            probability = _total_goals_at_least_probability(
                prediction.ft90_score_probs,
                threshold,
            )
            outcome = 1.0 if actual_total_goals >= threshold else 0.0
            key = f"total_goals_at_least_{threshold}"
            row[f"{key}_probability"] = probability
            row[f"{key}_outcome"] = outcome
            row[f"{key}_brier_score"] = (probability - outcome) ** 2
        metric_rows[name].append(row)


def _aggregate_model_metrics(
    metric_rows: dict[str, list[dict[str, float]]],
) -> dict[str, dict[str, float]]:
    return {name: aggregate_metrics(rows) for name, rows in metric_rows.items() if rows}


def _model_config_dict(config: ModelConfig) -> dict[str, float | int | None]:
    return {
        "max_goals": config.max_goals,
        "rho": config.rho,
        "l2": config.l2,
        "half_l2": config.half_l2,
        "venue_l2": config.venue_l2,
        "venue_half_l2": config.venue_half_l2,
        "odds_blend": config.odds_blend,
        "home_advantage_goals": config.home_advantage_goals,
        "knockout_goal_discount": config.knockout_goal_discount,
        "time_decay_half_life_days": config.time_decay_half_life_days,
        "recent_venue_half_life_days": config.recent_venue_half_life_days,
        "recent_venue_max_weight": config.recent_venue_max_weight,
        "recent_venue_effective_matches": config.recent_venue_effective_matches,
        "recent_total_pace_half_life_days": config.recent_total_pace_half_life_days,
        "recent_total_pace_max_weight": config.recent_total_pace_max_weight,
        "recent_total_pace_effective_matches": config.recent_total_pace_effective_matches,
        "recent_total_pace_l2": config.recent_total_pace_l2,
        "two_stage_low_weight": config.two_stage_low_weight,
        "two_stage_high_weight": config.two_stage_high_weight,
        "two_stage_low_multiplier": config.two_stage_low_multiplier,
    }


def _draw_calibration_report(
    metric_rows: dict[str, list[dict[str, float]]],
) -> dict[str, dict[str, object]]:
    return {
        name: _draw_calibration_for_model(rows)
        for name, rows in metric_rows.items()
        if rows
    }


def _draw_calibration_for_model(rows: list[dict[str, float]]) -> dict[str, object]:
    actual_draw_rate = sum(row["draw_outcome"] for row in rows) / len(rows)
    mean_predicted_draw_probability = sum(row["draw_probability"] for row in rows) / len(rows)
    draw_brier = sum(row["draw_brier_score"] for row in rows) / len(rows)
    bins: list[dict[str, float | int | bool]] = []
    for index, lower in enumerate(_DRAW_CALIBRATION_BIN_EDGES[:-1]):
        upper = _DRAW_CALIBRATION_BIN_EDGES[index + 1]
        includes_upper_bound = index == len(_DRAW_CALIBRATION_BIN_EDGES) - 2
        bin_rows = [
            row
            for row in rows
            if row["draw_probability"] >= lower
            and (
                row["draw_probability"] <= upper
                if includes_upper_bound
                else row["draw_probability"] < upper
            )
        ]
        bin_report: dict[str, float | int | bool] = {
            "lower_inclusive": lower,
            "upper": upper,
            "upper_inclusive": includes_upper_bound,
            "matches_evaluated": len(bin_rows),
        }
        if bin_rows:
            bin_report["mean_predicted_draw_probability"] = sum(
                row["draw_probability"] for row in bin_rows
            ) / len(bin_rows)
            bin_report["actual_draw_rate"] = sum(row["draw_outcome"] for row in bin_rows) / len(
                bin_rows
            )
        else:
            bin_report["mean_predicted_draw_probability"] = 0.0
            bin_report["actual_draw_rate"] = 0.0
        bins.append(bin_report)
    return {
        "matches_evaluated": len(rows),
        "actual_draw_rate": actual_draw_rate,
        "mean_predicted_draw_probability": mean_predicted_draw_probability,
        "draw_rate_gap": actual_draw_rate - mean_predicted_draw_probability,
        "draw_brier_score": draw_brier,
        "bins": bins,
    }


def _total_goal_calibration_report(
    metric_rows: dict[str, list[dict[str, float]]],
) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for name, rows in metric_rows.items():
        calibration = _total_goal_calibration_for_model(rows)
        if calibration is not None:
            report[name] = calibration
    return report


def _total_goal_calibration_for_model(rows: list[dict[str, float]]) -> dict[str, object] | None:
    if not rows:
        return None
    required_keys = {
        f"total_goals_at_least_{threshold}_{metric}"
        for threshold in _TOTAL_GOAL_THRESHOLDS
        for metric in ("probability", "outcome", "brier_score")
    }
    if not required_keys <= rows[0].keys():
        return None
    thresholds: dict[str, dict[str, float]] = {}
    for threshold in _TOTAL_GOAL_THRESHOLDS:
        key = f"total_goals_at_least_{threshold}"
        mean_predicted_probability = sum(row[f"{key}_probability"] for row in rows) / len(rows)
        actual_rate = sum(row[f"{key}_outcome"] for row in rows) / len(rows)
        thresholds[f"{threshold}_plus"] = {
            "mean_predicted_probability": mean_predicted_probability,
            "actual_rate": actual_rate,
            "rate_gap": actual_rate - mean_predicted_probability,
            "brier_score": sum(row[f"{key}_brier_score"] for row in rows) / len(rows),
        }
    return {
        "matches_evaluated": len(rows),
        "thresholds": thresholds,
    }


def _total_goals_at_least_probability(score_probs: dict[str, float], threshold: int) -> float:
    return sum(
        probability
        for scoreline, probability in score_probs.items()
        if sum(int(goals) for goals in scoreline.split("-")) >= threshold
    )


def _venue_split_acceptance(metric_rows: dict[str, list[dict[str, float]]]) -> dict[str, object]:
    control_rows = metric_rows.get("poisson_matched_control", [])
    candidate_rows = metric_rows.get("venue_split_poisson", [])
    if not control_rows or not candidate_rows:
        return {
            "venue_split_beats_matched_control_by_metric": {},
            "venue_split_strictly_beats_matched_control": False,
            "high_score_mass_gate": False,
            "half_model_gate": False,
            "venue_split_accepted": False,
            "notes": "No outer season had enough prior matches for evaluation.",
        }
    control = aggregate_metrics(control_rows)
    candidate = aggregate_metrics(candidate_rows)
    better = _beats_by_metric(candidate, control)
    high_score_gate = candidate.get("high_score_mass", 1.0) <= 0.18
    half_model_gate = candidate.get("half_goal_mae", float("inf")) <= 1.25
    return {
        "venue_split_beats_matched_control_by_metric": better,
        "venue_split_strictly_beats_matched_control": all(better.values()),
        "high_score_mass_gate": high_score_gate,
        "half_model_gate": half_model_gate,
        "venue_split_accepted": all(better.values()) and high_score_gate and half_model_gate,
        "notes": (
            "Venue split acceptance requires the selected candidate to beat its matched "
            "Poisson control on every core metric across outer forward season evaluations."
        ),
    }


def _venue_split_is_stable_by_outer_season(
    outer_seasons: dict[str, dict[str, object]],
) -> bool:
    if not outer_seasons:
        return False
    for season in outer_seasons.values():
        metrics = season.get("metrics")
        if not isinstance(metrics, dict):
            return False
        control = metrics.get("poisson_matched_control")
        candidate = metrics.get("venue_split_poisson")
        if not isinstance(control, dict) or not isinstance(candidate, dict):
            return False
        if not all(_beats_by_metric(candidate, control).values()):
            return False
    return True


def _recent_venue_acceptance(metric_rows: dict[str, list[dict[str, float]]]) -> dict[str, object]:
    baseline_rows = metric_rows.get("venue_split_baseline", [])
    candidate_rows = metric_rows.get("venue_split_recent_state", [])
    if not baseline_rows or not candidate_rows:
        return {
            "recent_venue_beats_baseline_by_metric": {},
            "recent_venue_strictly_beats_baseline": False,
            "high_score_mass_gate": False,
            "half_model_gate": False,
            "recent_venue_accepted": False,
            "notes": "No outer season had enough prior matches for evaluation.",
        }
    baseline = aggregate_metrics(baseline_rows)
    candidate = aggregate_metrics(candidate_rows)
    better = _beats_by_metric(candidate, baseline)
    high_score_gate = candidate.get("high_score_mass", 1.0) <= 0.18
    half_model_gate = candidate.get("half_goal_mae", float("inf")) <= 1.25
    return {
        "recent_venue_beats_baseline_by_metric": better,
        "recent_venue_strictly_beats_baseline": all(better.values()),
        "high_score_mass_gate": high_score_gate,
        "half_model_gate": half_model_gate,
        "recent_venue_accepted": all(better.values()) and high_score_gate and half_model_gate,
        "notes": (
            "Recent venue acceptance requires the selected candidate to beat the selected "
            "long-term venue baseline on every core metric across outer forward seasons."
        ),
    }


def _recent_venue_is_stable_by_outer_season(
    outer_seasons: dict[str, dict[str, object]],
) -> bool:
    if not outer_seasons:
        return False
    for season in outer_seasons.values():
        metrics = season.get("metrics")
        if not isinstance(metrics, dict):
            return False
        baseline = metrics.get("venue_split_baseline")
        candidate = metrics.get("venue_split_recent_state")
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            return False
        if not all(_beats_by_metric(candidate, baseline).values()):
            return False
    return True


def _recent_total_pace_acceptance(metric_rows: dict[str, list[dict[str, float]]]) -> dict[str, object]:
    baseline_rows = metric_rows.get("venue_split_baseline", [])
    candidate_rows = metric_rows.get("venue_split_recent_total_pace", [])
    if not baseline_rows or not candidate_rows:
        return {
            "recent_total_pace_beats_baseline_by_metric": {},
            "recent_total_pace_strictly_beats_baseline": False,
            "total_goal_brier_not_worse": False,
            "recent_total_pace_accepted": False,
            "notes": "No outer season had enough prior matches for evaluation.",
        }
    baseline = aggregate_metrics(baseline_rows)
    candidate = aggregate_metrics(candidate_rows)
    better = _beats_by_metric(candidate, baseline)
    total_goal_brier_not_worse = _total_goal_brier_not_worse(candidate, baseline)
    return {
        "recent_total_pace_beats_baseline_by_metric": better,
        "recent_total_pace_strictly_beats_baseline": all(better.values()),
        "total_goal_brier_not_worse": total_goal_brier_not_worse,
        "recent_total_pace_accepted": all(better.values()) and total_goal_brier_not_worse,
        "notes": (
            "Recent total-goal pace acceptance requires improvements on every core metric "
            "while not worsening any 3+, 4+, or 5+ goal probability Brier score."
        ),
    }


def _recent_total_pace_is_stable_by_outer_season(
    outer_seasons: dict[str, dict[str, object]],
) -> bool:
    if not outer_seasons:
        return False
    for season in outer_seasons.values():
        metrics = season.get("metrics")
        if not isinstance(metrics, dict):
            return False
        baseline = metrics.get("venue_split_baseline")
        candidate = metrics.get("venue_split_recent_total_pace")
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            return False
        if not all(_beats_by_metric(candidate, baseline).values()):
            return False
        if not _total_goal_brier_not_worse(candidate, baseline):
            return False
    return True


def _total_goal_brier_not_worse(candidate: dict[str, float], baseline: dict[str, float]) -> bool:
    return all(
        candidate.get(f"total_goals_at_least_{threshold}_brier_score", float("inf"))
        <= baseline.get(f"total_goals_at_least_{threshold}_brier_score", float("inf"))
        for threshold in _TOTAL_GOAL_THRESHOLDS
    )


def _acceptance(metric_rows: dict[str, list[dict[str, float]]]) -> dict[str, object]:
    if not metric_rows.get("poisson_baseline") or not metric_rows.get("dixon_coles"):
        return {
            "dixon_coles_beats_poisson_by_metric": {},
            "strictly_beats_baseline": False,
            "high_score_mass_gate": False,
            "half_model_gate": False,
            "time_decay_beats_poisson_by_metric": {},
            "time_decay_strictly_beats_poisson": False,
            "production_ready": False,
            "notes": "No season had enough prior matches for evaluation.",
        }

    poisson = aggregate_metrics(metric_rows["poisson_baseline"])
    dc = aggregate_metrics(metric_rows["dixon_coles"])
    better = _beats_by_metric(dc, poisson)
    high_score_gate = dc.get("high_score_mass", 1.0) <= 0.18
    half_model_gate = dc.get("half_goal_mae", float("inf")) <= 1.25
    acceptance: dict[str, object] = {
        "dixon_coles_beats_poisson_by_metric": better,
        "strictly_beats_baseline": all(better.values()),
        "high_score_mass_gate": high_score_gate,
        "half_model_gate": half_model_gate,
        "production_ready": all(better.values()) and high_score_gate and half_model_gate,
        "notes": (
            "Production readiness requires the selected model to beat the baseline on "
            "both rolling and forward season holdout evaluations."
        ),
    }
    if metric_rows.get("poisson_time_decay"):
        poisson_time_decay = aggregate_metrics(metric_rows["poisson_time_decay"])
        time_decay_better = _beats_by_metric(poisson_time_decay, poisson)
        acceptance["time_decay_beats_poisson_by_metric"] = time_decay_better
        acceptance["time_decay_strictly_beats_poisson"] = all(time_decay_better.values())
    if metric_rows.get("poisson_clubelo"):
        poisson_clubelo = aggregate_metrics(metric_rows["poisson_clubelo"])
        clubelo_better = _beats_by_metric(poisson_clubelo, poisson)
        acceptance["clubelo_beats_poisson_by_metric"] = clubelo_better
        acceptance["clubelo_strictly_beats_poisson"] = all(clubelo_better.values())
    if metric_rows.get("dixon_coles_clubelo"):
        dixon_coles_clubelo = aggregate_metrics(metric_rows["dixon_coles_clubelo"])
        clubelo_better_than_dc = _beats_by_metric(dixon_coles_clubelo, dc)
        acceptance["clubelo_beats_dixon_coles_by_metric"] = clubelo_better_than_dc
        acceptance["clubelo_strictly_beats_dixon_coles"] = all(clubelo_better_than_dc.values())
    if metric_rows.get("poisson_domain_elo"):
        poisson_domain_elo = aggregate_metrics(metric_rows["poisson_domain_elo"])
        domain_elo_better = _beats_by_metric(poisson_domain_elo, poisson)
        acceptance["domain_elo_beats_poisson_by_metric"] = domain_elo_better
        acceptance["domain_elo_strictly_beats_poisson"] = all(domain_elo_better.values())
    if metric_rows.get("dixon_coles_domain_elo"):
        dixon_coles_domain_elo = aggregate_metrics(metric_rows["dixon_coles_domain_elo"])
        domain_elo_better_than_dc = _beats_by_metric(dixon_coles_domain_elo, dc)
        acceptance["domain_elo_beats_dixon_coles_by_metric"] = domain_elo_better_than_dc
        acceptance["domain_elo_strictly_beats_dixon_coles"] = all(
            domain_elo_better_than_dc.values()
        )
    return acceptance


def _beats_by_metric(
    candidate: dict[str, float],
    baseline: dict[str, float],
) -> dict[str, bool]:
    return {
        key: candidate.get(key, float("inf")) < baseline.get(key, float("inf"))
        for key in _COMPARISON_METRICS
    }


def _time_decay_is_stable(
    rolling_acceptance: dict[str, object],
    season_acceptance: dict[str, object],
) -> bool:
    return bool(
        rolling_acceptance.get("time_decay_strictly_beats_poisson")
        and season_acceptance.get("time_decay_strictly_beats_poisson")
    )


def _clubelo_is_stable(
    rolling_acceptance: dict[str, object],
    season_acceptance: dict[str, object],
) -> bool:
    return bool(
        rolling_acceptance.get("clubelo_strictly_beats_poisson")
        and season_acceptance.get("clubelo_strictly_beats_poisson")
    )


def _domain_elo_is_stable(
    rolling_acceptance: dict[str, object],
    season_acceptance: dict[str, object],
) -> bool:
    return bool(
        rolling_acceptance.get("domain_elo_strictly_beats_poisson")
        and season_acceptance.get("domain_elo_strictly_beats_poisson")
    )


def _validate_clubelo_inputs(matches: list[TeamMatchRecord]) -> None:
    for index, match in enumerate(matches, start=1):
        ratings = (match.team_a_elo, match.team_b_elo)
        if any(rating is None for rating in ratings) and any(rating is not None for rating in ratings):
            raise ValueError(f"Row {index}: ClubElo comparison requires both Elo ratings or neither.")
        if all(rating is not None for rating in ratings):
            if match.elo_snapshot_date is None:
                raise ValueError(f"Row {index}: ClubElo ratings require an Elo snapshot date.")
            if match.elo_snapshot_date >= match.date:
                raise ValueError(f"Row {index}: ClubElo snapshot must be before the match date.")
