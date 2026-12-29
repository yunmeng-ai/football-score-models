from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from .backtest import (
    clubelo_backtest,
    domain_elo_backtest,
    nested_recent_total_pace_backtest,
    nested_recent_venue_split_backtest,
    nested_venue_split_backtest,
    rolling_backtest,
    scoreline_bias_diagnostic,
    select_venue_split_snapshot_config,
    _default_two_stage_candidates,
)
from .catalog import SNAPSHOT_LIFECYCLE_STATUSES, query_local_catalog, sync_local_catalog
from .competition_profiles import daily_cycle_capabilities, load_competition_profile
from .gui import serve_gui
from .io import read_fixtures, read_matches, write_json, write_json_new, write_prediction_csv
from .lifecycle import build_lifecycle_status, verify_training_update
from .market_movement import (
    MarketMovementValidationError,
    build_sporttery_market_movement,
    discover_sporttery_capture_directories,
    evaluate_sporttery_total_goal_candidates,
)
from .kleague import KLeagueImportError, parse_match_info
from .monitoring import build_performance_monitor
from .odds_snapshots import (
    attach_odds_snapshots,
    fixture_identity_as_dict,
    odds_snapshot_as_dict,
    read_odds_snapshots,
)
from .metrics import (
    actual_result,
    aggregate_metrics,
    brier_score,
    goal_mae,
    half_goal_mae,
    log_loss,
    matrix_high_score_mass,
    ranked_probability_score,
    scoreline_negative_log_likelihood,
)
from .model import DixonColesModel, ModelConfig, TwoStageVenueScoreModel, VenueSplitPoissonModel
from .schemas import MatchInput, PredictionOutput, ResultProbabilities, TeamMatchRecord
from .upcoming_fixtures import (
    ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT,
    ESPN_ENGLISH_PREMIER_LEAGUE_SOURCE_NAME,
    KLEAGUE_SCHEDULE_API_URL,
    SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL,
    fetch_espn_league_upcoming_fixtures,
    fetch_kleague_upcoming_fixtures,
    fetch_sporttery_brazil_serie_a_upcoming_fixtures,
)
from .validation import validate_matches_for_profile, validate_pre_match_odds


ACCEPTED_DIXON_COLES_PROFILES = frozenset({"italian_serie_a"})
ACCEPTED_VENUE_SPLIT_PROFILES = frozenset({"k_league_1", "brazil_serie_a"})
UNACCEPTED_TOP_FIVE_PROFILES = frozenset(
    {
        "english_premier_league",
        "spanish_la_liga",
        "german_bundesliga",
        "french_ligue_1",
    }
)
SCORELINE_DISPLAY_MIN_PROBABILITY = 0.05
KLEAGUE_MATCH_INFO_API_URL = "https://www.kleague.com/api/ddf/match/matchInfo.do"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="World Cup 90-minute score predictor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser("predict", help="Predict fixtures")
    predict_parser.add_argument("--matches", default="data/raw/sample_matches.csv")
    predict_parser.add_argument("--fixtures", required=True)
    predict_parser.add_argument("--output", required=True)
    predict_parser.add_argument("--csv-output")
    predict_parser.add_argument("--max-goals", type=int, default=7)
    predict_parser.add_argument("--time-decay-half-life-days", type=float)

    backtest_parser = subparsers.add_parser("backtest", help="Run rolling backtest")
    backtest_parser.add_argument("--matches", required=True)
    backtest_parser.add_argument("--output", required=True)
    backtest_parser.add_argument("--min-train-matches", type=int, default=8)
    backtest_parser.add_argument("--profile")
    backtest_parser.add_argument("--time-decay-half-life-days", type=float, default=365.0)
    comparison_group = backtest_parser.add_mutually_exclusive_group()
    comparison_group.add_argument(
        "--clubelo-comparison",
        action="store_true",
        help="Compare ClubElo candidates with no-Elo controls on complete-Elo matches only",
    )
    comparison_group.add_argument(
        "--domain-elo-comparison",
        action="store_true",
        help="Compare same-competition, pre-kickoff Elo candidates with no-Elo controls",
    )
    comparison_group.add_argument(
        "--venue-split-comparison",
        action="store_true",
        help="Run nested forward selection for the regularized home/away strength candidate",
    )
    comparison_group.add_argument(
        "--recent-venue-state-comparison",
        action="store_true",
        help="Run nested forward selection for the strictly shrunk recent home/away state candidate",
    )
    comparison_group.add_argument(
        "--recent-total-pace-comparison",
        action="store_true",
        help="Run nested forward selection for the strictly shrunk recent total-goal pace candidate",
    )

    diagnostic_parser = subparsers.add_parser(
        "diagnose-scoreline-bias",
        help="Diagnose team, season, and total-goal scoreline bias without changing the model",
    )
    diagnostic_parser.add_argument("--profile", required=True)
    diagnostic_parser.add_argument("--matches", required=True)
    diagnostic_parser.add_argument("--output", required=True)
    diagnostic_parser.add_argument("--min-train-matches", type=int, default=100)
    diagnostic_parser.add_argument("--minimum-team-matches", type=int, default=10)
    diagnostic_parser.add_argument(
        "--model",
        choices=("venue-split", "two-stage"),
        default="venue-split",
        help="Scoreline layer to diagnose; two-stage is a candidate and is not active by default",
    )

    validate_parser = subparsers.add_parser(
        "validate-data", help="Validate historical matches against a competition profile"
    )
    validate_parser.add_argument("--profile", required=True)
    validate_parser.add_argument("--matches", required=True)

    validate_odds_parser = subparsers.add_parser(
        "validate-odds-snapshots",
        help="Validate one provider's raw pre-kickoff 1X2 odds snapshots",
    )
    validate_odds_parser.add_argument("--profile", required=True)
    validate_odds_parser.add_argument("--snapshots", required=True)

    attach_odds_parser = subparsers.add_parser(
        "attach-odds-snapshots",
        help="Create a new historical CSV with validated raw odds snapshots attached",
    )
    attach_odds_parser.add_argument("--profile", required=True)
    attach_odds_parser.add_argument("--matches", required=True)
    attach_odds_parser.add_argument("--snapshots", required=True)
    attach_odds_parser.add_argument("--output", required=True)
    attach_odds_parser.add_argument("--manifest", required=True)
    attach_odds_parser.add_argument(
        "--cutoff",
        help="Optional UTC timestamp; only snapshots captured at or before it are eligible.",
    )

    market_movement_parser = subparsers.add_parser(
        "summarize-sporttery-market-movement",
        help="Build an immutable pre-kickoff Sporttery market-movement candidate-feature report",
    )
    market_movement_parser.add_argument("--profile", required=True)
    market_movement_parser.add_argument(
        "--captures-root",
        required=True,
        help="Root directory containing immutable Sporttery capture directories.",
    )
    market_movement_parser.add_argument("--output", required=True)
    market_movement_parser.add_argument(
        "--created-at",
        help="Optional UTC timestamp for deterministic offline replay.",
    )

    total_goal_evaluation_parser = subparsers.add_parser(
        "evaluate-sporttery-total-goals",
        help="Evaluate immutable pre-kickoff Sporttery 3+ and 4+ goal proxies against archived ft90 results",
    )
    total_goal_evaluation_parser.add_argument("--profile", required=True)
    total_goal_evaluation_parser.add_argument(
        "--market-batch",
        action="append",
        required=True,
        help="One immutable sporttery_upcoming_history_batch_capture manifest; repeat for disjoint fixtures.",
    )
    total_goal_evaluation_parser.add_argument(
        "--evaluations-dir",
        required=True,
        help="Directory containing immutable prediction_archive_evaluation JSON files.",
    )
    total_goal_evaluation_parser.add_argument("--output", required=True)
    total_goal_evaluation_parser.add_argument("--signal-threshold", type=float, default=0.5)
    total_goal_evaluation_parser.add_argument("--minimum-fixtures", type=int, default=150)
    total_goal_evaluation_parser.add_argument(
        "--created-at",
        help="Optional UTC timestamp for deterministic offline replay.",
    )

    snapshot_parser = subparsers.add_parser(
        "snapshot-predict",
        help="Create an immutable pre-match prediction snapshot",
    )
    snapshot_parser.add_argument("--profile", required=True)
    snapshot_parser.add_argument("--matches", required=True)
    snapshot_parser.add_argument("--fixtures", required=True)
    snapshot_parser.add_argument("--as-of", required=True)
    snapshot_parser.add_argument("--archive-dir", required=True)
    snapshot_parser.add_argument("--snapshot-id", required=True)
    snapshot_parser.add_argument(
        "--experiments-dir",
        help="Optional observation-only experiment archive directory; defaults beside --archive-dir.",
    )
    snapshot_parser.add_argument(
        "--experiment-candidate",
        choices=sorted(_default_two_stage_candidates()),
        default="regime_balanced",
        help="Predeclared rejected candidate paired with the formal snapshot for side-by-side observation.",
    )
    snapshot_parser.add_argument("--max-goals", type=int, default=7)
    snapshot_parser.add_argument("--time-decay-half-life-days", type=float)
    snapshot_parser.add_argument(
        "--selection-min-train-matches",
        type=int,
        default=100,
        help="Minimum prior matches for an accepted venue-split profile's time-forward selection",
    )

    experiment_parser = subparsers.add_parser(
        "snapshot-experiment",
        help="Replay a frozen formal snapshot with a rejected candidate model for observation only",
    )
    experiment_parser.add_argument("--baseline-snapshot", required=True)
    experiment_parser.add_argument("--experiments-dir", required=True)
    experiment_parser.add_argument("--experiment-id", required=True)
    experiment_parser.add_argument(
        "--candidate",
        choices=sorted(_default_two_stage_candidates()),
        default="regime_balanced",
        help="Predeclared rejected three-regime candidate to observe alongside the formal model",
    )

    upcoming_parser = subparsers.add_parser(
        "fetch-upcoming-fixtures",
        help="Capture verified upcoming fixtures from an enabled official competition source",
    )
    upcoming_parser.add_argument("--profile", required=True)
    upcoming_parser.add_argument("--matches", required=True)
    upcoming_parser.add_argument("--output-dir", required=True)
    upcoming_parser.add_argument("--horizon-hours", type=int, default=72)
    upcoming_parser.add_argument(
        "--fixture-provider",
        choices=("profile-default", "sporttery"),
        default="profile-default",
        help="Fixture source provider; Brazilian Serie A defaults to China Sport Lottery only.",
    )
    upcoming_parser.add_argument(
        "--sporttery-aliases",
        default="config/brazil_serie_a_sporttery_aliases.json",
        help="Explicit Sporttery-to-training-team ID aliases for Brazilian Serie A.",
    )
    upcoming_parser.add_argument(
        "--source-url",
        help="Optional official source endpoint override; the selected competition profile supplies its default.",
    )
    upcoming_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for official fixture capture, such as http://127.0.0.1:7897.",
    )
    upcoming_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    upcoming_parser.add_argument(
        "--as-of",
        help="Optional UTC cutoff for a deterministic source replay; production captures use current UTC.",
    )

    snapshot_upcoming_parser = subparsers.add_parser(
        "snapshot-upcoming",
        help="Capture verified official fixtures and create an immutable prediction snapshot",
    )
    snapshot_upcoming_parser.add_argument("--profile", required=True)
    snapshot_upcoming_parser.add_argument("--matches", required=True)
    snapshot_upcoming_parser.add_argument("--source-output-dir", required=True)
    snapshot_upcoming_parser.add_argument("--archive-dir", required=True)
    snapshot_upcoming_parser.add_argument("--snapshot-id", required=True)
    snapshot_upcoming_parser.add_argument("--experiments-dir")
    snapshot_upcoming_parser.add_argument(
        "--experiment-candidate",
        choices=sorted(_default_two_stage_candidates()),
        default="regime_balanced",
    )
    snapshot_upcoming_parser.add_argument("--horizon-hours", type=int, default=72)
    snapshot_upcoming_parser.add_argument(
        "--fixture-provider",
        choices=("profile-default", "sporttery"),
        default="profile-default",
        help="Fixture source provider; Brazilian Serie A defaults to China Sport Lottery only.",
    )
    snapshot_upcoming_parser.add_argument(
        "--sporttery-aliases",
        default="config/brazil_serie_a_sporttery_aliases.json",
        help="Explicit Sporttery-to-training-team ID aliases for Brazilian Serie A.",
    )
    snapshot_upcoming_parser.add_argument(
        "--source-url",
        help="Optional official source endpoint override; the selected competition profile supplies its default.",
    )
    snapshot_upcoming_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for official fixture capture, such as http://127.0.0.1:7897.",
    )
    snapshot_upcoming_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    snapshot_upcoming_parser.add_argument("--max-goals", type=int, default=7)
    snapshot_upcoming_parser.add_argument("--time-decay-half-life-days", type=float)
    snapshot_upcoming_parser.add_argument(
        "--selection-min-train-matches",
        type=int,
        default=100,
        help="Minimum prior matches for an accepted venue-split profile's time-forward selection",
    )

    k1_capture_cycle_parser = subparsers.add_parser(
        "capture-k1-72h-cycle",
        help="Capture the K League 1 72-hour official-fixture, market-history, and formal-snapshot cycle",
    )
    k1_capture_cycle_parser.add_argument("--matches", required=True)
    k1_capture_cycle_parser.add_argument("--source-output-dir", required=True)
    k1_capture_cycle_parser.add_argument("--market-output-dir", required=True)
    k1_capture_cycle_parser.add_argument(
        "--sporttery-aliases",
        default="config/k_league_1_sporttery_aliases.json",
        help="Explicit Sporttery stable-team-ID aliases; never infer Chinese team-name matches.",
    )
    k1_capture_cycle_parser.add_argument("--archive-dir", required=True)
    k1_capture_cycle_parser.add_argument("--snapshot-id", required=True)
    k1_capture_cycle_parser.add_argument("--experiments-dir")
    k1_capture_cycle_parser.add_argument(
        "--experiment-candidate",
        choices=sorted(_default_two_stage_candidates()),
        default="regime_balanced",
    )
    k1_capture_cycle_parser.add_argument("--cycle-dir", required=True)
    k1_capture_cycle_parser.add_argument("--cycle-id", required=True)
    k1_capture_cycle_parser.add_argument("--horizon-hours", type=int, default=72)
    k1_capture_cycle_parser.add_argument("--source-url", default=KLEAGUE_SCHEDULE_API_URL)
    k1_capture_cycle_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for K League official fixture capture.",
    )
    k1_capture_cycle_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    k1_capture_cycle_parser.add_argument("--max-goals", type=int, default=7)
    k1_capture_cycle_parser.add_argument("--time-decay-half-life-days", type=float)
    k1_capture_cycle_parser.add_argument("--selection-min-train-matches", type=int, default=100)

    k1_close_cycle_parser = subparsers.add_parser(
        "close-k1-cycle",
        help="Archive finished official K League 1 FT90 results and evaluate one immutable capture cycle",
    )
    k1_close_cycle_parser.add_argument("--cycle-manifest", required=True)
    k1_close_cycle_parser.add_argument("--close-dir", required=True)
    k1_close_cycle_parser.add_argument("--close-id", required=True)
    k1_close_cycle_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    k1_close_cycle_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for K League official result retrieval.",
    )

    k1_daily_cycle_parser = subparsers.add_parser(
        "run-k1-daily-cycle",
        help="Close due K League 1 cycles, freeze the next 72-hour cycle, and sync the local catalog",
    )
    k1_daily_cycle_parser.add_argument("--matches", required=True)
    k1_daily_cycle_parser.add_argument("--fixture-source-root", required=True)
    k1_daily_cycle_parser.add_argument("--market-root", required=True)
    k1_daily_cycle_parser.add_argument("--archive-dir", required=True)
    k1_daily_cycle_parser.add_argument("--experiments-dir")
    k1_daily_cycle_parser.add_argument(
        "--experiment-candidate",
        choices=sorted(_default_two_stage_candidates()),
        default="regime_balanced",
    )
    k1_daily_cycle_parser.add_argument("--cycle-dir", required=True)
    k1_daily_cycle_parser.add_argument("--close-dir", required=True)
    k1_daily_cycle_parser.add_argument("--lifecycle-dir", required=True)
    k1_daily_cycle_parser.add_argument("--monitor-dir", required=True)
    k1_daily_cycle_parser.add_argument("--status-dir", required=True)
    k1_daily_cycle_parser.add_argument("--database", required=True)
    k1_daily_cycle_parser.add_argument("--run-dir", required=True)
    k1_daily_cycle_parser.add_argument("--run-id")
    k1_daily_cycle_parser.add_argument(
        "--sporttery-aliases",
        default="config/k_league_1_sporttery_aliases.json",
        help="Explicit Sporttery stable-team-ID aliases; never infer Chinese team-name matches.",
    )
    k1_daily_cycle_parser.add_argument("--source-url", default=KLEAGUE_SCHEDULE_API_URL)
    k1_daily_cycle_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for official K League fixture and result retrieval.",
    )
    k1_daily_cycle_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    k1_daily_cycle_parser.add_argument("--max-goals", type=int, default=7)
    k1_daily_cycle_parser.add_argument("--selection-min-train-matches", type=int, default=100)
    k1_daily_cycle_parser.add_argument(
        "--result-ready-delay-minutes",
        type=int,
        default=180,
        help="Only poll a cycle after a fixture has been past kickoff for this long.",
    )

    brazil_reconcile_parser = subparsers.add_parser(
        "reconcile-brazil-serie-a-results",
        help="Import complete Brazilian Serie A results, then close every eligible frozen prediction",
    )
    brazil_reconcile_parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    brazil_reconcile_parser.add_argument(
        "--raw-dir",
        default="data/raw/brazil_serie_a/espn",
        help="Root directory for new immutable ESPN result captures.",
    )
    brazil_reconcile_parser.add_argument("--capture-id")
    brazil_reconcile_parser.add_argument(
        "--output",
        required=True,
        help="New curated Brazilian Serie A CSV path; existing files are refused.",
    )
    brazil_reconcile_parser.add_argument("--manifest")
    brazil_reconcile_parser.add_argument("--workers", type=int, default=4)
    brazil_reconcile_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    brazil_reconcile_parser.add_argument("--retries", type=int, default=3)
    brazil_reconcile_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for ESPN requests, such as http://127.0.0.1:7897.",
    )
    brazil_reconcile_parser.add_argument("--offline", action="store_true")
    brazil_reconcile_parser.add_argument("--archive-dir", required=True)
    brazil_reconcile_parser.add_argument("--lifecycle-dir", required=True)
    brazil_reconcile_parser.add_argument("--close-dir", required=True)
    brazil_reconcile_parser.add_argument("--reconciliation-id", required=True)

    brazil_daily_cycle_parser = subparsers.add_parser(
        "run-brazil-serie-a-daily-cycle",
        help="Reconcile due Brazilian Serie A results, freeze the next 72-hour market fixtures, and sync the catalog",
    )
    brazil_daily_cycle_parser.add_argument("--curated-root", required=True)
    brazil_daily_cycle_parser.add_argument("--fixture-source-root", required=True)
    brazil_daily_cycle_parser.add_argument("--archive-dir", required=True)
    brazil_daily_cycle_parser.add_argument("--experiments-dir")
    brazil_daily_cycle_parser.add_argument("--lifecycle-dir", required=True)
    brazil_daily_cycle_parser.add_argument("--close-dir", required=True)
    brazil_daily_cycle_parser.add_argument("--monitor-dir", required=True)
    brazil_daily_cycle_parser.add_argument("--status-dir", required=True)
    brazil_daily_cycle_parser.add_argument("--database", required=True)
    brazil_daily_cycle_parser.add_argument("--run-dir", required=True)
    brazil_daily_cycle_parser.add_argument("--run-id")
    brazil_daily_cycle_parser.add_argument(
        "--raw-dir",
        default="data/raw/brazil_serie_a/espn",
        help="Root directory for new immutable ESPN result captures.",
    )
    brazil_daily_cycle_parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    brazil_daily_cycle_parser.add_argument("--workers", type=int, default=4)
    brazil_daily_cycle_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    brazil_daily_cycle_parser.add_argument("--retries", type=int, default=3)
    brazil_daily_cycle_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for ESPN and Sporttery requests.",
    )
    brazil_daily_cycle_parser.add_argument(
        "--sporttery-aliases",
        default="config/brazil_serie_a_sporttery_aliases.json",
        help="Explicit Sporttery-to-training-team ID aliases for Brazilian Serie A.",
    )
    brazil_daily_cycle_parser.add_argument("--source-url")
    brazil_daily_cycle_parser.add_argument("--max-goals", type=int, default=7)
    brazil_daily_cycle_parser.add_argument("--selection-min-train-matches", type=int, default=100)

    european_import_parser = subparsers.add_parser(
        "import-espn-league-results",
        help="Create one immutable ESPN FT90 result dataset for a supported European league",
    )
    european_import_parser.add_argument(
        "--profile",
        required=True,
        choices=(
            "english_premier_league",
            "spanish_la_liga",
            "italian_serie_a",
            "german_bundesliga",
            "french_ligue_1",
        ),
    )
    european_import_parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024, 2025, 2026])
    european_import_parser.add_argument(
        "--raw-dir",
        help="Root directory for new immutable ESPN captures. Defaults to the selected profile's data/raw directory.",
    )
    european_import_parser.add_argument("--capture-id")
    european_import_parser.add_argument("--output", required=True)
    european_import_parser.add_argument("--manifest")
    european_import_parser.add_argument("--workers", type=int, default=4)
    european_import_parser.add_argument("--timeout-seconds", type=float, default=20.0)
    european_import_parser.add_argument("--retries", type=int, default=3)
    european_import_parser.add_argument(
        "--proxy-url",
        help="Optional local HTTP proxy URL for ESPN requests, such as http://127.0.0.1:7897.",
    )
    european_import_parser.add_argument("--offline", action="store_true")

    cycle_capabilities_parser = subparsers.add_parser(
        "cycle-capabilities",
        help="Show which competition profiles have a verified daily-cycle adapter configured",
    )
    cycle_capabilities_parser.add_argument(
        "--profiles-config",
        help="Optional competition profile configuration path; defaults to config/competition_profiles.json.",
    )

    replay_parser = subparsers.add_parser(
        "replay-validate",
        help="Create an immutable, pre-match historical replay validation record",
    )
    replay_parser.add_argument("--profile", required=True)
    replay_parser.add_argument("--matches", required=True)
    replay_parser.add_argument("--start-date", required=True)
    replay_parser.add_argument("--end-date", required=True)
    replay_parser.add_argument("--archive-dir", required=True)
    replay_parser.add_argument("--replay-id", required=True)
    replay_parser.add_argument("--max-goals", type=int, default=7)
    replay_parser.add_argument("--time-decay-half-life-days", type=float)
    replay_parser.add_argument(
        "--selection-min-train-matches",
        type=int,
        default=100,
        help="Minimum prior matches for an accepted venue-split profile's time-forward selection",
    )

    result_parser = subparsers.add_parser(
        "archive-result",
        help="Create an immutable ft90 result record for a prediction snapshot",
    )
    result_parser.add_argument("--snapshot", required=True)
    result_parser.add_argument("--archive-dir", required=True)
    result_parser.add_argument("--fixture-key", required=True)
    result_parser.add_argument("--ht-a", required=True, type=int)
    result_parser.add_argument("--ht-b", required=True, type=int)
    result_parser.add_argument("--ft-a", required=True, type=int)
    result_parser.add_argument("--ft-b", required=True, type=int)
    result_parser.add_argument("--recorded-at", required=True)

    evaluation_parser = subparsers.add_parser(
        "evaluate-archive",
        help="Create an immutable evaluation report from one prediction snapshot and its result archives",
    )
    evaluation_parser.add_argument("--snapshot", required=True)
    evaluation_parser.add_argument("--archive-dir", required=True)
    evaluation_parser.add_argument("--evaluation-id", required=True)

    lifecycle_parser = subparsers.add_parser(
        "verify-training-update",
        help="Create an immutable checkpoint proving evaluated ft90 results exist in a curated training dataset",
    )
    lifecycle_parser.add_argument("--profile", required=True)
    lifecycle_parser.add_argument("--evaluation", required=True)
    lifecycle_parser.add_argument("--matches", required=True)
    lifecycle_parser.add_argument("--output", required=True)

    lifecycle_status_parser = subparsers.add_parser(
        "lifecycle-status",
        help="Create an immutable, profile-isolated report of pending and verified snapshot lifecycle steps",
    )
    lifecycle_status_parser.add_argument("--profile", required=True)
    lifecycle_status_parser.add_argument("--archive-dir", required=True)
    lifecycle_status_parser.add_argument("--lifecycle-dir", required=True)
    lifecycle_status_parser.add_argument("--monitor-dir", required=True)
    lifecycle_status_parser.add_argument("--output", required=True)

    monitoring_parser = subparsers.add_parser(
        "monitor-performance",
        help="Create an immutable, profile-isolated aggregate of verified prediction evaluations",
    )
    monitoring_parser.add_argument("--profile", required=True)
    monitoring_parser.add_argument("--evaluations-dir", required=True)
    monitoring_parser.add_argument("--output", required=True)
    monitoring_parser.add_argument("--minimum-fixtures", type=int, default=30)

    catalog_parser = subparsers.add_parser(
        "sync-catalog",
        help="Index immutable prediction archives in a local SQLite catalog for later GUI queries",
    )
    catalog_parser.add_argument("--database", required=True)
    catalog_parser.add_argument("--archive-dir", required=True)
    catalog_parser.add_argument("--lifecycle-dir", required=True)
    catalog_parser.add_argument("--monitor-dir", required=True)
    catalog_parser.add_argument("--status-dir", required=True)

    catalog_query_parser = subparsers.add_parser(
        "catalog-query",
        help="Read GUI-oriented prediction catalog data without modifying SQLite or source archives",
    )
    catalog_query_parser.add_argument("--database", required=True)
    catalog_query_parser.add_argument("--competition-id")
    catalog_query_parser.add_argument(
        "--lifecycle-status",
        choices=sorted(SNAPSHOT_LIFECYCLE_STATUSES),
    )

    gui_parser = subparsers.add_parser(
        "serve-gui",
        help="Serve the local prediction archive interface with guarded K League 1 lifecycle actions",
    )
    gui_parser.add_argument("--database", required=True)
    gui_parser.add_argument(
        "--team-display-names",
        help="Optional JSON mapping of competition-scoped stable team IDs to GUI display names",
    )
    gui_parser.add_argument(
        "--experiments-dir",
        help="Optional directory of immutable observation-only experiment snapshots for the GUI",
    )
    gui_parser.add_argument(
        "--action-data-root",
        help="Optional project data root for GUI lifecycle actions; defaults to the parent of data/catalog",
    )
    gui_parser.add_argument(
        "--action-proxy-url",
        help="Optional proxy URL used only when the K League official FT90 action is requested",
    )
    gui_parser.add_argument(
        "--action-timeout-seconds",
        type=float,
        default=20.0,
        help="Timeout for the user-triggered K League official FT90 request",
    )
    gui_parser.add_argument("--host", default="127.0.0.1")
    gui_parser.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    if args.command == "predict":
        return _predict(args)
    if args.command == "backtest":
        return _backtest(args)
    if args.command == "diagnose-scoreline-bias":
        return _diagnose_scoreline_bias(args)
    if args.command == "validate-data":
        return _validate_data(args)
    if args.command == "validate-odds-snapshots":
        return _validate_odds_snapshots(args)
    if args.command == "attach-odds-snapshots":
        return _attach_odds_snapshots(args)
    if args.command == "summarize-sporttery-market-movement":
        return _summarize_sporttery_market_movement(args)
    if args.command == "evaluate-sporttery-total-goals":
        return _evaluate_sporttery_total_goals(args)
    if args.command == "snapshot-predict":
        return _snapshot_predict(args)
    if args.command == "snapshot-experiment":
        return _snapshot_experiment(args)
    if args.command == "fetch-upcoming-fixtures":
        return _fetch_upcoming_fixtures(args)
    if args.command == "snapshot-upcoming":
        return _snapshot_upcoming(args)
    if args.command == "capture-k1-72h-cycle":
        return _capture_k1_72h_cycle(args)
    if args.command == "close-k1-cycle":
        return _close_k1_cycle(args)
    if args.command == "run-k1-daily-cycle":
        return _run_k1_daily_cycle(args)
    if args.command == "reconcile-brazil-serie-a-results":
        return _reconcile_brazil_serie_a_results(args)
    if args.command == "run-brazil-serie-a-daily-cycle":
        return _run_brazil_serie_a_daily_cycle(args)
    if args.command == "import-espn-league-results":
        return _import_espn_league_results(args)
    if args.command == "cycle-capabilities":
        return _cycle_capabilities(args)
    if args.command == "replay-validate":
        return _replay_validate(args)
    if args.command == "archive-result":
        return _archive_result(args)
    if args.command == "evaluate-archive":
        return _evaluate_archive(args)
    if args.command == "verify-training-update":
        return _verify_training_update(args)
    if args.command == "lifecycle-status":
        return _lifecycle_status(args)
    if args.command == "monitor-performance":
        return _monitor_performance(args)
    if args.command == "sync-catalog":
        return _sync_catalog(args)
    if args.command == "catalog-query":
        return _query_catalog(args)
    if args.command == "serve-gui":
        return _serve_gui(args)
    raise AssertionError(args.command)


def _cycle_capabilities(args: argparse.Namespace) -> int:
    """Emit only declared, profile-isolated lifecycle capabilities for local GUI/EXE consumers."""
    payload = {
        "schema_version": 1,
        "record_type": "daily_cycle_capabilities",
        "profiles": daily_cycle_capabilities(getattr(args, "profiles_config", None)),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _require_enabled_daily_cycle(profile_id: str, *, adapter_key: str) -> dict[str, object]:
    """Bind an implementation to one declared adapter before a daily run can write archives."""
    profile = load_competition_profile(profile_id)
    cycle = profile.daily_cycle
    if cycle is None:
        raise ValueError(f"Competition profile {profile_id!r} has no configured daily cycle.")
    if cycle.status != "enabled":
        raise ValueError(f"Competition profile {profile_id!r} daily cycle is not enabled.")
    if cycle.adapter_key != adapter_key:
        raise ValueError(
            f"Competition profile {profile_id!r} declares adapter {cycle.adapter_key!r}, "
            f"not {adapter_key!r}."
        )
    if cycle.horizon_hours != 72:
        raise ValueError(f"Competition profile {profile_id!r} must use a 72-hour daily cycle.")
    return {"profile_id": profile.profile_id, **asdict(cycle)}


def _predict(args: argparse.Namespace) -> int:
    matches = read_matches(args.matches)
    fixtures = read_fixtures(args.fixtures)
    config = ModelConfig(
        max_goals=args.max_goals,
        time_decay_half_life_days=args.time_decay_half_life_days,
    )
    payload = []
    csv_rows = []
    for fixture in fixtures:
        model = DixonColesModel(config).fit(
            matches,
            reference_date=fixture.date if args.time_decay_half_life_days is not None else None,
        )
        prediction = model.predict(fixture)
        prediction_dict = prediction.as_dict()
        payload.append(prediction_dict)
        top = prediction.top_scorelines[0]
        csv_rows.append(
            {
                "date": fixture.date.isoformat(),
                "team_a": fixture.team_a,
                "team_b": fixture.team_b,
                "stage": fixture.stage,
                "map_score": top["score"],
                "map_score_probability": round(float(top["probability"]), 6),
                "team_a_win": round(prediction.ft90_result_probs.team_a_win, 6),
                "draw": round(prediction.ft90_result_probs.draw, 6),
                "team_b_win": round(prediction.ft90_result_probs.team_b_win, 6),
                "team_a_xg90": round(prediction.expected_goals["team_a_ft90"], 4),
                "team_b_xg90": round(prediction.expected_goals["team_b_ft90"], 4),
                "model_version": prediction.model_version,
                "data_as_of": prediction.data_as_of,
            }
        )

    write_json(args.output, payload)
    if args.csv_output:
        write_prediction_csv(args.csv_output, csv_rows)
    return 0


def _backtest(args: argparse.Namespace) -> int:
    matches = read_matches(args.matches)
    profile = None
    if args.profile:
        profile = load_competition_profile(args.profile)
        validate_matches_for_profile(matches, profile)
    if args.domain_elo_comparison:
        if profile is None:
            raise ValueError("--domain-elo-comparison requires --profile.")
        report = domain_elo_backtest(
            matches,
            competition_id=profile.profile_id,
            min_train_matches=args.min_train_matches,
            time_decay_half_life_days=args.time_decay_half_life_days,
        )
    elif args.venue_split_comparison:
        if profile is None:
            raise ValueError("--venue-split-comparison requires --profile.")
        report = nested_venue_split_backtest(
            matches,
            min_train_matches=args.min_train_matches,
        )
    elif args.recent_venue_state_comparison:
        if profile is None:
            raise ValueError("--recent-venue-state-comparison requires --profile.")
        report = nested_recent_venue_split_backtest(
            matches,
            min_train_matches=args.min_train_matches,
        )
    elif args.recent_total_pace_comparison:
        if profile is None:
            raise ValueError("--recent-total-pace-comparison requires --profile.")
        report = nested_recent_total_pace_backtest(
            matches,
            min_train_matches=args.min_train_matches,
        )
    else:
        backtest_function = clubelo_backtest if args.clubelo_comparison else rolling_backtest
        report = backtest_function(
            matches,
            min_train_matches=args.min_train_matches,
            time_decay_half_life_days=args.time_decay_half_life_days,
        )
    write_json(args.output, report)
    return 0


def _diagnose_scoreline_bias(args: argparse.Namespace) -> int:
    profile = load_competition_profile(args.profile)
    matches = read_matches(args.matches)
    validate_matches_for_profile(matches, profile)
    report = scoreline_bias_diagnostic(
        matches,
        competition_id=profile.profile_id,
        min_train_matches=args.min_train_matches,
        minimum_team_matches=args.minimum_team_matches,
        model_cls=(
            TwoStageVenueScoreModel if args.model == "two-stage" else VenueSplitPoissonModel
        ),
        candidate_configs=(
            _default_two_stage_candidates() if args.model == "two-stage" else None
        ),
    )
    write_json(args.output, report)
    return 0


def _validate_data(args: argparse.Namespace) -> int:
    matches = read_matches(args.matches)
    validate_matches_for_profile(matches, load_competition_profile(args.profile))
    return 0


def _verify_training_update(args: argparse.Namespace) -> int:
    checkpoint = verify_training_update(
        profile_id=args.profile,
        evaluation_path=args.evaluation,
        matches_path=args.matches,
        output_path=args.output,
    )
    print(checkpoint["verified_evaluated_fixture_count"])
    return 0


def _lifecycle_status(args: argparse.Namespace) -> int:
    report = build_lifecycle_status(
        profile_id=args.profile,
        archive_dir=args.archive_dir,
        lifecycle_dir=args.lifecycle_dir,
        monitor_dir=args.monitor_dir,
        output_path=args.output,
    )
    print(report["summary"]["overall_status"])
    return 0


def _monitor_performance(args: argparse.Namespace) -> int:
    report = build_performance_monitor(
        profile_id=args.profile,
        evaluations_dir=args.evaluations_dir,
        output_path=args.output,
        minimum_fixtures=args.minimum_fixtures,
    )
    print(report["monitoring"]["matches_evaluated"])
    return 0


def _sync_catalog(args: argparse.Namespace) -> int:
    summary = sync_local_catalog(
        database_path=args.database,
        archive_dir=args.archive_dir,
        lifecycle_dir=args.lifecycle_dir,
        monitor_dir=args.monitor_dir,
        status_dir=args.status_dir,
    )
    print(summary["source_document_count"])
    return 0


def _query_catalog(args: argparse.Namespace) -> int:
    payload = query_local_catalog(
        database_path=args.database,
        competition_id=args.competition_id,
        lifecycle_status=args.lifecycle_status,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _serve_gui(args: argparse.Namespace) -> int:
    experiments_dir = args.experiments_dir
    if not experiments_dir:
        default_experiments_dir = Path(args.database).resolve().parent.parent / "prediction_experiments"
        experiments_dir = str(default_experiments_dir) if default_experiments_dir.is_dir() else None
    serve_gui(
        database_path=args.database,
        team_display_names_path=args.team_display_names,
        experiments_dir=experiments_dir,
        action_data_root=args.action_data_root,
        action_proxy_url=args.action_proxy_url,
        action_timeout_seconds=args.action_timeout_seconds,
        host=args.host,
        port=args.port,
    )
    return 0


def _validate_odds_snapshots(args: argparse.Namespace) -> int:
    profile = load_competition_profile(args.profile)
    snapshots = read_odds_snapshots(args.snapshots)
    _validate_snapshot_competition(snapshots, profile.profile_id)
    print(f"Validated {len(snapshots)} raw odds snapshots for {profile.profile_id}.")
    return 0


def _attach_odds_snapshots(args: argparse.Namespace) -> int:
    profile = load_competition_profile(args.profile)
    matches = read_matches(args.matches)
    validate_matches_for_profile(matches, profile)
    snapshots = read_odds_snapshots(args.snapshots)
    _validate_snapshot_competition(snapshots, profile.profile_id)
    cutoff_utc = _parse_aware_utc(args.cutoff, "--cutoff") if args.cutoff else None
    attachment_result = attach_odds_snapshots(
        matches,
        snapshots,
        cutoff_utc=cutoff_utc,
    )
    fieldnames, source_rows = _read_csv_rows(Path(args.matches))
    if len(source_rows) != len(matches):
        raise ValueError("Historical CSV changed while odds snapshots were being attached.")

    output_path = Path(args.output)
    manifest_path = Path(args.manifest)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing odds output: {output_path}")
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing odds manifest: {manifest_path}")

    odds_columns = (
        "odds_a",
        "odds_draw",
        "odds_b",
        "odds_captured_at",
        "odds_provider",
        "odds_source_url",
        "odds_raw_payload_sha256",
    )
    output_fieldnames = list(fieldnames)
    for column in odds_columns:
        if column not in output_fieldnames:
            output_fieldnames.append(column)
    output_rows = [dict(row) for row in source_rows]
    attachment_payload: list[dict[str, Any]] = []
    for attachment in attachment_result.attachments:
        snapshot = attachment.snapshot
        row = output_rows[attachment.match_index]
        row.update(
            {
                "odds_a": _format_decimal_odds(snapshot.odds_a),
                "odds_draw": _format_decimal_odds(snapshot.odds_draw),
                "odds_b": _format_decimal_odds(snapshot.odds_b),
                "odds_captured_at": _utc_iso(snapshot.captured_at_utc),
                "odds_provider": snapshot.provider,
                "odds_source_url": snapshot.source_url,
                "odds_raw_payload_sha256": snapshot.raw_payload_sha256.lower(),
            }
        )
        attachment_payload.append(
            {
                "fixture": fixture_identity_as_dict(attachment.fixture_identity),
                "snapshot": odds_snapshot_as_dict(snapshot),
            }
        )
    for row in output_rows:
        for column in odds_columns:
            row.setdefault(column, "")
    _write_csv_new(output_path, output_fieldnames, output_rows)

    manifest = {
        "schema_version": 1,
        "record_type": "odds_snapshot_attachment",
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "competition_id": profile.profile_id,
        "sources": {
            "historical_matches_path": str(Path(args.matches).resolve()),
            "historical_matches_sha256": _sha256_file(Path(args.matches)),
            "raw_snapshots_path": str(Path(args.snapshots).resolve()),
            "raw_snapshots_sha256": _sha256_file(Path(args.snapshots)),
            "raw_snapshot_count": len(snapshots),
        },
        "selection": {
            "provider": attachment_result.provider,
            "cutoff_utc": _utc_iso(cutoff_utc) if cutoff_utc is not None else None,
            "latest_snapshot_per_fixture": True,
            "selected_snapshot_count": attachment_result.selected_snapshot_count,
            "skipped_after_cutoff_count": attachment_result.skipped_after_cutoff_count,
        },
        "coverage": {
            "historical_match_count": len(matches),
            "attached_match_count": len(attachment_result.attachments),
            "coverage_rate": len(attachment_result.attachments) / len(matches) if matches else 0.0,
            "unmatched_snapshot_count": attachment_result.unmatched_snapshot_count,
        },
        "attachments": attachment_payload,
        "output": {
            "path": str(output_path.resolve()),
            "sha256": _sha256_file(output_path),
            "row_count": len(output_rows),
        },
    }
    write_json_new(manifest_path, manifest)
    print(output_path)
    print(manifest_path)
    return 0


def _summarize_sporttery_market_movement(args: argparse.Namespace) -> int:
    profile = load_competition_profile(args.profile)
    created_at_utc = _parse_aware_utc(args.created_at, "--created-at") if args.created_at else None
    capture_dirs = discover_sporttery_capture_directories(
        args.captures_root,
        competition_id=profile.profile_id,
    )
    report = build_sporttery_market_movement(
        capture_dirs,
        competition_id=profile.profile_id,
        created_at_utc=created_at_utc,
    )
    write_json_new(args.output, report)
    print(args.output)
    return 0


def _evaluate_sporttery_total_goals(args: argparse.Namespace) -> int:
    profile = load_competition_profile(args.profile)
    evaluation_dir = Path(args.evaluations_dir)
    if not evaluation_dir.is_dir():
        raise ValueError(f"--evaluations-dir is not a directory: {evaluation_dir}")
    created_at_utc = _parse_aware_utc(args.created_at, "--created-at") if args.created_at else None
    report = evaluate_sporttery_total_goal_candidates(
        args.market_batch,
        sorted(evaluation_dir.glob("*.json")),
        competition_id=profile.profile_id,
        signal_threshold=args.signal_threshold,
        minimum_fixtures=args.minimum_fixtures,
        created_at_utc=created_at_utc,
    )
    write_json_new(args.output, report)
    print(args.output)
    return 0


def _paired_experiments_root(args: argparse.Namespace) -> Path:
    explicit_root = getattr(args, "experiments_dir", None)
    if explicit_root:
        return Path(explicit_root)
    return Path(args.archive_dir).parent / "prediction_experiments"


def _snapshot_predict(args: argparse.Namespace) -> int:
    profile = load_competition_profile(args.profile)
    as_of_utc = _parse_aware_utc(args.as_of, "--as-of")
    matches = read_matches(args.matches)
    validate_matches_for_profile(matches, profile)
    training_matches = [
        match for match in matches if _as_utc(match.kickoff_utc, "historical kickoff") < as_of_utc
    ]
    if not training_matches:
        raise ValueError("No historical matches are available before --as-of.")

    fixtures = read_fixtures(args.fixtures)
    _validate_snapshot_fixtures(fixtures, profile.profile_id, as_of_utc)
    snapshot_id = _validate_record_id(args.snapshot_id, "snapshot ID")
    model_class, config, model_strategy = _select_snapshot_model_strategy(
        profile.profile_id,
        training_matches,
        args,
    )
    predictions = []
    seen_fixture_keys: set[str] = set()
    for fixture in fixtures:
        fixture_key = _fixture_key(fixture)
        if fixture_key in seen_fixture_keys:
            raise ValueError(f"Duplicate fixture identity in snapshot input: {fixture_key}.")
        seen_fixture_keys.add(fixture_key)
        model = model_class(config).fit(
            training_matches,
            reference_date=fixture.date if config.time_decay_half_life_days is not None else None,
        )
        prediction = model.predict(fixture)
        prediction_payload = _archived_prediction_payload(prediction)
        predictions.append(
            {
                "fixture_key": fixture_key,
                "fixture": _json_safe(asdict(fixture)),
                "prediction": prediction_payload,
            }
        )

    snapshot = {
        "schema_version": 1,
        "record_type": "prediction_snapshot",
        "snapshot_id": snapshot_id,
        "competition_id": profile.profile_id,
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "as_of_utc": _utc_iso(as_of_utc),
        "model_strategy": model_strategy,
        "model_config": _json_safe(asdict(config)),
        "training": {
            "source_path": str(Path(args.matches).resolve()),
            "source_sha256": _sha256_file(Path(args.matches)),
            "match_count": len(training_matches),
            "records": [_json_safe(asdict(match)) for match in training_matches],
        },
        "fixtures": {
            "source_path": str(Path(args.fixtures).resolve()),
            "source_sha256": _sha256_file(Path(args.fixtures)),
            "count": len(fixtures),
        },
        "predictions": predictions,
    }
    output_path = Path(args.archive_dir) / profile.profile_id / f"{snapshot_id}.json"
    experiments_root = _paired_experiments_root(args)
    experiment_path = experiments_root / profile.profile_id / f"{snapshot_id}.json"
    if experiment_path.exists():
        raise FileExistsError(
            "Refusing to create a formal snapshot without a uniquely paired observation experiment: "
            f"{experiment_path}"
        )
    write_json_new(output_path, snapshot)
    _snapshot_experiment(
        argparse.Namespace(
            baseline_snapshot=str(output_path),
            experiments_dir=str(experiments_root),
            experiment_id=snapshot_id,
            candidate=getattr(args, "experiment_candidate", "regime_balanced"),
        )
    )
    print(output_path)
    return 0


def _snapshot_experiment(args: argparse.Namespace) -> int:
    """Predict a frozen formal snapshot with a rejected candidate without touching it."""
    baseline_path = Path(args.baseline_snapshot)
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"--baseline-snapshot does not exist: {baseline_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError("--baseline-snapshot must be valid JSON.") from error
    if not isinstance(baseline, dict):
        raise ValueError("--baseline-snapshot must contain an object.")
    if baseline.get("schema_version") != 1 or baseline.get("record_type") != "prediction_snapshot":
        raise ValueError("--baseline-snapshot must be a version 1 prediction_snapshot record.")

    competition_id = _validate_record_id(baseline.get("competition_id"), "baseline competition ID")
    profile = load_competition_profile(competition_id)
    snapshot_id = _validate_record_id(baseline.get("snapshot_id"), "baseline snapshot ID")
    as_of_utc = _parse_aware_utc(str(baseline.get("as_of_utc", "")), "baseline as_of_utc")
    training = baseline.get("training")
    if not isinstance(training, dict) or not isinstance(training.get("records"), list):
        raise ValueError("Baseline snapshot is missing immutable training records.")
    training_matches = [
        _training_record_from_snapshot_payload(record, index=index)
        for index, record in enumerate(training["records"], start=1)
    ]
    if not training_matches:
        raise ValueError("Baseline snapshot has no training records.")
    validate_matches_for_profile(training_matches, profile)
    if any(_as_utc(match.kickoff_utc, "baseline training kickoff") >= as_of_utc for match in training_matches):
        raise ValueError("Baseline snapshot training contains a match at or after its as_of_utc.")

    raw_predictions = baseline.get("predictions")
    if not isinstance(raw_predictions, list) or not raw_predictions:
        raise ValueError("Baseline snapshot is missing predictions.")
    candidate_configs = _default_two_stage_candidates()
    config = candidate_configs[args.candidate]
    experiment_predictions: list[dict[str, Any]] = []
    seen_fixture_keys: set[str] = set()
    for index, item in enumerate(raw_predictions, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Baseline prediction {index} must be an object.")
        fixture_key = _validate_record_id(item.get("fixture_key"), f"baseline fixture key {index}")
        if fixture_key in seen_fixture_keys:
            raise ValueError(f"Baseline snapshot has duplicate fixture key: {fixture_key}.")
        seen_fixture_keys.add(fixture_key)
        raw_fixture = item.get("fixture")
        raw_prediction = item.get("prediction")
        if not isinstance(raw_fixture, dict) or not isinstance(raw_prediction, dict):
            raise ValueError(f"Baseline prediction {fixture_key} is incomplete.")
        fixture = _fixture_from_snapshot_payload(raw_fixture, index=index)
        _validate_snapshot_fixtures([fixture], profile.profile_id, as_of_utc)
        _prediction_from_snapshot_payload(raw_prediction)
        model = TwoStageVenueScoreModel(config).fit(
            training_matches,
            reference_date=fixture.date if config.time_decay_half_life_days is not None else None,
        )
        experiment_predictions.append(
            {
                "fixture_key": fixture_key,
                "fixture": raw_fixture,
                "baseline_prediction": raw_prediction,
                "prediction": _archived_prediction_payload(model.predict(fixture)),
            }
        )

    experiment_id = _validate_record_id(args.experiment_id, "experiment ID")
    experiment = {
        "schema_version": 1,
        "record_type": "prediction_experiment_snapshot",
        "experiment_id": experiment_id,
        "competition_id": profile.profile_id,
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "as_of_utc": _utc_iso(as_of_utc),
        "experiment_status": "rejected_candidate_observation_only",
        "cannot_be_used_for_formal_evaluation_or_model_upgrade": True,
        "formal_baseline": {
            "path": str(baseline_path.resolve()),
            "snapshot_id": snapshot_id,
            "snapshot_sha256": _sha256_file(baseline_path),
            "created_at_utc": baseline.get("created_at_utc"),
            "model_strategy": baseline.get("model_strategy"),
            "model_config": baseline.get("model_config"),
        },
        "model_strategy": {
            "model_type": "two_stage_venue_score",
            "model_class": "TwoStageVenueScoreModel",
            "candidate_label": args.candidate,
            "acceptance_status": "rejected_by_independent_forward_backtest",
            "usage": "observation_only_side_by_side_with_frozen_formal_baseline",
        },
        "model_config": _json_safe(asdict(config)),
        "training": {
            "source_path": training.get("source_path"),
            "source_sha256": training.get("source_sha256"),
            "match_count": len(training_matches),
            "records_sha256": _sha256_records(training_matches),
        },
        "fixtures": {
            "count": len(experiment_predictions),
            "baseline_snapshot_id": snapshot_id,
        },
        "predictions": experiment_predictions,
    }
    output_path = Path(args.experiments_dir) / profile.profile_id / f"{experiment_id}.json"
    write_json_new(output_path, experiment)
    print(output_path)
    return 0


def _capture_kleague_upcoming_fixtures(args: argparse.Namespace):
    profile = load_competition_profile(args.profile)
    if profile.profile_id != "k_league_1":
        raise ValueError(
            "The official upcoming-fixture adapter is currently enabled only for k_league_1."
        )
    matches = read_matches(args.matches)
    validate_matches_for_profile(matches, profile)
    as_of_utc = _parse_aware_utc(args.as_of, "--as-of") if args.as_of else None
    return fetch_kleague_upcoming_fixtures(
        matches=matches,
        output_dir=args.output_dir,
        horizon_hours=args.horizon_hours,
        source_url=args.source_url or KLEAGUE_SCHEDULE_API_URL,
        timeout_seconds=args.timeout_seconds,
        as_of_utc=as_of_utc,
        proxy_url=args.proxy_url,
    )


def _capture_upcoming_fixtures(args: argparse.Namespace):
    """Dispatch fixture acquisition to the profile's isolated official source adapter."""
    profile = load_competition_profile(args.profile)
    if profile.profile_id == "k_league_1":
        return _capture_kleague_upcoming_fixtures(args)
    matches = read_matches(args.matches)
    validate_matches_for_profile(matches, profile)
    as_of_utc = _parse_aware_utc(args.as_of, "--as-of") if args.as_of else None
    provider = getattr(args, "fixture_provider", "profile-default")
    if profile.profile_id == "english_premier_league":
        if provider != "profile-default":
            raise ValueError(f"Unsupported English Premier League fixture provider: {provider!r}.")
        return fetch_espn_league_upcoming_fixtures(
            matches=matches,
            output_dir=args.output_dir,
            competition_id=profile.profile_id,
            league_code="eng.1",
            source_name=ESPN_ENGLISH_PREMIER_LEAGUE_SOURCE_NAME,
            source_url=args.source_url or ESPN_ENGLISH_PREMIER_LEAGUE_SCOREBOARD_ENDPOINT,
            season_start_month=8,
            horizon_hours=args.horizon_hours,
            timeout_seconds=args.timeout_seconds,
            as_of_utc=as_of_utc,
            proxy_url=args.proxy_url,
        )
    if profile.profile_id != "brazil_serie_a":
        raise ValueError(
            "The official upcoming-fixture adapter is currently enabled only for "
            "k_league_1, brazil_serie_a, and english_premier_league."
        )
    if provider not in {"profile-default", "sporttery"}:
        raise ValueError(f"Unsupported Brazilian Serie A fixture provider: {provider!r}.")
    return fetch_sporttery_brazil_serie_a_upcoming_fixtures(
        matches=matches,
        output_dir=args.output_dir,
        horizon_hours=args.horizon_hours,
        team_aliases=_read_sporttery_team_aliases(
            Path(getattr(args, "sporttery_aliases", "config/brazil_serie_a_sporttery_aliases.json"))
        ),
        source_url=args.source_url or SPORTTERY_BRAZIL_SERIE_A_SCHEDULE_API_URL,
        timeout_seconds=args.timeout_seconds,
        as_of_utc=as_of_utc,
        proxy_url=args.proxy_url,
    )


def _fetch_upcoming_fixtures(args: argparse.Namespace) -> int:
    paths = _capture_upcoming_fixtures(args)
    print(paths.fixtures_csv)
    print(paths.manifest_json)
    return 0


def _snapshot_upcoming(args: argparse.Namespace) -> int:
    _validate_record_id(args.snapshot_id, "snapshot ID")
    capture_args = argparse.Namespace(
        profile=args.profile,
        matches=args.matches,
        output_dir=args.source_output_dir,
        horizon_hours=args.horizon_hours,
        fixture_provider=args.fixture_provider,
        sporttery_aliases=args.sporttery_aliases,
        source_url=args.source_url,
        timeout_seconds=args.timeout_seconds,
        proxy_url=args.proxy_url,
        as_of=None,
    )
    paths = _capture_upcoming_fixtures(capture_args)
    capture_manifest = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    accepted_count = capture_manifest["coverage"]["accepted_fixture_count"]
    if accepted_count == 0:
        raise ValueError(
            "The official source returned no verified fixtures inside the requested prediction window."
        )
    snapshot_args = argparse.Namespace(
        profile=args.profile,
        matches=args.matches,
        fixtures=str(paths.fixtures_csv),
        as_of=capture_manifest["window"]["starts_after_utc"],
        archive_dir=args.archive_dir,
        snapshot_id=args.snapshot_id,
        max_goals=args.max_goals,
        time_decay_half_life_days=args.time_decay_half_life_days,
        selection_min_train_matches=args.selection_min_train_matches,
        experiments_dir=getattr(args, "experiments_dir", None),
        experiment_candidate=getattr(args, "experiment_candidate", "regime_balanced"),
    )
    return _snapshot_predict(snapshot_args)


def _capture_k1_72h_cycle(args: argparse.Namespace) -> int:
    """Create one complete, immutable K League 1 pre-match capture cycle."""
    snapshot_id = _validate_record_id(args.snapshot_id, "snapshot ID")
    cycle_id = _validate_record_id(args.cycle_id, "cycle ID")
    if args.horizon_hours != 72:
        raise ValueError("capture-k1-72h-cycle is fixed to a 72-hour horizon.")
    capture_args = argparse.Namespace(
        profile="k_league_1",
        matches=args.matches,
        output_dir=args.source_output_dir,
        horizon_hours=args.horizon_hours,
        source_url=args.source_url,
        timeout_seconds=args.timeout_seconds,
        proxy_url=args.proxy_url,
        as_of=None,
    )
    source_paths = _capture_kleague_upcoming_fixtures(capture_args)
    source_manifest = _read_json_object(source_paths.manifest_json, "official fixture capture manifest")
    accepted_count = _required_nonnegative_int(
        _required_json_object(source_manifest.get("coverage"), "official fixture capture coverage").get(
            "accepted_fixture_count"
        ),
        "official fixture capture accepted_fixture_count",
    )
    if accepted_count == 0:
        raise ValueError("The official source returned no verified K League 1 fixtures in the 72-hour window.")
    window = _required_json_object(source_manifest.get("window"), "official fixture capture window")
    snapshot_as_of = _required_json_text(window.get("starts_after_utc"), "official fixture capture starts_after_utc")

    market_args = argparse.Namespace(
        profile="k_league_1",
        league_id="48",
        aliases=args.sporttery_aliases,
        fixtures=str(source_paths.fixtures_csv),
        output_dir=args.market_output_dir,
    )
    market_manifest_path = _capture_sporttery_upcoming_history_batch(market_args)
    market_manifest = _read_json_object(market_manifest_path, "Sporttery market-history batch manifest")
    if market_manifest.get("record_type") != "sporttery_upcoming_history_batch_capture":
        raise ValueError("Sporttery market-history batch has an unsupported record type.")
    market_coverage = _required_json_object(market_manifest.get("coverage"), "Sporttery market-history coverage")

    snapshot_args = argparse.Namespace(
        profile="k_league_1",
        matches=args.matches,
        fixtures=str(source_paths.fixtures_csv),
        as_of=snapshot_as_of,
        archive_dir=args.archive_dir,
        snapshot_id=snapshot_id,
        max_goals=args.max_goals,
        time_decay_half_life_days=args.time_decay_half_life_days,
        selection_min_train_matches=args.selection_min_train_matches,
        experiments_dir=getattr(args, "experiments_dir", None),
        experiment_candidate=getattr(args, "experiment_candidate", "regime_balanced"),
    )
    _snapshot_predict(snapshot_args)
    snapshot_path = Path(args.archive_dir) / "k_league_1" / f"{snapshot_id}.json"
    if not snapshot_path.is_file():
        raise ValueError("Formal K League 1 snapshot was not created by the capture cycle.")
    experiment_path = _paired_experiments_root(snapshot_args) / "k_league_1" / f"{snapshot_id}.json"
    if not experiment_path.is_file():
        raise ValueError("Observation-only K League 1 experiment was not created by the capture cycle.")
    fixture_sources = _fixture_source_event_map(source_paths.fixtures_csv)
    if len(fixture_sources) != accepted_count:
        raise ValueError("Official fixture capture has an inconsistent accepted-fixture source-event map.")

    cycle = {
        "schema_version": 1,
        "record_type": "k_league_1_capture_cycle",
        "cycle_id": cycle_id,
        "competition_id": "k_league_1",
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "window": {
            "horizon_hours": 72,
            "starts_after_utc": snapshot_as_of,
            "accepted_fixture_count": accepted_count,
        },
        "official_fixture_capture": {
            "fixtures_path": str(source_paths.fixtures_csv.resolve()),
            "fixtures_sha256": _sha256_file(source_paths.fixtures_csv),
            "manifest_path": str(source_paths.manifest_json.resolve()),
            "manifest_sha256": _sha256_file(source_paths.manifest_json),
        },
        "fixture_sources": fixture_sources,
        "market_batch": {
            "manifest_path": str(market_manifest_path.resolve()),
            "manifest_sha256": _sha256_file(market_manifest_path),
            "batches_root": str(market_manifest_path.parent.parent.resolve()),
            "linked_fixture_count": _required_nonnegative_int(
                market_coverage.get("linked_fixture_count"), "Sporttery linked_fixture_count"
            ),
            "unlinked_fixture_count": _required_nonnegative_int(
                market_coverage.get("unlinked_fixture_count"), "Sporttery unlinked_fixture_count"
            ),
        },
        "formal_snapshot": {
            "path": str(snapshot_path.resolve()),
            "sha256": _sha256_file(snapshot_path),
            "snapshot_id": snapshot_id,
            "as_of_utc": snapshot_as_of,
            "archive_dir": str(Path(args.archive_dir).resolve()),
        },
        "observation_experiment": {
            "path": str(experiment_path.resolve()),
            "sha256": _sha256_file(experiment_path),
            "experiment_id": snapshot_id,
            "status": "rejected_candidate_observation_only",
        },
        "invariants": {
            "competition_profile_isolation": True,
            "market_history_captured_before_formal_snapshot": True,
            "unlinked_sporttery_markets_not_inferred": True,
            "formal_snapshot_is_immutable": True,
            "training_dataset_not_modified": True,
        },
    }
    output_path = Path(args.cycle_dir) / "k_league_1" / f"{cycle_id}.json"
    write_json_new(output_path, cycle)
    print(output_path)
    return 0


def _capture_sporttery_upcoming_history_batch(args: argparse.Namespace) -> Path:
    """Reuse the audited Sporttery batch capture command from one CLI cycle entry point."""
    try:
        from scripts.capture_sporttery_upcoming_history import main as capture_main
    except ImportError as error:
        raise ValueError("The bundled Sporttery upcoming-history capture command is unavailable.") from error
    result = capture_main(
        [
            "--profile",
            args.profile,
            "--league-id",
            str(args.league_id),
            "--aliases",
            str(args.aliases),
            "--fixtures",
            str(args.fixtures),
            "--output-dir",
            str(args.output_dir),
        ]
    )
    if result != 0:
        raise ValueError("Sporttery upcoming-history capture did not complete successfully.")
    manifest_path = Path(args.output_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Sporttery upcoming-history capture did not create manifest.json.")
    return manifest_path


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Missing {label}: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {label}: {path}") from error
    return _required_json_object(payload, label)


def _read_sporttery_team_aliases(path: Path) -> dict[str, str]:
    """Load explicit source-to-model team IDs without falling back to display-name guesses."""
    payload = _read_json_object(path, "Sporttery team alias configuration")
    aliases: dict[str, str] = {}
    for source_id, model_id in payload.items():
        if (
            not isinstance(source_id, str)
            or not source_id.startswith("sporttery:")
            or not source_id.removeprefix("sporttery:").isdigit()
            or not isinstance(model_id, str)
            or not model_id.strip()
        ):
            raise ValueError(
                "Sporttery team alias configuration must map sporttery:<numeric-id> "
                "to a non-empty stable model team ID."
            )
        aliases[source_id] = model_id.strip()
    if not aliases:
        raise ValueError("Sporttery team alias configuration must not be empty.")
    return aliases


def _required_json_object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object.")
    return value


def _required_json_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text.")
    return value.strip()


def _required_nonnegative_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer.")
    return value


def _fixture_source_event_map(fixtures_path: Path) -> list[dict[str, str]]:
    """Retain the official event key that MatchInput intentionally excludes."""
    fixtures = read_fixtures(fixtures_path)
    with fixtures_path.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    if len(fixtures) != len(source_rows) or not fixtures:
        raise ValueError("Official fixture CSV must contain one readable source row per accepted fixture.")
    mapping: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    for fixture, row in zip(fixtures, source_rows, strict=True):
        fixture_key = _fixture_key(fixture)
        source_event_id = _required_json_text(row.get("source_event_id"), "official fixture source_event_id")
        if fixture_key in seen_keys:
            raise ValueError(f"Official fixture CSV has a duplicate fixture key: {fixture_key}.")
        seen_keys.add(fixture_key)
        mapping.append({"fixture_key": fixture_key, "source_event_id": source_event_id})
    return mapping


def _close_k1_cycle(args: argparse.Namespace) -> int:
    """Close one immutable K League 1 cycle once official FT90 results are available."""
    close_id = _validate_record_id(args.close_id, "close ID")
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be greater than zero.")
    cycle_path = Path(args.cycle_manifest)
    cycle = _read_json_object(cycle_path, "K League 1 capture cycle manifest")
    if cycle.get("schema_version") != 1 or cycle.get("record_type") != "k_league_1_capture_cycle":
        raise ValueError("--cycle-manifest must be a version 1 k_league_1_capture_cycle record.")
    if cycle.get("competition_id") != "k_league_1":
        raise ValueError("--cycle-manifest must be isolated to k_league_1.")
    cycle_id = _validate_record_id(cycle.get("cycle_id"), "cycle ID")
    formal_snapshot = _required_json_object(cycle.get("formal_snapshot"), "cycle formal_snapshot")
    snapshot_path = Path(_required_json_text(formal_snapshot.get("path"), "cycle formal snapshot path"))
    expected_snapshot_sha256 = _required_json_text(
        formal_snapshot.get("sha256"), "cycle formal snapshot SHA-256"
    )
    if _sha256_file(snapshot_path) != expected_snapshot_sha256:
        raise ValueError("Cycle formal snapshot SHA-256 no longer matches its immutable manifest.")
    snapshot = _read_json_object(snapshot_path, "formal prediction snapshot")
    if snapshot.get("schema_version") != 1 or snapshot.get("record_type") != "prediction_snapshot":
        raise ValueError("Cycle formal snapshot has an unsupported record type.")
    snapshot_id = _validate_record_id(snapshot.get("snapshot_id"), "formal snapshot ID")
    if formal_snapshot.get("snapshot_id") != snapshot_id or snapshot.get("competition_id") != "k_league_1":
        raise ValueError("Cycle formal snapshot identity does not match the snapshot payload.")
    archive_dir = Path(_required_json_text(formal_snapshot.get("archive_dir"), "cycle archive_dir"))
    predictions = snapshot.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("Cycle formal snapshot is missing predictions.")
    source_events = _cycle_source_event_index(cycle)
    if len(source_events) != len(predictions):
        raise ValueError("Cycle source-event map does not cover every formal snapshot fixture.")

    recorded_at = datetime.now(timezone.utc)
    results_dir = archive_dir / "k_league_1" / "results"
    raw_dir = Path(args.close_dir) / "k_league_1" / "raw" / close_id
    result_rows: list[dict[str, Any]] = []
    pending: list[dict[str, str]] = []
    for prediction_index, item in enumerate(predictions, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Cycle snapshot prediction {prediction_index} must be an object.")
        fixture_key = _validate_record_id(item.get("fixture_key"), "cycle snapshot fixture key")
        fixture = item.get("fixture")
        if not isinstance(fixture, dict):
            raise ValueError(f"Cycle snapshot fixture {fixture_key} is invalid.")
        kickoff_utc = _parse_aware_utc(str(fixture.get("kickoff_utc", "")), "cycle fixture kickoff")
        result_path = results_dir / f"{snapshot_id}__{fixture_key}.json"
        if result_path.is_file():
            existing = _read_json_object(result_path, f"existing result archive for {fixture_key}")
            _validate_result_archive(
                existing,
                snapshot_id=snapshot_id,
                snapshot_sha256=expected_snapshot_sha256,
                competition_id="k_league_1",
                fixture_key=fixture_key,
                fixture=fixture,
            )
            result_rows.append(
                {"fixture_key": fixture_key, "status": "already_archived", "path": str(result_path.resolve())}
            )
            continue
        if recorded_at < kickoff_utc:
            pending.append({"fixture_key": fixture_key, "reason": "kickoff_not_reached"})
            continue
        official = _fetch_kleague_ft90_result(
            source_events[fixture_key],
            timeout_seconds=args.timeout_seconds,
            proxy_url=args.proxy_url,
        )
        if official is None:
            pending.append({"fixture_key": fixture_key, "reason": "official_result_not_ready"})
            continue
        raw_path = raw_dir / f"{fixture_key}.json"
        _write_bytes_new(raw_path, official["raw_payload"])
        result_record_path = _archive_official_kleague_result(
            snapshot_path=snapshot_path,
            snapshot=snapshot,
            archive_dir=archive_dir,
            fixture_key=fixture_key,
            fixture=fixture,
            recorded_at_utc=recorded_at,
            official=official,
            raw_path=raw_path,
        )
        result_rows.append(
            {
                "fixture_key": fixture_key,
                "status": "official_ft90_archived",
                "path": str(result_record_path.resolve()),
                "source_event_id": source_events[fixture_key],
            }
        )

    evaluation_path: Path | None = None
    market_report_path: Path | None = None
    market_report_status = "waiting_for_cycle_evaluation"
    all_results_archived = not pending and len(result_rows) == len(predictions)
    if all_results_archived:
        evaluation_id = f"{snapshot_id}-{close_id}"
        evaluation_path = archive_dir / "k_league_1" / "evaluations" / f"{evaluation_id}.json"
        if not evaluation_path.is_file():
            _evaluate_archive(
                argparse.Namespace(
                    snapshot=str(snapshot_path),
                    archive_dir=str(archive_dir),
                    evaluation_id=evaluation_id,
                )
            )
        market_report_path, market_report_status = _write_k1_total_goal_cycle_report(
            cycle=cycle,
            archive_dir=archive_dir,
            close_dir=Path(args.close_dir),
            close_id=close_id,
        )

    close_record = {
        "schema_version": 1,
        "record_type": "k_league_1_cycle_close",
        "close_id": close_id,
        "cycle": {
            "path": str(cycle_path.resolve()),
            "sha256": _sha256_file(cycle_path),
            "cycle_id": cycle_id,
        },
        "competition_id": "k_league_1",
        "created_at_utc": _utc_iso(recorded_at),
        "formal_snapshot": {
            "path": str(snapshot_path.resolve()),
            "sha256": expected_snapshot_sha256,
            "snapshot_id": snapshot_id,
        },
        "result_archives": result_rows,
        "pending_fixtures": pending,
        "evaluation": (
            {"status": "completed", "path": str(evaluation_path.resolve()), "sha256": _sha256_file(evaluation_path)}
            if evaluation_path is not None
            else {"status": "waiting_for_all_official_ft90_results"}
        ),
        "total_goal_candidate_report": (
            {
                "status": market_report_status,
                "path": str(market_report_path.resolve()),
                "sha256": _sha256_file(market_report_path),
            }
            if market_report_path is not None
            else {"status": "waiting_for_cycle_evaluation"}
        ),
        "invariants": {
            "official_ft90_only": True,
            "formal_snapshot_not_modified": True,
            "training_dataset_not_modified": True,
            "automatic_model_upgrade_allowed": False,
        },
    }
    output_path = Path(args.close_dir) / "k_league_1" / f"{close_id}.json"
    write_json_new(output_path, close_record)
    print(output_path)
    return 0


def _reconcile_brazil_serie_a_results(args: argparse.Namespace) -> int:
    """Close due Brazilian Serie A snapshots using one complete, auditable ESPN data refresh."""
    reconciliation_id = _validate_record_id(args.reconciliation_id, "reconciliation ID")
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be greater than zero.")
    if args.retries < 0:
        raise ValueError("--retries cannot be negative.")

    output_path = Path(args.close_dir) / "brazil_serie_a" / f"{reconciliation_id}.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite Brazilian Serie A reconciliation record: {output_path}")

    refreshed = _refresh_brazil_serie_a_result_data(args)
    matches_path = Path(refreshed["output_path"])
    manifest_path = Path(refreshed["manifest_path"])
    result_index, source_index = _read_brazil_serie_a_imported_results(
        matches_path=matches_path,
        manifest_path=manifest_path,
    )

    archive_dir = Path(args.archive_dir)
    lifecycle_dir = Path(args.lifecycle_dir)
    profile_archive_dir = archive_dir / "brazil_serie_a"
    recorded_at = datetime.now(timezone.utc)
    snapshot_rows: list[dict[str, Any]] = []
    result_count = 0
    evaluation_count = 0
    checkpoint_count = 0

    for snapshot_path in sorted(profile_archive_dir.glob("*.json")) if profile_archive_dir.is_dir() else []:
        snapshot = _read_json_object(snapshot_path, "Brazilian Serie A prediction snapshot")
        if snapshot.get("schema_version") != 1 or snapshot.get("record_type") != "prediction_snapshot":
            raise ValueError(f"Brazilian Serie A archive contains an unsupported snapshot: {snapshot_path}")
        if snapshot.get("competition_id") != "brazil_serie_a":
            raise ValueError(f"Brazilian Serie A archive crosses competition profiles: {snapshot_path}")
        snapshot_id = _validate_record_id(snapshot.get("snapshot_id"), "Brazilian Serie A snapshot ID")
        predictions = snapshot.get("predictions")
        if not isinstance(predictions, list) or not predictions:
            raise ValueError(f"Brazilian Serie A snapshot has no predictions: {snapshot_path}")
        snapshot_sha256 = _sha256_file(snapshot_path)
        fixture_rows: list[dict[str, Any]] = []
        unresolved = 0

        for item in predictions:
            if not isinstance(item, dict):
                raise ValueError(f"Brazilian Serie A snapshot {snapshot_id} has an invalid prediction.")
            fixture_key = _validate_record_id(item.get("fixture_key"), "Brazilian Serie A fixture key")
            fixture = item.get("fixture")
            if not isinstance(fixture, dict):
                raise ValueError(f"Brazilian Serie A snapshot {snapshot_id} has an invalid fixture.")
            kickoff_utc = _parse_aware_utc(
                str(fixture.get("kickoff_utc", "")),
                "Brazilian Serie A snapshot fixture kickoff",
            )
            result_path = profile_archive_dir / "results" / f"{snapshot_id}__{fixture_key}.json"
            if result_path.is_file():
                existing = _read_json_object(result_path, "existing Brazilian Serie A result archive")
                _validate_result_archive(
                    existing,
                    snapshot_id=snapshot_id,
                    snapshot_sha256=snapshot_sha256,
                    competition_id="brazil_serie_a",
                    fixture_key=fixture_key,
                    fixture=fixture,
                )
                fixture_rows.append(
                    {
                        "fixture_key": fixture_key,
                        "status": "already_archived",
                        "path": str(result_path.resolve()),
                    }
                )
                continue
            if kickoff_utc > recorded_at:
                unresolved += 1
                fixture_rows.append(
                    {"fixture_key": fixture_key, "status": "waiting_for_kickoff"}
                )
                continue

            imported = result_index.get(_fixture_result_identity(fixture))
            if imported is None:
                unresolved += 1
                fixture_rows.append(
                    {
                        "fixture_key": fixture_key,
                        "status": "waiting_for_complete_espn_ft90_result",
                    }
                )
                continue
            source = source_index.get(imported["source_event_id"])
            if source is None:
                raise ValueError(
                    "Imported Brazilian Serie A result has no immutable ESPN summary evidence: "
                    f"{imported['source_event_id']}"
                )
            archived_result = _archive_imported_brazil_serie_a_result(
                archive_dir=archive_dir,
                snapshot_path=snapshot_path,
                snapshot_id=snapshot_id,
                snapshot_sha256=snapshot_sha256,
                fixture_key=fixture_key,
                fixture=fixture,
                recorded_at=recorded_at,
                imported=imported,
                source=source,
                curated_matches_path=matches_path,
                import_manifest_path=manifest_path,
            )
            result_count += 1
            fixture_rows.append(
                {
                    "fixture_key": fixture_key,
                    "status": "official_ft90_archived",
                    "path": str(archived_result.resolve()),
                    "source_event_id": imported["source_event_id"],
                }
            )

        evaluation_path = _find_snapshot_evaluation(
            archive_dir=archive_dir,
            competition_id="brazil_serie_a",
            snapshot_id=snapshot_id,
        )
        checkpoint_path = _find_snapshot_training_checkpoint(
            lifecycle_dir=lifecycle_dir,
            competition_id="brazil_serie_a",
            snapshot_id=snapshot_id,
        )
        if unresolved == 0 and evaluation_path is None:
            evaluation_id = _derived_record_id(snapshot_id, reconciliation_id, "evaluation")
            _evaluate_archive(
                argparse.Namespace(
                    snapshot=str(snapshot_path),
                    archive_dir=str(archive_dir),
                    evaluation_id=evaluation_id,
                )
            )
            evaluation_path = profile_archive_dir / "evaluations" / f"{evaluation_id}.json"
            if not evaluation_path.is_file():
                raise ValueError("Brazilian Serie A archive evaluation did not create its immutable report.")
            evaluation_count += 1
        if unresolved == 0 and evaluation_path is not None and checkpoint_path is None:
            checkpoint_id = _derived_record_id(snapshot_id, reconciliation_id, "training-update")
            checkpoint_path = lifecycle_dir / "brazil_serie_a" / f"{checkpoint_id}.json"
            _verify_training_update(
                argparse.Namespace(
                    profile="brazil_serie_a",
                    evaluation=str(evaluation_path),
                    matches=str(matches_path),
                    output=str(checkpoint_path),
                )
            )
            if not checkpoint_path.is_file():
                raise ValueError("Brazilian Serie A training verification did not create its immutable checkpoint.")
            checkpoint_count += 1

        status = "waiting_for_ft90_results"
        if unresolved == 0 and checkpoint_path is not None:
            status = "closed_loop_verified"
        elif unresolved == 0 and evaluation_path is not None:
            status = "waiting_for_training_update"
        snapshot_rows.append(
            {
                "snapshot_id": snapshot_id,
                "path": str(snapshot_path.resolve()),
                "fixture_results": fixture_rows,
                "evaluation": str(evaluation_path.resolve()) if evaluation_path else None,
                "training_update_checkpoint": str(checkpoint_path.resolve()) if checkpoint_path else None,
                "status": status,
            }
        )

    record = {
        "schema_version": 1,
        "record_type": "brazil_serie_a_result_reconciliation",
        "reconciliation_id": reconciliation_id,
        "competition_id": "brazil_serie_a",
        "created_at_utc": _utc_iso(recorded_at),
        "import": {
            "curated_matches_path": str(matches_path.resolve()),
            "curated_matches_sha256": _sha256_file(matches_path),
            "manifest_path": str(manifest_path.resolve()),
            "manifest_sha256": _sha256_file(manifest_path),
        },
        "snapshots": snapshot_rows,
        "summary": {
            "snapshot_count": len(snapshot_rows),
            "archived_ft90_result_count": result_count,
            "new_evaluation_count": evaluation_count,
            "verified_training_update_count": checkpoint_count,
            "waiting_snapshot_count": sum(
                row["status"] == "waiting_for_ft90_results" for row in snapshot_rows
            ),
        },
        "invariants": {
            "complete_espn_result_source_not_limited_to_sporttery_markets": True,
            "official_ft90_evidence_required": True,
            "frozen_prediction_snapshots_not_modified": True,
            "curated_training_data_is_a_new_immutable_version": True,
            "automatic_model_upgrade_allowed": False,
        },
    }
    write_json_new(output_path, record)
    print(output_path)
    return 0


def _run_brazil_serie_a_daily_cycle(args: argparse.Namespace) -> int:
    """Recover missed Brazilian Serie A result updates before freezing the next market-backed window."""
    daily_cycle = _require_enabled_daily_cycle(
        "brazil_serie_a", adapter_key="brazil_serie_a_espn_sporttery"
    )
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be greater than zero.")
    if args.retries < 0:
        raise ValueError("--retries cannot be negative.")
    started_at = datetime.now(timezone.utc)
    generated_run_id = f"brazil-{started_at.strftime('%Y%m%dT%H%M%SZ')}-daily"
    run_id = _validate_record_id(args.run_id or generated_run_id, "daily Brazilian Serie A run ID")
    run_output_path = Path(args.run_dir) / "brazil_serie_a" / f"{run_id}.json"
    if run_output_path.exists():
        raise FileExistsError(f"Refusing to overwrite daily Brazilian Serie A run manifest: {run_output_path}")

    curated_root = Path(args.curated_root)
    training_output = curated_root / f"matches_2023_to_{started_at.date().isoformat()}-{run_id}.csv"
    reconciliation_id = _derived_record_id(run_id, "espn-results", "reconcile")
    reconciliation_args = argparse.Namespace(
        years=args.years,
        raw_dir=args.raw_dir,
        capture_id=None,
        output=str(training_output),
        manifest=None,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        proxy_url=args.proxy_url,
        offline=False,
        archive_dir=args.archive_dir,
        lifecycle_dir=args.lifecycle_dir,
        close_dir=args.close_dir,
        reconciliation_id=reconciliation_id,
    )
    reconciliation_path = Path(args.close_dir) / "brazil_serie_a" / f"{reconciliation_id}.json"
    try:
        _reconcile_brazil_serie_a_results(reconciliation_args)
        reconciliation: dict[str, Any] = {
            "status": "completed",
            "path": str(reconciliation_path.resolve()),
            "training_candidate_path": str(training_output.resolve()),
        }
    except (ValueError, FileNotFoundError, OSError) as error:
        reconciliation = {"status": "failed", "detail": str(error)}

    prediction_capture: dict[str, Any]
    if reconciliation["status"] == "completed":
        snapshot_id = _derived_record_id(run_id, "sporttery", "snapshot")
        snapshot_args = argparse.Namespace(
            profile="brazil_serie_a",
            matches=str(training_output),
            source_output_dir=str(Path(args.fixture_source_root) / f"{run_id}-sporttery"),
            archive_dir=args.archive_dir,
            snapshot_id=snapshot_id,
            experiments_dir=args.experiments_dir,
            experiment_candidate="regime_balanced",
            horizon_hours=daily_cycle["horizon_hours"],
            fixture_provider="profile-default",
            sporttery_aliases=args.sporttery_aliases,
            source_url=args.source_url,
            proxy_url=args.proxy_url,
            timeout_seconds=args.timeout_seconds,
            max_goals=args.max_goals,
            time_decay_half_life_days=None,
            selection_min_train_matches=args.selection_min_train_matches,
        )
        try:
            _snapshot_upcoming(snapshot_args)
            prediction_capture = {
                "status": "completed",
                "snapshot_id": snapshot_id,
                "source_output_dir": str(Path(snapshot_args.source_output_dir).resolve()),
            }
        except (ValueError, FileNotFoundError, OSError) as error:
            no_eligible_fixture = "no verified fixtures" in str(error).casefold()
            prediction_capture = {
                "status": "no_eligible_fixtures" if no_eligible_fixture else "failed",
                "detail": str(error),
            }
    else:
        prediction_capture = {
            "status": "skipped_reconciliation_failed",
            "detail": "The next snapshot was not created because complete result reconciliation failed.",
        }

    lifecycle_output = Path(args.status_dir) / "brazil_serie_a" / f"{run_id}.json"
    try:
        _lifecycle_status(
            argparse.Namespace(
                profile="brazil_serie_a",
                archive_dir=args.archive_dir,
                lifecycle_dir=args.lifecycle_dir,
                monitor_dir=args.monitor_dir,
                output=str(lifecycle_output),
            )
        )
        lifecycle = {"status": "completed", "path": str(lifecycle_output.resolve())}
    except (ValueError, FileNotFoundError, OSError) as error:
        lifecycle = {"status": "failed", "detail": str(error)}

    try:
        _sync_catalog(
            argparse.Namespace(
                database=args.database,
                archive_dir=args.archive_dir,
                lifecycle_dir=args.lifecycle_dir,
                monitor_dir=args.monitor_dir,
                status_dir=args.status_dir,
            )
        )
        catalog = {"status": "completed", "database": str(Path(args.database).resolve())}
    except (ValueError, FileNotFoundError, OSError) as error:
        catalog = {"status": "failed", "detail": str(error)}

    failed = any(
        item["status"] == "failed" for item in (reconciliation, prediction_capture, lifecycle, catalog)
    )
    run_record = {
        "schema_version": 1,
        "record_type": "brazil_serie_a_daily_cycle_run",
        "run_id": run_id,
        "competition_id": "brazil_serie_a",
        "started_at_utc": _utc_iso(started_at),
        "daily_cycle": daily_cycle,
        "reconciliation": reconciliation,
        "prediction_capture": prediction_capture,
        "lifecycle_status": lifecycle,
        "catalog_sync": catalog,
        "invariants": {
            "complete_espn_result_source_not_limited_to_sporttery_markets": True,
            "future_predictions_only_use_sporttery_verified_markets": True,
            "competition_profile_isolation": True,
            "immutable_archives_only": True,
            "automatic_model_upgrade_allowed": False,
        },
        "overall_status": "failed" if failed else "completed",
    }
    write_json_new(run_output_path, run_record)
    print(run_output_path)
    return 1 if failed else 0


def _refresh_brazil_serie_a_result_data(args: argparse.Namespace) -> dict[str, Any]:
    """Use the dedicated importer so raw ESPN evidence and curated data stay independently auditable."""
    try:
        from scripts.import_brazil_serie_a_espn import import_brazil_serie_a_results
    except ImportError as error:
        raise ValueError("The bundled Brazilian Serie A ESPN importer is unavailable.") from error
    return import_brazil_serie_a_results(
        years=args.years,
        raw_dir=args.raw_dir,
        capture_id=args.capture_id,
        output=args.output,
        manifest=args.manifest,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        offline=args.offline,
        proxy_url=args.proxy_url,
    )


def _import_espn_league_results(args: argparse.Namespace) -> int:
    """Import one isolated European-league result version without enabling a model automatically."""
    try:
        from scripts.import_espn_league_results import import_espn_league_results
    except ImportError as error:
        raise ValueError("The bundled European league ESPN importer is unavailable.") from error
    raw_dir = Path(args.raw_dir) if args.raw_dir else Path("data/raw") / args.profile / "espn"
    result = import_espn_league_results(
        profile_id=args.profile,
        years=args.years,
        raw_dir=raw_dir,
        capture_id=args.capture_id,
        output=args.output,
        manifest=args.manifest,
        workers=args.workers,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        offline=args.offline,
        proxy_url=args.proxy_url,
    )
    print(result["output_path"])
    print(result["manifest_path"])
    return 0


def _read_brazil_serie_a_imported_results(
    *,
    matches_path: Path,
    manifest_path: Path,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, dict[str, str]]]:
    """Load only rows whose immutable ESPN summary evidence matches the import manifest."""
    manifest = _read_json_object(manifest_path, "Brazilian Serie A import manifest")
    if manifest.get("schema_version") != 1 or manifest.get("competition_id") != "brazil_serie_a":
        raise ValueError("Brazilian Serie A import manifest has an unsupported competition schema.")
    if manifest.get("result_scope") != "ft90":
        raise ValueError("Brazilian Serie A import manifest must be scoped to ft90.")
    output = _required_json_object(manifest.get("output"), "Brazilian Serie A import output")
    if output.get("sha256") != _sha256_file(matches_path):
        raise ValueError("Brazilian Serie A curated CSV SHA-256 does not match its import manifest.")

    sources = _required_json_object(manifest.get("sources"), "Brazilian Serie A import sources")
    raw_summaries = sources.get("event_summaries")
    if not isinstance(raw_summaries, list) or not raw_summaries:
        raise ValueError("Brazilian Serie A import manifest has no ESPN event summary evidence.")
    source_index: dict[str, dict[str, str]] = {}
    for raw_summary in raw_summaries:
        entry = _required_json_object(raw_summary, "Brazilian Serie A ESPN event summary")
        event_id = _required_json_text(entry.get("event_id"), "Brazilian Serie A ESPN event ID")
        raw_path = Path(_required_json_text(entry.get("path"), "Brazilian Serie A ESPN summary path"))
        raw_sha256 = _required_json_text(entry.get("sha256"), "Brazilian Serie A ESPN summary SHA-256")
        if event_id in source_index:
            raise ValueError(f"Brazilian Serie A import manifest duplicates ESPN event {event_id}.")
        if not raw_path.is_file() or _sha256_file(raw_path) != raw_sha256:
            raise ValueError(f"Brazilian Serie A ESPN summary evidence is unavailable or altered: {event_id}.")
        source_index[event_id] = {"path": str(raw_path.resolve()), "sha256": raw_sha256}

    matches = read_matches(matches_path)
    validate_matches_for_profile(matches, load_competition_profile("brazil_serie_a"))
    with matches_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(matches):
        raise ValueError("Brazilian Serie A curated CSV cannot be aligned to its imported source rows.")

    result_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for match, row in zip(matches, rows, strict=True):
        event_id = _required_json_text(row.get("source_event_id"), "Brazilian Serie A source event ID")
        source_url = _required_json_text(row.get("source_url"), "Brazilian Serie A source URL")
        source_sha256 = _required_json_text(
            row.get("source_payload_sha256"), "Brazilian Serie A source payload SHA-256"
        )
        source = source_index.get(event_id)
        if source is None or source["sha256"] != source_sha256:
            raise ValueError(f"Brazilian Serie A source row is not backed by its ESPN summary: {event_id}.")
        identity = _match_result_identity(match)
        if identity in result_index:
            raise ValueError(f"Brazilian Serie A curated CSV has duplicate fixture identity: {identity}.")
        result_index[identity] = {
            "ht_a": match.ht_a,
            "ht_b": match.ht_b,
            "ft_a": match.ft_a,
            "ft_b": match.ft_b,
            "source_event_id": event_id,
            "source_url": source_url,
            "source_payload_sha256": source_sha256,
        }
    return result_index, source_index


def _fixture_result_identity(fixture: dict[str, Any]) -> tuple[str, str, str]:
    team_a_id = _required_json_text(fixture.get("team_a_id"), "Brazilian Serie A fixture team_a_id")
    team_b_id = _required_json_text(fixture.get("team_b_id"), "Brazilian Serie A fixture team_b_id")
    kickoff_utc = _utc_iso(
        _parse_aware_utc(
            _required_json_text(fixture.get("kickoff_utc"), "Brazilian Serie A fixture kickoff"),
            "Brazilian Serie A fixture kickoff",
        )
    )
    return team_a_id, team_b_id, kickoff_utc


def _match_result_identity(match: TeamMatchRecord) -> tuple[str, str, str]:
    return (
        match.team_a_id,
        match.team_b_id,
        _utc_iso(_as_utc(match.kickoff_utc, "Brazilian Serie A imported result kickoff")),
    )


def _archive_imported_brazil_serie_a_result(
    *,
    archive_dir: Path,
    snapshot_path: Path,
    snapshot_id: str,
    snapshot_sha256: str,
    fixture_key: str,
    fixture: dict[str, Any],
    recorded_at: datetime,
    imported: dict[str, Any],
    source: dict[str, str],
    curated_matches_path: Path,
    import_manifest_path: Path,
) -> Path:
    result_values = (imported["ht_a"], imported["ht_b"], imported["ft_a"], imported["ft_b"])
    if any(not isinstance(value, int) for value in result_values):
        raise ValueError("Brazilian Serie A imported result contains non-integer goals.")
    _validate_ft90_result(*result_values)
    output_path = archive_dir / "brazil_serie_a" / "results" / f"{snapshot_id}__{fixture_key}.json"
    record = {
        "schema_version": 1,
        "record_type": "ft90_result_archive",
        "snapshot_id": snapshot_id,
        "snapshot_sha256": snapshot_sha256,
        "competition_id": "brazil_serie_a",
        "fixture_key": fixture_key,
        "fixture": fixture,
        "result_scope": "ft90",
        "recorded_at_utc": _utc_iso(recorded_at),
        "result": dict(zip(("ht_a", "ht_b", "ft_a", "ft_b"), result_values, strict=True)),
        "official_source": {
            "provider": "ESPN public JSON",
            "source_event_id": imported["source_event_id"],
            "source_url": imported["source_url"],
            "raw_payload_path": source["path"],
            "raw_payload_sha256": source["sha256"],
        },
        "curated_training_candidate": {
            "path": str(curated_matches_path.resolve()),
            "sha256": _sha256_file(curated_matches_path),
            "import_manifest_path": str(import_manifest_path.resolve()),
            "import_manifest_sha256": _sha256_file(import_manifest_path),
        },
        "invariants": {
            "imported_result_identity_matches_frozen_fixture": True,
            "source_payload_hash_matches_import_manifest": True,
            "frozen_snapshot_not_modified": True,
        },
    }
    write_json_new(output_path, record)
    return output_path


def _find_snapshot_evaluation(
    *, archive_dir: Path, competition_id: str, snapshot_id: str
) -> Path | None:
    matches: list[Path] = []
    root = archive_dir / competition_id / "evaluations"
    for path in sorted(root.glob("*.json")) if root.is_dir() else []:
        record = _read_json_object(path, "prediction archive evaluation")
        if record.get("record_type") != "prediction_archive_evaluation":
            continue
        snapshot = record.get("snapshot")
        if isinstance(snapshot, dict) and snapshot.get("snapshot_id") == snapshot_id:
            matches.append(path)
    if len(matches) > 1:
        raise ValueError(f"Brazilian Serie A snapshot {snapshot_id} has duplicate evaluation reports.")
    return matches[0] if matches else None


def _find_snapshot_training_checkpoint(
    *, lifecycle_dir: Path, competition_id: str, snapshot_id: str
) -> Path | None:
    matches: list[Path] = []
    root = lifecycle_dir / competition_id
    for path in sorted(root.glob("*.json")) if root.is_dir() else []:
        record = _read_json_object(path, "prediction lifecycle checkpoint")
        if record.get("record_type") != "prediction_lifecycle_checkpoint":
            continue
        evaluation = record.get("evaluation")
        if isinstance(evaluation, dict) and evaluation.get("snapshot_id") == snapshot_id:
            matches.append(path)
    if len(matches) > 1:
        raise ValueError(f"Brazilian Serie A snapshot {snapshot_id} has duplicate training checkpoints.")
    return matches[0] if matches else None


def _derived_record_id(snapshot_id: str, reconciliation_id: str, suffix: str) -> str:
    candidate = f"{snapshot_id}-{reconciliation_id}-{suffix}"
    if len(candidate) <= 128:
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:20]
    return _validate_record_id(f"{snapshot_id[:90]}-{digest}", "derived record ID")


def _run_k1_daily_cycle(args: argparse.Namespace) -> int:
    """Run the repeatable daily K1 loop without mutating frozen prediction records."""
    daily_cycle = _require_enabled_daily_cycle(
        "k_league_1", adapter_key="k_league_1_official_sporttery"
    )
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be greater than zero.")
    if args.result_ready_delay_minutes < 0:
        raise ValueError("--result-ready-delay-minutes must be zero or greater.")

    started_at = datetime.now(timezone.utc)
    generated_run_id = f"k1-{started_at.strftime('%Y%m%dT%H%M%SZ')}-daily"
    run_id = _validate_record_id(args.run_id or generated_run_id, "daily run ID")
    run_output_path = Path(args.run_dir) / "k_league_1" / f"{run_id}.json"
    if run_output_path.exists():
        raise FileExistsError(f"Refusing to overwrite daily K1 run manifest: {run_output_path}")

    cycle_dir = Path(args.cycle_dir)
    close_dir = Path(args.close_dir)
    due_before = started_at - timedelta(minutes=args.result_ready_delay_minutes)
    completed_cycle_hashes = _completed_k1_cycle_hashes(close_dir)
    closures: list[dict[str, Any]] = []
    for cycle_path in _due_k1_cycle_manifests(cycle_dir, due_before=due_before):
        cycle_sha256 = _sha256_file(cycle_path)
        if cycle_sha256 in completed_cycle_hashes:
            closures.append(
                {
                    "cycle_manifest": str(cycle_path.resolve()),
                    "cycle_sha256": cycle_sha256,
                    "status": "already_completed",
                }
            )
            continue
        try:
            cycle = _read_json_object(cycle_path, "daily K1 cycle manifest")
            cycle_id = _validate_record_id(cycle.get("cycle_id"), "daily K1 cycle ID")
            close_id = _validate_record_id(f"{run_id}-{cycle_id}", "daily close ID")
            _close_k1_cycle(
                argparse.Namespace(
                    cycle_manifest=str(cycle_path),
                    close_dir=str(close_dir),
                    close_id=close_id,
                    timeout_seconds=args.timeout_seconds,
                    proxy_url=args.proxy_url,
                )
            )
            closures.append(
                {
                    "cycle_manifest": str(cycle_path.resolve()),
                    "cycle_sha256": cycle_sha256,
                    "close_id": close_id,
                    "status": "completed",
                }
            )
        except (ValueError, FileNotFoundError, OSError) as error:
            closures.append(
                {
                    "cycle_manifest": str(cycle_path.resolve()),
                    "cycle_sha256": cycle_sha256,
                    "status": "failed",
                    "detail": str(error),
                }
            )

    capture_id = _validate_record_id(f"{run_id}-capture", "daily capture ID")
    capture_args = argparse.Namespace(
        matches=args.matches,
        source_output_dir=str(Path(args.fixture_source_root) / capture_id),
        market_output_dir=str(Path(args.market_root) / capture_id),
        sporttery_aliases=args.sporttery_aliases,
        archive_dir=args.archive_dir,
        snapshot_id=_validate_record_id(f"{run_id}-snapshot", "daily snapshot ID"),
        cycle_dir=args.cycle_dir,
        cycle_id=capture_id,
        horizon_hours=daily_cycle["horizon_hours"],
        source_url=args.source_url,
        proxy_url=args.proxy_url,
        timeout_seconds=args.timeout_seconds,
        max_goals=args.max_goals,
        time_decay_half_life_days=None,
        selection_min_train_matches=args.selection_min_train_matches,
        experiments_dir=getattr(args, "experiments_dir", None),
        experiment_candidate=getattr(args, "experiment_candidate", "regime_balanced"),
    )
    try:
        _capture_k1_72h_cycle(capture_args)
        capture: dict[str, Any] = {
            "status": "completed",
            "cycle_id": capture_id,
            "snapshot_id": capture_args.snapshot_id,
            "cycle_manifest": str((cycle_dir / "k_league_1" / f"{capture_id}.json").resolve()),
        }
    except (ValueError, FileNotFoundError, OSError) as error:
        no_eligible_fixture = "no verified K League 1 fixtures" in str(error)
        capture = {
            "status": "no_eligible_fixtures" if no_eligible_fixture else "failed",
            "detail": str(error),
        }

    lifecycle_output = Path(args.status_dir) / "k_league_1" / f"{run_id}.json"
    lifecycle: dict[str, Any]
    try:
        _lifecycle_status(
            argparse.Namespace(
                profile="k_league_1",
                archive_dir=args.archive_dir,
                lifecycle_dir=args.lifecycle_dir,
                monitor_dir=args.monitor_dir,
                output=str(lifecycle_output),
            )
        )
        lifecycle = {"status": "completed", "path": str(lifecycle_output.resolve())}
    except (ValueError, FileNotFoundError, OSError) as error:
        lifecycle = {"status": "failed", "detail": str(error)}

    catalog: dict[str, Any]
    try:
        _sync_catalog(
            argparse.Namespace(
                database=args.database,
                archive_dir=args.archive_dir,
                lifecycle_dir=args.lifecycle_dir,
                monitor_dir=args.monitor_dir,
                status_dir=args.status_dir,
            )
        )
        catalog = {"status": "completed", "database": str(Path(args.database).resolve())}
    except (ValueError, FileNotFoundError, OSError) as error:
        catalog = {"status": "failed", "detail": str(error)}

    failed = (
        capture["status"] == "failed"
        or lifecycle["status"] == "failed"
        or catalog["status"] == "failed"
        or any(item["status"] == "failed" for item in closures)
    )
    run_record = {
        "schema_version": 1,
        "record_type": "k_league_1_daily_cycle_run",
        "run_id": run_id,
        "competition_id": "k_league_1",
        "started_at_utc": _utc_iso(started_at),
        "daily_cycle": daily_cycle,
        "result_polling": {
            "result_ready_delay_minutes": args.result_ready_delay_minutes,
            "due_before_utc": _utc_iso(due_before),
            "closures": closures,
        },
        "capture": capture,
        "lifecycle_status": lifecycle,
        "catalog_sync": catalog,
        "invariants": {
            "competition_profile_isolation": True,
            "official_ft90_only": True,
            "immutable_archives_only": True,
            "training_dataset_not_modified": True,
            "automatic_model_upgrade_allowed": False,
        },
        "overall_status": "failed" if failed else "completed",
    }
    write_json_new(run_output_path, run_record)
    print(run_output_path)
    return 1 if failed else 0


def _due_k1_cycle_manifests(cycle_dir: Path, *, due_before: datetime) -> list[Path]:
    """Return K1 cycle manifests with at least one fixture past the safe result-polling time."""
    root = cycle_dir / "k_league_1"
    if not root.is_dir():
        return []
    eligible: list[Path] = []
    for cycle_path in sorted(root.glob("*.json")):
        cycle = _read_json_object(cycle_path, "daily K1 cycle manifest")
        if cycle.get("schema_version") != 1 or cycle.get("record_type") != "k_league_1_capture_cycle":
            continue
        formal_snapshot = _required_json_object(cycle.get("formal_snapshot"), "daily cycle formal_snapshot")
        snapshot_path = Path(_required_json_text(formal_snapshot.get("path"), "daily cycle formal snapshot path"))
        snapshot = _read_json_object(snapshot_path, "daily K1 formal snapshot")
        predictions = snapshot.get("predictions")
        if not isinstance(predictions, list) or not predictions:
            raise ValueError(f"Daily K1 cycle snapshot has no predictions: {snapshot_path}")
        for item in predictions:
            if not isinstance(item, dict) or not isinstance(item.get("fixture"), dict):
                raise ValueError(f"Daily K1 cycle snapshot has an invalid prediction: {snapshot_path}")
            kickoff_utc = _parse_aware_utc(str(item["fixture"].get("kickoff_utc", "")), "daily cycle kickoff")
            if kickoff_utc <= due_before:
                eligible.append(cycle_path)
                break
    return eligible


def _completed_k1_cycle_hashes(close_dir: Path) -> set[str]:
    """Avoid re-closing a fully evaluated immutable cycle on every daily run."""
    root = close_dir / "k_league_1"
    if not root.is_dir():
        return set()
    completed: set[str] = set()
    for close_path in root.glob("*.json"):
        close = _read_json_object(close_path, "daily K1 close record")
        if close.get("schema_version") != 1 or close.get("record_type") != "k_league_1_cycle_close":
            continue
        cycle = close.get("cycle")
        evaluation = close.get("evaluation")
        if not isinstance(cycle, dict) or not isinstance(evaluation, dict):
            continue
        cycle_sha256 = cycle.get("sha256")
        if isinstance(cycle_sha256, str) and evaluation.get("status") == "completed":
            completed.add(cycle_sha256)
    return completed


def _cycle_source_event_index(cycle: dict[str, Any]) -> dict[str, str]:
    entries = cycle.get("fixture_sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Cycle is missing fixture_sources.")
    index: dict[str, str] = {}
    for entry in entries:
        item = _required_json_object(entry, "cycle fixture source")
        fixture_key = _validate_record_id(item.get("fixture_key"), "cycle fixture source key")
        source_event_id = _required_json_text(item.get("source_event_id"), "cycle source_event_id")
        if fixture_key in index:
            raise ValueError(f"Cycle contains a duplicate fixture source key: {fixture_key}.")
        index[fixture_key] = source_event_id
    return index


def _fetch_kleague_ft90_result(
    source_event_id: str,
    *,
    timeout_seconds: float,
    proxy_url: str | None,
) -> dict[str, Any] | None:
    match = re.fullmatch(r"kleague:(\d{4}):1:(\d+):(\d+)", source_event_id)
    if match is None:
        raise ValueError(f"Unsupported official K League source event ID: {source_event_id!r}.")
    year, game_id, meet_sequence = match.groups()
    encoded = urlencode({"year": year, "meetSeq": meet_sequence, "gameId": game_id}).encode("utf-8")
    request = Request(
        KLEAGUE_MATCH_INFO_API_URL,
        data=encoded,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "User-Agent": "wc90-kleague-cycle/1.0",
        },
        method="POST",
    )
    try:
        if proxy_url:
            opener = build_opener(ProxyHandler({"http": proxy_url, "https": proxy_url}))
            with opener.open(request, timeout=timeout_seconds) as response:
                raw_payload = response.read()
        else:
            with urlopen(request, timeout=timeout_seconds) as response:  # nosec B310: fixed official API.
                raw_payload = response.read()
        payload = json.loads(raw_payload.decode("utf-8"))
    except (URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to retrieve official K League result {source_event_id}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Official K League result {source_event_id} is not a JSON object.")
    try:
        ht_a, ht_b, ft_a, ft_b = parse_match_info(payload)
    except KLeagueImportError as error:
        if "not recorded as finished" in str(error):
            return None
        raise ValueError(f"Official K League result {source_event_id} failed validation: {error}") from error
    return {
        "ht_a": ht_a,
        "ht_b": ht_b,
        "ft_a": ft_a,
        "ft_b": ft_b,
        "source_event_id": source_event_id,
        "source_url": KLEAGUE_MATCH_INFO_API_URL,
        "raw_payload": raw_payload,
        "raw_payload_sha256": hashlib.sha256(raw_payload).hexdigest(),
    }


def _archive_official_kleague_result(
    *,
    snapshot_path: Path,
    snapshot: dict[str, Any],
    archive_dir: Path,
    fixture_key: str,
    fixture: dict[str, Any],
    recorded_at_utc: datetime,
    official: dict[str, Any],
    raw_path: Path,
) -> Path:
    snapshot_id = _validate_record_id(snapshot.get("snapshot_id"), "snapshot ID")
    snapshot_sha256 = _sha256_file(snapshot_path)
    kickoff_utc = _parse_aware_utc(str(fixture.get("kickoff_utc", "")), "snapshot fixture kickoff")
    if recorded_at_utc < kickoff_utc:
        raise ValueError("Official K League result cannot be archived before kickoff.")
    result_values = tuple(
        _snapshot_nonnegative_int(official.get(key), f"official result {key}")
        for key in ("ht_a", "ht_b", "ft_a", "ft_b")
    )
    _validate_ft90_result(*result_values)
    result_record = {
        "schema_version": 1,
        "record_type": "ft90_result_archive",
        "snapshot_id": snapshot_id,
        "snapshot_sha256": snapshot_sha256,
        "competition_id": "k_league_1",
        "fixture_key": fixture_key,
        "fixture": fixture,
        "result_scope": "ft90",
        "recorded_at_utc": _utc_iso(recorded_at_utc),
        "result": dict(zip(("ht_a", "ht_b", "ft_a", "ft_b"), result_values, strict=True)),
        "official_source": {
            "source_event_id": _required_json_text(official.get("source_event_id"), "official source_event_id"),
            "source_url": _required_json_text(official.get("source_url"), "official source_url"),
            "raw_payload_path": str(raw_path.resolve()),
            "raw_payload_sha256": _required_json_text(official.get("raw_payload_sha256"), "official raw SHA-256"),
        },
    }
    output_path = archive_dir / "k_league_1" / "results" / f"{snapshot_id}__{fixture_key}.json"
    write_json_new(output_path, result_record)
    return output_path


def _write_k1_total_goal_cycle_report(
    *,
    cycle: dict[str, Any],
    archive_dir: Path,
    close_dir: Path,
    close_id: str,
) -> tuple[Path, str]:
    """Write a 3+/4+ evidence report even while the independent sample is still incomplete."""
    market_batch = _required_json_object(cycle.get("market_batch"), "cycle market_batch")
    batches_root = Path(_required_json_text(market_batch.get("batches_root"), "cycle market batches_root"))
    batch_paths = (
        [
            path
            for path in sorted(batches_root.glob("*/manifest.json"))
            if _read_json_object(path, "Sporttery batch manifest").get("record_type")
            == "sporttery_upcoming_history_batch_capture"
        ]
        if batches_root.is_dir()
        else []
    )
    evaluation_dir = archive_dir / "k_league_1" / "evaluations"
    evaluation_paths = sorted(evaluation_dir.glob("*.json")) if evaluation_dir.is_dir() else []
    output_path = close_dir / "k_league_1" / f"{close_id}-total-goals.json"
    if not batch_paths or not evaluation_paths:
        report = _k1_total_goal_cycle_status_report(
            cycle=cycle,
            batch_paths=batch_paths,
            evaluation_paths=evaluation_paths,
            status="waiting_for_verified_market_and_result_pairs",
            detail="No complete immutable Sporttery market batch and FT90 evaluation pair is available yet.",
        )
        write_json_new(output_path, report)
        return output_path, "waiting_for_verified_market_and_result_pairs"
    try:
        report = evaluate_sporttery_total_goal_candidates(
            batch_paths,
            evaluation_paths,
            competition_id="k_league_1",
            minimum_fixtures=150,
        )
    except MarketMovementValidationError as error:
        report = _k1_total_goal_cycle_status_report(
            cycle=cycle,
            batch_paths=batch_paths,
            evaluation_paths=evaluation_paths,
            status="blocked_invalid_market_evidence",
            detail=str(error),
        )
        write_json_new(output_path, report)
        return output_path, "blocked_invalid_market_evidence"
    write_json_new(output_path, report)
    return output_path, "completed"


def _k1_total_goal_cycle_status_report(
    *,
    cycle: dict[str, Any],
    batch_paths: list[Path],
    evaluation_paths: list[Path],
    status: str,
    detail: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "record_type": "k_league_1_total_goal_cycle_status",
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "competition_id": "k_league_1",
        "status": status,
        "detail": detail,
        "coverage": {
            "market_batch_count": len(batch_paths),
            "evaluation_report_count": len(evaluation_paths),
            "minimum_independent_fixtures": 150,
        },
        "cycle": {
            "cycle_id": _validate_record_id(cycle.get("cycle_id"), "cycle ID"),
            "formal_snapshot_id": _required_json_text(
                _required_json_object(cycle.get("formal_snapshot"), "cycle formal_snapshot").get("snapshot_id"),
                "cycle formal snapshot ID",
            ),
        },
        "next_action": "continue_daily_capture_and_close_cycles",
        "invariants": {
            "pre_kickoff_market_history_only": True,
            "official_ft90_results_only": True,
            "automatic_model_upgrade_allowed": False,
        },
    }


def _write_bytes_new(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)


def _select_snapshot_model_strategy(
    profile_id: str,
    training_matches: list[TeamMatchRecord],
    args: argparse.Namespace,
) -> tuple[type[DixonColesModel] | type[VenueSplitPoissonModel], ModelConfig, dict[str, Any]]:
    if profile_id in UNACCEPTED_TOP_FIVE_PROFILES:
        raise ValueError(
            f"{profile_id} has not passed the independent forward-backtest acceptance gate; "
            "snapshot-predict is unavailable until an accepted profile-specific model is recorded."
        )

    if profile_id in ACCEPTED_DIXON_COLES_PROFILES:
        if args.time_decay_half_life_days is not None:
            raise ValueError(
                f"{profile_id} only accepts its validated fixed Dixon-Coles configuration; "
                "--time-decay-half-life-days is not available for formal snapshots."
            )
        config = ModelConfig(max_goals=args.max_goals)
        return DixonColesModel, config, {
            "model_type": "dixon_coles",
            "model_class": "DixonColesModel",
            "selection_method": "independent_forward_backtest_acceptance",
            "eligibility": "profile-specific Dixon-Coles baseline passed the independent forward-backtest gate",
            "selection": None,
        }

    if profile_id not in ACCEPTED_VENUE_SPLIT_PROFILES:
        config = ModelConfig(
            max_goals=args.max_goals,
            time_decay_half_life_days=args.time_decay_half_life_days,
        )
        return DixonColesModel, config, {
            "model_type": "dixon_coles",
            "model_class": "DixonColesModel",
            "selection_method": "fixed_command_configuration",
            "selection": None,
        }

    if args.time_decay_half_life_days is not None:
        raise ValueError(
            f"{profile_id} snapshot configuration is selected internally; "
            "do not pass --time-decay-half-life-days."
        )
    selected_label, config, selection = select_venue_split_snapshot_config(
        training_matches,
        min_train_matches=args.selection_min_train_matches,
        max_goals=args.max_goals,
    )
    return VenueSplitPoissonModel, config, {
        "model_type": "venue_split_poisson",
        "model_class": "VenueSplitPoissonModel",
        "selection_method": "rolling_time_forward_scoreline_nll",
        "eligibility": "profile-specific venue-split candidate passed independent forward backtests",
        "selection": {
            **selection,
            "selected_candidate": selected_label,
        },
    }


def _replay_validate(args: argparse.Namespace) -> int:
    profile = load_competition_profile(args.profile)
    start_date = _parse_iso_date(args.start_date, "--start-date")
    end_date = _parse_iso_date(args.end_date, "--end-date")
    if end_date < start_date:
        raise ValueError("--end-date must not be earlier than --start-date.")
    replay_id = _validate_record_id(args.replay_id, "replay ID")
    matches = read_matches(args.matches)
    validate_matches_for_profile(matches, profile)
    targets = [match for match in matches if start_date <= match.date <= end_date]
    if not targets:
        raise ValueError("No historical matches fall within the requested replay date range.")

    kickoff_groups: dict[datetime, list[TeamMatchRecord]] = {}
    for match in targets:
        kickoff_utc = _as_utc(match.kickoff_utc, "historical kickoff")
        kickoff_groups.setdefault(kickoff_utc, []).append(match)

    metric_rows: list[dict[str, float]] = []
    group_records: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for as_of_utc, actual_matches in sorted(kickoff_groups.items()):
        training_matches = [
            match
            for match in matches
            if _as_utc(match.kickoff_utc, "historical kickoff") < as_of_utc
        ]
        if not training_matches:
            raise ValueError(f"No historical matches are available before replay cutoff {as_of_utc}.")
        model_class, config, model_strategy = _select_snapshot_model_strategy(
            profile.profile_id,
            training_matches,
            args,
        )
        model = model_class(config).fit(
            training_matches,
            reference_date=as_of_utc.date() if config.time_decay_half_life_days is not None else None,
        )
        group_records.append(
            {
                "as_of_utc": _utc_iso(as_of_utc),
                "target_match_count": len(actual_matches),
                "training": {
                    "match_count": len(training_matches),
                    "max_kickoff_utc": _utc_iso(
                        max(
                            _as_utc(match.kickoff_utc, "historical kickoff")
                            for match in training_matches
                        )
                    ),
                    "records_sha256": _sha256_records(training_matches),
                },
                "model_strategy": model_strategy,
                "model_config": _json_safe(asdict(config)),
            }
        )
        for actual in sorted(actual_matches, key=_historical_match_sort_key):
            fixture = _fixture_from_historical_match(actual)
            prediction = model.predict(fixture)
            prediction_payload = _archived_prediction_payload(prediction)
            metrics = _prediction_metric_row(prediction, actual)
            metric_rows.append(metrics)
            result_probs = prediction.ft90_result_probs.as_dict()
            predictions.append(
                {
                    "fixture_key": _fixture_key(fixture),
                    "as_of_utc": _utc_iso(as_of_utc),
                    "fixture": _json_safe(asdict(fixture)),
                    "prediction": prediction_payload,
                    "actual": {
                        "result_scope": actual.result_scope,
                        "ht_a": actual.ht_a,
                        "ht_b": actual.ht_b,
                        "ft_a": actual.ft_a,
                        "ft_b": actual.ft_b,
                        "result": actual_result(actual),
                    },
                    "predicted_result": max(result_probs, key=result_probs.get),
                    "metrics": metrics,
                }
            )

    report = {
        "schema_version": 1,
        "record_type": "historical_replay_validation",
        "replay_id": replay_id,
        "competition_id": profile.profile_id,
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "source": {
            "path": str(Path(args.matches).resolve()),
            "sha256": _sha256_file(Path(args.matches)),
            "match_count": len(matches),
        },
        "replay_window": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "target_match_count": len(targets),
            "kickoff_group_count": len(kickoff_groups),
        },
        "kickoff_groups": group_records,
        "metrics": aggregate_metrics(metric_rows),
        "outcome_summary": _replay_outcome_summary(predictions),
        "predictions": predictions,
    }
    output_path = Path(args.archive_dir) / profile.profile_id / "replays" / f"{replay_id}.json"
    write_json_new(output_path, report)
    print(output_path)
    return 0


def _fixture_from_historical_match(match: TeamMatchRecord) -> MatchInput:
    return MatchInput(
        date=match.date,
        team_a=match.team_a,
        team_b=match.team_b,
        neutral=match.neutral,
        stage=match.stage,
        team_a_elo=match.team_a_elo,
        team_b_elo=match.team_b_elo,
        elo_snapshot_date=match.elo_snapshot_date,
        team_a_fifa_points=match.team_a_fifa_points,
        team_b_fifa_points=match.team_b_fifa_points,
        team_a_xg_form=match.team_a_xg,
        team_b_xg_form=match.team_b_xg,
        odds_a=match.odds_a,
        odds_draw=match.odds_draw,
        odds_b=match.odds_b,
        odds_captured_at=match.odds_captured_at,
        odds_provider=match.odds_provider,
        odds_source_url=match.odds_source_url,
        odds_raw_payload_sha256=match.odds_raw_payload_sha256,
        competition_id=match.competition_id,
        season=match.season,
        team_a_id=match.team_a_id,
        team_b_id=match.team_b_id,
        kickoff_utc=match.kickoff_utc,
    )


def _training_record_from_snapshot_payload(payload: object, *, index: int) -> TeamMatchRecord:
    if not isinstance(payload, dict):
        raise ValueError(f"Baseline training record {index} must be an object.")
    label = f"baseline training record {index}"
    return TeamMatchRecord(
        date=_parse_iso_date(_snapshot_required_text(payload.get("date"), f"{label} date"), f"{label} date"),
        team_a=_snapshot_required_text(payload.get("team_a"), f"{label} team_a"),
        team_b=_snapshot_required_text(payload.get("team_b"), f"{label} team_b"),
        neutral=_snapshot_required_bool(payload.get("neutral"), f"{label} neutral"),
        stage=_snapshot_required_text(payload.get("stage"), f"{label} stage"),
        ft_a=_snapshot_nonnegative_int(payload.get("ft_a"), f"{label} ft_a"),
        ft_b=_snapshot_nonnegative_int(payload.get("ft_b"), f"{label} ft_b"),
        ht_a=_snapshot_nonnegative_int(payload.get("ht_a"), f"{label} ht_a"),
        ht_b=_snapshot_nonnegative_int(payload.get("ht_b"), f"{label} ht_b"),
        team_a_elo=_snapshot_optional_number(payload.get("team_a_elo"), f"{label} team_a_elo"),
        team_b_elo=_snapshot_optional_number(payload.get("team_b_elo"), f"{label} team_b_elo"),
        elo_snapshot_date=_snapshot_optional_date(payload.get("elo_snapshot_date"), f"{label} elo_snapshot_date"),
        team_a_domain_elo=_snapshot_optional_number(payload.get("team_a_domain_elo"), f"{label} team_a_domain_elo"),
        team_b_domain_elo=_snapshot_optional_number(payload.get("team_b_domain_elo"), f"{label} team_b_domain_elo"),
        domain_elo_as_of_utc=_snapshot_optional_datetime(payload.get("domain_elo_as_of_utc"), f"{label} domain_elo_as_of_utc"),
        team_a_fifa_points=_snapshot_optional_number(payload.get("team_a_fifa_points"), f"{label} team_a_fifa_points"),
        team_b_fifa_points=_snapshot_optional_number(payload.get("team_b_fifa_points"), f"{label} team_b_fifa_points"),
        team_a_xg=_snapshot_optional_number(payload.get("team_a_xg"), f"{label} team_a_xg"),
        team_b_xg=_snapshot_optional_number(payload.get("team_b_xg"), f"{label} team_b_xg"),
        competition_id=_snapshot_required_text(payload.get("competition_id"), f"{label} competition_id"),
        season=_snapshot_required_text(payload.get("season"), f"{label} season"),
        team_a_id=_snapshot_required_text(payload.get("team_a_id"), f"{label} team_a_id"),
        team_b_id=_snapshot_required_text(payload.get("team_b_id"), f"{label} team_b_id"),
        kickoff_utc=_snapshot_required_datetime(payload.get("kickoff_utc"), f"{label} kickoff_utc"),
        result_scope=_snapshot_required_text(payload.get("result_scope"), f"{label} result_scope"),
        odds_a=_snapshot_optional_number(payload.get("odds_a"), f"{label} odds_a"),
        odds_draw=_snapshot_optional_number(payload.get("odds_draw"), f"{label} odds_draw"),
        odds_b=_snapshot_optional_number(payload.get("odds_b"), f"{label} odds_b"),
        odds_captured_at=_snapshot_optional_datetime(payload.get("odds_captured_at"), f"{label} odds_captured_at"),
        odds_provider=_snapshot_optional_text(payload.get("odds_provider"), f"{label} odds_provider"),
        odds_source_url=_snapshot_optional_text(payload.get("odds_source_url"), f"{label} odds_source_url"),
        odds_raw_payload_sha256=_snapshot_optional_text(payload.get("odds_raw_payload_sha256"), f"{label} odds_raw_payload_sha256"),
    )


def _fixture_from_snapshot_payload(payload: dict[str, Any], *, index: int) -> MatchInput:
    label = f"baseline fixture {index}"
    return MatchInput(
        date=_parse_iso_date(_snapshot_required_text(payload.get("date"), f"{label} date"), f"{label} date"),
        team_a=_snapshot_required_text(payload.get("team_a"), f"{label} team_a"),
        team_b=_snapshot_required_text(payload.get("team_b"), f"{label} team_b"),
        neutral=_snapshot_required_bool(payload.get("neutral"), f"{label} neutral"),
        venue=_snapshot_optional_text(payload.get("venue"), f"{label} venue"),
        stage=_snapshot_required_text(payload.get("stage"), f"{label} stage"),
        team_a_rest_days=_snapshot_optional_number(payload.get("team_a_rest_days"), f"{label} team_a_rest_days"),
        team_b_rest_days=_snapshot_optional_number(payload.get("team_b_rest_days"), f"{label} team_b_rest_days"),
        team_a_elo=_snapshot_optional_number(payload.get("team_a_elo"), f"{label} team_a_elo"),
        team_b_elo=_snapshot_optional_number(payload.get("team_b_elo"), f"{label} team_b_elo"),
        elo_snapshot_date=_snapshot_optional_date(payload.get("elo_snapshot_date"), f"{label} elo_snapshot_date"),
        team_a_domain_elo=_snapshot_optional_number(payload.get("team_a_domain_elo"), f"{label} team_a_domain_elo"),
        team_b_domain_elo=_snapshot_optional_number(payload.get("team_b_domain_elo"), f"{label} team_b_domain_elo"),
        domain_elo_as_of_utc=_snapshot_optional_datetime(payload.get("domain_elo_as_of_utc"), f"{label} domain_elo_as_of_utc"),
        team_a_fifa_points=_snapshot_optional_number(payload.get("team_a_fifa_points"), f"{label} team_a_fifa_points"),
        team_b_fifa_points=_snapshot_optional_number(payload.get("team_b_fifa_points"), f"{label} team_b_fifa_points"),
        team_a_recent_form=_snapshot_optional_number(payload.get("team_a_recent_form"), f"{label} team_a_recent_form"),
        team_b_recent_form=_snapshot_optional_number(payload.get("team_b_recent_form"), f"{label} team_b_recent_form"),
        team_a_xg_form=_snapshot_optional_number(payload.get("team_a_xg_form"), f"{label} team_a_xg_form"),
        team_b_xg_form=_snapshot_optional_number(payload.get("team_b_xg_form"), f"{label} team_b_xg_form"),
        odds_a=_snapshot_optional_number(payload.get("odds_a"), f"{label} odds_a"),
        odds_draw=_snapshot_optional_number(payload.get("odds_draw"), f"{label} odds_draw"),
        odds_b=_snapshot_optional_number(payload.get("odds_b"), f"{label} odds_b"),
        odds_captured_at=_snapshot_optional_datetime(payload.get("odds_captured_at"), f"{label} odds_captured_at"),
        odds_provider=_snapshot_optional_text(payload.get("odds_provider"), f"{label} odds_provider"),
        odds_source_url=_snapshot_optional_text(payload.get("odds_source_url"), f"{label} odds_source_url"),
        odds_raw_payload_sha256=_snapshot_optional_text(payload.get("odds_raw_payload_sha256"), f"{label} odds_raw_payload_sha256"),
        competition_id=_snapshot_required_text(payload.get("competition_id"), f"{label} competition_id"),
        season=_snapshot_required_text(payload.get("season"), f"{label} season"),
        team_a_id=_snapshot_required_text(payload.get("team_a_id"), f"{label} team_a_id"),
        team_b_id=_snapshot_required_text(payload.get("team_b_id"), f"{label} team_b_id"),
        kickoff_utc=_snapshot_required_datetime(payload.get("kickoff_utc"), f"{label} kickoff_utc"),
    )


def _snapshot_required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text.")
    return value.strip()


def _snapshot_optional_text(value: object, label: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be text or null.")
    return value.strip()


def _snapshot_required_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be boolean.")
    return value


def _snapshot_nonnegative_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer.")
    return value


def _snapshot_optional_number(value: object, label: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number or null.")
    return float(value)


def _snapshot_optional_date(value: object, label: str) -> date | None:
    if value is None:
        return None
    return _parse_iso_date(_snapshot_required_text(value, label), label)


def _snapshot_required_datetime(value: object, label: str) -> datetime:
    return _parse_aware_utc(_snapshot_required_text(value, label), label)


def _snapshot_optional_datetime(value: object, label: str) -> datetime | None:
    if value is None:
        return None
    return _snapshot_required_datetime(value, label)


def _prediction_metric_row(
    prediction: PredictionOutput,
    actual: TeamMatchRecord,
) -> dict[str, float]:
    return {
        "log_loss": log_loss(prediction, actual),
        "brier_score": brier_score(prediction, actual),
        "ranked_probability_score": ranked_probability_score(prediction, actual),
        "scoreline_nll": scoreline_negative_log_likelihood(prediction, actual),
        "goal_mae": goal_mae(prediction, actual),
        "half_goal_mae": half_goal_mae(prediction, actual),
        "high_score_mass": matrix_high_score_mass(prediction.ft90_score_probs),
    }


def _replay_outcome_summary(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    result_keys = ("team_a_win", "draw", "team_b_win")
    matches_evaluated = len(predictions)
    exact_score_hits = 0
    top4_score_hits = 0
    result_hits = 0
    actual_result_counts = {key: 0 for key in result_keys}
    predicted_result_counts = {key: 0 for key in result_keys}
    for item in predictions:
        actual = item["actual"]
        actual_score = f"{actual['ft_a']}-{actual['ft_b']}"
        top_scores = item["prediction"]["top_scorelines"]
        predicted_score = top_scores[0]["score"]
        exact_score_hits += predicted_score == actual_score
        top4_score_hits += any(score["score"] == actual_score for score in top_scores)
        actual_result_key = actual["result"]
        predicted_result_key = item["predicted_result"]
        result_hits += predicted_result_key == actual_result_key
        actual_result_counts[actual_result_key] += 1
        predicted_result_counts[predicted_result_key] += 1
    return {
        "matches_evaluated": matches_evaluated,
        "exact_score_hits": exact_score_hits,
        "top4_score_hits": top4_score_hits,
        "result_hits": result_hits,
        "result_accuracy": result_hits / matches_evaluated,
        "actual_result_counts": actual_result_counts,
        "predicted_result_counts": predicted_result_counts,
    }


def _archived_prediction_payload(prediction: PredictionOutput) -> dict[str, Any]:
    """Keep the legacy Top-4 field while recording every displayed scoreline at the fixed threshold."""
    payload = prediction.as_dict()
    payload["top_scorelines"] = payload["top_scorelines"][:4]
    payload["scoreline_display_threshold"] = SCORELINE_DISPLAY_MIN_PROBABILITY
    payload["scorelines_at_or_above_threshold"] = _scorelines_at_or_above_threshold(
        prediction.ft90_score_probs,
        SCORELINE_DISPLAY_MIN_PROBABILITY,
    )
    return payload


def _scorelines_at_or_above_threshold(
    score_probs: dict[str, float],
    threshold: float,
) -> list[dict[str, float | str]]:
    return [
        {"score": score, "probability": probability}
        for score, probability in sorted(
            score_probs.items(),
            key=lambda item: (-item[1], _score_sort_key(item[0])),
        )
        if probability >= threshold
    ]


def _score_sort_key(score: str) -> tuple[int, int]:
    try:
        team_a, team_b = score.split("-", maxsplit=1)
        return int(team_a), int(team_b)
    except (TypeError, ValueError):
        return 999, 999


def _archive_result(args: argparse.Namespace) -> int:
    snapshot_path = Path(args.snapshot)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if snapshot.get("schema_version") != 1 or snapshot.get("record_type") != "prediction_snapshot":
        raise ValueError("--snapshot must be a version 1 prediction_snapshot record.")
    snapshot_id = _validate_record_id(snapshot.get("snapshot_id"), "snapshot ID")
    competition_id = _validate_record_id(snapshot.get("competition_id"), "competition ID")
    fixture_key = _validate_record_id(args.fixture_key, "fixture key")
    fixtures = snapshot.get("predictions")
    if not isinstance(fixtures, list):
        raise ValueError("Prediction snapshot is missing predictions.")
    selected = [item for item in fixtures if item.get("fixture_key") == fixture_key]
    if len(selected) != 1:
        raise ValueError(f"Fixture key {fixture_key!r} was not found exactly once in the snapshot.")

    fixture = selected[0].get("fixture")
    if not isinstance(fixture, dict):
        raise ValueError("Prediction snapshot fixture payload is invalid.")
    kickoff_utc = _parse_aware_utc(str(fixture.get("kickoff_utc", "")), "snapshot fixture kickoff")
    recorded_at_utc = _parse_aware_utc(args.recorded_at, "--recorded-at")
    if recorded_at_utc < kickoff_utc:
        raise ValueError("--recorded-at must not be earlier than the fixture kickoff.")
    _validate_ft90_result(args.ht_a, args.ht_b, args.ft_a, args.ft_b)

    result_record = {
        "schema_version": 1,
        "record_type": "ft90_result_archive",
        "snapshot_id": snapshot_id,
        "snapshot_sha256": _sha256_file(snapshot_path),
        "competition_id": competition_id,
        "fixture_key": fixture_key,
        "fixture": fixture,
        "result_scope": "ft90",
        "recorded_at_utc": _utc_iso(recorded_at_utc),
        "result": {
            "ht_a": args.ht_a,
            "ht_b": args.ht_b,
            "ft_a": args.ft_a,
            "ft_b": args.ft_b,
        },
    }
    output_path = (
        Path(args.archive_dir)
        / competition_id
        / "results"
        / f"{snapshot_id}__{fixture_key}.json"
    )
    write_json_new(output_path, result_record)
    print(output_path)
    return 0


def _evaluate_archive(args: argparse.Namespace) -> int:
    snapshot_path = Path(args.snapshot)
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if snapshot.get("schema_version") != 1 or snapshot.get("record_type") != "prediction_snapshot":
        raise ValueError("--snapshot must be a version 1 prediction_snapshot record.")
    snapshot_id = _validate_record_id(snapshot.get("snapshot_id"), "snapshot ID")
    competition_id = _validate_record_id(snapshot.get("competition_id"), "competition ID")
    evaluation_id = _validate_record_id(args.evaluation_id, "evaluation ID")
    predictions = snapshot.get("predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("Prediction snapshot is missing predictions.")

    snapshot_sha256 = _sha256_file(snapshot_path)
    result_dir = Path(args.archive_dir) / competition_id / "results"
    evaluated: list[dict[str, Any]] = []
    seen_fixture_keys: set[str] = set()
    for item in predictions:
        fixture_key = _validate_record_id(item.get("fixture_key"), "snapshot fixture key")
        if fixture_key in seen_fixture_keys:
            raise ValueError(f"Duplicate fixture key in prediction snapshot: {fixture_key}.")
        seen_fixture_keys.add(fixture_key)
        fixture = item.get("fixture")
        prediction_payload = item.get("prediction")
        if not isinstance(fixture, dict) or not isinstance(prediction_payload, dict):
            raise ValueError(f"Snapshot fixture {fixture_key} has an invalid prediction payload.")
        result_path = result_dir / f"{snapshot_id}__{fixture_key}.json"
        if not result_path.is_file():
            raise ValueError(f"Missing ft90 result archive for snapshot fixture {fixture_key}.")
        result_record = json.loads(result_path.read_text(encoding="utf-8"))
        _validate_result_archive(
            result_record,
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_sha256,
            competition_id=competition_id,
            fixture_key=fixture_key,
            fixture=fixture,
        )
        actual = _historical_result_from_archive(fixture, result_record)
        prediction = _prediction_from_snapshot_payload(prediction_payload)
        metrics = _prediction_metric_row(prediction, actual)
        result_probs = prediction.ft90_result_probs.as_dict()
        evaluated.append(
            {
                "fixture_key": fixture_key,
                "fixture": fixture,
                "prediction": prediction_payload,
                "result_archive": {
                    "path": str(result_path.resolve()),
                    "sha256": _sha256_file(result_path),
                    "recorded_at_utc": result_record["recorded_at_utc"],
                },
                "actual": {
                    "result_scope": "ft90",
                    "ht_a": actual.ht_a,
                    "ht_b": actual.ht_b,
                    "ft_a": actual.ft_a,
                    "ft_b": actual.ft_b,
                    "result": actual_result(actual),
                },
                "predicted_result": max(result_probs, key=result_probs.get),
                "metrics": metrics,
            }
        )

    report = {
        "schema_version": 1,
        "record_type": "prediction_archive_evaluation",
        "evaluation_id": evaluation_id,
        "competition_id": competition_id,
        "created_at_utc": _utc_iso(datetime.now(timezone.utc)),
        "snapshot": {
            "path": str(snapshot_path.resolve()),
            "snapshot_id": snapshot_id,
            "sha256": snapshot_sha256,
            "created_at_utc": snapshot.get("created_at_utc"),
            "as_of_utc": snapshot.get("as_of_utc"),
            "fixture_count": len(predictions),
            "model_strategy": snapshot.get("model_strategy"),
            "model_config": snapshot.get("model_config"),
        },
        "result_archives": {
            "count": len(evaluated),
            "directory": str(result_dir.resolve()),
        },
        "metrics": aggregate_metrics([item["metrics"] for item in evaluated]),
        "outcome_summary": _replay_outcome_summary(evaluated),
        "evaluations": evaluated,
    }
    output_path = Path(args.archive_dir) / competition_id / "evaluations" / f"{evaluation_id}.json"
    write_json_new(output_path, report)
    print(output_path)
    return 0


def _validate_result_archive(
    record: object,
    *,
    snapshot_id: str,
    snapshot_sha256: str,
    competition_id: str,
    fixture_key: str,
    fixture: dict[str, Any],
) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Result archive for {fixture_key} is invalid.")
    if record.get("schema_version") != 1 or record.get("record_type") != "ft90_result_archive":
        raise ValueError(f"Result archive for {fixture_key} is not a version 1 ft90 result archive.")
    if record.get("snapshot_id") != snapshot_id:
        raise ValueError(f"Result archive for {fixture_key} has a different snapshot ID.")
    if record.get("snapshot_sha256") != snapshot_sha256:
        raise ValueError(f"Result archive for {fixture_key} does not match the snapshot SHA-256.")
    if record.get("competition_id") != competition_id:
        raise ValueError(f"Result archive for {fixture_key} has a different competition ID.")
    if record.get("fixture_key") != fixture_key:
        raise ValueError(f"Result archive for {fixture_key} has a different fixture key.")
    if record.get("fixture") != fixture:
        raise ValueError(f"Result archive for {fixture_key} fixture payload does not match the snapshot.")
    if record.get("result_scope") != "ft90":
        raise ValueError(f"Result archive for {fixture_key} must use result_scope=ft90.")
    result = record.get("result")
    if not isinstance(result, dict):
        raise ValueError(f"Result archive for {fixture_key} has an invalid result payload.")
    values = (result.get("ht_a"), result.get("ht_b"), result.get("ft_a"), result.get("ft_b"))
    if any(not isinstance(value, int) for value in values):
        raise ValueError(f"Result archive for {fixture_key} goals must be integers.")
    _validate_ft90_result(*values)
    kickoff_utc = _parse_aware_utc(str(fixture.get("kickoff_utc", "")), "snapshot fixture kickoff")
    recorded_at_utc = _parse_aware_utc(str(record.get("recorded_at_utc", "")), "result recorded_at_utc")
    if recorded_at_utc < kickoff_utc:
        raise ValueError(f"Result archive for {fixture_key} was recorded before kickoff.")


def _historical_result_from_archive(
    fixture: dict[str, Any],
    result_record: dict[str, Any],
) -> TeamMatchRecord:
    result = result_record["result"]
    kickoff_utc = _parse_aware_utc(str(fixture["kickoff_utc"]), "snapshot fixture kickoff")
    return TeamMatchRecord(
        date=_parse_iso_date(str(fixture["date"]), "snapshot fixture date"),
        team_a=str(fixture["team_a"]),
        team_b=str(fixture["team_b"]),
        neutral=bool(fixture["neutral"]),
        stage=str(fixture["stage"]),
        ft_a=result["ft_a"],
        ft_b=result["ft_b"],
        ht_a=result["ht_a"],
        ht_b=result["ht_b"],
        competition_id=str(fixture["competition_id"]),
        season=str(fixture["season"]),
        team_a_id=str(fixture["team_a_id"]),
        team_b_id=str(fixture["team_b_id"]),
        kickoff_utc=kickoff_utc,
        result_scope="ft90",
    )


def _prediction_from_snapshot_payload(payload: dict[str, Any]) -> PredictionOutput:
    for key in ("ht_result_probs", "second_half_result_probs", "ft90_result_probs", "expected_goals"):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f"Snapshot prediction is missing {key}.")
    try:
        expected_goals = _number_map(payload["expected_goals"], "expected_goals")
        required_goal_keys = {
            "team_a_ht",
            "team_b_ht",
            "team_a_second_half",
            "team_b_second_half",
            "team_a_ft90",
            "team_b_ft90",
        }
        if not required_goal_keys <= set(expected_goals):
            raise ValueError("Snapshot expected goals are incomplete.")
        top_scorelines = payload.get("top_scorelines")
        if not isinstance(top_scorelines, list) or not top_scorelines:
            raise ValueError("Snapshot prediction is missing top scorelines.")
        if any(not isinstance(scoreline, dict) or not isinstance(scoreline.get("score"), str) for scoreline in top_scorelines):
            raise ValueError("Snapshot top scorelines are invalid.")
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Snapshot prediction metadata is invalid.")
        return PredictionOutput(
            ht_score_probs=_number_map(payload.get("ht_score_probs"), "ht_score_probs"),
            ht_result_probs=ResultProbabilities(**_result_probability_map(payload["ht_result_probs"])),
            second_half_score_probs=_number_map(
                payload.get("second_half_score_probs"), "second_half_score_probs"
            ),
            second_half_result_probs=ResultProbabilities(
                **_result_probability_map(payload["second_half_result_probs"])
            ),
            ft90_score_probs=_number_map(payload.get("ft90_score_probs"), "ft90_score_probs"),
            ft90_result_probs=ResultProbabilities(
                **_result_probability_map(payload["ft90_result_probs"])
            ),
            expected_goals=expected_goals,
            top_scorelines=top_scorelines,
            model_version=str(payload.get("model_version", "")),
            data_as_of=str(payload.get("data_as_of", "")),
            metadata=metadata,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Snapshot prediction payload is invalid.") from error


def _number_map(value: object, label: str) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Snapshot prediction {label} must be a non-empty object.")
    numbers: dict[str, float] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"Snapshot prediction {label} must contain finite numeric values.")
        numbers[key] = float(item)
    return numbers


def _result_probability_map(value: dict[str, Any]) -> dict[str, float]:
    expected_keys = {"team_a_win", "draw", "team_b_win"}
    if set(value) != expected_keys:
        raise ValueError("Snapshot result probabilities must contain team_a_win, draw, and team_b_win.")
    probabilities = _number_map(value, "result probabilities")
    if any(probability < 0.0 or probability > 1.0 for probability in probabilities.values()):
        raise ValueError("Snapshot result probabilities must be between zero and one.")
    if not math.isclose(sum(probabilities.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Snapshot result probabilities must sum to one.")
    return probabilities


def _validate_snapshot_fixtures(
    fixtures: list[MatchInput],
    competition_id: str,
    as_of_utc: datetime,
) -> None:
    if not fixtures:
        raise ValueError("At least one fixture is required for a prediction snapshot.")
    for index, fixture in enumerate(fixtures, start=1):
        if fixture.competition_id != competition_id:
            raise ValueError(f"Fixture {index}: competition_id does not match the selected profile.")
        if not fixture.team_a_id or not fixture.team_b_id or fixture.team_a_id == fixture.team_b_id:
            raise ValueError(f"Fixture {index}: distinct team_a_id and team_b_id are required.")
        kickoff_utc = _as_utc(fixture.kickoff_utc, f"fixture {index} kickoff")
        if kickoff_utc <= as_of_utc:
            raise ValueError(f"Fixture {index}: kickoff_utc must be later than --as-of.")
        if fixture.date != kickoff_utc.date():
            raise ValueError(f"Fixture {index}: date must equal the UTC fixture date.")
        _validate_fixture_elo(fixture, index)
        _validate_fixture_odds(fixture, index, as_of_utc)


def _validate_fixture_elo(fixture: MatchInput, index: int) -> None:
    ratings = (fixture.team_a_elo, fixture.team_b_elo)
    if all(rating is None for rating in ratings):
        if fixture.elo_snapshot_date is not None:
            raise ValueError(f"Fixture {index}: elo_snapshot_date requires both Elo ratings.")
        return
    if any(rating is None for rating in ratings):
        raise ValueError(f"Fixture {index}: team_a_elo and team_b_elo must be present together.")
    if any(not math.isfinite(rating) or rating <= 0 for rating in ratings if rating is not None):
        raise ValueError(f"Fixture {index}: Elo ratings must be positive and finite.")
    if fixture.elo_snapshot_date is None:
        raise ValueError(f"Fixture {index}: elo_snapshot_date is required with Elo ratings.")
    if fixture.elo_snapshot_date >= fixture.date:
        raise ValueError(f"Fixture {index}: elo_snapshot_date must be earlier than the fixture date.")


def _validate_fixture_odds(
    fixture: MatchInput,
    index: int,
    as_of_utc: datetime,
) -> None:
    validate_pre_match_odds(
        odds_a=fixture.odds_a,
        odds_draw=fixture.odds_draw,
        odds_b=fixture.odds_b,
        odds_captured_at=fixture.odds_captured_at,
        odds_provider=fixture.odds_provider,
        odds_source_url=fixture.odds_source_url,
        odds_raw_payload_sha256=fixture.odds_raw_payload_sha256,
        kickoff_utc=fixture.kickoff_utc,
        label=f"Fixture {index}",
        as_of_utc=as_of_utc,
    )


def _fixture_key(fixture: MatchInput) -> str:
    identity = {
        "competition_id": fixture.competition_id,
        "team_a_id": fixture.team_a_id,
        "team_b_id": fixture.team_b_id,
        "kickoff_utc": _utc_iso(_as_utc(fixture.kickoff_utc, "fixture kickoff")),
    }
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:20]


def _validate_ft90_result(ht_a: int, ht_b: int, ft_a: int, ft_b: int) -> None:
    if min(ht_a, ht_b, ft_a, ft_b) < 0:
        raise ValueError("Result goals cannot be negative.")
    if ht_a > ft_a or ht_b > ft_b:
        raise ValueError("Half-time goals cannot exceed ft90 goals.")
    if ft_a > 10 or ft_b > 10:
        raise ValueError("Result goals exceed the ft90 validation limit.")


def _parse_aware_utc(value: str, label: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO-8601 timestamp with a UTC offset.") from error
    return _as_utc(parsed, label)


def _parse_iso_date(value: str, label: str) -> date:
    try:
        return date.fromisoformat(value.strip())
    except ValueError as error:
        raise ValueError(f"{label} must be an ISO-8601 date.") from error


def _as_utc(value: datetime | None, label: str) -> datetime:
    if value is None or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must include a UTC offset.")
    return value.astimezone(timezone.utc)


def _utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_record_id(value: object, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError(f"{label} must contain only letters, digits, dots, underscores, or hyphens.")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_snapshot_competition(snapshots: list[Any], profile_id: str) -> None:
    mismatched = sorted(
        {snapshot.competition_id for snapshot in snapshots if snapshot.competition_id != profile_id}
    )
    if mismatched:
        raise ValueError(
            f"Raw odds snapshots do not belong to profile {profile_id!r}: {mismatched}."
        )


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("Historical CSV is missing a header row.")
        return list(fieldnames), [dict(row) for row in reader]


def _write_csv_new(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _format_decimal_odds(value: float) -> str:
    return format(value, ".15g")


def _sha256_records(records: list[TeamMatchRecord]) -> str:
    payload = [_json_safe(asdict(record)) for record in records]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _historical_match_sort_key(match: TeamMatchRecord) -> tuple[datetime, str, str, str]:
    return (
        _as_utc(match.kickoff_utc, "historical kickoff"),
        match.team_a.casefold(),
        match.team_b.casefold(),
        match.stage.casefold(),
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return _utc_iso(value) if value.tzinfo is not None and value.utcoffset() is not None else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
