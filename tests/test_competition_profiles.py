from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from wc90.cli import main
from wc90.competition_profiles import daily_cycle_capabilities, load_competition_profile
from wc90.io import read_matches
from wc90.schemas import TeamMatchRecord
from wc90.validation import DataValidationError, validate_matches_for_profile


ROOT = Path(__file__).resolve().parents[1]
TEST_INPUT_DIR = ROOT / ".tmp" / "profile_inputs"


def _valid_match() -> TeamMatchRecord:
    return TeamMatchRecord(
        date=datetime(2026, 7, 21, tzinfo=timezone.utc).date(),
        team_a="Sabah",
        team_b="KuPS Kuopio",
        neutral=False,
        stage="second_qualifying_round",
        ft_a=2,
        ft_b=0,
        ht_a=1,
        ht_b=0,
        competition_id="uefa_champions_league_qualifying",
        season="2026-27",
        team_a_id="sabah-fk",
        team_b_id="kups-kuopio",
        kickoff_utc=datetime(2026, 7, 21, 16, 0, tzinfo=timezone.utc),
        result_scope="ft90",
    )


def test_uefa_qualifying_profile_defines_isolated_training_boundary():
    profile = load_competition_profile("uefa_champions_league_qualifying")

    assert profile.team_type == "club"
    assert profile.allowed_training_competitions == {profile.profile_id}
    assert profile.result_scope == "ft90"


def test_k_league_1_profile_defines_its_own_isolated_training_boundary():
    profile = load_competition_profile("k_league_1")

    assert profile.team_type == "club"
    assert profile.allowed_training_competitions == {"k_league_1"}
    assert profile.allowed_feature_sources == {
        "k_league_official_match_timeline",
        "k_league_domain_elo_pre_kickoff",
        "k_league_home_away_strength",
    }
    assert profile.result_scope == "ft90"


def test_brazil_serie_a_profile_defines_its_own_isolated_training_boundary():
    profile = load_competition_profile("brazil_serie_a")

    assert profile.team_type == "club"
    assert profile.allowed_training_competitions == {"brazil_serie_a"}
    assert profile.allowed_feature_sources == {
        "espn_brazil_serie_a_match_summary",
        "brazil_serie_a_home_away_strength",
    }
    assert profile.result_scope == "ft90"


def test_daily_cycle_configuration_only_enables_the_two_verified_profile_adapters():
    k1 = load_competition_profile("k_league_1")
    brazil = load_competition_profile("brazil_serie_a")

    assert k1.daily_cycle is not None
    assert k1.daily_cycle.adapter_key == "k_league_1_official_sporttery"
    assert k1.daily_cycle.horizon_hours == 72
    assert brazil.daily_cycle is not None
    assert brazil.daily_cycle.adapter_key == "brazil_serie_a_espn_sporttery"
    assert brazil.daily_cycle.result_provider == "espn_brazil_serie_a"
    assert load_competition_profile("english_premier_league").daily_cycle is None

    capabilities = daily_cycle_capabilities()
    assert capabilities["k_league_1"]["status"] == "enabled"
    assert capabilities["brazil_serie_a"]["status"] == "enabled"
    assert capabilities["english_premier_league"]["status"] == "not_configured"


def test_cycle_capabilities_command_does_not_mark_unverified_profiles_as_runnable(capsys):
    assert main(["cycle-capabilities"]) == 0

    payload = __import__("json").loads(capsys.readouterr().out)
    assert payload["profiles"]["k_league_1"]["status"] == "enabled"
    assert payload["profiles"]["brazil_serie_a"]["adapter_key"] == "brazil_serie_a_espn_sporttery"
    assert payload["profiles"]["german_bundesliga"]["status"] == "not_configured"


@pytest.mark.parametrize(
    "profile_id",
    [
        "english_premier_league",
        "spanish_la_liga",
        "italian_serie_a",
        "german_bundesliga",
        "french_ligue_1",
    ],
)
def test_top_five_profiles_each_define_an_isolated_training_boundary(profile_id):
    profile = load_competition_profile(profile_id)

    assert profile.team_type == "club"
    assert profile.allowed_training_competitions == {profile_id}
    assert profile.result_scope == "ft90"


def test_profile_validation_accepts_a_complete_90_minute_record():
    profile = load_competition_profile("uefa_champions_league_qualifying")

    validate_matches_for_profile([_valid_match()], profile)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("competition_id", "k_league_1", "does not belong"),
        ("team_a_id", "", "team_a_id is required"),
        ("result_scope", "aet", "must use result_scope='ft90'"),
    ],
)
def test_profile_validation_rejects_records_outside_the_contract(field, value, message):
    profile = load_competition_profile("uefa_champions_league_qualifying")
    match = _valid_match()
    match = match.__class__(**{**match.__dict__, field: value})

    with pytest.raises(DataValidationError, match=message):
        validate_matches_for_profile([match], profile)


def test_profile_validation_rejects_odds_captured_after_kickoff():
    profile = load_competition_profile("uefa_champions_league_qualifying")
    match = _valid_match()
    match = match.__class__(
        **{
            **match.__dict__,
            "odds_a": 1.9,
            "odds_draw": 3.4,
            "odds_b": 4.0,
            "odds_captured_at": datetime(2026, 7, 21, 16, 1, tzinfo=timezone.utc),
            "odds_provider": "example-bookmaker",
            "odds_source_url": "https://example.test/odds/fixture-1",
            "odds_raw_payload_sha256": "a" * 64,
        }
    )

    with pytest.raises(DataValidationError, match="must be earlier than kickoff_utc"):
        validate_matches_for_profile([match], profile)


def test_validate_data_command_reads_and_validates_profile_csv():
    TEST_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    matches_path = TEST_INPUT_DIR / f"uefa_qualifying-{uuid4().hex}.csv"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope,odds_a,odds_draw,odds_b,odds_captured_at,odds_provider,odds_source_url,odds_raw_payload_sha256\n"
        "2026-07-21,Sabah,KuPS Kuopio,false,second_qualifying_round,2,0,1,0,uefa_champions_league_qualifying,2026-27,sabah-fk,kups-kuopio,2026-07-21T16:00:00Z,ft90,1.90,3.40,4.00,2026-07-21T15:00:00Z,example-bookmaker,https://example.test/odds/fixture-1,aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
        encoding="utf-8",
    )

    matches = read_matches(matches_path)

    assert matches[0].kickoff_utc == datetime(2026, 7, 21, 16, 0, tzinfo=timezone.utc)
    assert main(
        [
            "validate-data",
            "--profile",
            "uefa_champions_league_qualifying",
            "--matches",
            str(matches_path),
        ]
    ) == 0
