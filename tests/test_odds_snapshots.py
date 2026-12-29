import csv
import hashlib
import json
from datetime import date, datetime, timezone

import pytest

from wc90.cli import main
from wc90.odds_snapshots import (
    OddsSnapshot,
    OddsSnapshotValidationError,
    attach_odds_snapshots,
    select_latest_pre_kickoff_snapshots,
    validate_odds_snapshots,
)
from wc90.schemas import TeamMatchRecord


def _snapshot(
    *,
    captured_at: datetime,
    provider: str = "audited-book",
    team_a_id: str = "alpha",
    team_b_id: str = "beta",
) -> OddsSnapshot:
    return OddsSnapshot(
        competition_id="k_league_1",
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        kickoff_utc=datetime(2026, 7, 25, 10, 30, tzinfo=timezone.utc),
        captured_at_utc=captured_at,
        provider=provider,
        source_url="https://example.test/markets/k1-alpha-beta",
        odds_a=1.85,
        odds_draw=3.30,
        odds_b=4.20,
        raw_payload_sha256="b" * 64,
    )


def _match() -> TeamMatchRecord:
    return TeamMatchRecord(
        date=date(2026, 7, 25),
        team_a="ALPHA",
        team_b="BETA",
        neutral=False,
        stage="regular-season-r24",
        ft_a=1,
        ft_b=0,
        ht_a=0,
        ht_b=0,
        competition_id="k_league_1",
        season="2026-27",
        team_a_id="alpha",
        team_b_id="beta",
        kickoff_utc=datetime(2026, 7, 25, 10, 30, tzinfo=timezone.utc),
        result_scope="ft90",
    )


def test_odds_snapshots_reject_post_kickoff_capture():
    snapshot = _snapshot(captured_at=datetime(2026, 7, 25, 10, 30, tzinfo=timezone.utc))

    with pytest.raises(OddsSnapshotValidationError, match="earlier than kickoff"):
        validate_odds_snapshots([snapshot])


def test_odds_snapshots_reject_mixed_providers():
    snapshots = [
        _snapshot(captured_at=datetime(2026, 7, 25, 8, 0, tzinfo=timezone.utc)),
        _snapshot(
            captured_at=datetime(2026, 7, 25, 9, 0, tzinfo=timezone.utc),
            provider="another-book",
        ),
    ]

    with pytest.raises(OddsSnapshotValidationError, match="one provider"):
        validate_odds_snapshots(snapshots)


def test_selects_the_latest_snapshot_available_before_cutoff():
    early = _snapshot(captured_at=datetime(2026, 7, 25, 8, 0, tzinfo=timezone.utc))
    late = _snapshot(captured_at=datetime(2026, 7, 25, 9, 0, tzinfo=timezone.utc))

    selected = select_latest_pre_kickoff_snapshots(
        [early, late],
        cutoff_utc=datetime(2026, 7, 25, 8, 30, tzinfo=timezone.utc),
    )

    assert list(selected.values()) == [early]


def test_unmatched_snapshot_is_not_attached_to_training_match():
    unmatched = _snapshot(
        captured_at=datetime(2026, 7, 25, 8, 0, tzinfo=timezone.utc),
        team_a_id="gamma",
        team_b_id="delta",
    )

    result = attach_odds_snapshots([_match()], [unmatched])

    assert result.matches[0].odds_a is None
    assert result.attachments == []
    assert result.unmatched_snapshot_count == 1


def test_attach_command_writes_auditable_copy_without_changing_source(tmp_path):
    matches_path = tmp_path / "matches.csv"
    snapshots_path = tmp_path / "raw-odds.csv"
    output_path = tmp_path / "matches-with-odds.csv"
    manifest_path = tmp_path / "odds-attachment.json"
    source_csv = (
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2026-07-25,ALPHA,BETA,false,regular-season-r24,1,0,0,0,k_league_1,2026-27,alpha,beta,2026-07-25T10:30:00Z,ft90\n"
        "2026-07-25,GAMMA,DELTA,false,regular-season-r24,0,0,0,0,k_league_1,2026-27,gamma,delta,2026-07-25T10:30:00Z,ft90\n"
    )
    raw_odds_csv = (
        "competition_id,team_a_id,team_b_id,kickoff_utc,captured_at_utc,provider,source_url,odds_a,odds_draw,odds_b,raw_payload_sha256\n"
        "k_league_1,alpha,beta,2026-07-25T10:30:00Z,2026-07-25T08:00:00Z,audited-book,https://example.test/alpha-beta,1.95,3.30,4.10,aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
        "k_league_1,alpha,beta,2026-07-25T10:30:00Z,2026-07-25T09:00:00Z,audited-book,https://example.test/alpha-beta,1.85,3.45,4.30,bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
        "k_league_1,unknown,team,2026-07-25T10:30:00Z,2026-07-25T08:00:00Z,audited-book,https://example.test/unknown-team,2.00,3.00,3.50,cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\n"
    )
    matches_path.write_text(source_csv, encoding="utf-8")
    snapshots_path.write_text(raw_odds_csv, encoding="utf-8")

    assert main(
        [
            "attach-odds-snapshots",
            "--profile",
            "k_league_1",
            "--matches",
            str(matches_path),
            "--snapshots",
            str(snapshots_path),
            "--output",
            str(output_path),
            "--manifest",
            str(manifest_path),
            "--cutoff",
            "2026-07-25T09:30:00Z",
        ]
    ) == 0

    assert matches_path.read_text(encoding="utf-8") == source_csv
    with output_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["odds_a"] == "1.85"
    assert rows[0]["odds_captured_at"] == "2026-07-25T09:00:00Z"
    assert rows[0]["odds_provider"] == "audited-book"
    assert rows[1]["odds_a"] == ""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["record_type"] == "odds_snapshot_attachment"
    assert manifest["sources"]["raw_snapshots_sha256"] == hashlib.sha256(
        snapshots_path.read_bytes()
    ).hexdigest()
    assert manifest["selection"]["provider"] == "audited-book"
    assert manifest["coverage"]["attached_match_count"] == 1
    assert manifest["coverage"]["unmatched_snapshot_count"] == 1
    assert manifest["output"]["sha256"]


def test_snapshot_predict_rejects_odds_captured_after_as_of(tmp_path):
    matches_path = tmp_path / "matches.csv"
    fixtures_path = tmp_path / "fixtures.csv"
    matches_path.write_text(
        "date,team_a,team_b,neutral,stage,ft_a,ft_b,ht_a,ht_b,competition_id,season,team_a_id,team_b_id,kickoff_utc,result_scope\n"
        "2026-07-01,ALPHA,BETA,false,regular-season,1,0,1,0,k_league_1,2026-27,alpha,beta,2026-07-01T10:30:00Z,ft90\n",
        encoding="utf-8",
    )
    fixtures_path.write_text(
        "date,team_a,team_b,neutral,stage,competition_id,season,team_a_id,team_b_id,kickoff_utc,odds_a,odds_draw,odds_b,odds_captured_at,odds_provider,odds_source_url,odds_raw_payload_sha256\n"
        "2026-07-25,ALPHA,BETA,false,regular-season,k_league_1,2026-27,alpha,beta,2026-07-25T10:30:00Z,1.85,3.30,4.20,2026-07-25T09:00:00Z,audited-book,https://example.test/alpha-beta,aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not be later than --as-of"):
        main(
            [
                "snapshot-predict",
                "--profile",
                "k_league_1",
                "--matches",
                str(matches_path),
                "--fixtures",
                str(fixtures_path),
                "--as-of",
                "2026-07-25T08:30:00Z",
                "--archive-dir",
                str(tmp_path / "archive"),
                "--snapshot-id",
                "odds-after-as-of",
                "--selection-min-train-matches",
                "1",
            ]
        )
