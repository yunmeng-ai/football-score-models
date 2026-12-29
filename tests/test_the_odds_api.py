import hashlib
import json

import pytest

from scripts.import_the_odds_api_historical_odds import main
from wc90.the_odds_api import (
    TheOddsApiParseError,
    build_historical_odds_source_url,
    parse_historical_h2h_snapshots,
)


def _payload() -> dict[str, object]:
    return {
        "timestamp": "2026-07-25T09:00:00Z",
        "data": [
            {
                "id": "provider-event-1",
                "sport_key": "soccer_korea_kleague1",
                "commence_time": "2026-07-25T10:30:00Z",
                "home_team": "Ulsan HD FC",
                "away_team": "FC Seoul",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "last_update": "2026-07-25T08:59:10Z",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Ulsan HD FC", "price": 1.85},
                                    {"name": "Draw", "price": 3.4},
                                    {"name": "FC Seoul", "price": 4.2},
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }


def test_historical_h2h_parser_emits_auditable_single_bookmaker_snapshot():
    raw_payload = json.dumps(_payload(), separators=(",", ":")).encode("utf-8")
    result = parse_historical_h2h_snapshots(
        _payload(),
        competition_id="k_league_1",
        sport_key="soccer_korea_kleague1",
        bookmaker_key="pinnacle",
        team_aliases={"Ulsan HD FC": "ulsan", "FC Seoul": "seoul"},
        source_url="https://api.the-odds-api.com/v4/historical/sports/soccer_korea_kleague1/odds?markets=h2h",
        raw_payload_sha256=hashlib.sha256(raw_payload).hexdigest(),
    )

    assert result.skipped_events == []
    assert len(result.snapshots) == 1
    snapshot = result.snapshots[0]
    assert snapshot.competition_id == "k_league_1"
    assert snapshot.team_a_id == "ulsan"
    assert snapshot.team_b_id == "seoul"
    assert snapshot.captured_at_utc.isoformat() == "2026-07-25T09:00:00+00:00"
    assert snapshot.provider == "the_odds_api:pinnacle"
    assert snapshot.odds_a == 1.85
    assert snapshot.odds_draw == 3.4
    assert snapshot.odds_b == 4.2
    assert snapshot.raw_payload_sha256 == hashlib.sha256(raw_payload).hexdigest()


def test_historical_h2h_parser_skips_unmapped_teams_without_emitting_them():
    result = parse_historical_h2h_snapshots(
        _payload(),
        competition_id="k_league_1",
        sport_key="soccer_korea_kleague1",
        bookmaker_key="pinnacle",
        team_aliases={"Ulsan HD FC": "ulsan"},
        source_url="https://api.the-odds-api.com/v4/historical/sports/soccer_korea_kleague1/odds?markets=h2h",
        raw_payload_sha256="a" * 64,
    )

    assert result.snapshots == []
    assert result.skipped_events == [
        {
            "event_id": "provider-event-1",
            "home_team": "Ulsan HD FC",
            "away_team": "FC Seoul",
            "reason": "team_alias_missing",
        }
    ]


def test_historical_h2h_parser_rejects_an_unexpected_sport_key():
    with pytest.raises(TheOddsApiParseError, match="does not match"):
        parse_historical_h2h_snapshots(
            _payload(),
            competition_id="k_league_1",
            sport_key="soccer_sweden_allsvenskan",
            bookmaker_key="pinnacle",
            team_aliases={"Ulsan HD FC": "ulsan", "FC Seoul": "seoul"},
            source_url="https://api.the-odds-api.com/v4/historical/sports/soccer_korea_kleague1/odds?markets=h2h",
            raw_payload_sha256="a" * 64,
        )


def test_historical_source_url_excludes_the_api_key():
    url = build_historical_odds_source_url(
        sport_key="soccer_korea_kleague1",
        regions="eu",
        requested_at_utc="2026-07-25T09:00:00Z",
    )

    assert "apiKey" not in url
    assert "soccer_korea_kleague1" in url
    assert "markets=h2h" in url
    assert "oddsFormat=decimal" in url


def test_offline_import_writes_pipeline_csv_and_audit_manifest(tmp_path):
    raw_input = tmp_path / "the-odds-api-response.json"
    aliases_path = tmp_path / "aliases.json"
    snapshots_output = tmp_path / "raw-odds.csv"
    manifest_output = tmp_path / "import-manifest.json"
    raw_input.write_text(json.dumps(_payload()), encoding="utf-8")
    aliases_path.write_text(
        json.dumps({"Ulsan HD FC": "ulsan", "FC Seoul": "seoul"}),
        encoding="utf-8",
    )

    assert main(
        [
            "--profile",
            "k_league_1",
            "--sport-key",
            "soccer_korea_kleague1",
            "--regions",
            "eu",
            "--snapshot-at",
            "2026-07-25T09:00:00Z",
            "--bookmaker",
            "pinnacle",
            "--aliases",
            str(aliases_path),
            "--raw-input",
            str(raw_input),
            "--snapshots-output",
            str(snapshots_output),
            "--manifest",
            str(manifest_output),
        ]
    ) == 0

    rows = snapshots_output.read_text(encoding="utf-8").splitlines()
    assert rows[0].endswith("raw_payload_sha256")
    assert "the_odds_api:pinnacle" in rows[1]
    manifest = json.loads(manifest_output.read_text(encoding="utf-8"))
    assert manifest["record_type"] == "the_odds_api_historical_import"
    assert manifest["source"]["request_url"].find("apiKey") == -1
    assert manifest["source"]["raw_payload_sha256"] == hashlib.sha256(
        raw_input.read_bytes()
    ).hexdigest()
    assert manifest["output"]["snapshot_count"] == 1
