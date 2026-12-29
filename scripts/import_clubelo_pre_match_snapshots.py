from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from wc90.clubelo import attach_pre_match_elo, parse_snapshot_csv, pre_match_snapshot_date
from wc90.competition_profiles import load_competition_profile
from wc90.io import read_matches
from wc90.schemas import TeamMatchRecord
from wc90.validation import validate_matches_for_profile


API_ROOT = "http://api.clubelo.com"
ELO_FIELDS = ("team_a_elo", "team_b_elo", "elo_snapshot_date")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Attach ClubElo ratings from snapshots strictly before each kickoff."
    )
    parser.add_argument(
        "--matches",
        default="data/curated/uefa_champions_league_qualifying/matches_2021-22_to_2025-26.csv",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw/uefa_champions_league_qualifying/clubelo",
    )
    parser.add_argument(
        "--output",
        default="data/curated/uefa_champions_league_qualifying/matches_2021-22_to_2025-26_clubelo.csv",
    )
    parser.add_argument(
        "--aliases",
        help="Optional JSON object mapping SofaScore team IDs to ClubElo club names.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only CSV snapshots already present in --raw-dir.",
    )
    parser.add_argument(
        "--proxy",
        help="Optional HTTP proxy URL. Without it, the importer bypasses proxy environment variables.",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.matches)
    raw_rows = _read_csv_rows(input_path)
    matches = read_matches(input_path)
    if len(raw_rows) != len(matches):
        raise ValueError("CSV rows and parsed matches do not have the same length.")

    aliases = _read_aliases(Path(args.aliases)) if args.aliases else {}
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dates = sorted({pre_match_snapshot_date(match.kickoff_utc) for match in matches})
    snapshots = {}
    for snapshot_date in snapshot_dates:
        path = raw_dir / f"{snapshot_date.isoformat()}.csv"
        if not path.exists():
            if args.offline:
                raise ValueError(f"Missing cached ClubElo snapshot: {path}")
            path.write_text(_fetch_snapshot(snapshot_date, args.proxy), encoding="utf-8")
        snapshots[snapshot_date] = parse_snapshot_csv(
            path.read_text(encoding="utf-8"), snapshot_date
        )

    partially_matched = 0
    enriched = []
    attached = attach_pre_match_elo(matches, snapshots, aliases)
    for match in attached:
        if match.team_a_elo is None or match.team_b_elo is None:
            partially_matched += int(
                (match.team_a_elo is None) != (match.team_b_elo is None)
            )
            enriched.append(
                replace(
                    match,
                    team_a_elo=None,
                    team_b_elo=None,
                    elo_snapshot_date=None,
                )
            )
        else:
            enriched.append(match)

    output_path = Path(args.output)
    _write_enriched_rows(output_path, raw_rows, enriched)
    profile = load_competition_profile("uefa_champions_league_qualifying")
    validate_matches_for_profile(read_matches(output_path), profile)

    complete_matches = [match for match in enriched if match.team_a_elo is not None]
    unmatched_teams = _unmatched_teams(attached)
    manifest = {
        "source": "ClubElo historical date snapshot endpoint",
        "source_url_template": f"{API_ROOT}/{{YYYY-MM-DD}}",
        "rating_type": "ClubElo club rating",
        "snapshot_policy": "UTC calendar day before kickoff_utc",
        "license_status": "unverified; research use only until source terms are confirmed",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "input": str(input_path).replace("\\", "/"),
        "output": str(output_path).replace("\\", "/"),
        "snapshot_count": len(snapshot_dates),
        "matches_total": len(enriched),
        "matches_with_complete_elo": len(complete_matches),
        "matches_with_partial_name_match_cleared": partially_matched,
        "unmatched_team_ids": unmatched_teams,
        "aliases_used": len(aliases),
        "explicit_proxy_configured": bool(args.proxy),
    }
    (raw_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _fetch_snapshot(snapshot_date: date, proxy: str | None) -> str:
    url = f"{API_ROOT}/{snapshot_date.isoformat()}"
    request = Request(url, headers={"User-Agent": "wc90/0.1 clubelo-import"})
    proxy_handler = ProxyHandler({"http": proxy, "https": proxy}) if proxy else ProxyHandler({})
    with build_opener(proxy_handler).open(request, timeout=30) as response:
        return response.read().decode("utf-8")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_aliases(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(
        isinstance(team_id, str) and isinstance(club, str) and club.strip()
        for team_id, club in payload.items()
    ):
        raise ValueError("ClubElo aliases must be a JSON object of team IDs to club names.")
    return {team_id: club.strip() for team_id, club in payload.items()}


def _write_enriched_rows(
    output_path: Path,
    raw_rows: list[dict[str, str]],
    matches: list[TeamMatchRecord],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(raw_rows[0])
    for field in ELO_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, match in zip(raw_rows, matches):
            output = dict(row)
            output["team_a_elo"] = _format_elo(match.team_a_elo)
            output["team_b_elo"] = _format_elo(match.team_b_elo)
            output["elo_snapshot_date"] = (
                match.elo_snapshot_date.isoformat() if match.elo_snapshot_date else ""
            )
            writer.writerow(output)


def _format_elo(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else ""


def _unmatched_teams(matches: list[TeamMatchRecord]) -> dict[str, str]:
    unmatched: dict[str, str] = {}
    for match in matches:
        if match.team_a_elo is None:
            unmatched[match.team_a_id] = match.team_a
        if match.team_b_elo is None:
            unmatched[match.team_b_id] = match.team_b
    return dict(sorted(unmatched.items()))


if __name__ == "__main__":
    raise SystemExit(main())
