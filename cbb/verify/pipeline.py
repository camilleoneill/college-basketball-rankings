"""Verify win-loss records against ESPN, between cleaning and features.

1. Compare every team with ESPN's current standings (one request).
2. Check game by game, on ESPN's team schedule, any team that differs or has played since
   the cutoff date (its standings record then includes games we deliberately left out).
3. Leave out games ESPN marks as vacated or forfeited. The affected team's record drops
   the game; the opponent's result stands. Neither team's power rating uses it, because
   ESPN removes the ineligible player's stats but keeps the score, so the box is wrong.
4. If any record is still unexplained, stop. Nothing is ranked or published.

Writes counts_in_record (and has_box = False for those games) into data/clean/<season>/team_games.parquet, and
data/clean/<season>/record_report.json.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd

from cbb.config import Config
from cbb.ingest.espn_client import EspnClient
from cbb.ingest.parse import EASTERN
from cbb.verify.records import (
    RecordMismatch,
    compare_with_schedule,
    our_records,
    parse_schedule,
    parse_standings,
)


def _teams_playing_since(client: EspnClient, through: date, today: date) -> set[str]:
    """Teams with a game started or finished after the cutoff."""
    teams = set()
    day = through + timedelta(days=1)
    while day <= today:
        for event in client.scoreboard(day).get("events", []):
            comp = event["competitions"][0]
            if comp["status"]["type"].get("state") != "pre":
                teams |= {str(c["team"]["id"]) for c in comp["competitors"]}
        day += timedelta(days=1)
    return teams


def run_verify(cfg: Config, client: EspnClient | None = None, today: date | None = None,
               check_all: bool = False, log=print) -> dict:
    client = client or EspnClient(cfg.ingest.request_delay_seconds, cfg.ingest.timeout_seconds)
    today = today or datetime.now(EASTERN).date()
    path = cfg.clean_dir / "team_games.parquet"
    tg = pd.read_parquet(path)
    tg["counts_in_record"] = True
    through = json.loads((cfg.ingested_dir / "ingest_report.json").read_text())["through"]
    through = date.fromisoformat(through)
    names = tg.groupby("team_id")["team_name"].first()

    standings = parse_standings(client.standings(cfg.season))
    ours = our_records(tg)
    differs = {t for t, record in ours.items() if standings.get(t) != record}
    to_check = sorted(set(ours) if check_all else differs | (_teams_playing_since(client, through, today) & set(ours)))
    log(f"Records through {through}: {len(ours) - len(to_check)} of {len(ours)} match ESPN's standings; "
        f"checking {len(to_check)} game by game")

    def check(team: str) -> tuple[str, dict]:
        schedule = parse_schedule(client.team_schedule(team, cfg.season, through), team, through)
        return team, compare_with_schedule(tg[tg["team_id"] == team], schedule)

    with ThreadPoolExecutor(max_workers=cfg.ingest.max_workers) as pool:
        results = dict(pool.map(check, to_check))

    official = {**ours, **{t: r["official"] for t, r in results.items()}}
    excluded, problems = [], {}
    for team, result in results.items():
        if result["problems"]:
            problems[names[team]] = result["problems"]
        for gid, reason in result["exclude"].items():
            row = (tg["team_id"] == team) & (tg["game_id"] == gid)
            tg.loc[row, "counts_in_record"] = False
            tg.loc[tg["game_id"] == gid, "has_box"] = False  # both teams: no power-rating use
            game = tg[row].iloc[0]
            excluded.append({"team_id": team, "team": names[team], "game_id": gid, "reason": reason,
                             "game_date": str(game["game_date"]), "opponent": game["opponent_name"],
                             "result": "win" if game["win"] else "loss"})
            log(f"  {names[team]}: {game['game_date']} vs {game['opponent_name']} doesn't count ({reason})")

    report = {
        "verified": not problems, "through": str(through),
        "checked_at": datetime.now(EASTERN).isoformat(timespec="seconds"),
        "official_records": {t: f"{w}-{l}" for t, (w, l) in official.items()},
        "excluded": excluded, "problems": problems,
    }
    (cfg.clean_dir / "record_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if problems:
        detail = "\n".join(f"  {team}: {'; '.join(p[:3])}" for team, p in list(problems.items())[:15])
        raise RecordMismatch(f"Not publishing: {len(problems)} team record(s) don't match ESPN.\n{detail}")
    tg.to_parquet(path, index=False)
    log(f"  all {len(ours)} records verified ({len(excluded)} game{'s' if len(excluded) != 1 else ''} left out)")
    return report
