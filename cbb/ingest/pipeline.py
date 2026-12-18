"""Phase 1 — Ingestion.

Pulls every Division I game of the season from ESPN into a local raw cache, then
writes four flat tables to data/ingested/<season>/:

    teams.parquet      one row per D-I team (with conference)
    games.parquet      one row per game (date, site, teams, final score)
    team_box.parquet   one row per team per game (box-score totals)
    lines.parquet      one row per game with a betting line (for evaluating predictions later)

Rerunning is safe and cheap: finished games are read from the cache, and only
recent dates (config: refresh_recent_days) and new games are fetched again.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

import pandas as pd

from cbb.config import Config
from cbb.ingest.espn_client import EspnClient
from cbb.ingest.parse import (
    EASTERN,
    parse_lines,
    parse_scoreboard,
    parse_team_box,
    parse_teams,
    team_conference_ids,
)
from cbb.ingest.raw_store import RawStore
from cbb.ingest.validate import validate

# Games in these states will never get a box score, so they don't force a re-fetch.
_TERMINAL_STATUSES = {"STATUS_FINAL", "STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_FORFEIT", "STATUS_SUSPENDED"}


def _days(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def _has_unfinished_games(scoreboard_json: dict) -> bool:
    return any(
        e["competitions"][0]["status"]["type"].get("name") not in _TERMINAL_STATUSES
        for e in scoreboard_json.get("events", [])
    )


def run_ingest(cfg: Config, through: date | None = None, log=print) -> dict:
    """Run ingestion for cfg.season through `through` (default: yesterday, US Eastern)."""
    started = datetime.now(EASTERN)
    through = through or (started.date() - timedelta(days=1))
    refresh_from = through - timedelta(days=max(cfg.ingest.refresh_recent_days, 1) - 1)

    store = RawStore(cfg.raw_dir)
    client = EspnClient(cfg.ingest.request_delay_seconds, cfg.ingest.timeout_seconds)
    stats = {"scoreboards_fetched": 0, "summaries_fetched": 0, "fetch_errors": []}

    # 1. Division I team list (small; refresh every run).
    log("Fetching Division I teams…")
    store.write(store.teams_path(), client.teams())
    teams = pd.DataFrame(parse_teams(store.read(store.teams_path())))

    # 2. Daily scoreboards.
    log(f"Scanning scoreboards {cfg.season_start} → {through}…")
    game_rows: dict[str, dict] = {}
    for day in _days(cfg.season_start, through):
        path = store.scoreboard_path(day)
        cached = store.read(path)
        if cached is None or day >= refresh_from or _has_unfinished_games(cached):
            try:
                cached = client.scoreboard(day)
                store.write(path, cached)
                stats["scoreboards_fetched"] += 1
            except Exception as exc:  # keep going; report at the end
                stats["fetch_errors"].append({"what": f"scoreboard {day}", "error": str(exc)})
                if cached is None:
                    continue
        for row in parse_scoreboard(cached):
            game_rows[row["game_id"]] = row  # a late game can appear on two dates; keep one
    games = pd.DataFrame(game_rows.values())
    games = games[games["game_date"] <= through].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    log(f"  {len(games)} games found, {int(games['completed'].sum())} completed")

    # 2b. Conferences: ids come from the scoreboards; names are fetched once and cached.
    conf_of_team = team_conference_ids(list(game_rows.values()))
    conf_names = {}
    for cid in sorted(set(conf_of_team.values())):
        path = store.conference_path(cid)
        if store.read(path) is None:
            try:
                store.write(path, client.conference(cfg.season, cid))
            except Exception as exc:
                stats["fetch_errors"].append({"what": f"conference {cid}", "error": str(exc)})
                continue
        conf_names[cid] = store.read(path)
    teams["conference_id"] = teams["team_id"].map(conf_of_team)
    teams["conference"] = teams["conference_id"].map(lambda c: (conf_names.get(c) or {}).get("name"))
    teams["conference_short"] = teams["conference_id"].map(lambda c: (conf_names.get(c) or {}).get("shortName"))

    # 3. Box scores for completed games: new ones, plus anything in the refresh window.
    cached_ids = store.cached_game_ids()
    done = games[games["completed"]]
    to_fetch = [
        gid for gid, gdate in zip(done["game_id"], done["game_date"])
        if gid not in cached_ids or gdate >= refresh_from
    ]
    log(f"Fetching {len(to_fetch)} box scores ({len(done) - len(to_fetch)} already cached)…")

    def fetch(gid: str):
        store.write(store.game_path(gid), client.summary(gid))
        return gid

    with ThreadPoolExecutor(max_workers=cfg.ingest.max_workers) as pool:
        futures = {pool.submit(fetch, gid): gid for gid in to_fetch}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
                stats["summaries_fetched"] += 1
            except Exception as exc:
                stats["fetch_errors"].append({"what": f"game {futures[fut]}", "error": str(exc)})
            if n % 250 == 0:
                log(f"  {n}/{len(to_fetch)}")

    # 4. Parse cached summaries into tables.
    box_rows, line_rows = [], []
    for gid in done["game_id"]:
        summary = store.read(store.game_path(gid))
        if summary is None:
            continue
        box_rows.extend(parse_team_box(gid, summary))
        line = parse_lines(gid, summary)
        if line:
            line_rows.append(line)
    box = pd.DataFrame(box_rows)
    lines = pd.DataFrame(line_rows)

    # 5. Write tables + a run report.
    out = cfg.ingested_dir
    out.mkdir(parents=True, exist_ok=True)
    teams.to_parquet(out / "teams.parquet", index=False)
    games.to_parquet(out / "games.parquet", index=False)
    box.to_parquet(out / "team_box.parquet", index=False)
    lines.to_parquet(out / "lines.parquet", index=False)

    issues = validate(teams, games, box)
    report = {
        "season": cfg.season,
        "run_started": started.isoformat(timespec="seconds"),
        "through": through.isoformat(),
        "teams": len(teams),
        "games": len(games),
        "games_completed": int(games["completed"].sum()),
        "team_box_rows": len(box),
        "games_with_lines": len(lines),
        **stats,
        "issues": issues,
    }
    (out / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))

    log(f"Wrote {len(teams)} teams, {len(games)} games, {len(box)} box rows, {len(lines)} lines → {out}")
    if stats["fetch_errors"]:
        log(f"  {len(stats['fetch_errors'])} fetch errors (rerun to retry); see ingest_report.json")
    for issue in issues:
        log(f"  CHECK {issue['check']}: {issue['detail']}")
    return report
