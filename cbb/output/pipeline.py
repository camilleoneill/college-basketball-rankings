"""Phase 6 — Output.

Reads data/models/<season>/ and writes:

    data/snapshots/<season>/<as_of>.csv    the full ranking, as published (the archive)
    data/snapshots/<season>/<as_of>.json   that week's page data
    data/snapshots/<season>/top25_<as_of>.csv  the Top 25 alone, easy to share
    docs/index.html                        the web page (GitHub Pages serves docs/)
    docs/data/latest.json                  the newest week's data
    docs/data/top25_latest.csv             the newest Top 25 as CSV

Movement ("▲3", "NEW") compares against the most recent earlier snapshot. On the very
first run there is none, so last week's ranking is rebuilt with today's settings
using only games played by then.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd

from cbb.config import PROJECT_ROOT, Config
from cbb.evaluate.backtest import snapshot as fit_as_of
from cbb.output.site import write_site
from cbb.output.snapshot import (
    load_snapshot,
    previous_snapshot,
    save_snapshot,
    snapshot_dir,
    week_payload,
)
from cbb.verify.records import check_rankings

TOP25_COLUMNS = ["rank", "team_name", "conference", "wins", "losses", "resume_rank", "wab", "power_rank",
                 "adj_em", "q1_w", "q1_l", "best_wins", "worst_losses"]


def run_output(cfg: Config, log=print) -> dict:
    rankings = pd.read_parquet(cfg.models_dir / "rankings.parquet")
    info = json.loads((cfg.models_dir / "model_info.json").read_text())
    teams = pd.read_parquet(cfg.clean_dir / "teams.parquet")
    record_file = cfg.clean_dir / "record_report.json"
    records = json.loads(record_file.read_text()) if record_file.exists() else {}
    check_rankings(rankings, records)  # never publish an unverified record
    as_of = date.fromisoformat(info["as_of"])
    folder = snapshot_dir(cfg.data_dir, cfg.season)

    prev_as_of = previous_snapshot(folder, as_of)
    if prev_as_of is not None:
        prev = load_snapshot(folder, prev_as_of)
        log(f"Movement vs. published snapshot of {prev_as_of}")
    else:
        prev_as_of = as_of - timedelta(days=7)
        team_games = pd.read_parquet(cfg.clean_dir / "team_games.parquet")
        _, rebuilt = fit_as_of(team_games, prev_as_of, cfg.features.recency_half_life_days, cfg.models)
        prev = rebuilt.rankings
        log(f"No earlier snapshot: movement vs. a rebuilt ranking as of {prev_as_of}")

    payload = week_payload(rankings, teams, info, as_of, prev, prev_as_of, excluded=records["excluded"])
    save_snapshot(rankings, folder, as_of)
    (folder / f"{as_of.isoformat()}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    top25 = rankings.head(25)[TOP25_COLUMNS]
    top25.to_csv(folder / f"top25_{as_of.isoformat()}.csv", index=False)

    # Every published week, newest first, goes into the page's week picker.
    weeks = [json.loads(p.read_text()) for p in sorted(folder.glob("????-??-??.json"), reverse=True)]
    docs = PROJECT_ROOT / "docs"
    page = write_site(docs, weeks, cfg.season, cfg.models.resume_weight)
    top25.to_csv(docs / "data" / "top25_latest.csv", index=False)

    log(f"Top 25 as of {as_of} → {page} ({len(weeks)} week{'s' if len(weeks) != 1 else ''} on the page)")
    for t in payload["teams"][:5]:
        log(f"  {t['rank']:>2}. {t['name']} ({t['record']})")
    return payload
