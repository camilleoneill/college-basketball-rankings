"""Phase 2 — Cleaning.

Reads data/ingested/<season>/ and writes data/clean/<season>/:

    teams.parquet        D-I teams with conference
    games.parquet        one row per finished game, with data-quality flags
    team_games.parquet   one row per D-I team per game: team + opponent box score,
                         location (H/A/N), result. The table every later phase uses.
    clean_report.json    what was dropped or flagged, and why
"""
from __future__ import annotations

import json

import pandas as pd

from cbb.clean.clean import build_team_games, clean_games, flag_outliers
from cbb.config import Config


def run_clean(cfg: Config, log=print) -> dict:
    src = cfg.ingested_dir
    teams = pd.read_parquet(src / "teams.parquet")
    games = pd.read_parquet(src / "games.parquet")
    box = pd.read_parquet(src / "team_box.parquet")

    clean, dropped = clean_games(games, teams, box)
    team_games = build_team_games(clean, box, teams)
    outliers = flag_outliers(team_games)

    out = cfg.clean_dir
    out.mkdir(parents=True, exist_ok=True)
    teams.to_parquet(out / "teams.parquet", index=False)
    clean.to_parquet(out / "games.parquet", index=False)
    team_games.to_parquet(out / "team_games.parquet", index=False)

    games_per_team = team_games.groupby("team_id").size()
    report = {
        "season": cfg.season,
        "games_in": len(games),
        "games_out": len(clean),
        "d1_vs_d1_games": int(clean["is_d1_game"].sum()),
        "games_vs_non_d1": int((~clean["is_d1_game"]).sum()),
        "team_game_rows": len(team_games),
        "games_per_team": {"min": int(games_per_team.min()), "median": float(games_per_team.median()),
                           "max": int(games_per_team.max())},
        "dropped": dropped,
        "flagged": {
            "no_box_score": clean.loc[~clean["has_box"], "game_id"].tolist(),
            "box_points_mismatch": clean.loc[clean["box_points_mismatch"], "game_id"].tolist(),
            "outlier_rows": outliers.to_dict("records"),
        },
    }
    (out / "clean_report.json").write_text(json.dumps(report, indent=2, default=str))

    log(f"Cleaned: {len(clean)} games ({report['d1_vs_d1_games']} D-I vs D-I), "
        f"{len(team_games)} team-game rows → {out}")
    log(f"  dropped {len(dropped)}; flagged {len(report['flagged']['no_box_score'])} without box score, "
        f"{len(report['flagged']['box_points_mismatch'])} with box/score mismatch, "
        f"{len(outliers)} outlier rows")
    return report
