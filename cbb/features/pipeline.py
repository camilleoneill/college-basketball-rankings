"""Phase 3 — Features.

Reads data/clean/<season>/team_games.parquet and writes data/features/<season>/:

    team_game_features.parquet  every team-game row plus possessions, tempo, efficiency,
                                four factors (offense + defense) and a recency weight
    team_season.parquet         one row per D-I team: record, raw season efficiency,
                                tempo, four factors and percentiles
    league_averages.json        D-I baselines (used by the Phase 4 models)
"""
from __future__ import annotations

import json

import pandas as pd

from cbb.config import Config
from cbb.features.features import add_game_features, add_percentiles, league_averages, team_season


def run_features(cfg: Config, log=print) -> dict:
    team_games = pd.read_parquet(cfg.clean_dir / "team_games.parquet")
    as_of = pd.to_datetime(team_games["game_date"]).max().date()

    feats = add_game_features(team_games, as_of, cfg.features.recency_half_life_days)
    season = add_percentiles(team_season(feats))
    league = {"season": cfg.season, "as_of": as_of.isoformat(), **league_averages(feats)}

    out = cfg.features_dir
    out.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out / "team_game_features.parquet", index=False)
    season.to_parquet(out / "team_season.parquet", index=False)
    (out / "league_averages.json").write_text(json.dumps(league, indent=2))

    log(f"Features through {as_of}: {len(feats)} team-games, {len(season)} teams → {out}")
    log(f"  D-I averages: tempo {league['tempo']:.1f}, {league['off_eff']:.1f} pts/100, "
        f"eFG {league['efg']:.3f}, TOV {league['tov_pct']:.3f}, ORB {league['orb_pct']:.3f}, "
        f"FTR {league['ftr']:.3f}, home teams win {league['home_win_pct']:.0%} by {league['home_margin']:+.1f}")
    return league
