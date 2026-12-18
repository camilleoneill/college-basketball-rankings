"""Phase 4 — Models.

Reads data/features/<season>/ and writes data/models/<season>/:

    power_ratings.parquet   adjusted offense/defense/margin (AdjO, AdjD, AdjEM), tempo and
                            four factors for every D-I team, with power rank
    game_resume.parquet     every team-game: opponent rank, quadrant, benchmark win
                            probability and WAB contribution
    rankings.parquet        all D-I teams in blended order (the Top 25 is the first 25 rows)
    model_info.json         league baselines, home-court edge, settings used, fit quality
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cbb.config import Config
from cbb.models.build import build_models
from cbb.models.predict import predict_margin, team_terms


def run_models(cfg: Config, log=print) -> pd.DataFrame:
    m = cfg.models
    feats = pd.read_parquet(cfg.features_dir / "team_game_features.parquet")
    season = pd.read_parquet(cfg.features_dir / "team_season.parquet")
    teams = sorted(season["team_id"])

    result = build_models(feats, season, m)
    ratings, eff, tempo = result.ratings, result.efficiency, result.tempo
    games, rankings, bench_em = result.games, result.rankings, result.benchmark_adj_em

    # How well the ratings explain this season's D-I margins (in-sample, so optimistic).
    d1 = feats[feats["opp_is_d1"] & feats["has_box"]]
    terms = {t: team_terms(eff, tempo, t) for t in teams}
    pred = np.array([predict_margin(eff, tempo, terms[a], terms[b], loc)
                     for a, b, loc in zip(d1["team_id"], d1["opponent_id"], d1["location"])])
    resid = d1["margin"].to_numpy() - pred
    avg_pace = tempo.intercept
    info = {
        "season": cfg.season,
        "as_of": str(pd.to_datetime(feats["game_date"]).max().date()),
        "settings": vars(m),
        "league_avg_efficiency": eff.intercept,
        "league_avg_tempo": avg_pace,
        "home_edge_points": 2 * eff.home * avg_pace / 100,
        "benchmark_adj_em": bench_em,
        "in_sample_margin_mae": float(np.mean(np.abs(resid))),
        "in_sample_margin_sd": float(np.std(resid)),
        "in_sample_winner_accuracy": float(np.mean((pred > 0) == (d1["margin"].to_numpy() > 0))),
    }

    out = cfg.models_dir
    out.mkdir(parents=True, exist_ok=True)
    ratings.to_parquet(out / "power_ratings.parquet", index=False)
    games.to_parquet(out / "game_resume.parquet", index=False)
    rankings.to_parquet(out / "rankings.parquet", index=False)
    (out / "model_info.json").write_text(json.dumps(info, indent=2, default=str))

    log(f"Models through {info['as_of']}: home edge {info['home_edge_points']:.1f} pts, "
        f"benchmark (#{m.resume_benchmark_rank}) AdjEM {bench_em:+.1f}, "
        f"in-sample margin error {info['in_sample_margin_mae']:.1f} pts → {out}")
    return rankings
