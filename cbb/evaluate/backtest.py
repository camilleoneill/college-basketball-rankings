"""Phase 5 — Walk-forward backtest.

The honest way to judge a prediction model is to only ever let it see the past. For each
weekly cutoff (a Sunday), the whole model is refit using games up to that day, then
asked to predict the following week's games, exactly as it would have been used live.
Scores are pooled across all weeks.

Metrics
    MAE / RMSE      average miss on the final margin, in points (lower is better)
    winner accuracy share of games where the predicted favorite won
    log loss/Brier  quality of the win probabilities (lower is better)
    Vegas MAE       the closing betting line's miss on the same games: the bar to beat
"""
from __future__ import annotations

import itertools
import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from cbb.config import ModelsConfig
from cbb.features.features import add_game_features, team_season
from cbb.models.build import ModelResult, build_models
from cbb.models.predict import predict_margin, team_terms, win_probability


def weekly_cutoffs(first_game: date, last_game: date, min_days: int = 14, weekday: int = 6) -> list[date]:
    """Sundays (weekday 6) from `min_days` after the first game, with games still to come."""
    d = first_game + timedelta(days=min_days)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    out = []
    while d < last_game:
        out.append(d)
        d += timedelta(days=7)
    return out


def snapshot(team_games: pd.DataFrame, cutoff: date, half_life: float | None, m: ModelsConfig,
             ratings_only: bool = False) -> tuple[pd.DataFrame, ModelResult]:
    """Fit the models using only games on or before `cutoff`. Returns (season table, models)."""
    past = team_games[pd.to_datetime(team_games["game_date"]).dt.date <= cutoff]
    feats = add_game_features(past, cutoff, half_life)
    season = team_season(feats)
    return season, build_models(feats, season, m, ratings_only=ratings_only)


def future_games(games: pd.DataFrame, lines: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """D-I vs D-I games played after `start` and on or before `end`, with the closing line."""
    d = pd.to_datetime(games["game_date"]).dt.date
    g = games[games["is_d1_game"] & (d > start) & (d <= end)]
    g = g[["game_id", "game_date", "home_id", "away_id", "neutral_site", "home_score", "away_score"]]
    g = g.merge(lines[["game_id", "home_spread_close"]], on="game_id", how="left")
    g["actual_margin"] = g["home_score"] - g["away_score"]
    return g


def predict_games(result: ModelResult, games: pd.DataFrame, margin_sd: float) -> pd.DataFrame:
    """Predicted home margin and home win probability for each game."""
    eff, tempo = result.efficiency, result.tempo
    known = set(eff.offense.index)
    preds = []
    for h, a, neutral in zip(games["home_id"], games["away_id"], games["neutral_site"]):
        if h in known and a in known:
            preds.append(predict_margin(eff, tempo, team_terms(eff, tempo, h), team_terms(eff, tempo, a),
                                        "N" if neutral else "H"))
        else:
            preds.append(np.nan)
    out = games.copy()
    out["pred_margin"] = preds
    out["pred_home_win_prob"] = [win_probability(p, margin_sd) if pd.notna(p) else np.nan for p in preds]
    return out


def walk_forward(team_games, games, lines, cutoffs, half_life, m, horizon_days=7) -> pd.DataFrame:
    folds = []
    for cutoff in cutoffs:
        _, result = snapshot(team_games, cutoff, half_life, m, ratings_only=True)
        fut = future_games(games, lines, cutoff, cutoff + timedelta(days=horizon_days))
        folds.append(predict_games(result, fut, m.margin_sd).assign(cutoff=cutoff))
    return pd.concat(folds, ignore_index=True) if folds else pd.DataFrame()


def score(preds: pd.DataFrame) -> dict:
    p = preds.dropna(subset=["pred_margin"])
    err = p["actual_margin"] - p["pred_margin"]
    home_won = (p["actual_margin"] > 0).astype(float)
    prob = p["pred_home_win_prob"].clip(1e-6, 1 - 1e-6)
    lined = p[p["home_spread_close"].notna()]
    vegas_pred = -lined["home_spread_close"]  # spread is from the home view: −5 = home by 5
    return {
        "games": len(p),
        "mae": float(err.abs().mean()),
        "rmse": float(math.sqrt((err ** 2).mean())),
        "winner_accuracy": float(((p["pred_margin"] > 0) == (p["actual_margin"] > 0)).mean()),
        "log_loss": float(-(home_won * np.log(prob) + (1 - home_won) * np.log(1 - prob)).mean()),
        "brier": float(((prob - home_won) ** 2).mean()),
        "games_with_line": len(lined),
        "model_mae_lined": float((lined["actual_margin"] - lined["pred_margin"]).abs().mean()),
        "vegas_mae": float((lined["actual_margin"] - vegas_pred).abs().mean()),
        "vegas_winner_accuracy": float(((vegas_pred > 0) == (lined["actual_margin"] > 0)).mean()),
    }


def grid_search(team_games, games, lines, cutoffs, m: ModelsConfig,
                lambdas: list[float], half_lives: list[float | None]) -> pd.DataFrame:
    """Score every (shrinkage, recency) combination. Sorted best (lowest MAE) first."""
    rows = []
    for lam, hl in itertools.product(lambdas, half_lives):
        preds = walk_forward(team_games, games, lines, cutoffs, hl, replace(m, ridge_lambda=lam))
        rows.append({"ridge_lambda": lam, "recency_half_life_days": hl, **score(preds)})
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def fitted_margin_sd(preds: pd.DataFrame, recent_weeks: int | None = None) -> float:
    """The margin spread that best fits out-of-sample misses (normal model: the RMSE).

    recent_weeks limits it to the last N backtest weeks: the model's misses shrink as the
    season goes on, and today's win probabilities should reflect today's accuracy.
    """
    if recent_weeks:
        keep = sorted(preds["cutoff"].unique())[-recent_weeks:]
        preds = preds[preds["cutoff"].isin(keep)]
    err = (preds["actual_margin"] - preds["pred_margin"]).dropna()
    return float(math.sqrt((err ** 2).mean()))
