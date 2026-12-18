"""Run every Phase 4 model on a set of features, in memory (no files).

Used by the weekly pipeline and by the Phase 5 backtest, which refits the models as of
many past dates to see how they would have done.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cbb.config import ModelsConfig
from cbb.models.blend import blend
from cbb.models.ratings import Fit, power_ratings
from cbb.models.resume import game_resume, team_resume


@dataclass
class ModelResult:
    ratings: pd.DataFrame
    efficiency: Fit
    tempo: Fit
    games: pd.DataFrame | None = None
    resume: pd.DataFrame | None = None
    rankings: pd.DataFrame | None = None
    benchmark_adj_em: float | None = None


def build_models(feats: pd.DataFrame, season: pd.DataFrame, m: ModelsConfig,
                 ratings_only: bool = False) -> ModelResult:
    """Power ratings, then (unless ratings_only) résumé and the blended ranking."""
    teams = sorted(season["team_id"])
    ratings, fits = power_ratings(feats, teams, m.ridge_lambda, use_recency=True, factors=not ratings_only)
    result = ModelResult(ratings=ratings, efficiency=fits["efficiency"], tempo=fits["tempo"])
    if ratings_only:
        return result

    result.games, result.benchmark_adj_em = game_resume(
        feats, ratings, result.efficiency, result.tempo,
        m.resume_benchmark_rank, m.margin_sd, m.non_d1_benchmark_win_prob)
    result.resume = team_resume(result.games)
    result.rankings = blend(ratings, result.resume, season, m.resume_weight)
    return result
