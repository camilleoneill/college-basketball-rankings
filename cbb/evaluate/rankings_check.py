"""Phase 5 — How the RANKING behaves, not just the predictions.

  * Weekly rankings: the full ranking as it would have looked at each past Sunday.
  * Stability: how much the Top 25 churns week to week.
  * Predictive value: in the following week's games, how often did the team rated higher
    by each measure (résumé, power, blended score) win? This shows what the résumé
    weight costs or gains in "predicting the future".
  * Blend-weight sensitivity: how the current Top 25 changes at other résumé weights.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd

from cbb.config import ModelsConfig
from cbb.evaluate.backtest import future_games, snapshot
from cbb.models.blend import blend

MEASURES = {"score": "blended score", "wab": "résumé (WAB)", "adj_em": "power (AdjEM)"}


def weekly_rankings(team_games, cutoffs, half_life, m: ModelsConfig) -> pd.DataFrame:
    frames = []
    for cutoff in cutoffs:
        _, result = snapshot(team_games, cutoff, half_life, m)
        r = result.rankings[["rank", "team_id", "team_name", "score", "wab", "adj_em", "resume_rank", "power_rank"]]
        frames.append(r.assign(cutoff=cutoff))
    return pd.concat(frames, ignore_index=True)


def top25_stability(weekly: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    rows = []
    cutoffs = sorted(weekly["cutoff"].unique())
    for prev, cur in zip(cutoffs, cutoffs[1:]):
        a = weekly[weekly["cutoff"] == prev].set_index("team_id")["rank"]
        b = weekly[weekly["cutoff"] == cur].set_index("team_id")["rank"]
        top_a, top_b = set(a[a <= top].index), set(b[b <= top].index)
        stayed = top_a & top_b
        rows.append({
            "week_of": cur,
            "new_in_top25": len(top_b - top_a),
            "avg_rank_change_of_holdovers": float((a[list(stayed)] - b[list(stayed)]).abs().mean()) if stayed else None,
        })
    return pd.DataFrame(rows)


def pairwise_accuracy(weekly: pd.DataFrame, games: pd.DataFrame, lines: pd.DataFrame,
                      horizon_days: int = 7, top_only: int | None = None) -> pd.DataFrame:
    """Share of next-week games won by the team rated higher on each measure.

    top_only=N limits to games where at least one team was in that week's top N.
    Home court is ignored, equally for every measure, so the comparison is fair.
    """
    rows = []
    for cutoff, wk in weekly.groupby("cutoff"):
        vals = wk.set_index("team_id")
        fut = future_games(games, lines, cutoff, cutoff + timedelta(days=horizon_days))
        fut = fut[fut["home_id"].isin(vals.index) & fut["away_id"].isin(vals.index)]
        if top_only:
            in_top = set(vals.index[vals["rank"] <= top_only])
            fut = fut[fut["home_id"].isin(in_top) | fut["away_id"].isin(in_top)]
        home_won = fut["actual_margin"] > 0
        for col in MEASURES:
            diff = fut["home_id"].map(vals[col]).to_numpy() - fut["away_id"].map(vals[col]).to_numpy()
            decided = diff != 0
            correct = ((diff > 0) == home_won.to_numpy())[decided]
            rows.append({"cutoff": cutoff, "measure": col, "games": int(decided.sum()), "correct": int(correct.sum())})
    df = pd.DataFrame(rows).groupby("measure")[["games", "correct"]].sum()
    df["accuracy"] = df["correct"] / df["games"]
    df["label"] = df.index.map(MEASURES)
    return df.reset_index().sort_values("accuracy", ascending=False)


def weight_sensitivity(result, season: pd.DataFrame, weights: list[float], baseline: float,
                       top: int = 25) -> pd.DataFrame:
    """For each résumé weight: who enters/leaves the Top 25 vs the current setting."""
    base = blend(result.ratings, result.resume, season, baseline)
    base_top = list(base["team_name"].head(top))
    rows = []
    for w in weights:
        r = blend(result.ratings, result.resume, season, w)
        top_w = list(r["team_name"].head(top))
        rows.append({
            "resume_weight": w,
            "top_5": ", ".join(top_w[:5]),
            "joins_top25": ", ".join(t for t in top_w if t not in base_top) or "—",
            "leaves_top25": ", ".join(t for t in base_top if t not in top_w) or "—",
        })
    return pd.DataFrame(rows)
