"""Phase 4d — Blend résumé and power into one ranking.

    score = w × z(WAB) + (1 − w) × z(AdjEM)

z() converts each measure to standard deviations from the D-I average, so the two are
on the same scale. w (config: resume_weight) is how much "what they've done" counts
versus "how good they are". Ties are broken by power rating.
"""
from __future__ import annotations

import pandas as pd


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def blend(ratings: pd.DataFrame, resume: pd.DataFrame, season: pd.DataFrame, resume_weight: float) -> pd.DataFrame:
    df = ratings.merge(resume, on="team_id").merge(
        season[["team_id", "team_name", "conference", "wins", "losses", "d1_wins", "d1_losses"]], on="team_id")
    df["resume_z"] = zscore(df["wab"])
    df["power_z"] = zscore(df["adj_em"])
    df["score"] = resume_weight * df["resume_z"] + (1 - resume_weight) * df["power_z"]
    df = df.sort_values(["score", "adj_em"], ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    front = ["rank", "team_id", "team_name", "conference", "wins", "losses", "score", "resume_rank", "wab",
             "power_rank", "adj_em", "adj_o", "adj_d", "adj_tempo", "sos_adj_em",
             "q1_w", "q1_l", "q2_w", "q2_l", "q3_w", "q3_l", "q4_w", "q4_l", "best_wins", "worst_losses"]
    front = [c for c in front if c in df]
    return df[front + [c for c in df.columns if c not in front]]
