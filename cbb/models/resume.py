"""Phase 4c — Résumé: what each team has accomplished, given who it played and where.

Wins Above Benchmark (WAB)
    For every game, ask: how likely would a benchmark team (by default, a typical #25
    team) have been to win this same game, against this opponent, at this site?
        WAB = Σ (actual result − benchmark win probability)
    This one number handles quality wins AND quality losses:
      * road win at a top-10 team     → benchmark wins ~30%  → +0.70
      * road loss at a top-10 team    → benchmark wins ~30%  → −0.30 (a "quality loss")
      * home win over #300            → benchmark wins ~99%  → +0.01
      * home loss to #300             → benchmark wins ~99%  → −0.99 (a bad loss)

Quadrants (the NCAA's NET system, using this model's own power rank)
    Q1: home vs 1–30,    neutral vs 1–50,    away vs 1–75
    Q2: home vs 31–75,   neutral vs 51–100,  away vs 76–135
    Q3: home vs 76–160,  neutral vs 101–200, away vs 136–240
    Q4: everything else, including non-D-I opponents
"""
from __future__ import annotations

import pandas as pd

from cbb.models.predict import TeamTerms, benchmark_terms, predict_margin, team_terms, win_probability
from cbb.models.ratings import Fit

# Upper rank limit of Q1, Q2, Q3 by location.
QUADRANT_CUTOFFS = {"H": (30, 75, 160), "N": (50, 100, 200), "A": (75, 135, 240)}


def quadrant(opp_rank: float | None, location: str) -> int:
    if opp_rank is None or pd.isna(opp_rank):
        return 4
    for q, cutoff in enumerate(QUADRANT_CUTOFFS[location], start=1):
        if opp_rank <= cutoff:
            return q
    return 4


def game_resume(features: pd.DataFrame, ratings: pd.DataFrame, eff: Fit, tempo: Fit,
                benchmark_rank: int, margin_sd: float, non_d1_benchmark_win_prob: float) -> tuple[pd.DataFrame, float]:
    """Per-game résumé detail for every team-game. Returns (games, benchmark AdjEM)."""
    by_team = ratings.set_index("team_id")
    bench_em = float(by_team.sort_values("power_rank")["adj_em"].iloc[benchmark_rank - 1])
    bench = benchmark_terms(bench_em)

    # A vacated win is not an accomplishment, so it earns no résumé credit.
    g = features[features["counts_in_record"]]
    g = g[["game_id", "game_date", "team_id", "team_name", "opponent_id", "opponent_name",
           "opp_is_d1", "location", "conference_game", "points", "opp_points", "win", "margin"]].copy()
    g["opp_rank"] = g["opponent_id"].map(by_team["power_rank"])
    g["opp_adj_em"] = g["opponent_id"].map(by_team["adj_em"])
    g["quadrant"] = [quadrant(r, loc) for r, loc in zip(g["opp_rank"], g["location"])]

    terms: dict[str, TeamTerms] = {t: team_terms(eff, tempo, t) for t in by_team.index}
    bench_prob = []
    for opp, d1, loc in zip(g["opponent_id"], g["opp_is_d1"], g["location"]):
        if not d1 or opp not in terms:
            bench_prob.append(non_d1_benchmark_win_prob)
        else:
            bench_prob.append(win_probability(predict_margin(eff, tempo, bench, terms[opp], loc), margin_sd))
    g["benchmark_win_prob"] = bench_prob
    g["wab"] = g["win"].astype(float) - g["benchmark_win_prob"]
    return g, bench_em


def _describe(row) -> str:
    where = {"H": "vs", "A": "at", "N": "vs"}[row["location"]]
    site = " (N)" if row["location"] == "N" else ""
    rank = f"#{int(row['opp_rank'])} " if pd.notna(row["opp_rank"]) else ""
    result = "W" if row["win"] else "L"
    return f"{result} {int(row['points'])}-{int(row['opp_points'])} {where} {rank}{row['opponent_name'] or 'non-D-I'}{site}"


def team_resume(games: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """One row per team: WAB, quadrant records, schedule strength, best wins, worst losses."""
    rows = []
    for team_id, g in games.groupby("team_id"):
        row = {"team_id": team_id, "wab": g["wab"].sum(),
               "sos_adj_em": g.loc[g["opp_is_d1"], "opp_adj_em"].mean()}
        for q in (1, 2, 3, 4):
            qg = g[g["quadrant"] == q]
            row[f"q{q}_w"], row[f"q{q}_l"] = int(qg["win"].sum()), int((~qg["win"]).sum())
        wins = g[g["win"]].sort_values("benchmark_win_prob")             # hardest first
        losses = g[~g["win"]].sort_values("benchmark_win_prob", ascending=False)  # worst first
        row["best_wins"] = "; ".join(_describe(r) for _, r in wins.head(top_n).iterrows())
        row["worst_losses"] = "; ".join(_describe(r) for _, r in losses.head(top_n).iterrows())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["resume_rank"] = out["wab"].rank(ascending=False, method="first").astype(int)
    return out
