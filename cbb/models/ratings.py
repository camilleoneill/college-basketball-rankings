"""Phase 4a — Opponent-adjusted power ratings (ridge regression).

For every D-I vs D-I game, each team's offense faces the other team's defense:

    stat(team offense vs opp defense) = league avg + O[team] + D[opp] + home × location

location is +1 at home, −1 away, 0 neutral. Fitting all games at once credits a team
for who it played: scoring 110 per 100 against an elite defense raises O more than
110 against a weak one. Ridge regression shrinks every team toward average, which
keeps early-season ratings from swinging wildly on a few games.

The same model is fit for efficiency (the power rating) and for each of the four
factors; tempo uses one shared pace term per team, since both teams set the pace.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LOCATION_SIGN = {"H": 1.0, "A": -1.0, "N": 0.0}


@dataclass
class Fit:
    intercept: float
    home: float  # per-team effect of playing at home (an away team gets −home)
    offense: pd.Series  # by team_id
    defense: pd.Series  # by team_id (empty for shared/tempo fits)


def fit_ridge(rows: pd.DataFrame, target: str, teams: list[str], lam: float,
              weights: pd.Series | None = None, shared: bool = False, use_home: bool = True) -> Fit:
    """Weighted ridge regression of `target` on team offense, opponent defense and location.

    rows needs team_id, opponent_id, location and the target column.
    shared=True fits one term per team for both sides (used for tempo).
    Intercept and home terms are not penalized.
    """
    rows = rows[rows[target].notna()]
    idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_fixed = 2  # intercept, home
    n_params = n_fixed + (n_teams if shared else 2 * n_teams)

    X = np.zeros((len(rows), n_params))
    X[:, 0] = 1.0
    if use_home:
        X[:, 1] = rows["location"].map(LOCATION_SIGN).to_numpy()
    r = np.arange(len(rows))
    ti = rows["team_id"].map(idx).to_numpy()
    oi = rows["opponent_id"].map(idx).to_numpy()
    X[r, n_fixed + ti] += 1.0
    X[r, n_fixed + (oi if shared else n_teams + oi)] += 1.0

    y = rows[target].to_numpy(dtype=float)
    w = np.ones(len(rows)) if weights is None else weights.loc[rows.index].to_numpy(dtype=float)

    penalty = np.full(n_params, lam)
    penalty[:n_fixed] = 0.0
    if not use_home:
        penalty[1] = 1.0  # column is all zeros; keep the system solvable
    XtW = X.T * w
    beta = np.linalg.solve(XtW @ X + np.diag(penalty), XtW @ y)

    off = pd.Series(beta[n_fixed:n_fixed + n_teams], index=teams)
    dfn = pd.Series(dtype=float) if shared else pd.Series(beta[n_fixed + n_teams:], index=teams)
    return Fit(intercept=float(beta[0]), home=float(beta[1]) if use_home else 0.0, offense=off, defense=dfn)


# Four factors to opponent-adjust -> True if higher is better for the offense.
ADJUSTED_FACTORS = {"efg": True, "tov_pct": False, "orb_pct": True, "ftr": True}


def power_ratings(features: pd.DataFrame, teams: list[str], lam: float, use_recency: bool = True,
                  factors: bool = True) -> tuple[pd.DataFrame, dict]:
    """Adjusted efficiency, tempo and four factors for every D-I team.

    Returns (ratings, fits) where ratings has one row per team and fits holds the raw
    model terms needed for predictions.
    """
    games = features[features["opp_is_d1"] & features["has_box"]].copy()
    # Weight by possessions (a 75-possession game says more than a 60) and recency.
    weights = games["possessions"] / games["possessions"].mean()
    if use_recency and "recency_weight" in games:
        weights = weights * games["recency_weight"]

    eff = fit_ridge(games, "off_eff", teams, lam, weights)
    tempo = fit_ridge(games, "tempo", teams, lam, weights, shared=True, use_home=False)

    out = pd.DataFrame(index=pd.Index(teams, name="team_id"))
    out["adj_o"] = eff.intercept + eff.offense
    out["adj_d"] = eff.intercept + eff.defense
    out["adj_em"] = out["adj_o"] - out["adj_d"]
    out["adj_tempo"] = tempo.intercept + tempo.offense  # vs an average-pace opponent (term 0)

    for factor in (ADJUSTED_FACTORS if factors else ()):  # skipped in backtests for speed
        f = fit_ridge(games, factor, teams, lam, weights)
        out[f"adj_{factor}"] = f.intercept + f.offense          # what the offense does
        out[f"adj_opp_{factor}"] = f.intercept + f.defense      # what the defense allows

    out["power_rank"] = out["adj_em"].rank(ascending=False, method="first").astype(int)
    return out.reset_index(), {"efficiency": eff, "tempo": tempo}
