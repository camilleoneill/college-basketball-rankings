"""Phase 4b — Predict a game from the power-rating model terms.

    expected pace    = tempo avg + T[a] + T[b]
    a's efficiency   = eff avg + O[a] + D[b] + home × loc
    b's efficiency   = eff avg + O[b] + D[a] − home × loc
    predicted margin = (a's efficiency − b's efficiency) × pace / 100
    win probability  = Normal CDF(margin / margin_sd)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from cbb.models.ratings import LOCATION_SIGN, Fit


@dataclass(frozen=True)
class TeamTerms:
    """One team's model terms. A hypothetical benchmark team can be built directly."""
    off: float
    dfn: float
    pace: float = 0.0


def team_terms(eff: Fit, tempo: Fit, team_id: str) -> TeamTerms:
    return TeamTerms(float(eff.offense[team_id]), float(eff.defense[team_id]), float(tempo.offense[team_id]))


def benchmark_terms(adj_em_gap: float) -> TeamTerms:
    """An average-pace team whose AdjEM is `adj_em_gap` above the D-I average."""
    return TeamTerms(off=adj_em_gap / 2, dfn=-adj_em_gap / 2, pace=0.0)


def predict_margin(eff: Fit, tempo: Fit, a: TeamTerms, b: TeamTerms, location: str) -> float:
    """Predicted points margin for team a; location is a's: 'H', 'A' or 'N'."""
    loc = LOCATION_SIGN[location]
    pace = tempo.intercept + a.pace + b.pace
    eff_a = eff.intercept + a.off + b.dfn + eff.home * loc
    eff_b = eff.intercept + b.off + a.dfn - eff.home * loc
    return (eff_a - eff_b) * pace / 100


def win_probability(margin: float, margin_sd: float) -> float:
    return 0.5 * (1 + math.erf(margin / (margin_sd * math.sqrt(2))))
