"""Phase 3 feature calculations. Pure functions on DataFrames.

Everything here is RAW: what a team did, not yet adjusted for who it played.
Opponent adjustment happens in Phase 4, which is where a 110 offensive rating
against a top defense gets credited more than 110 against a weak one.

Definitions (Dean Oliver's four factors, as used by KenPom/Torvik):
    possessions = FGA − OREB + TOV + 0.475 × FTA, averaged over both teams
    eFG%        = (FGM + 0.5 × 3PM) / FGA                  shooting
    TOV%        = TOV / possessions                         ball security
    ORB%        = OREB / (OREB + opponent DREB)             second chances
    FT rate     = FTA / FGA                                 getting to the line
Each factor is computed for the offense and, from the opponent's box, for the defense.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

FT_POSSESSION_WEIGHT = 0.475

# Factor name -> True if higher is better for the OFFENSE.
FOUR_FACTORS = {"efg": True, "tov_pct": False, "orb_pct": True, "ftr": True}


def _div(num, den):
    """Division that gives NaN instead of inf/errors when the denominator is 0 or missing."""
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    return (num / den.where(den != 0)).astype(float)


def possessions(fga, oreb, tov, fta):
    return fga - oreb + tov + FT_POSSESSION_WEIGHT * fta


def add_game_features(team_games: pd.DataFrame, as_of: date, half_life_days: float | None = None) -> pd.DataFrame:
    """Add per-game possessions, efficiency, four factors (offense and defense) and recency weight."""
    tg = team_games.copy()
    num_cols = [c for c in tg.columns if c.startswith(("fg", "ft", "opp_fg", "opp_ft"))
                or c in ("oreb", "dreb", "tov", "opp_oreb", "opp_dreb", "opp_tov")]
    for c in num_cols:  # missing box scores arrive as pd.NA; make them NaN floats
        tg[c] = pd.to_numeric(tg[c], errors="coerce").astype(float)

    team_poss = possessions(tg["fga"], tg["oreb"], tg["tov"], tg["fta"])
    opp_poss = possessions(tg["opp_fga"], tg["opp_oreb"], tg["opp_tov"], tg["opp_fta"])
    tg["possessions"] = (team_poss + opp_poss) / 2
    tg["tempo"] = tg["possessions"] * 40 / tg["minutes"]  # possessions per 40 minutes

    tg["off_eff"] = 100 * _div(tg["points"], tg["possessions"])
    tg["def_eff"] = 100 * _div(tg["opp_points"], tg["possessions"])
    tg["net_eff"] = tg["off_eff"] - tg["def_eff"]

    # Offense
    tg["efg"] = _div(tg["fgm"] + 0.5 * tg["fg3m"], tg["fga"])
    tg["tov_pct"] = _div(tg["tov"], tg["possessions"])
    tg["orb_pct"] = _div(tg["oreb"], tg["oreb"] + tg["opp_dreb"])
    tg["ftr"] = _div(tg["fta"], tg["fga"])
    # Defense (what the opponent did against this team)
    tg["opp_efg"] = _div(tg["opp_fgm"] + 0.5 * tg["opp_fg3m"], tg["opp_fga"])
    tg["opp_tov_pct"] = _div(tg["opp_tov"], tg["possessions"])
    tg["opp_orb_pct"] = _div(tg["opp_oreb"], tg["opp_oreb"] + tg["dreb"])
    tg["opp_ftr"] = _div(tg["opp_fta"], tg["opp_fga"])
    # Shooting detail
    tg["fg2_pct"] = _div(tg["fgm"] - tg["fg3m"], tg["fga"] - tg["fg3a"])
    tg["fg3_pct"] = _div(tg["fg3m"], tg["fg3a"])
    tg["fg3a_rate"] = _div(tg["fg3a"], tg["fga"])
    tg["ft_pct"] = _div(tg["ftm"], tg["fta"])

    days_ago = (pd.Timestamp(as_of) - pd.to_datetime(tg["game_date"])).dt.days
    tg["days_ago"] = days_ago
    tg["recency_weight"] = 1.0 if not half_life_days else np.power(0.5, days_ago / half_life_days)
    return tg


def _factor_totals(df: pd.DataFrame) -> dict:
    """Four factors and efficiency from summed counts (not an average of per-game ratios)."""
    s = df.sum(numeric_only=True)
    poss = s["possessions"]

    def d(num, den):
        return float(num) / float(den) if den else np.nan

    return {
        "possessions": poss,
        "off_eff": 100 * d(s["points"], poss),
        "def_eff": 100 * d(s["opp_points"], poss),
        "efg": d(s["fgm"] + 0.5 * s["fg3m"], s["fga"]),
        "tov_pct": d(s["tov"], poss),
        "orb_pct": d(s["oreb"], s["oreb"] + s["opp_dreb"]),
        "ftr": d(s["fta"], s["fga"]),
        "opp_efg": d(s["opp_fgm"] + 0.5 * s["opp_fg3m"], s["opp_fga"]),
        "opp_tov_pct": d(s["opp_tov"], poss),
        "opp_orb_pct": d(s["opp_oreb"], s["opp_oreb"] + s["dreb"]),
        "opp_ftr": d(s["opp_fta"], s["opp_fga"]),
        "fg2_pct": d(s["fgm"] - s["fg3m"], s["fga"] - s["fg3a"]),
        "fg3_pct": d(s["fg3m"], s["fg3a"]),
        "fg3a_rate": d(s["fg3a"], s["fga"]),
        "ft_pct": d(s["ftm"], s["fta"]),
    }


def team_season(features: pd.DataFrame) -> pd.DataFrame:
    """One row per team: record, raw efficiency, tempo and four factors.

    Records use every game that officially counts (a vacated win doesn't). Stats use
    only D-I opponents with a box score, so a blowout of a non-D-I school doesn't
    inflate a team's numbers.
    """
    rows = []
    for team_id, g in features.groupby("team_id"):
        stat_games = g[g["opp_is_d1"] & g["has_box"]]
        counted = g[g["counts_in_record"]]  # vacated games count for stats, not records
        d1 = counted[counted["opp_is_d1"]]
        row = {
            "team_id": team_id,
            "team_name": g["team_name"].iloc[0],
            "conference": g["conference"].iloc[0],
            "games": len(counted),
            "wins": int(counted["win"].sum()),
            "losses": int((~counted["win"]).sum()),
            "d1_wins": int(d1["win"].sum()),
            "d1_losses": int((~d1["win"]).sum()),
            "home_games": int((g["location"] == "H").sum()),
            "away_games": int((g["location"] == "A").sum()),
            "neutral_games": int((g["location"] == "N").sum()),
            "stat_games": len(stat_games),
            "avg_margin_d1": d1["margin"].mean(),
            "last_game": g["game_date"].max(),
        }
        if len(stat_games):
            row.update(_factor_totals(stat_games))
            row["tempo"] = (stat_games["possessions"] * 40 / stat_games["minutes"]).mean()
            row["net_eff"] = row["off_eff"] - row["def_eff"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("team_name").reset_index(drop=True)


def league_averages(features: pd.DataFrame) -> dict:
    """D-I vs D-I averages: the baseline that opponent adjustment and the model start from."""
    d1 = features[features["opp_is_d1"] & features["has_box"]]
    totals = _factor_totals(d1)
    totals.pop("possessions")
    return {
        "team_games": len(d1),
        "tempo": float((d1["possessions"] * 40 / d1["minutes"]).mean()),
        **{k: float(v) for k, v in totals.items()},
        "home_win_pct": float(d1.loc[d1["location"] == "H", "win"].mean()),
        "home_margin": float(d1.loc[d1["location"] == "H", "margin"].mean()),
    }


def add_percentiles(season: pd.DataFrame) -> pd.DataFrame:
    """Percentile (0–100) of each raw stat among D-I teams; 100 is 'best' (for tempo: fastest)."""
    out = season.copy()
    better_high = {"off_eff": True, "def_eff": False, "net_eff": True, "tempo": True}
    for factor, off_high in FOUR_FACTORS.items():
        better_high[factor] = off_high
        better_high[f"opp_{factor}"] = not off_high  # forcing a bad opponent number is good defense
    for col, high in better_high.items():
        if col in out:
            out[f"{col}_pctile"] = (out[col].rank(pct=True, ascending=high) * 100).round(0)
    return out
