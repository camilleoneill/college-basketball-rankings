"""Phase 2 cleaning rules. Pure functions on DataFrames: no files, no network.

Decisions (each one is reported in clean_report.json):
  * Only finished games are kept; postponed/canceled games are dropped.
  * The official final score is the truth for points, wins and margins. If box-score
    shooting doesn't add up to it, the game is kept and flagged (box_points_mismatch).
  * A finished game with no box score still counts for wins/losses (has_box=False)
    but can't be used for per-possession stats.
  * Games against non-Division I opponents are kept and flagged (opp_is_d1=False).
    Later phases decide whether they count.
  * Every team is identified by ESPN's team_id, so no name matching is needed.
"""
from __future__ import annotations

import pandas as pd

BOX_STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
             "ast", "stl", "blk", "tov", "pf"]

# Possessions per team per 40 minutes outside this range are almost certainly bad data.
POSSESSIONS_PER_40_RANGE = (45, 100)


def clean_games(games: pd.DataFrame, teams: pd.DataFrame, box: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """One row per finished game, with data-quality flags. Returns (games, dropped)."""
    dropped: list[dict] = []
    g = games.copy()

    dupes = g["game_id"].duplicated(keep="last")
    for gid in g.loc[dupes, "game_id"]:
        dropped.append({"game_id": gid, "reason": "duplicate game id"})
    g = g[~dupes]

    unfinished = ~g["completed"]
    for _, r in g[unfinished].iterrows():
        dropped.append({"game_id": r["game_id"], "reason": f"not played ({r['status']})",
                        "game": f"{r['away_name']} at {r['home_name']}", "date": str(r["game_date"])})
    g = g[~unfinished]

    no_score = g["home_score"].isna() | g["away_score"].isna()
    for gid in g.loc[no_score, "game_id"]:
        dropped.append({"game_id": gid, "reason": "finished but no final score"})
    g = g[~no_score].copy()

    d1 = set(teams["team_id"])
    g["home_is_d1"] = g["home_id"].isin(d1)
    g["away_is_d1"] = g["away_id"].isin(d1)
    g["is_d1_game"] = g["home_is_d1"] & g["away_is_d1"]

    for col in ("home_score", "away_score"):
        g[col] = g[col].astype(int)
    g["num_ot"] = g["num_ot"].fillna(0).astype(int)
    g["minutes"] = 40 + 5 * g["num_ot"]

    rows_per_game = box.groupby("game_id").size()
    g["has_box"] = g["game_id"].map(rows_per_game).eq(2)

    calc = box.assign(calc_pts=2 * box["fgm"] + box["fg3m"] + box["ftm"])
    mismatched = set(calc.loc[calc["calc_pts"] != calc["points"], "game_id"])
    g["box_points_mismatch"] = g["game_id"].isin(mismatched)

    cols = ["game_id", "season", "season_type", "game_date", "start_time_utc", "neutral_site",
            "conference_game", "home_id", "away_id", "home_score", "away_score", "num_ot", "minutes",
            "home_is_d1", "away_is_d1", "is_d1_game", "has_box", "box_points_mismatch", "venue", "event_note"]
    return g[cols].sort_values(["game_date", "game_id"]).reset_index(drop=True), dropped


def build_team_games(games: pd.DataFrame, box: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game (one from each team's point of view), D-I teams only.

    Each row carries the team's box score and the opponent's (prefixed opp_), which is
    exactly what the four factors and efficiency need.
    """
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        s = games.rename(columns={
            f"{side}_id": "team_id", f"{other}_id": "opponent_id",
            f"{side}_score": "points", f"{other}_score": "opp_points",
            f"{side}_is_d1": "team_is_d1", f"{other}_is_d1": "opp_is_d1",
        })
        s["location"] = side[0].upper()  # "H" or "A"; neutral-site games become "N" below
        sides.append(s[["game_id", "season", "season_type", "game_date", "neutral_site", "conference_game",
                        "team_id", "opponent_id", "location", "points", "opp_points", "num_ot", "minutes",
                        "team_is_d1", "opp_is_d1", "has_box", "box_points_mismatch"]])
    tg = pd.concat(sides, ignore_index=True)
    tg.loc[tg["neutral_site"], "location"] = "N"
    tg = tg[tg["team_is_d1"]].drop(columns=["team_is_d1", "neutral_site"])

    tg["win"] = tg["points"] > tg["opp_points"]
    tg["margin"] = tg["points"] - tg["opp_points"]
    tg["counts_in_record"] = True  # the verify phase clears this for vacated games

    stats = box[["game_id", "team_id"] + BOX_STATS]
    tg = tg.merge(stats, on=["game_id", "team_id"], how="left")
    opp = stats.rename(columns={"team_id": "opponent_id", **{c: f"opp_{c}" for c in BOX_STATS}})
    tg = tg.merge(opp, on=["game_id", "opponent_id"], how="left")

    # Box stats only make sense when both sides are present.
    no_box = ~tg["has_box"]
    tg.loc[no_box, BOX_STATS + [f"opp_{c}" for c in BOX_STATS]] = pd.NA

    names = teams.set_index("team_id")
    tg["team_name"] = tg["team_id"].map(names["short_name"])
    tg["conference"] = tg["team_id"].map(names["conference_short"])
    tg["opponent_name"] = tg["opponent_id"].map(names["short_name"])
    tg["opp_conference"] = tg["opponent_id"].map(names["conference_short"])

    front = ["game_id", "season", "season_type", "game_date", "team_id", "team_name", "conference",
             "opponent_id", "opponent_name", "opp_conference", "opp_is_d1", "location", "conference_game",
             "points", "opp_points", "win", "margin", "num_ot", "minutes", "has_box", "box_points_mismatch"]
    rest = [c for c in tg.columns if c not in front]
    return tg[front + rest].sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)


def flag_outliers(team_games: pd.DataFrame) -> pd.DataFrame:
    """Rows with implausible pace or negative stats. Flagged for review, not dropped."""
    tg = team_games[team_games["has_box"]]
    poss = tg["fga"] - tg["oreb"] + tg["tov"] + 0.475 * tg["fta"]
    per40 = poss * 40 / tg["minutes"]
    lo, hi = POSSESSIONS_PER_40_RANGE
    stat_cols = [c for c in BOX_STATS + [f"opp_{c}" for c in BOX_STATS] if c in tg]
    negative = (tg[stat_cols] < 0).any(axis=1)
    bad = tg[(per40 < lo) | (per40 > hi) | negative | (tg["fgm"] > tg["fga"]) | (tg["fg3m"] > tg["fg3a"])]
    return bad[["game_id", "team_id", "team_name", "opponent_name"]]
