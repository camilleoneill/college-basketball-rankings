"""Data-quality checks on the ingested tables.

Problems are reported, not fixed: fixing is the cleaning phase's job. Each issue
says which game or team it concerns so it can be looked up.
"""
from __future__ import annotations

import pandas as pd


def validate(teams: pd.DataFrame, games: pd.DataFrame, box: pd.DataFrame) -> list[dict]:
    issues: list[dict] = []

    def add(check: str, detail: str, ids=None):
        ids = [] if ids is None else sorted({str(i) for i in ids})
        issues.append({"check": check, "detail": detail, "ids": ids[:50]})

    # Teams
    if not 340 <= len(teams) <= 380:
        add("team_count", f"{len(teams)} Division I teams (expected ~365)")
    if "conference" in teams:
        no_conf = teams["team_id"][teams["conference"].isna()]
        if len(no_conf):
            add("team_without_conference", f"{len(no_conf)} D-I teams have no conference", no_conf)
    dup_teams = teams["team_id"][teams["team_id"].duplicated()]
    if len(dup_teams):
        add("duplicate_team", f"{len(dup_teams)} team ids listed twice", dup_teams)

    # Games
    dup_games = games["game_id"][games["game_id"].duplicated()]
    if len(dup_games):
        add("duplicate_game", f"{len(dup_games)} duplicate game ids", dup_games)

    done = games[games["completed"]]
    if box.empty:
        add("no_box_scores", "No box scores were parsed")
        return issues

    rows_per_game = box.groupby("game_id").size()
    missing = sorted(set(done["game_id"]) - set(rows_per_game.index))
    if missing:
        add("missing_box_score", f"{len(missing)} completed games have no box score", missing)
    bad_rows = rows_per_game[rows_per_game != 2]
    if len(bad_rows):
        add("box_row_count", f"{len(bad_rows)} games without exactly 2 team rows", bad_rows.index)

    # Points must equal 2*FGM + 3PM + FTM.
    calc = 2 * box["fgm"] + box["fg3m"] + box["ftm"]
    bad_pts = box[calc.notna() & box["points"].notna() & (calc != box["points"])]
    if len(bad_pts):
        add("points_mismatch", f"{len(bad_pts)} team rows where shooting stats don't add up to points",
            bad_pts["game_id"])

    # Box score points must match the final score on the scoreboard.
    merged = box.merge(done[["game_id", "home_id", "home_score", "away_score"]], on="game_id")
    expected = merged["home_score"].where(merged["team_id"] == merged["home_id"], merged["away_score"])
    bad_score = merged[expected.notna() & (merged["points"] != expected)]
    if len(bad_score):
        add("score_mismatch", f"{len(bad_score)} team rows disagree with the scoreboard final",
            bad_score["game_id"])

    # Any missing core stat makes possessions impossible later.
    core = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov"]
    incomplete = box[box[core].isna().any(axis=1)]
    if len(incomplete):
        add("missing_core_stat", f"{len(incomplete)} team rows missing a core stat", incomplete["game_id"])

    return issues
