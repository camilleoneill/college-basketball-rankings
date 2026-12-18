"""Tests for Phase 2 cleaning rules, on small hand-made tables."""
from datetime import date, datetime, timezone

import pandas as pd
import pytest

from cbb.clean.clean import build_team_games, clean_games, flag_outliers

TEAMS = pd.DataFrame({
    "team_id": ["A", "B", "C"],
    "short_name": ["Alpha", "Beta", "Gamma"],
    "conference_short": ["X", "X", "Y"],
})


def game(gid, home, away, hs, as_, *, status="STATUS_FINAL", neutral=False, ot=0):
    done = status == "STATUS_FINAL"
    return {
        "game_id": gid, "season": 2027, "season_type": 2, "game_date": date(2026, 12, 1),
        "start_time_utc": datetime(2026, 12, 1, tzinfo=timezone.utc), "status": status, "completed": done,
        "neutral_site": neutral, "conference_game": False, "home_id": home, "home_name": home,
        "away_id": away, "away_name": away, "home_score": hs if done else None,
        "away_score": as_ if done else None, "num_ot": ot if done else None, "venue": None, "event_note": None,
    }


def box_row(gid, team, opp, pts, fgm, fg3m, ftm, *, fga=60, fg3a=20, fta=20, oreb=10, dreb=25, tov=12):
    return {"game_id": gid, "team_id": team, "opponent_id": opp, "points": pts, "fgm": fgm, "fga": fga,
            "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta, "oreb": oreb, "dreb": dreb, "reb": oreb + dreb,
            "ast": 12, "stl": 6, "blk": 3, "tov": tov, "pf": 18}


@pytest.fixture
def data():
    games = pd.DataFrame([
        game("1", "A", "B", 70, 60),                         # normal D-I game
        game("2", "B", "C", 80, 75, neutral=True, ot=1),     # neutral site, overtime
        game("3", "A", "Z", 90, 50),                         # Z is not Division I
        game("4", "C", "A", 65, 68),                         # no box score
        game("5", "A", "C", 0, 0, status="STATUS_POSTPONED"),
    ])
    box = pd.DataFrame([
        box_row("1", "A", "B", 70, 25, 5, 15), box_row("1", "B", "A", 60, 22, 6, 10),
        box_row("2", "B", "C", 80, 28, 8, 16), box_row("2", "C", "B", 75, 27, 7, 13),  # 2*27+7+13 = 74 ≠ 75
        box_row("3", "A", "Z", 90, 33, 10, 14), box_row("3", "Z", "A", 50, 18, 4, 10),
    ])
    return games, box


def test_unplayed_games_dropped(data):
    games, box = data
    clean, dropped = clean_games(games, TEAMS, box)
    assert "5" not in set(clean["game_id"])
    assert dropped == [{"game_id": "5", "reason": "not played (STATUS_POSTPONED)",
                        "game": "C at A", "date": "2026-12-01"}]


def test_game_flags(data):
    games, box = data
    clean, _ = clean_games(games, TEAMS, box)
    g = clean.set_index("game_id")
    assert g.loc["1", "is_d1_game"] and not g.loc["3", "is_d1_game"]
    assert not g.loc["3", "away_is_d1"]
    assert not g.loc["4", "has_box"] and g.loc["1", "has_box"]
    assert g.loc["2", "box_points_mismatch"] and not g.loc["1", "box_points_mismatch"]
    assert g.loc["2", "minutes"] == 45 and g.loc["1", "minutes"] == 40


def test_duplicate_games_dropped(data):
    games, box = data
    games = pd.concat([games, games.iloc[[0]]])
    clean, dropped = clean_games(games, TEAMS, box)
    assert (clean["game_id"] == "1").sum() == 1
    assert {"game_id": "1", "reason": "duplicate game id"} in dropped


@pytest.fixture
def team_games(data):
    games, box = data
    clean, _ = clean_games(games, TEAMS, box)
    return build_team_games(clean, box, TEAMS)


def test_two_rows_per_d1_game_one_for_non_d1(team_games):
    counts = team_games.groupby("game_id").size()
    assert counts["1"] == 2 and counts["2"] == 2 and counts["4"] == 2
    assert counts["3"] == 1  # only Alpha's row; non-D-I teams aren't ranked
    assert set(team_games["team_id"]) == {"A", "B", "C"}


def test_perspective_and_location(team_games):
    tg = team_games.set_index(["game_id", "team_id"])
    a = tg.loc[("1", "A")]
    assert (a["location"], a["points"], a["opp_points"], a["win"], a["margin"]) == ("H", 70, 60, True, 10)
    b = tg.loc[("1", "B")]
    assert (b["location"], b["win"], b["margin"]) == ("A", False, -10)
    assert tg.loc[("2", "B"), "location"] == "N" and tg.loc[("2", "C"), "location"] == "N"


def test_opponent_box_attached(team_games):
    a = team_games.set_index(["game_id", "team_id"]).loc[("1", "A")]
    assert (a["fgm"], a["opp_fgm"], a["opp_ftm"]) == (25, 22, 10)
    assert a["opponent_name"] == "Beta" and a["conference"] == "X"


def test_official_score_beats_box(team_games):
    c = team_games.set_index(["game_id", "team_id"]).loc[("2", "C")]
    assert c["points"] == 75 and c["box_points_mismatch"]


def test_no_box_keeps_result_but_blanks_stats(team_games):
    a = team_games.set_index(["game_id", "team_id"]).loc[("4", "A")]
    assert a["win"] and a["location"] == "A"
    assert pd.isna(a["fgm"]) and pd.isna(a["opp_fga"])


def test_non_d1_opponent_flagged(team_games):
    a = team_games.set_index(["game_id", "team_id"]).loc[("3", "A")]
    assert not a["opp_is_d1"] and a["opp_fgm"] == 18


def test_outliers(team_games):
    assert flag_outliers(team_games).empty
    tg = team_games.copy()
    tg.loc[0, "fga"] = 150  # ~150 possessions: impossible
    assert len(flag_outliers(tg)) == 1
