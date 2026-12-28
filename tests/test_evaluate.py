"""Tests for Phase 5: no peeking at the future, correct scoring, sensible ranking checks."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from cbb.config import ModelsConfig
from cbb.evaluate.backtest import fitted_margin_sd, future_games, score, snapshot, walk_forward, weekly_cutoffs
from cbb.evaluate.rankings_check import pairwise_accuracy, top25_stability

# Four teams with fixed strengths; S beats everyone, W loses to everyone.
STRENGTH = {"S": 20, "M": 5, "N": -5, "W": -20}
START = date(2026, 11, 2)


def make_season(weeks=5, change_after=None):
    """Daily round-robin games. If change_after is a date, W becomes the best team after it."""
    tg, games = [], []
    gid = 0
    teams = list(STRENGTH)
    for day in range(weeks * 7):
        d = START + timedelta(days=day)
        h, a = teams[day % 4], teams[(day + 1 + day // 4) % 4]
        if h == a:
            continue
        gid += 1
        s = dict(STRENGTH)
        if change_after and d > change_after:
            s["W"] = 40
        margin = s[h] - s[a] + 3
        hs, as_ = 70 + margin // 2, 70 - (margin - margin // 2)
        games.append({"game_id": str(gid), "game_date": d, "home_id": h, "away_id": a, "neutral_site": False,
                      "home_score": hs, "away_score": as_, "is_d1_game": True})
        for team, opp, pts, opp_pts, loc in ((h, a, hs, as_, "H"), (a, h, as_, hs, "A")):
            row = {"game_id": str(gid), "game_date": d, "team_id": team, "team_name": team, "conference": "X",
                   "opponent_id": opp, "opponent_name": opp, "opp_is_d1": True, "location": loc,
                   "conference_game": False, "points": pts, "opp_points": opp_pts, "win": pts > opp_pts,
                   "margin": pts - opp_pts, "minutes": 40, "has_box": True, "counts_in_record": True,
                   # 70 possessions each: 50 FGA, 0 OREB, 15 TOV, ~10.5 FTA
                   "fga": 50, "oreb": 0, "tov": 15, "fta": 10.5, "fgm": 25, "fg3m": 5, "fg3a": 15, "ftm": 7,
                   "dreb": 30, "opp_fga": 50, "opp_oreb": 0, "opp_tov": 15, "opp_fta": 10.5, "opp_fgm": 25,
                   "opp_fg3m": 5, "opp_fg3a": 15, "opp_ftm": 7, "opp_dreb": 30}
            tg.append(row)
    return pd.DataFrame(tg), pd.DataFrame(games)


M = ModelsConfig(ridge_lambda=0.01, margin_sd=10, resume_benchmark_rank=2, resume_weight=0.6)
NO_LINES = pd.DataFrame({"game_id": pd.Series(dtype=str), "home_spread_close": pd.Series(dtype=float)})


def test_weekly_cutoffs_are_sundays_with_games_after():
    # Nov 2 2026 is a Monday; +14 days = Mon Nov 16, so the first Sunday is Nov 22.
    # Dec 13 (the last game day) is excluded: nothing would be left to predict.
    cuts = weekly_cutoffs(date(2026, 11, 2), date(2026, 12, 13), min_days=14)
    assert cuts == [date(2026, 11, 22), date(2026, 11, 29), date(2026, 12, 6)]
    assert all(c.weekday() == 6 for c in cuts)
    assert weekly_cutoffs(date(2026, 11, 2), date(2026, 11, 10)) == []


def test_snapshot_never_sees_future_games():
    tg, _ = make_season(change_after=date(2026, 11, 20))
    cutoff = date(2026, 11, 20)
    season, result = snapshot(tg, cutoff, None, M)
    assert pd.to_datetime(season["last_game"]).max().date() <= cutoff
    # W only becomes good after the cutoff, so the model must still rate it worst.
    assert result.ratings.set_index("team_id")["power_rank"]["W"] == 4


def test_future_games_window():
    _, games = make_season()
    fut = future_games(games, NO_LINES, date(2026, 11, 8), date(2026, 11, 15))
    d = pd.to_datetime(fut["game_date"]).dt.date
    assert d.min() > date(2026, 11, 8) and d.max() <= date(2026, 11, 15)
    assert (fut["actual_margin"] == fut["home_score"] - fut["away_score"]).all()


def test_walk_forward_predicts_well_on_stable_season():
    tg, games = make_season()
    cuts = weekly_cutoffs(START, START + timedelta(days=34))
    preds = walk_forward(tg, games, NO_LINES, cuts, None, M)
    assert set(preds["cutoff"]) == set(cuts)
    s = score(preds)
    assert s["winner_accuracy"] == 1.0
    assert s["mae"] < 1.5


def test_score_math():
    p = pd.DataFrame({"actual_margin": [10, -4], "pred_margin": [6, 2], "pred_home_win_prob": [0.8, 0.6],
                      "home_spread_close": [-8.0, np.nan]})
    s = score(p)
    assert s["mae"] == pytest.approx(5) and s["rmse"] == pytest.approx(np.sqrt((16 + 36) / 2))
    assert s["winner_accuracy"] == 0.5
    assert s["brier"] == pytest.approx(((0.8 - 1) ** 2 + 0.6 ** 2) / 2)
    assert s["games_with_line"] == 1 and s["vegas_mae"] == pytest.approx(2)  # home −8 → predicted +8


def test_fitted_margin_sd_recent_weeks():
    p = pd.DataFrame({"cutoff": [1, 1, 2, 2], "actual_margin": [20, -20, 3, -3], "pred_margin": [0, 0, 0, 0]})
    assert fitted_margin_sd(p) == pytest.approx(np.sqrt((400 + 400 + 9 + 9) / 4))
    assert fitted_margin_sd(p, recent_weeks=1) == pytest.approx(3)


def test_stability_counts_new_teams():
    weekly = pd.DataFrame({
        "cutoff": [1, 1, 1, 2, 2, 2],
        "team_id": ["a", "b", "c", "a", "b", "c"],
        "rank": [1, 2, 3, 2, 3, 1],
    })
    s = top25_stability(weekly, top=2).iloc[0]
    assert s["new_in_top25"] == 1  # c entered, b left
    assert s["avg_rank_change_of_holdovers"] == 1  # a went 1 → 2


def test_pairwise_accuracy():
    _, games = make_season()
    weekly = pd.DataFrame({
        "cutoff": date(2026, 11, 8), "team_id": list(STRENGTH), "rank": [1, 2, 3, 4],
        "score": [4, 3, 2, 1], "adj_em": [4, 3, 2, 1], "wab": [1, 2, 3, 4],  # WAB backwards on purpose
    })
    acc = pairwise_accuracy(weekly, games, NO_LINES).set_index("measure")["accuracy"]
    assert acc["score"] == 1.0 and acc["adj_em"] == 1.0 and acc["wab"] == 0.0
