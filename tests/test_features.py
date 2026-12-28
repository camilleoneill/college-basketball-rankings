"""Tests for Phase 3 features, with numbers worked out by hand."""
from datetime import date

import pandas as pd
import pytest

from cbb.features.features import add_game_features, add_percentiles, league_averages, team_season

STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov"]
# Alpha 70, Beta 60 at Alpha. Shooting stats add up: 2*25+5+15 = 70 and 2*22+6+10 = 60.
ALPHA = dict(fgm=25, fga=60, fg3m=5, fg3a=20, ftm=15, fta=20, oreb=10, dreb=25, tov=12)
BETA = dict(fgm=22, fga=58, fg3m=6, fg3a=18, ftm=10, fta=14, oreb=8, dreb=28, tov=14)


def row(gid, team, opp, me, them, pts, opp_pts, loc, *, d1=True, has_box=True, minutes=40, day=10):
    r = {"game_id": gid, "game_date": date(2026, 12, day), "team_id": team, "team_name": team,
         "conference": "X", "opponent_id": opp, "opp_is_d1": d1, "location": loc,
         "points": pts, "opp_points": opp_pts, "win": pts > opp_pts, "margin": pts - opp_pts,
         "minutes": minutes, "has_box": has_box, "counts_in_record": True}
    for s in STATS:
        r[s] = me[s] if has_box else pd.NA
        r[f"opp_{s}"] = them[s] if has_box else pd.NA
    return r


@pytest.fixture
def team_games():
    return pd.DataFrame([
        row("1", "Alpha", "Beta", ALPHA, BETA, 70, 60, "H"),
        row("1", "Beta", "Alpha", BETA, ALPHA, 60, 70, "A"),
        row("2", "Alpha", "Zeta", ALPHA, BETA, 95, 40, "H", d1=False, day=1),   # non-D-I opponent
        row("3", "Beta", "Alpha", BETA, ALPHA, 0, 0, "N", has_box=False, day=12),
    ]).assign(**{"points": [70, 60, 95, 66], "opp_points": [60, 70, 40, 64],
                 "win": [True, False, True, True], "margin": [10, -10, 55, 2]})


@pytest.fixture
def feats(team_games):
    return add_game_features(team_games, as_of=date(2026, 12, 13))


def test_possessions_average_both_teams(feats):
    a = feats.iloc[0]
    # Alpha: 60 − 10 + 12 + 0.475×20 = 71.5;  Beta: 58 − 8 + 14 + 0.475×14 = 70.65
    assert a["possessions"] == pytest.approx((71.5 + 70.65) / 2)
    assert feats.iloc[1]["possessions"] == pytest.approx(a["possessions"])
    assert a["tempo"] == pytest.approx(a["possessions"])  # 40-minute game


def test_overtime_tempo_scaled(team_games):
    team_games.loc[0, "minutes"] = 45
    f = add_game_features(team_games, as_of=date(2026, 12, 13))
    assert f.iloc[0]["tempo"] == pytest.approx(f.iloc[0]["possessions"] * 40 / 45)


def test_efficiency(feats):
    a = feats.iloc[0]
    assert a["off_eff"] == pytest.approx(100 * 70 / 71.075)
    assert a["def_eff"] == pytest.approx(100 * 60 / 71.075)
    assert a["net_eff"] == pytest.approx(a["off_eff"] - a["def_eff"])


def test_four_factors_offense(feats):
    a = feats.iloc[0]
    assert a["efg"] == pytest.approx((25 + 2.5) / 60)
    assert a["tov_pct"] == pytest.approx(12 / 71.075)
    assert a["orb_pct"] == pytest.approx(10 / (10 + 28))
    assert a["ftr"] == pytest.approx(20 / 60)


def test_defense_mirrors_opponent_offense(feats):
    a, b = feats.iloc[0], feats.iloc[1]
    for factor in ("efg", "tov_pct", "orb_pct", "ftr"):
        assert a[f"opp_{factor}"] == pytest.approx(b[factor])
        assert b[f"opp_{factor}"] == pytest.approx(a[factor])
    # Every missed shot is rebounded by someone: my ORB% + their DRB% chances = 1
    assert a["orb_pct"] + (1 - b["opp_orb_pct"]) == pytest.approx(1)


def test_no_box_gives_blank_stats(feats):
    r = feats.iloc[3]
    assert pd.isna(r["possessions"]) and pd.isna(r["efg"]) and pd.isna(r["off_eff"])


def test_recency_weights(team_games):
    flat = add_game_features(team_games, as_of=date(2026, 12, 13))
    assert (flat["recency_weight"] == 1.0).all()
    w = add_game_features(team_games, as_of=date(2026, 12, 13), half_life_days=3)
    by_game = dict(zip(w["game_id"], w["recency_weight"]))
    assert by_game["1"] == pytest.approx(0.5)   # 3 days old
    assert by_game["2"] == pytest.approx(0.0625)  # 12 days old = 4 half-lives
    assert w.iloc[0]["days_ago"] == 3


def test_team_season_records_and_stats(feats):
    s = team_season(feats).set_index("team_id")
    alpha, beta = s.loc["Alpha"], s.loc["Beta"]
    assert (alpha["wins"], alpha["losses"], alpha["d1_wins"], alpha["d1_losses"]) == (2, 0, 1, 0)
    assert (beta["wins"], beta["losses"]) == (1, 1)
    # Stats use only the D-I game with a box score, so the 95–40 rout is ignored.
    assert alpha["stat_games"] == 1
    assert alpha["off_eff"] == pytest.approx(100 * 70 / 71.075)
    assert alpha["efg"] == pytest.approx(27.5 / 60)


def test_season_factors_use_totals_not_average_of_ratios():
    big = dict(fgm=40, fga=100, fg3m=0, fg3a=0, ftm=0, fta=0, oreb=0, dreb=0, tov=0)
    small = dict(fgm=10, fga=10, fg3m=0, fg3a=0, ftm=0, fta=0, oreb=0, dreb=0, tov=0)
    tg = pd.DataFrame([
        row("1", "A", "B", big, big, 80, 80, "H"),
        row("2", "A", "C", small, small, 20, 20, "H"),
    ])
    s = team_season(add_game_features(tg, as_of=date(2026, 12, 13))).iloc[0]
    assert s["efg"] == pytest.approx(50 / 110)  # not the average of 0.40 and 1.00


def test_league_averages_d1_only(feats):
    lg = league_averages(feats)
    assert lg["team_games"] == 2
    assert lg["home_win_pct"] == 1.0 and lg["home_margin"] == 10
    # Two sides of one game: league offense equals league defense.
    assert lg["off_eff"] == pytest.approx(lg["def_eff"])


def test_percentiles_direction(feats):
    s = add_percentiles(team_season(feats)).set_index("team_id")
    # Alpha scored more per possession and allowed less, so Alpha is best on both.
    assert s.loc["Alpha", "off_eff_pctile"] == 100 and s.loc["Alpha", "def_eff_pctile"] == 100
    # Alpha turned it over less (12 vs 14): lower TOV% is better on offense.
    assert s.loc["Alpha", "tov_pct_pctile"] == 100
    # Alpha forced more turnovers (14 vs 12): higher opponent TOV% is better on defense.
    assert s.loc["Alpha", "opp_tov_pct_pctile"] == 100
