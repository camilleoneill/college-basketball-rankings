"""Tests for Phase 4: ratings recover known team strengths; résumé and blend behave sensibly."""
import itertools
from datetime import date

import numpy as np
import pandas as pd
import pytest

from cbb.models.blend import blend
from cbb.models.predict import TeamTerms, benchmark_terms, predict_margin, win_probability
from cbb.models.ratings import fit_ridge, power_ratings
from cbb.models.resume import game_resume, quadrant, team_resume

# Known "true" strengths: offense and defense terms in points per 100 possessions.
TRUE = {"A": (10, -8), "B": (4, -2), "C": (0, 0), "D": (-5, 3), "E": (-9, 7)}
HOME = 1.5
AVG = 105.0
PACE = 70.0


def synthetic_features(noise=0.0, seed=0):
    """Round robin, home and away, every team-game generated from TRUE + home edge."""
    rng = np.random.default_rng(seed)
    rows = []
    gid = 0
    for home, away in itertools.permutations(TRUE, 2):
        gid += 1
        for team, opp, loc in ((home, away, "H"), (away, home, "A")):
            sign = 1 if loc == "H" else -1
            eff = AVG + TRUE[team][0] + TRUE[opp][1] + HOME * sign + rng.normal(0, noise)
            rows.append({"game_id": str(gid), "game_date": date(2026, 12, 1), "team_id": team,
                         "team_name": team, "opponent_id": opp, "opponent_name": opp, "opp_is_d1": True,
                         "has_box": True, "counts_in_record": True, "location": loc, "conference_game": False,
                         "off_eff": eff, "tempo": PACE, "possessions": PACE, "recency_weight": 1.0,
                         "efg": 0.5 + TRUE[team][0] / 100, "tov_pct": 0.18, "orb_pct": 0.3, "ftr": 0.35})
    df = pd.DataFrame(rows)
    # Points/margin from the two efficiencies of each game.
    eff_by = df.set_index(["game_id", "team_id"])["off_eff"]
    df["points"] = (df["off_eff"] * PACE / 100).round().astype(int)
    df["opp_points"] = [round(eff_by[(g, o)] * PACE / 100) for g, o in zip(df["game_id"], df["opponent_id"])]
    df["win"] = df["points"] > df["opp_points"]
    df["margin"] = df["points"] - df["opp_points"]
    return df


TEAMS = sorted(TRUE)


def test_ridge_recovers_true_strengths():
    fit = fit_ridge(synthetic_features(), "off_eff", TEAMS, lam=1e-6)
    assert fit.intercept == pytest.approx(AVG, abs=1e-3)
    assert fit.home == pytest.approx(HOME, abs=1e-3)
    for t, (o, d) in TRUE.items():
        assert fit.offense[t] == pytest.approx(o, abs=1e-3)
        assert fit.defense[t] == pytest.approx(d, abs=1e-3)


def test_ridge_shrinks_toward_average():
    loose = fit_ridge(synthetic_features(), "off_eff", TEAMS, lam=1e-6)
    tight = fit_ridge(synthetic_features(), "off_eff", TEAMS, lam=50)
    assert abs(tight.offense["A"]) < abs(loose.offense["A"])
    assert tight.offense.abs().sum() < loose.offense.abs().sum()


def test_power_ratings_order_and_adjusted_em():
    ratings, _ = power_ratings(synthetic_features(noise=1.0), TEAMS, lam=0.01)
    r = ratings.set_index("team_id")
    assert list(r.sort_values("power_rank").index) == ["A", "B", "C", "D", "E"]
    # A: offense +10, defense −8 → AdjEM ≈ 18
    assert r.loc["A", "adj_em"] == pytest.approx(18, abs=1.0)
    assert r.loc["A", "adj_tempo"] == pytest.approx(PACE, abs=1e-6)


def test_predicted_margin_and_home_edge():
    _, fits = power_ratings(synthetic_features(), TEAMS, lam=1e-6)
    eff, tempo = fits["efficiency"], fits["tempo"]
    a, e = TeamTerms(10, -8), TeamTerms(-9, 7)
    neutral = predict_margin(eff, tempo, a, e, "N")
    # (A eff − E eff) = (10 + 7) − (−9 − 8) = 34 per 100, × 70/100 pace = 23.8
    assert neutral == pytest.approx(23.8, abs=0.01)
    assert predict_margin(eff, tempo, a, e, "H") - neutral == pytest.approx(2 * HOME * PACE / 100, abs=0.01)
    assert predict_margin(eff, tempo, e, a, "N") == pytest.approx(-neutral)


def test_win_probability():
    assert win_probability(0, 11) == pytest.approx(0.5)
    assert win_probability(11, 11) == pytest.approx(0.8413, abs=1e-4)
    assert win_probability(-11, 11) == pytest.approx(1 - 0.8413, abs=1e-4)


def test_benchmark_terms():
    b = benchmark_terms(20)
    assert b.off - b.dfn == 20 and b.pace == 0


@pytest.mark.parametrize("rank,loc,q", [
    (30, "H", 1), (31, "H", 2), (50, "N", 1), (51, "N", 2), (75, "A", 1), (76, "A", 2),
    (160, "H", 3), (161, "H", 4), (240, "A", 3), (241, "A", 4), (None, "H", 4),
])
def test_quadrants(rank, loc, q):
    assert quadrant(rank, loc) == q


def _resume_inputs():
    feats = synthetic_features(noise=0.5)
    ratings, fits = power_ratings(feats, TEAMS, lam=0.01)
    return feats, ratings, fits


def test_wab_rewards_hard_wins_and_forgives_hard_losses():
    feats, ratings, fits = _resume_inputs()
    games, bench_em = game_resume(feats, ratings, fits["efficiency"], fits["tempo"],
                                  benchmark_rank=2, margin_sd=11, non_d1_benchmark_win_prob=0.99)
    assert bench_em == pytest.approx(ratings.set_index("team_id").loc["B", "adj_em"])
    g = games.set_index(["team_id", "opponent_id", "location"])
    # Benchmark (B-level) is more likely to win at home vs E than at A.
    assert g.loc[("C", "E", "H"), "benchmark_win_prob"] > g.loc[("C", "A", "A"), "benchmark_win_prob"]
    # Losing at A costs less than losing at home to E would.
    loss_at_a = g.loc[("C", "A", "A")]
    assert not loss_at_a["win"] and -0.5 < loss_at_a["wab"] < 0
    assert np.allclose(games["wab"], games["win"].astype(float) - games["benchmark_win_prob"])


def test_non_d1_games_use_fixed_benchmark_probability():
    feats, ratings, fits = _resume_inputs()
    extra = feats.iloc[[0]].assign(game_id="999", opponent_id="Z", opponent_name=None, opp_is_d1=False,
                                   win=False, points=60, opp_points=61, margin=-1)
    games, _ = game_resume(pd.concat([feats, extra]), ratings, fits["efficiency"], fits["tempo"],
                           benchmark_rank=2, margin_sd=11, non_d1_benchmark_win_prob=0.99)
    row = games[games["game_id"] == "999"].iloc[0]
    assert row["benchmark_win_prob"] == 0.99 and row["wab"] == pytest.approx(-0.99) and row["quadrant"] == 4


def test_team_resume_and_blend():
    feats, ratings, fits = _resume_inputs()
    games, _ = game_resume(feats, ratings, fits["efficiency"], fits["tempo"], 2, 11, 0.99)
    resume = team_resume(games).set_index("team_id")
    assert resume.loc["A", "resume_rank"] == 1 and resume.loc["E", "resume_rank"] == 5
    assert resume.loc["A", "q1_w"] + resume.loc["A", "q1_l"] == 8  # every game is vs a top-30 team
    assert resume.loc["E", "best_wins"] == "" or "W" in resume.loc["E", "best_wins"]
    assert resume.loc["A", "worst_losses"] == "" or resume.loc["A", "worst_losses"].startswith("L")

    season = feats.groupby("team_id").agg(team_name=("team_name", "first"), wins=("win", "sum")).reset_index()
    season["losses"] = 8 - season["wins"]
    season["conference"], season["d1_wins"], season["d1_losses"] = "X", season["wins"], season["losses"]
    ranked = blend(ratings, resume.reset_index(), season, resume_weight=0.6)
    assert list(ranked["team_id"]) == ["A", "B", "C", "D", "E"]
    assert list(ranked["rank"]) == [1, 2, 3, 4, 5]


def test_blend_weight_moves_teams():
    ratings = pd.DataFrame({"team_id": ["P", "R"], "adj_em": [20.0, 10.0], "power_rank": [1, 2]})
    resume = pd.DataFrame({"team_id": ["P", "R"], "wab": [0.0, 3.0], "resume_rank": [2, 1]})
    season = pd.DataFrame({"team_id": ["P", "R"], "team_name": ["Power", "Resume"], "conference": "X",
                           "wins": 0, "losses": 0, "d1_wins": 0, "d1_losses": 0})
    assert blend(ratings, resume, season, 1.0)["team_id"].iloc[0] == "R"
    assert blend(ratings, resume, season, 0.0)["team_id"].iloc[0] == "P"
