"""Phase 5 — Evaluation.

Reads the clean data and writes data/evaluation/<season>/:

    grid.parquet               backtest score for every shrinkage × recency setting tried
    predictions.parquet        every backtested game with the current settings' prediction
    weekly_rankings.parquet    the full ranking as of each past Sunday
    evaluation_report.json     all numbers below
    evaluation_report.md       a readable summary with recommended settings

Evaluation never changes config.yaml: it recommends, you decide.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd

from cbb.config import Config
from cbb.evaluate.backtest import fitted_margin_sd, grid_search, score, snapshot, walk_forward, weekly_cutoffs
from cbb.evaluate.rankings_check import pairwise_accuracy, top25_stability, weekly_rankings, weight_sensitivity


def _fmt_hl(v) -> str:
    return "off" if v is None or pd.isna(v) else f"{v:g} days"


def run_evaluate(cfg: Config, log=print) -> dict:
    e, m = cfg.evaluate, cfg.models
    half_life = cfg.features.recency_half_life_days
    team_games = pd.read_parquet(cfg.clean_dir / "team_games.parquet")
    games = pd.read_parquet(cfg.clean_dir / "games.parquet")
    lines = pd.read_parquet(cfg.ingested_dir / "lines.parquet")

    dates = pd.to_datetime(games["game_date"]).dt.date
    cutoffs = weekly_cutoffs(dates.min(), dates.max(), e.min_days_before_first_cutoff)
    if not cutoffs:
        log("Not enough of the season played yet to backtest.")
        return {}
    log(f"Backtesting {len(cutoffs)} weeks (cutoffs {cutoffs[0]} … {cutoffs[-1]})…")

    # 1. Prediction accuracy with current settings, and the settings search.
    current = walk_forward(team_games, games, lines, cutoffs, half_life, m)
    current_score = score(current)
    grid = grid_search(team_games, games, lines, cutoffs, m, e.ridge_lambdas, e.recency_half_lives)
    best = grid.iloc[0]
    best_hl = None if pd.isna(best["recency_half_life_days"]) else float(best["recency_half_life_days"])
    best_preds = walk_forward(team_games, games, lines, cutoffs, best_hl, replace(m, ridge_lambda=float(best["ridge_lambda"])))
    sd = fitted_margin_sd(best_preds, e.margin_sd_recent_weeks)

    # 2. Ranking behaviour with current settings.
    weekly = weekly_rankings(team_games, cutoffs, half_life, m)
    stability = top25_stability(weekly)
    pairwise_all = pairwise_accuracy(weekly, games, lines)
    pairwise_top = pairwise_accuracy(weekly, games, lines, top_only=25)
    season_now, result_now = snapshot(team_games, dates.max(), half_life, m)
    sensitivity = weight_sensitivity(result_now, season_now, e.resume_weights, m.resume_weight)

    out = cfg.evaluation_dir
    out.mkdir(parents=True, exist_ok=True)
    grid.to_parquet(out / "grid.parquet", index=False)
    current.to_parquet(out / "predictions.parquet", index=False)
    weekly.to_parquet(out / "weekly_rankings.parquet", index=False)

    recommended = {"ridge_lambda": float(best["ridge_lambda"]), "recency_half_life_days": best_hl,
                   "margin_sd": round(sd, 1)}
    report = {
        "season": cfg.season,
        "cutoffs": [str(c) for c in cutoffs],
        "current_settings": {"ridge_lambda": m.ridge_lambda, "recency_half_life_days": half_life,
                             "margin_sd": m.margin_sd},
        "current_score": current_score,
        "recommended_settings": recommended,
        "recommended_score": {k: best[k] for k in grid.columns if k not in ("ridge_lambda", "recency_half_life_days")},
        "grid": grid.to_dict("records"),
        "top25_stability": stability.to_dict("records"),
        "pairwise_accuracy_all_games": pairwise_all.to_dict("records"),
        "pairwise_accuracy_top25_games": pairwise_top.to_dict("records"),
        "resume_weight_sensitivity": sensitivity.to_dict("records"),
    }
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "evaluation_report.md").write_text(_markdown(report, grid, stability, pairwise_all, pairwise_top,
                                                        sensitivity, m.resume_weight))

    cs = current_score
    log(f"  current settings: miss {cs['mae']:.2f} pts/game (Vegas {cs['vegas_mae']:.2f} on {cs['games_with_line']} "
        f"games with lines), picks winner {cs['winner_accuracy']:.1%}")
    log(f"  best found: shrinkage {recommended['ridge_lambda']:g}, recency {_fmt_hl(best_hl)}, "
        f"miss {best['mae']:.2f}; best-fitting margin_sd {recommended['margin_sd']}")
    log(f"  report → {out / 'evaluation_report.md'}")
    return report


def _markdown(report, grid, stability, pairwise_all, pairwise_top, sensitivity, resume_weight) -> str:
    cs, cur, rec = report["current_score"], report["current_settings"], report["recommended_settings"]
    lines = [
        f"# Evaluation report — season {report['season']}",
        "",
        f"Walk-forward backtest over {len(report['cutoffs'])} weeks: the model was refit each Sunday "
        f"({report['cutoffs'][0]} to {report['cutoffs'][-1]}) using only games played by then, "
        "and asked to predict the next 7 days of D-I vs D-I games.",
        "",
        "## Prediction accuracy (current settings)",
        "",
        "| | Model | Vegas closing line |",
        "|---|---|---|",
        f"| Average miss on final margin (games with a line, n={cs['games_with_line']}) | "
        f"{cs['model_mae_lined']:.2f} pts | {cs['vegas_mae']:.2f} pts |",
        f"| Picked the winner | {cs['winner_accuracy']:.1%} | {cs['vegas_winner_accuracy']:.1%} |",
        f"| Games scored | {cs['games']} | |",
        "",
        f"Win-probability quality: log loss {cs['log_loss']:.3f}, Brier {cs['brier']:.3f} (lower is better).",
        "",
        "## Settings search (lower miss is better)",
        "",
        "| Shrinkage (ridge_lambda) | Recency half-life | Avg miss (pts) | Picked winner | Log loss |",
        "|---|---|---|---|---|",
    ]
    for _, g in grid.iterrows():
        lines.append(f"| {g['ridge_lambda']:g} | {_fmt_hl(g['recency_half_life_days'])} | {g['mae']:.2f} | "
                     f"{g['winner_accuracy']:.1%} | {g['log_loss']:.3f} |")
    lines += [
        "",
        f"**Recommended:** ridge_lambda **{rec['ridge_lambda']:g}**, recency_half_life_days "
        f"**{_fmt_hl(rec['recency_half_life_days'])}**, margin_sd **{rec['margin_sd']}** "
        f"(current: {cur['ridge_lambda']:g}, {_fmt_hl(cur['recency_half_life_days'])}, {cur['margin_sd']}).",
        "margin_sd is the typical size of the model's misses over the most recent backtest weeks; "
        "using it makes win probabilities, and so WAB, honest.",
        "",
        "## Does the ranking predict next week?",
        "",
        "Share of next-week games won by the team rated higher on each measure (home court ignored).",
        "",
        "| Measure | All D-I games | Games involving a Top 25 team |",
        "|---|---|---|",
    ]
    top = pairwise_top.set_index("measure")
    for _, p in pairwise_all.iterrows():
        t = top.loc[p["measure"]]
        lines.append(f"| {p['label']} | {p['accuracy']:.1%} (n={p['games']}) | {t['accuracy']:.1%} (n={t['games']}) |")
    lines += ["", "## Week-to-week Top 25 movement", "", "| Week of | New teams in Top 25 | Avg rank change of teams that stayed |",
              "|---|---|---|"]
    for _, s in stability.iterrows():
        chg = s["avg_rank_change_of_holdovers"]
        lines.append(f"| {s['week_of']} | {s['new_in_top25']} | {chg:.1f} |" if pd.notna(chg) else
                     f"| {s['week_of']} | {s['new_in_top25']} | — |")
    lines += ["", f"## How the résumé weight changes today's Top 25 (current weight {resume_weight})", "",
              "| Résumé weight | Top 5 | Joins Top 25 | Leaves Top 25 |", "|---|---|---|---|"]
    for _, s in sensitivity.iterrows():
        lines.append(f"| {s['resume_weight']} | {s['top_5']} | {s['joins_top25']} | {s['leaves_top25']} |")
    return "\n".join(lines) + "\n"
