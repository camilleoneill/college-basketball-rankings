# College Basketball Top 25

A personal, weekly-updated Top 25 for men's Division I college basketball. It blends
**résumé** (what a team has accomplished: quality wins, quality losses) with a
**power rating** (how good the team is per possession, opponent-adjusted, using the
four factors), and reruns the whole season every week.

## Pipeline

| Phase | Folder | Status | What it does |
|---|---|---|---|
| 1. Ingestion | `cbb/ingest/` | ✅ built | Pulls every D-I game from ESPN's free public feed |
| 2. Cleaning | `cbb/clean/` | ✅ built | Finished games only, quality flags, one row per team per game |
| Record check | `cbb/verify/` | ✅ built | Every team's record must match ESPN, or nothing is ranked or published |
| 3. Features | `cbb/features/` | ✅ built | Possessions, tempo, efficiency, four factors (raw) |
| 4. Models | `cbb/models/` | ✅ built | Power rating → résumé (WAB, quadrants) → blended rank |
| 5. Evaluation | `cbb/evaluate/` | ✅ built | Walk-forward backtest vs. betting lines, settings search, ranking checks |
| 6. Output | `cbb/output/` | ✅ built | Weekly snapshots, Top 25 CSV, web page in `docs/` (GitHub Pages) |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python run_weekly.py                       # through yesterday
.venv/bin/python run_weekly.py --through sunday      # through the most recent Sunday
.venv/bin/python run_weekly.py --through 2026-12-13  # through a chosen date
.venv/bin/python run_weekly.py --skip ingest         # rerun later phases without downloading
.venv/bin/python -m pytest                           # tests
open docs/index.html                                 # view the Top 25 page
```

Run it each Monday: it pulls the weekend's games, refits the whole season and
publishes a new week to `docs/index.html`.

Settings (season, start date, request pacing) live in `config.yaml`.

## Data

Source: ESPN's public, unofficial JSON endpoints (no key needed). It is free but
undocumented and could change without notice. Ingestion is built so a failed pull
never damages data already saved.

```
data/raw/espn/<season>/        raw JSON cache (scoreboards by date, one file per game)
data/ingested/<season>/
    teams.parquet              one row per D-I team, with conference
    games.parquet              one row per game: date, site, home/away, final score
    team_box.parquet           one row per team per game: FGM/FGA, 3PM/3PA, FTM/FTA,
                               OREB, DREB, AST, STL, BLK, TOV, PF
    lines.parquet              closing spread/total (home-team view) for evaluation
    ingest_report.json         counts, fetch errors and data-quality checks
data/clean/<season>/
    teams.parquet              D-I teams with conference
    games.parquet              finished games with flags (is_d1_game, has_box, box_points_mismatch)
    team_games.parquet         one row per D-I team per game: location (H/A/N), result, margin,
                               the team's box score and the opponent's (opp_ columns)
    clean_report.json          what was dropped or flagged, and why
    record_report.json         verified records, games left out (vacated wins) and any mismatch
data/features/<season>/
    team_game_features.parquet every team-game plus possessions, tempo, offensive/defensive
                               efficiency (points per 100 possessions), four factors for
                               offense and defense, shooting splits, recency weight
    team_season.parquet        one row per D-I team: record, raw season efficiency, tempo,
                               four factors and D-I percentiles (100 = best)
    league_averages.json       D-I baselines used by the models
data/models/<season>/
    power_ratings.parquet      AdjO, AdjD, AdjEM, adjusted tempo and four factors, power rank
    game_resume.parquet        every team-game: opponent rank, quadrant, benchmark win
                               probability, WAB contribution
    rankings.parquet           every D-I team in final order (Top 25 = first 25 rows), with
                               record, WAB, quadrant records, best wins and worst losses
    model_info.json            home-court edge, baselines, settings used, fit quality
data/evaluation/<season>/
    evaluation_report.md       READ THIS: accuracy vs. Vegas, recommended settings, how well
                               each measure predicts next week, Top 25 churn, blend-weight effects
    grid.parquet               backtest score for every setting tried
    predictions.parquet        every backtested game with its prediction and the closing line
    weekly_rankings.parquet    the full ranking as it would have looked each past Sunday
data/snapshots/<season>/       the archive: one set per published week (kept in git)
    <date>.csv                 full ranking as published
    <date>.json                that week's page data
    top25_<date>.csv           the Top 25 alone, easy to share
docs/                          the website (GitHub Pages serves this folder)
    index.html                 Top 25 page: every published week, expandable team details
    data/latest.json           newest week's data
    data/top25_latest.csv      newest Top 25 as CSV
```

Cleaning rules (Phase 2):
- Postponed and canceled games are dropped.
- The official final score is used for points, wins and margins. If the box score's
  shooting doesn't add up to it, the game is kept and flagged.
- A game with no box score still counts as a win/loss but has no per-possession stats.
- Games vs. non-D-I opponents are kept and flagged (`opp_is_d1 = False`); the model
  phase decides whether they count.

Feature definitions (Phase 3). All are **raw**: opponent adjustment happens in Phase 4.
- Possessions = FGA − OREB + TOV + 0.475 × FTA, averaged over both teams.
- Efficiency = points per 100 possessions; tempo = possessions per 40 minutes.
- Four factors: eFG% = (FGM + 0.5 × 3PM) / FGA, TOV% = TOV / possessions,
  ORB% = OREB / (OREB + opponent DREB), FT rate = FTA / FGA. Each is computed for the
  offense and (from the opponent's box) the defense.
- Season numbers are built from summed counts, not an average of game ratios, and
  use only D-I opponents with a box score. Records count every game.
- `recency_half_life_days` in `config.yaml` sets how much recent games count (off by default).

How the model works (Phase 4):
1. **Power rating.** A ridge regression fits every D-I vs D-I game at once:
   `team offense vs opponent defense = league average + O[team] + D[opponent] + home edge`.
   This gives opponent-adjusted offense (AdjO), defense (AdjD) and margin
   (AdjEM = AdjO − AdjD, points per 100 possessions better than an average team on a
   neutral floor). The same model adjusts tempo and each of the four factors.
2. **Predictions.** Two teams' terms plus the home edge give a predicted margin;
   `margin_sd` turns that into a win probability.
3. **Résumé.** For each game, WAB asks how likely a typical #25 team would have been to
   win it (same opponent, same site). WAB = wins minus those odds, summed. Beating good
   teams on the road earns the most; losing to good teams costs little ("quality
   losses"); losing to bad teams costs the most. Quadrant records use the NCAA's NET
   cutoffs with this model's own power rank.
4. **Blend.** `score = resume_weight × z(WAB) + (1 − resume_weight) × z(AdjEM)`.

All settings (blend weight, benchmark rank, shrinkage, margin spread) are in `config.yaml`.

How the model is checked (Phase 5):
- **Walk-forward backtest.** Each past Sunday, the whole model is refit using only games
  played by then and asked to predict the next 7 days. It never sees the future.
- **Settings search.** Shrinkage × recency combinations are scored the same way; the
  report recommends the best and a `margin_sd` fitted to recent misses. It never edits
  `config.yaml` itself.
- **Ranking checks.** How often the higher-rated team (by blended score, résumé alone,
  power alone) won the next week's games; how much the Top 25 churns; what other
  résumé weights would change.
- Rerun every few weeks and revisit the settings: early-season numbers are noisy.

The page (Phase 6):
- One self-contained HTML file with every published week built in: works from disk
  and on GitHub Pages, no build step.
- Movement (▲/▼/NEW) compares with the previous published snapshot. On the first run,
  last week's ranking is rebuilt from games played by then.
- Click a team for its quadrant record, best wins, worst losses, adjusted offense,
  defense and tempo, schedule strength rank, and four-factor percentiles.
- Team logos load from ESPN's image server.

Notes:
- ESPN names a season by the year it ends: the 2026-27 season is `2027`.
- Game dates are US Eastern, so a 10:30pm tip stays on the right day.
- Reruns are incremental: finished games are read from the cache; only the last few
  days (`refresh_recent_days`) and new games are fetched again.
- Games against non-D-I opponents are included here; the cleaning phase decides
  how to treat them.

## Automation and GitHub Pages

`.github/workflows/weekly.yml` runs on GitHub's servers:

- **Monday 6am Eastern:** full run (games through Sunday). Commits the new snapshot and
  page, then publishes `docs/` to GitHub Pages.
- **Thursday:** downloads games only, to spread out requests to ESPN and keep the
  download cache alive (GitHub deletes caches unused for 7 days).
- **Any time:** Actions tab → "Weekly Top 25" → "Run workflow". Every full run counts
  games through the most recent Sunday, so a mid-week manual run republishes last
  Sunday's week instead of creating a new one.

The raw ESPN downloads live in a GitHub Actions cache, not in git. If the cache is ever
lost, the next run re-downloads the season (slower, but automatic).

One-time setup: in the repository's Settings → Pages, set **Source** to **GitHub Actions**.

### Starting a new season

Each November, update `season` and `season_start` in `config.yaml` (ESPN labels the
2027-28 season `2028`). Old seasons' snapshots stay in `data/snapshots/<season>/`.
