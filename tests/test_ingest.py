"""Tests for ingestion parsing, caching rules and data-quality checks.

Fixtures are trimmed copies of real ESPN responses (Lamar at Portland, Dec 10 2026).
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from cbb.ingest.parse import (
    parse_lines,
    parse_scoreboard,
    parse_team_box,
    parse_teams,
    team_conference_ids,
)
from cbb.ingest.pipeline import _has_unfinished_games
from cbb.ingest.raw_store import RawStore
from cbb.ingest.validate import validate

FIXTURES = Path(__file__).parent / "fixtures"
GAME_ID = "401917565"


def load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def summary():
    return load(f"summary_{GAME_ID}.json")


@pytest.fixture
def scoreboard():
    return load("scoreboard_20261210.json")


# ---------------------------------------------------------------- teams
def test_parse_teams():
    rows = parse_teams(load("teams.json"))
    assert [r["team_name"] for r in rows] == ["Abilene Christian Wildcats", "Air Force Falcons", "Akron Zips"]
    assert rows[0]["team_id"] == "2000"
    assert all(r["team_id"] and r["logo_url"] for r in rows)


def test_conference_ids_come_from_scoreboard(scoreboard):
    rows = parse_scoreboard(scoreboard)
    g = next(r for r in rows if r["game_id"] == GAME_ID)
    assert (g["home_conference_id"], g["away_conference_id"]) == ("29", "25")
    confs = team_conference_ids(rows)
    assert confs["2501"] == "29" and confs["2320"] == "25"


def test_team_conference_uses_most_recent_game():
    from datetime import datetime, timezone
    t = lambda d: datetime(2026, 11, d, tzinfo=timezone.utc)
    games = [
        {"home_id": "1", "away_id": "2", "home_conference_id": "OLD", "away_conference_id": None, "start_time_utc": t(1)},
        {"home_id": "3", "away_id": "1", "home_conference_id": "9", "away_conference_id": "NEW", "start_time_utc": t(5)},
    ]
    confs = team_conference_ids(games)
    assert confs["1"] == "NEW"
    assert "2" not in confs  # non-D-I opponents carry no conference id


# ---------------------------------------------------------------- games
def test_parse_scoreboard_fields(scoreboard):
    rows = {r["game_id"]: r for r in parse_scoreboard(scoreboard)}
    g = rows[GAME_ID]
    assert (g["home_id"], g["away_id"]) == ("2501", "2320")  # Portland home vs Lamar
    assert (g["home_score"], g["away_score"]) == (88, 79)
    assert g["completed"] and g["status"] == "STATUS_FINAL"
    assert g["neutral_site"] is False
    assert g["num_ot"] == 0
    assert g["season"] == 2027
    # 21:00 UTC = 4pm Eastern, same calendar day
    assert g["game_date"] == date(2026, 12, 10)


def test_late_game_uses_eastern_date():
    sb = load("scoreboard_20261210.json")
    sb["events"] = sb["events"][:1]
    sb["events"][0]["date"] = "2026-12-11T03:30Z"  # 10:30pm Eastern on Dec 10
    assert parse_scoreboard(sb)[0]["game_date"] == date(2026, 12, 10)


def test_unfinished_games_force_refetch(scoreboard):
    assert not _has_unfinished_games(scoreboard)
    scoreboard["events"][0]["competitions"][0]["status"]["type"]["name"] = "STATUS_SCHEDULED"
    assert _has_unfinished_games(scoreboard)
    scoreboard["events"][0]["competitions"][0]["status"]["type"]["name"] = "STATUS_POSTPONED"
    assert not _has_unfinished_games(scoreboard)


# ---------------------------------------------------------------- box scores
def test_parse_team_box(summary):
    rows = {r["team_id"]: r for r in parse_team_box(GAME_ID, summary)}
    por, lam = rows["2501"], rows["2320"]
    assert por["opponent_id"] == "2320" and lam["opponent_id"] == "2501"
    assert por["home_away"] == "home"
    assert (por["fgm"], por["fga"], por["fg3m"], por["fg3a"], por["ftm"], por["fta"]) == (28, 46, 10, 18, 22, 30)
    assert (por["oreb"], por["dreb"], por["tov"]) == (7, 35, 31)
    assert (lam["fgm"], lam["fga"], lam["tov"]) == (31, 77, 12)


@pytest.mark.parametrize("team_id", ["2501", "2320"])
def test_box_points_add_up(summary, team_id):
    row = next(r for r in parse_team_box(GAME_ID, summary) if r["team_id"] == team_id)
    assert 2 * row["fgm"] + row["fg3m"] + row["ftm"] == row["points"]


def test_missing_box_score_returns_nothing(summary):
    summary["boxscore"]["teams"] = []
    assert parse_team_box(GAME_ID, summary) == []


def test_turnovers_fall_back_when_total_missing(summary):
    for team in summary["boxscore"]["teams"]:
        team["statistics"] = [s for s in team["statistics"] if s["name"] != "totalTurnovers"]
    rows = {r["team_id"]: r for r in parse_team_box(GAME_ID, summary)}
    assert rows["2501"]["tov"] == 31


# ---------------------------------------------------------------- lines
def test_parse_lines_home_perspective(summary):
    line = parse_lines(GAME_ID, summary)
    # Lamar (away) closed as a 3.5-point favorite, so home Portland is +3.5.
    assert line["home_spread_close"] == 3.5
    assert line["home_spread_open"] == -1.5
    assert line["total_close"] == 163.5
    assert line["home_moneyline_close"] == 124 and line["away_moneyline_close"] == -151


def test_no_lines():
    assert parse_lines(GAME_ID, {"pickcenter": []}) is None


# ---------------------------------------------------------------- raw store
def test_raw_store_roundtrip(tmp_path):
    store = RawStore(tmp_path)
    store.write(store.game_path("123"), {"a": 1})
    assert store.read(store.game_path("123")) == {"a": 1}
    assert store.cached_game_ids() == {"123"}
    assert store.read(store.game_path("999")) is None
    assert not list(tmp_path.rglob("*.tmp"))


# ---------------------------------------------------------------- validation
def _tables(summary, scoreboard):
    teams = pd.DataFrame({"team_id": [str(i) for i in range(365)]})
    games = pd.DataFrame(parse_scoreboard(scoreboard))
    games = games[games["game_id"] == GAME_ID]
    box = pd.DataFrame(parse_team_box(GAME_ID, summary))
    return teams, games, box


def test_validate_clean_data_has_no_issues(summary, scoreboard):
    assert validate(*_tables(summary, scoreboard)) == []


def test_validate_catches_bad_points(summary, scoreboard):
    teams, games, box = _tables(summary, scoreboard)
    box.loc[0, "points"] += 2
    checks = {i["check"] for i in validate(teams, games, box)}
    assert {"points_mismatch", "score_mismatch"} <= checks


def test_validate_catches_missing_box(summary, scoreboard):
    teams, games, box = _tables(summary, scoreboard)
    games = pd.concat([games, games.assign(game_id="555")])
    checks = {i["check"] for i in validate(teams, games, box)}
    assert "missing_box_score" in checks
