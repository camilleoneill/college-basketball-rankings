"""Tests for the record check: vacated wins, unexplained differences, and the publish gate."""
import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from cbb.features.features import add_game_features, team_season
from cbb.verify.pipeline import run_verify
from cbb.verify.records import (
    RecordMismatch,
    check_rankings,
    compare_with_schedule,
    parse_schedule,
    parse_standings,
)

THROUGH = date(2026, 12, 27)


def event(gid, day, won, record, note=None, completed=True, hour="01"):
    return {"id": gid, "date": f"2026-{day}T{hour}:00Z", "competitions": [{
        "status": {"type": {"completed": completed, "state": "post" if completed else "pre"}},
        "notes": [{"headline": note}] if note else [],
        "competitors": [
            {"id": "99", "team": {"id": "99"}, "winner": won,
             "record": [{"type": "total", "displayValue": record}] if record else []},
            {"id": "7", "team": {"id": "7"}, "winner": not won}]}]}


# Mirrors LSU: beat UL Monroe on Nov 18, later vacated.
LSU = {"events": [event("1", "11-14", True, "1-0"), event("2", "11-19", True, "1-0", "LSU win vacated"),
                  event("3", "11-21", True, "2-0")]}


def team_games(wins, team="99"):
    return pd.DataFrame([{"game_id": str(i + 1), "game_date": date(2026, 11, 14 + i), "team_id": team,
                          "team_name": "LSU Tigers", "opponent_name": f"Opp {i + 1}", "win": w, "has_box": True}
                         for i, w in enumerate(wins)])


def compare(wins, schedule):
    return compare_with_schedule(team_games(wins), parse_schedule(schedule, "99", THROUGH))


def standings(records):
    return {"children": [{"standings": {"entries": [
        {"team": {"id": t}, "stats": [{"type": "wins", "displayValue": "9"}, {"type": "total", "displayValue": r}]}
        for t, r in records.items()]}}]}


def test_parse_standings_reads_overall_record():
    assert parse_standings(standings({"99": "12-0", "7": "3-11"})) == {"99": (12, 0), "7": (3, 11)}


def test_schedule_uses_eastern_dates_and_stops_at_cutoff():
    # 01:00 UTC on Dec 28 is still Dec 27 in the East; 20:00 UTC on Dec 28 is not.
    s = {"events": [event("b", "12-28", True, "2-0", hour="20"), event("a", "12-28", True, "1-0"),
                    event("c", "12-20", True, None, completed=False)]}
    assert [g["game_id"] for g in parse_schedule(s, "99", THROUGH)] == ["a"]


def test_vacated_win_is_left_out_with_its_reason():
    r = compare([True, True, True], LSU)
    assert r == {"official": (2, 0), "exclude": {"2": "LSU win vacated"}, "problems": []}


def test_game_missing_from_record_without_a_reason_is_a_problem():
    s = {"events": [event("1", "11-14", True, "1-0"), event("2", "11-19", True, "1-0")]}
    r = compare([True, True], s)
    assert not r["exclude"] and "no reason" in r["problems"][0]


@pytest.mark.parametrize("wins, text", [
    ([True, True], "missing from our data"),
    ([True, True, True, True], "not on ESPN's schedule"),
    ([True, True, False], "ESPN disagrees"),
])
def test_differences_in_games_or_results_are_problems(wins, text):
    assert any(text in p for p in compare(wins, LSU)["problems"])


class FakeClient:
    def __init__(self, records, schedule, scoreboard=None):
        self._standings, self._schedule = standings(records), schedule
        self._scoreboard, self.checked = scoreboard or {"events": []}, []

    def standings(self, season):
        return self._standings

    def scoreboard(self, day):
        return self._scoreboard

    def team_schedule(self, team_id, season, through):
        self.checked.append(team_id)
        return self._schedule


def make_cfg(tmp_path, tg):
    tg.to_parquet(tmp_path / "team_games.parquet", index=False)
    (tmp_path / "ingest_report.json").write_text(json.dumps({"through": str(THROUGH)}))
    return SimpleNamespace(clean_dir=tmp_path, ingested_dir=tmp_path, season=2027,
                           ingest=SimpleNamespace(request_delay_seconds=0, timeout_seconds=1, max_workers=2))


def quiet(*_):
    pass


def test_run_verify_marks_only_the_vacated_game(tmp_path):
    opponent = team_games([False, False, False], team="7")  # beaten each time; only game 2 is vacated
    cfg = make_cfg(tmp_path, pd.concat([team_games([True, True, True]), opponent]))
    report = run_verify(cfg, FakeClient({"99": "2-0", "7": "0-3"}, LSU), today=date(2026, 12, 28), log=quiet)
    saved = pd.read_parquet(tmp_path / "team_games.parquet")
    assert list(saved["counts_in_record"]) == [True, False, True, True, True, True]
    assert list(saved["has_box"]) == [True, False, True] * 2  # out of both teams' power ratings
    assert report["verified"] and report["official_records"] == {"99": "2-0", "7": "0-3"}
    assert report["excluded"][0]["reason"] == "LSU win vacated"


def test_run_verify_stops_on_unexplained_mismatch(tmp_path):
    cfg = make_cfg(tmp_path, team_games([True, True]))
    with pytest.raises(RecordMismatch, match="LSU Tigers"):
        run_verify(cfg, FakeClient({"99": "3-0"}, LSU), today=date(2026, 12, 28), log=quiet)
    assert json.loads((tmp_path / "record_report.json").read_text())["verified"] is False


def test_matching_team_that_played_since_cutoff_is_still_checked(tmp_path):
    # Standings say 3-0 and so do we, but one of ESPN's wins came after the cutoff:
    # the totals agree only because a vacated win hides behind a new one.
    cfg = make_cfg(tmp_path, team_games([True, True, True]))
    client = FakeClient({"99": "3-0"}, LSU, {"events": [event("4", "12-28", True, "3-0")]})
    report = run_verify(cfg, client, today=date(2026, 12, 28), log=quiet)
    assert client.checked == ["99"] and report["official_records"]["99"] == "2-0"


def test_publish_gate():
    ranks = pd.DataFrame([{"team_id": "99", "team_name": "LSU Tigers", "wins": 13, "losses": 0}])
    check_rankings(ranks, {"verified": True, "official_records": {"99": "13-0"}})
    for report in ({}, {"verified": True, "official_records": {"99": "12-0"}},
                   {"verified": False, "official_records": {"99": "13-0"}}):
        with pytest.raises(RecordMismatch):
            check_rankings(ranks, report)


def test_vacated_win_leaves_record_and_stats():
    stats = {s: 10 for s in ("fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "dreb", "tov")}
    tg = team_games([True, True]).assign(
        conference="SEC", opponent_id="7", opp_is_d1=True, location="H", points=80, opp_points=70, margin=10,
        minutes=40, has_box=[True, False], counts_in_record=[True, False], **stats, **{f"opp_{k}": v for k, v in stats.items()})
    row = team_season(add_game_features(tg, as_of=date(2026, 11, 30))).iloc[0]
    assert (row["wins"], row["losses"], row["stat_games"]) == (1, 0, 1)
