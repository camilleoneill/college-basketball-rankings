"""Tests for Phase 6: snapshots, movement, page data and the rendered page."""
import json
import re
from datetime import date

import pandas as pd
import pytest

from cbb.output.site import render_page, season_label
from cbb.output.snapshot import (
    list_snapshots,
    load_snapshot,
    previous_snapshot,
    save_snapshot,
    week_payload,
)


def rankings(order):
    """A ranking table in the given team order, with every column Phase 6 reads."""
    n = len(order)
    rows = []
    for i, tid in enumerate(order):
        rows.append({
            "rank": i + 1, "team_id": tid, "team_name": f"T{tid}", "conference": "Conf", "wins": 10, "losses": i,
            "score": 2 - i * 0.1, "resume_rank": i + 1, "wab": 2 - i * 0.2, "power_rank": n - i, "adj_em": 30 - i,
            "adj_o": 120.0, "adj_d": 90.0, "adj_tempo": 70.0, "sos_adj_em": float(i),
            **{f"q{q}_{r}": q for q in (1, 2, 3, 4) for r in ("w", "l")},
            "best_wins": "W 80-70 at #3 Tz; W 70-60 vs #9 Ty", "worst_losses": "",
            "adj_efg": 0.5 + i / 100, "adj_opp_efg": 0.5, "adj_tov_pct": 0.18, "adj_opp_tov_pct": 0.18,
            "adj_orb_pct": 0.3, "adj_opp_orb_pct": 0.3, "adj_ftr": 0.35, "adj_opp_ftr": 0.35,
        })
    return pd.DataFrame(rows)


TEAMS = pd.DataFrame({
    "team_id": [str(i) for i in range(40)],
    "location": [f"School {i}" for i in range(40)],
    "team_name": [f"School {i} Mascots" for i in range(40)],
    "logo_url": [f"https://example.com/{i}.png" for i in range(40)],
})
INFO = {"as_of": "2026-12-13", "home_edge_points": 3.21, "settings": {"resume_weight": 0.6, "resume_benchmark_rank": 25}}


def test_snapshot_roundtrip_and_ordering(tmp_path):
    save_snapshot(rankings(["1", "2"]), tmp_path, date(2026, 12, 6))
    save_snapshot(rankings(["2", "1"]), tmp_path, date(2026, 12, 13))
    (tmp_path / "top25_2026-12-13.csv").write_text("not a snapshot")  # must be ignored
    assert list_snapshots(tmp_path) == [date(2026, 12, 6), date(2026, 12, 13)]
    assert previous_snapshot(tmp_path, date(2026, 12, 13)) == date(2026, 12, 6)
    assert previous_snapshot(tmp_path, date(2026, 12, 6)) is None
    snap = load_snapshot(tmp_path, date(2026, 12, 6))
    assert list(snap["team_id"]) == ["1", "2"]  # ids stay strings


def test_movement_new_and_dropped():
    prev_order = [str(i) for i in range(30)]               # team "0" was #1, team "24" was #25
    cur_order = ["5"] + [str(i) for i in range(30) if i != 5 and i != 24] + ["35", "24"]
    cur = rankings(cur_order)
    cur.loc[cur["team_id"] == "35", "rank"] = 25            # newcomer moves into #25
    cur = cur.sort_values("rank", kind="stable")
    payload = week_payload(cur, TEAMS, INFO, date(2026, 12, 13), rankings(prev_order), date(2026, 12, 6))
    by_id = {t["team_id"]: t for t in payload["teams"]}
    assert by_id["5"]["rank"] == 1 and by_id["5"]["prev_rank"] == 6        # ▲5
    assert by_id["35"]["prev_rank"] is None                                 # NEW
    assert by_id["5"]["name"] == "School 5" and by_id["5"]["nickname"] == "Mascots"
    assert payload["prev_as_of"] == "2026-12-06"


def test_dropped_out_lists_former_top25_teams():
    prev = rankings([str(i) for i in range(30)])
    cur = rankings([str(i) for i in range(1, 31)])  # team "0" falls out entirely
    cur = pd.concat([cur, rankings(["0"]).assign(rank=31)])
    payload = week_payload(cur, TEAMS, INFO, date(2026, 12, 13), prev, date(2026, 12, 6))
    assert payload["dropped_out"] == [{"name": "School 0", "prev_rank": 1, "rank": 31}]


def test_payload_fields():
    payload = week_payload(rankings([str(i) for i in range(35)]), TEAMS, INFO, date(2026, 12, 13), None, None)
    assert len(payload["teams"]) == 30  # Top 25 + next 5
    t = payload["teams"][0]
    assert t["record"] == "10-0" and t["quadrants"][0] == [1, 1]
    assert t["best_wins"] == ["W 80-70 at #3 Tz", "W 70-60 vs #9 Ty"] and t["worst_losses"] == []
    assert set(t["factors"]) == {"adj_efg", "adj_opp_efg", "adj_tov_pct", "adj_opp_tov_pct", "adj_orb_pct",
                                 "adj_opp_orb_pct", "adj_ftr", "adj_opp_ftr"}
    assert all(0 <= v <= 100 for v in t["factors"].values())
    # Team "0" has the lowest eFG% of the 35, so its shooting percentile is the lowest.
    assert t["factors"]["adj_efg"] == min(x["factors"]["adj_efg"] for x in payload["teams"])
    assert payload["home_edge_points"] == 3.2 and payload["dropped_out"] == []
    json.dumps(payload)  # must be JSON-serialisable


def test_render_page_embeds_data_safely():
    week = week_payload(rankings([str(i) for i in range(30)]), TEAMS, INFO, date(2026, 12, 13), None, None)
    week["teams"][0]["name"] = "Evil </script><script>alert(1)</script>"
    html = render_page([week], 2027, 0.6)
    assert "</script><script>alert" not in html
    data = re.search(r"const WEEKS = (.*?);\n", html).group(1)
    weeks = json.loads(data.replace("<\\/", "</"))
    assert weeks[0]["teams"][0]["name"].startswith("Evil")
    assert "__" not in re.sub(r"__proto__", "", html.split("<script>")[0])  # every placeholder filled
    assert "Résumé · 60%" in html and "Power · 40%" in html and "2026–27" in html


def test_season_label():
    assert season_label(2027) == "2026–27"
