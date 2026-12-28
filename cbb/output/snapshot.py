"""Phase 6a — Weekly snapshots.

Each run saves the full ranking as data/snapshots/<season>/<as_of>.csv. These are the
record of what was published, so next week's movement ("▲3", "NEW") is measured against
what you actually saw, even if settings change later.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

# Adjusted four factors -> True if higher is better.
FACTOR_DIRECTION = {
    "adj_efg": True, "adj_tov_pct": False, "adj_orb_pct": True, "adj_ftr": True,
    "adj_opp_efg": False, "adj_opp_tov_pct": True, "adj_opp_orb_pct": False, "adj_opp_ftr": False,
}
SNAPSHOT_COLUMNS = ["rank", "team_id", "team_name", "conference", "wins", "losses", "score",
                    "resume_rank", "wab", "power_rank", "adj_em"]


def snapshot_dir(data_dir: Path, season: int) -> Path:
    return Path(data_dir) / "snapshots" / str(season)


def save_snapshot(rankings: pd.DataFrame, folder: Path, as_of: date) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{as_of.isoformat()}.csv"
    rankings[SNAPSHOT_COLUMNS].to_csv(path, index=False)
    return path


def list_snapshots(folder: Path) -> list[date]:
    if not folder.exists():
        return []
    return sorted(date.fromisoformat(p.stem) for p in folder.glob("????-??-??.csv"))


def load_snapshot(folder: Path, as_of: date) -> pd.DataFrame:
    return pd.read_csv(folder / f"{as_of.isoformat()}.csv", dtype={"team_id": str})


def previous_snapshot(folder: Path, as_of: date) -> date | None:
    earlier = [d for d in list_snapshots(folder) if d < as_of]
    return earlier[-1] if earlier else None


def percentiles(rankings: pd.DataFrame) -> pd.DataFrame:
    """D-I percentile (0–100, 100 = best) of each adjusted factor, plus SOS rank."""
    out = pd.DataFrame({"team_id": rankings["team_id"]})
    for col, high in FACTOR_DIRECTION.items():
        if col in rankings:
            out[col + "_pct"] = (rankings[col].rank(pct=True, ascending=high) * 100).round().astype(int)
    out["sos_rank"] = rankings["sos_adj_em"].rank(ascending=False, method="min").astype(int)
    return out


def week_payload(rankings: pd.DataFrame, teams: pd.DataFrame, info: dict, as_of: date,
                 prev: pd.DataFrame | None, prev_as_of: date | None, show: int = 30,
                 excluded: list[dict] | None = None) -> dict:
    """Everything the web page needs for one week, as plain JSON-ready data."""
    r = rankings.merge(percentiles(rankings), on="team_id")
    meta = teams.set_index("team_id")
    prev_rank = prev.set_index("team_id")["rank"] if prev is not None else pd.Series(dtype=int)

    rows = []
    for _, t in r.head(show).iterrows():
        tid = t["team_id"]
        pr = prev_rank.get(tid)
        rows.append({
            "rank": int(t["rank"]),
            "prev_rank": int(pr) if pr is not None and pd.notna(pr) else None,
            "team_id": tid,
            "name": meta.at[tid, "location"] if tid in meta.index else t["team_name"],
            "nickname": (meta.at[tid, "team_name"] or "").replace(meta.at[tid, "location"] or "", "").strip()
                        if tid in meta.index else "",
            "conference": t["conference"],
            "logo": meta.at[tid, "logo_url"] if tid in meta.index else None,
            "record": f"{int(t['wins'])}-{int(t['losses'])}",
            "score": round(float(t["score"]), 3),
            "wab": round(float(t["wab"]), 2),
            "resume_rank": int(t["resume_rank"]),
            "adj_em": round(float(t["adj_em"]), 1),
            "adj_o": round(float(t["adj_o"]), 1),
            "adj_d": round(float(t["adj_d"]), 1),
            "adj_tempo": round(float(t["adj_tempo"]), 1),
            "power_rank": int(t["power_rank"]),
            "sos_rank": int(t["sos_rank"]),
            "quadrants": [[int(t[f"q{q}_w"]), int(t[f"q{q}_l"])] for q in (1, 2, 3, 4)],
            "best_wins": [s for s in (t["best_wins"] or "").split("; ") if s],
            "worst_losses": [s for s in (t["worst_losses"] or "").split("; ") if s],
            "factors": {k: int(t[k + "_pct"]) for k in FACTOR_DIRECTION if k + "_pct" in t.index},
        })

    dropped = []
    if prev is not None:
        shown_top = set(r.head(25)["team_id"])
        cur_rank = r.set_index("team_id")["rank"]
        for _, p in prev[prev["rank"] <= 25].iterrows():
            if p["team_id"] not in shown_top:
                tid = p["team_id"]
                dropped.append({"name": meta.at[tid, "location"] if tid in meta.index else p["team_name"],
                                "prev_rank": int(p["rank"]), "rank": int(cur_rank.get(tid, 0)) or None})

    return {
        "as_of": as_of.isoformat(),
        "prev_as_of": prev_as_of.isoformat() if prev_as_of else None,
        "teams": rows,
        "dropped_out": sorted(dropped, key=lambda d: d["prev_rank"]),
        "home_edge_points": round(info.get("home_edge_points", float("nan")), 1),
        "resume_weight": info.get("settings", {}).get("resume_weight"),
        "benchmark_rank": info.get("settings", {}).get("resume_benchmark_rank"),
        "games_through": info.get("as_of"),
        "record_notes": [
            f"{meta.at[x['team_id'], 'location']}'s record leaves out its "
            f"{date.fromisoformat(x['game_date']).strftime('%b %-d')} {x['result']} vs. {x['opponent']} ({x['reason']})."
            for x in excluded or [] if x["team_id"] in {row["team_id"] for row in rows}
        ],
    }
