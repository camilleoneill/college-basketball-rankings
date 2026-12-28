"""Record checks. Pure functions: no network, no files.

Final scores alone can't give an official record: a school may vacate a win weeks later,
and the score stays on the board. ESPN's schedule shows the official record after each
game, so a game that left the record unchanged is one that doesn't count for that team.
"""
from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from cbb.ingest.parse import EASTERN

# Only these ESPN notes justify leaving a finished game out of a record automatically.
EXCLUSION_WORDS = ("vacat", "forfeit")


class RecordMismatch(RuntimeError):
    """A record could not be verified, so rankings must not be published."""


def parse_record(text: str | None) -> tuple[int, int] | None:
    try:
        wins, losses = str(text).split("-")[:2]
        return int(wins), int(losses)
    except ValueError:
        return None


def parse_standings(standings: dict) -> dict[str, tuple[int, int]]:
    """team_id -> official overall (wins, losses)."""
    out: dict[str, tuple[int, int]] = {}

    def walk(node: dict) -> None:
        for entry in node.get("standings", {}).get("entries", []):
            for stat in entry.get("stats", []):
                if stat.get("type") == "total":
                    record = parse_record(stat.get("displayValue") or stat.get("summary"))
                    if record:
                        out[str(entry["team"]["id"])] = record
        for child in node.get("children", []):
            walk(child)

    walk(standings)
    return out


def parse_schedule(schedule: dict, team_id: str, through: date) -> list[dict]:
    """One team's finished games through a date, oldest first, with ESPN's record after each."""
    rows = []
    for event in schedule.get("events", []):
        comp = event["competitions"][0]
        start = datetime.fromisoformat(event["date"].replace("Z", "+00:00"))
        day = start.astimezone(EASTERN).date()
        if not comp["status"]["type"].get("completed") or day > through:
            continue
        me = next(c for c in comp["competitors"] if str(c["id"]) == team_id)
        records = me.get("record") or []
        total = next((r for r in records if r.get("type") == "total"), records[0] if records else {})
        rows.append({
            "game_id": str(event["id"]), "start": start, "game_date": day, "win": bool(me.get("winner")),
            "record_after": parse_record(total.get("displayValue")),
            "note": "; ".join(n["headline"] for n in comp.get("notes") or [] if n.get("headline")),
        })
    return sorted(rows, key=lambda r: r["start"])


def our_records(team_games: pd.DataFrame) -> dict[str, tuple[int, int]]:
    counted = team_games[team_games["counts_in_record"]]
    wins = counted.groupby("team_id")["win"].agg(["sum", "size"])
    records = {t: (int(r["sum"]), int(r["size"] - r["sum"])) for t, r in wins.iterrows()}
    return {t: records.get(t, (0, 0)) for t in team_games["team_id"].unique()}


def compare_with_schedule(ours: pd.DataFrame, schedule: list[dict]) -> dict:
    """Explain one team's record game by game.

    Returns the official record, games to exclude (with ESPN's reason) and any problem
    that can't be safely explained.
    """
    mine = dict(zip(ours["game_id"], ours["win"]))
    theirs = {g["game_id"]: g for g in schedule}
    problems = [f"game {g} is in our data but not on ESPN's schedule" for g in mine if g not in theirs]
    problems += [f"game {g} is on ESPN's schedule but missing from our data" for g in theirs if g not in mine]

    exclude: dict[str, str] = {}
    previous = (0, 0)
    for g in schedule:
        after, gid = g["record_after"], g["game_id"]
        if after is None:
            problems.append(f"ESPN shows no record after game {gid}")
            continue
        if gid in mine and bool(mine[gid]) != g["win"]:
            problems.append(f"game {gid}: we have a {'win' if mine[gid] else 'loss'}, ESPN disagrees")
        if after == previous:
            if any(word in g["note"].lower() for word in EXCLUSION_WORDS):
                exclude[gid] = g["note"]
            else:
                problems.append(f"ESPN doesn't count game {gid} but gives no reason")
        previous = after

    kept = [win for gid, win in mine.items() if gid not in exclude]
    record = (sum(map(bool, kept)), len(kept) - sum(map(bool, kept)))
    if record != previous and not problems:
        problems.append(f"record is {record[0]}-{record[1]}, ESPN says {previous[0]}-{previous[1]}")
    return {"official": previous, "exclude": exclude, "problems": problems}


def check_rankings(rankings: pd.DataFrame, report: dict) -> None:
    """Last gate before publishing: the ranked records are the ones that were verified."""
    official = report.get("official_records", {})
    bad = [f"{t.team_name} {t.wins}-{t.losses} (verified: {official.get(t.team_id, 'never')})"
           for t in rankings.itertuples() if official.get(t.team_id) != f"{t.wins}-{t.losses}"]
    if not report.get("verified") or bad:
        raise RecordMismatch("Not publishing: records are not verified. " + "; ".join(bad[:10]))
