"""Turn raw ESPN JSON into flat rows. Pure functions: no network, no files.

Ingestion deliberately does *extraction only*. Derived stats (possessions, four
factors, opponent adjustments) belong to later phases.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")

# ESPN stat name -> our column name(s). "a-b" stats split into made/attempted.
_MADE_ATTEMPTED = {
    "fieldGoalsMade-fieldGoalsAttempted": ("fgm", "fga"),
    "threePointFieldGoalsMade-threePointFieldGoalsAttempted": ("fg3m", "fg3a"),
    "freeThrowsMade-freeThrowsAttempted": ("ftm", "fta"),
}
_SINGLE = {
    "offensiveRebounds": "oreb",
    "defensiveRebounds": "dreb",
    "totalRebounds": "reb",
    "assists": "ast",
    "steals": "stl",
    "blocks": "blk",
    "turnovers": "tov_player",
    "teamTurnovers": "tov_team",
    "totalTurnovers": "tov",
    "fouls": "pf",
}
BOX_STAT_COLUMNS = [c for pair in _MADE_ATTEMPTED.values() for c in pair] + list(_SINGLE.values())


def _to_int(value) -> int | None:
    if value is None:
        return None
    try:
        return int(float(str(value).strip()))
    except ValueError:
        return None


def _to_float(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in ("PK", "EVEN"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return None


# ---------------------------------------------------------------- teams
def parse_teams(teams_json: dict) -> list[dict]:
    """One row per Division I team. Conference is attached later from the scoreboards."""
    rows = []
    for league in (teams_json.get("sports") or [{}])[0].get("leagues", []):
        for entry in league.get("teams", []):
            team = entry["team"]
            logo = next(iter(team.get("logos") or []), {}).get("href")
            rows.append(
                {
                    "team_id": str(team["id"]),
                    "team_name": team.get("displayName"),
                    "short_name": team.get("shortDisplayName"),
                    "abbreviation": team.get("abbreviation"),
                    "slug": team.get("slug"),
                    "location": team.get("location"),
                    "logo_url": logo,
                }
            )
    return rows


def team_conference_ids(game_rows: list[dict]) -> dict[str, str]:
    """team_id -> conference id, taken from each team's most recent game."""
    latest: dict[str, tuple] = {}
    for g in game_rows:
        for side in ("home", "away"):
            tid, cid = g[f"{side}_id"], g.get(f"{side}_conference_id")
            if cid and (tid not in latest or g["start_time_utc"] > latest[tid][0]):
                latest[tid] = (g["start_time_utc"], cid)
    return {tid: cid for tid, (_, cid) in latest.items()}


# ---------------------------------------------------------------- games
def parse_scoreboard(scoreboard_json: dict) -> list[dict]:
    """One row per game on a scoreboard date."""
    rows = []
    for event in scoreboard_json.get("events", []):
        comp = event["competitions"][0]
        status = comp["status"]["type"]
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        home, away = teams.get("home"), teams.get("away")
        if home is None or away is None:
            continue

        start_utc = datetime.fromisoformat(event["date"].replace("Z", "+00:00"))
        completed = bool(status.get("completed"))
        periods = len(home.get("linescores") or [])
        notes = comp.get("notes") or []

        rows.append(
            {
                "game_id": str(event["id"]),
                "season": event.get("season", {}).get("year"),
                "season_type": event.get("season", {}).get("type"),  # 2 = regular, 3 = postseason
                "start_time_utc": start_utc,
                "game_date": start_utc.astimezone(EASTERN).date(),
                "status": status.get("name"),
                "completed": completed,
                "neutral_site": bool(comp.get("neutralSite")),
                "conference_game": bool(comp.get("conferenceCompetition")),
                "home_id": str(home["team"]["id"]),
                "home_name": home["team"].get("displayName"),
                "home_conference_id": home["team"].get("conferenceId"),
                "away_id": str(away["team"]["id"]),
                "away_name": away["team"].get("displayName"),
                "away_conference_id": away["team"].get("conferenceId"),
                "home_score": _to_int(home.get("score")) if completed else None,
                "away_score": _to_int(away.get("score")) if completed else None,
                "num_ot": max(periods - 2, 0) if completed and periods else None,
                "venue": (comp.get("venue") or {}).get("fullName"),
                "event_note": notes[0].get("headline") if notes else None,
            }
        )
    return rows


# ---------------------------------------------------------------- box scores
def parse_team_box(game_id: str, summary_json: dict) -> list[dict]:
    """Two rows per game: each team's box-score totals. Empty list if no box score."""
    header_comp = (summary_json.get("header", {}).get("competitions") or [{}])[0]
    scores = {str(c["id"]): _to_int(c.get("score")) for c in header_comp.get("competitors", [])}

    box_teams = summary_json.get("boxscore", {}).get("teams", [])
    if len(box_teams) != 2:
        return []

    rows = []
    for i, entry in enumerate(box_teams):
        team_id = str(entry["team"]["id"])
        opp_id = str(box_teams[1 - i]["team"]["id"])
        stats = {s["name"]: s.get("displayValue") for s in entry.get("statistics", [])}
        if not stats:
            return []

        row = {
            "game_id": str(game_id),
            "team_id": team_id,
            "opponent_id": opp_id,
            "home_away": entry.get("homeAway"),
            "points": scores.get(team_id),
        }
        for espn_name, (made, att) in _MADE_ATTEMPTED.items():
            text = stats.get(espn_name) or ""
            parts = text.split("-")
            row[made], row[att] = (_to_int(parts[0]), _to_int(parts[1])) if len(parts) == 2 else (None, None)
        for espn_name, col in _SINGLE.items():
            row[col] = _to_int(stats.get(espn_name))
        # Older/smaller games sometimes omit totalTurnovers.
        if row["tov"] is None and row["tov_player"] is not None:
            row["tov"] = row["tov_player"] + (row["tov_team"] or 0)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- betting lines
def parse_lines(game_id: str, summary_json: dict) -> dict | None:
    """Closing (and opening) spread and total from the first listed sportsbook.

    Spreads are from the HOME team's view: -5.5 means home favored by 5.5.
    """
    picks = summary_json.get("pickcenter") or []
    if not picks:
        return None
    p = picks[0]
    home_spread = (p.get("pointSpread") or {}).get("home") or {}
    ml = p.get("moneyline") or {}
    return {
        "game_id": str(game_id),
        "provider": (p.get("provider") or {}).get("name"),
        "home_spread_close": _to_float((home_spread.get("close") or {}).get("line")),
        "home_spread_open": _to_float((home_spread.get("open") or {}).get("line")),
        "total_close": _to_float(p.get("overUnder")),
        "home_moneyline_close": _to_float(((ml.get("home") or {}).get("close") or {}).get("odds")),
        "away_moneyline_close": _to_float(((ml.get("away") or {}).get("close") or {}).get("odds")),
    }
