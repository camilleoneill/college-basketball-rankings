"""Thin client for ESPN's public (unofficial, unauthenticated) college basketball feed.

Endpoints used:
  * teams       – every Division I team
  * conference  – a conference's name, by id (ids come from the scoreboards)
  * scoreboard  – every D-I game on a given date
  * standings   – every team's current official record
  * schedule    – one team's games, with its official record after each
  * summary     – one game's box score, header, venue and betting lines
"""
from __future__ import annotations

import threading
import time
from datetime import date

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
CORE_URL = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball"
STANDINGS_URL = "https://site.api.espn.com/apis/v2/sports/basketball/mens-college-basketball/standings"
DIVISION_I_GROUP = 50

# The summary endpoint also returns play-by-play, news, video, etc. (~450 KB a game).
# Keep only what the model can use, so the raw cache stays small.
SUMMARY_KEYS_TO_KEEP = ("header", "boxscore", "gameInfo", "pickcenter")


class EspnClient:
    def __init__(self, request_delay_seconds: float = 0.25, timeout_seconds: float = 20):
        self.delay = request_delay_seconds
        self.timeout = timeout_seconds
        self._lock = threading.Lock()
        self._last_request = 0.0

        retry = Retry(
            total=5,
            backoff_factor=1.0,  # 1s, 2s, 4s, ...
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        self.session.headers["User-Agent"] = "cbb-rankings/0.1 (personal research project)"

    def _throttle(self) -> None:
        """Space requests out across all threads."""
        with self._lock:
            wait = self.delay - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def _get(self, path: str, params: dict | None = None, base: str = BASE_URL) -> dict:
        self._throttle()
        resp = self.session.get(f"{base}/{path}" if path else base, params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def teams(self) -> dict:
        """Every Division I team (no conference info)."""
        return self._get("teams", {"groups": DIVISION_I_GROUP, "limit": 500})

    def conference(self, season: int, conference_id: str) -> dict:
        """One conference's name. Lives on ESPN's 'core' API, not the 'site' API."""
        self._throttle()
        url = f"{CORE_URL}/seasons/{season}/types/2/groups/{conference_id}"
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        full = resp.json()
        return {k: full.get(k) for k in ("id", "name", "abbreviation", "shortName")}

    def scoreboard(self, day: date) -> dict:
        return self._get(
            "scoreboard",
            {"dates": day.strftime("%Y%m%d"), "groups": DIVISION_I_GROUP, "limit": 1000},
        )

    def standings(self, season: int) -> dict:
        """Current official records of every Division I team."""
        return self._get("", {"season": season, "group": DIVISION_I_GROUP, "level": 3}, base=STANDINGS_URL)

    def team_schedule(self, team_id: str, season: int, through: date) -> dict:
        """One team's games, with its official record after each."""
        kinds = [2, 3] if through.year == season and through.month >= 3 else [2]  # 3 = postseason
        events = []
        for kind in kinds:
            events += self._get(f"teams/{team_id}/schedule", {"season": season, "seasontype": kind}).get("events", [])
        return {"events": events}

    def summary(self, game_id: str) -> dict:
        full = self._get("summary", {"event": game_id})
        return {k: full[k] for k in SUMMARY_KEYS_TO_KEEP if k in full}
