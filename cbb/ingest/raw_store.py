"""Local cache of raw ESPN JSON, exactly as received (summaries trimmed to useful keys).

Layout under data/raw/espn/<season>/:
    teams.json
    conferences/<conference_id>.json
    scoreboard/YYYYMMDD.json
    games/<game_id>.json
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path


class RawStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "scoreboard").mkdir(parents=True, exist_ok=True)
        (self.root / "games").mkdir(parents=True, exist_ok=True)
        (self.root / "conferences").mkdir(parents=True, exist_ok=True)

    # ---- paths ---------------------------------------------------------
    def teams_path(self) -> Path:
        return self.root / "teams.json"

    def conference_path(self, conference_id: str) -> Path:
        return self.root / "conferences" / f"{conference_id}.json"

    def scoreboard_path(self, day: date) -> Path:
        return self.root / "scoreboard" / f"{day:%Y%m%d}.json"

    def game_path(self, game_id: str) -> Path:
        return self.root / "games" / f"{game_id}.json"

    # ---- io ------------------------------------------------------------
    @staticmethod
    def read(path: Path) -> dict | None:
        if not path.exists():
            return None
        return json.loads(path.read_text())

    @staticmethod
    def write(path: Path, payload: dict) -> None:
        """Write atomically: a crash mid-write never leaves a half-written file."""
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")))
        os.replace(tmp, path)

    def cached_game_ids(self) -> set[str]:
        return {p.stem for p in (self.root / "games").glob("*.json")}
