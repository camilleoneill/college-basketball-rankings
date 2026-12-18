"""Phase 6b — Render the static web page (docs/index.html) for GitHub Pages.

The page is one self-contained HTML file with every published week embedded, so it
works on GitHub Pages and when opened straight from disk. No build tools needed.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TEMPLATE = Path(__file__).with_name("template.html")


def season_label(season: int) -> str:
    """ESPN season 2027 -> '2026–27'."""
    return f"{season - 1}–{str(season)[-2:]}"


def render_page(weeks: list[dict], season: int, resume_weight: float, generated: datetime | None = None) -> str:
    """weeks: newest first."""
    generated = generated or datetime.now(ZoneInfo("America/New_York"))
    # Embed safely inside <script>: a "</" in any string would otherwise end the tag.
    data = json.dumps(weeks, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    resume_pct = round(resume_weight * 100)
    html = TEMPLATE.read_text()
    replacements = {
        "/*__DATA__*/[]": data,
        "__TITLE__": f"College Basketball Top 25 · {season_label(season)}",
        "__SEASON_LABEL__": season_label(season),
        "__RESUME_PCT__": str(resume_pct),
        "__POWER_PCT__": str(100 - resume_pct),
        "__GENERATED__": generated.strftime("%b %-d, %Y"),
    }
    for key, value in replacements.items():
        html = html.replace(key, value)
    return html


def write_site(docs_dir: Path, weeks: list[dict], season: int, resume_weight: float) -> Path:
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "data").mkdir(exist_ok=True)
    path = docs_dir / "index.html"
    path.write_text(render_page(weeks, season, resume_weight))
    if weeks:
        (docs_dir / "data" / "latest.json").write_text(json.dumps(weeks[0], indent=2, ensure_ascii=False))
    (docs_dir / ".nojekyll").touch()  # serve files as-is on GitHub Pages
    return path
