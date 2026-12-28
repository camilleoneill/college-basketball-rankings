"""Run the weekly ranking pipeline.

    python run_weekly.py                       # every phase built so far, through yesterday
    python run_weekly.py --through sunday      # games through the most recent Sunday (weekly use)
    python run_weekly.py --through 2026-12-13  # stop at a given date
    python run_weekly.py --skip ingest         # rerun later phases on data already downloaded
    python run_weekly.py --only clean          # run one phase

Phases: ingest → clean → verify → features → models → evaluate → output.
All six phases are built. The page is written to docs/index.html.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from cbb.clean import run_clean
from cbb.config import load_config
from cbb.evaluate import run_evaluate
from cbb.features import run_features
from cbb.ingest import run_ingest
from cbb.models import run_models
from cbb.output import run_output
from cbb.verify import RecordMismatch, run_verify

def parse_through(value: str) -> date:
    """A YYYY-MM-DD date, or 'sunday' for the most recent Sunday before today (US Eastern)."""
    if value.lower() == "sunday":
        today = datetime.now(ZoneInfo("America/New_York")).date()
        return today - timedelta(days=(today.weekday() + 1) % 7 or 7)
    return date.fromisoformat(value)


PHASES = ["ingest", "clean", "verify", "features", "models", "evaluate", "output"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--through", type=parse_through,
                        help="last game date to include: YYYY-MM-DD, or 'sunday' for the most recent Sunday")
    parser.add_argument("--config", help="path to config.yaml")
    parser.add_argument("--only", choices=PHASES, help="run a single phase")
    parser.add_argument("--skip", choices=PHASES, action="append", default=[], help="skip a phase (repeatable)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    phases = [args.only] if args.only else [p for p in PHASES if p not in args.skip]

    for phase in phases:
        print(f"\n=== {phase} ===")
        if phase == "ingest":
            run_ingest(cfg, through=args.through)
        elif phase == "clean":
            run_clean(cfg)
        elif phase == "verify":
            run_verify(cfg)
        elif phase == "features":
            run_features(cfg)
        elif phase == "models":
            run_models(cfg)
        elif phase == "evaluate":
            run_evaluate(cfg)
        elif phase == "output":
            run_output(cfg)


if __name__ == "__main__":
    try:
        main()
    except RecordMismatch as exc:
        raise SystemExit(f"\n{exc}")  # non-zero exit: the weekly job stops before publishing
