"""Verification: every team's win-loss record must match ESPN before anything is ranked."""
from cbb.verify.pipeline import run_verify
from cbb.verify.records import RecordMismatch, check_rankings

__all__ = ["run_verify", "RecordMismatch", "check_rankings"]
