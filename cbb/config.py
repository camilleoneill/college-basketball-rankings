"""Load config.yaml into a typed object."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class IngestConfig:
    refresh_recent_days: int = 3
    request_delay_seconds: float = 0.25
    max_workers: int = 4
    timeout_seconds: float = 20


@dataclass(frozen=True)
class FeaturesConfig:
    recency_half_life_days: float | None = None


@dataclass(frozen=True)
class ModelsConfig:
    ridge_lambda: float = 1.0
    margin_sd: float = 12.4
    resume_benchmark_rank: int = 25
    non_d1_benchmark_win_prob: float = 0.99
    resume_weight: float = 0.6


@dataclass(frozen=True)
class EvaluateConfig:
    min_days_before_first_cutoff: int = 14
    ridge_lambdas: tuple = (0.1, 0.3, 1.0, 3.0)
    recency_half_lives: tuple = (None, 60, 30, 14)
    resume_weights: tuple = (0.4, 0.5, 0.6, 0.7, 0.8)
    margin_sd_recent_weeks: int = 2


@dataclass(frozen=True)
class Config:
    season: int
    season_start: date
    data_dir: Path
    ingest: IngestConfig
    features: FeaturesConfig = FeaturesConfig()
    models: ModelsConfig = ModelsConfig()
    evaluate: EvaluateConfig = EvaluateConfig()

    @property
    def evaluation_dir(self) -> Path:
        return self.data_dir / "evaluation" / str(self.season)

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models" / str(self.season)

    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features" / str(self.season)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / "espn" / str(self.season)

    @property
    def ingested_dir(self) -> Path:
        return self.data_dir / "ingested" / str(self.season)

    @property
    def clean_dir(self) -> Path:
        return self.data_dir / "clean" / str(self.season)


def load_config(path: Path | str | None = None) -> Config:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    raw = yaml.safe_load(path.read_text())
    data_dir = Path(raw.get("data_dir", "data"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    start = raw["season_start"]
    if isinstance(start, str):
        start = date.fromisoformat(start)
    return Config(
        season=int(raw["season"]),
        season_start=start,
        data_dir=data_dir,
        ingest=IngestConfig(**(raw.get("ingest") or {})),
        features=FeaturesConfig(**(raw.get("features") or {})),
        models=ModelsConfig(**(raw.get("models") or {})),
        evaluate=EvaluateConfig(**{k: tuple(v) if isinstance(v, list) else v
                                   for k, v in (raw.get("evaluate") or {}).items()}),
    )
