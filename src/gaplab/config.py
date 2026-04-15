"""Configuration contracts and loaders for the gap-filling lab."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass(slots=True)
class BenchmarkConfig:
    """Top-level benchmark configuration."""

    benchmark_id: str
    dataset_id: str
    data_path: str
    variable_family: str
    target_variables: list[str]
    predictor_variables: list[str]
    temporal_resolution: str
    masking_families: list[str]
    methods: list[str]
    structural_metrics: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=lambda: [42])


def load_config(path: str | Path) -> BenchmarkConfig:
    """Load a benchmark configuration from a JSON file."""

    config_path = Path(path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return BenchmarkConfig(**payload)
