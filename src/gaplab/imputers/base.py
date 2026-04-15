"""Base interfaces for imputers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from manglaria_gaplab.data.contracts import TimeSeriesTable


@dataclass(slots=True)
class ImputationPayload:
    """Input payload shared by benchmark-compatible imputers."""

    original_table: TimeSeriesTable
    masked_table: TimeSeriesTable
    target_variables: list[str]
    predictor_variables: list[str]
    mask_map: dict[str, list[int]]


@dataclass(slots=True)
class ImputerResult:
    """Result payload returned by imputers."""

    method_name: str
    imputed_table: TimeSeriesTable
    notes: list[str] = field(default_factory=list)


class Imputer(Protocol):
    """Protocol for benchmark-compatible imputers."""

    name: str

    def fit_transform(self, payload: ImputationPayload) -> ImputerResult:
        """Fit and impute a benchmark payload."""
