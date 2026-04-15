"""Data contracts for benchmark-ready time series."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True)
class DatasetSpec:
    """Minimal dataset description for benchmark bookkeeping."""

    dataset_id: str
    site_id: str
    variable_family: str
    temporal_resolution: str
    data_path: str
    timestamp_col: str = "timestamp"
    freq_minutes: int = 30


@dataclass(slots=True)
class VariableSpec:
    """Minimal variable description."""

    name: str
    family: str
    unit: str | None = None


@dataclass(slots=True)
class MaskSpec:
    """Description of one masking request."""

    masking_family: str
    seed: int
    target_variables: list[str]


@dataclass(slots=True)
class TimeSeriesTable:
    """Wide time-indexed table using only standard library data structures."""

    timestamps: list[datetime]
    columns: dict[str, list[float | None]]
    metadata: dict[str, str] = field(default_factory=dict)

    def row_count(self) -> int:
        """Return the number of rows in the table."""

        return len(self.timestamps)

    def column_names(self) -> list[str]:
        """Return the available column names."""

        return list(self.columns.keys())

    def copy(self) -> TimeSeriesTable:
        """Return a shallow data copy safe for mutation."""

        return TimeSeriesTable(
            timestamps=list(self.timestamps),
            columns={name: list(values) for name, values in self.columns.items()},
            metadata=dict(self.metadata),
        )
