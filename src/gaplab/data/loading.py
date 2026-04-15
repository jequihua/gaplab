"""CSV loading for benchmark time series."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from manglaria_gaplab.data.contracts import DatasetSpec, TimeSeriesTable


def _parse_timestamp(raw_value: str) -> datetime:
    cleaned = raw_value.strip().replace(" UTC", "")
    return datetime.strptime(cleaned, "%Y-%m-%d %H:%M:%S.%f")


def _parse_float(raw_value: str) -> float | None:
    cleaned = raw_value.strip()
    if cleaned == "":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def load_csv_dataset(
    dataset: DatasetSpec,
    target_variables: list[str],
    predictor_variables: list[str],
) -> TimeSeriesTable:
    """Load a CSV dataset into a simple wide table."""

    path = Path(dataset.data_path)
    required_columns = [dataset.timestamp_col, "site_id", *target_variables, *predictor_variables]

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        missing = [name for name in required_columns if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        timestamps: list[datetime] = []
        numeric_columns = {name: [] for name in dict.fromkeys([*target_variables, *predictor_variables])}
        metadata = {"dataset_id": dataset.dataset_id, "source_path": str(path), "site_id": ""}

        for row in reader:
            timestamps.append(_parse_timestamp(row[dataset.timestamp_col]))
            for name in numeric_columns:
                numeric_columns[name].append(_parse_float(row.get(name, "")))
            if not metadata["site_id"]:
                metadata["site_id"] = row.get("site_id", "")

    return TimeSeriesTable(timestamps=timestamps, columns=numeric_columns, metadata=metadata)
