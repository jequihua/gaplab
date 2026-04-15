"""Sorting, deduplication, and frequency regularization."""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

from manglaria_gaplab.data.contracts import TimeSeriesTable


def sort_table(table: TimeSeriesTable) -> TimeSeriesTable:
    """Return the table sorted by timestamp."""

    order = sorted(range(table.row_count()), key=table.timestamps.__getitem__)
    sorted_columns = {
        name: [values[idx] for idx in order]
        for name, values in table.columns.items()
    }
    sorted_timestamps = [table.timestamps[idx] for idx in order]
    return TimeSeriesTable(sorted_timestamps, sorted_columns, dict(table.metadata))


def deduplicate_by_mean(table: TimeSeriesTable) -> TimeSeriesTable:
    """Merge duplicate timestamps by averaging available values."""

    grouped: dict[object, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row_idx, ts in enumerate(table.timestamps):
        for name, values in table.columns.items():
            value = values[row_idx]
            if value is not None:
                grouped[ts][name].append(value)

    unique_timestamps = sorted(grouped.keys())
    merged_columns = {name: [] for name in table.column_names()}

    for ts in unique_timestamps:
        for name in merged_columns:
            bucket = grouped[ts].get(name, [])
            if bucket:
                merged_columns[name].append(sum(bucket) / len(bucket))
            else:
                merged_columns[name].append(None)

    return TimeSeriesTable(unique_timestamps, merged_columns, dict(table.metadata))


def regularize_frequency(table: TimeSeriesTable, freq_minutes: int) -> TimeSeriesTable:
    """Reindex onto a regular grid and keep missing slots as None."""

    if not table.timestamps:
        return table.copy()

    delta = timedelta(minutes=freq_minutes)
    start = min(table.timestamps)
    end = max(table.timestamps)

    index_map = {ts: idx for idx, ts in enumerate(table.timestamps)}
    new_timestamps = []
    new_columns = {name: [] for name in table.column_names()}

    current = start
    while current <= end:
        new_timestamps.append(current)
        if current in index_map:
            src_idx = index_map[current]
            for name, values in table.columns.items():
                new_columns[name].append(values[src_idx])
        else:
            for name in new_columns:
                new_columns[name].append(None)
        current += delta

    return TimeSeriesTable(new_timestamps, new_columns, dict(table.metadata))


def sort_deduplicate_and_regularize(table: TimeSeriesTable, freq_minutes: int) -> TimeSeriesTable:
    """Apply the core preprocessing chain used by the smoke benchmark."""

    return regularize_frequency(deduplicate_by_mean(sort_table(table)), freq_minutes=freq_minutes)
