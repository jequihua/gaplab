"""Diurnal structural-fidelity metrics."""

from __future__ import annotations

from collections import defaultdict

from manglaria_gaplab.data.contracts import TimeSeriesTable


def _diurnal_profile(table: TimeSeriesTable, column: str) -> dict[tuple[int, int], float]:
    buckets: dict[tuple[int, int], list[float]] = defaultdict(list)
    for ts, value in zip(table.timestamps, table.columns[column]):
        if value is not None:
            buckets[(ts.hour, ts.minute)].append(value)
    return {
        key: sum(values) / len(values)
        for key, values in buckets.items()
        if values
    }


def diurnal_cycle_drift(original: TimeSeriesTable, imputed: TimeSeriesTable, column: str) -> float:
    """Mean absolute diurnal profile difference."""

    original_profile = _diurnal_profile(original, column)
    imputed_profile = _diurnal_profile(imputed, column)
    keys = sorted(set(original_profile) & set(imputed_profile))
    if not keys:
        return float("nan")
    diffs = [abs(original_profile[key] - imputed_profile[key]) for key in keys]
    return sum(diffs) / len(diffs)
