"""Anomaly-based structural-fidelity metrics."""

from __future__ import annotations

from collections import defaultdict

from manglaria_gaplab.data.contracts import TimeSeriesTable


def _diurnal_means(table: TimeSeriesTable, column: str) -> dict[tuple[int, int], float]:
    buckets: dict[tuple[int, int], list[float]] = defaultdict(list)
    for ts, value in zip(table.timestamps, table.columns[column]):
        if value is not None:
            buckets[(ts.hour, ts.minute)].append(value)
    return {key: (sum(values) / len(values)) for key, values in buckets.items() if values}


def _anomalies(table: TimeSeriesTable, column: str) -> list[float]:
    means = _diurnal_means(table, column)
    out = []
    for ts, value in zip(table.timestamps, table.columns[column]):
        if value is None:
            continue
        mean_value = means.get((ts.hour, ts.minute))
        if mean_value is None:
            continue
        out.append(value - mean_value)
    return out


def anomaly_distribution_drift(original: TimeSeriesTable, imputed: TimeSeriesTable, column: str) -> float:
    """Compare mean absolute deviations of anomaly distributions."""

    original_anom = _anomalies(original, column)
    imputed_anom = _anomalies(imputed, column)
    if not original_anom or not imputed_anom:
        return float("nan")
    original_mad = sum(abs(value) for value in original_anom) / len(original_anom)
    imputed_mad = sum(abs(value) for value in imputed_anom) / len(imputed_anom)
    return abs(original_mad - imputed_mad)
