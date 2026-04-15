"""Baseline imputers for the first benchmark iteration."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from manglaria_gaplab.imputers.base import ImputationPayload, ImputerResult


def _copy_columns(payload: ImputationPayload) -> dict[str, list[float | None]]:
    return {name: list(values) for name, values in payload.masked_table.columns.items()}


def _bounded_time_interpolate(values: list[float | None], max_gap_steps: int = 4) -> list[float | None]:
    out = list(values)
    n = len(out)
    idx = 0
    while idx < n:
        if out[idx] is not None:
            idx += 1
            continue
        start = idx
        while idx < n and out[idx] is None:
            idx += 1
        end = idx
        gap = end - start
        left_idx = start - 1
        right_idx = end
        left_value = out[left_idx] if left_idx >= 0 else None
        right_value = out[right_idx] if right_idx < n else None
        if gap <= max_gap_steps and left_value is not None and right_value is not None:
            step = (right_value - left_value) / (gap + 1)
            for offset in range(gap):
                out[start + offset] = left_value + step * (offset + 1)
    return out


class TimeInterpolateLimited:
    """Linear interpolation for small contiguous gaps only."""

    name = "time_interpolate_limited"

    def fit_transform(self, payload: ImputationPayload) -> ImputerResult:
        columns = _copy_columns(payload)
        for name in payload.target_variables:
            columns[name] = _bounded_time_interpolate(columns[name], max_gap_steps=4)
        table = payload.masked_table.copy()
        table.columns = columns
        return ImputerResult(method_name=self.name, imputed_table=table)


class ForwardBackwardFillLimited:
    """Forward then backward fill using nearest available values."""

    name = "ffill_bfill_limited"

    def fit_transform(self, payload: ImputationPayload) -> ImputerResult:
        columns = _copy_columns(payload)
        for name in payload.target_variables:
            values = columns[name]
            last_seen = None
            for idx, value in enumerate(values):
                if value is not None:
                    last_seen = value
                elif last_seen is not None:
                    values[idx] = last_seen
            last_seen = None
            for idx in range(len(values) - 1, -1, -1):
                value = values[idx]
                if value is not None:
                    last_seen = value
                elif last_seen is not None:
                    values[idx] = last_seen
        table = payload.masked_table.copy()
        table.columns = columns
        return ImputerResult(method_name=self.name, imputed_table=table)


class RollingMeanLocal:
    """Fill missing values using a local rolling mean."""

    name = "rolling_mean_local"

    def fit_transform(self, payload: ImputationPayload) -> ImputerResult:
        columns = _copy_columns(payload)
        window_radius = 2
        for name in payload.target_variables:
            values = columns[name]
            out = list(values)
            for idx, value in enumerate(values):
                if value is not None:
                    continue
                neighbors = []
                for jdx in range(max(0, idx - window_radius), min(len(values), idx + window_radius + 1)):
                    candidate = values[jdx]
                    if candidate is not None:
                        neighbors.append(candidate)
                if neighbors:
                    out[idx] = mean(neighbors)
            columns[name] = out
        table = payload.masked_table.copy()
        table.columns = columns
        return ImputerResult(method_name=self.name, imputed_table=table)


class DiurnalClimatology:
    """Fill missing values from the mean value at the same hour and minute."""

    name = "diurnal_climatology"

    def fit_transform(self, payload: ImputationPayload) -> ImputerResult:
        columns = _copy_columns(payload)
        for name in payload.target_variables:
            bucket_map: dict[tuple[int, int], list[float]] = defaultdict(list)
            for ts, value in zip(payload.masked_table.timestamps, columns[name]):
                if value is not None:
                    bucket_map[(ts.hour, ts.minute)].append(value)

            out = list(columns[name])
            for idx, value in enumerate(out):
                if value is not None:
                    continue
                key = (payload.masked_table.timestamps[idx].hour, payload.masked_table.timestamps[idx].minute)
                bucket = bucket_map.get(key, [])
                if bucket:
                    out[idx] = mean(bucket)
            columns[name] = out

        table = payload.masked_table.copy()
        table.columns = columns
        return ImputerResult(method_name=self.name, imputed_table=table)


def baseline_registry() -> dict[str, object]:
    """Return the baseline methods available in iteration 1."""

    methods = [
        TimeInterpolateLimited(),
        ForwardBackwardFillLimited(),
        RollingMeanLocal(),
        DiurnalClimatology(),
    ]
    return {method.name: method for method in methods}
