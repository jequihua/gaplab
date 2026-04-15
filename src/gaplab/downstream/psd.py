"""Lightweight spectral metrics for the smoke benchmark."""

from __future__ import annotations

import cmath
import math

from manglaria_gaplab.data.contracts import TimeSeriesTable


def _finite_series(table: TimeSeriesTable, column: str, max_points: int = 128) -> list[float]:
    values = [value for value in table.columns[column] if value is not None]
    if len(values) <= max_points:
        return values
    step = max(1, len(values) // max_points)
    return values[::step][:max_points]


def _dft_power(values: list[float]) -> tuple[list[float], list[float]]:
    n = len(values)
    freqs = []
    powers = []
    for k in range(1, max(2, n // 2)):
        total = 0j
        for idx, value in enumerate(values):
            angle = -2j * math.pi * k * idx / n
            total += value * cmath.exp(angle)
        power = (total.real ** 2 + total.imag ** 2) / n
        if power > 0:
            freqs.append(float(k))
            powers.append(power)
    return freqs, powers


def _linear_regression(xs: list[float], ys: list[float]) -> float:
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    den = sum((x - x_mean) ** 2 for x in xs)
    if den == 0:
        return float("nan")
    return num / den


def estimate_beta(table: TimeSeriesTable, column: str) -> float:
    """Estimate a coarse PSD beta from a downsampled finite series."""

    values = _finite_series(table, column)
    if len(values) < 16:
        return float("nan")
    freqs, powers = _dft_power(values)
    if len(freqs) < 3:
        return float("nan")
    log_freqs = [math.log10(freq) for freq in freqs]
    log_powers = [math.log10(power) for power in powers]
    slope = _linear_regression(log_freqs, log_powers)
    if math.isnan(slope):
        return float("nan")
    return -slope


def psd_beta_drift(original: TimeSeriesTable, imputed: TimeSeriesTable, column: str) -> float:
    """Absolute difference between two beta estimates."""

    beta_original = estimate_beta(original, column)
    beta_imputed = estimate_beta(imputed, column)
    if math.isnan(beta_original) or math.isnan(beta_imputed):
        return float("nan")
    return abs(beta_original - beta_imputed)
