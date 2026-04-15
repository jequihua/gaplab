"""Pointwise benchmark metrics."""

from __future__ import annotations

import math


def _safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def rmse(truth: list[float], pred: list[float]) -> float:
    return math.sqrt(_safe_mean([(a - b) ** 2 for a, b in zip(truth, pred)]))


def mae(truth: list[float], pred: list[float]) -> float:
    return _safe_mean([abs(a - b) for a, b in zip(truth, pred)])


def bias(truth: list[float], pred: list[float]) -> float:
    return _safe_mean([b - a for a, b in zip(truth, pred)])


def pearson_correlation(truth: list[float], pred: list[float]) -> float:
    if len(truth) < 2 or len(pred) < 2:
        return float("nan")
    truth_mean = _safe_mean(truth)
    pred_mean = _safe_mean(pred)
    num = sum((a - truth_mean) * (b - pred_mean) for a, b in zip(truth, pred))
    den_truth = math.sqrt(sum((a - truth_mean) ** 2 for a in truth))
    den_pred = math.sqrt(sum((b - pred_mean) ** 2 for b in pred))
    if den_truth == 0 or den_pred == 0:
        return float("nan")
    return num / (den_truth * den_pred)


def summarize_pointwise_metrics(truth: list[float], pred: list[float]) -> dict[str, float]:
    """Summarize the core pointwise metrics."""

    return {
        "rmse": rmse(truth, pred),
        "mae": mae(truth, pred),
        "bias": bias(truth, pred),
        "pearson": pearson_correlation(truth, pred),
    }
