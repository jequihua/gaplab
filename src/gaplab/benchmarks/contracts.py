"""Benchmark contracts and identifiers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class RunSpec:
    """Minimal description of one benchmark run."""

    benchmark_id: str
    method_name: str
    masking_family: str
    seed: int


@dataclass(slots=True)
class RunResult:
    """Structured result for one benchmark run.

    Evaluation views:
    - ``pointwise_metrics``: computed only on synthetic held-out mask
      positions.  This is the primary benchmark recovery metric.
    - ``heldout_structural_metrics``: structural-fidelity metrics
      computed by comparing the original series (at held-out positions
      and their local context) with the imputed series, restricted to
      the observed-then-masked region.  Isolates the benchmark
      intervention.
    - ``full_series_structural_metrics``: structural-fidelity metrics
      computed on the entire regularized series.  Reflects both
      synthetic mask recovery AND natural-gap filling.  Useful as
      context but confounded — not suitable for method ranking on its
      own.
    """

    benchmark_id: str
    dataset_id: str
    method_name: str
    masking_family: str
    seed: int
    masked_count: dict[str, int]
    pointwise_metrics: dict[str, dict[str, float]]
    heldout_structural_metrics: dict[str, dict[str, float]]
    full_series_structural_metrics: dict[str, dict[str, float]]
    qc_summary: dict[str, object]
    notes: list[str] = field(default_factory=list)
