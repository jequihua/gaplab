"""Reporting helpers for benchmark runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from manglaria_gaplab.benchmarks.contracts import RunResult


def _result_dir(base_dir: str | Path, benchmark_id: str) -> Path:
    path = Path(base_dir) / benchmark_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _run_payload(result: RunResult) -> dict:
    return {
        "benchmark_id": result.benchmark_id,
        "dataset_id": result.dataset_id,
        "method_name": result.method_name,
        "masking_family": result.masking_family,
        "seed": result.seed,
        "masked_count": result.masked_count,
        "pointwise_metrics": result.pointwise_metrics,
        "heldout_structural_metrics": result.heldout_structural_metrics,
        "full_series_structural_metrics": result.full_series_structural_metrics,
        "qc_summary": result.qc_summary,
        "notes": result.notes,
    }


def write_run_result(result: RunResult, base_dir: str | Path) -> Path:
    """Write one run result to a JSON artifact."""

    path = _result_dir(base_dir, result.benchmark_id) / (
        f"{result.method_name}__{result.masking_family}__seed{result.seed}.json"
    )
    path.write_text(json.dumps(_run_payload(result), indent=2), encoding="utf-8")
    return path


def write_benchmark_summary(
    results: list[RunResult],
    base_dir: str | Path,
    benchmark_id: str,
) -> Path:
    """Write a single benchmark_summary.json aggregating all run results.

    The summary includes:
    - benchmark-level metadata (id, timestamp, counts)
    - per-run compact records
    - a condensed comparison table keyed by (method, masking_family, variable)
    """
    result_dir = _result_dir(base_dir, benchmark_id)
    path = result_dir / "benchmark_summary.json"

    comparison_rows: list[dict] = []
    for r in results:
        for var_name in r.pointwise_metrics:
            pw = r.pointwise_metrics[var_name]
            ho = r.heldout_structural_metrics.get(var_name, {})
            fs = r.full_series_structural_metrics.get(var_name, {})
            comparison_rows.append({
                "method": r.method_name,
                "masking_family": r.masking_family,
                "seed": r.seed,
                "variable": var_name,
                "masked_count": r.masked_count.get(var_name, 0),
                "rmse": pw.get("rmse"),
                "mae": pw.get("mae"),
                "bias": pw.get("bias"),
                "pearson": pw.get("pearson"),
                "heldout_diurnal_drift": ho.get("diurnal_cycle_drift"),
                "heldout_anomaly_drift": ho.get("anomaly_distribution_drift"),
                "heldout_psd_beta_drift": ho.get("psd_beta_drift"),
                "full_series_diurnal_drift": fs.get("diurnal_cycle_drift"),
                "full_series_anomaly_drift": fs.get("anomaly_distribution_drift"),
                "full_series_psd_beta_drift": fs.get("psd_beta_drift"),
            })

    methods_used = sorted({r.method_name for r in results})
    masking_families_used = sorted({r.masking_family for r in results})
    seeds_used = sorted({r.seed for r in results})
    variables_used = sorted(
        {v for r in results for v in r.pointwise_metrics}
    )

    summary = {
        "benchmark_id": benchmark_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_runs": len(results),
        "methods": methods_used,
        "masking_families": masking_families_used,
        "seeds": seeds_used,
        "target_variables": variables_used,
        "qc_summary": results[0].qc_summary if results else {},
        "comparison_table": comparison_rows,
        "runs": [_run_payload(r) for r in results],
    }

    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
