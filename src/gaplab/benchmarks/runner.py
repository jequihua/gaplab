"""Benchmark runner for the ManglarIA gap-filling lab.

Evaluation contract:
- **Pointwise metrics** are computed only on synthetic held-out mask
  positions (heldout recovery).
- **Heldout structural metrics** compare original and imputed series
  restricted to the mask-position neighbourhood.  They isolate the
  benchmark intervention.
- **Full-series structural metrics** compare entire regularized
  original vs fully-imputed series.  They are confounded by natural-gap
  filling and are reported as context, not as the primary ranking signal.
"""

from __future__ import annotations

from pathlib import Path

from manglaria_gaplab.benchmarks.contracts import RunResult
from manglaria_gaplab.benchmarks.masking import apply_mask, build_mask_map
from manglaria_gaplab.benchmarks.metrics_pointwise import summarize_pointwise_metrics
from manglaria_gaplab.config import BenchmarkConfig
from manglaria_gaplab.data.contracts import DatasetSpec, MaskSpec, TimeSeriesTable
from manglaria_gaplab.data.loading import load_csv_dataset
from manglaria_gaplab.data.qc import qc_summary
from manglaria_gaplab.data.regularize import sort_deduplicate_and_regularize
from manglaria_gaplab.downstream.anomalies import anomaly_distribution_drift
from manglaria_gaplab.downstream.diurnal import diurnal_cycle_drift
from manglaria_gaplab.downstream.psd import psd_beta_drift
from manglaria_gaplab.imputers.base import ImputationPayload


def build_method_registry() -> dict[str, object]:
    """Build the full method registry for the current iteration.

    Combines baseline and multivariate methods.
    Imports are done inside the function to avoid circular dependencies
    and to keep registration explicit.
    """
    from manglaria_gaplab.imputers.baselines import baseline_registry
    from manglaria_gaplab.imputers.multivariate import multivariate_registry

    registry: dict[str, object] = {}
    registry.update(baseline_registry())
    registry.update(multivariate_registry())
    return registry


def _dataset_spec(config: BenchmarkConfig, config_path: str | Path) -> DatasetSpec:
    root = Path(config_path).resolve().parent
    data_path = (root / config.data_path).resolve()
    return DatasetSpec(
        dataset_id=config.dataset_id,
        site_id="lakehouse",
        variable_family=config.variable_family,
        temporal_resolution=config.temporal_resolution,
        data_path=str(data_path),
    )


def _paired_mask_values(
    original_values: list[float | None],
    imputed_values: list[float | None],
    indices: list[int],
) -> tuple[list[float], list[float]]:
    truth: list[float] = []
    pred: list[float] = []
    for idx in indices:
        original = original_values[idx]
        imputed = imputed_values[idx]
        if original is None or imputed is None:
            continue
        truth.append(original)
        pred.append(imputed)
    return truth, pred


def _compute_structural_metrics(
    original_table: TimeSeriesTable,
    imputed_table: TimeSeriesTable,
    target_columns: list[str],
) -> dict[str, dict[str, float]]:
    """Compute structural-fidelity metrics between two full tables."""
    metrics: dict[str, dict[str, float]] = {}
    for column in target_columns:
        metrics[column] = {
            "diurnal_cycle_drift": diurnal_cycle_drift(
                original_table, imputed_table, column,
            ),
            "anomaly_distribution_drift": anomaly_distribution_drift(
                original_table, imputed_table, column,
            ),
            "psd_beta_drift": psd_beta_drift(
                original_table, imputed_table, column,
            ),
        }
    return metrics


def _extract_heldout_neighbourhood(
    table: TimeSeriesTable,
    mask_map: dict[str, list[int]],
    target_columns: list[str],
    context_radius: int = 24,
) -> TimeSeriesTable:
    """Return a copy of *table* where values outside the held-out
    neighbourhood are set to None for each target column.

    The neighbourhood for each target is defined as the set of mask
    indices plus *context_radius* steps on each side.  This creates a
    focused sub-series for structural comparison that isolates the
    benchmark intervention region.
    """
    n = table.row_count()
    result = table.copy()
    for column in target_columns:
        indices = mask_map.get(column, [])
        if not indices:
            result.columns[column] = [None] * n
            continue
        keep: set[int] = set()
        for idx in indices:
            for offset in range(-context_radius, context_radius + 1):
                pos = idx + offset
                if 0 <= pos < n:
                    keep.add(pos)
        values = result.columns[column]
        result.columns[column] = [
            values[i] if i in keep else None for i in range(n)
        ]
    return result


def run_benchmark(
    config: BenchmarkConfig,
    config_path: str | Path,
    method_registry: dict[str, object] | None = None,
) -> list[RunResult]:
    """Run the benchmark loop for all configured masking x method combinations.

    If *method_registry* is None the full default registry is used.
    Only methods listed in ``config.methods`` are actually executed.
    """
    dataset = _dataset_spec(config, config_path)
    raw_table = load_csv_dataset(
        dataset, config.target_variables, config.predictor_variables,
    )
    regularized = sort_deduplicate_and_regularize(raw_table, freq_minutes=30)
    quality = qc_summary(raw_table, regularized)

    if method_registry is None:
        method_registry = build_method_registry()

    results: list[RunResult] = []

    for masking_family in config.masking_families:
        for seed in config.seeds:
            mask_spec = MaskSpec(
                masking_family=masking_family,
                seed=seed,
                target_variables=config.target_variables,
            )
            mask_map = build_mask_map(regularized, mask_spec)
            masked_table = apply_mask(regularized, mask_map)
            payload = ImputationPayload(
                original_table=regularized,
                masked_table=masked_table,
                target_variables=config.target_variables,
                predictor_variables=config.predictor_variables,
                mask_map=mask_map,
            )

            for method_name in config.methods:
                if method_name not in method_registry:
                    raise ValueError(
                        f"Method '{method_name}' not found in registry. "
                        f"Available: {sorted(method_registry)}"
                    )
                method = method_registry[method_name]
                imputed = method.fit_transform(payload)

                # --- Pointwise metrics (heldout only) ---
                pointwise: dict[str, dict[str, float]] = {}
                masked_count: dict[str, int] = {}
                for column in config.target_variables:
                    truth, pred = _paired_mask_values(
                        regularized.columns[column],
                        imputed.imputed_table.columns[column],
                        mask_map.get(column, []),
                    )
                    pointwise[column] = summarize_pointwise_metrics(truth, pred)
                    masked_count[column] = len(mask_map.get(column, []))

                # --- Heldout structural metrics ---
                original_neighbourhood = _extract_heldout_neighbourhood(
                    regularized, mask_map, config.target_variables,
                )
                imputed_neighbourhood = _extract_heldout_neighbourhood(
                    imputed.imputed_table, mask_map, config.target_variables,
                )
                heldout_structural = _compute_structural_metrics(
                    original_neighbourhood,
                    imputed_neighbourhood,
                    config.target_variables,
                )

                # --- Full-series structural metrics (confounded) ---
                full_structural = _compute_structural_metrics(
                    regularized,
                    imputed.imputed_table,
                    config.target_variables,
                )

                result = RunResult(
                    benchmark_id=config.benchmark_id,
                    dataset_id=config.dataset_id,
                    method_name=method_name,
                    masking_family=masking_family,
                    seed=seed,
                    masked_count=masked_count,
                    pointwise_metrics=pointwise,
                    heldout_structural_metrics=heldout_structural,
                    full_series_structural_metrics=full_structural,
                    qc_summary=quality,
                    notes=imputed.notes,
                )
                results.append(result)

    return results


# Backward-compatible alias for the original function name.
run_smoke_benchmark = run_benchmark
