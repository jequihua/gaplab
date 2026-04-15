"""Multivariate imputers for the ManglarIA gap-filling lab.

This module provides a K-nearest-neighbor imputer that wraps a
missing-aware distance computation inspired by ImputeGAP's use of
``nan_euclidean_distances`` and scikit-learn's ``KNNImputer``.

The implementation is pure Python (no numpy or scikit-learn required)
but follows the same mathematical contract:

- Distance between two rows is computed over dimensions where *both*
  rows have observed values, then scaled by ``sqrt(n_total / n_valid)``
  to penalise sparse overlap.
- Rows with zero predictor overlap are treated as infinitely distant.
- Only the explicitly named predictor columns form the neighbour space.
- Target columns are never used for distance computation.
- Masked benchmark positions are excluded from the donor pool.

Lab wrapper semantics (preserved from the imputer interface):
- ``target_variables``: columns being imputed and scored
- ``predictor_variables``: context columns used for neighbour search
- Peer-target assistance is NOT enabled — each target is imputed
  independently using only predictor columns for neighbour search.
- The method fills all missing target values (both natural gaps and
  synthetic mask positions).  The runner's reporting layer separates
  heldout recovery from full-series reconstruction.
"""

from __future__ import annotations

import math
from statistics import mean, stdev

from manglaria_gaplab.imputers.base import ImputationPayload, ImputerResult


def _column_stats(
    values: list[float | None],
) -> tuple[float, float]:
    """Return (mean, std) of non-None values.  std=1 if constant or <2 values."""
    finite = [v for v in values if v is not None]
    if len(finite) < 2:
        return (mean(finite) if finite else 0.0, 1.0)
    m = mean(finite)
    s = stdev(finite)
    return (m, s if s > 0 else 1.0)


def _nan_euclidean_distance(
    a: list[float | None],
    b: list[float | None],
) -> float:
    """Compute NaN-aware Euclidean distance following the sklearn /
    ImputeGAP contract.

    For each dimension where both a[i] and b[i] are non-None, accumulate
    the squared difference.  Then scale by sqrt(n_total / n_valid) so
    that partial overlap is penalised proportionally.

    Returns ``float('inf')`` if there is zero overlap.
    """
    n_total = len(a)
    sq_sum = 0.0
    n_valid = 0
    for ai, bi in zip(a, b):
        if ai is not None and bi is not None:
            sq_sum += (ai - bi) ** 2
            n_valid += 1
    if n_valid == 0:
        return float("inf")
    return math.sqrt(sq_sum * n_total / n_valid)


class KNNMultivariate:
    """K-nearest-neighbor multivariate imputer with missing-aware distances.

    Neighbour space:
    - Built from z-scored predictor columns only.
    - Missing predictor values are handled via ``nan_euclidean_distance``
      which skips NaN dimensions and scales by coverage.

    Leakage prevention:
    - Donor rows for a given target must have an observed (non-masked)
      value for that target.
    - Masked benchmark positions are excluded from the donor pool via
      ``payload.mask_map``.

    Fill scope:
    - All missing target values are filled (natural gaps + synthetic
      mask positions).  The benchmark runner distinguishes heldout
      recovery from full-series reconstruction in reporting.
    """

    name = "knn_multivariate"

    def __init__(self, k: int = 5) -> None:
        self.k = k

    def fit_transform(self, payload: ImputationPayload) -> ImputerResult:
        columns = {
            name: list(values)
            for name, values in payload.masked_table.columns.items()
        }
        predictor_names = payload.predictor_variables
        n_rows = payload.masked_table.row_count()
        notes: list[str] = []

        # z-score statistics per predictor (computed from observed data only)
        stats: dict[str, tuple[float, float]] = {}
        for pname in predictor_names:
            stats[pname] = _column_stats(columns[pname])

        def _z_score_row(row_idx: int) -> list[float | None]:
            """Build a z-scored feature vector for *row_idx*.

            Missing predictor values are preserved as None so that
            ``nan_euclidean_distance`` can handle partial overlap.
            """
            vec: list[float | None] = []
            for pname in predictor_names:
                raw = columns[pname][row_idx]
                if raw is None:
                    vec.append(None)
                else:
                    m, s = stats[pname]
                    vec.append((raw - m) / s)
            return vec

        # Pre-compute z-scored feature vectors for all rows
        feature_vectors: list[list[float | None]] = [
            _z_score_row(i) for i in range(n_rows)
        ]

        def _has_any_predictor(row_idx: int) -> bool:
            return any(v is not None for v in feature_vectors[row_idx])

        for target_name in payload.target_variables:
            target_values = columns[target_name]
            mask_indices = set(payload.mask_map.get(target_name, []))

            # Donor pool: rows where target is observed AND not masked
            # AND has at least one predictor value
            donor_indices: list[int] = []
            for i in range(n_rows):
                if (
                    target_values[i] is not None
                    and i not in mask_indices
                    and _has_any_predictor(i)
                ):
                    donor_indices.append(i)

            if not donor_indices:
                notes.append(
                    f"knn_multivariate: no donors available for {target_name}"
                )
                continue

            donor_features = [feature_vectors[i] for i in donor_indices]
            donor_targets = [target_values[i] for i in donor_indices]

            filled_count = 0
            skipped_count = 0

            for row_idx in range(n_rows):
                if target_values[row_idx] is not None:
                    continue
                query = feature_vectors[row_idx]
                if not any(v is not None for v in query):
                    skipped_count += 1
                    continue

                # Compute nan-aware distances to all donors
                distances: list[tuple[float, int]] = []
                for d_idx, d_feat in enumerate(donor_features):
                    dist = _nan_euclidean_distance(query, d_feat)
                    if math.isfinite(dist):
                        distances.append((dist, d_idx))

                if not distances:
                    skipped_count += 1
                    continue

                distances.sort(key=lambda t: t[0])
                top_k = distances[: self.k]

                # Inverse-distance-weighted mean
                total_weight = 0.0
                weighted_sum = 0.0
                for dist, d_idx in top_k:
                    w = 1.0 / (dist + 1e-12)
                    weighted_sum += w * donor_targets[d_idx]
                    total_weight += w

                if total_weight > 0:
                    target_values[row_idx] = weighted_sum / total_weight
                    filled_count += 1

            notes.append(
                f"knn_multivariate: {target_name} filled={filled_count}, "
                f"skipped_no_overlap={skipped_count}, donors={len(donor_indices)}"
            )

        table = payload.masked_table.copy()
        table.columns = columns
        return ImputerResult(method_name=self.name, imputed_table=table, notes=notes)


def multivariate_registry() -> dict[str, object]:
    """Return the multivariate methods available in the current iteration."""
    return {
        KNNMultivariate.name: KNNMultivariate(),
    }
