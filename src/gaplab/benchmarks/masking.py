"""Masking scenario generation for the benchmark.

Design:
- ``random_dropout`` masks a percentage of observed values at random.
- ``short_gap`` and ``medium_gap`` sample *multiple* non-overlapping
  contiguous windows so the masked count is large enough for stable
  statistics.  Each family targets a minimum masked-count budget
  (default 5% of observed values) drawn as multiple gap windows.
"""

from __future__ import annotations

import random

from manglaria_gaplab.data.contracts import MaskSpec, TimeSeriesTable

# Minimum masked-count budget as a fraction of observed values.
_MIN_BUDGET_FRACTION = 0.05


def _observed_indices(values: list[float | None]) -> list[int]:
    return [idx for idx, value in enumerate(values) if value is not None]


def _sample_random_dropout(
    indices: list[int], rng: random.Random, count: int,
) -> list[int]:
    if not indices:
        return []
    count = max(1, min(count, len(indices)))
    return sorted(rng.sample(indices, count))


def _find_contiguous_starts(
    indices: list[int], gap_length: int,
) -> list[int]:
    """Return all starting positions where a contiguous window of
    *gap_length* observed values exists."""
    index_set = set(indices)
    starts: list[int] = []
    for idx in indices:
        if all((idx + offset) in index_set for offset in range(gap_length)):
            starts.append(idx)
    return starts


def _sample_contiguous_multi(
    indices: list[int],
    rng: random.Random,
    gap_length: int,
    min_budget: int,
) -> list[int]:
    """Sample multiple non-overlapping contiguous windows until the
    masked-count budget is reached or no more windows can be placed."""
    if not indices:
        return []
    masked: list[int] = []
    remaining = set(indices)

    while len(masked) < min_budget:
        starts = _find_contiguous_starts(sorted(remaining), gap_length)
        if not starts:
            break
        start = rng.choice(starts)
        window = list(range(start, start + gap_length))
        masked.extend(window)
        # Remove window positions and a buffer of gap_length on each side
        # to prevent overlapping windows from clustering.
        exclusion = set(range(start - gap_length, start + 2 * gap_length))
        remaining -= exclusion

    return sorted(masked)


def build_mask_map(
    table: TimeSeriesTable, spec: MaskSpec,
) -> dict[str, list[int]]:
    """Build a mask map for each target variable."""
    rng = random.Random(spec.seed)
    mask_map: dict[str, list[int]] = {}

    for name in spec.target_variables:
        observed = _observed_indices(table.columns[name])
        budget = max(10, int(len(observed) * _MIN_BUDGET_FRACTION))

        if spec.masking_family == "random_dropout":
            count = max(1, len(observed) // 20)
            mask_map[name] = _sample_random_dropout(observed, rng, count=count)
        elif spec.masking_family == "short_gap":
            mask_map[name] = _sample_contiguous_multi(
                observed, rng, gap_length=3, min_budget=budget,
            )
        elif spec.masking_family == "medium_gap":
            mask_map[name] = _sample_contiguous_multi(
                observed, rng, gap_length=6, min_budget=budget,
            )
        elif spec.masking_family == "long_gap":
            mask_map[name] = _sample_contiguous_multi(
                observed, rng, gap_length=12, min_budget=budget,
            )
        else:
            raise ValueError(f"Unsupported masking family: {spec.masking_family}")

    return mask_map


def apply_mask(
    table: TimeSeriesTable, mask_map: dict[str, list[int]],
) -> TimeSeriesTable:
    """Apply a mask map to a table."""
    masked = table.copy()
    for name, indices in mask_map.items():
        for idx in indices:
            masked.columns[name][idx] = None
    return masked
