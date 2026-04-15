"""Quality-control summaries for the benchmark."""

from __future__ import annotations

from collections import Counter

from manglaria_gaplab.data.contracts import TimeSeriesTable


def duplicate_count(table: TimeSeriesTable) -> int:
    """Count duplicate timestamps."""
    counts = Counter(table.timestamps)
    return sum(count - 1 for count in counts.values() if count > 1)


def gap_run_lengths(values: list[float | None]) -> list[int]:
    """Return a sorted list of contiguous-gap lengths for one column."""
    runs: list[int] = []
    current_run = 0
    for v in values:
        if v is None:
            current_run += 1
        else:
            if current_run > 0:
                runs.append(current_run)
            current_run = 0
    if current_run > 0:
        runs.append(current_run)
    runs.sort()
    return runs


def missing_summary(table: TimeSeriesTable) -> list[dict[str, object]]:
    """Summarize missingness by column with gap-run statistics."""
    rows: list[dict[str, object]] = []
    total = table.row_count()
    for name, values in table.columns.items():
        missing = sum(1 for v in values if v is None)
        observed = total - missing
        runs = gap_run_lengths(values)
        entry: dict[str, object] = {
            "column": name,
            "total_rows": total,
            "observed_count": observed,
            "missing_count": missing,
            "missing_pct": round((missing / total) * 100, 3) if total else 0.0,
            "coverage_pct": round((observed / total) * 100, 3) if total else 0.0,
            "gap_runs": len(runs),
        }
        if runs:
            entry["gap_length_min"] = runs[0]
            entry["gap_length_max"] = runs[-1]
            n = len(runs)
            if n % 2 == 1:
                entry["gap_length_median"] = runs[n // 2]
            else:
                entry["gap_length_median"] = (runs[n // 2 - 1] + runs[n // 2]) / 2
        rows.append(entry)
    return rows


def qc_summary(
    raw_table: TimeSeriesTable, regularized_table: TimeSeriesTable,
) -> dict[str, object]:
    """Return a compact QC summary."""
    return {
        "raw_rows": raw_table.row_count(),
        "regularized_rows": regularized_table.row_count(),
        "duplicate_timestamps": duplicate_count(raw_table),
        "is_chronologically_sorted": raw_table.timestamps == sorted(raw_table.timestamps),
        "missing_by_column": missing_summary(regularized_table),
    }
