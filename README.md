# ManglarIA Gap-Filling

The ManglarIA Gap-Filling Lab.

## Layout

- `src/manglaria_gaplab/` - internal Python modules
  - `data/` - contracts, CSV loading, regularization, QC
  - `imputers/` - base interface, baselines, multivariate methods
  - `benchmarks/` - contracts, masking, metrics, runner, reporting
  - `downstream/` - structural-fidelity metrics (diurnal, anomaly, PSD)
- `scripts/` - runnable entry points
- `configs/` - benchmark and method configuration files
- `notebooks/` - exploratory notebooks that consume library code
- `tests/` - unit and integration tests (36 tests as of iteration 2)
