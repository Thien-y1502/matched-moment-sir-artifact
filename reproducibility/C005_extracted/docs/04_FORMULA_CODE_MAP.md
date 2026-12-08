# Formula-to-code map

| Object | Implementation | Evidence |
|---|---|---|
| Gaussian/Laplace weights | `_kernel_weights` with Laplace bisection on `m2` | `raw_results/metrics_by_condition.csv` |
| Conservative operator | overridden `compact_nonlocal_operator` | mass defect in metrics |
| Variable-order history | inherited `alpha_profile` and `l1_history` | raw time series |
| Infection burden | `simulate` trapezoidal integral of `mean_i` | `infection_burden` column |
| Mode-6 burden | FFT amplitude integrated over time | `mode6_burden` column |
| Factorial contrast | `factorial_spectral_analysis` | `processed_results/summary.json` |
| Spectral figures | `spectral_figures` | editable SVG/PDF plus CSV |

The exact source hash is recorded in `integrity/run_integrity.json`; unit tests
check moment matching, nonnegative finite simulations, and an operational
synthetic falsifier.
