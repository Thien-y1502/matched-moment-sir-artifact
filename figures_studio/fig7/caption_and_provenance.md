# fig7: Spatial Grid Stability, Temporal Step Convergence, and Invariant Checks

## Caption
Numerical verification across spatial and temporal refinements. Panel (a) confirms stable signs and sub-percent variation across 1D grids ($N\in\{64,96,128\}$, Regime B) and 2D grids ($N\in\{32,48,64\}$). Panel (b) demonstrates smooth temporal convergence at $N=128$ across $\tau\in\{0.06, 0.03, 0.015, 0.0075\}$ alongside verified discrete nonnegativity ($\min=0.0$), transport conservation ($\le 1.8\times 10^{-15}$), and integer-order ODE consistency ($5.33\times 10^{-6}$).

## Provenance & Visual QA
- Source Data: experiments/results/1d_unified_interactions.csv, 2d_unified_interactions.csv, and 1d_temporal_convergence.csv
- `plot_data.csv` SHA-256: `ca0021e85e60adcc5294f8742932f5c0eaed9a7e0499db37e366451526b5e655` (`4` rows)
- Vector Outputs: `fig7.pdf` (pdf.fonttype=42), `fig7.svg` (svg.fonttype=none, live text nodes)
- Raster Preview: `fig7.png` (600 DPI)
- QA Log: Okabe-Ito colorblind-safe palette paired with distinct line styles/markers; checked for overlap and clipping.
