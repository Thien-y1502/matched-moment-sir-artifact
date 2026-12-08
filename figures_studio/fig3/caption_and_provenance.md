# fig3: 1D Three-Operator Trajectories and Sign-Reversing Instantaneous Interaction

## Caption
Deterministic one-dimensional three-operator trajectories and temporal difference-in-differences at $N=128$ under Regime B ($\beta_0=0.80, \sigma=0.08$). Panel (a) shows spatial mean infected density across all six factorial arms. Panel (b) decomposes both step contrasts $\delta_{\mathrm{loc},G}(t)$ and $\delta_{G,L}(t)$ alongside their cumulative trapezoidal integrals, demonstrating finite-horizon sign reversal near $t \approx 9.1$ despite positive integrated contrasts.

## Provenance & Visual QA
- Source Data: Reconciled 1D baseline trajectories (reproducibility/frozen_1d_baselines/C005) unified with Local diffusion
- `plot_data.csv` SHA-256: `9be7c5164877b138bd052d1fe24d1ee365326019cf01fde257b670ce39fea0af` (`401` rows)
- Vector Outputs: `fig3.pdf` (pdf.fonttype=42), `fig3.svg` (svg.fonttype=none, live text nodes)
- Raster Preview: `fig3.png` (600 DPI)
- QA Log: Okabe-Ito colorblind-safe palette paired with distinct line styles/markers; checked for overlap and clipping.
