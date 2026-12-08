# fig5: 2D Periodic Spatial Snapshots and Radial High-Wavenumber Spectral Energy

## Caption
Two-dimensional periodic torus ($64\times 64$) infected states at $T=12$ and radial Fourier spectral energy. Panels (a)--(c) display $I(x,y,12)$ under variable-order memory for Local, 2D Gaussian, and 2D Laplace operators matched in isotropic second moment ($M_2=0.02000$, white cross marks risk center $(0.67,0.67)$). Panel (d) plots shell-averaged Fourier energy $E(k_r,12)$, showing that Local diffusion attenuates high-wavenumber modes ($k_r \ge 8$) by more than an order of magnitude relative to the two nonlocal kernels.

## Provenance & Visual QA
- Source Data: experiments/results/2d_snapshots_n64.npz and 2d_radial_spectrum_n64.csv
- `plot_data.csv` SHA-256: `4c0d2f2a43204bc4e33777ec3f9937b6849941af81c6c728cbcc858db77e6d31` (`30` rows)
- Vector Outputs: `fig5.pdf` (pdf.fonttype=42), `fig5.svg` (svg.fonttype=none, live text nodes)
- Raster Preview: `fig5.png` (600 DPI)
- QA Log: Okabe-Ito colorblind-safe palette paired with distinct line styles/markers; checked for overlap and clipping.
