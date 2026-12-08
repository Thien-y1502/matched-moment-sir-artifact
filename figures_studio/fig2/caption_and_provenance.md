# fig2: Matched-Second-Moment Kernel Weights and Exact Discrete Fourier Symbols

## Caption
Discrete kernel weights and exact Fourier symbols at $N=128$ under Regime B ($m_2 = 0.00640$, $d_S=2.0$). Panel (a) shows normalized Gaussian and bisection-matched Laplace weights alongside the local stencil scale, illustrating heavier tails and larger fourth moment for Laplace. Panel (b) plots exact circulant eigenvalues across wavenumbers $q \le 24$ (inset $q \le 8$), confirming quadratic agreement at $q \le 1$ and the monotonic high-wavenumber damping hierarchy $|\lambda_{\mathrm{loc}}(q)| > |\lambda_G(q)| > |\lambda_L(q)|$.

## Provenance & Visual QA
- Source Data: experiments/results/1d_operator_symbols_nx128.csv and analytical discrete kernel matching
- `plot_data.csv` SHA-256: `855c0aaba5d822aa8713a0959e5bef13f2f0ebd07514baab34ab16759afa17a1` (`33` rows)
- Vector Outputs: `fig2.pdf` (pdf.fonttype=42), `fig2.svg` (svg.fonttype=none, live text nodes)
- Raster Preview: `fig2.png` (600 DPI)
- QA Log: Okabe-Ito colorblind-safe palette paired with distinct line styles/markers; checked for overlap and clipping.
