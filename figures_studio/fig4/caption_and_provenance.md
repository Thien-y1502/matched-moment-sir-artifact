# fig4: Multi-Regime 1D Amplification Phase Heatmaps

## Caption
Multi-regime amplification phase diagrams on the $N=96$ periodic grid ($\tau=0.03, T=12$) reporting total three-operator burden interaction $100\,\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)/\mathcal{B}_{\mathsf{C},\mathrm{loc}}$ (%). Panel (a) varies transmission heterogeneity $a_\beta$ and Caputo modulation $\Delta\alpha$, showing amplification from $0.04\%$ to $3.51\%$ with an interior peak near $a_\beta\approx 2.5$ before high-$\beta$ depletion saturation. Panel (b) varies dispersal scale $\sigma$ and hotspot width $w_r$, identifying maximal interaction ($3.76\%$) when kernel scale matches the localized transmission zone ($\sigma\in[0.12,0.16]$, $w_r\in[0.04,0.06]$).

## Provenance & Visual QA
- Source Data: experiments/results/1d_regime_sweep_het_amp.csv and 1d_regime_sweep_sigma_wr.csv
- `plot_data.csv` SHA-256: `a11dc9dd0e2c7611e561efc5436b9acad27c29961c9846f598d60ff6fb8f15be` (`50` rows)
- Vector Outputs: `fig4.pdf` (pdf.fonttype=42), `fig4.svg` (svg.fonttype=none, live text nodes)
- Raster Preview: `fig4.png` (600 DPI)
- QA Log: Okabe-Ito colorblind-safe palette paired with distinct line styles/markers; checked for overlap and clipping.
