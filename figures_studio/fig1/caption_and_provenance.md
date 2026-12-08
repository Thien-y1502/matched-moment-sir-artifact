# fig1: Hero 3-Operator Spectral-Memory SIR Architecture

## Caption
Unified three-operator spectral-memory SIR architecture and factorial analysis pipeline. Panel (a) shows the periodic compartmental SIR system on the torus with common type-I variable-order Caputo memory, local infected diffusion, and compartment-matched susceptible/recovered mobility. Panel (b) summarizes the second-moment-matched operator hierarchy ordered by fourth-order kurtosis ($m_4^{\mathrm{loc}} < m_4^G < m_4^L$), where second-moment equality cancels leading $O(\|\boldsymbol{\xi}\|^2)$ differences while preserving an $O(\|\boldsymbol{\xi}\|^4)$ spectral damping gap. Panel (c) links the $2\times 3$ factorial difference-in-differences estimand to the five formal properties and multi-regime 1D/2D numerical studies.

## Provenance & Visual QA
- Source Data: Conceptual mathematical architecture aligned with Theorems 1-5 and experiments/run_local_upgrades.py
- `plot_data.csv` SHA-256: `bff999490dad773c660ae8acf384dd7c7609900a43e3ec0ecb2dedcb854cde24` (`5` rows)
- Vector Outputs: `fig1.pdf` (pdf.fonttype=42), `fig1.svg` (svg.fonttype=none, live text nodes)
- Raster Preview: `fig1.png` (600 DPI)
- QA Log: Okabe-Ito colorblind-safe palette paired with distinct line styles/markers; checked for overlap and clipping.
