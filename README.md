# Matched-Moment Spectral--Memory Coupling in a Variable-Order Local--Gaussian--Laplace SIR System Across One- and Two-Dimensional Tori

**Public Reproducibility Code, Benchmark Data, Real Multi-Region Validation, and Publication Figure Artifact (`v2.0.0`)**

Reproducibility artifact for matched-second-moment Local, Gaussian, and Laplace spatial SIR dynamics under constant and variable-order Caputo memory across 1D/2D periodic tori and a ten-region Italian surveillance corridor.

## Repository Structure

- `q1_upgrade/` -- Upgraded Q1 reproducibility suite (`v2.0.0`):
  - `q1_upgrade/code/download_real_epidemic_data.py` -- Downloads official Italian Civil Protection Department (PCM-DPC, CC-BY-4.0) regional COVID-19 surveillance data (`dpc-covid19-ita-regioni.csv`, verified SHA-256 `3438a0a85bdb0bca56a48a2edd0c69f3005d6c1c20c4a2a75bed668a8f01ead7`).
  - `q1_upgrade/code/run_real_epidemic_validation.py` -- Strictly leak-free 7-model multi-region spatial--memory SIR calibration and held-out forecast audit across 10 contiguous mainland Italian regions (46.30M residents; Autumn 2020 wave + Spring 2020 lockdown boundary contrast).
  - `q1_upgrade/code/run_convergence_conservation_audit.py` -- Discrete L1 temporal convergence (`dt in {0.2, 0.1, 0.05, 0.025}`), spatial refinement (`N in {32, 64, 128, 256}`), unconditional M-matrix nonnegativity, and long-horizon (`T=60`) mass-conservation (`< 3.82e-14`) audit.
  - `q1_upgrade/results/` -- Provenance manifest, verified CSV/JSON numerical outputs, and regional forecast tables.
  - `q1_upgrade/figures/` -- Standalone 100%-vector (`imgs=0`) STIX figure generator (`generate_all_figures.py`) and all 9 publication figures (`fig1.pdf`--`fig9.pdf`).
  - `q1_upgrade/SHA256SUMS.txt` -- SHA-256 integrity manifest for all `q1_upgrade/` artifacts.
- `experiments/` -- Original 1D/2D isotropic and anisotropic periodic torus simulation scripts and outputs.
- `reproducibility/` -- Historical baseline verification records.
- `figures_studio/` -- Original v1 figure scripts.
- `requirements.txt`, `SHA256SUMS.txt`, `CITATION.cff`, `.zenodo.json` -- Dependencies, integrity records, and citation metadata.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

Run the fast (< 5 s) CPU-only verification, leak-free `scikit-learn` autoregressive challenger comparison on archived Italian Wave-2 trajectories, and summary plot generator using only `numpy`, `scipy`, `scikit-learn`, and `matplotlib`:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

Generated plots are written to `outputs_cpu/sir_memory_mobility_sklearn_repro.{pdf,png}`.

## Reproducing the Upgraded Q1 Validation & Figures

```bash
pip install numpy scipy pandas matplotlib pymupdf
python q1_upgrade/code/download_real_epidemic_data.py
python q1_upgrade/code/run_real_epidemic_validation.py
python q1_upgrade/code/run_convergence_conservation_audit.py
python q1_upgrade/figures/generate_all_figures.py
```

## License

Released under the [MIT License](LICENSE). Third-party Italian surveillance data fetched by `download_real_epidemic_data.py` is distributed under CC-BY-4.0 by Presidenza del Consiglio dei Ministri -- Dipartimento della Protezione Civile (`https://github.com/pcm-dpc/COVID-19`).
