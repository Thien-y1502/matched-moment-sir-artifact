# Reproducibility and source inventory

## Source of truth

- `src/run_c005_colab.py`: exact runner used for the official confirmation.
- `tests/test_c005.py`: moment, simulation, and falsifier tests.
- `experiment_contract.json`: frozen parameters, estimand, thresholds, and cap.
- `results/colab/extracted_confirm_20261028/`: verified remote output.
- `integrity/run_integrity.json` and `SHA256SUMS.txt`: hash chain.

## Runtime

The official run used the q1-research-os Colab CLI on CPU. Local development
used CPython 3.15 with NumPy/SciPy/Matplotlib. No MATLAB, Mathematica, GPU,
external data, or third-party full text is required. P003/C003 lineage is
included for attribution and audit.

## Reproduction

Run the unit tests and smoke command in `REPRODUCE.md`, then use a new official
session only with an unchanged source hash and the frozen contract. Any change
to sigma, reaction rates, horizon, kernel family, or threshold requires a new
scientific version and a logged deviation.
