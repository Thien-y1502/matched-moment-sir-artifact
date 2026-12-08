# C003 executive summary

## Central scientific question

Does time-varying epidemic memory interact non-additively with compartment-specific mobility after the nonlocal susceptible/recovered operator is matched to a local diffusion by its second moment?

## Lineage and bounded contribution

C003 inherits two published foundations: the variable-order fractional reaction-diffusion SIR model, DOI `10.1016/j.padiff.2026.101373`, and the local-nonlocal heterogeneous SIR mobility model, DOI `10.1016/j.idm.2024.12.003`. The temporal L1 infrastructure is reused from the audited historical work, while the mixed spatial solver and factorial interaction test are new code.

The contribution under test is not the combination “fractional + nonlocal.” It is the matched 2x2 interaction contrast

`Delta_int(Y) = [Y(variable,mixed)-Y(constant,mixed)] - [Y(variable,matched-local)-Y(constant,matched-local)]`.

## Confirmatory evidence state

- Five unit tests: `PASS`.
- Independent integer-order ODE cross-check: `PASS` in local development.
- Positivity and discrete operator mass conservation: `PASS` in local development.
- First short smoke: interaction too small; preserved as negative development evidence.
- Mechanism-focused 12-time-unit local development run: relative burden interaction about `-0.77%`, stable from 64 to 128 points; development evidence only.
- Confirmatory moderate Colab run: `PASS` after the exact frozen source executed
  on an official Colab CPU session and the downloaded ZIP, CRC, manifest, and
  internal SHA-256 entries were checked.
- The relative burden interaction is `-0.007668` (`-0.768%`) at `nx=128`;
  its sign is stable over `nx=64,96,128` and relative grid change is `0.32%`.
- All states remain positive within tolerance, the maximum operator mass defect
  is `5.24e-16`, and the independent integer-order check has error
  `3.89e-7`.

The result supports the bounded matched-budget interaction claim for the stated
periodic 1D model and numerical contract. It does not establish real-world
forecasting, parameter calibration, global stability, arbitrary variable-order
positivity, or Q1 readiness.
