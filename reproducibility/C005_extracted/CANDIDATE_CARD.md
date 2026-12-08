# C005 — Spectral memory–kernel interaction after moment matching

**Release state:** bounded numerical candidate; not a guarantee of Q1
acceptance.

**Central question.** After matching the discrete second moment of Gaussian and
Laplace nonlocal kernels, does variable-order epidemic memory still interact
with the finite-scale spectral shape of the kernel?

**Proposed contribution.** A 2×2 factorial contrast isolates the non-additive
interaction between temporal order modulation and kernel shape while holding
reaction parameters, grid, horizon, and second moment fixed. The primary
estimand is `(variable−constant)_Gaussian − (variable−constant)_Laplace`, with
mode-6 spectral burden as a secondary diagnostic.

**Executed evidence.** Official Colab CPU confirmation on nx=64,96,128 passes:
relative burden interaction 0.0025536 at nx=128, mode-6 interaction
2.0705×10⁻⁵, grid change 0.00153, and maximum second-moment defect
8.67×10⁻¹⁹. The independent integer-order check passes.

**Boundary.** This is a deterministic periodic 1D SIR simulation, not an
observational epidemic forecast. The effect is modest and requires stronger
kernel families, parameter robustness, and data-informed validation before any
submission claim.
