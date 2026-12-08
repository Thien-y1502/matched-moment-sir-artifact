# Literature and closest-work audit

The search boundary covered nonlocal epidemic PDE/SIR models, temporal-memory
or fractional epidemic equations, spectral/eigenvalue diagnostics, and
nonlocal-to-local moment matching. Primary records inspected include:

1. *Nonlocal diffusive SIR epidemic model with nonlocal infection*,
   Communications in Nonlinear Science and Numerical Simulation (2025), DOI
   `10.1016/j.cnsns.2025.109161`.
2. *Spatiotemporally nonlocal memory epidemic PDE*, Journal of Differential
   Equations (2025), DOI `10.1016/j.jde.2025.113491`.
3. *Nonlocal-to-local limits and fourth-moment correction* (2025), DOI
   `10.1155/aaa/4370558`.
4. The user's P003 source and C003 memory–mobility artifact, copied under
   `lineage/`.

These works establish that nonlocal infection, memory, and higher-moment
corrections are active topics. C005's bounded distinction is the explicit
matched-second-moment factorial contrast and Fourier-mode burden. This is not a
claim that no related formulation exists; a submission would need a refreshed
method-level search and broader closest-work matrix.

## Falsification checks

The candidate fails if second moments are not matched, the interaction changes
sign on the two finest grids, grid change exceeds 0.30, positivity fails, or
the independent integer-order check fails. All are executable in the runner.
