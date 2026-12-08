# C003 idea, gap, and lineage

## Published foundations

1. “Stability analysis of a variable-order fractional reaction-diffusion SIR epidemic model,” DOI `10.1016/j.padiff.2026.101373`: variable-order memory and local spatial diffusion.
2. “Dynamics and asymptotic profiles of a local-nonlocal dispersal SIR epidemic model with spatial heterogeneity,” DOI `10.1016/j.idm.2024.12.003`: nonlocal susceptible/recovered mobility, local infected mobility, positivity, threshold dynamics, and preferred sites.

Both foundations must be cited. C003 is a prospective interaction study, not a correction of either paper.

## Obstruction

Memory and mobility can each alter epidemic trajectories. A direct comparison of one combined model against one baseline cannot determine whether an observed effect is caused by variable order, nonlocal mobility, their interaction, or an unmatched mobility budget.

## Technical object

The technical object is a matched factorial contrast. Nonlocal susceptible/recovered mobility uses `J*u-u`; the local control uses a Laplacian coefficient `D_eq=d m2(J)/2`, matching the kernel second moment. Constant and variable orders share the same mean order. The interaction contrast removes both main effects.

## Mechanism

Variable-order memory reweights the full infection history. A localized heterogeneous birth/transmission field continuously replenishes susceptible density near the risk site. Nonlocal redistribution and moment-matched local diffusion have the same leading second moment but different finite-scale smoothing. A nonzero factorial contrast tests whether historical weighting changes the consequence of that finite-scale mobility difference.

## Non-contribution boundary

No novelty is claimed from fractional calculus, nonlocal diffusion, SIR relabeling, positivity preservation, AI calibration, or a parameter sweep alone. No empirical epidemiological prediction is made. The result is a controlled mathematical-model experiment.

## Falsifier

The mechanism is rejected if the finest-grid relative burden interaction is below `0.5%` and hotspot-dwell interaction below `0.05`, if the interaction changes sign on the two finest grids, if relative grid change exceeds `30%`, or if positivity/independent-limit checks fail.
