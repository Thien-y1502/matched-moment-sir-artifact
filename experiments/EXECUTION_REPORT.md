# Tier-2 Experimental Execution Report (`10_C003_C005_SIR_Flagship`)

## 1. Environment & Determinism
- **Runtime:** Python `3.12.10` (`py -3.12`) on Windows 11 (`AMD64`, 24 CPU threads)
- **Verified Packages:** `numpy 2.2.6`, `scipy 1.18.1`, `sympy 1.14.0`, `matplotlib 3.11.2`
- **Determinism:** All PDE/integro-differential simulations and parameter sweeps are 100% deterministic (zero stochastic seeds; linear systems solved via exact FFT diagonalization for `I`/`R` and FFT-preconditioned Conjugate Gradient at `rtol=1e-13` in 1D / `1e-11` in 2D for `S`).
- **Execution Command:** `py -3.12 experiments/run_local_upgrades.py`
- **Total Wall-Clock Runtime:** `165.07` seconds (`results/environment.json`)

## 2. Reconciled Frozen 1D Baselines & Symbolic Checks
- **SymPy Verification (`results/theory_sympy_verification.json`):**
  - 1D local Taylor symbol: $m_2(- \xi^2/2 + h^2\xi^4/24) + O(\xi^6)$
  - 1D Gaussian–Laplace $O(\xi^4)$ gap: $-m_2^2 \xi^4 / 8$
  - 1D Local–Gaussian $O(\xi^4)$ gap: $m_2 \xi^4 (h^2 - 3 m_2)/24$
  - 2D angular average quartic factor: $(\xi_1^2 + \xi_2^2)^2 / 64$, with isotropic $M_4^G/M_2^2 = 2$ and $M_4^L/M_2^2 = 10/3$.
  - Independent integer-order homogeneous ODE check (`nx=24, dt=0.001, T=0.5`): `max_abs_error = 5.334e-06 <= 5e-4` (`PASS`).
- **Frozen 1D Baseline Reconciliation (`results/frozen_baseline_reconciliation.json`):**
  - `C003` (`Regime A`: $\beta_0=0.42, d_{SR}=0.9, \sigma=0.15$, `Local` vs `Gaussian` at $N=64,96,128$): `max_abs_burden_diff = 4.94e-14` (`-0.76684%` at $N=128$).
  - `C005` (`Regime B`: $\beta_0=0.80, d_{SR}=2.0, \sigma=0.08$, `Gaussian` vs `Laplace` at $N=64,96,128$): `max_abs_burden_diff = 8.97e-13` (`+0.25536%` at $N=128$).

## 3. Summary of New Tier-2 Numerical Results
1. **Unified 1D 3-Operator Benchmark (`results/1d_unified_3op_metrics.csv`, `results/1d_unified_interactions.csv`):**
   - At $N=128$ under Regime A (`C003` params), adding Laplace completes the monotonic ordering: $\mathcal{I}_{\mathcal{B}}(\mathrm{loc}, G) / \mathcal{B}_{\mathsf{C},\mathrm{loc}} = +0.76684\%$ (`G-loc` convention: $-0.76684\%$), $\mathcal{I}_{\mathcal{B}}(G, L) / \mathcal{B}_{\mathsf{C},L} = +0.24617\%$, and total $\mathcal{I}_{\mathcal{B}}(\mathrm{loc}, L) / \mathcal{B}_{\mathsf{C},\mathrm{loc}} = +1.02423\%$.
   - At $N=128$ under Regime B (`C005` params), adding Local completes the same monotonic ordering: $\mathcal{I}_{\mathcal{B}}(\mathrm{loc}, G) / \mathcal{B}_{\mathsf{C},\mathrm{loc}} = +0.45252\%$, $\mathcal{I}_{\mathcal{B}}(G, L) / \mathcal{B}_{\mathsf{C},L} = +0.25536\%$, and total $\mathcal{I}_{\mathcal{B}}(\mathrm{loc}, L) / \mathcal{B}_{\mathsf{C},\mathrm{loc}} = +0.71309\%$.
2. **Temporal Refinement (`results/1d_temporal_convergence.csv`, $N=128$, Regime B, $\tau \in \{0.06, 0.03, 0.015, 0.0075\}$):**
   - $\mathcal{I}_{\mathcal{B}}(\mathrm{loc}, G) / \mathcal{B}_{\mathsf{C},\mathrm{loc}}$ converges smoothly: `0.4609% -> 0.4525% -> 0.4485% -> 0.4466%`.
   - $\mathcal{I}_{\mathcal{B}}(G, L) / \mathcal{B}_{\mathsf{C},L}$ converges smoothly: `0.2690% -> 0.2554% -> 0.2481% -> 0.2443%`.
   - Minimum state density remains `0.0` (strictly nonnegative) across all time steps.
3. **Multi-Regime Amplification Phase Sweeps (`results/1d_regime_sweep_het_amp.csv`, `results/1d_regime_sweep_sigma_wr.csv`):**
   - **Sweep 2A ($a_\beta \times \Delta\alpha$):** Total 3-operator contrast $\mathcal{I}_{\mathcal{B}}(\mathrm{loc}, L)/\mathcal{B}_{\mathsf{C},\mathrm{loc}}$ transitions from `+0.040%` ($a_\beta=0.5, \Delta\alpha=0.04$) to `+3.508%` ($a_\beta=2.5, \Delta\alpha=0.26$), peaking at intermediate heterogeneity before high-$\beta$ saturation reduces mobility sensitivity at $a_\beta=6.0$.
   - **Sweep 2B ($\sigma \times w_r$):** Total 3-operator contrast reaches `+3.757%` (`+2.349%` `Local-vs-Gaussian`, `+1.314%` `Gaussian-vs-Laplace`) when kernel width $\sigma \in [0.12, 0.16]$ matches hotspot width $w_r \in [0.04, 0.06]$.
4. **2D Periodic Spatial Extension (`results/2d_unified_3op_metrics.csv`, `results/2d_unified_interactions.csv`, $N \in \{32, 48, 64\}$):**
   - Exact 2D $M_2$ matching defect between 2D Gaussian and 2D Laplace: `0.0` (`< 1e-17`) at $48\times 48$ and $64\times 64$.
   - Fourth-moment hierarchy at $64\times 64$: $M_4^{\mathrm{loc}} = 4.882\times 10^{-6} < M_4^G = 7.995\times 10^{-4} < M_4^L = 1.187\times 10^{-3}$.
   - 2D interactions at $64\times 64$: `Local-vs-Gaussian = +3.152%`, `Gaussian-vs-Laplace = +1.369%`, `Local-vs-Laplace = +4.605%`, consistent across $32^2, 48^2, 64^2$ with zero negative states (`min_state = 0.0`) and mass defect $\le 4.44\times 10^{-16}$.
   - Radial Fourier spectral energy (`results/2d_radial_spectrum_n64.csv`) confirms nonlocal kernels retain up to $>10\times$ higher mesoscale/high-wavenumber energy ($k_r \ge 8$) than matched-moment local diffusion.

## 4. Artifact Inventory
All outputs reside under `experiments/results/` with full SHA-256 checksums recorded in `experiments/results/manifest_sha256.json`.
