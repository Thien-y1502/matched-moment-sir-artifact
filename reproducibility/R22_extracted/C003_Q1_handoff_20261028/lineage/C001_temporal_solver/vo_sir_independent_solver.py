"""Independent, non-JIT cross-check for the variable-order SIR discretisation.

This module intentionally does not import ``vo_sir_power_study``.  It assembles
the product-integration history with vectorised NumPy expressions and solves
each implicit compartment update with ``scipy.optimize.root``.  It is used as
an audit solver, not as a second source of fitted parameters.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import root


FAMILY_CODE = {"frozen": 0, "mid": 1, "history": 2}


def alpha_at(t: float, theta: np.ndarray, horizon: float) -> float:
    return float(theta[0] + theta[1] * math.sin(2.0 * math.pi * t / horizon + theta[2]))


def beta_at(t: float, beta_logs: np.ndarray, horizon: float) -> float:
    if beta_logs.size == 1:
        return float(math.exp(beta_logs[0]))
    knots = np.linspace(0.0, horizon, beta_logs.size)
    return float(math.exp(np.interp(t, knots, beta_logs)))


def solve_sir_independent(
    steps: int,
    horizon: float,
    theta: np.ndarray,
    beta_logs: np.ndarray,
    recovery: float,
    initial: np.ndarray,
    family: str,
) -> tuple[np.ndarray, dict]:
    """Solve the same implicit L1 equations through an independent code path."""
    if family not in FAMILY_CODE:
        raise ValueError(f"unknown family {family}")
    h = horizon / steps
    grid = np.linspace(0.0, horizon, steps + 1)
    states = np.empty((steps + 1, 3), dtype=float)
    states[0] = np.asarray(initial, dtype=float)
    max_residual = 0.0
    max_root_nfev = 0

    for n in range(1, steps + 1):
        t_n = float(grid[n])
        alpha_n = alpha_at(t_n, theta, horizon)
        if not (0.0 < alpha_n < 1.0):
            raise ValueError("alpha leaves (0,1)")
        midpoint_times = (np.arange(n, dtype=float) + 0.5) * h
        alpha_mid = np.array([alpha_at(float(t), theta, horizon) for t in midpoint_times])
        if FAMILY_CODE[family] == 0:
            exponent = np.full(n, alpha_n)
            normalizer = math.gamma(1.0 - alpha_n)
            normalizers = np.full(n, normalizer)
        elif FAMILY_CODE[family] == 1:
            exponent = alpha_mid
            normalizers = np.full(n, math.gamma(1.0 - alpha_n))
        else:
            exponent = alpha_mid
            normalizers = np.array([math.gamma(1.0 - a) for a in alpha_mid])
        distances_hi = (n - np.arange(n, dtype=float)) * h
        distances_lo = distances_hi - h
        weights = (
            distances_hi ** (1.0 - exponent) - distances_lo ** (1.0 - exponent)
        ) / ((1.0 - exponent) * normalizers * h)
        history = weights[:-1] @ np.diff(states[:n], axis=0) if n > 1 else np.zeros(3)
        newest_weight = float(weights[-1])
        previous = states[n - 1].copy()
        beta_n = beta_at(t_n, beta_logs, horizon)

        def residual(x: np.ndarray) -> np.ndarray:
            s, i, r = x
            incidence = beta_n * s * i
            rhs = np.array([-incidence, incidence - recovery * i, recovery * i])
            return newest_weight * (x - previous) + history - rhs

        solved = root(residual, previous, method="hybr", options={"xtol": 1e-10, "maxfev": 100})
        if not solved.success or not np.all(np.isfinite(solved.x)):
            raise RuntimeError(f"independent root failure at step {n}: {solved.message}")
        states[n] = solved.x
        max_residual = max(max_residual, float(np.max(np.abs(residual(solved.x)))))
        max_root_nfev = max(max_root_nfev, int(getattr(solved, "nfev", 0)))

    initial_total = float(np.sum(initial))
    diagnostics = {
        "max_population_defect": float(np.max(np.abs(np.sum(states, axis=1) - initial_total))),
        "minimum_state": float(np.min(states)),
        "max_equation_residual": max_residual,
        "max_root_nfev": max_root_nfev,
        "solver": "scipy.optimize.root(hybr), pure Python/NumPy history assembly",
    }
    return states, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[80, 160, 320])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    theta = np.array([0.72, 0.08, 0.4])
    beta_cases = {
        "constant_beta": np.array([math.log(1.8)]),
        "hidden_beta_5knots": math.log(1.8) + 0.25 * np.sin(
            2.0 * np.pi * np.linspace(0.0, 6.0, 5) / 6.0 - 0.3
        ),
    }
    initial_cases = {
        "trajectory_1": np.array([0.99, 0.01, 0.0]),
        "trajectory_2": np.array([0.97, 0.03, 0.0]),
    }
    comparison = []
    # Import only in the audit driver, never in the independent solver itself.
    import vo_sir_power_study as reference

    for beta_case, beta_logs in beta_cases.items():
        for initial_case, initial in initial_cases.items():
            for steps in args.steps:
                for family in ("frozen", "mid", "history"):
                    reference_states, reference_diag = reference.solve_sir(
                        steps, 6.0, theta, beta_logs, 0.70, initial, family
                    )
                    independent_states, independent_diag = solve_sir_independent(
                        steps, 6.0, theta, beta_logs, 0.70, initial, family
                    )
                    comparison.append(
                        {
                            "beta_case": beta_case,
                            "initial_case": initial_case,
                            "steps": steps,
                            "family": family,
                            "max_abs_state_difference": float(np.max(np.abs(reference_states - independent_states))),
                            "rmse_state_difference": float(np.sqrt(np.mean((reference_states - independent_states) ** 2))),
                            "reference_population_defect": reference_diag["max_population_defect"],
                            "independent_population_defect": independent_diag["max_population_defect"],
                            "independent_max_equation_residual": independent_diag["max_equation_residual"],
                        }
                    )
    payload = {
        "status": "EXECUTED_INDEPENDENT_SOLVER_CROSS_CHECK",
        "equation": "variable-order Caputo L1 SIR with frozen/mid/history definitions",
        "reference_solver": "vo_sir_power_study._solve_core (Numba/manual Newton)",
        "independent_solver": "scipy.optimize.root(hybr), pure Python/NumPy history assembly",
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__},
        "comparisons": comparison,
        "acceptance_rule": "max state discrepancy must be negligible relative to the fitted operator-family signal and decrease or remain roundoff-level under refinement.",
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
