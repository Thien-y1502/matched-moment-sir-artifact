from __future__ import annotations

import importlib.util
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "run_c005_colab.py"
SPEC = importlib.util.spec_from_file_location("c005", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
C005 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C005)


class C005Tests(unittest.TestCase):
    def test_second_moment_matching_and_spectral_gap(self) -> None:
        for nx in (32, 48):
            gaussian = C005.spectral_diagnostics(nx, 0.08, "gaussian", 6)
            laplace = C005.spectral_diagnostics(nx, 0.08, "laplace", 6)
            self.assertLess(abs(gaussian["second_moment"] - laplace["second_moment"]), 1e-10)
            self.assertGreater(abs(gaussian["eigenvalue"] - laplace["eigenvalue"]), 1e-3)

    def test_small_simulations_are_finite_and_nonnegative(self) -> None:
        p = replace(C005.EpidemicParameters(), kernel_sigma=0.08, beta0=0.80,
                    beta_heterogeneity=2.0, susceptible_nonlocal_rate=2.0,
                    recovered_nonlocal_rate=2.0)
        for kind in ("gaussian", "laplace"):
            C005.CURRENT_KERNEL_KIND = kind
            run = C005.simulate(nx=32, dt=0.05, horizon=0.5,
                                order_kind="variable", mobility_kind="mixed", p=p)
            self.assertTrue(np.isfinite(run["I"]).all())
            self.assertTrue(run["metrics"]["positive_with_tolerance"])

    def test_factorial_falsifier_is_operational(self) -> None:
        rows = []
        for nx, burden in ((48, 0.005), (64, 0.0052)):
            rows.extend([
                {"nx": nx, "order_kind": "constant", "kernel_kind": "gaussian", "infection_burden": 0.60, "mode6_burden": 0.001, "kernel_second_moment": 0.01, "kernel_lambda_mode6": -0.1},
                {"nx": nx, "order_kind": "variable", "kernel_kind": "gaussian", "infection_burden": 0.58, "mode6_burden": 0.002, "kernel_second_moment": 0.01, "kernel_lambda_mode6": -0.1},
                {"nx": nx, "order_kind": "constant", "kernel_kind": "laplace", "infection_burden": 0.61, "mode6_burden": 0.0015, "kernel_second_moment": 0.01, "kernel_lambda_mode6": -0.08},
                {"nx": nx, "order_kind": "variable", "kernel_kind": "laplace", "infection_burden": 0.585 - burden, "mode6_burden": 0.001, "kernel_second_moment": 0.01, "kernel_lambda_mode6": -0.08},
            ])
        summary = C005.factorial_spectral_analysis(rows, [48, 64])
        self.assertEqual(summary["status"], "PASS")
        self.assertTrue(summary["moment_matching_pass"])


if __name__ == "__main__":
    unittest.main()
