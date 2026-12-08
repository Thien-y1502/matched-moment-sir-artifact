from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "remote" / "run_c003_colab.py"
SPEC = importlib.util.spec_from_file_location("c003", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
C003 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C003)


class C003Tests(unittest.TestCase):
    def test_spatial_operators_conserve_discrete_mass(self) -> None:
        nx = 48
        dx = 1.0 / nx
        lap = C003.periodic_laplacian(nx, dx)
        nonlocal_operator, moment = C003.compact_nonlocal_operator(nx, dx, 0.08)
        self.assertLess(float(np.max(np.abs(np.asarray(lap.sum(axis=0)).ravel()))), 1e-12)
        self.assertLess(float(np.max(np.abs(np.asarray(nonlocal_operator.sum(axis=0)).ravel()))), 1e-12)
        self.assertGreater(moment, 0.0)

    def test_l1_history_integer_limit_is_previous_state(self) -> None:
        states = np.arange(15.0).reshape(5, 3)
        np.testing.assert_allclose(C003.l1_history(states, 4, 1.0), states[3])

    def test_variable_order_stays_inside_unit_interval(self) -> None:
        p = C003.EpidemicParameters()
        fn = C003.alpha_profile("variable", p, 2.0)
        values = np.array([fn(t) for t in np.linspace(0.0, 2.0, 101)])
        self.assertTrue((values > 0.0).all())
        self.assertTrue((values < 1.0).all())

    def test_small_mixed_run_is_positive(self) -> None:
        run = C003.simulate(
            nx=32,
            dt=0.05,
            horizon=0.3,
            order_kind="variable",
            mobility_kind="mixed",
            p=C003.EpidemicParameters(),
        )
        self.assertTrue(run["metrics"]["positive_with_tolerance"])
        self.assertLess(run["metrics"]["operator_mass_defect"], 1e-10)

    def test_independent_integer_ode_limit(self) -> None:
        check = C003.independent_integer_ode_check()
        self.assertTrue(check["pass"])


if __name__ == "__main__":
    unittest.main()
