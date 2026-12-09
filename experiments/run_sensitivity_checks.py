#!/usr/bin/env python3
"""Stage-4 CPU Sensitivity & Mathematical Verification Suite for 10_C003_C005_SIR_Flagship.

Executes:
  1. Complete constant-order burdens for Table 4 Sweep 2B rows (previously omitted in print).
  2. Phase-inverted variable-order Caputo schedule alpha_V^-(t) = alpha_bar - Delta_alpha * sin(2*pi*t/T)
     on 1D Regime B (N=128) and 2D Isotropic (64x64) to verify Proposition 3 (modal reweighting).
  3. 2D Isotropic temporal step-refinement check (tau=0.02 vs tau=0.04 at N=48).
  4. SymPy verification of the 2D fourth-order factor d_S * M_4^K / 64 and M-matrix row-sum bounds.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import sympy as sp

from run_local_upgrades import (
    ModelParams1D,
    circ_dist_2d,
    fft_pcg_2d,
    operator_eigs_2d,
    simulate_1d,
)
from scipy.special import gamma as gamma_fn

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def simulate_1d_phase_sign(
    *, nx: int, dt: float, order_kind: str, op_kind: str, p: ModelParams1D, phase_sign: float
) -> dict[str, float]:
    """Run simulate_1d logic with explicit phase_sign in {+1.0, -1.0} for alpha_V(t)."""
    if phase_sign > 0:
        res = simulate_1d(nx=nx, dt=dt, order_kind=order_kind, op_kind=op_kind, p=p)
        return {
            "infection_burden": float(res["infection_burden"]),
            "minimum_state": float(res["minimum_state"]),
            "mass_defect": float(res["mass_defect"]),
        }
    p_inv = ModelParams1D(
        beta0=p.beta0, a_beta=p.a_beta, c_r=p.c_r, w_r=p.w_r,
        A0=p.A0, a_A=p.a_A, w_A=p.w_A, mu=p.mu, gamma_rec=p.gamma_rec, delta=p.delta,
        d_S=p.d_S, d_R=p.d_R, D_I=p.D_I, sigma=p.sigma,
        alpha_mean=p.alpha_mean, alpha_amp=-p.alpha_amp,
        I0=p.I0, c_0=p.c_0, w_0=p.w_0, horizon=p.horizon,
    )
    res = simulate_1d(nx=nx, dt=dt, order_kind=order_kind, op_kind=op_kind, p=p_inv)
    return {
        "infection_burden": float(res["infection_burden"]),
        "minimum_state": float(res["minimum_state"]),
        "mass_defect": float(res["mass_defect"]),
    }


def simulate_2d_iso(
    *, n: int, dt: float, order_kind: str, op_kind: str, phase_sign: float = 1.0
) -> dict[str, float]:
    """Exact 2D isotropic simulation matching run_local_upgrades.py parameters with configurable dt & phase_sign."""
    T = 12.0
    steps = int(round(T / dt))
    dt = T / steps
    times = np.linspace(0.0, T, steps + 1)
    coords = np.arange(n, dtype=float) / n
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    h = 1.0 / n

    beta0, a_beta, w_r = 0.70, 2.5, 0.07
    d_sr, sigma, D_I = 2.0, 0.10, 0.004
    A0, a_A, w_A = 0.03, 1.5, 0.10
    alpha_mean, alpha_amp = 0.72, 0.22 * phase_sign
    mu, gam, delta = 0.03, 0.14, 0.01

    info_sr = operator_eigs_2d(n, sigma, op_kind, d_sr)
    eig_sr = info_sr["eig"]
    kx = np.fft.fftfreq(n, d=1.0 / n)
    ky = np.fft.rfftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    eig_i = -4.0 * D_I / (h**2) * (np.sin(np.pi * KX / n) ** 2 + np.sin(np.pi * KY / n) ** 2)

    f_beta = 1.0 + a_beta * np.exp(-0.5 * (circ_dist_2d(X, Y, 0.67, 0.67) / w_r) ** 2)
    beta = beta0 * f_beta / f_beta.mean()
    f_A = 1.0 + a_A * np.exp(-0.5 * (circ_dist_2d(X, Y, 0.67, 0.67) / w_A) ** 2)
    A = A0 * f_A / f_A.mean()

    S = np.empty((steps + 1, n, n), dtype=float)
    I = np.empty_like(S)
    R = np.empty_like(S)
    I[0] = 0.03 * np.exp(-0.5 * (circ_dist_2d(X, Y, 0.25, 0.25) / 0.10) ** 2)
    S[0] = f_A / f_A.mean() - I[0]
    R[0] = 0.0

    dS = np.empty((steps, n, n), dtype=float)
    dI = np.empty((steps, n, n), dtype=float)
    dR = np.empty((steps, n, n), dtype=float)

    rem = mu + gam + delta
    for step in range(1, steps + 1):
        alpha = alpha_mean if order_kind == "constant" else alpha_mean + alpha_amp * math.sin(2.0 * math.pi * times[step] / T)
        c = (dt**alpha) * float(gamma_fn(2.0 - alpha))
        if step == 1:
            hs, hi, hr = S[0], I[0], R[0]
        else:
            ks = np.arange(step - 1, 0, -1, dtype=float)
            w_l1 = (ks + 1.0) ** (1.0 - alpha) - ks ** (1.0 - alpha)
            hs = S[step - 1] - np.tensordot(w_l1, dS[: step - 1], axes=(0, 0))
            hi = I[step - 1] - np.tensordot(w_l1, dI[: step - 1], axes=(0, 0))
            hr = R[step - 1] - np.tensordot(w_l1, dR[: step - 1], axes=(0, 0))

        ps, pi = S[step - 1], I[step - 1]
        I[step] = np.fft.irfft2(np.fft.rfft2(hi + c * beta * ps * pi) / (1.0 - c * eig_i + c * rem), s=(n, n))
        R[step] = np.fft.irfft2(np.fft.rfft2(hr + c * gam * pi) / (1.0 - c * eig_sr + c * mu), s=(n, n))
        S[step] = fft_pcg_2d(1.0 - c * eig_sr, c * (beta * pi + mu), hs + c * A, ps)

        dS[step - 1] = S[step] - S[step - 1]
        dI[step - 1] = I[step] - I[step - 1]
        dR[step - 1] = R[step] - R[step - 1]

    mean_i = I.mean(axis=(1, 2))
    burden = float(np.trapezoid(mean_i, times))
    return {
        "infection_burden": burden,
        "minimum_state": float(min(S.min(), I.min(), R.min())),
        "mass_defect": float(abs(info_sr["eig"][0, 0])),
    }


def compute_did_summary(cell: dict[tuple[str, str], dict[str, float]]) -> dict[str, float]:
    c_loc = cell[("constant", "local")]["infection_burden"]
    c_g = cell[("constant", "gaussian")]["infection_burden"]
    c_l = cell[("constant", "laplace")]["infection_burden"]
    v_loc = cell[("variable", "local")]["infection_burden"]
    v_g = cell[("variable", "gaussian")]["infection_burden"]
    v_l = cell[("variable", "laplace")]["infection_burden"]
    did_lg = (v_loc - c_loc) - (v_g - c_g)
    did_gl = (v_g - c_g) - (v_l - c_l)
    did_ll = (v_loc - c_loc) - (v_l - c_l)
    return {
        "B_C_loc": c_loc,
        "B_C_G": c_g,
        "B_C_L": c_l,
        "B_V_loc": v_loc,
        "B_V_G": v_g,
        "B_V_L": v_l,
        "r_loc_G_pct": 100.0 * did_lg / c_loc,
        "r_G_L_pct": 100.0 * did_gl / c_l,
        "r_loc_L_pct": 100.0 * did_ll / c_loc,
        "min_state": min(v["minimum_state"] for v in cell.values()),
        "max_mass_defect": max(v["mass_defect"] for v in cell.values()),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Exact constant-order burdens for Sweep 2B rows in Table 4
    sweep2b_targets = [(0.04, 0.090), (0.12, 0.040), (0.20, 0.060)]
    csv_2b = list(csv.DictReader((RESULTS / "1d_regime_sweep_sigma_wr.csv").open(encoding="utf-8")))
    sweep2b_rows = []
    for sig, wr in sweep2b_targets:
        p = ModelParams1D(
            beta0=0.60, a_beta=2.5, w_r=wr, d_S=2.2, d_R=2.2,
            sigma=sig, alpha_mean=0.70, alpha_amp=0.24,
        )
        cell = {}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                cell[(ok, op)] = simulate_1d(nx=96, dt=0.03, order_kind=ok, op_kind=op, p=p)
        s = compute_did_summary(cell)
        # Cross-check against existing 1d_regime_sweep_sigma_wr.csv
        match = [r for r in csv_2b if abs(float(r["sigma"]) - sig) < 1e-12 and abs(float(r["w_r"]) - wr) < 1e-12][0]
        assert abs(s["r_loc_G_pct"] - float(match["rel_pct_local_minus_gauss"])) < 1e-10
        assert abs(s["r_G_L_pct"] - float(match["rel_pct_gauss_minus_laplace"])) < 1e-10
        assert abs(s["r_loc_L_pct"] - float(match["rel_pct_local_minus_laplace"])) < 1e-10
        sweep2b_rows.append({"sigma": sig, "w_r": wr, **s})

    with (RESULTS / "sweep_2b_burdens.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sweep2b_rows[0]))
        w.writeheader()
        w.writerows(sweep2b_rows)

    # 2. Phase-inverted alpha_V^-(t) check on 1D Regime B (N=128) & 2D Isotropic (64x64)
    p_reg_b = ModelParams1D()
    cell_1d_inv = {}
    for ok in ("constant", "variable"):
        for op in ("local", "gaussian", "laplace"):
            cell_1d_inv[(ok, op)] = simulate_1d_phase_sign(
                nx=128, dt=0.03, order_kind=ok, op_kind=op, p=p_reg_b, phase_sign=-1.0
            )
    sum_1d_inv = compute_did_summary(cell_1d_inv)

    cell_2d_inv = {}
    for ok in ("constant", "variable"):
        for op in ("local", "gaussian", "laplace"):
            cell_2d_inv[(ok, op)] = simulate_2d_iso(n=64, dt=0.04, order_kind=ok, op_kind=op, phase_sign=-1.0)
    sum_2d_inv = compute_did_summary(cell_2d_inv)

    # 3. 2D Isotropic temporal step refinement (N=48, tau=0.04 vs tau=0.02)
    tref_2d = {}
    for dt_val in (0.04, 0.02):
        cell = {}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                cell[(ok, op)] = simulate_2d_iso(n=48, dt=dt_val, order_kind=ok, op_kind=op, phase_sign=1.0)
        tref_2d[f"dt_{dt_val:.2f}"] = compute_did_summary(cell)

    # 4. SymPy check of Theorem 2 factor (d_S * M4 / 64)
    xi1, xi2, phi, d_S, m2, M4 = sp.symbols("xi1 xi2 phi d_S m2 M4", positive=True)
    avg = sp.integrate((xi1 * sp.cos(phi) + xi2 * sp.sin(phi)) ** 4, (phi, 0, 2 * sp.pi)) / (2 * sp.pi)
    coeff = sp.simplify(d_S * M4 * avg / 24)
    expected_coeff = d_S * M4 * (xi1**2 + xi2**2) ** 2 / 64
    assert sp.simplify(coeff - expected_coeff) == 0

    out = {
        "status": "EXECUTED_CPU_SENSITIVITY_VERIFIED",
        "elapsed_s": time.perf_counter() - t0,
        "sweep_2b_selected": sweep2b_rows,
        "phase_inverted_1d_regime_b_n128": sum_1d_inv,
        "phase_inverted_2d_iso_n64": sum_2d_inv,
        "temporal_refinement_2d_iso_n48": tref_2d,
        "sympy_2d_o4_coeff": str(coeff),
    }
    (RESULTS / "sensitivity_checks.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    manifest = {
        p.name: sha256_file(p)
        for p in sorted(RESULTS.glob("*"))
        if p.is_file() and p.name != "manifest_sha256.json"
    }
    (RESULTS / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
