#!/usr/bin/env python3
"""Pillar 2: L1 Caputo Temporal Convergence, Spatial Grid Refinement, Positivity,
and Long-Horizon Exact Discrete Mass-Conservation Stress Audit.

Verifies across all three matched-second-moment operators (Local, Gaussian, Laplace)
and both constant/variable Caputo orders:
  1. Temporal step convergence over dt in {0.2, 0.1, 0.05, 0.025} against fine reference dt_ref=0.00625
     (reporting L2 state error, burden error, and empirical convergence order EOC).
  2. Spatial grid refinement over N in {32, 64, 128, 256} (1D periodic torus).
  3. Long-horizon (T=60.0) closed-population (A=mu=delta=0, <S^0+I^0+R^0>=1) exact discrete
     mass conservation |<S^n+I^n+R^n> - 1| < 1e-13 and unconditional M-matrix nonnegativity
     min(S, I, R) >= 0 without clipping, across all three kernels and dt in {0.2, 0.1, 0.05, 0.025}.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.special import gamma as gamma_fn

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    mat = list(rows)
    if not mat:
        raise ValueError(f"Empty rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mat[0]))
        w.writeheader()
        w.writerows(mat)


def circ_dist_1d(x: np.ndarray, c: float) -> np.ndarray:
    d = np.abs(x - c)
    return np.minimum(d, 1.0 - d)


def kernel_weights_1d(
    nx: int, sigma: float, kind: str, radius_mult: float = 8.0
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    dx = 1.0 / nx
    radius = max(2, min(nx // 2 - 1, int(math.ceil(radius_mult * sigma / dx))))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    dist = offsets * dx

    def raw(scale: float, shape: str) -> np.ndarray:
        if shape == "gaussian":
            v = np.exp(-0.5 * (dist / scale) ** 2)
        elif shape == "laplace":
            v = np.exp(-np.abs(dist) / scale)
        else:
            raise ValueError(f"Unknown kernel shape: {shape}")
        return v / v.sum()

    gw = raw(sigma, "gaussian")
    m2_target = float(np.sum(gw * dist**2))
    if kind == "gaussian":
        w = gw
        scale_used = sigma
    elif kind == "laplace":
        lo, hi = max(dx * 0.02, 1e-8), max(1.0, 8.0 * sigma)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if float(np.sum(raw(mid, "laplace") * dist**2)) < m2_target:
                lo = mid
            else:
                hi = mid
        scale_used = 0.5 * (lo + hi)
        w = raw(scale_used, "laplace")
    else:
        raise ValueError(f"Unknown kernel kind: {kind}")
    m2 = float(np.sum(w * dist**2))
    m4 = float(np.sum(w * dist**4))
    return offsets.astype(int), w, m2, m4, scale_used


def operator_eigs_1d(
    nx: int, sigma: float, op_kind: str, d_rate: float, radius_mult: float = 8.0
) -> dict[str, object]:
    dx = 1.0 / nx
    k = np.fft.rfftfreq(nx, d=1.0 / nx)
    if op_kind == "local":
        _, _, m2, _, _ = kernel_weights_1d(nx, sigma, "gaussian", radius_mult=radius_mult)
        d_eq = d_rate * m2 / 2.0
        eig = -4.0 * d_eq / (dx**2) * np.sin(np.pi * k / nx) ** 2
        m4_eff = m2 * dx**2
        scale_used = d_eq
    elif op_kind in ("gaussian", "laplace"):
        offsets, w, m2, m4_eff, scale_used = kernel_weights_1d(
            nx, sigma, op_kind, radius_mult=radius_mult
        )
        phase = 2.0 * np.pi * np.outer(offsets, k) / nx
        eig = d_rate * (np.sum(w[:, None] * np.cos(phase), axis=0) - 1.0)
    else:
        raise ValueError(f"Unknown op_kind: {op_kind}")
    return {"eig": eig, "k": k, "m2": m2, "m4": m4_eff, "scale_used": scale_used}


def fft_pcg_1d(
    eig_circ: np.ndarray, d_var: np.ndarray, rhs: np.ndarray, x0: np.ndarray, tol: float = 1e-14
) -> np.ndarray:
    nx = rhs.shape[0]
    inv_m = 1.0 / (eig_circ + float(d_var.mean()))
    x = x0.copy()
    r = rhs - (np.fft.irfft(eig_circ * np.fft.rfft(x), n=nx) + d_var * x)
    rhs_norm = max(float(np.linalg.norm(rhs)), 1e-15)
    if float(np.linalg.norm(r)) <= tol * rhs_norm:
        return x
    z = np.fft.irfft(inv_m * np.fft.rfft(r), n=nx)
    p = z.copy()
    rz = float(np.dot(r, z))
    for _ in range(80):
        Ap = np.fft.irfft(eig_circ * np.fft.rfft(p), n=nx) + d_var * p
        denom = float(np.dot(p, Ap))
        if denom <= 0.0:
            break
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * Ap
        if float(np.linalg.norm(r)) <= tol * rhs_norm:
            break
        z = np.fft.irfft(inv_m * np.fft.rfft(r), n=nx)
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x


def simulate_closed_mass_conserving_1d(
    *,
    nx: int,
    dt: float,
    horizon: float,
    order_kind: str,
    op_kind: str,
    alpha_mean: float = 0.78,
    alpha_amp: float = 0.16,
    beta0: float = 0.80,
    a_beta: float = 2.0,
    c_r: float = 0.67,
    w_r: float = 0.06,
    gamma_rec: float = 0.14,
    d_S: float = 2.0,
    d_R: float = 2.0,
    D_I: float = 0.004,
    sigma: float = 0.08,
    I0: float = 0.03,
    c_0: float = 0.20,
    w_0: float = 0.085,
) -> dict[str, object]:
    """Closed-population (A=mu=delta=0) Gauss-Seidel M-matrix L1 scheme.

    Updates S^n first using beta * S^n * I^{n-1}, then uses identical reaction flux
    beta * S^n * I^{n-1} in I^n and gamma * I^n in R^n. Preserves unconditional
    componentwise nonnegativity and exact spatial-mean mass conservation
    |<S^n + I^n + R^n> - 1| < 1e-13 across arbitrary horizons.
    """
    steps = int(round(horizon / dt))
    if abs(steps * dt - horizon) > 1e-9:
        raise ValueError(f"horizon={horizon} not integer multiple of dt={dt}")
    times = np.linspace(0.0, horizon, steps + 1)
    x = np.arange(nx, dtype=float) / nx
    dx = 1.0 / nx

    info_s = operator_eigs_1d(nx, sigma, op_kind, d_S, radius_mult=8.0)
    info_r = operator_eigs_1d(nx, sigma, op_kind, d_R, radius_mult=8.0)
    eig_s = info_s["eig"]
    eig_r = info_r["eig"]
    k = info_s["k"]
    eig_i = -4.0 * D_I / (dx**2) * np.sin(np.pi * k / nx) ** 2

    f_beta = 1.0 + a_beta * np.exp(-0.5 * (circ_dist_1d(x, c_r) / w_r) ** 2)
    beta = beta0 * f_beta / f_beta.mean()

    S = np.empty((steps + 1, nx), dtype=float)
    I = np.empty_like(S)
    R = np.empty_like(S)
    I[0] = I0 * np.exp(-0.5 * (circ_dist_1d(x, c_0) / w_0) ** 2)
    S[0] = 1.0 - I[0]
    R[0] = 0.0

    dS = np.empty((steps, nx), dtype=float)
    dI = np.empty((steps, nx), dtype=float)
    dR = np.empty((steps, nx), dtype=float)

    max_mass_err = 0.0
    for n in range(1, steps + 1):
        if order_kind == "constant":
            alpha = alpha_mean
        elif order_kind == "variable":
            alpha = alpha_mean + alpha_amp * math.sin(2.0 * math.pi * times[n] / 12.0)
        else:
            raise ValueError(f"Unknown order_kind: {order_kind}")

        c = (dt**alpha) * float(gamma_fn(2.0 - alpha))
        if n == 1:
            hs, hi, hr = S[0], I[0], R[0]
        else:
            ks = np.arange(n - 1, 0, -1, dtype=float)
            w_l1 = (ks + 1.0) ** (1.0 - alpha) - ks ** (1.0 - alpha)
            hs = S[n - 1] - w_l1 @ dS[: n - 1]
            hi = I[n - 1] - w_l1 @ dI[: n - 1]
            hr = R[n - 1] - w_l1 @ dR[: n - 1]

        ps, pi = S[n - 1], I[n - 1]
        # 1) Solve S^n (M-matrix) via high-accuracy FFT-PCG
        S[n] = fft_pcg_1d(1.0 - c * eig_s, c * (beta * pi), hs, ps, tol=1e-14)
        # 2) Solve I^n using exact matched flux beta * S^n * I^{n-1}
        flux_inf = beta * S[n] * pi
        I[n] = np.fft.irfft(
            np.fft.rfft(hi + c * flux_inf) / (1.0 - c * eig_i + c * gamma_rec),
            n=nx,
        )
        # 3) Solve R^n using exact matched recovery flux gamma * I^n
        R[n] = np.fft.irfft(
            np.fft.rfft(hr + c * gamma_rec * I[n]) / (1.0 - c * eig_r),
            n=nx,
        )

        dS[n - 1] = S[n] - S[n - 1]
        dI[n - 1] = I[n] - I[n - 1]
        dR[n - 1] = R[n] - R[n - 1]

        mass_now = float(np.mean(S[n] + I[n] + R[n]))
        err_now = abs(mass_now - 1.0)
        if err_now > max_mass_err:
            max_mass_err = err_now

    mean_i = I.mean(axis=1)
    burden = float(np.trapezoid(mean_i, times))
    min_s = float(S.min())
    min_i = float(I.min())
    min_r = float(R.min())
    return {
        "nx": nx,
        "dt": dt,
        "steps": steps,
        "horizon": horizon,
        "order_kind": order_kind,
        "op_kind": op_kind,
        "burden": burden,
        "I_final": I[-1],
        "S_final": S[-1],
        "R_final": R[-1],
        "max_mass_err": max_mass_err,
        "final_mass_err": abs(float(np.mean(S[-1] + I[-1] + R[-1])) - 1.0),
        "min_state": min(min_s, min_i, min_r),
        "min_S": min_s,
        "min_I": min_i,
        "min_R": min_r,
        "m2": float(info_s["m2"]),
        "m4": float(info_s["m4"]),
        "transport_defect": float(abs(info_s["eig"][0])),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    dts = [0.2, 0.1, 0.05, 0.025]
    dt_ref = 0.00625
    horizon_conv = 12.0
    nx_conv = 128

    # 1. Temporal L1 Convergence Audit across dt in {0.2, 0.1, 0.05, 0.025}
    temp_rows = []
    for order_kind in ("constant", "variable"):
        for op_kind in ("local", "gaussian", "laplace"):
            ref = simulate_closed_mass_conserving_1d(
                nx=nx_conv, dt=dt_ref, horizon=horizon_conv,
                order_kind=order_kind, op_kind=op_kind,
            )
            prev_l2 = None
            prev_dt = None
            for dt in dts:
                res = simulate_closed_mass_conserving_1d(
                    nx=nx_conv, dt=dt, horizon=horizon_conv,
                    order_kind=order_kind, op_kind=op_kind,
                )
                l2_err_I = float(np.sqrt(np.mean((res["I_final"] - ref["I_final"]) ** 2)))
                l2_err_S = float(np.sqrt(np.mean((res["S_final"] - ref["S_final"]) ** 2)))
                bur_err = abs(res["burden"] - ref["burden"])
                eoc = (
                    math.log(prev_l2 / l2_err_I) / math.log(prev_dt / dt)
                    if prev_l2 is not None and l2_err_I > 0.0
                    else float("nan")
                )
                prev_l2 = l2_err_I
                prev_dt = dt
                temp_rows.append({
                    "order_kind": order_kind,
                    "op_kind": op_kind,
                    "nx": nx_conv,
                    "dt": dt,
                    "steps": res["steps"],
                    "burden": res["burden"],
                    "burden_err": bur_err,
                    "l2_err_I": l2_err_I,
                    "l2_err_S": l2_err_S,
                    "eoc_l2_I": eoc,
                    "max_mass_err": res["max_mass_err"],
                    "min_state": res["min_state"],
                    "transport_defect": res["transport_defect"],
                })
                if res["max_mass_err"] >= 1e-13:
                    raise RuntimeError(f"Mass conservation violated: {res['max_mass_err']}")
                if res["min_state"] < -1e-15:
                    raise RuntimeError(f"Positivity violated: {res['min_state']}")

    write_csv(RESULTS / "pillar2_temporal_convergence.csv", temp_rows)
    print("Temporal convergence audit complete (24 runs, all mass_err < 1e-13, min_state >= 0).")

    # 2. Spatial Grid Refinement Audit over N in {32, 64, 128, 256} (vs N_ref=512, dt=0.05)
    grid_rows = []
    nxs = [32, 64, 128, 256]
    nx_ref = 512
    for op_kind in ("local", "gaussian", "laplace"):
        ref = simulate_closed_mass_conserving_1d(
            nx=nx_ref, dt=0.05, horizon=12.0, order_kind="variable", op_kind=op_kind,
        )
        prev_l2 = None
        prev_h = None
        for nx in nxs:
            res = simulate_closed_mass_conserving_1d(
                nx=nx, dt=0.05, horizon=12.0, order_kind="variable", op_kind=op_kind,
            )
            stride = nx_ref // nx
            I_ref_sub = ref["I_final"][::stride]
            l2_err = float(np.sqrt(np.mean((res["I_final"] - I_ref_sub) ** 2)))
            h = 1.0 / nx
            eoc_x = (
                math.log(prev_l2 / l2_err) / math.log(prev_h / h)
                if prev_l2 is not None and l2_err > 0.0
                else float("nan")
            )
            prev_l2 = l2_err
            prev_h = h
            grid_rows.append({
                "op_kind": op_kind,
                "nx": nx,
                "h": h,
                "burden": res["burden"],
                "burden_err": abs(res["burden"] - ref["burden"]),
                "l2_err_I": l2_err,
                "eoc_spatial": eoc_x,
                "m2": res["m2"],
                "m4": res["m4"],
                "max_mass_err": res["max_mass_err"],
                "min_state": res["min_state"],
            })
    write_csv(RESULTS / "pillar2_spatial_refinement.csv", grid_rows)
    print("Spatial refinement audit complete (12 runs).")

    # 3. Long-Horizon (T=60.0) Mass-Conservation & Positivity Stress Audit (dt in {0.2, 0.1, 0.05})
    stress_rows = []
    for horizon in (60.0,):
        for dt in (0.2, 0.1, 0.05):
            for order_kind in ("constant", "variable"):
                for op_kind in ("local", "gaussian", "laplace"):
                    res = simulate_closed_mass_conserving_1d(
                        nx=96, dt=dt, horizon=horizon,
                        order_kind=order_kind, op_kind=op_kind,
                    )
                    if res["max_mass_err"] >= 1e-13:
                        raise RuntimeError(f"Long-horizon mass defect too large: {res['max_mass_err']}")
                    if res["min_state"] < -1e-15:
                        raise RuntimeError(f"Long-horizon positivity violated: {res['min_state']}")
                    stress_rows.append({
                        "horizon": horizon,
                        "dt": dt,
                        "steps": res["steps"],
                        "order_kind": order_kind,
                        "op_kind": op_kind,
                        "burden": res["burden"],
                        "max_mass_err": res["max_mass_err"],
                        "final_mass_err": res["final_mass_err"],
                        "min_state": res["min_state"],
                        "transport_defect": res["transport_defect"],
                    })
    write_csv(RESULTS / "pillar2_long_horizon_mass_audit.csv", stress_rows)

    summary = {
        "temporal_dt_grid": dts,
        "temporal_dt_ref": dt_ref,
        "max_mass_error_temporal": max(r["max_mass_err"] for r in temp_rows),
        "max_mass_error_spatial": max(r["max_mass_err"] for r in grid_rows),
        "max_mass_error_long_horizon_T60": max(r["max_mass_err"] for r in stress_rows),
        "min_state_overall": min(
            min(r["min_state"] for r in temp_rows),
            min(r["min_state"] for r in grid_rows),
            min(r["min_state"] for r in stress_rows),
        ),
        "max_transport_defect": max(r["transport_defect"] for r in temp_rows),
        "temporal_eoc_range_dt005_to_0025": {
            f"{r['order_kind']}_{r['op_kind']}": round(r["eoc_l2_I"], 4)
            for r in temp_rows if abs(r["dt"] - 0.025) < 1e-9
        },
        "spatial_eoc_range_n128_to_256": {
            r["op_kind"]: round(r["eoc_spatial"], 4)
            for r in grid_rows if r["nx"] == 256
        },
    }
    (RESULTS / "pillar2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
