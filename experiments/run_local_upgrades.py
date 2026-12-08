#!/usr/bin/env python3
"""Tier-2 Local Upgrade Suite for C003+C005 Flagship (3-Operator Local--Gaussian--Laplace Caputo SIR).

Executes:
  0. Symbolic (SymPy) verification of O(xi^2) moment matching & O(xi^4) spectral kurtosis gap,
     plus exact reconciliation against frozen 1D C003 and C005 baselines.
  1. Unified 1D 3-operator benchmark (Local, Gaussian, Laplace) across N in {64, 96, 128}
     under both C003 and C005 regimes, plus temporal step refinement (dt in {0.06, 0.03, 0.015, 0.0075}).
  2. Multi-regime 1D amplification phase sweeps (a_beta x Delta_alpha, sigma x w_r).
  3. 2D periodic torus [0,1)^2 extension across N in {32, 48, 64} (up to 64x64) for all 6 arms,
     exporting spatial snapshots and radial high-wavenumber spectral energy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.special import gamma as gamma_fn


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FROZEN_DIR = ROOT.parent / "reproducibility" / "frozen_1d_baselines"


@dataclass(frozen=True)
class ModelParams1D:
    beta0: float = 0.80
    a_beta: float = 2.0
    c_r: float = 0.67
    w_r: float = 0.06
    A0: float = 0.03
    a_A: float = 1.5
    w_A: float = 0.075
    mu: float = 0.03
    gamma_rec: float = 0.14
    delta: float = 0.01
    d_S: float = 2.0
    d_R: float = 2.0
    D_I: float = 0.004
    sigma: float = 0.08
    alpha_mean: float = 0.78
    alpha_amp: float = 0.16
    I0: float = 0.03
    c_0: float = 0.20
    w_0: float = 0.085
    horizon: float = 12.0


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    mat = list(rows)
    if not mat:
        raise ValueError(f"Empty rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mat[0]))
        w.writeheader()
        w.writerows(mat)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def circ_dist_1d(x: np.ndarray, c: float) -> np.ndarray:
    d = np.abs(x - c)
    return np.minimum(d, 1.0 - d)


def circ_dist_2d(x: np.ndarray, y: np.ndarray, cx: float, cy: float) -> np.ndarray:
    dx = np.minimum(np.abs(x - cx), 1.0 - np.abs(x - cx))
    dy = np.minimum(np.abs(y - cy), 1.0 - np.abs(y - cy))
    return np.sqrt(dx * dx + dy * dy)


# ---------------------------------------------------------------------------
# 1D Discrete Operators & Matched-Moment Spectral Builder
# ---------------------------------------------------------------------------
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
            raise ValueError(shape)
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
        raise ValueError(kind)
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
        raise ValueError(op_kind)
    return {
        "eig": eig,
        "k": k,
        "m2": m2,
        "m4": m4_eff,
        "scale_used": scale_used,
    }


def fft_pcg_1d(eig_circ: np.ndarray, d_var: np.ndarray, rhs: np.ndarray, x0: np.ndarray, tol: float = 1e-13) -> np.ndarray:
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
    for _ in range(50):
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


def simulate_1d(
    *,
    nx: int,
    dt: float,
    order_kind: str,
    op_kind: str,
    p: ModelParams1D,
    radius_mult: float = 8.0,
    return_trajectories: bool = False,
) -> dict[str, object]:
    steps = int(round(p.horizon / dt))
    dt = p.horizon / steps
    times = np.linspace(0.0, p.horizon, steps + 1)
    x = np.arange(nx, dtype=float) / nx
    dx = 1.0 / nx

    info_s = operator_eigs_1d(nx, p.sigma, op_kind, p.d_S, radius_mult=radius_mult)
    info_r = operator_eigs_1d(nx, p.sigma, op_kind, p.d_R, radius_mult=radius_mult)
    eig_s = info_s["eig"]
    eig_r = info_r["eig"]
    k = info_s["k"]
    eig_i = -4.0 * p.D_I / (dx**2) * np.sin(np.pi * k / nx) ** 2

    f_beta = 1.0 + p.a_beta * np.exp(-0.5 * (circ_dist_1d(x, p.c_r) / p.w_r) ** 2)
    beta = p.beta0 * f_beta / f_beta.mean()
    f_A = 1.0 + p.a_A * np.exp(-0.5 * (circ_dist_1d(x, p.c_r) / p.w_A) ** 2)
    A = p.A0 * f_A / f_A.mean()

    S = np.empty((steps + 1, nx), dtype=float)
    I = np.empty_like(S)
    R = np.empty_like(S)
    I[0] = p.I0 * np.exp(-0.5 * (circ_dist_1d(x, p.c_0) / p.w_0) ** 2)
    S[0] = f_A / f_A.mean() - I[0]
    R[0] = 0.0

    dS = np.empty((steps, nx), dtype=float)
    dI = np.empty((steps, nx), dtype=float)
    dR = np.empty((steps, nx), dtype=float)

    rem = p.mu + p.gamma_rec + p.delta
    for n in range(1, steps + 1):
        if order_kind == "constant":
            alpha = p.alpha_mean
        elif order_kind == "variable":
            alpha = p.alpha_mean + p.alpha_amp * math.sin(2.0 * math.pi * times[n] / p.horizon)
        elif order_kind == "integer":
            alpha = 1.0
        else:
            raise ValueError(order_kind)

        if alpha >= 1.0 - 1e-13:
            c = dt
            hs, hi, hr = S[n - 1], I[n - 1], R[n - 1]
        else:
            c = (dt**alpha) * float(gamma_fn(2.0 - alpha))
            if n == 1:
                hs, hi, hr = S[0], I[0], R[0]
            else:
                ks = np.arange(n - 1, 0, -1, dtype=float)  # n-1 down to 1
                w_l1 = (ks + 1.0) ** (1.0 - alpha) - ks ** (1.0 - alpha)
                hs = S[n - 1] - w_l1 @ dS[: n - 1]
                hi = I[n - 1] - w_l1 @ dI[: n - 1]
                hr = R[n - 1] - w_l1 @ dR[: n - 1]

        ps, pi = S[n - 1], I[n - 1]
        I[n] = np.fft.irfft(np.fft.rfft(hi + c * beta * ps * pi) / (1.0 - c * eig_i + c * rem), n=nx)
        R[n] = np.fft.irfft(np.fft.rfft(hr + c * p.gamma_rec * pi) / (1.0 - c * eig_r + c * p.mu), n=nx)
        S[n] = fft_pcg_1d(1.0 - c * eig_s, c * (beta * pi + p.mu), hs + c * A, ps)

        dS[n - 1] = S[n] - S[n - 1]
        dI[n - 1] = I[n] - I[n - 1]
        dR[n - 1] = R[n] - R[n - 1]

    mean_i = I.mean(axis=1)
    burden = float(np.trapezoid(mean_i, times))
    mode6_amp = np.abs(np.fft.rfft(I, axis=1)[:, 6]) / nx
    mode6_burden = float(np.trapezoid(mode6_amp, times))
    hotspot_idx = np.argmax(I, axis=1)
    hotspot_dist = circ_dist_1d(x[hotspot_idx], p.c_r)
    dwell = float(np.mean(hotspot_dist <= 0.12))
    min_state = float(min(S.min(), I.min(), R.min()))
    max_state = float(max(S.max(), I.max(), R.max()))

    out = {
        "nx": nx,
        "dt": dt,
        "order_kind": order_kind,
        "op_kind": op_kind,
        "infection_burden": burden,
        "peak_mean_infection": float(mean_i.max()),
        "final_mean_infection": float(mean_i[-1]),
        "mode6_burden": mode6_burden,
        "hotspot_dwell_fraction": dwell,
        "minimum_state": min_state,
        "maximum_state": max_state,
        "m2": float(info_s["m2"]),
        "m4": float(info_s["m4"]),
        "lambda_mode6": float(info_s["eig"][6]),
        "mass_defect": float(abs(info_s["eig"][0])),
    }
    if return_trajectories:
        out["times"] = times
        out["x"] = x
        out["mean_i"] = mean_i
        out["I_final"] = I[-1]
        out["S_final"] = S[-1]
        out["R_final"] = R[-1]
    return out


# ---------------------------------------------------------------------------
# 2D Periodic Operators & Solver
# ---------------------------------------------------------------------------
def kernel_weights_2d(
    n: int, sigma: float, kind: str, radius_mult: float = 6.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float]:
    h = 1.0 / n
    r_n = max(2, min(n // 2 - 1, int(math.ceil(radius_mult * sigma / h))))
    offs = np.arange(-r_n, r_n + 1, dtype=float)
    ox, oy = np.meshgrid(offs, offs, indexing="ij")
    dist = np.sqrt((ox * h) ** 2 + (oy * h) ** 2)
    mask = dist <= (r_n * h + 1e-12)

    def raw(scale: float, shape: str) -> np.ndarray:
        if shape == "gaussian":
            v = np.where(mask, np.exp(-0.5 * (dist / scale) ** 2), 0.0)
        elif shape == "laplace":
            v = np.where(mask, np.exp(-dist / scale), 0.0)
        else:
            raise ValueError(shape)
        return v / v.sum()

    gw = raw(sigma, "gaussian")
    m2_target = float(np.sum(gw * dist**2))
    if kind == "gaussian":
        w = gw
        scale_used = sigma
    elif kind == "laplace":
        lo, hi = max(h * 0.02, 1e-8), max(1.0, 8.0 * sigma)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if float(np.sum(raw(mid, "laplace") * dist**2)) < m2_target:
                lo = mid
            else:
                hi = mid
        scale_used = 0.5 * (lo + hi)
        w = raw(scale_used, "laplace")
    else:
        raise ValueError(kind)
    M2 = float(np.sum(w * dist**2))
    M4 = float(np.sum(w * dist**4))
    m2_x = float(np.sum(w * (ox * h) ** 2))
    m4_x = float(np.sum(w * (ox * h) ** 4))
    return ox.astype(int), oy.astype(int), w, M2, M4, m2_x, m4_x, scale_used


def operator_eigs_2d(n: int, sigma: float, op_kind: str, d_rate: float) -> dict[str, object]:
    h = 1.0 / n
    kx = np.fft.fftfreq(n, d=1.0 / n)
    ky = np.fft.rfftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    if op_kind == "local":
        _, _, _, M2, _, m2_x, _, _ = kernel_weights_2d(n, sigma, "gaussian")
        d_eq = d_rate * m2_x / 2.0
        eig = -4.0 * d_eq / (h**2) * (np.sin(np.pi * KX / n) ** 2 + np.sin(np.pi * KY / n) ** 2)
        M4 = 2.0 * m2_x * (h**2)
        m4_x = m2_x * (h**2)
        scale_used = d_eq
    elif op_kind in ("gaussian", "laplace"):
        ox, oy, w, M2, M4, m2_x, m4_x, scale_used = kernel_weights_2d(n, sigma, op_kind)
        ker = np.zeros((n, n), dtype=float)
        ker[ox % n, oy % n] += w
        eig = d_rate * (np.fft.rfft2(ker).real - 1.0)
    else:
        raise ValueError(op_kind)
    return {
        "eig": eig,
        "M2": M2,
        "M4": M4,
        "m2_x": m2_x,
        "m4_x": m4_x,
        "scale_used": scale_used,
    }


def fft_pcg_2d(eig_circ: np.ndarray, d_var: np.ndarray, rhs: np.ndarray, x0: np.ndarray, tol: float = 1e-11) -> np.ndarray:
    n = rhs.shape[0]
    inv_m = 1.0 / (eig_circ + float(d_var.mean()))
    x = x0.copy()
    r = rhs - (np.fft.irfft2(eig_circ * np.fft.rfft2(x), s=(n, n)) + d_var * x)
    rhs_norm = max(float(np.linalg.norm(rhs)), 1e-15)
    if float(np.linalg.norm(r)) <= tol * rhs_norm:
        return x
    z = np.fft.irfft2(inv_m * np.fft.rfft2(r), s=(n, n))
    p = z.copy()
    rz = float(np.sum(r * z))
    for _ in range(45):
        Ap = np.fft.irfft2(eig_circ * np.fft.rfft2(p), s=(n, n)) + d_var * p
        denom = float(np.sum(p * Ap))
        if denom <= 0.0:
            break
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * Ap
        if float(np.linalg.norm(r)) <= tol * rhs_norm:
            break
        z = np.fft.irfft2(inv_m * np.fft.rfft2(r), s=(n, n))
        rz_new = float(np.sum(r * z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x


def simulate_2d(
    *,
    n: int,
    dt: float = 0.04,
    T: float = 12.0,
    beta0: float = 0.70,
    a_beta: float = 2.5,
    w_r: float = 0.07,
    d_sr: float = 2.0,
    sigma: float = 0.10,
    alpha_mean: float = 0.72,
    alpha_amp: float = 0.22,
    order_kind: str = "constant",
    op_kind: str = "gaussian",
    D_I: float = 0.004,
    A0: float = 0.03,
    a_A: float = 1.5,
    w_A: float = 0.10,
    mu: float = 0.03,
    gam: float = 0.14,
    delta: float = 0.01,
    return_fields: bool = False,
) -> dict[str, object]:
    steps = int(round(T / dt))
    dt = T / steps
    times = np.linspace(0.0, T, steps + 1)
    coords = np.arange(n, dtype=float) / n
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    h = 1.0 / n

    info_sr = operator_eigs_2d(n, sigma, op_kind, d_sr)
    eig_sr = info_sr["eig"]
    kx = np.fft.fftfreq(n, d=1.0 / n)
    ky = np.fft.rfftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    eig_i = -4.0 * D_I / (h**2) * (np.sin(np.pi * KX / n) ** 2 + np.sin(np.pi * KY / n) ** 2)

    d_risk = circ_dist_2d(X, Y, 0.67, 0.67)
    f_beta = 1.0 + a_beta * np.exp(-0.5 * (d_risk / w_r) ** 2)
    beta = beta0 * f_beta / f_beta.mean()
    f_A = 1.0 + a_A * np.exp(-0.5 * (d_risk / w_A) ** 2)
    A = A0 * f_A / f_A.mean()

    S = np.empty((steps + 1, n, n), dtype=float)
    I = np.empty_like(S)
    R = np.empty_like(S)
    d_init = circ_dist_2d(X, Y, 0.25, 0.25)
    I[0] = 0.03 * np.exp(-0.5 * (d_init / 0.10) ** 2)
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
    flat_argmax = np.argmax(I.reshape(steps + 1, -1), axis=1)
    hx = X.ravel()[flat_argmax]
    hy = Y.ravel()[flat_argmax]
    hdist = circ_dist_2d(hx, hy, 0.67, 0.67)
    dwell = float(np.mean(hdist <= 0.14))

    # Mode (4,0) and (6,0) integrated amplitude
    fft_final = np.fft.rfft2(I[-1]) / (n * n)
    out = {
        "n": n,
        "dt": dt,
        "order_kind": order_kind,
        "op_kind": op_kind,
        "infection_burden": burden,
        "peak_mean_infection": float(mean_i.max()),
        "final_mean_infection": float(mean_i[-1]),
        "hotspot_dwell_fraction": dwell,
        "minimum_state": float(min(S.min(), I.min(), R.min())),
        "maximum_state": float(max(S.max(), I.max(), R.max())),
        "M2": float(info_sr["M2"]),
        "M4": float(info_sr["M4"]),
        "m2_x": float(info_sr["m2_x"]),
        "m4_x": float(info_sr["m4_x"]),
        "lambda_mode6": float(info_sr["eig"][6, 0]),
        "mass_defect": float(abs(info_sr["eig"][0, 0])),
        "mode6_final_amp": float(abs(fft_final[6, 0])),
    }
    if return_fields:
        out["times"] = times
        out["mean_i"] = mean_i
        out["I_final"] = I[-1].copy()
        out["S_final"] = S[-1].copy()
    return out


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def run_theory_sympy() -> dict[str, object]:
    xi, m2, h, r, theta, xi1, xi2, sigma, b = sp.symbols("xi m2 h r theta xi1 xi2 sigma b", positive=True, real=True)
    # 1D local Taylor series
    lam_loc_1d = -(m2 / h**2) * (1 - sp.cos(xi * h))
    ser_loc_1d = sp.series(lam_loc_1d, xi, 0, 6).removeO()
    m4_g_1d = 3 * m2**2
    m4_l_1d = 6 * m2**2
    gap_gl_1d = sp.factor((-m2 * xi**2 / 2 + m4_g_1d * xi**4 / 24) - (-m2 * xi**2 / 2 + m4_l_1d * xi**4 / 24))
    gap_lg_1d = sp.factor(ser_loc_1d - (-m2 * xi**2 / 2 + m4_g_1d * xi**4 / 24))

    # 2D angular average
    avg_cos4 = sp.simplify(sp.integrate((xi1 * sp.cos(theta) + xi2 * sp.sin(theta)) ** 4, (theta, 0, 2 * sp.pi)) / (2 * sp.pi))
    zg = sp.integrate(r * sp.exp(-(r**2) / (2 * sigma**2)), (r, 0, sp.oo))
    m2g_2d = sp.simplify(sp.integrate(r**3 * sp.exp(-(r**2) / (2 * sigma**2)), (r, 0, sp.oo)) / zg)
    m4g_2d = sp.simplify(sp.integrate(r**5 * sp.exp(-(r**2) / (2 * sigma**2)), (r, 0, sp.oo)) / zg)
    zl = sp.integrate(r * sp.exp(-r / b), (r, 0, sp.oo))
    m2l_2d = sp.simplify(sp.integrate(r**3 * sp.exp(-r / b), (r, 0, sp.oo)) / zl)
    m4l_2d = sp.simplify(sp.integrate(r**5 * sp.exp(-r / b), (r, 0, sp.oo)) / zl)

    # Integer-order ODE check
    p_ode = ModelParams1D(
        beta0=0.42, a_beta=0.0, a_A=0.0, d_S=0.9, d_R=0.9, sigma=0.15,
        alpha_mean=0.999, alpha_amp=0.0, I0=0.01, w_0=10.0, horizon=0.5,
    )
    run_int = simulate_1d(nx=24, dt=0.001, order_kind="integer", op_kind="gaussian", p=p_ode, radius_mult=3.0, return_trajectories=True)
    rem = p_ode.mu + p_ode.gamma_rec + p_ode.delta
    y0 = np.array([0.99, 0.01, 0.0])
    sol = solve_ivp(
        lambda _t, y: [
            p_ode.A0 - p_ode.beta0 * y[0] * y[1] - p_ode.mu * y[0],
            p_ode.beta0 * y[0] * y[1] - rem * y[1],
            p_ode.gamma_rec * y[1] - p_ode.mu * y[2],
        ],
        (0.0, 0.5),
        y0,
        rtol=1e-11,
        atol=1e-13,
    )
    disc_end = np.array([run_int["S_final"].mean(), run_int["I_final"].mean(), run_int["R_final"].mean()])
    ode_err = float(np.max(np.abs(disc_end - sol.y[:, -1])))

    return {
        "1d_local_taylor_O4": str(sp.expand(ser_loc_1d)),
        "1d_G_minus_L_O4": str(gap_gl_1d),
        "1d_Loc_minus_G_O4": str(gap_lg_1d),
        "2d_angular_avg_quartic_over_24": str(sp.factor(avg_cos4 / 24)),
        "2d_gauss_M4_over_M2sq": str(sp.simplify(m4g_2d / m2g_2d**2)),
        "2d_laplace_M4_over_M2sq": str(sp.simplify(m4l_2d / m2l_2d**2)),
        "integer_ode_max_abs_error": ode_err,
        "integer_ode_pass": bool(ode_err <= 5e-4),
    }


def main() -> None:
    t_start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[0/4] Running SymPy verification & frozen baseline reconciliation...", flush=True)
    theory_res = run_theory_sympy()
    (RESULTS / "theory_sympy_verification.json").write_text(json.dumps(theory_res, indent=2), encoding="utf-8")

    # Reconcile frozen C003 and C005 baselines
    p_c003 = ModelParams1D(beta0=0.42, a_beta=1.4, d_S=0.9, d_R=0.9, sigma=0.15)
    p_c005 = ModelParams1D(beta0=0.80, a_beta=2.0, d_S=2.0, d_R=2.0, sigma=0.08)

    c003_frozen_csv = FROZEN_DIR / "C003" / "raw_results" / "metrics_by_condition.csv"
    c005_frozen_csv = FROZEN_DIR / "C005" / "raw_results" / "metrics_by_condition.csv"
    with c003_frozen_csv.open(encoding="utf-8") as fh:
        f_c003 = {(int(r["nx"]), r["order_kind"], r["mobility_kind"]): float(r["infection_burden"]) for r in csv.DictReader(fh)}
    with c005_frozen_csv.open(encoding="utf-8") as fh:
        f_c005 = {(int(r["nx"]), r["order_kind"], r["kernel_kind"]): float(r["infection_burden"]) for r in csv.DictReader(fh)}

    max_diff_c003 = 0.0
    max_diff_c005 = 0.0

    # Part 1: Unified 1D 3-Operator across N in {64, 96, 128}
    print("[1/4] Running Unified 1D 3-Operator Benchmark (Regimes A & B) + Temporal Refinement...", flush=True)
    unified_rows: list[dict[str, object]] = []
    inter_rows: list[dict[str, object]] = []
    for reg_name, params, rmult in [("Regime_A_C003", p_c003, 3.0), ("Regime_B_C005", p_c005, 8.0)]:
        for nx in (64, 96, 128):
            cell: dict[tuple[str, str], dict[str, object]] = {}
            for ok in ("constant", "variable"):
                for op in ("local", "gaussian", "laplace"):
                    res = simulate_1d(nx=nx, dt=0.03, order_kind=ok, op_kind=op, p=params, radius_mult=rmult)
                    res["regime"] = reg_name
                    unified_rows.append(res)
                    cell[(ok, op)] = res
                    if reg_name == "Regime_A_C003" and op in ("local", "gaussian"):
                        mk = "matched_local" if op == "local" else "mixed"
                        max_diff_c003 = max(max_diff_c003, abs(res["infection_burden"] - f_c003[(nx, ok, mk)]))
                    if reg_name == "Regime_B_C005" and op in ("gaussian", "laplace"):
                        max_diff_c005 = max(max_diff_c005, abs(res["infection_burden"] - f_c005[(nx, ok, op)]))

            def did(op1: str, op2: str, ref_op: str) -> tuple[float, float, float]:
                val = (
                    (cell[("variable", op1)]["infection_burden"] - cell[("constant", op1)]["infection_burden"])
                    - (cell[("variable", op2)]["infection_burden"] - cell[("constant", op2)]["infection_burden"])
                )
                rel = val / cell[("constant", ref_op)]["infection_burden"]
                m6 = (
                    (cell[("variable", op1)]["mode6_burden"] - cell[("constant", op1)]["mode6_burden"])
                    - (cell[("variable", op2)]["mode6_burden"] - cell[("constant", op2)]["mode6_burden"])
                )
                return val, rel, m6

            g_loc_val, g_loc_rel, g_loc_m6 = did("gaussian", "local", "local")
            g_lap_val, g_lap_rel, g_lap_m6 = did("gaussian", "laplace", "laplace")
            loc_lap_val, loc_lap_rel, loc_lap_m6 = did("local", "laplace", "local")
            inter_rows.append({
                "regime": reg_name,
                "nx": nx,
                "m2": cell[("constant", "gaussian")]["m2"],
                "m4_local": cell[("constant", "local")]["m4"],
                "m4_gaussian": cell[("constant", "gaussian")]["m4"],
                "m4_laplace": cell[("constant", "laplace")]["m4"],
                "did_gauss_minus_local": g_loc_val,
                "rel_pct_gauss_minus_local": 100.0 * g_loc_rel,
                "did_gauss_minus_laplace": g_lap_val,
                "rel_pct_gauss_minus_laplace": 100.0 * g_lap_rel,
                "did_local_minus_laplace": loc_lap_val,
                "rel_pct_local_minus_laplace": 100.0 * loc_lap_rel,
                "mode6_did_gauss_minus_laplace": g_lap_m6,
            })

    write_csv(RESULTS / "1d_unified_3op_metrics.csv", unified_rows)
    write_csv(RESULTS / "1d_unified_interactions.csv", inter_rows)
    reconcile = {
        "c003_max_abs_burden_diff": max_diff_c003,
        "c005_max_abs_burden_diff": max_diff_c005,
        "reconciled_to_machine_precision": bool(max_diff_c003 < 1e-11 and max_diff_c005 < 1e-11),
    }
    (RESULTS / "frozen_baseline_reconciliation.json").write_text(json.dumps(reconcile, indent=2), encoding="utf-8")
    print("  Reconciliation:", reconcile, flush=True)

    # 1D Operator symbols at N=128 (Regime B)
    sym_loc = operator_eigs_1d(128, p_c005.sigma, "local", p_c005.d_S, radius_mult=8.0)
    sym_g = operator_eigs_1d(128, p_c005.sigma, "gaussian", p_c005.d_S, radius_mult=8.0)
    sym_l = operator_eigs_1d(128, p_c005.sigma, "laplace", p_c005.d_S, radius_mult=8.0)
    sym_rows = []
    for q in range(len(sym_loc["k"])):
        xi_q = 2.0 * math.pi * float(sym_loc["k"][q])
        taylor_g = p_c005.d_S * (-0.5 * sym_g["m2"] * xi_q**2 + (sym_g["m4"] / 24.0) * xi_q**4)
        taylor_l = p_c005.d_S * (-0.5 * sym_l["m2"] * xi_q**2 + (sym_l["m4"] / 24.0) * xi_q**4)
        sym_rows.append({
            "mode_q": int(sym_loc["k"][q]),
            "xi": xi_q,
            "lambda_local": float(sym_loc["eig"][q]),
            "lambda_gaussian": float(sym_g["eig"][q]),
            "lambda_laplace": float(sym_l["eig"][q]),
            "gap_gauss_minus_laplace": float(sym_g["eig"][q] - sym_l["eig"][q]),
            "gap_local_minus_gauss": float(sym_loc["eig"][q] - sym_g["eig"][q]),
            "o4_approx_gap_gauss_minus_laplace": float(taylor_g - taylor_l),
        })
    write_csv(RESULTS / "1d_operator_symbols_nx128.csv", sym_rows)

    # Temporal step refinement at N=128 on Regime B
    tconv_rows = []
    for dt_val in (0.06, 0.03, 0.015, 0.0075):
        cell_t = {}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                r_t = simulate_1d(nx=128, dt=dt_val, order_kind=ok, op_kind=op, p=p_c005, radius_mult=8.0)
                cell_t[(ok, op)] = r_t
        did_gl = (cell_t[("variable", "gaussian")]["infection_burden"] - cell_t[("constant", "gaussian")]["infection_burden"]) - (
            cell_t[("variable", "laplace")]["infection_burden"] - cell_t[("constant", "laplace")]["infection_burden"]
        )
        did_lg = (cell_t[("variable", "local")]["infection_burden"] - cell_t[("constant", "local")]["infection_burden"]) - (
            cell_t[("variable", "gaussian")]["infection_burden"] - cell_t[("constant", "gaussian")]["infection_burden"]
        )
        tconv_rows.append({
            "dt": dt_val,
            "steps": int(round(12.0 / dt_val)),
            "B_c_local": cell_t[("constant", "local")]["infection_burden"],
            "B_c_gaussian": cell_t[("constant", "gaussian")]["infection_burden"],
            "B_c_laplace": cell_t[("constant", "laplace")]["infection_burden"],
            "B_v_local": cell_t[("variable", "local")]["infection_burden"],
            "B_v_gaussian": cell_t[("variable", "gaussian")]["infection_burden"],
            "B_v_laplace": cell_t[("variable", "laplace")]["infection_burden"],
            "did_local_minus_gauss": did_lg,
            "did_gauss_minus_laplace": did_gl,
            "rel_pct_local_minus_gauss": 100.0 * did_lg / cell_t[("constant", "local")]["infection_burden"],
            "rel_pct_gauss_minus_laplace": 100.0 * did_gl / cell_t[("constant", "laplace")]["infection_burden"],
            "min_state": min(v["minimum_state"] for v in cell_t.values()),
        })
    write_csv(RESULTS / "1d_temporal_convergence.csv", tconv_rows)

    # Part 2: Multi-Regime Amplification Phase Sweeps (N=96, dt=0.03)
    print("[2/4] Running Multi-Regime Amplification Sweeps (2A: a_beta x Delta_alpha; 2B: sigma x w_r)...", flush=True)
    sweep_a_rows = []
    for a_b in (0.5, 1.4, 2.5, 4.0, 6.0):
        for d_alp in (0.04, 0.10, 0.16, 0.22, 0.26):
            p_sw = ModelParams1D(
                beta0=0.60, a_beta=a_b, w_r=0.035, d_S=2.2, d_R=2.2,
                sigma=0.14, alpha_mean=0.70, alpha_amp=d_alp,
            )
            c_sw = {
                (ok, op): simulate_1d(nx=96, dt=0.03, order_kind=ok, op_kind=op, p=p_sw, radius_mult=8.0)
                for ok in ("constant", "variable")
                for op in ("local", "gaussian", "laplace")
            }
            lg = (c_sw[("variable", "local")]["infection_burden"] - c_sw[("constant", "local")]["infection_burden"]) - (
                c_sw[("variable", "gaussian")]["infection_burden"] - c_sw[("constant", "gaussian")]["infection_burden"]
            )
            gl = (c_sw[("variable", "gaussian")]["infection_burden"] - c_sw[("constant", "gaussian")]["infection_burden"]) - (
                c_sw[("variable", "laplace")]["infection_burden"] - c_sw[("constant", "laplace")]["infection_burden"]
            )
            ll = (c_sw[("variable", "local")]["infection_burden"] - c_sw[("constant", "local")]["infection_burden"]) - (
                c_sw[("variable", "laplace")]["infection_burden"] - c_sw[("constant", "laplace")]["infection_burden"]
            )
            sweep_a_rows.append({
                "a_beta": a_b,
                "alpha_amp": d_alp,
                "B_c_local": c_sw[("constant", "local")]["infection_burden"],
                "B_c_gaussian": c_sw[("constant", "gaussian")]["infection_burden"],
                "B_c_laplace": c_sw[("constant", "laplace")]["infection_burden"],
                "rel_pct_local_minus_gauss": 100.0 * lg / c_sw[("constant", "local")]["infection_burden"],
                "rel_pct_gauss_minus_laplace": 100.0 * gl / c_sw[("constant", "laplace")]["infection_burden"],
                "rel_pct_local_minus_laplace": 100.0 * ll / c_sw[("constant", "local")]["infection_burden"],
                "min_state": min(v["minimum_state"] for v in c_sw.values()),
            })
    write_csv(RESULTS / "1d_regime_sweep_het_amp.csv", sweep_a_rows)

    sweep_b_rows = []
    for sig in (0.04, 0.08, 0.12, 0.16, 0.20):
        for wr in (0.025, 0.040, 0.060, 0.090, 0.140):
            p_sw = ModelParams1D(
                beta0=0.60, a_beta=2.5, w_r=wr, d_S=2.2, d_R=2.2,
                sigma=sig, alpha_mean=0.70, alpha_amp=0.24,
            )
            c_sw = {
                (ok, op): simulate_1d(nx=96, dt=0.03, order_kind=ok, op_kind=op, p=p_sw, radius_mult=8.0)
                for ok in ("constant", "variable")
                for op in ("local", "gaussian", "laplace")
            }
            lg = (c_sw[("variable", "local")]["infection_burden"] - c_sw[("constant", "local")]["infection_burden"]) - (
                c_sw[("variable", "gaussian")]["infection_burden"] - c_sw[("constant", "gaussian")]["infection_burden"]
            )
            gl = (c_sw[("variable", "gaussian")]["infection_burden"] - c_sw[("constant", "gaussian")]["infection_burden"]) - (
                c_sw[("variable", "laplace")]["infection_burden"] - c_sw[("constant", "laplace")]["infection_burden"]
            )
            ll = (c_sw[("variable", "local")]["infection_burden"] - c_sw[("constant", "local")]["infection_burden"]) - (
                c_sw[("variable", "laplace")]["infection_burden"] - c_sw[("constant", "laplace")]["infection_burden"]
            )
            sweep_b_rows.append({
                "sigma": sig,
                "w_r": wr,
                "m2": c_sw[("constant", "gaussian")]["m2"],
                "rel_pct_local_minus_gauss": 100.0 * lg / c_sw[("constant", "local")]["infection_burden"],
                "rel_pct_gauss_minus_laplace": 100.0 * gl / c_sw[("constant", "laplace")]["infection_burden"],
                "rel_pct_local_minus_laplace": 100.0 * ll / c_sw[("constant", "local")]["infection_burden"],
                "min_state": min(v["minimum_state"] for v in c_sw.values()),
            })
    write_csv(RESULTS / "1d_regime_sweep_sigma_wr.csv", sweep_b_rows)

    # Part 3: 2D Periodic Spatial Extension (32x32, 48x48, 64x64)
    print("[3/4] Running 2D Periodic Extension (32x32, 48x48, 64x64)...", flush=True)
    rows_2d = []
    inter_2d = []
    n64_fields: dict[str, np.ndarray] = {}
    n64_ts_rows = []
    n64_cell = {}

    for n_grid in (32, 48, 64):
        cell_2d = {}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                res2 = simulate_2d(
                    n=n_grid, dt=0.04, T=12.0, beta0=0.70, a_beta=2.5, w_r=0.07,
                    d_sr=2.0, sigma=0.10, alpha_mean=0.72, alpha_amp=0.22,
                    order_kind=ok, op_kind=op, return_fields=(n_grid == 64),
                )
                row_clean = {k: v for k, v in res2.items() if k not in ("times", "mean_i", "I_final", "S_final")}
                rows_2d.append(row_clean)
                cell_2d[(ok, op)] = res2
                if n_grid == 64:
                    n64_fields[f"I_final_{ok}_{op}"] = res2["I_final"]
                    n64_fields[f"S_final_{ok}_{op}"] = res2["S_final"]
                    n64_cell[(ok, op)] = res2
        lg2 = (cell_2d[("variable", "local")]["infection_burden"] - cell_2d[("constant", "local")]["infection_burden"]) - (
            cell_2d[("variable", "gaussian")]["infection_burden"] - cell_2d[("constant", "gaussian")]["infection_burden"]
        )
        gl2 = (cell_2d[("variable", "gaussian")]["infection_burden"] - cell_2d[("constant", "gaussian")]["infection_burden"]) - (
            cell_2d[("variable", "laplace")]["infection_burden"] - cell_2d[("constant", "laplace")]["infection_burden"]
        )
        ll2 = (cell_2d[("variable", "local")]["infection_burden"] - cell_2d[("constant", "local")]["infection_burden"]) - (
            cell_2d[("variable", "laplace")]["infection_burden"] - cell_2d[("constant", "laplace")]["infection_burden"]
        )
        inter_2d.append({
            "n_grid": n_grid,
            "M2": cell_2d[("constant", "gaussian")]["M2"],
            "M4_local": cell_2d[("constant", "local")]["M4"],
            "M4_gaussian": cell_2d[("constant", "gaussian")]["M4"],
            "M4_laplace": cell_2d[("constant", "laplace")]["M4"],
            "m2_x_defect_gauss_laplace": abs(cell_2d[("constant", "gaussian")]["m2_x"] - cell_2d[("constant", "laplace")]["m2_x"]),
            "did_local_minus_gauss": lg2,
            "rel_pct_local_minus_gauss": 100.0 * lg2 / cell_2d[("constant", "local")]["infection_burden"],
            "did_gauss_minus_laplace": gl2,
            "rel_pct_gauss_minus_laplace": 100.0 * gl2 / cell_2d[("constant", "laplace")]["infection_burden"],
            "did_local_minus_laplace": ll2,
            "rel_pct_local_minus_laplace": 100.0 * ll2 / cell_2d[("constant", "local")]["infection_burden"],
        })
        print(f"  2D {n_grid}x{n_grid}: L-G={100*lg2/cell_2d[('constant','local')]['infection_burden']:+.3f}%, G-L={100*gl2/cell_2d[('constant','laplace')]['infection_burden']:+.3f}%, L-L={100*ll2/cell_2d[('constant','local')]['infection_burden']:+.3f}%", flush=True)

    write_csv(RESULTS / "2d_unified_3op_metrics.csv", rows_2d)
    write_csv(RESULTS / "2d_unified_interactions.csv", inter_2d)
    np.savez_compressed(RESULTS / "2d_snapshots_n64.npz", **n64_fields)

    # 2D time series & instantaneous interaction at 64x64
    times_2d = n64_cell[("constant", "local")]["times"]
    for idx, t_val in enumerate(times_2d):
        row_t = {"time": float(t_val)}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                row_t[f"mean_I_{ok}_{op}"] = float(n64_cell[(ok, op)]["mean_i"][idx])
        row_t["delta_local_minus_gauss"] = (row_t["mean_I_variable_local"] - row_t["mean_I_constant_local"]) - (
            row_t["mean_I_variable_gaussian"] - row_t["mean_I_constant_gaussian"]
        )
        row_t["delta_gauss_minus_laplace"] = (row_t["mean_I_variable_gaussian"] - row_t["mean_I_constant_gaussian"]) - (
            row_t["mean_I_variable_laplace"] - row_t["mean_I_constant_laplace"]
        )
        n64_ts_rows.append(row_t)
    write_csv(RESULTS / "2d_timeseries_n64.csv", n64_ts_rows)

    # 2D Radial Fourier Spectral Energy of I(x,y,T) at 64x64
    kx = np.fft.fftfreq(64, d=1.0 / 64)
    ky = np.fft.fftfreq(64, d=1.0 / 64)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kr = np.round(np.sqrt(KX**2 + KY**2)).astype(int)
    rad_rows = []
    for k_bin in range(1, 31):
        mask = kr == k_bin
        if not np.any(mask):
            continue
        r_obj = {"k_radial": k_bin, "num_modes": int(np.sum(mask))}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                pwr = np.abs(np.fft.fft2(n64_fields[f"I_final_{ok}_{op}"]) / (64 * 64)) ** 2
                r_obj[f"energy_{ok}_{op}"] = float(np.mean(pwr[mask]))
        rad_rows.append(r_obj)
    write_csv(RESULTS / "2d_radial_spectrum_n64.csv", rad_rows)

    # Part 4: SHA-256 Manifest & Environment Summary
    print("[4/4] Writing SHA-256 manifest & summary...", flush=True)
    elapsed = time.time() - t_start
    env_info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sympy": sp.__version__,
        "cpu_count": os.cpu_count(),
        "elapsed_seconds": elapsed,
    }
    (RESULTS / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    manifest = []
    for fpath in sorted(RESULTS.glob("*")):
        if fpath.is_file() and fpath.name != "manifest_sha256.json":
            manifest.append({"file": fpath.name, "bytes": fpath.stat().st_size, "sha256": sha256_file(fpath)})
    (RESULTS / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"ALL TIER-2 EXPERIMENTS COMPLETE in {elapsed:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
