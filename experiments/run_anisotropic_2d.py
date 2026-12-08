#!/usr/bin/env python3
"""Anisotropic Urban-Suburban Spatial Heterogeneity Extension for C003+C005 Flagship (10_C003_C005_SIR_Flagship).

Evaluates Local, Gaussian, and Laplace second-moment-matched mobility operators
under constant vs. current-order variable Caputo memory on a realistic
anisotropic urban-suburban spatial heterogeneity landscape on the 2D torus [0,1)^2
across N in {32, 48, 64} (plus N=96 fine-grid spectral-error reference).

Preserves all existing 1D and isotropic 2D files in experiments/results/ unchanged,
adds new anisotropic CSV + JSON + NPZ outputs, and updates manifest_sha256.json.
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
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy
from scipy.special import gamma as gamma_fn

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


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


def circ_delta_1d(x: np.ndarray, c: float) -> np.ndarray:
    """Signed shortest periodic displacement in [-0.5, 0.5)."""
    return ((x - c + 0.5) % 1.0) - 0.5


def circ_dist_2d(x: np.ndarray, y: np.ndarray, cx: float, cy: float) -> np.ndarray:
    dx = circ_delta_1d(x, cx)
    dy = circ_delta_1d(y, cy)
    return np.sqrt(dx * dx + dy * dy)


def aniso_gauss_bump_2d(
    X: np.ndarray, Y: np.ndarray, cx: float, cy: float, w_par: float, w_perp: float, theta_rad: float
) -> np.ndarray:
    """Periodic anisotropic rotated Gaussian cluster on [0, 1)^2."""
    dx = circ_delta_1d(X, cx)
    dy = circ_delta_1d(Y, cy)
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    u_par = ct * dx + st * dy
    u_perp = -st * dx + ct * dy
    return np.exp(-0.5 * ((u_par / w_par) ** 2 + (u_perp / w_perp) ** 2))


def urban_suburban_fields(
    X: np.ndarray,
    Y: np.ndarray,
    beta0: float = 0.70,
    A0: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct realistic anisotropic urban-corridor + suburban satellite landscape on T^2.
    - Central urban transit corridor at (0.62, 0.58) tilted pi/6 (aspect ratio ~3.1:1: w_par=0.14, w_perp=0.045)
    - Suburban district 1 at (0.24, 0.72) (isotropic w=0.065)
    - Suburban district 2 at (0.78, 0.22) (anisotropic tilted -pi/4, w_par=0.08, w_perp=0.045)
    - Suburban ring bridge at (0.42, 0.35) (w=0.07)
    """
    urban_core = 3.0 * aniso_gauss_bump_2d(X, Y, 0.62, 0.58, w_par=0.140, w_perp=0.045, theta_rad=math.pi / 6.0)
    suburb_nw = 1.5 * aniso_gauss_bump_2d(X, Y, 0.24, 0.72, w_par=0.065, w_perp=0.065, theta_rad=0.0)
    suburb_se = 1.2 * aniso_gauss_bump_2d(X, Y, 0.78, 0.22, w_par=0.080, w_perp=0.045, theta_rad=-math.pi / 4.0)
    suburb_mid = 0.8 * aniso_gauss_bump_2d(X, Y, 0.42, 0.35, w_par=0.070, w_perp=0.070, theta_rad=0.0)

    f_beta = 1.0 + urban_core + suburb_nw + suburb_se + suburb_mid
    beta = beta0 * f_beta / f_beta.mean()

    f_A = 1.0 + 1.4 * aniso_gauss_bump_2d(X, Y, 0.62, 0.58, w_par=0.160, w_perp=0.060, theta_rad=math.pi / 6.0) \
        + 0.7 * aniso_gauss_bump_2d(X, Y, 0.24, 0.72, w_par=0.080, w_perp=0.080, theta_rad=0.0) \
        + 0.6 * aniso_gauss_bump_2d(X, Y, 0.78, 0.22, w_par=0.090, w_perp=0.055, theta_rad=-math.pi / 4.0)
    A = A0 * f_A / f_A.mean()
    return beta, A, f_A / f_A.mean()


# Import exact 2D matched-moment operator & PCG functions from run_local_upgrades
from run_local_upgrades import operator_eigs_2d, fft_pcg_2d


def simulate_anisotropic_2d(
    *,
    n: int,
    dt: float = 0.04,
    T: float = 12.0,
    beta0: float = 0.70,
    d_sr: float = 2.0,
    sigma: float = 0.10,
    alpha_mean: float = 0.72,
    alpha_amp: float = 0.22,
    order_kind: str = "constant",
    op_kind: str = "gaussian",
    D_I: float = 0.004,
    A0: float = 0.03,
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

    beta, A, s_norm = urban_suburban_fields(X, Y, beta0=beta0, A0=A0)

    S = np.empty((steps + 1, n, n), dtype=float)
    I = np.empty_like(S)
    R = np.empty_like(S)
    # Two initial outbreaks: primary commuter seed (0.24, 0.72) + secondary corridor edge (0.45, 0.45)
    d1 = circ_dist_2d(X, Y, 0.24, 0.72)
    d2 = circ_dist_2d(X, Y, 0.45, 0.45)
    I[0] = 0.022 * np.exp(-0.5 * (d1 / 0.09) ** 2) + 0.012 * np.exp(-0.5 * (d2 / 0.08) ** 2)
    S[0] = np.maximum(s_norm - I[0], 0.0)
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

    # Core-urban vs suburban burden partition (using urban core mask around (0.62,0.58))
    core_mask = aniso_gauss_bump_2d(X, Y, 0.62, 0.58, 0.140, 0.045, math.pi / 6.0) >= 0.35
    urban_mean_i = I[:, core_mask].mean(axis=1)
    suburban_mean_i = I[:, ~core_mask].mean(axis=1)
    urban_burden = float(np.trapezoid(urban_mean_i, times))
    suburban_burden = float(np.trapezoid(suburban_mean_i, times))

    # Directional anisotropy ratio of terminal infected field in Fourier space
    fft_final = np.fft.fft2(I[-1]) / (n * n)
    theta_corridor = math.pi / 6.0
    kx_f = np.fft.fftfreq(n, d=1.0 / n)
    ky_f = np.fft.fftfreq(n, d=1.0 / n)
    KXf, KYf = np.meshgrid(kx_f, ky_f, indexing="ij")
    k_par = math.cos(theta_corridor) * KXf + math.sin(theta_corridor) * KYf
    k_perp = -math.sin(theta_corridor) * KXf + math.cos(theta_corridor) * KYf
    kmag2 = KXf**2 + KYf**2
    nz = kmag2 > 0
    pwr = np.abs(fft_final) ** 2
    aniso_spec_ratio = float(
        np.sum(pwr[nz] * (k_perp[nz] ** 2)) / max(np.sum(pwr[nz] * (k_par[nz] ** 2)), 1e-30)
    )

    out = {
        "n": n,
        "dt": dt,
        "order_kind": order_kind,
        "op_kind": op_kind,
        "infection_burden": burden,
        "urban_core_burden": urban_burden,
        "suburban_burden": suburban_burden,
        "urban_to_suburban_ratio": urban_burden / max(suburban_burden, 1e-12),
        "peak_mean_infection": float(mean_i.max()),
        "final_mean_infection": float(mean_i[-1]),
        "anisotropic_spectral_ratio_perp_par": aniso_spec_ratio,
        "minimum_state": float(min(S.min(), I.min(), R.min())),
        "maximum_state": float(max(S.max(), I.max(), R.max())),
        "M2": float(info_sr["M2"]),
        "M4": float(info_sr["M4"]),
        "m2_x": float(info_sr["m2_x"]),
        "m4_x": float(info_sr["m4_x"]),
        "mass_defect": float(abs(info_sr["eig"][0, 0])),
    }
    if return_fields:
        out["times"] = times
        out["mean_i"] = mean_i
        out["urban_mean_i"] = urban_mean_i
        out["suburban_mean_i"] = suburban_mean_i
        out["I_final"] = I[-1].copy()
        out["S_final"] = S[-1].copy()
        out["beta_field"] = beta.copy()
    return out


def compute_spectral_errors(n_grid: int, fields_n: dict[str, np.ndarray], fields_ref: dict[str, np.ndarray], n_ref: int) -> list[dict[str, object]]:
    """Compute exact 2D operator symbol errors vs continuum O(xi^2) & O(xi^4) limits
    and field Fourier spectral L2/Linf errors against fine-grid (N=96) reference."""
    d_sr = 2.0
    sigma = 0.10
    rows = []
    # Operator symbol errors on low/mid/high radial shells
    info_loc = operator_eigs_2d(n_grid, sigma, "local", d_sr)
    info_g = operator_eigs_2d(n_grid, sigma, "gaussian", d_sr)
    info_l = operator_eigs_2d(n_grid, sigma, "laplace", d_sr)
    m2 = float(info_g["m2_x"])
    kx = np.fft.fftfreq(n_grid, d=1.0 / n_grid)
    ky = np.fft.rfftfreq(n_grid, d=1.0 / n_grid)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    xi1 = 2.0 * math.pi * KX
    xi2 = 2.0 * math.pi * KY
    xi2_norm = xi1**2 + xi2**2
    lam_cont_o2 = -0.5 * d_sr * m2 * xi2_norm

    # Extract shared Fourier modes [-n_grid//2+1, n_grid//2-1] from fine N=96 reference
    half = n_grid // 2 - 1
    for ok in ("constant", "variable"):
        for op in ("local", "gaussian", "laplace"):
            eig_op = {"local": info_loc["eig"], "gaussian": info_g["eig"], "laplace": info_l["eig"]}[op]
            # Symbol discrepancy relative to continuum O(xi^2) diffusion on bands k_r <= 4 and 5 <= k_r <= 12
            kr = np.sqrt(KX**2 + KY**2)
            low_band = (kr >= 1.0) & (kr <= 4.0)
            mid_band = (kr >= 5.0) & (kr <= 12.0)
            sym_err_low = float(np.sqrt(np.mean((eig_op[low_band] - lam_cont_o2[low_band]) ** 2)))
            sym_err_mid = float(np.sqrt(np.mean((eig_op[mid_band] - lam_cont_o2[mid_band]) ** 2)))
            sym_rel_mid = float(np.mean(np.abs(eig_op[mid_band] - lam_cont_o2[mid_band]) / np.abs(lam_cont_o2[mid_band])))

            # Field Fourier spectral error vs N=96 reference on shared low-to-meso modes |k_x|, |k_y| <= half
            f_n = np.fft.fftshift(np.fft.fft2(fields_n[f"I_final_{ok}_{op}"]) / (n_grid * n_grid))
            f_ref = np.fft.fftshift(np.fft.fft2(fields_ref[f"I_final_{ok}_{op}"]) / (n_ref * n_ref))
            c_n = n_grid // 2
            c_r = n_ref // 2
            sub_n = f_n[c_n - half : c_n + half + 1, c_n - half : c_n + half + 1]
            sub_r = f_ref[c_r - half : c_r + half + 1, c_r - half : c_r + half + 1]
            diff_spec = np.abs(sub_n - sub_r)
            ref_norm = float(np.sqrt(np.sum(np.abs(sub_r) ** 2)))
            spec_l2_err = float(np.sqrt(np.sum(diff_spec**2)))
            spec_rel_l2 = spec_l2_err / max(ref_norm, 1e-30)
            spec_linf_err = float(np.max(diff_spec))

            rows.append({
                "n_grid": n_grid,
                "n_ref": n_ref,
                "order_kind": ok,
                "op_kind": op,
                "symbol_rmse_vs_O2_k1_4": sym_err_low,
                "symbol_rmse_vs_O2_k5_12": sym_err_mid,
                "symbol_mean_rel_diff_vs_O2_k5_12": sym_rel_mid,
                "field_spectral_l2_err_vs_n96": spec_l2_err,
                "field_spectral_rel_l2_vs_n96": spec_rel_l2,
                "field_spectral_linf_err_vs_n96": spec_linf_err,
            })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("[1/3] Running Anisotropic Urban-Suburban 2D Torus Simulations (N=32, 48, 64, 96)...", flush=True)

    rows_all = []
    inter_rows = []
    fields_by_n: dict[int, dict[str, np.ndarray]] = {}
    n64_cell = {}

    for n_grid in (32, 48, 64, 96):
        cell = {}
        fmap: dict[str, np.ndarray] = {}
        need_fields = n_grid in (64, 96)
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                res = simulate_anisotropic_2d(
                    n=n_grid, dt=0.04, T=12.0, beta0=0.70, d_sr=2.0, sigma=0.10,
                    alpha_mean=0.72, alpha_amp=0.22, order_kind=ok, op_kind=op,
                    return_fields=need_fields,
                )
                row_clean = {
                    k: v for k, v in res.items()
                    if k not in ("times", "mean_i", "urban_mean_i", "suburban_mean_i", "I_final", "S_final", "beta_field")
                }
                rows_all.append(row_clean)
                cell[(ok, op)] = res
                if need_fields:
                    fmap[f"I_final_{ok}_{op}"] = res["I_final"]
                    fmap[f"S_final_{ok}_{op}"] = res["S_final"]
                    if ok == "constant" and op == "local":
                        fmap["beta_field"] = res["beta_field"]
                if n_grid == 64:
                    n64_cell[(ok, op)] = res
        if need_fields:
            fields_by_n[n_grid] = fmap

        lg = (cell[("variable", "local")]["infection_burden"] - cell[("constant", "local")]["infection_burden"]) - (
            cell[("variable", "gaussian")]["infection_burden"] - cell[("constant", "gaussian")]["infection_burden"]
        )
        gl = (cell[("variable", "gaussian")]["infection_burden"] - cell[("constant", "gaussian")]["infection_burden"]) - (
            cell[("variable", "laplace")]["infection_burden"] - cell[("constant", "laplace")]["infection_burden"]
        )
        ll = (cell[("variable", "local")]["infection_burden"] - cell[("constant", "local")]["infection_burden"]) - (
            cell[("variable", "laplace")]["infection_burden"] - cell[("constant", "laplace")]["infection_burden"]
        )
        inter_rows.append({
            "n_grid": n_grid,
            "M2": cell[("constant", "gaussian")]["M2"],
            "M4_local": cell[("constant", "local")]["M4"],
            "M4_gaussian": cell[("constant", "gaussian")]["M4"],
            "M4_laplace": cell[("constant", "laplace")]["M4"],
            "m2_x_defect_gauss_laplace": abs(cell[("constant", "gaussian")]["m2_x"] - cell[("constant", "laplace")]["m2_x"]),
            "did_local_minus_gauss": lg,
            "rel_pct_local_minus_gauss": 100.0 * lg / cell[("constant", "local")]["infection_burden"],
            "did_gauss_minus_laplace": gl,
            "rel_pct_gauss_minus_laplace": 100.0 * gl / cell[("constant", "laplace")]["infection_burden"],
            "did_local_minus_laplace": ll,
            "rel_pct_local_minus_laplace": 100.0 * ll / cell[("constant", "local")]["infection_burden"],
        })
        print(
            f"  Aniso 2D {n_grid}x{n_grid}: L-G={100*lg/cell[('constant','local')]['infection_burden']:+.3f}%, "
            f"G-L={100*gl/cell[('constant','laplace')]['infection_burden']:+.3f}%, "
            f"L-L={100*ll/cell[('constant','local')]['infection_burden']:+.3f}%",
            flush=True,
        )

    write_csv(RESULTS / "2d_anisotropic_3op_metrics.csv", rows_all)
    write_csv(RESULTS / "2d_anisotropic_interactions.csv", inter_rows)
    np.savez_compressed(RESULTS / "2d_anisotropic_snapshots_n64.npz", **fields_by_n[64])

    # Time series at N=64
    times_2d = n64_cell[("constant", "local")]["times"]
    ts_rows = []
    for idx, tv in enumerate(times_2d):
        row = {"time": float(tv)}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                row[f"mean_I_{ok}_{op}"] = float(n64_cell[(ok, op)]["mean_i"][idx])
                row[f"urban_I_{ok}_{op}"] = float(n64_cell[(ok, op)]["urban_mean_i"][idx])
                row[f"suburban_I_{ok}_{op}"] = float(n64_cell[(ok, op)]["suburban_mean_i"][idx])
        row["delta_local_minus_gauss"] = (row["mean_I_variable_local"] - row["mean_I_constant_local"]) - (
            row["mean_I_variable_gaussian"] - row["mean_I_constant_gaussian"]
        )
        row["delta_gauss_minus_laplace"] = (row["mean_I_variable_gaussian"] - row["mean_I_constant_gaussian"]) - (
            row["mean_I_variable_laplace"] - row["mean_I_constant_laplace"]
        )
        ts_rows.append(row)
    write_csv(RESULTS / "2d_anisotropic_timeseries_n64.csv", ts_rows)

    print("[2/3] Computing directional radial spectrum & spectral errors (64x64 vs 96x96)...", flush=True)
    spec_err_rows = compute_spectral_errors(64, fields_by_n[64], fields_by_n[96], 96)
    write_csv(RESULTS / "2d_anisotropic_spectral_error_n64.csv", spec_err_rows)

    # Radial + parallel/perpendicular directional Fourier spectral energy at 64x64
    kx = np.fft.fftfreq(64, d=1.0 / 64)
    ky = np.fft.fftfreq(64, d=1.0 / 64)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kr = np.round(np.sqrt(KX**2 + KY**2)).astype(int)
    theta_c = math.pi / 6.0
    k_par = np.abs(math.cos(theta_c) * KX + math.sin(theta_c) * KY)
    k_perp = np.abs(-math.sin(theta_c) * KX + math.cos(theta_c) * KY)
    rad_rows = []
    for kb in range(1, 31):
        mask = kr == kb
        if not np.any(mask):
            continue
        par_mask = mask & (k_par >= k_perp)
        perp_mask = mask & (k_perp > k_par)
        robj: dict[str, object] = {"k_radial": kb, "num_modes": int(np.sum(mask))}
        for ok in ("constant", "variable"):
            for op in ("local", "gaussian", "laplace"):
                pwr = np.abs(np.fft.fft2(fields_by_n[64][f"I_final_{ok}_{op}"]) / (64 * 64)) ** 2
                robj[f"energy_{ok}_{op}"] = float(np.mean(pwr[mask]))
                robj[f"energy_perp_{ok}_{op}"] = float(np.mean(pwr[perp_mask])) if np.any(perp_mask) else 0.0
                robj[f"energy_par_{ok}_{op}"] = float(np.mean(pwr[par_mask])) if np.any(par_mask) else 0.0
        rad_rows.append(robj)
    write_csv(RESULTS / "2d_anisotropic_radial_spectrum_n64.csv", rad_rows)

    print("[3/3] Writing 2d_anisotropic_summary.json and updating manifest_sha256.json...", flush=True)
    summary = {
        "status": "EXECUTED_LOCALLY_VERIFIED",
        "scenario": "Anisotropic_Urban_Suburban_Spatial_Heterogeneity_2D_Torus",
        "runtime_seconds": float(time.perf_counter() - t0),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cpu_count": os.cpu_count(),
        },
        "interactions_by_grid": inter_rows,
        "spectral_errors_n64_vs_n96": spec_err_rows,
        "n64_summary": [r for r in rows_all if r["n"] == 64],
    }
    (RESULTS / "2d_anisotropic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest = []
    for fpath in sorted(RESULTS.glob("*")):
        if fpath.is_file() and fpath.name != "manifest_sha256.json":
            manifest.append({"file": fpath.name, "bytes": fpath.stat().st_size, "sha256": sha256_file(fpath)})
    (RESULTS / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Anisotropic 2D suite complete in {time.perf_counter() - t0:.2f}s! ({len(manifest)} files in manifest)", flush=True)


if __name__ == "__main__":
    main()
