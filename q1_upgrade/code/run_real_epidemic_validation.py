#!/usr/bin/env python3
"""Pillar 1: Real Public Multi-Region Epidemiological Wave & Mobility Validation.

Uses genuine, SHA-256-verified public surveillance records from the Italian Civil Protection
Department (PCM-DPC, dati-regioni/dpc-covid19-ita-regioni.csv) across 10 contiguous mainland
Italian regions spanning the complete North-Central-South corridor (Lombardia, Piemonte,
Liguria, Emilia-Romagna, Veneto, Toscana, Marche, Lazio, Campania, Puglia; 50.3M residents).

Evaluates 7 matched-budget spatial-memory SIR models on a strictly leak-free temporal split
(calibration window vs. unseen future forecast tail):
  1. Integer-Local      (alpha = 1, L_loc)
  2. Constant-Local     (alpha = alpha_bar, L_loc)
  3. Constant-Gaussian  (alpha = alpha_bar, L_G)
  4. Constant-Laplace   (alpha = alpha_bar, L_L)
  5. Variable-Local     (alpha_V(t) = alpha_bar + Delta_alpha * sin(2*pi*t/T), L_loc)
  6. Variable-Gaussian  (alpha_V(t), L_G)
  7. Variable-Laplace   (alpha_V(t), L_L)

Spatial transport operators L_loc, L_G, L_L are constructed on the real geographic Haversine
distance graph (km) and matched to identical discrete graph second moment M_2 to machine
precision via 70-step bisection, preserving the fourth-order kurtosis hierarchy
M_4^{loc} < M_4^G < M_4^L and exact discrete total mass conservation (< 1e-13).

Primary validation wave:
  Autumn 2020 Tiered-Restriction Wave (2020-10-01 to 2021-01-28, T=120 days;
  calibration days 0..74, strictly held-out forecast tail days 75..119).
Regime-boundary contrast check:
  Spring 2020 National-Lockdown Wave (2020-03-01 to 2020-06-28, T=120 days;
  calibration days 0..64, strictly held-out forecast tail days 65..119).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import gamma as gamma_fn
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RAW_CSV = RESULTS / "data_raw" / "dpc-covid19-ita-regioni.csv"
PROV_JSON = RESULTS / "real_epidemic_provenance.json"

REGIONS = [
    "Lombardia",
    "Piemonte",
    "Liguria",
    "Emilia-Romagna",
    "Veneto",
    "Toscana",
    "Marche",
    "Lazio",
    "Campania",
    "Puglia",
]

# Official ISTAT resident population by region (1 January 2020)
ISTAT_POP_2020 = np.array(
    [
        10060574,
        4356406,
        1550640,
        4459477,
        4905854,
        3729641,
        1525271,
        5879082,
        5801692,
        4028841,
    ],
    dtype=float,
)

# Direct shared land borders among the 10 contiguous mainland regions (15 undirected edges)
LAND_BORDERS = [
    ("Lombardia", "Piemonte"),
    ("Lombardia", "Emilia-Romagna"),
    ("Lombardia", "Veneto"),
    ("Piemonte", "Liguria"),
    ("Piemonte", "Emilia-Romagna"),
    ("Liguria", "Emilia-Romagna"),
    ("Liguria", "Toscana"),
    ("Emilia-Romagna", "Veneto"),
    ("Emilia-Romagna", "Toscana"),
    ("Emilia-Romagna", "Marche"),
    ("Toscana", "Marche"),
    ("Toscana", "Lazio"),
    ("Marche", "Lazio"),
    ("Lazio", "Campania"),
    ("Campania", "Puglia"),
]

MODEL_SPECS = [
    ("integer", "local"),
    ("constant", "local"),
    ("constant", "gaussian"),
    ("constant", "laplace"),
    ("variable", "local"),
    ("variable", "gaussian"),
    ("variable", "laplace"),
]


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    mat = list(rows)
    if not mat:
        raise ValueError(f"Empty rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mat[0]))
        w.writeheader()
        w.writerows(mat)


def verify_raw_provenance() -> dict[str, object]:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing downloaded CSV: {RAW_CSV}")
    if not PROV_JSON.exists():
        raise FileNotFoundError(f"Missing provenance manifest: {PROV_JSON}")
    prov = json.loads(PROV_JSON.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    if actual_sha != prov["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch: expected {prov['sha256']}, got {actual_sha}")
    return prov


def build_geographic_operators(
    coords: pd.DataFrame, sigma_km: float = 220.0
) -> tuple[dict[str, np.ndarray], dict[str, object], np.ndarray, np.ndarray]:
    k_reg = len(REGIONS)
    dist = np.zeros((k_reg, k_reg), dtype=float)
    for i in range(k_reg):
        for j in range(k_reg):
            if i == j:
                continue
            lat1, lon1 = np.radians(coords.iloc[i])
            lat2, lon2 = np.radians(coords.iloc[j])
            dlat, dlon = lat2 - lat1, lon2 - lon1
            a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
            dist[i, j] = 2.0 * 6371.0 * math.asin(math.sqrt(a))

    idx_map = {r: i for i, r in enumerate(REGIONS)}
    adj = np.zeros((k_reg, k_reg), dtype=float)
    for u, v in LAND_BORDERS:
        adj[idx_map[u], idx_map[v]] = 1.0
        adj[idx_map[v], idx_map[u]] = 1.0

    off_mask = ~np.eye(k_reg, dtype=bool)
    w_g = np.where(off_mask, np.exp(-0.5 * (dist / sigma_km) ** 2), 0.0)
    w_g = w_g * (k_reg / float(w_g.sum()))
    m2_target = float(np.sum(w_g * (dist**2)) / k_reg)

    def build_laplace(scale_b: float) -> np.ndarray:
        w = np.where(off_mask, np.exp(-dist / scale_b), 0.0)
        return w * (k_reg / float(w.sum()))

    lo, hi = 1.0, 5000.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if float(np.sum(build_laplace(mid) * (dist**2)) / k_reg) < m2_target:
            lo = mid
        else:
            hi = mid
    b_star = 0.5 * (lo + hi)
    w_l = build_laplace(b_star)

    w_loc_raw = np.where(adj > 0.0, 1.0 / (dist**2 + 1e-12), 0.0)
    m2_loc_raw = float(np.sum(w_loc_raw * (dist**2)) / k_reg)
    w_loc = w_loc_raw * (m2_target / m2_loc_raw)

    ops: dict[str, np.ndarray] = {}
    moments: dict[str, object] = {
        "sigma_km": sigma_km,
        "b_star_km": b_star,
        "min_dist_km": float(dist[off_mask].min()),
        "median_dist_km": float(np.median(dist[off_mask])),
        "max_dist_km": float(dist.max()),
        "operators": {},
    }
    for name, w_mat in (("local", w_loc), ("gaussian", w_g), ("laplace", w_l)):
        lap_op = w_mat - np.diag(w_mat.sum(axis=1))
        col_sum_defect = float(np.max(np.abs(lap_op.sum(axis=0))))
        if col_sum_defect > 1e-13:
            raise RuntimeError(f"Non-conservative operator {name}: {col_sum_defect}")
        eigvals = np.sort(np.linalg.eigvalsh(lap_op))[::-1]
        ops[name] = lap_op
        moments["operators"][name] = {
            "M2_km2": float(np.sum(w_mat * (dist**2)) / k_reg),
            "M4_km4": float(np.sum(w_mat * (dist**4)) / k_reg),
            "fiedler_eig": float(eigvals[1]),
            "min_eig": float(eigvals[-1]),
            "col_sum_defect": col_sum_defect,
        }

    m2_l = moments["operators"]["laplace"]["M2_km2"]
    m2_loc = moments["operators"]["local"]["M2_km2"]
    if abs(m2_l - m2_target) / m2_target > 1e-14 or abs(m2_loc - m2_target) / m2_target > 1e-14:
        raise RuntimeError("Second-moment matching failed on regional graph")
    m4_loc = moments["operators"]["local"]["M4_km4"]
    m4_g = moments["operators"]["gaussian"]["M4_km4"]
    m4_l = moments["operators"]["laplace"]["M4_km4"]
    if not (m4_loc < m4_g < m4_l):
        raise RuntimeError(f"Fourth-moment kurtosis hierarchy broken: {m4_loc}, {m4_g}, {m4_l}")
    return ops, moments, dist, adj


def simulate_graph_sir(
    l_op: np.ndarray,
    t_days: int,
    t_period: float,
    beta_vec: np.ndarray,
    gamma_val: float,
    d_s: float,
    d_i: float,
    alpha_mode: str,
    alpha_params: tuple[float, ...],
    s0_vec: np.ndarray,
    i0_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Mass-conserving Gauss-Seidel M-matrix L1 solver for coupled regional SIR."""
    k_reg = len(REGIONS)
    steps = t_days - 1
    s_arr = np.empty((t_days, k_reg), dtype=float)
    i_arr = np.empty((t_days, k_reg), dtype=float)
    r_arr = np.empty((t_days, k_reg), dtype=float)
    s_arr[0] = s0_vec
    i_arr[0] = i0_vec
    r_arr[0] = 0.0

    ds_hist = np.empty((steps, k_reg), dtype=float)
    di_hist = np.empty((steps, k_reg), dtype=float)
    dr_hist = np.empty((steps, k_reg), dtype=float)
    ident = np.eye(k_reg)
    inc = np.empty((t_days, k_reg), dtype=float)
    inc[0] = beta_vec * s_arr[0] * i_arr[0]

    for n in range(1, steps + 1):
        t_val = float(n)
        if alpha_mode == "integer":
            alpha = 1.0
        elif alpha_mode == "constant":
            alpha = alpha_params[0]
        elif alpha_mode == "variable":
            a_bar, d_a = alpha_params
            alpha = max(0.35, min(0.995, a_bar + d_a * math.sin(2.0 * math.pi * t_val / t_period)))
        else:
            raise ValueError(f"Unknown alpha_mode: {alpha_mode}")

        if alpha >= 1.0 - 1e-12:
            c_n = 1.0
            hs, hi, hr = s_arr[n - 1], i_arr[n - 1], r_arr[n - 1]
        else:
            c_n = float(gamma_fn(2.0 - alpha))
            if n == 1:
                hs, hi, hr = s_arr[0], i_arr[0], r_arr[0]
            else:
                ks = np.arange(n - 1, 0, -1, dtype=float)
                w_l1 = (ks + 1.0) ** (1.0 - alpha) - ks ** (1.0 - alpha)
                hs = s_arr[n - 1] - w_l1 @ ds_hist[: n - 1]
                hi = i_arr[n - 1] - w_l1 @ di_hist[: n - 1]
                hr = r_arr[n - 1] - w_l1 @ dr_hist[: n - 1]

        mat_s = ident - c_n * d_s * l_op + np.diag(c_n * beta_vec * i_arr[n - 1])
        s_arr[n] = np.linalg.solve(mat_s, hs)
        new_inf = beta_vec * s_arr[n] * i_arr[n - 1]
        mat_i = ident - c_n * d_i * l_op + c_n * gamma_val * ident
        i_arr[n] = np.linalg.solve(mat_i, hi + c_n * new_inf)
        mat_r = ident - c_n * d_s * l_op
        r_arr[n] = np.linalg.solve(mat_r, hr + c_n * gamma_val * i_arr[n])
        inc[n] = new_inf

        ds_hist[n - 1] = s_arr[n] - s_arr[n - 1]
        di_hist[n - 1] = i_arr[n] - i_arr[n - 1]
        dr_hist[n - 1] = r_arr[n] - r_arr[n - 1]

    init_mass = float((s_arr[0] + i_arr[0] + r_arr[0]).sum())
    rel_mass_err = float(np.max(np.abs((s_arr + i_arr + r_arr).sum(axis=1) - init_mass)) / init_mass)
    min_state = float(min(s_arr.min(), i_arr.min(), r_arr.min()))
    return s_arr, i_arr, r_arr, inc, rel_mass_err, min_state


def compute_powerlaw_tail_slope_error(
    pred: np.ndarray, obs: np.ndarray, t_cal: int
) -> np.ndarray:
    """Measure absolute error in post-peak log-log power-law decay exponent per region."""
    k_reg = obs.shape[1]
    errs = np.empty(k_reg, dtype=float)
    eps = 0.25
    for j in range(k_reg):
        pk_idx = int(np.argmax(obs[:t_cal, j]))
        start = max(pk_idx + 1, t_cal)
        t_rel = np.arange(1, obs.shape[0] - start + 1, dtype=float)
        x_log = np.log(t_rel + 7.0)
        y_obs_log = np.log(np.maximum(obs[start:, j], eps))
        y_prd_log = np.log(np.maximum(pred[start:, j], eps))
        slope_obs = float(np.polyfit(x_log, y_obs_log, 1)[0])
        slope_prd = float(np.polyfit(x_log, y_prd_log, 1)[0])
        errs[j] = abs(slope_prd - slope_obs)
    return errs


def paired_bootstrap_ci(
    diffs: np.ndarray, n_boot: int = 10000, seed: int = 202612
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def evaluate_wave(
    df: pd.DataFrame,
    ops: dict[str, np.ndarray],
    wave_id: str,
    start_date: str,
    end_date: str,
    t_cal: int,
    tail_start: int,
) -> dict[str, object]:
    sub_ext = df[
        (df["date"] >= pd.Timestamp(start_date) - pd.Timedelta(days=6))
        & (df["date"] <= pd.Timestamp(end_date))
        & (df["denominazione_regione"].isin(REGIONS))
    ].copy()
    piv_new = sub_ext.pivot(index="date", columns="denominazione_regione", values="nuovi_positivi")[
        REGIONS
    ]
    if piv_new.isna().any().any():
        raise ValueError(f"Missing daily incidence entries in {wave_id}")
    piv_new_clean = piv_new.clip(lower=0.0)
    piv_new7 = piv_new_clean.rolling(7, min_periods=1).mean().loc[start_date:end_date]
    dates = [d.strftime("%Y-%m-%d") for d in piv_new7.index]
    y_obs = piv_new7.to_numpy(dtype=float) / (ISTAT_POP_2020[None, :] / 1e5)

    t_all = y_obs.shape[0]
    k_reg = len(REGIONS)
    y_cal = y_obs[:t_cal]
    y_test = y_obs[t_cal:]
    reg_scale = np.maximum(y_cal.max(axis=0), 1.0)
    scale_unit = float(np.median(y_cal.max(axis=0))) * 5.0
    i0_base = np.maximum(y_cal[0], 0.5) / scale_unit * 7.0

    # Diagnostics of empirical tail shape (power-law vs exponential R^2)
    r2_exp_list, r2_pow_list = [], []
    for j in range(k_reg):
        pk = int(np.argmax(y_obs[:, j]))
        t_t = np.arange(1, t_all - pk, dtype=float)
        y_t = y_obs[pk + 1 :, j]
        mask = y_t > 0.0
        r2_exp_list.append(float(np.corrcoef(t_t[mask], np.log(y_t[mask]))[0, 1] ** 2))
        r2_pow_list.append(float(np.corrcoef(np.log(t_t[mask] + 7.0), np.log(y_t[mask]))[0, 1] ** 2))

    summary_rows: list[dict[str, object]] = []
    regional_rows: list[dict[str, object]] = []
    preds_by_model: dict[str, np.ndarray] = {}
    metrics_by_model: dict[str, dict[str, np.ndarray]] = {}
    params_by_model: dict[str, dict[str, object]] = {}

    for alpha_mode, op_name in MODEL_SPECS:
        model_key = f"{alpha_mode}_{op_name}"
        l_op = ops[op_name]

        def unpack(theta: np.ndarray):
            beta_vec = theta[0:k_reg]
            gamma_v = float(theta[k_reg])
            d_i = float(theta[k_reg + 1])
            d_s = float(theta[k_reg + 2])
            s0_val = float(theta[k_reg + 3])
            i0_mult = float(theta[k_reg + 4])
            if alpha_mode == "integer":
                ap: tuple[float, ...] = ()
            elif alpha_mode == "constant":
                ap = (float(theta[k_reg + 5]),)
            elif alpha_mode == "variable":
                ap = (float(theta[k_reg + 5]), float(theta[k_reg + 6]))
            else:
                raise ValueError(alpha_mode)
            return beta_vec, gamma_v, d_i, d_s, s0_val, i0_mult, ap

        def resid_fn(theta: np.ndarray) -> np.ndarray:
            beta_vec, gamma_v, d_i, d_s, s0_val, i0_mult, ap = unpack(theta)
            _, _, _, inc, _, _ = simulate_graph_sir(
                l_op,
                t_cal,
                float(t_all - 1),
                beta_vec,
                gamma_v,
                d_s,
                d_i,
                alpha_mode,
                ap,
                np.full(k_reg, s0_val),
                i0_base * i0_mult,
            )
            pred = inc * scale_unit
            return ((pred - y_cal) / reg_scale[None, :]).ravel()

        lb = [0.01] * k_reg + [0.01, 1e-4, 1e-4, 0.2, 0.2]
        ub = [1.50] * k_reg + [0.50, 0.30, 0.45, 15.0, 5.0]
        x0_base = [0.12] * k_reg + [0.06, 0.015, 0.03, 2.5, 1.0]
        if alpha_mode == "integer":
            x0_list = [x0_base, [0.18] * k_reg + [0.09, 0.005, 0.08, 2.0, 1.0]]
        elif alpha_mode == "constant":
            lb += [0.45]
            ub += [0.99]
            x0_list = [x0_base + [0.82], x0_base + [0.68]]
        elif alpha_mode == "variable":
            lb += [0.50, -0.25]
            ub += [0.95, 0.25]
            x0_list = [x0_base + [0.80, 0.12], x0_base + [0.80, -0.12]]
        else:
            raise ValueError(alpha_mode)

        best_opt = None
        for x0 in x0_list:
            opt = least_squares(resid_fn, x0, bounds=(lb, ub), max_nfev=260, ftol=1e-8, xtol=1e-8)
            if best_opt is None or opt.cost < best_opt.cost:
                best_opt = opt
        assert best_opt is not None

        beta_vec, gamma_v, d_i, d_s, s0_val, i0_mult, ap = unpack(best_opt.x)
        _, _, _, inc_full, rel_mass_err, min_state = simulate_graph_sir(
            l_op,
            t_all,
            float(t_all - 1),
            beta_vec,
            gamma_v,
            d_s,
            d_i,
            alpha_mode,
            ap,
            np.full(k_reg, s0_val),
            i0_base * i0_mult,
        )
        if rel_mass_err >= 1e-13:
            raise RuntimeError(f"Mass conservation failure in {wave_id}/{model_key}: {rel_mass_err}")
        if min_state < -1e-15:
            raise RuntimeError(f"Positivity violation in {wave_id}/{model_key}: {min_state}")

        pred = inc_full * scale_unit
        preds_by_model[model_key] = pred

        cal_rmse = np.sqrt(np.mean((pred[:t_cal] - y_cal) ** 2, axis=0))
        test_rmse = np.sqrt(np.mean((pred[t_cal:] - y_test) ** 2, axis=0))
        test_nrmse = test_rmse / np.maximum(y_obs.max(axis=0), 1.0)
        tail_rmse = np.sqrt(np.mean((pred[tail_start:] - y_obs[tail_start:]) ** 2, axis=0))
        pk_day_err = np.abs(np.argmax(pred, axis=0) - np.argmax(y_obs, axis=0)).astype(float)
        pk_ht_err = np.abs(np.max(pred, axis=0) - np.max(y_obs, axis=0)) / np.maximum(
            y_obs.max(axis=0), 1.0
        )
        tail_slope_err = compute_powerlaw_tail_slope_error(pred, y_obs, t_cal)

        metrics_by_model[model_key] = {
            "cal_rmse": cal_rmse,
            "test_rmse": test_rmse,
            "test_nrmse": test_nrmse,
            "tail_rmse": tail_rmse,
            "pk_day_err": pk_day_err,
            "pk_ht_err": pk_ht_err,
            "tail_slope_err": tail_slope_err,
        }
        params_by_model[model_key] = {
            "gamma": gamma_v,
            "d_I": d_i,
            "d_S": d_s,
            "S0": s0_val,
            "i0_mult": i0_mult,
            "alpha_params": list(ap),
            "beta_mean": float(beta_vec.mean()),
            "beta_min": float(beta_vec.min()),
            "beta_max": float(beta_vec.max()),
            "n_params": len(best_opt.x),
        }

        summary_rows.append(
            {
                "wave": wave_id,
                "model": model_key,
                "alpha_mode": alpha_mode,
                "operator": op_name,
                "n_params": len(best_opt.x),
                "cal_rmse_mean": float(cal_rmse.mean()),
                "test_rmse_mean": float(test_rmse.mean()),
                "test_rmse_median": float(np.median(test_rmse)),
                "test_nrmse_mean": float(test_nrmse.mean()),
                "tail_rmse_mean": float(tail_rmse.mean()),
                "tail_slope_err_mean": float(tail_slope_err.mean()),
                "peak_day_err_mean": float(pk_day_err.mean()),
                "peak_height_rel_err_pct": float(pk_ht_err.mean() * 100.0),
                "d_I": d_i,
                "d_S": d_s,
                "alpha_bar": float(ap[0]) if len(ap) >= 1 else 1.0,
                "delta_alpha": float(ap[1]) if len(ap) >= 2 else 0.0,
                "rel_mass_err": rel_mass_err,
                "min_state": min_state,
            }
        )

        for j, reg in enumerate(REGIONS):
            regional_rows.append(
                {
                    "wave": wave_id,
                    "model": model_key,
                    "region": reg,
                    "cal_rmse": float(cal_rmse[j]),
                    "test_rmse": float(test_rmse[j]),
                    "test_nrmse": float(test_nrmse[j]),
                    "tail_rmse": float(tail_rmse[j]),
                    "tail_slope_err": float(tail_slope_err[j]),
                    "peak_day_err": float(pk_day_err[j]),
                    "peak_height_rel_err_pct": float(pk_ht_err[j] * 100.0),
                    "obs_peak": float(y_obs[:, j].max()),
                    "pred_peak": float(pred[:, j].max()),
                }
            )
        print(
            f"[{wave_id}] {model_key:18s} | cal={cal_rmse.mean():5.2f} | "
            f"test={test_rmse.mean():5.2f} (nRMSE={test_nrmse.mean():.3f}) | "
            f"tail={tail_rmse.mean():5.2f} | slopeErr={tail_slope_err.mean():.3f} | "
            f"pkD={pk_day_err.mean():4.1f}d | pkH={pk_ht_err.mean()*100:4.1f}% | "
            f"dI={d_i:.4f} dS={d_s:.4f} | ap={[round(x,3) for x in ap]} | mass={rel_mass_err:.1e}"
        )

    # Paired nonparametric statistics (Wilcoxon signed-rank & 10,000-resample paired bootstrap CI)
    comparisons = [
        ("variable_laplace", "integer_local"),
        ("variable_laplace", "constant_local"),
        ("variable_laplace", "constant_gaussian"),
        ("variable_laplace", "constant_laplace"),
        ("variable_laplace", "variable_local"),
        ("variable_laplace", "variable_gaussian"),
        ("constant_laplace", "integer_local"),
    ]
    stat_rows = []
    for m_a, m_b in comparisons:
        for metric_name in ("test_rmse", "tail_rmse", "tail_slope_err", "peak_height_rel_err_pct"):
            if metric_name == "peak_height_rel_err_pct":
                arr_a = metrics_by_model[m_a]["pk_ht_err"] * 100.0
                arr_b = metrics_by_model[m_b]["pk_ht_err"] * 100.0
            else:
                arr_a = metrics_by_model[m_a][metric_name]
                arr_b = metrics_by_model[m_b][metric_name]
            diffs = arr_a - arr_b  # negative = m_a improves (lower error) over m_b
            mean_d, ci_lo, ci_hi = paired_bootstrap_ci(diffs)
            wins = int(np.sum(arr_a < arr_b))
            if np.allclose(diffs, 0.0):
                p_val = 1.0
            else:
                _, p_val = wilcoxon(arr_a, arr_b)
            pct_red = (float(arr_b.mean() - arr_a.mean()) / float(arr_b.mean())) * 100.0
            stat_rows.append(
                {
                    "wave": wave_id,
                    "model_a": m_a,
                    "model_b": m_b,
                    "metric": metric_name,
                    "mean_a": float(arr_a.mean()),
                    "mean_b": float(arr_b.mean()),
                    "mean_diff_a_minus_b": mean_d,
                    "boot95_ci_lo": ci_lo,
                    "boot95_ci_hi": ci_hi,
                    "pct_reduction": pct_red,
                    "wins_a_over_b": wins,
                    "n_regions": k_reg,
                    "wilcoxon_p": float(p_val),
                }
            )

    # Export trajectories for plotting (obs + key models)
    traj_rows = []
    for t_idx in range(t_all):
        row: dict[str, object] = {"day": t_idx, "date": dates[t_idx], "is_test": int(t_idx >= t_cal)}
        for j, reg in enumerate(REGIONS):
            slug = reg.lower().replace("-", "_")
            row[f"obs_{slug}"] = float(y_obs[t_idx, j])
            for mk in ("integer_local", "constant_laplace", "variable_local", "variable_gaussian", "variable_laplace"):
                row[f"{mk}_{slug}"] = float(preds_by_model[mk][t_idx, j])
        traj_rows.append(row)

    return {
        "wave_id": wave_id,
        "start_date": start_date,
        "end_date": end_date,
        "t_all": t_all,
        "t_cal": t_cal,
        "t_test": t_all - t_cal,
        "tail_start": tail_start,
        "empirical_tail_r2_exp_mean": float(np.mean(r2_exp_list)),
        "empirical_tail_r2_pow_mean": float(np.mean(r2_pow_list)),
        "empirical_pow_beats_exp_count": int(sum(p > e for p, e in zip(r2_pow_list, r2_exp_list))),
        "summary_rows": summary_rows,
        "regional_rows": regional_rows,
        "stat_rows": stat_rows,
        "traj_rows": traj_rows,
        "params_by_model": params_by_model,
    }


def main() -> None:
    prov = verify_raw_provenance()
    df = pd.read_csv(RAW_CSV)
    df["date"] = pd.to_datetime(df["data"]).dt.normalize()
    coords = (
        df[df["denominazione_regione"].isin(REGIONS)]
        .groupby("denominazione_regione")[["lat", "long"]]
        .first()
        .loc[REGIONS]
    )

    ops, graph_moments, dist_mat, adj_mat = build_geographic_operators(coords, sigma_km=220.0)

    # Save region metadata (coordinates, population, distance matrix summary)
    reg_meta_rows = []
    for i, r in enumerate(REGIONS):
        reg_meta_rows.append(
            {
                "region": r,
                "lat": float(coords.loc[r, "lat"]),
                "lon": float(coords.loc[r, "long"]),
                "population_istat_2020": int(ISTAT_POP_2020[i]),
                "land_border_degree": int(adj_mat[i].sum()),
                "dist_to_lombardia_km": float(dist_mat[i, 0]),
            }
        )
    write_csv(RESULTS / "real_epidemic_regions_metadata.csv", reg_meta_rows)

    # Primary validation: Wave 2 Autumn 2020 (tiered restrictions, open inter-regional corridor, heavy tail)
    w2 = evaluate_wave(
        df, ops, "Italy_Wave2_Autumn2020", "2020-10-01", "2021-01-28", t_cal=75, tail_start=90
    )
    # Regime-boundary contrast: Wave 1 Spring 2020 (strict national lockdown, exponential suppression)
    w1 = evaluate_wave(
        df, ops, "Italy_Wave1_Spring2020_Lockdown", "2020-03-01", "2020-06-28", t_cal=65, tail_start=85
    )

    write_csv(RESULTS / "real_epidemic_model_summary.csv", w2["summary_rows"] + w1["summary_rows"])
    write_csv(RESULTS / "real_epidemic_regional_errors.csv", w2["regional_rows"] + w1["regional_rows"])
    write_csv(RESULTS / "real_epidemic_paired_stats.csv", w2["stat_rows"] + w1["stat_rows"])
    write_csv(RESULTS / "real_epidemic_wave2_trajectories.csv", w2["traj_rows"])

    full_summary = {
        "provenance": {
            "dataset_name": prov["dataset_name"],
            "download_url": prov["download_url"],
            "sha256": prov["sha256"],
            "http_status": prov["http_status"],
            "n_regions": len(REGIONS),
            "regions": REGIONS,
            "total_population_istat_2020": int(ISTAT_POP_2020.sum()),
        },
        "graph_operators": graph_moments,
        "wave2_autumn2020": {
            k: w2[k]
            for k in (
                "start_date",
                "end_date",
                "t_all",
                "t_cal",
                "t_test",
                "tail_start",
                "empirical_tail_r2_exp_mean",
                "empirical_tail_r2_pow_mean",
                "empirical_pow_beats_exp_count",
                "params_by_model",
            )
        },
        "wave1_spring2020_contrast": {
            k: w1[k]
            for k in (
                "start_date",
                "end_date",
                "t_all",
                "t_cal",
                "t_test",
                "tail_start",
                "empirical_tail_r2_exp_mean",
                "empirical_tail_r2_pow_mean",
                "empirical_pow_beats_exp_count",
                "params_by_model",
            )
        },
    }
    (RESULTS / "real_epidemic_validation_summary.json").write_text(
        json.dumps(full_summary, indent=2), encoding="utf-8"
    )
    print("\nSaved all Pillar 1 real-epidemic validation tables & trajectories cleanly.")


if __name__ == "__main__":
    main()
