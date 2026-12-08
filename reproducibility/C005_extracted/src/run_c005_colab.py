#!/usr/bin/env python3
"""C003: variable-order memory x mixed-mobility SIR interaction study.

The script is self-contained for official Google Colab CLI execution.  The
temporal derivative is the type-I variable-order Caputo operator evaluated
with an L1 history formula.  Susceptible/recovered mobility is either a
conservative compact nonlocal kernel or a moment-matched local diffusion;
infected mobility is local in both arms.  A 2x2 factorial contrast isolates
the non-additive memory--mobility interaction rather than treating module
composition as evidence of novelty.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from scipy.special import gamma as gamma_function


@dataclass(frozen=True)
class EpidemicParameters:
    beta0: float = 0.42
    beta_heterogeneity: float = 1.40
    risk_center: float = 0.67
    risk_width: float = 0.060
    birth_rate: float = 0.03
    birth_heterogeneity: float = 1.50
    birth_width: float = 0.075
    natural_death: float = 0.03
    recovery: float = 0.14
    disease_death: float = 0.01
    susceptible_nonlocal_rate: float = 0.90
    recovered_nonlocal_rate: float = 0.90
    infected_diffusion: float = 0.0040
    kernel_sigma: float = 0.15
    alpha_mean: float = 0.78
    alpha_amplitude: float = 0.16
    initial_infection_amplitude: float = 0.030
    initial_infection_center: float = 0.20
    initial_infection_width: float = 0.085

    @property
    def removal(self) -> float:
        return self.natural_death + self.recovery + self.disease_death

    def validate(self) -> None:
        if not 0.0 < self.alpha_mean - abs(self.alpha_amplitude):
            raise ValueError("alpha(t) must remain positive")
        if not self.alpha_mean + abs(self.alpha_amplitude) < 1.0:
            raise ValueError("alpha(t) must remain below one")
        if self.beta0 <= 0.0 or self.removal <= 0.0:
            raise ValueError("epidemiological rates must be positive")


def circular_distance(x: np.ndarray | float, center: float) -> np.ndarray:
    values = np.asarray(x)
    return np.minimum(np.abs(values - center), 1.0 - np.abs(values - center))


def periodic_laplacian(nx: int, dx: float) -> csr_matrix:
    main = -2.0 * np.ones(nx)
    off = np.ones(nx - 1)
    matrix = diags((off, main, off), offsets=(-1, 0, 1), shape=(nx, nx), format="lil")
    matrix[0, nx - 1] = 1.0
    matrix[nx - 1, 0] = 1.0
    return (matrix.tocsr() / dx**2).astype(float)


def compact_nonlocal_operator(nx: int, dx: float, sigma: float) -> tuple[csr_matrix, float]:
    radius = max(1, min(nx // 2 - 1, int(math.ceil(3.0 * sigma / dx))))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets * dx / sigma) ** 2)
    weights = weights / weights.sum()
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row in range(nx):
        for offset, weight in zip(offsets, weights, strict=True):
            rows.append(row)
            cols.append((row + int(offset)) % nx)
            data.append(float(weight))
    kernel = csr_matrix((data, (rows, cols)), shape=(nx, nx))
    operator = kernel - eye(nx, format="csr")
    second_moment = float(np.sum(weights * (offsets * dx) ** 2))
    return operator, second_moment


def alpha_profile(kind: str, p: EpidemicParameters, horizon: float) -> Callable[[float], float]:
    if kind == "constant":
        return lambda t: p.alpha_mean
    if kind == "variable":
        return lambda t: p.alpha_mean + p.alpha_amplitude * math.sin(2.0 * math.pi * t / horizon)
    if kind == "integer":
        return lambda t: 1.0
    raise ValueError(kind)


def l1_history(states: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """Return the known-state side of the L1 update at index n."""

    if n == 1 or alpha >= 1.0 - 1e-13:
        return states[n - 1].copy()
    k = np.arange(1, n, dtype=float)
    weights = (k + 1.0) ** (1.0 - alpha) - k ** (1.0 - alpha)
    increments = states[1:n] - states[: n - 1]
    return states[n - 1] - np.tensordot(weights, increments[::-1], axes=(0, 0))


def normalized_bump(x: np.ndarray, center: float, width: float, amplitude: float) -> np.ndarray:
    shape = 1.0 + amplitude * np.exp(-0.5 * (circular_distance(x, center) / width) ** 2)
    return shape / shape.mean()


def initial_state(x: np.ndarray, p: EpidemicParameters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distance = circular_distance(x, p.initial_infection_center)
    infected = p.initial_infection_amplitude * np.exp(-0.5 * (distance / p.initial_infection_width) ** 2)
    susceptible_equilibrium = normalized_bump(
        x, p.risk_center, p.birth_width, p.birth_heterogeneity
    )
    susceptible = susceptible_equilibrium - infected
    recovered = np.zeros_like(x)
    return susceptible, infected, recovered


def simulate(
    *,
    nx: int,
    dt: float,
    horizon: float,
    order_kind: str,
    mobility_kind: str,
    p: EpidemicParameters,
) -> dict[str, object]:
    p.validate()
    if mobility_kind not in {"mixed", "matched_local"}:
        raise ValueError(mobility_kind)
    steps = int(round(horizon / dt))
    dt = horizon / steps
    times = np.linspace(0.0, horizon, steps + 1)
    x = np.arange(nx, dtype=float) / nx
    dx = 1.0 / nx
    laplacian = periodic_laplacian(nx, dx)
    nonlocal_operator, second_moment = compact_nonlocal_operator(nx, dx, p.kernel_sigma)
    local_equivalent_s = p.susceptible_nonlocal_rate * second_moment / 2.0
    local_equivalent_r = p.recovered_nonlocal_rate * second_moment / 2.0
    if mobility_kind == "mixed":
        operator_s = p.susceptible_nonlocal_rate * nonlocal_operator
        operator_r = p.recovered_nonlocal_rate * nonlocal_operator
    else:
        operator_s = local_equivalent_s * laplacian
        operator_r = local_equivalent_r * laplacian
    operator_i = p.infected_diffusion * laplacian
    identity = eye(nx, format="csr")
    risk_bump = np.exp(-0.5 * (circular_distance(x, p.risk_center) / p.risk_width) ** 2)
    beta_shape = 1.0 + p.beta_heterogeneity * risk_bump
    beta = p.beta0 * beta_shape / beta_shape.mean()
    births = p.birth_rate * normalized_bump(
        x, p.risk_center, p.birth_width, p.birth_heterogeneity
    )
    S = np.empty((steps + 1, nx), dtype=float)
    I = np.empty_like(S)
    R = np.empty_like(S)
    S[0], I[0], R[0] = initial_state(x, p)
    alpha_fn = alpha_profile(order_kind, p, horizon)
    alphas = np.empty(steps + 1)
    alphas[0] = alpha_fn(0.0)

    for n in range(1, steps + 1):
        alpha = float(alpha_fn(times[n]))
        alphas[n] = alpha
        coefficient = dt**alpha * float(gamma_function(2.0 - alpha))
        history_s = l1_history(S, n, alpha)
        history_i = l1_history(I, n, alpha)
        history_r = l1_history(R, n, alpha)
        prev_s, prev_i = S[n - 1], I[n - 1]
        matrix_s = (
            identity
            - coefficient * operator_s
            + diags(coefficient * (beta * prev_i + p.natural_death), format="csr")
        )
        matrix_i = identity - coefficient * operator_i + coefficient * p.removal * identity
        matrix_r = identity - coefficient * operator_r + coefficient * p.natural_death * identity
        S[n] = spsolve(matrix_s, history_s + coefficient * births)
        I[n] = spsolve(matrix_i, history_i + coefficient * beta * prev_s * prev_i)
        R[n] = spsolve(matrix_r, history_r + coefficient * p.recovery * prev_i)
        if not np.isfinite(S[n]).all() or not np.isfinite(I[n]).all() or not np.isfinite(R[n]).all():
            raise FloatingPointError(f"non-finite state at step {n}")

    mean_i = I.mean(axis=1)
    hotspot_index = np.argmax(I, axis=1)
    hotspot_location = x[hotspot_index]
    hotspot_distance = circular_distance(hotspot_location, p.risk_center)
    peak_time_index = int(np.argmax(mean_i))
    metrics = {
        "infection_burden": float(np.trapezoid(mean_i, times)),
        "peak_mean_infection": float(mean_i[peak_time_index]),
        "peak_time": float(times[peak_time_index]),
        "final_mean_infection": float(mean_i[-1]),
        "peak_hotspot_location": float(hotspot_location[peak_time_index]),
        "peak_hotspot_distance": float(hotspot_distance[peak_time_index]),
        "hotspot_dwell_fraction": float(np.mean(hotspot_distance <= 0.12)),
        "minimum_state": float(min(S.min(), I.min(), R.min())),
        "maximum_state": float(max(S.max(), I.max(), R.max())),
        "operator_mass_defect": float(
            max(
                np.max(np.abs(np.asarray(operator_s.sum(axis=0)).ravel())),
                np.max(np.abs(np.asarray(operator_i.sum(axis=0)).ravel())),
                np.max(np.abs(np.asarray(operator_r.sum(axis=0)).ravel())),
            )
        ),
        "kernel_second_moment": second_moment,
        "matched_local_diffusion_s": local_equivalent_s,
        "matched_local_diffusion_r": local_equivalent_r,
        "positive_with_tolerance": bool(min(S.min(), I.min(), R.min()) >= -1e-10),
    }
    return {
        "x": x,
        "times": times,
        "S": S,
        "I": I,
        "R": R,
        "alphas": alphas,
        "mean_i": mean_i,
        "hotspot_location": hotspot_location,
        "hotspot_distance": hotspot_distance,
        "metrics": metrics,
        "dt": dt,
        "nx": nx,
        "order_kind": order_kind,
        "mobility_kind": mobility_kind,
    }


def independent_integer_ode_check() -> dict[str, float | bool]:
    p = replace(
        EpidemicParameters(),
        beta_heterogeneity=0.0,
        birth_heterogeneity=0.0,
        alpha_mean=0.999,
        alpha_amplitude=0.0,
        initial_infection_amplitude=0.01,
        initial_infection_width=10.0,
    )
    horizon = 0.5
    run = simulate(
        nx=24, dt=0.001, horizon=horizon, order_kind="integer", mobility_kind="mixed", p=p
    )
    initial = np.array([run["S"][0].mean(), run["I"][0].mean(), run["R"][0].mean()])

    def rhs_ode(_time: float, state: np.ndarray) -> np.ndarray:
        s, i, r = state
        return np.array(
            [
                p.birth_rate - p.beta0 * s * i - p.natural_death * s,
                p.beta0 * s * i - p.removal * i,
                p.recovery * i - p.natural_death * r,
            ]
        )

    reference = solve_ivp(rhs_ode, (0.0, horizon), initial, rtol=1e-11, atol=1e-13)
    discrete = np.array([run["S"][-1].mean(), run["I"][-1].mean(), run["R"][-1].mean()])
    error = float(np.max(np.abs(discrete - reference.y[:, -1])))
    return {"max_abs_error": error, "threshold": 5e-4, "pass": bool(error <= 5e-4)}


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(materialized[0]))
        writer.writeheader()
        writer.writerows(materialized)


def factorial_analysis(metric_rows: list[dict[str, object]], grids: list[int]) -> dict[str, object]:
    lookup = {
        (int(row["nx"]), str(row["order_kind"]), str(row["mobility_kind"])): row
        for row in metric_rows
    }
    interactions: list[dict[str, object]] = []
    for nx in grids:
        cm = lookup[(nx, "constant", "mixed")]
        vm = lookup[(nx, "variable", "mixed")]
        cl = lookup[(nx, "constant", "matched_local")]
        vl = lookup[(nx, "variable", "matched_local")]
        burden_interaction = (
            float(vm["infection_burden"])
            - float(cm["infection_burden"])
            - float(vl["infection_burden"])
            + float(cl["infection_burden"])
        )
        dwell_interaction = (
            float(vm["hotspot_dwell_fraction"])
            - float(cm["hotspot_dwell_fraction"])
            - float(vl["hotspot_dwell_fraction"])
            + float(cl["hotspot_dwell_fraction"])
        )
        relative = burden_interaction / max(abs(float(cl["infection_burden"])), 1e-12)
        interactions.append(
            {
                "nx": nx,
                "burden_interaction": burden_interaction,
                "relative_burden_interaction": relative,
                "dwell_interaction": dwell_interaction,
            }
        )
    finest = interactions[-1]
    if len(interactions) >= 2:
        previous = interactions[-2]
        scale = max(abs(float(finest["burden_interaction"])), 1e-12)
        grid_change = abs(float(finest["burden_interaction"]) - float(previous["burden_interaction"])) / scale
        sign_stable = float(finest["burden_interaction"]) * float(previous["burden_interaction"]) >= 0.0
    else:
        grid_change = None
        sign_stable = True
    mechanism = bool(
        abs(float(finest["relative_burden_interaction"])) >= 0.005
        or abs(float(finest["dwell_interaction"])) >= 0.05
    )
    numerical = bool(sign_stable and (grid_change is None or grid_change <= 0.30))
    return {
        "status": "PASS" if mechanism and numerical else "FAIL",
        "mechanism_threshold_pass": mechanism,
        "grid_stability_pass": numerical,
        "interaction_by_grid": interactions,
        "finest_grid": finest,
        "relative_grid_change": grid_change,
        "interaction_sign_stable": sign_stable,
    }


def make_figures(runs: list[dict[str, object]], analysis: dict[str, object], out: Path) -> None:
    figure_dir = out / "figures"
    figure_data = out / "figure_data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_data.mkdir(parents=True, exist_ok=True)
    finest_nx = max(int(run["nx"]) for run in runs)
    selected = [run for run in runs if int(run["nx"]) == finest_nx]
    style = {
        ("constant", "mixed"): ("#3b528b", "-"),
        ("variable", "mixed"): ("#21918c", "--"),
        ("constant", "matched_local"): ("#5ec962", "-"),
        ("variable", "matched_local"): ("#fde725", "--"),
    }
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(6.6, 4.0), constrained_layout=True)
    rows: list[dict[str, object]] = []
    for run in selected:
        key = (str(run["order_kind"]), str(run["mobility_kind"]))
        color, linestyle = style[key]
        label = f"{key[0]} order, {key[1]} mobility"
        ax.plot(run["times"], run["mean_i"], color=color, ls=linestyle, lw=1.7, label=label)
        for t, value in zip(run["times"], run["mean_i"], strict=True):
            rows.append({"time": t, "mean_infection": value, "order": key[0], "mobility": key[1]})
    ax.set_xlabel("Time")
    ax.set_ylabel("Spatial mean infected density")
    ax.set_title("Memory and mobility factorial trajectories")
    ax.legend(frameon=False, fontsize=7)
    write_csv(figure_data / "figure_1_mean_infection.csv", rows)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(figure_dir / f"figure_1_mean_infection.{suffix}", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.0), constrained_layout=True)
    rows = []
    for run in selected:
        key = (str(run["order_kind"]), str(run["mobility_kind"]))
        color, linestyle = style[key]
        ax.plot(run["times"], run["hotspot_distance"], color=color, ls=linestyle, lw=1.5, label=f"{key[0]}, {key[1]}")
        for t, value in zip(run["times"], run["hotspot_distance"], strict=True):
            rows.append({"time": t, "distance_to_risk_center": value, "order": key[0], "mobility": key[1]})
    ax.axhline(0.12, color="black", ls=":", lw=0.9, label="dwell threshold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Circular hotspot distance")
    ax.set_title("Hotspot residence near the high-transmission site")
    ax.legend(frameon=False, fontsize=7)
    write_csv(figure_data / "figure_2_hotspot_distance.csv", rows)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(figure_dir / f"figure_2_hotspot_distance.{suffix}", dpi=300)
    plt.close(fig)

    interaction_rows = list(analysis["interaction_by_grid"])
    write_csv(figure_data / "figure_3_interaction_convergence.csv", interaction_rows)
    fig, ax = plt.subplots(figsize=(5.8, 3.8), constrained_layout=True)
    x = [int(row["nx"]) for row in interaction_rows]
    y = [float(row["relative_burden_interaction"]) for row in interaction_rows]
    ax.plot(x, y, marker="o", color="#31688e", lw=1.7)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Spatial grid points")
    ax.set_ylabel("Relative memory–mobility interaction")
    ax.set_title("Interaction contrast under grid refinement")
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(figure_dir / f"figure_3_interaction_convergence.{suffix}", dpi=300)
    plt.close(fig)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/content/c003_results"))
    parser.add_argument("--zip", dest="zip_path", type=Path, default=Path("/content/C003_colab_results.zip"))
    parser.add_argument("--mode", choices=("smoke", "moderate"), default="moderate")
    parser.add_argument("--source-sha256", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    out = args.output.resolve()
    if out.exists():
        shutil.rmtree(out)
    for subdir in ("raw_results", "processed_results", "logs", "metadata", "integrity"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    p = EpidemicParameters()
    grids = [48] if args.mode == "smoke" else [64, 96, 128]
    dt = 0.05 if args.mode == "smoke" else 0.03
    horizon = 4.0 if args.mode == "smoke" else 12.0
    config = {
        "experiment_id": "C003_memory_mobility_interaction_2026-10-28",
        "mode": args.mode,
        "grids": grids,
        "dt": dt,
        "horizon": horizon,
        "order_factors": ["constant", "variable"],
        "mobility_factors": ["mixed", "matched_local"],
        "parameters": asdict(p),
        "primary_interaction": "(variable-constant)_mixed - (variable-constant)_matched_local",
        "falsifier": {
            "mechanism": "absolute relative burden interaction >= 0.005 OR absolute dwell interaction >= 0.05",
            "numerics": "same interaction sign on two finest grids and relative grid change <= 0.30",
            "positivity": "all states >= -1e-10",
        },
    }
    config_text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    config["config_sha256"] = config_hash
    (out / "metadata" / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    runs: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    finest = max(grids)
    for nx in grids:
        for order_kind in config["order_factors"]:
            for mobility_kind in config["mobility_factors"]:
                run = simulate(
                    nx=nx,
                    dt=dt,
                    horizon=horizon,
                    order_kind=order_kind,
                    mobility_kind=mobility_kind,
                    p=p,
                )
                runs.append(run)
                metric_rows.append(
                    {
                        "nx": nx,
                        "dt": run["dt"],
                        "order_kind": order_kind,
                        "mobility_kind": mobility_kind,
                        **run["metrics"],
                    }
                )
                if nx == finest:
                    rows = []
                    for index, t in enumerate(run["times"]):
                        rows.append(
                            {
                                "time": t,
                                "alpha": run["alphas"][index],
                                "mean_I": run["mean_i"][index],
                                "hotspot_location": run["hotspot_location"][index],
                                "hotspot_distance": run["hotspot_distance"][index],
                            }
                        )
                    write_csv(
                        out / "raw_results" / f"timeseries_{order_kind}_{mobility_kind}_nx{nx}.csv",
                        rows,
                    )
                    profile_rows = []
                    for index, x_value in enumerate(run["x"]):
                        profile_rows.append(
                            {
                                "x": x_value,
                                "S_final": run["S"][-1, index],
                                "I_final": run["I"][-1, index],
                                "R_final": run["R"][-1, index],
                            }
                        )
                    write_csv(
                        out / "raw_results" / f"final_profile_{order_kind}_{mobility_kind}_nx{nx}.csv",
                        profile_rows,
                    )

    write_csv(out / "raw_results" / "metrics_by_condition.csv", metric_rows)
    analysis = factorial_analysis(metric_rows, grids)
    integer_check = independent_integer_ode_check()
    analysis.update(
        {
            "experiment_id": config["experiment_id"],
            "config_sha256": config_hash,
            "all_states_positive": all(bool(row["positive_with_tolerance"]) for row in metric_rows),
            "max_operator_mass_defect": max(float(row["operator_mass_defect"]) for row in metric_rows),
            "independent_integer_ode_check": integer_check,
            "elapsed_seconds": time.time() - started,
        }
    )
    if not analysis["all_states_positive"] or not integer_check["pass"]:
        analysis["status"] = "FAIL"
    (out / "processed_results" / "summary.json").write_text(
        json.dumps(analysis, indent=2), encoding="utf-8"
    )
    make_figures(runs, analysis, out)

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "cpu_count": os.cpu_count(),
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
        "gpu_requested": False,
    }
    (out / "metadata" / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    source_value = globals().get("__file__")
    source_path = Path(source_value).resolve() if source_value else None
    source_hash = args.source_sha256 or (sha256(source_path) if source_path else "UNAVAILABLE")
    (out / "integrity" / "run_integrity.json").write_text(
        json.dumps(
            {
                "source_file": source_path.name if source_path else "run_c003_colab.py",
                "source_sha256": source_hash,
                "config_sha256": config_hash,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "logs" / "execution.log").write_text(
        f"completed=true\nelapsed_seconds={analysis['elapsed_seconds']:.6f}\nstatus={analysis['status']}\n",
        encoding="utf-8",
    )
    manifest = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            manifest.append(
                {"path": path.relative_to(out).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.zip_path.exists():
        args.zip_path.unlink()
    shutil.make_archive(str(args.zip_path.with_suffix("")), "zip", root_dir=out)
    print(json.dumps({"result_zip": str(args.zip_path), "summary": analysis}, indent=2), flush=True)


if False and __name__ == "__main__":
    main()


CURRENT_KERNEL_KIND = "gaussian"


def _kernel_weights(nx: int, dx: float, sigma: float, kind: str) -> tuple[np.ndarray, np.ndarray, float]:
    radius = max(2, min(nx // 2 - 1, int(math.ceil(8.0 * sigma / dx))))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    distances = offsets * dx

    def raw(scale: float, shape: str) -> np.ndarray:
        if shape == "gaussian":
            values = np.exp(-0.5 * (distances / scale) ** 2)
        elif shape == "laplace":
            values = np.exp(-np.abs(distances) / scale)
        else:
            raise ValueError(shape)
        return values / values.sum()

    gaussian = raw(sigma, "gaussian")
    target = float(np.sum(gaussian * distances**2))
    if kind == "gaussian":
        weights = gaussian
    else:
        lo, hi = max(dx * 0.02, 1e-8), max(1.0, 8.0 * sigma)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if float(np.sum(raw(mid, "laplace") * distances**2)) < target:
                lo = mid
            else:
                hi = mid
        weights = raw(0.5 * (lo + hi), "laplace")
    second_moment = float(np.sum(weights * distances**2))
    return offsets, weights, second_moment


def compact_nonlocal_operator(nx: int, dx: float, sigma: float):
    offsets, weights, second_moment = _kernel_weights(nx, dx, sigma, CURRENT_KERNEL_KIND)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row in range(nx):
        for offset, weight in zip(offsets, weights, strict=True):
            rows.append(row)
            cols.append((row + int(offset)) % nx)
            data.append(float(weight))
    kernel = csr_matrix((data, (rows, cols)), shape=(nx, nx))
    return kernel - eye(nx, format="csr"), second_moment


def spectral_diagnostics(nx: int, sigma: float, kind: str, mode: int) -> dict[str, float]:
    offsets, weights, second_moment = _kernel_weights(nx, 1.0 / nx, sigma, kind)
    phase = 2.0 * math.pi * mode * offsets / nx
    eigenvalue = float(np.sum(weights * np.cos(phase)) - 1.0)
    return {"second_moment": second_moment, "eigenvalue": eigenvalue}


def factorial_spectral_analysis(rows: list[dict[str, object]], grids: list[int]) -> dict[str, object]:
    lookup = {(int(r["nx"]), str(r["order_kind"]), str(r["kernel_kind"])): r for r in rows}
    interactions = []
    moment_defects = []
    for nx in grids:
        cg = lookup[(nx, "constant", "gaussian")]
        vg = lookup[(nx, "variable", "gaussian")]
        cl = lookup[(nx, "constant", "laplace")]
        vl = lookup[(nx, "variable", "laplace")]
        burden = float(vg["infection_burden"]) - float(cg["infection_burden"]) - float(vl["infection_burden"]) + float(cl["infection_burden"])
        mode = float(vg["mode6_burden"]) - float(cg["mode6_burden"]) - float(vl["mode6_burden"]) + float(cl["mode6_burden"])
        gap = abs(float(cg["kernel_lambda_mode6"]) - float(cl["kernel_lambda_mode6"]))
        relative = burden / max(abs(float(cl["infection_burden"])), 1e-12)
        interactions.append({"nx": nx, "burden_interaction": burden, "relative_burden_interaction": relative, "mode6_interaction": mode, "spectral_gap_mode6": gap})
        moment_defects.append(abs(float(cg["kernel_second_moment"]) - float(cl["kernel_second_moment"])))
    finest = interactions[-1]
    previous = interactions[-2] if len(interactions) >= 2 else finest
    grid_change = abs(float(finest["burden_interaction"]) - float(previous["burden_interaction"])) / max(abs(float(finest["burden_interaction"])), 1e-12)
    sign_stable = float(finest["burden_interaction"]) * float(previous["burden_interaction"]) >= 0.0
    mechanism = bool(abs(float(finest["relative_burden_interaction"])) >= 0.002 or abs(float(finest["mode6_interaction"])) >= 5e-6)
    numerical = bool(sign_stable and grid_change <= 0.30)
    moment_pass = bool(max(moment_defects) <= 1e-10)
    return {"status": "PASS" if mechanism and numerical and moment_pass else "FAIL", "mechanism_threshold_pass": mechanism, "grid_stability_pass": numerical, "moment_matching_pass": moment_pass, "interaction_by_grid": interactions, "finest_grid": finest, "relative_grid_change": grid_change, "interaction_sign_stable": sign_stable, "max_second_moment_defect": max(moment_defects), "falsifier": "Nonzero stable factorial interaction with matched second moment and nonzero mode-6 spectral gap."}


def spectral_figures(rows: list[dict[str, object]], summary: dict[str, object], out: Path) -> None:
    figure_dir, figure_data = out / "figures", out / "figure_data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure_data.mkdir(parents=True, exist_ok=True)
    write_csv(figure_data / "interaction_convergence.csv", list(summary["interaction_by_grid"]))
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    x = [r["nx"] for r in summary["interaction_by_grid"]]
    y = [r["relative_burden_interaction"] for r in summary["interaction_by_grid"]]
    ax.plot(x, y, marker="o", color="#31688e")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Spatial grid points")
    ax.set_ylabel("Relative kernel-shape interaction")
    ax.set_title("Memory interaction after second-moment matching")
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(figure_dir / f"figure_1_interaction_convergence.{suffix}", dpi=300)
    plt.close(fig)
    spectral_rows = []
    for nx in sorted({int(r["nx"]) for r in rows}):
        for kind in ("gaussian", "laplace"):
            d = spectral_diagnostics(nx, 0.08, kind, 6)
            spectral_rows.append({"nx": nx, "kernel_kind": kind, **d})
    write_csv(figure_data / "spectral_symbols.csv", spectral_rows)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for kind, color in (("gaussian", "#31688e"), ("laplace", "#35b779")):
        subset = [r for r in spectral_rows if r["kernel_kind"] == kind]
        ax.plot([r["nx"] for r in subset], [r["eigenvalue"] for r in subset], marker="o", label=kind, color=color)
    ax.set_xlabel("Spatial grid points")
    ax.set_ylabel("Mode-6 operator eigenvalue")
    ax.set_title("Matched moments, distinct finite-scale spectra")
    ax.legend(frameon=False)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(figure_dir / f"figure_2_spectral_gap.{suffix}", dpi=300)
    plt.close(fig)
    (figure_data / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main_c005() -> None:
    args = parse_args()
    started = time.time()
    out = args.output.resolve()
    if out.exists():
        shutil.rmtree(out)
    for subdir in ("raw_results", "processed_results", "logs", "metadata", "integrity"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    grids = [48] if args.mode == "smoke" else [64, 96, 128]
    config = {"experiment_id": "C005_spectral_memory_kernel_interaction_2026-10-28", "mode": args.mode, "grids": grids, "dt": 0.05 if args.mode == "smoke" else 0.03, "horizon": 8.0 if args.mode == "smoke" else 12.0, "kernels": ["gaussian", "laplace"], "mode_tested": 6, "sigma": 0.08, "beta0": 0.80, "beta_heterogeneity": 2.0, "susceptible_nonlocal_rate": 2.0, "recovered_nonlocal_rate": 2.0, "primary_estimand": "(variable-constant)_gaussian - (variable-constant)_laplace", "thresholds": {"relative_burden": 0.002, "mode6": 5e-6, "grid_change": 0.30, "moment_defect": 1e-10}}
    config_text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(config_text.encode()).hexdigest()
    config["config_sha256"] = config_hash
    (out / "metadata" / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    p = replace(EpidemicParameters(), kernel_sigma=0.08, beta0=0.80, beta_heterogeneity=2.0, susceptible_nonlocal_rate=2.0, recovered_nonlocal_rate=2.0)
    rows = []
    for nx in grids:
        for order_kind in ("constant", "variable"):
            for kernel_kind in config["kernels"]:
                global CURRENT_KERNEL_KIND
                CURRENT_KERNEL_KIND = kernel_kind
                run = simulate(nx=nx, dt=float(config["dt"]), horizon=float(config["horizon"]), order_kind=order_kind, mobility_kind="mixed", p=p)
                mode = 6
                spectrum = np.abs(np.fft.rfft(run["I"], axis=1)[:, mode]) / nx
                mode_burden = float(np.trapezoid(spectrum, run["times"]))
                diag = spectral_diagnostics(nx, p.kernel_sigma, kernel_kind, mode)
                rows.append({"nx": nx, "order_kind": order_kind, "mobility_kind": "mixed", "kernel_kind": kernel_kind, "infection_burden": run["metrics"]["infection_burden"], "peak_mean_infection": run["metrics"]["peak_mean_infection"], "final_mean_infection": run["metrics"]["final_mean_infection"], "mode6_burden": mode_burden, "kernel_second_moment": diag["second_moment"], "kernel_lambda_mode6": diag["eigenvalue"], **run["metrics"]})
                np.savetxt(out / "raw_results" / f"timeseries_{order_kind}_{kernel_kind}_nx{nx}.csv", np.column_stack((run["times"], run["mean_i"])), delimiter=",", header="time,mean_infection", comments="")
    write_csv(out / "raw_results" / "metrics_by_condition.csv", rows)
    analysis = factorial_spectral_analysis(rows, grids)
    CURRENT_KERNEL_KIND = "gaussian"
    analysis.update({"experiment_id": config["experiment_id"], "config_sha256": config_hash, "elapsed_seconds": time.time() - started, "independent_integer_ode_check": independent_integer_ode_check()})
    (out / "processed_results" / "summary.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    spectral_figures(rows, analysis, out)
    environment = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "cpu_count": os.cpu_count(), "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"), "gpu_requested": False}
    (out / "metadata" / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    source_path = Path(globals().get("__file__", "run_c005_colab.py")).resolve()
    (out / "integrity" / "run_integrity.json").write_text(json.dumps({"source_file": source_path.name, "source_sha256": args.source_sha256 or sha256(source_path), "config_sha256": config_hash}, indent=2), encoding="utf-8")
    (out / "logs" / "execution.log").write_text(f"completed=true\nelapsed_seconds={analysis['elapsed_seconds']:.6f}\nstatus={analysis['status']}\n", encoding="utf-8")
    manifest = [{"path": p.relative_to(out).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.zip_path.exists():
        args.zip_path.unlink()
    shutil.make_archive(str(args.zip_path.with_suffix("")), "zip", root_dir=out)
    print(json.dumps({"result_zip": str(args.zip_path), "summary": analysis}, indent=2), flush=True)


if __name__ == "__main__":
    main_c005()
