#!/usr/bin/env python3
"""Graphic-Rich Vector Figure 1 for 10_C003_C005_SIR_Flagship (sn-jnl compact 3-tier layout).

Panel (a): Heterogeneous SIR compartment graph with Type-I Caputo memory alpha(t)
           oscilloscope glyph and compartment-specific spatial coupling.
Panel (b): Real plotted matched-m2 spatial kernel weights (Local stencil, Gaussian,
           Heavy-tail Laplace) and discrete Fourier symbols from 1d_operator_symbols_nx128.csv.
Panel (c): Epidemic burden across the 2x3 factorial design (1d_unified_3op_metrics.csv)
           mapped to the 5 formal properties and multi-regime validation.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
EXP_DIR = PAPER_DIR / "experiments" / "results"
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig1.pdf"

SYM_CSV = EXP_DIR / "1d_operator_symbols_nx128.csv"
MET_CSV = EXP_DIR / "1d_unified_3op_metrics.csv"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
    }
)

# Okabe-Ito / Nature colorblind-safe palette
C_INK = "#0F172A"
C_SLATE = "#475569"
C_BG = "#F8FAFC"
C_BLUE = "#0072B2"
C_BLUE_BG = "#EFF6FB"
C_TEAL = "#009E73"
C_TEAL_BG = "#EEF8F4"
C_ORANGE = "#D55E00"
C_ORANGE_BG = "#FDF2EB"
C_PURPLE = "#9D3B76"
C_PURPLE_BG = "#FAF1F6"
C_GOLD = "#B45309"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.05, r=0.08, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_INK, lw=1.25, ls="-", arrow=True, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        arr = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=4.6,head_width=2.7",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=1.0,
            zorder=zorder + 0.2,
        )
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def kernel_weights_1d(nx: int, sigma: float, kind: str, radius_mult: float = 8.0):
    dx = 1.0 / nx
    radius = max(2, min(nx // 2 - 1, int(math.ceil(radius_mult * sigma / dx))))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    dist = offsets * dx

    def raw(scale: float, shape: str) -> np.ndarray:
        v = np.exp(-0.5 * (dist / scale) ** 2) if shape == "gaussian" else np.exp(-np.abs(dist) / scale)
        return v / v.sum()

    gw = raw(sigma, "gaussian")
    m2_target = float(np.sum(gw * dist ** 2))
    if kind == "gaussian":
        w = gw
    elif kind == "laplace":
        lo, hi = max(dx * 0.02, 1e-8), max(1.0, 8.0 * sigma)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if float(np.sum(raw(mid, "laplace") * dist ** 2)) < m2_target:
                lo = mid
            else:
                hi = mid
        w = raw(0.5 * (lo + hi), "laplace")
    else:
        raise ValueError(f"Unsupported kernel kind: {kind}")
    return dist, w, m2_target, float(np.sum(w * dist ** 4))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not SYM_CSV.exists():
        raise FileNotFoundError(f"Missing symbols CSV: {SYM_CSV}")
    if not MET_CSV.exists():
        raise FileNotFoundError(f"Missing metrics CSV: {MET_CSV}")

    df_sym = pd.read_csv(SYM_CSV)
    df_met = pd.read_csv(MET_CSV)
    for col in ["mode_q", "lambda_local", "lambda_gaussian", "lambda_laplace"]:
        if col not in df_sym.columns or df_sym[col].isna().any():
            raise ValueError(f"Invalid column '{col}' in {SYM_CSV}")
    for col in ["nx", "order_kind", "op_kind", "infection_burden"]:
        if col not in df_met.columns or df_met[col].isna().any():
            raise ValueError(f"Invalid column '{col}' in {MET_CSV}")

    sub_met = df_met[(df_met["nx"] == 128) & (df_met["regime"] == "Regime_A_C003")]
    if len(sub_met) != 6:
        raise ValueError(f"Expected 6 rows at nx=128 Regime_A_C003, found {len(sub_met)}")

    # Compact sn-jnl portrait canvas (width 5.60 in -> ~406 pt -> 0.92x at 373.5 pt linewidth)
    W, H = 5.60, 7.45
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Heterogeneous SIR & Common Type-I Caputo Memory (Top Tier)
    # =========================================================================
    rbox(ax, 0.08, 4.94, 5.44, 2.45, fc=C_BG, ec="#94A3B8", lw=1.0, r=0.10, zorder=1)
    ax.text(2.80, 7.255, "(a) Heterogeneous SIR & Common Caputo Memory",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_INK, zorder=5)

    # Top memory block with embedded alpha_C vs alpha_V(t) curve glyph
    rbox(ax, 0.20, 6.40, 5.20, 0.71, fc="white", ec=C_PURPLE, lw=1.1, r=0.08, zorder=3)
    wx0, wy0, ww, wh = 0.29, 6.47, 1.48, 0.57
    rbox(ax, wx0, wy0, ww, wh, fc=C_PURPLE_BG, ec=C_PURPLE, lw=0.85, r=0.05, zorder=4)
    tt = np.linspace(0, 1, 80)
    ax.plot([wx0 + 0.10, wx0 + ww - 0.10], [wy0 + wh * 0.46, wy0 + wh * 0.46],
            color=C_SLATE, lw=1.15, ls="--", zorder=5)
    ax.plot(wx0 + 0.10 + (ww - 0.20) * tt, wy0 + wh * (0.46 + 0.23 * np.sin(2 * np.pi * tt)),
            color=C_PURPLE, lw=1.6, zorder=6)
    ax.text(wx0 + 0.12, wy0 + wh * 0.85, r"$\alpha_{\mathrm{V}}(t)$",
            fontsize=9.1, color=C_PURPLE, fontweight="bold", va="center", zorder=6)
    ax.text(wx0 + ww - 0.08, wy0 + wh * 0.16, r"$\alpha_{\mathrm{C}}$",
            ha="right", va="center", fontsize=9.1, color=C_SLATE, zorder=6)

    ax.text(3.58, 6.95, r"Type-I Caputo Memory ${}^{C}D_t^{\alpha(t)} u$",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_PURPLE, zorder=5)
    ax.text(3.58, 6.74, r"Constant $\alpha_{\mathrm{C}}$ vs. oscillatory $\alpha_{\mathrm{V}}(t)$",
            ha="center", va="center", fontsize=9.3, color=C_INK, zorder=5)
    ax.text(3.58, 6.53, r"Shared L1 weights $a_k^{(n)}(\alpha_n)$ across $(S,I,R)$",
            ha="center", va="center", fontsize=9.0, color=C_SLATE, zorder=5)

    # S -> I -> R authentic compartment node graph
    nodes_sir = [
        (0.86, 5.91, C_BLUE, C_BLUE_BG, r"$S(\mathbf{x},t)$", r"$A(\mathbf{x})-\mu S$"),
        (2.80, 5.91, C_ORANGE, C_ORANGE_BG, r"$I(\mathbf{x},t)$", r"$D_I\Delta I-\nu I$"),
        (4.74, 5.91, C_TEAL, C_TEAL_BG, r"$R(\mathbf{x},t)$", r"$-\mu R$"),
    ]
    nw, nh = 1.24, 0.54
    for nx_c, ny_c, col, bg, lbl, sub in nodes_sir:
        rbox(ax, nx_c - nw / 2, ny_c - nh / 2, nw, nh, fc=bg, ec=col, lw=1.2, r=0.10, zorder=4)
        ax.text(nx_c, ny_c + 0.12, lbl, ha="center", va="center", fontsize=9.8, fontweight="bold", color=col, zorder=5)
        ax.text(nx_c, ny_c - 0.12, sub, ha="center", va="center", fontsize=9.1, color=C_INK, zorder=5)

    # Horizontal transitions S -> I -> R
    ortho_arrow(ax, [(0.86 + nw / 2, 5.91), (2.80 - nw / 2, 5.91)], color=C_INK, lw=1.3, zorder=5)
    ax.text(1.83, 6.00, r"$\beta(\mathbf{x})SI$", ha="center", va="bottom", fontsize=9.2, color=C_INK, zorder=6)
    ortho_arrow(ax, [(2.80 + nw / 2, 5.91), (4.74 - nw / 2, 5.91)], color=C_INK, lw=1.3, zorder=5)
    ax.text(3.77, 6.00, r"$\gamma I$", ha="center", va="bottom", fontsize=9.2, color=C_INK, zorder=6)

    # Dashed Caputo memory arrows down to S, I, R
    for nx_c in (0.86, 2.80, 4.74):
        ortho_arrow(ax, [(nx_c, 6.40), (nx_c, 5.91 + nh / 2)], color=C_PURPLE, lw=1.15, ls="--", zorder=5)

    # Bottom spatial coupling bar in Panel (a) — expanded height & comfortable line spacing
    rbox(ax, 0.20, 5.01, 5.20, 0.44, fc="white", ec=C_SLATE, lw=1.0, r=0.07, zorder=3)
    ax.text(2.80, 5.32, r"Spatial Coupling on $\mathbb{T}^d$ ($d\in\{1,2\}$)",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=C_INK, zorder=5)
    ax.text(2.80, 5.125, r"$S,R$: matched-$m_2$ $d_{S,R}\mathcal{L}_{\mathrm{op}}$  |  $I$: local $D_I\Delta I$ ($D_I\ll d_{S,R}m_2/2$)",
            ha="center", va="center", fontsize=8.8, color=C_SLATE, zorder=5)
    ortho_arrow(ax, [(0.86, 5.91 - nh / 2), (0.86, 5.45)], color=C_BLUE, lw=1.2, zorder=5)
    ortho_arrow(ax, [(4.74, 5.91 - nh / 2), (4.74, 5.45)], color=C_TEAL, lw=1.2, zorder=5)

    # =========================================================================
    # PANEL (b): Plotted Matched-m2 Spatial Kernels & Spectral Symbols (Mid Tier)
    # =========================================================================
    rbox(ax, 0.08, 2.44, 5.44, 2.42, fc=C_BG, ec="#94A3B8", lw=1.0, r=0.10, zorder=1)
    ax.text(2.80, 4.71, r"(b) Matched-$m_2$ Kernels & $O(\|\boldsymbol{\xi}\|^4)$ Spectral Gap",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_INK, zorder=5)

    # Left Embedded Inset: 3 Spatial Kernels
    ax_k = fig.add_axes([0.148, 0.426, 0.335, 0.162])
    ax_k.set_facecolor("white")
    ax_k.spines["top"].set_visible(False)
    ax_k.spines["right"].set_visible(False)
    ax_k.grid(True, linestyle=":", lw=0.6, alpha=0.45)

    dist_g, w_g, _, _ = kernel_weights_1d(128, 0.08, "gaussian")
    dist_l, w_l, _, _ = kernel_weights_1d(128, 0.08, "laplace")
    mask_k = np.abs(dist_g) <= 0.25
    ax_k.plot([0.0, 0.0], [0.0, 0.072], color=C_BLUE, lw=2.0, ls="-.", zorder=4)
    ax_k.plot([0.0], [0.072], marker="^", ms=5.2, color=C_BLUE, label="Local", zorder=5)
    ax_k.plot(dist_g[mask_k], w_g[mask_k], color=C_TEAL, lw=1.8, label="Gauss.", zorder=5)
    ax_k.plot(dist_l[mask_k], w_l[mask_k], color=C_ORANGE, lw=1.8, ls="--", label="Laplace", zorder=5)
    ax_k.set_xlim(-0.26, 0.26)
    ax_k.set_ylim(-0.002, 0.086)
    ax_k.set_xticks([-0.2, 0.0, 0.2])
    ax_k.set_yticks([0.0, 0.04, 0.08])
    ax_k.tick_params(labelsize=9.0)
    ax_k.set_xlabel(r"Displacement $rh$", fontsize=9.3, labelpad=2)
    ax_k.set_ylabel(r"Kernel $w_r^K$", fontsize=9.3, labelpad=2)
    ax_k.set_title(r"Matched-$m_2$ Kernels", fontsize=9.6, fontweight="bold", pad=4)
    ax_k.legend(loc="upper right", fontsize=8.5, frameon=True, edgecolor="#CBD5E1",
                handlelength=1.2, borderpad=0.22, labelspacing=0.20)

    # Right Embedded Inset: Real Discrete Fourier Symbols
    ax_s = fig.add_axes([0.625, 0.426, 0.335, 0.162])
    ax_s.set_facecolor("white")
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.grid(True, linestyle=":", lw=0.6, alpha=0.45)

    sub_s = df_sym[df_sym["mode_q"] <= 14]
    qq = sub_s["mode_q"].to_numpy()
    ax_s.plot(qq, np.abs(sub_s["lambda_local"].to_numpy()), color=C_BLUE, lw=1.7, ls="-.",
              marker="^", ms=3.5, markevery=2, label=r"$|\widehat{\mathcal{L}}_{\mathrm{loc}}|$")
    ax_s.plot(qq, np.abs(sub_s["lambda_gaussian"].to_numpy()), color=C_TEAL, lw=1.8,
              marker="o", ms=3.3, markevery=2, label=r"$|\widehat{\mathcal{L}}_{G}|$")
    ax_s.plot(qq, np.abs(sub_s["lambda_laplace"].to_numpy()), color=C_ORANGE, lw=1.8, ls="--",
              marker="s", ms=3.2, markevery=2, label=r"$|\widehat{\mathcal{L}}_{L}|$")
    ax_s.set_yscale("log")
    ax_s.set_xlim(0.5, 14.3)
    ax_s.set_ylim(0.12, 850.0)
    ax_s.set_xticks([2, 6, 10, 14])
    ax_s.set_yticks([1e0, 1e1, 1e2])
    ax_s.tick_params(labelsize=9.0)
    ax_s.set_xlabel(r"Fourier mode $q$", fontsize=9.3, labelpad=2)
    ax_s.set_ylabel(r"Damping $|\widehat{\mathcal{L}}(\xi)|$", fontsize=9.3, labelpad=2)
    ax_s.set_title(r"$O(\|\boldsymbol{\xi}\|^4)$ Separation", fontsize=9.6, fontweight="bold", pad=4)
    ax_s.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=True, edgecolor="#CBD5E1",
                handlelength=1.05, handletextpad=0.25, columnspacing=0.45, borderpad=0.22)

    # Bottom summary strip inside Panel (b)
    rbox(ax, 0.20, 2.52, 5.20, 0.28, fc="white", ec=C_TEAL, lw=0.95, r=0.06, zorder=3)
    ax.text(2.80, 2.66, r"Damping order: $|\lambda_{\mathrm{loc}}| > |\lambda_G| > |\lambda_L|$  ($m_4^{\mathrm{loc}} < m_4^G < m_4^L$, matched $m_2$)",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_INK, zorder=5)

    # =========================================================================
    # PANEL (c): 2x3 Burden, Formal Guarantees & Multi-Regime Validation (Bot Tier)
    # =========================================================================
    rbox(ax, 0.08, 0.08, 5.44, 2.26, fc=C_BG, ec="#94A3B8", lw=1.0, r=0.10, zorder=1)
    ax.text(2.80, 2.18, r"(c) $2\times 3$ DiD Burden, Formal Guarantees & Validation",
            ha="center", va="center", fontsize=10.4, fontweight="bold", color=C_INK, zorder=5)

    # Left: Real plotted 2x3 Factorial Burden (N=128)
    ax_b = fig.add_axes([0.145, 0.064, 0.315, 0.180])
    ax_b.set_facecolor("white")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, axis="y", linestyle=":", lw=0.6, alpha=0.45)

    ops = ["local", "gaussian", "laplace"]
    op_lbls = ["Local", "Gauss.", "Lap."]
    val_c = [float(sub_met[(sub_met["order_kind"] == "constant") & (sub_met["op_kind"] == o)]["infection_burden"].iloc[0]) for o in ops]
    val_v = [float(sub_met[(sub_met["order_kind"] == "variable") & (sub_met["op_kind"] == o)]["infection_burden"].iloc[0]) for o in ops]
    xx = np.arange(3)
    bw = 0.35
    ax_b.bar(xx - bw / 2, val_c, width=bw, color=C_BLUE, edgecolor="white", lw=0.6, label=r"$\alpha_{\mathrm{C}}$")
    ax_b.bar(xx + bw / 2, val_v, width=bw, color=C_TEAL, edgecolor="white", lw=0.6, label=r"$\alpha_{\mathrm{V}}(t)$")
    ax_b.set_xticks(xx)
    ax_b.set_xticklabels(op_lbls, fontsize=9.0)
    ax_b.set_ylim(0.175, 0.214)
    ax_b.set_yticks([0.18, 0.19, 0.20, 0.21])
    ax_b.tick_params(labelsize=8.9)
    ax_b.set_ylabel(r"Burden $\mathcal{B}$", fontsize=9.3, labelpad=2)
    ax_b.set_title(r"$2\times 3$ Burden ($N=128$)", fontsize=9.5, fontweight="bold", pad=4)
    ax_b.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True, edgecolor="#CBD5E1",
                handlelength=1.0, columnspacing=0.55, borderpad=0.20)

    # Right Top Card: 5 Formal Guarantees
    rbox(ax, 2.86, 1.15, 2.54, 0.88, fc="white", ec=C_TEAL, lw=1.1, r=0.08, zorder=3)
    ax.text(4.13, 1.89, "5 Formal Guarantees", ha="center", va="center", fontsize=9.7, fontweight="bold", color=C_TEAL, zorder=5)
    ax.text(4.13, 1.67, r"P1: $M$-matrix positivity & mass", ha="center", va="center", fontsize=9.0, color=C_INK, zorder=5)
    ax.text(4.13, 1.46, r"T2: Matched-$m_2$, $O(\|\boldsymbol{\xi}\|^4)$ gap", ha="center", va="center", fontsize=9.0, color=C_INK, zorder=5)
    ax.text(4.13, 1.25, r"T3–P5: $L^2$ stability & DiD sign", ha="center", va="center", fontsize=9.0, color=C_INK, zorder=5)

    # Right Bottom Card: Multi-Regime Validation
    rbox(ax, 2.86, 0.18, 2.54, 0.88, fc="white", ec=C_GOLD, lw=1.1, r=0.08, zorder=3)
    ax.text(4.13, 0.92, "Multi-Regime Validation", ha="center", va="center", fontsize=9.7, fontweight="bold", color=C_GOLD, zorder=5)
    ax.text(4.13, 0.70, r"1D bench.: $(-0.767\%, +0.255\%)$", ha="center", va="center", fontsize=8.9, color=C_INK, zorder=5)
    ax.text(4.13, 0.49, r"1D sweeps ($3.76\%$) & 2D ($+4.61\%$)", ha="center", va="center", fontsize=8.9, color=C_INK, zorder=5)
    ax.text(4.13, 0.28, r"Aniso. 2D ($+0.644\%$, $N\leq 96$)", ha="center", va="center", fontsize=8.9, color=C_INK, zorder=5)

    # Clean orthogonal fan-out arrows from burden chart to both right cards
    ax.plot([2.60, 2.72], [1.10, 1.10], color=C_INK, lw=1.2, zorder=5)
    ax.plot([2.72, 2.72], [0.62, 1.58], color=C_INK, lw=1.2, zorder=5)
    ortho_arrow(ax, [(2.72, 1.58), (2.86, 1.58)], color=C_TEAL, lw=1.25, zorder=5)
    ortho_arrow(ax, [(2.72, 0.62), (2.86, 0.62)], color=C_GOLD, lw=1.25, zorder=5)

    # Export vector PDF, editable SVG, 300 DPI PNG, provenance.json, and overleaf PDF
    pdf_p = HERE / "fig1.pdf"
    svg_p = HERE / "fig1.svg"
    png_p = HERE / "fig1.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    OVERLEAF_PDF.write_bytes(pdf_p.read_bytes())

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_STIX_Vector_Script",
        "style_version": "V4_SnJnl_Portrait_Legible",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "source_script": "script.py",
        "source_csvs": [
            {"path": str(SYM_CSV.relative_to(PAPER_DIR)), "sha256": sha256_file(SYM_CSV)},
            {"path": str(MET_CSV.relative_to(PAPER_DIR)), "sha256": sha256_file(MET_CSV)},
        ],
        "outputs": {
            "pdf": {"file": pdf_p.name, "sha256": sha256_file(pdf_p)},
            "svg": {"file": svg_p.name, "sha256": sha256_file(svg_p)},
            "png": {"file": png_p.name, "sha256": sha256_file(png_p)},
        },
    }
    (HERE / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 10_C003_C005 fig1 cleanly.")


if __name__ == "__main__":
    main()
