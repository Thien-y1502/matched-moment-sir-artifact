#!/usr/bin/env python3
"""Generate all 9 publication-grade 100%-vector figures (fig1.pdf .. fig9.pdf)
at native 1.0x Springer Nature sn-jnl textwidth (~5.35 in) with STIX Type-42 fonts
and zero embedded raster images (imgs=0).

All inputs are read fail-closed from ../results/ (zero silent fallbacks).
Outputs are written to figures_studio/fig*.pdf (plus 220-DPI PNG QA previews)
and synchronized directly into ../overleaf_submit/fig*.pdf.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parent
RESULTS = ROOT / "results"
PDE_RES = RESULTS / "pde_verified"
OVERLEAF = ROOT / "overleaf_submit"
QA_DIR = STUDIO / "qa_pngs"

# Colorblind-safe Okabe-Ito publication palette
OI = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#1A1F2C",
    "slate": "#526075",
    "light_bg": "#F6F8FB",
    "grid": "#CBD5E1",
}


def apply_snjnl_style(base: float = 9.5) -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": base,
            "axes.titlesize": base + 0.3,
            "axes.titleweight": "bold",
            "axes.labelsize": base,
            "xtick.labelsize": base - 1.0,
            "ytick.labelsize": base - 1.0,
            "legend.fontsize": base - 1.5,
            "axes.linewidth": 0.85,
            "axes.edgecolor": OI["black"],
            "axes.labelcolor": OI["black"],
            "xtick.color": OI["black"],
            "ytick.color": OI["black"],
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def style_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(OI["black"])
    ax.spines["bottom"].set_color(OI["black"])
    if grid_axis in ("both", "x", "y"):
        ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.65, color="#94A3B8", alpha=0.55)
    ax.set_axisbelow(True)


def require_csv(path: Path, required_cols: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty CSV: {path}")
    if required_cols:
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column '{col}' in {path}")
            if df[col].isna().any():
                raise ValueError(f"NaN detected in column '{col}' of {path}")
    return df


def save_and_verify_vector(fig: plt.Figure, name: str) -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = STUDIO / f"{name}.pdf"
    fig.savefig(pdf_out, format="pdf")
    plt.close(fig)

    doc = pymupdf.open(pdf_out)
    page = doc[0]
    n_imgs = len(page.get_images())
    w_in = page.rect.width / 72.0
    h_in = page.rect.height / 72.0
    if n_imgs != 0:
        raise RuntimeError(f"Vector gate FAILED for {name}.pdf: found {n_imgs} raster images!")
    pix = page.get_pixmap(dpi=200)
    pix.save(QA_DIR / f"{name}.png")
    doc.close()

    if OVERLEAF.exists():
        shutil.copy2(pdf_out, OVERLEAF / f"{name}.pdf")
    print(f"  [OK] {name}.pdf: {w_in:.3f} x {h_in:.3f} in | imgs=0 (100% vector)")


def kernel_weights_1d(nx: int, sigma: float, kind: str, radius_mult: float = 8.0):
    dx = 1.0 / nx
    radius = max(2, min(nx // 2 - 1, int(math.ceil(radius_mult * sigma / dx))))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    dist = offsets * dx

    def raw(scale: float, shape: str) -> np.ndarray:
        v = np.exp(-0.5 * (dist / scale) ** 2) if shape == "gaussian" else np.exp(-np.abs(dist) / scale)
        return v / v.sum()

    gw = raw(sigma, "gaussian")
    m2_target = float(np.sum(gw * dist**2))
    if kind == "gaussian":
        w = gw
        scale_used = sigma
    else:
        lo, hi = max(dx * 0.02, 1e-8), max(1.0, 8.0 * sigma)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if float(np.sum(raw(mid, "laplace") * dist**2)) < m2_target:
                lo = mid
            else:
                hi = mid
        scale_used = 0.5 * (lo + hi)
        w = raw(scale_used, "laplace")
    m2 = float(np.sum(w * dist**2))
    m4 = float(np.sum(w * dist**4))
    return dist, w, m2, m4, scale_used


# ---------------------------------------------------------------------------
# FIG 1: Graphic-Rich Domain-Glyph Architecture (100% Vector, Orthogonal --|)
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    apply_snjnl_style(base=9.5)
    fig = plt.figure(figsize=(5.15, 6.25))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 12.1)
    ax.axis("off")

    def card(x, y, w, h, edge, face, lw=1.0, r=0.18, z=1):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
            edgecolor=edge, facecolor=face, linewidth=lw, zorder=z,
        )
        ax.add_patch(p)
        return p

    def ortho_arrow(pts, color=OI["black"], lw=1.1, ls="-"):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=5)
        arr = FancyArrowPatch(
            pts[-2], pts[-1], arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=color, lw=lw, linestyle=ls, mutation_scale=1.0, zorder=6,
        )
        ax.add_patch(arr)

    # ---- ROW 1: (a) Torus & Hybrid SIR (left) | (b) Variable-Order Caputo Memory (right) ----
    card(0.15, 8.15, 4.70, 3.75, "#CBD5E1", "#FAFBFD", lw=0.9, r=0.16, z=0)
    ax.text(0.32, 11.62, "(a) Periodic Torus & Hybrid SIR", fontsize=9.8, fontweight="bold", color=OI["black"], va="center")

    # Domain glyph: 2D Periodic Torus wireframe + localized hotspot
    tor_ax = fig.add_axes([0.032, 0.785, 0.175, 0.140])
    tor_ax.set_xlim(-1.45, 1.45)
    tor_ax.set_ylim(-0.95, 0.95)
    tor_ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 120)
    for r_maj, r_min, col, lw in [(1.25, 0.74, OI["slate"], 1.1), (0.52, 0.24, OI["slate"], 0.9)]:
        tor_ax.plot(r_maj * np.cos(th), r_min * np.sin(th), color=col, lw=lw)
    # Meridians on torus glyph
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        x0, y0 = 0.52 * np.cos(ang), 0.24 * np.sin(ang)
        x1, y1 = 1.25 * np.cos(ang), 0.74 * np.sin(ang)
        tor_ax.plot([x0, x1], [y0, y1], color="#94A3B8", lw=0.6, alpha=0.8)
    # Localized transmission hotspot + initial seed markers
    tor_ax.add_patch(Circle((0.72, 0.34), 0.22, facecolor=OI["vermilion"], edgecolor="none", alpha=0.28))
    tor_ax.add_patch(Circle((0.72, 0.34), 0.10, facecolor=OI["vermilion"], edgecolor="white", lw=0.7))
    tor_ax.add_patch(Circle((-0.78, -0.22), 0.09, facecolor=OI["blue"], edgecolor="white", lw=0.7))
    tor_ax.text(0.0, -0.88, r"$\mathbb{T}^d$ ($d\!\in\!\{1,2\}$)", ha="center", va="center", fontsize=8.0, color=OI["black"])

    # SIR compartmental flow nodes right of torus
    ax.text(3.38, 11.10, r"Hotspot $\beta(\mathbf{x})$ & seed $I^0$", ha="center", va="center", fontsize=8.0, color=OI["slate"])
    card(2.05, 9.72, 0.78, 0.85, OI["blue"], "#EBF5FB", lw=1.0, r=0.10, z=2)
    ax.text(2.44, 10.28, r"$S$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=OI["blue"], zorder=3)
    ax.text(2.44, 9.94, r"$d_S\mathcal{L}_{\mathrm{op}}$", ha="center", va="center", fontsize=7.6, color=OI["black"], zorder=3)

    card(3.05, 9.72, 0.78, 0.85, OI["vermilion"], "#FDF0EA", lw=1.0, r=0.10, z=2)
    ax.text(3.44, 10.28, r"$I$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=OI["vermilion"], zorder=3)
    ax.text(3.44, 9.94, r"$D_I\Delta$", ha="center", va="center", fontsize=7.6, color=OI["black"], zorder=3)

    card(4.02, 9.72, 0.72, 0.85, OI["green"], "#E8F8F2", lw=1.0, r=0.10, z=2)
    ax.text(4.38, 10.28, r"$R$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=OI["green"], zorder=3)
    ax.text(4.38, 9.94, r"$d_R\mathcal{L}_{\mathrm{op}}$", ha="center", va="center", fontsize=7.6, color=OI["black"], zorder=3)

    ortho_arrow([(2.83, 10.15), (3.05, 10.15)], color=OI["black"], lw=0.95)
    ortho_arrow([(3.83, 10.15), (4.02, 10.15)], color=OI["black"], lw=0.95)
    ax.text(2.94, 10.72, r"$\beta SI$", ha="center", va="center", fontsize=7.5, color=OI["black"])
    ax.text(3.92, 10.72, r"$\gamma I$", ha="center", va="center", fontsize=7.5, color=OI["black"])

    card(0.32, 8.32, 4.36, 1.05, OI["slate"], "white", lw=0.8, r=0.10, z=2)
    ax.text(2.50, 9.04, r"Shared current-order ${}^{\mathrm{C}}D_t^{\alpha(t)}(S,I,R)$", ha="center", va="center", fontsize=8.1, fontweight="bold", color=OI["black"], zorder=3)
    ax.text(2.50, 8.60, "Semi-implicit L1 + FFT–PCG: M-matrix positivity", ha="center", va="center", fontsize=7.2, color=OI["slate"], zorder=3)

    # Panel (b): Variable-Order Caputo Memory Glyph
    card(5.15, 8.15, 4.70, 3.75, "#CBD5E1", "#FAFBFD", lw=0.9, r=0.16, z=0)
    ax.text(5.32, 11.62, "(b) Variable-Order Caputo Memory", fontsize=9.8, fontweight="bold", color=OI["black"], va="center")

    # Mini-plot 1: alpha_V(t) vs alpha_C (lifted inside card with bottom clearance)
    a1_ax = fig.add_axes([0.568, 0.822, 0.386, 0.104])
    style_ax(a1_ax, grid_axis="y")
    tt = np.linspace(0, 12, 100)
    a1_ax.plot(tt, np.full_like(tt, 0.78), color=OI["slate"], ls="--", lw=1.3, label=r"Const. $\alpha_{\mathrm{C}}$")
    a1_ax.plot(tt, 0.78 + 0.16 * np.sin(2 * np.pi * tt / 12.0), color=OI["purple"], lw=1.9, label=r"Var. $\alpha_{\mathrm{V}}(t)$")
    a1_ax.set_xlim(0, 12)
    a1_ax.set_ylim(0.54, 1.04)
    a1_ax.set_xticks([0, 6, 12])
    a1_ax.set_yticks([0.6, 0.8, 1.0])
    a1_ax.tick_params(labelsize=7.3, pad=1.2)
    a1_ax.set_ylabel(r"$\alpha(t)$", fontsize=7.8, labelpad=1)
    a1_ax.legend(loc="upper right", frameon=False, fontsize=7.0, ncol=2, handlelength=1.1, columnspacing=0.5)

    # Mini-plot 2: L1 power-law memory kernel weights a_k^{(n)} (cleanly above card bottom border)
    a2_ax = fig.add_axes([0.568, 0.722, 0.386, 0.078])
    style_ax(a2_ax, grid_axis="y")
    kk = np.arange(0, 18)
    w_lo = (kk + 1) ** (1 - 0.62) - kk ** (1 - 0.62)
    w_hi = (kk + 1) ** (1 - 0.94) - kk ** (1 - 0.94)
    a2_ax.plot(kk, w_lo, color=OI["vermilion"], lw=1.6, label=r"Low $\alpha$ (heavy tail)")
    a2_ax.plot(kk, w_hi, color=OI["blue"], ls="-.", lw=1.5, label=r"High $\alpha$ (fast fade)")
    a2_ax.set_xlim(0, 17)
    a2_ax.set_ylim(0, 1.08)
    a2_ax.set_xticks([0, 8, 16])
    a2_ax.set_yticks([0.0, 0.5, 1.0])
    a2_ax.tick_params(labelsize=7.3, pad=1.2)
    a2_ax.set_xlabel(r"History lag $k$", fontsize=7.5, labelpad=1)
    a2_ax.set_ylabel(r"$a_k^{(n)}$", fontsize=7.8, labelpad=1)
    a2_ax.legend(loc="upper right", frameon=False, fontsize=6.9, handlelength=1.1)

    # Orthogonal connectors from Row 1 to Row 2
    ortho_arrow([(2.50, 8.15), (2.50, 7.72)], color=OI["black"], lw=1.1)
    ortho_arrow([(7.50, 8.15), (7.50, 7.72)], color=OI["black"], lw=1.1)

    # ---- ROW 2: (c) Matched-m2 Spatial Operator Hierarchy (Domain-Glyph Kernel Shapes!) ----
    card(0.15, 4.18, 9.70, 3.54, "#CBD5E1", "#FAFBFD", lw=0.9, r=0.16, z=0)
    ax.text(0.32, 7.45, r"(c) Second-Moment-Matched Operator Chain ($m_2^{\mathrm{loc}} = m_2^G = m_2^L$, $m_4^{\mathrm{loc}} < m_4^G < m_4^L$)",
            fontsize=9.5, fontweight="bold", color=OI["black"], va="center")

    dist_g, w_g, _, _, _ = kernel_weights_1d(128, 0.08, "gaussian")
    dist_l, w_l, _, _, _ = kernel_weights_1d(128, 0.08, "laplace")
    m_k = np.abs(dist_g) <= 0.28

    specs_c = [
        (0.32, "1. Local Stencil ($\\mathcal{L}_{\\mathrm{loc}}$)", OI["blue"], "#EBF5FB",
         r"$m_4^{\mathrm{loc}} = m_2 h^2$", r"Strongest high-$k$ damping", "local"),
        (3.55, "2. Gaussian ($\\mathcal{L}_G$)", OI["green"], "#E8F8F2",
         r"$m_4^G \approx 3m_2^2$ (1D)", r"Intermediate saturation $-d$", "gaussian"),
        (6.78, "3. Laplace ($\\mathcal{L}_L$)", OI["vermilion"], "#FDF0EA",
         r"$m_4^L \approx 6m_2^2$ (1D)", r"Cusp + heavy tail, weakest $|\lambda|$", "laplace"),
    ]
    for x0, title_s, col, bg, line1, line2, kind in specs_c:
        card(x0, 4.38, 2.84, 2.78, col, bg, lw=1.0, r=0.12, z=2)
        ax.text(x0 + 1.42, 6.95, title_s, ha="center", va="center", fontsize=8.5, fontweight="bold", color=col, zorder=3)
        ax.text(x0 + 1.42, 4.86, line1, ha="center", va="center", fontsize=7.8, color=OI["black"], zorder=3)
        ax.text(x0 + 1.42, 4.54, line2, ha="center", va="center", fontsize=6.8, color=OI["slate"], zorder=3)

        # Embedded real kernel shape plot lifted cleanly above m4 equation
        kax = fig.add_axes([(x0 + 0.24) / 10.0, 5.38 / 12.1, 2.36 / 10.0, 1.32 / 12.1])
        kax.set_facecolor("white")
        for sp in ("top", "right"):
            kax.spines[sp].set_visible(False)
        kax.spines["left"].set_linewidth(0.6)
        kax.spines["bottom"].set_linewidth(0.6)
        if kind == "local":
            kax.vlines([-0.035, 0.0, 0.035], [0, 0, 0], [0.055, 0.078, 0.055], color=col, lw=2.0)
            kax.scatter([-0.035, 0.0, 0.035], [0.055, 0.078, 0.055], color=col, s=16, zorder=4)
        elif kind == "gaussian":
            kax.fill_between(dist_g[m_k], 0.0, w_g[m_k], color=col, alpha=0.22)
            kax.plot(dist_g[m_k], w_g[m_k], color=col, lw=1.8)
        else:
            kax.fill_between(dist_l[m_k], 0.0, w_l[m_k], color=col, alpha=0.22)
            kax.plot(dist_l[m_k], w_l[m_k], color=col, lw=1.8)
        kax.set_xlim(-0.28, 0.28)
        kax.set_ylim(0.0, 0.088)
        kax.set_xticks([-0.2, 0.0, 0.2])
        kax.set_yticks([])
        kax.tick_params(labelsize=6.6, length=2, pad=1)

    ortho_arrow([(3.16, 5.82), (3.55, 5.82)], color=OI["black"], lw=1.05)
    ortho_arrow([(6.39, 5.82), (6.78, 5.82)], color=OI["black"], lw=1.05)
    ax.text(3.355, 6.24, r"$O(\xi^4)$", ha="center", va="center", fontsize=6.7, fontweight="bold", color=OI["black"])
    ax.text(6.585, 6.24, r"$O(\xi^4)$", ha="center", va="center", fontsize=6.7, fontweight="bold", color=OI["black"])

    # Orthogonal connector from Row 2 to Row 3
    ortho_arrow([(5.00, 4.18), (5.00, 3.74)], color=OI["black"], lw=1.1)

    # ---- ROW 3: (d) Theory -> PDE Stress Audit -> Real Italy 10-Region Validation ----
    card(0.15, 0.18, 9.70, 3.56, "#CBD5E1", "#FAFBFD", lw=0.9, r=0.16, z=0)
    ax.text(0.32, 3.46, "(d) Theory, Multi-Regime PDE Verification, and Real Multi-Region Validation",
            fontsize=9.5, fontweight="bold", color=OI["black"], va="center")

    # Subcard 1: 5 Formal Guarantees
    card(0.32, 0.38, 2.86, 2.82, OI["green"], "#F1FAF6", lw=0.95, r=0.12, z=2)
    ax.text(1.75, 2.94, "1. Five Formal Guarantees", ha="center", va="center", fontsize=7.9, fontweight="bold", color=OI["green"], zorder=3)
    ax.text(0.48, 2.48, r"$\bullet$ M-matrix positivity ($S,I,R\geq 0$)", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(0.48, 2.04, r"$\bullet$ Exact $O(\|\xi\|^4)$ spectral gap", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(0.48, 1.60, r"$\bullet$ $L^\infty$ ceiling & $L^2$ stability", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(0.48, 1.16, r"$\bullet$ L1 consistency & mass balance", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(0.48, 0.72, r"$\bullet$ Modal DiD sign-reversal law", fontsize=7.7, color=OI["black"], va="center", zorder=3)

    # Subcard 2: 1D/2D PDE & Convergence Audit
    card(3.55, 0.38, 2.86, 2.82, OI["blue"], "#F0F7FC", lw=0.95, r=0.12, z=2)
    ax.text(4.98, 2.94, "2. 1D/2D PDE & Stress", ha="center", va="center", fontsize=7.9, fontweight="bold", color=OI["blue"], zorder=3)
    ax.text(3.71, 2.48, r"$\bullet$ 1D phase sweeps: up to $3.76\%$", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(3.71, 2.04, r"$\bullet$ 2D $64^2$ torus: $+4.61\%$ DiD", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(3.71, 1.60, r"$\bullet$ Anisotropic $96^2$: $+0.649\%$", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(3.71, 1.16, r"$\bullet$ L1 $\Delta t$ & $O(h^2)$ refinement", fontsize=7.7, color=OI["black"], va="center", zorder=3)
    ax.text(3.71, 0.72, r"$\bullet$ $T=60$ mass err $< 3.8\times 10^{-14}$", fontsize=7.7, color=OI["black"], va="center", zorder=3)

    # Subcard 3: Real Italy 10-Region Validation with Embedded Geographic Map Glyph!
    card(6.78, 0.38, 2.86, 2.82, OI["vermilion"], "#FEF4EE", lw=1.0, r=0.12, z=2)
    ax.text(8.21, 2.94, "3. Italy 10-Region Wave", ha="center", va="center", fontsize=7.9, fontweight="bold", color=OI["vermilion"], zorder=3)

    meta = require_csv(RESULTS / "real_epidemic_regions_metadata.csv", ["region", "lat", "lon"])
    map_ax = fig.add_axes([0.695, 0.118, 0.252, 0.112])
    map_ax.set_facecolor("white")
    for sp in ("top", "right", "left", "bottom"):
        map_ax.spines[sp].set_color("#CBD5E1")
        map_ax.spines[sp].set_linewidth(0.6)
    lons = meta["lon"].to_numpy()
    lats = meta["lat"].to_numpy()
    # Draw long-range Laplace links from Lombardia (idx 0)
    for j in range(1, len(lons)):
        map_ax.plot([lons[0], lons[j]], [lats[0], lats[j]], color=OI["vermilion"], alpha=0.35, lw=0.9)
    map_ax.scatter(lons, lats, s=20, color=OI["blue"], edgecolor="white", lw=0.5, zorder=5)
    map_ax.scatter([lons[0]], [lats[0]], s=34, color=OI["vermilion"], edgecolor="white", lw=0.6, zorder=6)
    map_ax.set_xlim(6.8, 17.8)
    map_ax.set_ylim(40.1, 46.2)
    map_ax.set_xticks([])
    map_ax.set_yticks([])
    map_ax.text(17.4, 45.6, "10 regions\n46.3M pop.", ha="right", va="top", fontsize=6.8, color=OI["slate"])

    ax.text(8.21, 1.04, r"Held-out RMSE: $-28.3\%$ ($10/10$)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=OI["black"], zorder=3)
    ax.text(8.21, 0.66, r"Tail slope err: $-56.1\%$ ($p=0.002$)", ha="center", va="center", fontsize=7.5, color=OI["slate"], zorder=3)

    ortho_arrow([(3.18, 1.79), (3.55, 1.79)], color=OI["black"], lw=1.05)
    ortho_arrow([(6.41, 1.79), (6.78, 1.79)], color=OI["black"], lw=1.05)

    save_and_verify_vector(fig, "fig1")


# ---------------------------------------------------------------------------
# FIG 2: Matched-m2 Weights & Discrete Fourier Symbols (100% Vector)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    apply_snjnl_style(base=9.8)
    df = require_csv(
        PDE_RES / "fig2_plot_data.csv",
        ["mode_q", "lambda_local", "lambda_gaussian", "lambda_laplace", "gap_gauss_minus_laplace"],
    )
    d_s = 2.0
    nx = 128
    sigma = 0.08
    dist_g, w_g, m2_g, m4_g, _ = kernel_weights_1d(nx, sigma, "gaussian")
    dist_l, w_l, m2_l, m4_l, b_n = kernel_weights_1d(nx, sigma, "laplace")
    m4_loc = m2_g * (1.0 / nx) ** 2

    fig = plt.figure(figsize=(5.15, 5.10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])
    fig.subplots_adjust(left=0.145, right=0.97, top=0.80, bottom=0.105)

    def sci_tex(v: float) -> str:
        exp = int(math.floor(math.log10(abs(v))))
        man = v / (10.0**exp)
        return rf"{man:.2f}\times 10^{{{exp}}}"

    style_ax(ax1)
    mask = np.abs(dist_g) <= 0.305
    ax1.axvline(0.0, color=OI["blue"], ls="-.", lw=1.7)
    h_loc, = ax1.plot([0.0], [0.0], color=OI["blue"], ls="-.", lw=1.8, marker="^", ms=4.2,
                      label=rf"Local ($m_4={sci_tex(m4_loc)}$)")
    h_g, = ax1.plot(dist_g[mask], w_g[mask], color=OI["green"], lw=1.9, marker="o", ms=3.4, markevery=5,
                    label=rf"Gaussian ($\sigma=0.08$, $m_4={sci_tex(m4_g)}$)")
    h_l, = ax1.plot(dist_l[mask], w_l[mask], color=OI["vermilion"], lw=1.9, ls="--", marker="s", ms=3.2, markevery=5,
                    label=rf"Laplace ($b_N={b_n:.4f}$, $m_4={sci_tex(m4_l)}$)")
    ax1.set_xlim(-0.31, 0.31)
    ax1.set_ylim(-0.002, 0.084)
    ax1.set_xlabel(r"Displacement $rh$")
    ax1.set_ylabel(r"Kernel weight $w_r^K$")
    ax1.set_title(r"(a) Matched-$m_2$ Weights", pad=6)

    style_ax(ax2)
    q = df["mode_q"].to_numpy()
    lam_loc = d_s * df["lambda_local"].to_numpy()
    lam_g = d_s * df["lambda_gaussian"].to_numpy()
    lam_l = d_s * df["lambda_laplace"].to_numpy()
    m24 = q <= 24
    ax2.plot(q[m24], lam_loc[m24], color=OI["blue"], lw=1.8, ls="-.", marker="^", ms=3.8, markevery=2)
    ax2.plot(q[m24], lam_g[m24], color=OI["green"], lw=1.8, marker="o", ms=3.5, markevery=2)
    ax2.plot(q[m24], lam_l[m24], color=OI["vermilion"], lw=1.8, ls="--", marker="s", ms=3.3, markevery=2)
    ax2.axvline(6, color=OI["black"], ls=":", lw=1.0, alpha=0.75)
    ax2.set_xlim(-0.5, 25.0)
    ax2.set_ylim(-20.2, 1.3)
    ax2.set_xlabel(r"Fourier mode $q$")
    ax2.set_ylabel(r"Symbol $d_S\lambda_{\mathrm{op}}(q)$")
    ax2.set_title(r"(b) Full Symbols ($q \leq 24$)", pad=6)

    style_ax(ax3)
    m8 = q <= 8
    ax3.plot(q[m8], lam_loc[m8], color=OI["blue"], lw=1.9, ls="-.", marker="^", ms=4.5)
    ax3.plot(q[m8], lam_g[m8], color=OI["green"], lw=1.9, marker="o", ms=4.2)
    ax3.plot(q[m8], lam_l[m8], color=OI["vermilion"], lw=1.9, ls="--", marker="s", ms=4.0)
    ax3.axvline(6, color=OI["black"], ls=":", lw=1.0, alpha=0.75)
    ax3.set_xlim(-0.3, 8.4)
    ax3.set_ylim(-16.5, 0.9)
    ax3.set_xlabel(r"Fourier wavenumber index $q$")
    ax3.set_ylabel(r"Symbol $d_S\lambda_{\mathrm{op}}(q)$")
    ax3.set_title(r"(c) Low-to-Mid Wavenumber Zoom ($q \leq 8$)", pad=6)

    gap6 = d_s * float(df.loc[df["mode_q"] == 6, "gap_gauss_minus_laplace"].iloc[0])
    y_g6 = float(lam_g[df["mode_q"] == 6][0])
    ax3.annotate(
        rf"$\Delta\lambda(6) = {abs(gap6):.3f}$",
        xy=(6.0, y_g6),
        xytext=(7.22, -10.2),
        ha="center",
        va="center",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor=OI["black"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=OI["black"], lw=0.95, shrinkA=2, shrinkB=2.5),
    )

    fig.legend(
        handles=[h_loc, h_g, h_l],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=1,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.8,
        handlelength=2.2,
    )
    save_and_verify_vector(fig, "fig2")


# ---------------------------------------------------------------------------
# FIG 3: 1D Regime B Trajectories & Sign-Reversing DiD (100% Vector)
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    apply_snjnl_style(base=9.8)
    df = require_csv(
        PDE_RES / "fig3_plot_data.csv",
        [
            "time", "mean_I_const_local", "mean_I_const_gauss", "mean_I_const_lap",
            "mean_I_var_local", "mean_I_var_gauss", "mean_I_var_lap",
            "did_local_minus_gauss", "did_gauss_minus_laplace",
        ],
    )
    t = df["time"].to_numpy()
    fig = plt.figure(figsize=(5.15, 6.35))
    gs = GridSpec(2, 1, figure=fig, hspace=0.92)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.145, right=0.855, top=0.835, bottom=0.082)

    style_ax(ax1)
    ax1.plot(t, df["mean_I_const_local"], color=OI["blue"], lw=1.9, label="Const. Local")
    ax1.plot(t, df["mean_I_const_gauss"], color=OI["green"], lw=1.9, label="Const. Gauss.")
    ax1.plot(t, df["mean_I_const_lap"], color=OI["vermilion"], lw=1.9, label="Const. Lap.")
    ax1.plot(t, df["mean_I_var_local"], color=OI["blue"], lw=1.9, ls="--", label="Var. Local")
    ax1.plot(t, df["mean_I_var_gauss"], color=OI["green"], lw=1.9, ls="--", label="Var. Gauss.")
    ax1.plot(t, df["mean_I_var_lap"], color=OI["vermilion"], lw=1.9, ls="--", label="Var. Lap.")
    ax1.set_xlim(0.0, 12.0)
    ax1.set_xlabel(r"Dimensionless time $t$")
    ax1.set_ylabel(r"Mean infected $\bar{I}(t)$")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.3, columnspacing=0.8, handlelength=1.55)
    ax1.set_title(r"(a) Verified 1D 3-Operator Trajectories ($N=128$, Regime B)", loc="left", pad=45)

    style_ax(ax2)
    dlg = df["did_local_minus_gauss"].to_numpy()
    dgl = df["did_gauss_minus_laplace"].to_numpy()
    cum_lg = np.array([float(np.trapezoid(dlg[: i + 1], t[: i + 1])) for i in range(len(t))])
    cum_gl = np.array([float(np.trapezoid(dgl[: i + 1], t[: i + 1])) for i in range(len(t))])

    l1, = ax2.plot(t, dlg * 1e3, color=OI["blue"], lw=2.0, label=r"Inst. $\delta_{\mathrm{loc},G}$ ($\times 10^{-3}$)")
    l2, = ax2.plot(t, dgl * 1e3, color=OI["vermilion"], lw=2.0, ls="--", label=r"Inst. $\delta_{G,L}$ ($\times 10^{-3}$)")
    ax2.axhline(0.0, color=OI["black"], ls=":", lw=0.95, alpha=0.8)
    ax2.set_xlim(0.0, 12.0)
    ax2.set_ylim(-0.35, 3.85)
    ax2.set_xlabel(r"Dimensionless time $t$")
    ax2.set_ylabel(r"Instantaneous DiD ($\times 10^{-3}$)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3, = ax2_r.plot(t, cum_lg * 1e3, color=OI["sky"], lw=1.85, ls="-.", label=r"Cumul. $\mathcal{C}_{\mathrm{loc},G}$ ($\times 10^{-3}$)")
    l4, = ax2_r.plot(t, cum_gl * 1e3, color=OI["orange"], lw=1.85, ls="-.", label=r"Cumul. $\mathcal{C}_{G,L}$ ($\times 10^{-3}$)")
    ax2_r.set_ylim(-1.0, 11.0)
    ax2_r.set_ylabel(r"Cumulative DiD ($\times 10^{-3}$)")

    lines = [l1, l2, l3, l4]
    ax2.legend(handles=lines, labels=[ln.get_label() for ln in lines], loc="lower center",
               bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, facecolor="#F8FAFC",
               edgecolor="#CBD5E1", fontsize=8.3, columnspacing=0.8, handlelength=1.55)
    ax2.set_title(r"(b) Sign-Reversing Instantaneous & Cumulative DiD", loc="left", pad=47)
    save_and_verify_vector(fig, "fig3")


# ---------------------------------------------------------------------------
# FIG 4: 1D Multi-Regime Phase Heatmaps (100% VECTOR pcolormesh, imgs=0!)
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    apply_snjnl_style(base=9.8)
    df = require_csv(PDE_RES / "fig4_plot_data.csv", ["sweep", "p1", "p2", "rel_pct_loc_lap"])
    df_a = df[df["sweep"] == "het_x_amp"]
    df_b = df[df["sweep"] == "sigma_x_wr"]
    piv_a = df_a.pivot(index="p2", columns="p1", values="rel_pct_loc_lap").sort_index().sort_index(axis=1)
    piv_b = df_b.pivot(index="p2", columns="p1", values="rel_pct_loc_lap").sort_index().sort_index(axis=1)
    vmax = float(max(piv_a.values.max(), piv_b.values.max()))

    fig = plt.figure(figsize=(5.15, 5.40))
    gs = GridSpec(2, 1, figure=fig, hspace=0.52)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.145, right=0.810, top=0.925, bottom=0.095)

    def add_vector_colorbar(target_ax, cmap, norm, label: str):
        pos = target_ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.032, pos.y0, 0.028, pos.height])
        n_strips = 64
        ys = np.linspace(norm.vmin, norm.vmax, n_strips + 1)
        for k_s in range(n_strips):
            val_mid = 0.5 * (ys[k_s] + ys[k_s + 1])
            cax.add_patch(
                Rectangle(
                    (0.0, ys[k_s]),
                    1.0,
                    ys[k_s + 1] - ys[k_s],
                    facecolor=cmap(norm(val_mid)),
                    edgecolor="none",
                )
            )
        cax.set_xlim(0.0, 1.0)
        cax.set_ylim(norm.vmin, norm.vmax)
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.set_ylabel(label, fontsize=8.8, labelpad=8.5)
        cax.tick_params(labelsize=8.4, pad=2.5)
        for sp in cax.spines.values():
            sp.set_linewidth(0.75)
            sp.set_color(OI["black"])
        return cax

    def draw_vec_heatmap(ax, piv: pd.DataFrame, xlabel: str, ylabel: str, title: str):
        cmap = plt.get_cmap("YlGnBu")
        norm = Normalize(vmin=0.0, vmax=vmax)
        ny, nx = piv.shape
        for i in range(ny):
            for j in range(nx):
                val = float(piv.values[i, j])
                col = cmap(norm(val))
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        facecolor=col,
                        edgecolor="white",
                        linewidth=1.0,
                    )
                )
                r, g, b, _ = col
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(j, i, f"{val:.2f}%", ha="center", va="center",
                        color="white" if lum < 0.45 else OI["black"], fontsize=9.0, fontweight="bold")
        ax.set_xticks(np.arange(nx))
        ax.set_xticklabels([f"{v:.2f}" for v in piv.columns])
        ax.set_yticks(np.arange(ny))
        ax.set_yticklabels([f"{v:.3f}" if v < 0.04 or abs(v * 100 - round(v * 100)) > 1e-6 else f"{v:.2f}" for v in piv.index])
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(-0.5, ny - 0.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=6)
        return cmap, norm

    cm1, nm1 = draw_vec_heatmap(
        ax0, piv_a,
        r"Transmission heterogeneity $a_\beta$",
        r"Modulation $\Delta\alpha$",
        r"(a) Interaction (%) over $a_\beta \times \Delta\alpha$ ($\sigma=0.14$, $w_r=0.035$)",
    )
    add_vector_colorbar(ax0, cm1, nm1, r"Relative $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)$ (%)")

    cm2, nm2 = draw_vec_heatmap(
        ax1, piv_b,
        r"Dispersal width $\sigma$",
        r"Hotspot width $w_r$",
        r"(b) Interaction (%) over $\sigma \times w_r$ ($a_\beta=2.5$, $\Delta\alpha=0.24$)",
    )
    add_vector_colorbar(ax1, cm2, nm2, r"Relative $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)$ (%)")
    save_and_verify_vector(fig, "fig4")


# ---------------------------------------------------------------------------
# FIG 5: 2D Periodic Torus Infected Fields (100% VECTOR contourf, imgs=0!)
# ---------------------------------------------------------------------------
def build_fig5() -> None:
    apply_snjnl_style(base=9.6)
    npz_path = PDE_RES / "2d_snapshots_n64.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}")
    npz = np.load(npz_path)
    df_spec = require_csv(
        PDE_RES / "fig5_plot_data.csv",
        ["k_radial", "energy_var_local", "energy_var_gauss", "energy_var_laplace"],
    )

    f_loc = npz["I_final_variable_local"]
    f_g = npz["I_final_variable_gaussian"]
    f_l = npz["I_final_variable_laplace"]
    vmax = float(max(f_loc.max(), f_g.max(), f_l.max()))
    vmin = float(min(f_loc.min(), f_g.min(), f_l.min()))
    n_g = f_loc.shape[0]
    grid = np.linspace(0.0, 1.0, n_g)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    levels = np.linspace(vmin, vmax, 24)

    fig = plt.figure(figsize=(5.15, 5.15))
    gs = GridSpec(2, 2, figure=fig, wspace=0.38, hspace=0.52)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.125, right=0.825, top=0.91, bottom=0.095)
    pos1 = ax1.get_position()
    cax = fig.add_axes([pos1.x1 + 0.022, pos1.y0, 0.024, pos1.height])

    titles = [r"(a) 2D Var. Local", r"(b) 2D Var. Gaussian", r"(c) 2D Var. Laplace"]
    for ax, arr, tlt in zip([ax0, ax1, ax2], [f_loc, f_g, f_l], titles):
        cf = ax.contourf(xx, yy, arr, levels=levels, cmap="viridis", extend="both", antialiased=True)
        ax.scatter([0.67], [0.67], marker="+", s=64, color="white", linewidths=1.5, zorder=5)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_title(tlt, loc="left", pad=8)

    cb = fig.colorbar(cf, cax=cax, format="%.2f")
    cb.set_ticks(np.linspace(0.10, 0.85, 6))
    cb.set_label(r"$I(x,y,12)$")
    h_cross = [Line2D([0], [0], marker="+", color=OI["black"], markeredgewidth=1.6, markersize=7, lw=0,
                      label=r"Risk center $(0.67,0.67)$")]
    ax0.legend(handles=h_cross, loc="lower left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#CBD5E1", fontsize=7.8, handletextpad=0.3, borderpad=0.25)

    style_ax(ax3)
    kr = df_spec["k_radial"].to_numpy()
    m = kr <= 22
    ax3.semilogy(kr[m], df_spec["energy_var_local"].to_numpy()[m], color=OI["blue"], lw=1.8, ls="-.", marker="^", ms=4.0, markevery=2, label="Local")
    ax3.semilogy(kr[m], df_spec["energy_var_gauss"].to_numpy()[m], color=OI["green"], lw=1.8, marker="o", ms=3.8, markevery=2, label="Gauss.")
    ax3.semilogy(kr[m], df_spec["energy_var_laplace"].to_numpy()[m], color=OI["vermilion"], lw=1.8, ls="--", marker="s", ms=3.6, markevery=2, label="Laplace")
    ax3.set_xlim(-0.5, 23.0)
    ax3.set_ylim(1e-24, 1e-1)
    ax3.set_xlabel(r"Radial wavenumber $k_r$")
    ax3.set_ylabel(r"Energy $E(k_r,12)$")
    ax3.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0, handlelength=1.5)
    ax3.set_title(r"(d) Radial Fourier Energy", loc="left", pad=8)
    save_and_verify_vector(fig, "fig5")


# ---------------------------------------------------------------------------
# FIG 6: Cross-Regime Cumulative Trajectory Process & 2D DiD (100% Vector)
# ---------------------------------------------------------------------------
def build_fig6() -> None:
    apply_snjnl_style(base=9.5)
    c003_dir = ROOT.parent / "reproducibility" / "frozen_1d_baselines" / "C003" / "figure_data"
    df_c1 = require_csv(c003_dir / "figure_1_mean_infection.csv", ["time", "mean_infection", "order", "mobility"])
    df_c2 = require_csv(c003_dir / "figure_2_hotspot_distance.csv", ["time", "distance_to_risk_center", "order", "mobility"])
    df_rb = require_csv(PDE_RES / "fig3_plot_data.csv", ["time", "mean_I_const_local", "did_local_minus_gauss", "did_gauss_minus_laplace"])
    df_ts = require_csv(PDE_RES / "2d_timeseries_n64.csv", ["time", "mean_I_constant_local", "delta_local_minus_gauss", "delta_gauss_minus_laplace"])

    # Compute continuous cumulative relative interaction (%) trajectories directly from raw time series
    p1 = df_c1.pivot(index="time", columns=["order", "mobility"], values="mean_infection")
    t_a = p1.index.to_numpy(dtype=float)
    b_a_cl = float(np.trapezoid(p1[("constant", "matched_local")].to_numpy(dtype=float), t_a))
    did_a_lg = (p1[("variable", "matched_local")] - p1[("constant", "matched_local")]) - (p1[("variable", "mixed")] - p1[("constant", "mixed")])
    pct_a_lg = 100.0 * np.array([float(np.trapezoid(did_a_lg.to_numpy(dtype=float)[: i + 1], t_a[: i + 1])) for i in range(len(t_a))]) / b_a_cl

    p2 = df_c2.pivot(index="time", columns=["order", "mobility"], values="distance_to_risk_center")
    t_d = p2.index.to_numpy(dtype=float)
    _ = (p2[("variable", "matched_local")] - p2[("constant", "matched_local")]) - (p2[("variable", "mixed")] - p2[("constant", "mixed")])
    inst_a_lg = did_a_lg.to_numpy(dtype=float)

    t_b = df_rb["time"].to_numpy(dtype=float)
    b_b_cl = float(np.trapezoid(df_rb["mean_I_const_local"].to_numpy(dtype=float), t_b))
    did_b_ll = df_rb["did_local_minus_gauss"].to_numpy(dtype=float) + df_rb["did_gauss_minus_laplace"].to_numpy(dtype=float)
    pct_b_ll = 100.0 * np.array([float(np.trapezoid(did_b_ll[: i + 1], t_b[: i + 1])) for i in range(len(t_b))]) / b_b_cl

    t = df_ts["time"].to_numpy(dtype=float)
    b_2_cl = float(np.trapezoid(df_ts["mean_I_constant_local"].to_numpy(dtype=float), t))
    dlg = df_ts["delta_local_minus_gauss"].to_numpy(dtype=float)
    dgl = df_ts["delta_gauss_minus_laplace"].to_numpy(dtype=float)
    dll = dlg + dgl
    pct_2_ll = 100.0 * np.array([float(np.trapezoid(dll[: i + 1], t[: i + 1])) for i in range(len(t))]) / b_2_cl
    pct_2_lg = 100.0 * np.array([float(np.trapezoid(dlg[: i + 1], t[: i + 1])) for i in range(len(t))]) / b_2_cl
    b_2_l = float(np.trapezoid(df_ts["mean_I_constant_laplace"].to_numpy(dtype=float), t))
    pct_2_gl = 100.0 * np.array([float(np.trapezoid(dgl[: i + 1], t[: i + 1])) for i in range(len(t))]) / b_2_l

    fig = plt.figure(figsize=(5.15, 6.00))
    gs = GridSpec(2, 1, figure=fig, hspace=0.72)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.145, right=0.855, top=0.825, bottom=0.085)

    style_ax(ax1)
    ax1.plot(t, pct_2_ll, color=OI["vermilion"], lw=2.0, label=r"2D $64^2$ Total ($\mathrm{loc}{\to}L$: $+4.61\%$)")
    ax1.plot(t, pct_2_lg, color=OI["blue"], lw=1.75, ls="--", label=r"2D $64^2$ ($\mathrm{loc}{\to}G$: $+3.15\%$)")
    ax1.plot(t, pct_2_gl, color=OI["green"], lw=1.65, ls=":", label=r"2D $64^2$ ($G{\to}L$: $+1.37\%$)")
    ax1.plot(t_a, pct_a_lg, color=OI["purple"], lw=1.75, ls="-.", label=r"1D Reg. A ($\mathrm{loc}{\to}G$: $+0.77\%$)")
    ax1.plot(t_b, pct_b_ll, color=OI["black"], lw=1.65, label=r"1D Reg. B ($\mathrm{loc}{\to}L$: $+0.71\%$)")
    ax1.axhline(0.0, color=OI["slate"], ls=":", lw=0.8, alpha=0.7)
    ax1.set_xlim(0.0, 12.1)
    ax1.set_ylim(-0.18, 5.05)
    ax1.set_xlabel(r"Dimensionless time $t$")
    ax1.set_ylabel(r"Cumul. rel. DiD (%)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=7.4, columnspacing=0.6, handlelength=1.45)
    ax1.set_title(r"(a) Cumulative Relative Interaction Trajectories", loc="left", pad=51)

    # Inset showing 1D Regime A smooth instantaneous DiD from figure_1_mean_infection.csv
    iax = ax1.inset_axes([0.07, 0.43, 0.42, 0.46])
    iax.set_facecolor("#FAFBFD")
    iax.plot(t_a, inst_a_lg * 1e4, color=OI["purple"], lw=1.5)
    iax.axhline(0.0, color=OI["slate"], ls=":", lw=0.65)
    iax.set_xlim(0.0, 12.0)
    iax.set_xticks([0, 6, 12])
    iax.tick_params(labelsize=6.8, pad=1.2)
    iax.set_title(r"1D Reg. A $\delta_{\mathrm{loc},G}(t)$ ($\times 10^{-4}$)", fontsize=7.0, pad=2)
    for sp in ("top", "right"):
        iax.spines[sp].set_visible(False)

    style_ax(ax2)
    cum_lg = np.array([float(np.trapezoid(dlg[: i + 1], t[: i + 1])) for i in range(len(t))])
    cum_gl = np.array([float(np.trapezoid(dgl[: i + 1], t[: i + 1])) for i in range(len(t))])

    l1, = ax2.plot(t, dlg * 1e3, color=OI["blue"], lw=2.0, label=r"2D $\delta_{\mathrm{loc},G}$ ($\times 10^{-3}$)")
    l2, = ax2.plot(t, dgl * 1e3, color=OI["vermilion"], lw=2.0, ls="--", label=r"2D $\delta_{G,L}$ ($\times 10^{-3}$)")
    ax2.axhline(0.0, color=OI["black"], ls=":", lw=0.95, alpha=0.8)
    ax2.set_xlim(0.0, 12.0)
    ax2.set_ylim(-0.20, 4.20)
    ax2.set_xlabel(r"Dimensionless time $t$")
    ax2.set_ylabel(r"2D Inst. DiD ($\times 10^{-3}$)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3, = ax2_r.plot(t, cum_lg * 1e3, color=OI["sky"], lw=1.85, ls="-.", label=r"2D Cumul. $\mathcal{C}_{\mathrm{loc},G}$ ($\times 10^{-3}$)")
    l4, = ax2_r.plot(t, cum_gl * 1e3, color=OI["orange"], lw=1.85, ls="-.", label=r"2D Cumul. $\mathcal{C}_{G,L}$ ($\times 10^{-3}$)")
    ax2_r.set_ylim(-1.10, 23.10)
    ax2_r.set_ylabel(r"2D Cumul. DiD ($\times 10^{-3}$)")

    lines = [l1, l2, l3, l4]
    ax2.legend(handles=lines, labels=[ln.get_label() for ln in lines], loc="lower center",
               bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, facecolor="#F8FAFC",
               edgecolor="#CBD5E1", fontsize=7.6, columnspacing=0.7, handlelength=1.45)
    ax2.set_title(r"(b) 2D $64\times 64$ Instantaneous & Cumulative DiD", loc="left", pad=38)
    save_and_verify_vector(fig, "fig6")


# ---------------------------------------------------------------------------
# FIG 7: Pillar 2 L1 Convergence, Spatial EOC & Long-Horizon Mass Stress Audit
# ---------------------------------------------------------------------------
def build_fig7() -> None:
    apply_snjnl_style(base=9.4)
    df_t = require_csv(RESULTS / "pillar2_temporal_convergence.csv", ["order_kind", "op_kind", "dt", "l2_err_I", "max_mass_err"])
    df_s = require_csv(RESULTS / "pillar2_spatial_refinement.csv", ["op_kind", "nx", "h", "l2_err_I", "max_mass_err"])
    df_dt_b = require_csv(PDE_RES / "fig7_plot_data.csv", ["param", "rel_pct_loc_gauss", "rel_pct_gauss_lap"])
    df_lh = require_csv(RESULTS / "pillar2_long_horizon_mass_audit.csv", ["dt", "order_kind", "op_kind", "max_mass_err"])

    fig = plt.figure(figsize=(5.15, 5.95))
    gs = GridSpec(2, 2, figure=fig, hspace=0.74, wspace=0.50)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.175, right=0.968, top=0.865, bottom=0.088)

    # (a) Temporal L1 convergence (dt in {0.2, 0.1, 0.05, 0.025})
    style_ax(ax1)
    for op, col, mk, ls in [("local", OI["blue"], "^", "-."), ("gaussian", OI["green"], "o", "-"), ("laplace", OI["vermilion"], "s", "--")]:
        sub_v = df_t[(df_t["order_kind"] == "variable") & (df_t["op_kind"] == op)].sort_values("dt")
        ax1.loglog(sub_v["dt"], sub_v["l2_err_I"], color=col, lw=1.8, ls=ls, marker=mk, ms=4.5, label=op.capitalize())
    dts_ref = np.array([0.025, 0.2])
    ax1.loglog(dts_ref, 0.16 * dts_ref**1.15, color=OI["black"], ls=":", lw=1.2, label=r"$\propto \Delta t^{1.15}$")
    ax1.set_xticks([0.025, 0.05, 0.1, 0.2])
    ax1.set_xticklabels(["0.025", "0.05", "0.1", "0.2"])
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_xlabel(r"Time step $\Delta t$")
    ax1.set_ylabel(r"State error $\|I^{\Delta t}-I^{\mathrm{ref}}\|_2$", labelpad=3.0)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.5, columnspacing=0.60,
               handlelength=1.25, handletextpad=0.32, borderpad=0.22)
    ax1.set_title(r"(a) L1 Temporal Convergence", loc="left", fontsize=9.0, pad=36)

    # (b) Spatial grid refinement (N in {32, 64, 128, 256})
    style_ax(ax2)
    for op, col, mk, ls in [("local", OI["blue"], "^", "-."), ("gaussian", OI["green"], "o", "-"), ("laplace", OI["vermilion"], "s", "--")]:
        sub_s = df_s[df_s["op_kind"] == op].sort_values("h")
        ax2.loglog(sub_s["h"], sub_s["l2_err_I"], color=col, lw=1.8, ls=ls, marker=mk, ms=4.5, label=op.capitalize())
    hs_ref = np.array([1 / 256, 1 / 32])
    ax2.loglog(hs_ref, 0.85 * hs_ref**2.0, color=OI["black"], ls=":", lw=1.2, label=r"$O(h^2)$")
    ax2.set_xticks([1 / 256, 1 / 128, 1 / 64, 1 / 32])
    ax2.set_xticklabels(["1/256", "1/128", "1/64", "1/32"])
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_xlabel(r"Grid spacing $h = 1/N$")
    ax2.set_ylabel(r"State error $\|I^h-I^{\mathrm{ref}}\|_2$", labelpad=3.0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.5, columnspacing=0.60,
               handlelength=1.25, handletextpad=0.32, borderpad=0.22)
    ax2.set_title(r"(b) Spatial Grid Refinement", loc="left", fontsize=9.0, pad=36)

    # (c) Regime B DiD step convergence (tau in [0.0075, 0.06])
    style_ax(ax3)
    ax3.plot(df_dt_b["param"], df_dt_b["rel_pct_loc_gauss"], color=OI["blue"], lw=1.9, marker="o", ms=4.5, label=r"$\mathcal{I}_{\mathcal{B}}(\mathrm{loc},G)$")
    ax3.plot(df_dt_b["param"], df_dt_b["rel_pct_gauss_lap"], color=OI["vermilion"], lw=1.9, ls="--", marker="s", ms=4.3, label=r"$\mathcal{I}_{\mathcal{B}}(G,L)$")
    ax3.set_xlim(0.064, 0.004)
    ax3.set_ylim(0.21, 0.49)
    ax3.set_xlabel(r"Step $\tau$ (refined $\rightarrow$)")
    ax3.set_ylabel(r"Regime B DiD (%)")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.7, columnspacing=0.55,
               handlelength=1.25, handletextpad=0.30, borderpad=0.24)
    ax3.set_title(r"(c) Regime B DiD Refinement", loc="left", fontsize=9.0, pad=36)

    # (d) Long-horizon (T=60) exact discrete mass conservation across all 18 runs
    style_ax(ax4, grid_axis="both")
    ops_order = ["local", "gaussian", "laplace"]
    x_pos = np.arange(3)
    dt_styles = {0.2: ("o", -0.14), 0.1: ("s", 0.0), 0.05: ("^", 0.14)}
    for dt_val, (mk, dx_dt) in dt_styles.items():
        sub_dt = df_lh[np.isclose(df_lh["dt"], dt_val)]
        for oi_idx, op in enumerate(ops_order):
            vc = float(sub_dt[(sub_dt["order_kind"] == "constant") & (sub_dt["op_kind"] == op)]["max_mass_err"].iloc[0])
            vv = float(sub_dt[(sub_dt["order_kind"] == "variable") & (sub_dt["op_kind"] == op)]["max_mass_err"].iloc[0])
            ax4.scatter([oi_idx + dx_dt - 0.04], [vc], color=OI["blue"], marker=mk, s=36, edgecolor="white", lw=0.6, zorder=4)
            ax4.scatter([oi_idx + dx_dt + 0.04], [vv], color=OI["vermilion"], marker=mk, s=36, edgecolor="white", lw=0.6, zorder=5)
    ax4.axhline(1e-13, color=OI["black"], ls="--", lw=1.1, zorder=2)
    ax4.set_yscale("log")
    ax4.set_xlim(-0.45, 2.45)
    ax4.set_ylim(1e-15, 3.0e-12)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(["Local", "Gauss.", "Laplace"])
    ax4.set_ylabel(r"$\max_n |\langle S+I+R\rangle - 1|$")
    ax4.text(1.0, 3.6e-13, r"$\min(S,I,R)=0.0$ (18/18 runs)", ha="center", va="bottom", fontsize=6.7,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDF4", edgecolor=OI["green"], lw=0.7))
    h_lh = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["blue"], ms=5.0, label=r"Const. $\alpha$"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["vermilion"], ms=5.0, label=r"Var. $\alpha(t)$"),
        Line2D([0], [0], color=OI["black"], ls="--", lw=1.0, label=r"$10^{-13}$ tol."),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=OI["slate"], ms=4.6, label=r"$\Delta t\!\in\!\{.2,.1,.05\}$"),
    ]
    ax4.legend(handles=h_lh, loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.1, handlelength=1.05,
               columnspacing=0.55, handletextpad=0.28, borderpad=0.22)
    ax4.set_title(r"(d) $T=60$ Mass Audit (18 runs)", loc="left", fontsize=9.0, pad=36)

    save_and_verify_vector(fig, "fig7")


# ---------------------------------------------------------------------------
# FIG 8: Anisotropic Urban-Suburban 2D Torus (100% VECTOR contourf, imgs=0!)
# ---------------------------------------------------------------------------
def build_fig8() -> None:
    apply_snjnl_style(base=9.5)
    npz_path = PDE_RES / "2d_anisotropic_snapshots_n64.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}")
    npz = np.load(npz_path)
    df_spec = require_csv(
        PDE_RES / "2d_anisotropic_radial_spectrum_n64.csv",
        ["k_radial", "energy_perp_variable_local", "energy_perp_variable_laplace",
         "energy_par_variable_local", "energy_par_variable_laplace"],
    )
    df_int = require_csv(
        PDE_RES / "2d_anisotropic_interactions.csv",
        ["n_grid", "rel_pct_local_minus_gauss", "rel_pct_gauss_minus_laplace", "rel_pct_local_minus_laplace"],
    ).sort_values("n_grid")

    beta = npz["beta_field"]
    inf_lap = npz["I_final_variable_laplace"]
    n_g = beta.shape[0]
    grid = np.linspace(0.0, 1.0, n_g)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")

    fig = plt.figure(figsize=(5.15, 6.25))
    gs = GridSpec(2, 2, figure=fig, wspace=0.72, hspace=0.74)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.138, right=0.875, top=0.925, bottom=0.080)

    cf1 = ax1.contourf(xx, yy, beta, levels=22, cmap="YlOrRd", antialiased=True)
    ax1.scatter([0.62], [0.58], marker="*", s=72, color=OI["blue"], edgecolor="white", lw=0.7, label="Corridor", zorder=5)
    ax1.scatter([0.24, 0.78, 0.42], [0.72, 0.22, 0.35], marker="o", s=28, color=OI["green"], edgecolor="white", lw=0.6, label="Suburban", zorder=5)
    ax1.set_xticks([0.0, 0.5, 1.0])
    ax1.set_yticks([0.0, 0.5, 1.0])
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$y$")
    cb1 = fig.colorbar(cf1, ax=ax1, fraction=0.055, pad=0.035)
    cb1.set_label(r"$\beta(x,y)$", labelpad=3)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1",
               fontsize=7.2, handletextpad=0.25, borderpad=0.22)
    ax1.set_title(r"(a) Anisotropic $\beta(x,y)$", loc="left", pad=7)

    cf2 = ax2.contourf(xx, yy, inf_lap, levels=22, cmap="viridis", antialiased=True)
    ax2.scatter([0.62], [0.58], marker="+", s=60, color="white", lw=1.4, zorder=5)
    ax2.set_xticks([0.0, 0.5, 1.0])
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(r"$y$", labelpad=1)
    cb2 = fig.colorbar(cf2, ax=ax2, fraction=0.055, pad=0.035)
    cb2.set_label(r"$I(x,y,12)$", labelpad=3)
    ax2.set_title(r"(b) Laplace $I(x,y,12)$ ($64^2$)", loc="left", pad=7)

    style_ax(ax3)
    kr = df_spec["k_radial"].to_numpy()
    m = kr <= 18
    ax3.semilogy(kr[m], df_spec["energy_perp_variable_local"].to_numpy()[m], color=OI["blue"], lw=1.7, marker="^", ms=3.8, markevery=2, label=r"$E_\perp$ Loc.")
    ax3.semilogy(kr[m], df_spec["energy_perp_variable_laplace"].to_numpy()[m], color=OI["vermilion"], lw=1.7, ls="--", marker="s", ms=3.5, markevery=2, label=r"$E_\perp$ Lap.")
    ax3.semilogy(kr[m], df_spec["energy_par_variable_local"].to_numpy()[m], color=OI["sky"], lw=1.5, ls="-.", marker="o", ms=3.3, markevery=2, label=r"$E_\parallel$ Loc.")
    ax3.semilogy(kr[m], df_spec["energy_par_variable_laplace"].to_numpy()[m], color=OI["green"], lw=1.5, ls=":", marker="D", ms=3.2, markevery=2, label=r"$E_\parallel$ Lap.")
    ax3.set_xlim(0.5, 18.5)
    ax3.set_ylim(1e-19, 5e-2)
    ax3.set_xlabel(r"Radial wavenumber $k_r$")
    ax3.set_ylabel(r"Directional energy")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.6, columnspacing=0.55,
               handlelength=1.25, handletextpad=0.30, borderpad=0.22)
    ax3.text(11.8, 1.8e-4, r"$E_\perp/E_\parallel: 1.89\!\to\!1.78$", ha="center", va="center", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor=OI["black"], lw=0.7))
    ax3.set_title(r"(c) Directional Spectrum", loc="left", pad=36)

    style_ax(ax4)
    ng = df_int["n_grid"].to_numpy()
    ax4.plot(ng, df_int["rel_pct_local_minus_gauss"], color=OI["blue"], lw=1.9, marker="o", ms=4.5, label=r"$\mathcal{I}_{\mathcal{B}}(\mathrm{loc},G)$")
    ax4.plot(ng, df_int["rel_pct_gauss_minus_laplace"], color=OI["green"], lw=1.9, ls="--", marker="^", ms=4.5, label=r"$\mathcal{I}_{\mathcal{B}}(G,L)$")
    ax4.plot(ng, df_int["rel_pct_local_minus_laplace"], color=OI["vermilion"], lw=2.0, ls="-.", marker="s", ms=4.3, label=r"Tot. $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)$")
    ax4.set_xticks(ng)
    ax4.set_xticklabels([rf"${n}^2$" for n in ng])
    ax4.set_xlim(24, 106)
    ax4.set_ylim(0.05, 0.78)
    ax4.set_xlabel(r"2D resolution $n\times n$")
    ax4.set_ylabel(r"Relative DiD (%)")
    ax4.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.3, columnspacing=0.45,
               handlelength=1.20, handletextpad=0.28, borderpad=0.22)
    ax4.text(65, 0.31, r"$+0.644\%\to+0.649\%$" + "\n" + r"err $\leq 0.044\%$", ha="center", va="center", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF4EE", edgecolor=OI["vermilion"], lw=0.7))
    ax4.set_title(r"(d) Anisotropic Grid Stability", loc="left", pad=36)

    save_and_verify_vector(fig, "fig8")


# ---------------------------------------------------------------------------
# FIG 9: Pillar 1 Real Multi-Region Italian Epidemic Wave Validation (100% Vector)
# ---------------------------------------------------------------------------
def build_fig9() -> None:
    apply_snjnl_style(base=9.4)
    meta = require_csv(RESULTS / "real_epidemic_regions_metadata.csv", ["region", "lat", "lon", "population_istat_2020"])
    traj = require_csv(RESULTS / "real_epidemic_wave2_trajectories.csv", ["day", "is_test"])
    reg_err = require_csv(RESULTS / "real_epidemic_regional_errors.csv", ["wave", "model", "region", "test_rmse"])
    mod_sum = require_csv(
        RESULTS / "real_epidemic_model_summary.csv",
        ["wave", "model", "test_rmse_mean", "tail_slope_err_mean"],
    )
    val_json = json.loads((RESULTS / "real_epidemic_validation_summary.json").read_text(encoding="utf-8"))

    w2_sum = mod_sum[mod_sum["wave"] == "Italy_Wave2_Autumn2020"].copy()
    w2_reg = reg_err[reg_err["wave"] == "Italy_Wave2_Autumn2020"].copy()

    fig = plt.figure(figsize=(5.15, 5.80))
    gs = GridSpec(2, 2, figure=fig, hspace=0.68, wspace=0.45)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.140, right=0.875, top=0.875, bottom=0.115)

    # Panel (a): Real 10-region Italian Corridor & Matched-M2 Mobility Graph
    style_ax(ax1, grid_axis="both")
    regions = meta["region"].tolist()
    lons = meta["lon"].to_numpy()
    lats = meta["lat"].to_numpy()
    pops = meta["population_istat_2020"].to_numpy() / 1e6
    idx_m = {r: i for i, r in enumerate(regions)}

    land_edges = [
        ("Lombardia", "Piemonte"), ("Lombardia", "Emilia-Romagna"), ("Lombardia", "Veneto"),
        ("Piemonte", "Liguria"), ("Piemonte", "Emilia-Romagna"),
        ("Liguria", "Emilia-Romagna"), ("Liguria", "Toscana"),
        ("Emilia-Romagna", "Veneto"), ("Emilia-Romagna", "Toscana"), ("Emilia-Romagna", "Marche"),
        ("Toscana", "Marche"), ("Toscana", "Lazio"), ("Marche", "Lazio"),
        ("Lazio", "Campania"), ("Campania", "Puglia"),
    ]
    # Long-range Laplace corridor links from Lombardia to Central/South hubs
    for target in ("Toscana", "Lazio", "Campania", "Puglia"):
        j = idx_m[target]
        ax1.plot([lons[0], lons[j]], [lats[0], lats[j]], color=OI["vermilion"], ls="--", lw=1.1, alpha=0.55, zorder=2)
    for u, v in land_edges:
        iu, iv = idx_m[u], idx_m[v]
        ax1.plot([lons[iu], lons[iv]], [lats[iu], lats[iv]], color=OI["slate"], lw=1.1, alpha=0.75, zorder=3)

    ax1.scatter(lons, lats, s=16 + pops * 7.0, color=OI["blue"], edgecolor="white", lw=0.8, zorder=5)
    ax1.scatter([lons[0]], [lats[0]], s=16 + pops[0] * 7.0, color=OI["vermilion"], edgecolor="white", lw=0.9, zorder=6)

    label_offsets = {
        "Lombardia": (-0.28, 0.44),
        "Piemonte": (-0.35, -0.44),
        "Veneto": (0.12, 0.44),
        "Toscana": (-0.75, -0.22),
        "Lazio": (-0.72, -0.22),
        "Campania": (-0.58, -0.44),
        "Puglia": (0.15, 0.40),
    }
    short_names = {
        "Lombardia": "LOM", "Piemonte": "PIE", "Veneto": "VEN",
        "Toscana": "TOS", "Lazio": "LAZ", "Campania": "CAM", "Puglia": "PUG",
    }
    for r, (dx, dy) in label_offsets.items():
        i = idx_m[r]
        ax1.text(lons[i] + dx, lats[i] + dy, short_names[r], fontsize=6.9, fontweight="bold",
                 color=OI["vermilion"] if r == "Lombardia" else OI["black"], ha="center", va="center", zorder=7)

    ax1.set_xlim(6.4, 18.4)
    ax1.set_ylim(39.7, 46.7)
    ax1.set_xlabel(r"Longitude ($^\circ$E)", labelpad=6.0)
    ax1.set_ylabel(r"Latitude ($^\circ$N)")
    h_map = [
        Line2D([0], [0], color=OI["slate"], lw=1.2, label="Local borders"),
        Line2D([0], [0], color=OI["vermilion"], ls="--", lw=1.2, label="Laplace jumps"),
    ]
    ax1.legend(handles=h_map, loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.3, columnspacing=0.55,
               handlelength=1.2, handletextpad=0.28, borderpad=0.22)
    ax1.text(6.65, 40.02, r"$M_2 = 5.998{\times}10^4\,\mathrm{km}^2$" + "\n" + r"$M_4^{\mathrm{loc}}<M_4^G<M_4^L$",
             ha="left", va="bottom", fontsize=5.9, zorder=8,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65))
    ax1.set_title(r"(a) Italy 10-Region Corridor", loc="left", fontsize=9.0, pad=36)

    # Panel (b): 10-Region Observed vs Predicted Wave 2 (Mean + 10-Region IQR Bands)
    style_ax(ax2)
    days = traj["day"].to_numpy()
    slugs = [r.lower().replace("-", "_") for r in regions]
    obs_mat = np.array([traj[f"obs_{s}"].to_numpy() for s in slugs])
    int_mat = np.array([traj[f"integer_local_{s}"].to_numpy() for s in slugs])
    cl_mat = np.array([traj[f"constant_laplace_{s}"].to_numpy() for s in slugs])
    vl_mat = np.array([traj[f"variable_laplace_{s}"].to_numpy() for s in slugs])

    obs_mean = obs_mat.mean(axis=0)
    int_mean = int_mat.mean(axis=0)
    cl_mean = cl_mat.mean(axis=0)
    vl_mean = vl_mat.mean(axis=0)
    obs_q25, obs_q75 = np.percentile(obs_mat, [25, 75], axis=0)
    vl_q25, vl_q75 = np.percentile(vl_mat, [25, 75], axis=0)

    ax2.axvspan(75, 119, color="#FEF3C7", alpha=0.45, zorder=0)
    ax2.axvline(75, color=OI["slate"], ls=":", lw=1.0, zorder=1)
    ax2.fill_between(days, obs_q25, obs_q75, color=OI["black"], alpha=0.11, zorder=1)
    ax2.fill_between(days, vl_q25, vl_q75, color=OI["vermilion"], alpha=0.15, zorder=1)
    ax2.plot(days, obs_mean, color=OI["black"], lw=1.9, label="Obs. (mean+IQR)")
    ax2.plot(days, int_mean, color=OI["blue"], lw=1.5, ls="--", label=r"Int.-Loc ($\alpha=1$)")
    ax2.plot(days, cl_mean, color=OI["green"], lw=1.4, ls="-.", label=r"Const.-Lap")
    ax2.plot(days, vl_mean, color=OI["vermilion"], lw=1.8, label=r"Var.-Lap (IQR)")
    ax2.text(97, 64.0, "Held-out\ntail", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#92400E")
    ax2.set_xlim(0, 119)
    ax2.set_ylim(0, 74)
    ax2.set_xlabel(r"Days from 2020-10-01", labelpad=3.0)
    ax2.set_ylabel(r"Cases / $10^5$ / day")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=2, frameon=True,
               facecolor="white", framealpha=0.96, edgecolor="#CBD5E1", fontsize=6.0,
               columnspacing=0.45, handlelength=1.1, handletextpad=0.25, borderpad=0.20)
    ax2.set_title(r"(b) Wave 2 Fit & 10-Region IQR", loc="left", fontsize=9.0, pad=36)

    # Panel (c): Per-region held-out RMSE across 3 models + 10-region dispersion
    style_ax(ax3, grid_axis="x")
    e_int = w2_reg[w2_reg["model"] == "integer_local"].set_index("region").loc[regions, "test_rmse"].to_numpy()
    e_cl = w2_reg[w2_reg["model"] == "constant_laplace"].set_index("region").loc[regions, "test_rmse"].to_numpy()
    e_vl = w2_reg[w2_reg["model"] == "variable_laplace"].set_index("region").loc[regions, "test_rmse"].to_numpy()
    order = np.argsort(e_int)
    y_pos = np.arange(len(regions))
    abbrevs = {
        "Lombardia": "Lomb.", "Piemonte": "Piem.", "Liguria": "Lig.",
        "Emilia-Romagna": "Emil.", "Veneto": "Ven.", "Toscana": "Tosc.",
        "Marche": "Mar.", "Lazio": "Laz.", "Campania": "Camp.", "Puglia": "Pug.",
    }
    ax3.hlines(y_pos, e_vl[order], e_int[order], color="#94A3B8", lw=1.4, zorder=2)
    ax3.scatter(e_int[order], y_pos, color=OI["blue"], marker="^", s=30, label="Int.-Loc", zorder=4)
    ax3.scatter(e_cl[order], y_pos, color=OI["green"], marker="D", s=22, label="Con.-Lap", zorder=4)
    ax3.scatter(e_vl[order], y_pos, color=OI["vermilion"], marker="o", s=30, label="Var.-Lap", zorder=5)
    for yp, idx_r in enumerate(order):
        pct_d = 100.0 * (e_vl[idx_r] - e_int[idx_r]) / e_int[idx_r]
        ax3.text(e_int[idx_r] + 1.8, yp, f"{pct_d:+.0f}%", va="center", ha="left", fontsize=6.2, color=OI["slate"])
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([abbrevs[regions[k]] for k in order], fontsize=7.5)
    ax3.set_xlabel(r"Held-out RMSE (cases/$10^5$/d)")
    x_max_c = float(max(e_int.max(), e_vl.max())) * 1.25
    x_min_c = max(0.0, float(min(e_int.min(), e_vl.min())) - 2.5)
    ax3.set_xlim(x_min_c, x_max_c)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=3, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.0, columnspacing=0.40,
               handletextpad=0.15, borderpad=0.20)
    ax3.text(x_max_c * 0.96, 1.15, "10/10 wins\n$p=0.0020$", ha="right", va="bottom", fontsize=6.8, fontweight="bold",
             color=OI["vermilion"], bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF4EE", edgecolor=OI["vermilion"], lw=0.7))
    ax3.set_title(r"(c) All 10 Regions Paired RMSE", loc="left", fontsize=9.0, pad=28)

    # Panel (d): All 7 models raw 10-region distributions (boxplot + jittered regional points) & tail slope
    style_ax(ax4, grid_axis="y")
    order_m = [
        ("integer_local", "Int-Loc"),
        ("constant_local", "Con-Loc"),
        ("constant_gaussian", "Con-Gau"),
        ("constant_laplace", "Con-Lap"),
        ("variable_local", "Var-Loc"),
        ("variable_gaussian", "Var-Gau"),
        ("variable_laplace", "Var-Lap"),
    ]
    keys = [k for k, _ in order_m]
    lbls = [l for _, l in order_m]
    df_ord = w2_sum.set_index("model").loc[keys]
    slopes = df_ord["tail_slope_err_mean"].to_numpy()
    xm = np.arange(len(keys))
    box_cols = [OI["slate"], OI["sky"], OI["green"], OI["green"], OI["blue"], OI["orange"], OI["vermilion"]]

    reg_lists = [w2_reg[w2_reg["model"] == k]["test_rmse"].to_numpy() for k in keys]
    bp = ax4.boxplot(
        reg_lists, positions=xm, widths=0.46, patch_artist=True, showfliers=False,
        medianprops=dict(color=OI["black"], lw=1.2),
        whiskerprops=dict(color=OI["slate"], lw=0.9),
        capprops=dict(color=OI["slate"], lw=0.9),
    )
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(0.9)

    rng_j = np.random.default_rng(2026)
    for i_m, (vals, col) in enumerate(zip(reg_lists, box_cols)):
        jit = rng_j.uniform(-0.14, 0.14, size=len(vals))
        ax4.scatter(np.full(len(vals), i_m) + jit, vals, color=col, s=13, alpha=0.88, edgecolor="white", lw=0.35, zorder=4)
        ax4.scatter([i_m], [float(np.mean(vals))], color=OI["black"], marker="o", s=16, zorder=5)

    ax4.set_xticks(xm)
    ax4.set_xticklabels(lbls, rotation=38, ha="right", rotation_mode="anchor", fontsize=6.9)
    ax4.set_ylim(0.0, 62.0)
    ax4.set_ylabel(r"Regional held-out RMSE")

    ax4_r = ax4.twinx()
    ax4_r.spines["top"].set_visible(False)
    ax4_r.plot(xm, slopes, color=OI["black"], lw=1.35, ls="--", marker="D", ms=3.5, label="Mean tail slope err", zorder=6)
    ax4_r.set_ylim(0.0, 1.42)
    ax4_r.set_ylabel(r"Tail slope error", fontsize=8.2, labelpad=3.5)
    ax4_r.tick_params(labelsize=7.5)
    ax4_r.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), frameon=True,
                 facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.3, handlelength=1.25, borderpad=0.20)
    ax4.set_title(r"(d) 7-Model Raw 10-Region Dist.", loc="left", fontsize=9.0, pad=28)

    save_and_verify_vector(fig, "fig9")


def main() -> None:
    print("Building all 9 full-width 100%-vector figures (imgs=0)...")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_fig7()
    build_fig8()
    build_fig9()
    print("All 9 figures built, verified (imgs=0), and synced cleanly.")


if __name__ == "__main__":
    main()
