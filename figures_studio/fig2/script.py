from pathlib import Path
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import (  # noqa: E402
    OI,
    add_clean_lateral_callout,
    apply_style,
    export_figure,
    place_top_legend,
    style_axes,
)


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
    else:
        lo, hi = max(dx * 0.02, 1e-8), max(1.0, 8.0 * sigma)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if float(np.sum(raw(mid, "laplace") * dist ** 2)) < m2_target:
                lo = mid
            else:
                hi = mid
        w = raw(0.5 * (lo + hi), "laplace")
    m2 = float(np.sum(w * dist ** 2))
    m4 = float(np.sum(w * dist ** 4))
    return dist, w, m2, m4


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=9.0)
    df = pd.read_csv(HERE / "plot_data.csv")
    d_S = 2.0
    nx = 128
    sigma = 0.08
    dist_g, w_g, m2_g, m4_g = kernel_weights_1d(nx, sigma, "gaussian")
    dist_l, w_l, m2_l, m4_l = kernel_weights_1d(nx, sigma, "laplace")
    m4_loc = m2_g * (1.0 / nx) ** 2

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.15))
    fig.subplots_adjust(wspace=0.30, bottom=0.17, top=0.77, left=0.06, right=0.985)

    # Panel (a): Matched-m2 spatial kernel weights
    ax = axes[0]
    style_axes(ax)
    mask = np.abs(dist_g) <= 0.305
    h_loc = ax.axvline(
        0.0,
        color=OI["blue"],
        ls="-.",
        lw=1.9,
        label=rf"Local stencil ($m_4^{{\mathrm{{loc}}}}={m4_loc:.2e}$)",
    )
    h_g, = ax.plot(
        dist_g[mask],
        w_g[mask],
        color=OI["green"],
        lw=2.1,
        marker="o",
        ms=3.6,
        markevery=5,
        label=rf"Gaussian ($\sigma=0.08$, $m_4={m4_g:.2e}$)",
    )
    h_l, = ax.plot(
        dist_l[mask],
        w_l[mask],
        color=OI["vermilion"],
        lw=2.1,
        ls="--",
        marker="s",
        ms=3.4,
        markevery=5,
        label=rf"Laplace ($b_N=0.0568$, $m_4={m4_l:.2e}$)",
    )
    ax.set_xlim(-0.31, 0.31)
    ax.set_ylim(-0.002, 0.084)
    ax.set_xlabel(r"Spatial displacement $rh$")
    ax.set_ylabel(r"Normalized discrete kernel weight $w_r^K$")
    ax.set_title(r"(a) Matched-$m_2$ Weights ($N=128$)")

    # Panel (b): Full discrete Fourier symbols (q <= 24)
    ax2 = axes[1]
    style_axes(ax2)
    q = df["mode_q"].to_numpy()
    lam_loc = d_S * df["lambda_local"].to_numpy()
    lam_g = d_S * df["lambda_gaussian"].to_numpy()
    lam_l = d_S * df["lambda_laplace"].to_numpy()
    m25 = q <= 24
    ax2.plot(q[m25], lam_loc[m25], color=OI["blue"], lw=2.0, ls="-.", marker="^", ms=4.4)
    ax2.plot(q[m25], lam_g[m25], color=OI["green"], lw=2.0, marker="o", ms=4.0)
    ax2.plot(q[m25], lam_l[m25], color=OI["vermilion"], lw=2.0, ls="--", marker="s", ms=3.8)
    ax2.axvline(6, color=OI["black"], ls=":", lw=1.0, alpha=0.7)
    ax2.set_xlim(-0.5, 25.0)
    ax2.set_ylim(-20.2, 1.3)
    ax2.set_xlabel(r"Fourier wavenumber index $q$")
    ax2.set_ylabel(r"Operator symbol $d_S\lambda_{\mathrm{op}}(q)$")
    ax2.set_title(r"(b) Discrete Symbols ($q \leq 24$)")

    # Panel (c): Dedicated low-to-mid zoom panel (replaces inset_axes)
    ax3 = axes[2]
    style_axes(ax3)
    m8 = q <= 8
    ax3.plot(q[m8], lam_loc[m8], color=OI["blue"], lw=2.0, ls="-.", marker="^", ms=4.6)
    ax3.plot(q[m8], lam_g[m8], color=OI["green"], lw=2.0, marker="o", ms=4.2)
    ax3.plot(q[m8], lam_l[m8], color=OI["vermilion"], lw=2.0, ls="--", marker="s", ms=4.0)
    ax3.axvline(6, color=OI["black"], ls=":", lw=1.0, alpha=0.7)
    ax3.set_xlim(-0.3, 8.4)
    ax3.set_ylim(-16.5, 0.8)
    ax3.set_xlabel(r"Fourier wavenumber index $q$")
    ax3.set_ylabel(r"Operator symbol $d_S\lambda_{\mathrm{op}}(q)$")
    ax3.set_title(r"(c) Low-to-Mid Zoom ($q \leq 8$)")

    gap6 = d_S * float(df.loc[df["mode_q"] == 6, "gap_gauss_minus_laplace"].iloc[0])
    y_g6 = float(lam_g[df["mode_q"] == 6][0])
    add_clean_lateral_callout(
        ax3,
        xy=(6.0, y_g6),
        xytext=(3.9, -11.4),
        text=rf"$\Delta\lambda(6)={abs(gap6):.3f}$",
        color=OI["black"],
        side="left",
        shrinkB=5.5,
        fontsize=8.8,
        bold=False,
    )

    place_top_legend(
        fig,
        handles=[h_loc, h_g, h_l],
        labels=[h_loc.get_label(), h_g.get_label(), h_l.get_label()],
        ncol=3,
        y=0.98,
        fontsize=9.0,
        top_margin=0.77,
    )

    export_figure(
        fig, HERE, "fig2",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig2.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="1D matched-m2 kernel profiles, full Fourier symbols, and dedicated q<=8 zoom panel with external top legend (cmr10).",
    )


if __name__ == "__main__":
    main()
