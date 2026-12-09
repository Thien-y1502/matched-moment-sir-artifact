from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
RESULTS = PAPER_DIR / "experiments" / "results"
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.0, legend_font=8.6)
    df1d = pd.read_csv(RESULTS / "1d_unified_interactions.csv")
    df1b = df1d[df1d["regime"] == "Regime_B_C005"].sort_values("nx")
    df2d = pd.read_csv(RESULTS / "2d_unified_interactions.csv").sort_values("n_grid")
    df_dt = pd.read_csv(HERE / "plot_data.csv")

    fig = plt.figure(figsize=(6.75, 6.45))
    gs = GridSpec(2, 1, figure=fig, hspace=0.72)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.12, right=0.88, top=0.88, bottom=0.09)

    style_axes(ax)
    l1, = ax.plot(df1b["nx"], -df1b["rel_pct_gauss_minus_local"], color=OI["blue"], lw=2.1, marker="o", ms=5.5,
                  label=r"1D Reg. B: $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},G)$")
    l2, = ax.plot(df1b["nx"], df1b["rel_pct_gauss_minus_laplace"], color=OI["vermilion"], lw=2.1, ls="--", marker="s", ms=5.2,
                  label=r"1D Reg. B: $\mathcal{I}_{\mathcal{B}}(G,L)$")
    ax.set_ylim(0.15, 0.55)
    ax.set_xlabel(r"Spatial resolution ($N$ for 1D; $2n$ for 2D)")
    ax.set_ylabel(r"1D Interaction (%)")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_visible(False)
    l3, = ax_r.plot(2 * df2d["n_grid"], df2d["rel_pct_local_minus_gauss"], color=OI["green"], lw=2.1, ls="-.", marker="^", ms=5.8,
                    label=r"2D ($2n$): $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},G)$")
    l4, = ax_r.plot(2 * df2d["n_grid"], df2d["rel_pct_gauss_minus_laplace"], color=OI["purple"], lw=2.1, ls=":", marker="D", ms=5.0,
                    label=r"2D ($2n$): $\mathcal{I}_{\mathcal{B}}(G,L)$")
    ax_r.set_ylim(1.0, 3.65)
    ax_r.set_ylabel(r"2D Interaction (%)")

    lines = [l1, l2, l3, l4]
    place_panel_top_legend(ax, handles=lines, labels=[ln.get_label() for ln in lines],
                           ncol=2, fontsize=8.5, pad=6.0, title_above=True)
    ax.set_title(r"(a) Spatial Grid Stability Across 1D & 2D", loc="left", pad=48)

    style_axes(ax2)
    ax2.plot(df_dt["param"], df_dt["rel_pct_loc_gauss"], color=OI["blue"], lw=2.1, marker="o", ms=5.5,
             label=r"$\mathcal{I}_{\mathcal{B}}(\mathrm{loc},G)$ (%)")
    ax2.plot(df_dt["param"], df_dt["rel_pct_gauss_lap"], color=OI["vermilion"], lw=2.1, ls="--", marker="s", ms=5.2,
             label=r"$\mathcal{I}_{\mathcal{B}}(G,L)$ (%)")
    ax2.set_xlim(0.064, 0.004)
    ax2.set_ylim(0.20, 0.50)
    ax2.set_xlabel(r"Temporal step size $\tau$ (refined left to right)")
    ax2.set_ylabel(r"Interaction at $N=128$ (%)")

    # Place invariants box strictly inside the open middle band (y in [0.29, 0.42]) between the two curves!
    inv_txt = (
        "Invariants across all runs:\n"
        r"$\bullet\ \min(S,I,R) = 0.0$ (exact M-matrix)" + "\n"
        r"$\bullet\ \|\mathbf{1}^\top L_{\mathrm{op}}\|_\infty \leq 1.8\times 10^{-15}$" + "\n"
        r"$\bullet$ Integer ODE check: $5.33\times 10^{-6}$"
    )
    ax2.text(0.046, 0.355, inv_txt, ha="left", va="center", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f3f5f8", edgecolor=OI["slate"], lw=0.85))

    place_panel_top_legend(ax2, ncol=2, fontsize=8.6, pad=6.0, title_above=True)
    ax2.set_title(r"(b) Temporal Refinement & Positivity ($N=128$)", loc="left", pad=30)

    export_figure(
        fig, HERE, "fig7",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig7.pdf",
        source_csvs=[HERE / "plot_data.csv", RESULTS / "1d_unified_interactions.csv", RESULTS / "2d_unified_interactions.csv"],
        preset="springer_snjnl",
        notes="1D and 2D spatial grid convergence and temporal step-refinement stability with external top legends.",
    )


if __name__ == "__main__":
    main()
