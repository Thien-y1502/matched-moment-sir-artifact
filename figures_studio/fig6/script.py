from pathlib import Path
import sys
import numpy as np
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
    df_bar = pd.read_csv(HERE / "plot_data.csv")
    df_ts = pd.read_csv(RESULTS / "2d_timeseries_n64.csv")

    fig = plt.figure(figsize=(6.75, 6.75))
    gs = GridSpec(2, 1, figure=fig, hspace=0.78)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.12, right=0.88, top=0.87, bottom=0.09)

    style_axes(ax, grid=None)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    x = np.arange(len(df_bar))
    w = 0.24
    b1 = ax.bar(x - w, df_bar["loc_gauss_pct"], width=w, color=OI["blue"], label=r"$\mathcal{I}_{\mathcal{B}}(\mathrm{loc},G)$")
    b2 = ax.bar(x, df_bar["gauss_lap_pct"], width=w, color=OI["green"], label=r"$\mathcal{I}_{\mathcal{B}}(G,L)$")
    b3 = ax.bar(x + w, df_bar["loc_lap_pct"], width=w, color=OI["vermilion"], label=r"Total $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)$")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.08, f"{h:.2f}%",
                    ha="center", va="bottom", fontsize=8.6)

    ax.set_xticks(x)
    ax.set_xticklabels(["1D Regime A ($N=128$)", "1D Regime B ($N=128$)", r"2D Torus ($64\times 64$)"])
    ax.set_ylim(0.0, 5.25)
    ax.set_ylabel(r"Relative step interaction (%)")
    place_panel_top_legend(ax, ncol=3, fontsize=8.6, pad=6.0, title_above=True)
    ax.set_title(r"(a) Unified 3-Operator Step Interactions", loc="left", pad=30)

    style_axes(ax2)
    t = df_ts["time"].to_numpy()
    dlg = df_ts["delta_local_minus_gauss"].to_numpy()
    dgl = df_ts["delta_gauss_minus_laplace"].to_numpy()
    cum_lg = np.array([float(np.trapezoid(dlg[: i + 1], t[: i + 1])) for i in range(len(t))])
    cum_gl = np.array([float(np.trapezoid(dgl[: i + 1], t[: i + 1])) for i in range(len(t))])

    l1, = ax2.plot(t, dlg * 1e3, color=OI["blue"], lw=2.1, label=r"2D $\delta_{\mathrm{loc},G}(t)$ ($\times 10^{-3}$)")
    l2, = ax2.plot(t, dgl * 1e3, color=OI["vermilion"], lw=2.1, ls="--", label=r"2D $\delta_{G,L}(t)$ ($\times 10^{-3}$)")
    ax2.axhline(0.0, color=OI["black"], ls=":", lw=1.0, alpha=0.8)
    ax2.set_xlim(0.0, 12.0)
    # Exact matched 1:22 zero ratio: (-0.20, 4.20) vs (-1.10, 23.10)
    ax2.set_ylim(-0.20, 4.20)
    ax2.set_xlabel(r"Dimensionless time $t$")
    ax2.set_ylabel(r"2D Instantaneous DiD ($\times 10^{-3}$)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3, = ax2_r.plot(t, cum_lg * 1e3, color=OI["sky"], lw=1.9, ls="-.", label=r"2D Cumul. $\mathcal{C}_{\mathrm{loc},G}$ ($\times 10^{-3}$)")
    l4, = ax2_r.plot(t, cum_gl * 1e3, color=OI["orange"], lw=1.9, ls="-.", label=r"2D Cumul. $\mathcal{C}_{G,L}$ ($\times 10^{-3}$)")
    ax2_r.set_ylim(-1.10, 23.10)
    ax2_r.set_ylabel(r"2D Cumulative DiD ($\times 10^{-3}$)")

    lines = [l1, l2, l3, l4]
    place_panel_top_legend(ax2, handles=lines, labels=[ln.get_label() for ln in lines],
                           ncol=2, fontsize=8.5, pad=6.0, title_above=True)
    ax2.set_title(r"(b) 2D $64\times 64$ Instantaneous & Cumulative DiD", loc="left", pad=48)

    export_figure(
        fig, HERE, "fig6",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig6.pdf",
        source_csvs=[HERE / "plot_data.csv", RESULTS / "2d_timeseries_n64.csv"],
        preset="springer_snjnl",
        notes="Unified 3-operator step interaction hierarchy and 2D 64x64 instantaneous/cumulative DiD with external legends.",
    )


if __name__ == "__main__":
    main()
