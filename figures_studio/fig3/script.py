from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=11.0, title_font=11.5, tick_font=10.3, legend_font=10.0)
    df = pd.read_csv(HERE / "plot_data.csv")
    t = df["time"].to_numpy()

    fig = plt.figure(figsize=(6.05, 6.45))
    gs = GridSpec(2, 1, figure=fig, hspace=0.88)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    fig.subplots_adjust(left=0.14, right=0.86, top=0.86, bottom=0.09)

    style_axes(ax)
    ax.plot(t, df["mean_I_const_local"], color=OI["blue"], lw=2.0, label="Const. Local")
    ax.plot(t, df["mean_I_const_gauss"], color=OI["green"], lw=2.0, label="Const. Gauss.")
    ax.plot(t, df["mean_I_const_lap"], color=OI["vermilion"], lw=2.0, label="Const. Lap.")
    ax.plot(t, df["mean_I_var_local"], color=OI["blue"], lw=2.0, ls="--", label="Var. Local")
    ax.plot(t, df["mean_I_var_gauss"], color=OI["green"], lw=2.0, ls="--", label="Var. Gauss.")
    ax.plot(t, df["mean_I_var_lap"], color=OI["vermilion"], lw=2.0, ls="--", label="Var. Lap.")
    ax.set_xlim(0.0, 12.0)
    ax.set_xlabel(r"Dimensionless time $t$")
    ax.set_ylabel(r"Mean infected $\bar{I}(t)$")
    style_axes(ax)
    place_panel_top_legend(ax, ncol=3, fontsize=9.8, pad=6.0, title_above=True, columnspacing=0.85, handlelength=1.4)
    ax.set_title(r"(a) Reconciled 1D 3-Operator Trajectories ($N=128$)", loc="left", pad=54)

    style_axes(ax2)
    dlg = df["did_local_minus_gauss"].to_numpy()
    dgl = df["did_gauss_minus_laplace"].to_numpy()
    cum_lg = np.array([float(np.trapezoid(dlg[: i + 1], t[: i + 1])) for i in range(len(t))])
    cum_gl = np.array([float(np.trapezoid(dgl[: i + 1], t[: i + 1])) for i in range(len(t))])

    l1, = ax2.plot(t, dlg * 1e3, color=OI["blue"], lw=2.1, label=r"Inst. $\delta_{\mathrm{loc},G}(t)$ ($\times 10^{-3}$)")
    l2, = ax2.plot(t, dgl * 1e3, color=OI["vermilion"], lw=2.1, ls="--", label=r"Inst. $\delta_{G,L}(t)$ ($\times 10^{-3}$)")
    ax2.axhline(0.0, color=OI["black"], ls=":", lw=1.0, alpha=0.8)
    ax2.set_xlim(0.0, 12.0)
    # Exact matched 1:11 zero baseline ratio: (-0.35, 3.85) vs (-1.0, 11.0)
    ax2.set_ylim(-0.35, 3.85)
    ax2.set_xlabel(r"Dimensionless time $t$")
    ax2.set_ylabel(r"Instantaneous DiD ($\times 10^{-3}$)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3, = ax2_r.plot(t, cum_lg * 1e3, color=OI["sky"], lw=1.9, ls="-.", label=r"Cumul. $\mathcal{C}_{\mathrm{loc},G}(t)$ ($\times 10^{-3}$)")
    l4, = ax2_r.plot(t, cum_gl * 1e3, color=OI["orange"], lw=1.9, ls="-.", label=r"Cumul. $\mathcal{C}_{G,L}(t)$ ($\times 10^{-3}$)")
    ax2_r.set_ylim(-1.0, 11.0)
    ax2_r.set_ylabel(r"Cumulative DiD ($\times 10^{-3}$)")

    lines = [l1, l2, l3, l4]
    place_panel_top_legend(ax2, handles=lines, labels=[ln.get_label() for ln in lines],
                           ncol=2, fontsize=9.6, pad=6.0, title_above=True, columnspacing=0.75, handlelength=1.4)
    ax2.set_title(r"(b) Sign-Reversing Instantaneous & Cumulative DiD", loc="left", pad=54)

    export_figure(
        fig, HERE, "fig3",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig3.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="1D Regime B trajectories and sign-reversing instantaneous vs cumulative DiD with external per-panel top legends.",
    )


if __name__ == "__main__":
    main()
