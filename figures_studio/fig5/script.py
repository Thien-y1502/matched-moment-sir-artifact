from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
RESULTS = PAPER_DIR / "experiments" / "results"
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.6, title_font=10.1, tick_font=9.0, legend_font=8.5)
    npz = np.load(RESULTS / "2d_snapshots_n64.npz")
    df_spec = pd.read_csv(HERE / "plot_data.csv")

    f_loc = npz["I_final_variable_local"]
    f_g = npz["I_final_variable_gaussian"]
    f_l = npz["I_final_variable_laplace"]
    vmax = float(max(f_loc.max(), f_g.max(), f_l.max()))
    vmin = float(min(f_loc.min(), f_g.min(), f_l.min()))

    fig = plt.figure(figsize=(6.75, 6.35))
    gs = GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.52)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.10, right=0.84, top=0.90, bottom=0.09)
    pos1 = ax1.get_position()
    cax = fig.add_axes([pos1.x1 + 0.018, pos1.y0, 0.022, pos1.height])

    titles = [r"(a) 2D Variable Local", r"(b) 2D Variable Gaussian", r"(c) 2D Variable Laplace"]
    for j, (ax, arr, tlt) in enumerate(zip([ax0, ax1, ax2], [f_loc, f_g, f_l], titles)):
        im = ax.imshow(arr.T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax.scatter([0.67], [0.67], marker="+", s=68, color="white", linewidths=1.5, label="Risk center")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_title(tlt, loc="left", pad=28)

    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$I(x,y,12)$")
    h_cross = [Line2D([0], [0], marker="+", color="#334155", markeredgewidth=1.8, markersize=7, lw=0, label=r"Risk center $(0.67,0.67)$")]
    place_panel_top_legend(ax0, handles=h_cross, labels=[h_cross[0].get_label()], ncol=1, fontsize=8.5, pad=6.0, title_above=True)
    ax0.set_title(r"(a) 2D Variable Local", loc="left", pad=28)
    ax1.set_title(r"(b) 2D Variable Gaussian", loc="left", pad=28)

    style_axes(ax3)
    kr = df_spec["k_radial"].to_numpy()
    m = kr <= 22
    ax3.semilogy(kr[m], df_spec["energy_var_local"].to_numpy()[m], color=OI["blue"], lw=2.0, ls="-.", marker="^", ms=4.5, label="Local")
    ax3.semilogy(kr[m], df_spec["energy_var_gauss"].to_numpy()[m], color=OI["green"], lw=2.0, marker="o", ms=4.2, label="2D Gauss.")
    ax3.semilogy(kr[m], df_spec["energy_var_laplace"].to_numpy()[m], color=OI["vermilion"], lw=2.0, ls="--", marker="s", ms=4.0, label="2D Lap.")
    ax3.set_xlim(-0.5, 23.5)
    ax3.set_ylim(1e-24, 1e-1)
    ax3.set_xlabel(r"Radial wavenumber $k_r$")
    ax3.set_ylabel(r"Fourier energy $E(k_r,12)$")
    place_panel_top_legend(ax3, ncol=3, fontsize=8.5, pad=6.0, title_above=True)
    ax2.set_title(r"(c) 2D Variable Laplace", loc="left", pad=28)
    ax3.set_title(r"(d) Radial Spectral Energy", loc="left", pad=28)

    export_figure(
        fig, HERE, "fig5",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
        source_csvs=[HERE / "plot_data.csv", RESULTS / "2d_snapshots_n64.npz"],
        preset="springer_snjnl",
        notes="2D variable-order infected density snapshots and radial Fourier spectral decay with external top legend.",
    )


if __name__ == "__main__":
    main()
