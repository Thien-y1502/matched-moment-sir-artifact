from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
RESULTS = PAPER_DIR / "experiments" / "results"
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.2, legend_font=9.0)
    npz = np.load(RESULTS / "2d_snapshots_n64.npz")
    df_spec = pd.read_csv(HERE / "plot_data.csv")

    f_loc = npz["I_final_variable_local"]
    f_g = npz["I_final_variable_gaussian"]
    f_l = npz["I_final_variable_laplace"]
    vmax = float(max(f_loc.max(), f_g.max(), f_l.max()))
    vmin = float(min(f_loc.min(), f_g.min(), f_l.min()))

    fig = plt.figure(figsize=(11.4, 3.85))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.0, 1.0, 1.0, 0.06, 0.25, 1.50], wspace=0.28,
                          left=0.06, right=0.98, bottom=0.16, top=0.79)

    titles = [r"(a) 2D Variable Local", r"(b) 2D Variable Gaussian", r"(c) 2D Variable Laplace"]
    for j, (arr, tlt) in enumerate(zip([f_loc, f_g, f_l], titles)):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(arr.T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=vmin, vmax=vmax)
        ax.scatter([0.67], [0.67], marker="+", s=65, color="white", linewidths=1.5)
        ax.set_xlabel(r"$x$")
        if j == 0:
            ax.set_ylabel(r"$y$")
        else:
            ax.set_yticklabels([])
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_title(tlt, pad=10)

    cax = fig.add_subplot(gs[0, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$I(x,y,12)$")

    ax4 = fig.add_subplot(gs[0, 5])
    style_axes(ax4)
    kr = df_spec["k_radial"].to_numpy()
    m = kr <= 22
    ax4.semilogy(kr[m], df_spec["energy_var_local"].to_numpy()[m], color=OI["blue"], lw=2.0, ls="-.", marker="^", ms=4.5, label="Local")
    ax4.semilogy(kr[m], df_spec["energy_var_gauss"].to_numpy()[m], color=OI["green"], lw=2.0, marker="o", ms=4.2, label="2D Gauss.")
    ax4.semilogy(kr[m], df_spec["energy_var_laplace"].to_numpy()[m], color=OI["vermilion"], lw=2.0, ls="--", marker="s", ms=4.0, label="2D Lap.")
    ax4.set_xlim(0, 22.5)
    ax4.set_ylim(1e-23, 1e-2)
    ax4.set_xlabel(r"Radial wavenumber $k_r$")
    ax4.set_ylabel(r"Mean Fourier energy $E(k_r,12)$")
    ax4.set_title(r"(d) 2D Radial Spectral Energy", pad=28)
    ax4.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=True,
        columnspacing=0.8,
        handlelength=1.6,
        fontsize=8.8,
    )

    export_figure(
        fig, HERE, "fig5",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
        source_csvs=[HERE / "plot_data.csv", RESULTS / "2d_snapshots_n64.npz"],
        preset="springer_snjnl",
        notes="2D variable-order infected density snapshots and radial Fourier spectral decay with external top legend.",
    )


if __name__ == "__main__":
    main()
