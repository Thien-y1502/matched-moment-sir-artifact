from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import apply_style, export_figure  # noqa: E402


def draw_heatmap(ax, piv: pd.DataFrame, xlabel: str, ylabel: str, title: str, vmax: float):
    im = ax.imshow(piv.values, aspect="auto", origin="lower", cmap="YlGnBu", vmin=0.0, vmax=vmax)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{v:g}" for v in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{v:g}" for v in piv.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = float(piv.values[i, j])
            txt_color = "white" if val >= 0.56 * vmax else "black"
            ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color=txt_color, fontsize=9.0, fontweight="bold")
    return im


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.2, legend_font=9.0)
    df = pd.read_csv(HERE / "plot_data.csv")
    df_a = df[df["sweep"] == "het_x_amp"]
    df_b = df[df["sweep"] == "sigma_x_wr"]
    piv_a = df_a.pivot(index="p2", columns="p1", values="rel_pct_loc_lap").sort_index().sort_index(axis=1)
    piv_b = df_b.pivot(index="p2", columns="p1", values="rel_pct_loc_lap").sort_index().sort_index(axis=1)
    vmax = float(max(piv_a.values.max(), piv_b.values.max()))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.85))
    fig.subplots_adjust(wspace=0.33, bottom=0.16, top=0.89, left=0.08, right=0.93)

    im1 = draw_heatmap(
        axes[0], piv_a,
        r"Transmission heterogeneity $a_\beta$",
        r"Caputo modulation amplitude $\Delta\alpha$",
        r"(a) Interaction (%) over $a_\beta \times \Delta\alpha$ ($\sigma=0.14$, $w_r=0.035$)",
        vmax,
    )
    cb1 = fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.03)
    cb1.set_label(r"Relative $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)$ (%)")

    im2 = draw_heatmap(
        axes[1], piv_b,
        r"Dispersal width $\sigma$",
        r"Transmission hotspot width $w_r$",
        r"(b) Interaction (%) over $\sigma \times w_r$ ($a_\beta=2.5$, $\Delta\alpha=0.24$)",
        vmax,
    )
    cb2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.03)
    cb2.set_label(r"Relative $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)$ (%)")

    export_figure(
        fig, HERE, "fig4",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="1D multi-regime amplification phase maps (non-monotone resonance ridge).",
    )


if __name__ == "__main__":
    main()
