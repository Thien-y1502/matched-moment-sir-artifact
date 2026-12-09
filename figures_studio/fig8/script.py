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

from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, export_figure, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.2, legend_font=8.9)
    npz = np.load(RESULTS / "2d_anisotropic_snapshots_n64.npz")
    df_spec = pd.read_csv(RESULTS / "2d_anisotropic_radial_spectrum_n64.csv")
    df_int = pd.read_csv(RESULTS / "2d_anisotropic_interactions.csv").sort_values("n_grid")

    beta = npz["beta_field"]
    inf_lap = npz["I_final_variable_laplace"]

    fig = plt.figure(figsize=(10.8, 8.25))
    gs = fig.add_gridspec(2, 2, wspace=0.30, hspace=0.58, left=0.08, right=0.95, bottom=0.08, top=0.90)

    # (a) Anisotropic urban corridor + 3 suburban districts beta(x,y)
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(beta.T, origin="lower", extent=[0, 1, 0, 1], cmap="YlOrRd")
    ax1.scatter([0.62], [0.58], marker="*", s=110, color=OI["blue"], edgecolor="white", lw=0.8, label="Urban corridor")
    ax1.scatter([0.24, 0.78, 0.42], [0.72, 0.22, 0.35], marker="o", s=45, color=OI["green"], edgecolor="white", lw=0.8, label="Suburban nodes")
    ax1.set_xticks([0.0, 0.5, 1.0])
    ax1.set_yticks([0.0, 0.5, 1.0])
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$y$")
    ax1.set_title(r"(a) Anisotropic $\beta(x,y)$: Corridor & Nodes", pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=8.6)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
    cb1.set_label(r"Transmission rate $\beta(x,y)$")

    # (b) Variable-order Laplace infected density I(x,y,12)
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(inf_lap.T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    ax2.scatter([0.62], [0.58], marker="+", s=70, color="white", lw=1.5)
    ax2.set_xticks([0.0, 0.5, 1.0])
    ax2.set_yticks([0.0, 0.5, 1.0])
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(r"$y$")
    ax2.set_title(r"(b) Variable-Order Laplace $I(x,y,12)$ ($64\times 64$)", pad=12)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
    cb2.set_label(r"Infected density $I(x,y,12)$")

    # (c) Anisotropic directional spectral energy E_perp vs E_par
    ax3 = fig.add_subplot(gs[1, 0])
    style_axes(ax3)
    kr = df_spec["k_radial"].to_numpy()
    m = kr <= 18
    ax3.semilogy(kr[m], df_spec["energy_perp_variable_local"].to_numpy()[m], color=OI["blue"], lw=2.0, marker="^", ms=4.5, label=r"$E_\perp$ Local")
    ax3.semilogy(kr[m], df_spec["energy_perp_variable_laplace"].to_numpy()[m], color=OI["vermilion"], lw=2.0, ls="--", marker="s", ms=4.0, label=r"$E_\perp$ Laplace")
    ax3.semilogy(kr[m], df_spec["energy_par_variable_local"].to_numpy()[m], color=OI["sky"], lw=1.8, ls="-.", marker="o", ms=3.8, label=r"$E_\parallel$ Local")
    ax3.semilogy(kr[m], df_spec["energy_par_variable_laplace"].to_numpy()[m], color=OI["green"], lw=1.8, ls=":", marker="D", ms=3.6, label=r"$E_\parallel$ Laplace")
    ax3.set_xlim(0.5, 18.5)
    ax3.set_ylim(1e-18, 1e-2)
    ax3.set_xlabel(r"Radial wavenumber $k_r$")
    ax3.set_ylabel(r"Directional Fourier energy")
    ax3.set_title(r"(c) Cross- vs. Along-Corridor Spectrum ($64^2$)", pad=42)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=True, ncol=2, fontsize=8.6)
    add_clean_lateral_callout(
        ax3,
        xy=(6.0, float(df_spec.loc[df_spec["k_radial"] == 6, "energy_perp_variable_laplace"].iloc[0])),
        xytext=(10.2, 2e-4),
        text=r"$E_\perp / E_\parallel = 1.89\to 1.78$",
        color=OI["black"],
        side="right",
        shrinkB=5.5,
        fontsize=8.6,
        bold=False,
    )

    # (d) Resolution stability across 32x32 .. 96x96
    ax4 = fig.add_subplot(gs[1, 1])
    style_axes(ax4)
    ng = df_int["n_grid"].to_numpy()
    ax4.plot(ng, df_int["rel_pct_local_minus_gauss"], color=OI["blue"], lw=2.1, marker="o", ms=5.5,
             label=r"$\mathcal{I}_{\mathcal{B}}(\mathrm{loc},G)$")
    ax4.plot(ng, df_int["rel_pct_gauss_minus_laplace"], color=OI["green"], lw=2.1, ls="--", marker="^", ms=5.5,
             label=r"$\mathcal{I}_{\mathcal{B}}(G,L)$")
    ax4.plot(ng, df_int["rel_pct_local_minus_laplace"], color=OI["vermilion"], lw=2.2, ls="-.", marker="s", ms=5.2,
             label=r"Total $\mathcal{I}_{\mathcal{B}}(\mathrm{loc},L)$")
    ax4.set_xticks(ng)
    ax4.set_xticklabels([rf"${n}\times {n}$" for n in ng])
    ax4.set_ylim(0.05, 0.85)
    ax4.set_xlabel(r"2D torus resolution $n \times n$")
    ax4.set_ylabel(r"Relative step interaction (%)")
    ax4.set_title(r"(d) Anisotropic Grid Convergence ($32^2$ to $96^2$)", pad=42)
    ax4.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, columnspacing=0.9, fontsize=8.6)
    add_clean_lateral_callout(
        ax4,
        xy=(64.0, float(df_int.loc[df_int["n_grid"] == 64, "rel_pct_local_minus_laplace"].iloc[0])),
        xytext=(58.0, 0.34),
        text=r"$+0.644\%\ (64^2)\to +0.649\%\ (96^2)$" + "\n" + r"$\leq 0.044\%$ spectral error",
        color=OI["vermilion"],
        side="right",
        shrinkB=5.5,
        fontsize=8.6,
        bold=False,
    )

    export_figure(
        fig, HERE, "fig8",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig8.pdf",
        source_csvs=[
            RESULTS / "2d_anisotropic_snapshots_n64.npz",
            RESULTS / "2d_anisotropic_radial_spectrum_n64.csv",
            RESULTS / "2d_anisotropic_interactions.csv",
        ],
        preset="springer_snjnl",
        notes="2D anisotropic urban-suburban torus snapshots, directional spectra, and 32x32..96x96 grid convergence with external top legends.",
    )


if __name__ == "__main__":
    main()
