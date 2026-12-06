"""Extended Data Fig. 6: lambda_BMI penalty sweep on PBMC (L-curve, elbow plot, CD8 T-cell kNN retention and
cluster purity at full and 5% CD8 retention).

Input: the sweep table written by ``original_analysis/pbmc/render_bv_lambda_sweep.py``
(<work_dir>/original_analysis/pbmc/results/lambda_sweep/lambda_sweep_results.csv). This script only redraws it: means
and standard errors over seeds per lambda_BMI. The chosen value (4,000) and the elbow band (2,000-8,000) are fixed
here; the scVI baseline (lambda_BMI = 0) is a dotted line with a star at the left edge of the log axis.
Output: <figures_dir>/ed_lambda_sweep.{pdf,png}. Run: python analysis/figures/ed_lambda_sweep.py (not run by run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import style as S  # noqa: E402

CSV = P.out("original_analysis/pbmc") / "results/lambda_sweep/lambda_sweep_results.csv"
CHOSEN = 4000
ELBOW_FILL = "#d8f2e6"
CHOSEN_COL = "#c73535"


def agg_seeds(sub):
    """Mean and standard error over seeds of reconstruction loss, BMI penalty, CD8 kNN retention and CD8 cluster
    purity, per lambda_BMI."""
    sem = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0  # noqa: E731
    return sub.groupby("lambda_bmi", as_index=False).agg(
        recon_mean=("recon_loss", "mean"), recon_sem=("recon_loss", sem),
        bmi_mean=("bmi_penalty", "mean"), bmi_sem=("bmi_penalty", sem),
        knn_mean=("knn_cd8_retention", "mean"), knn_sem=("knn_cd8_retention", sem),
        pur_mean=("cd8_cluster_purity", "mean"), pur_sem=("cd8_cluster_purity", sem),
    ).sort_values("lambda_bmi")


def main():
    """Draw panels a-d from the sweep table (full data and 5% CD8 retention)."""
    df = pd.read_csv(CSV)
    if "seed" not in df.columns:
        df["seed"] = 0
    agg100 = agg_seeds(df[df.keep_tag == "keep100"])
    agg005 = agg_seeds(df[df.keep_tag == "keep005"])
    agg100_pos = agg100[agg100.lambda_bmi > 0].copy()
    agg005_pos = agg005[agg005.lambda_bmi > 0].copy()

    fig = S.figure(128.0)
    X0, X1, W, Y0, Y1, H = 16.0, 104.0, 70.0, 11.0, 72.0, 44.0

    # (a) L-curve
    S.letter(fig, 1.5, 2.5, "a")
    ax_a = S.ax_mm(fig, X0, Y0, W, H)
    ax_a.grid(axis="y", color=S.GRID, lw=0.4, zorder=0)
    ax_a.errorbar(agg100_pos["recon_mean"], agg100_pos["bmi_mean"], xerr=agg100_pos["recon_sem"],
                  yerr=agg100_pos["bmi_sem"], fmt="o", color=S.BLUE, ms=3.4, mfc=S.BLUE, mec=S.SURF, mew=0.4,
                  elinewidth=0.65, capsize=1.5, capthick=0.55, zorder=3)
    ch = agg100_pos[agg100_pos.lambda_bmi == CHOSEN].iloc[0]
    ax_a.plot(ch["recon_mean"], ch["bmi_mean"], "o", ms=7.2, mfc="none", mec=CHOSEN_COL, mew=1.1, zorder=5)
    ax_a.annotate(r"$\lambda = 4{,}000$" + "\n(chosen)", xy=(ch["recon_mean"], ch["bmi_mean"]),
                  xytext=(ch["recon_mean"] + 3.2, ch["bmi_mean"] * 1.95), fontsize=S.FS_SMALL, fontweight="bold",
                  color=CHOSEN_COL, ha="left", va="bottom",
                  arrowprops=dict(arrowstyle="->", color=CHOSEN_COL, lw=0.75, shrinkA=1, shrinkB=4,
                                  connectionstyle="arc3,rad=-0.15"), zorder=6)
    offsets = {100: (5, -2, "left", "center"), 500: (6, 2, "left", "bottom"), 1000: (7, 2, "left", "bottom"),
               2000: (7, 3, "left", "bottom"), 8000: (4, -13, "left", "top"), 64000: (0, 7, "center", "bottom")}
    for lam, (dx, dy, ha, va) in offsets.items():
        row = agg100_pos[agg100_pos.lambda_bmi == lam]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        kw = dict(arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=0.45, shrinkA=1, shrinkB=2)) if lam == 8000 else {}
        ax_a.annotate(f"{lam:,}", xy=(r["recon_mean"], r["bmi_mean"]), xytext=(dx, dy), textcoords="offset points",
                      fontsize=5.8, color=S.INK2, ha=ha, va=va, **kw)
    ax_a.set_yscale("log")
    ax_a.set_xlim(665, 713)
    ax_a.set_ylim(1.5e-3, 5.5e-2)
    ax_a.set_xlabel("Reconstruction loss")
    ax_a.set_ylabel("BMI penalty")
    ax_a.set_title("L-curve: reconstruction versus BMI trade-off", loc="left", pad=4, fontweight="bold")

    # (b) dual-axis elbow plot
    S.letter(fig, 89.5, 2.5, "b")
    ax_b = S.ax_mm(fig, X1, Y0, W - 4.0, H)
    ax_b.axvspan(2000, 8000, color=ELBOW_FILL, lw=0, zorder=0)
    ax_b.axvline(CHOSEN, color=CHOSEN_COL, ls="--", lw=0.85, zorder=2)
    ax_b.grid(axis="y", color=S.GRID, lw=0.4, zorder=0)
    ax_b.errorbar(agg100_pos["lambda_bmi"], agg100_pos["recon_mean"], yerr=agg100_pos["recon_sem"], fmt="o-",
                  color=S.BLUE, lw=1.1, ms=3.0, mfc=S.BLUE, mec=S.SURF, mew=0.35, elinewidth=0.6, capsize=1.4,
                  label="Reconstruction loss", zorder=4)
    ax_b.set_xscale("log")
    ax_b.set_xlim(60, 1e5)
    ax_b.set_ylim(664, 714)
    ax_b.set_xlabel(r"$\lambda_{\mathrm{BMI}}$")
    ax_b.set_ylabel("Reconstruction loss", color=S.BLUE)
    ax_b.tick_params(axis="y", colors=S.BLUE)
    ax_b.spines["left"].set_color(S.BLUE)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_color(S.ORANGE)
    ax_b2.spines["right"].set_linewidth(0.5)
    ax_b2.errorbar(agg100_pos["lambda_bmi"], agg100_pos["bmi_mean"], yerr=agg100_pos["bmi_sem"], fmt="s--",
                   color=S.ORANGE, lw=1.0, ms=2.8, mfc=S.ORANGE, mec=S.SURF, mew=0.35, elinewidth=0.6, capsize=1.4,
                   label="BMI penalty", zorder=3)
    ax_b2.set_yscale("log")
    ax_b2.set_ylim(1.5e-3, 5.5e-2)
    ax_b2.set_ylabel("BMI penalty", color=S.ORANGE)
    ax_b2.tick_params(axis="y", which="both", colors=S.ORANGE)
    ax_b.text(CHOSEN * 1.18, 711.5, r"$\lambda = 4{,}000$", fontsize=S.FS_SMALL, fontweight="bold", color=CHOSEN_COL,
              ha="left", va="top")
    ax_b.text(4000, 665.8, "elbow", fontsize=5.6, color="#237a57", ha="center", va="bottom")
    ax_b.legend(handles=[Line2D([], [], color=S.BLUE, marker="o", ms=3.0, lw=1.1, label="Reconstruction loss"),
                         Line2D([], [], color=S.ORANGE, marker="s", ms=2.8, lw=1.0, ls="--", label="BMI penalty")],
                loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=S.FS_SMALL)
    ax_b.set_title(r"Elbow plot: losses versus $\lambda_{\mathrm{BMI}}$", loc="left", pad=4, fontweight="bold")

    def draw_metric(ax, col_mean, col_sem, ylabel, title, ylim, leg_y):
        """One metric against lambda_BMI at full and 5% CD8 retention, with the scVI (lambda = 0) baselines."""
        ax.axvspan(2000, 8000, color=ELBOW_FILL, lw=0, zorder=0)
        ax.axvline(CHOSEN, color=CHOSEN_COL, ls="--", lw=0.85, zorder=2)
        ax.grid(axis="y", color=S.GRID, lw=0.4, zorder=0)
        for full_df, pos_df, col, mk, lab in [(agg100, agg100_pos, S.BLUE, "o", "Full (1,448 CD8 T cells)"),
                                              (agg005, agg005_pos, S.ORANGE, "s", "5% retained (72 CD8 T cells)")]:
            ax.errorbar(pos_df["lambda_bmi"], pos_df[col_mean], yerr=pos_df[col_sem], fmt=f"{mk}-", color=col, lw=1.1,
                        ms=3.2, mfc=col, mec=S.SURF, mew=0.35, elinewidth=0.6, capsize=1.4, label=lab, zorder=4)
            base = full_df[full_df.lambda_bmi == 0]
            if len(base):
                bv = float(base[col_mean].iloc[0])
                ax.axhline(bv, color=col, ls=":", lw=0.65, alpha=0.6, zorder=1)
                ax.plot(72, bv, marker="*", ms=6.2, color=col, mec=S.INK, mew=0.35, zorder=5)
        ax.set_xscale("log")
        ax.set_xlim(55, 1e5)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"$\lambda_{\mathrm{BMI}}$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=4, fontweight="bold")
        ax.legend(handles=[
            Line2D([], [], color=S.BLUE, marker="o", ms=3.2, lw=1.1, label="Full (1,448 CD8 T cells)"),
            Line2D([], [], color=S.ORANGE, marker="s", ms=3.2, lw=1.1, label="5% retained (72 CD8 T cells)"),
            Line2D([], [], color=S.INK2, marker="*", ms=5.8, mfc=S.INK2, mec=S.INK, mew=0.3, ls=":", lw=0.65,
                   label=r"scVI ($\lambda = 0$)")], loc="center left", bbox_to_anchor=(0.02, leg_y), fontsize=5.8)

    # (c) CD8 kNN retention; (d) CD8 cluster purity
    S.letter(fig, 1.5, 63.5, "c")
    draw_metric(S.ax_mm(fig, X0, Y1, W, H), "knn_mean", "knn_sem", "CD8 kNN retention (k = 30)",
                r"CD8 T-cell kNN retention versus $\lambda_{\mathrm{BMI}}$", (0.24, 0.98), 0.56)
    S.letter(fig, 89.5, 63.5, "d")
    draw_metric(S.ax_mm(fig, X1, Y1, W - 4.0, H), "pur_mean", "pur_sem", "CD8 cluster purity (best Leiden)",
                r"CD8 cluster purity versus $\lambda_{\mathrm{BMI}}$", (0.0, 1.05), 0.56)
    print(S.save(fig, "ed_lambda_sweep"))
    plt.close(fig)


if __name__ == "__main__":
    main()
