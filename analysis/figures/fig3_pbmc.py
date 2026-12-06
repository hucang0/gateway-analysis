"""Extended Data Fig. 7: BMI-scVI preserves the neighbourhoods of a thinned population (PBMC, CD8 T-cell
thinning). Output <figures_dir>/fig3_pbmc.{pdf,png} (the file name keeps the number it was written under);
ed_pbmc_thinning.py copies it to ed_pbmc_thinning, the Extended Data file name. Panel source:
<work_dir>/figures/panel_sources/fig3_values.csv. Run: python analysis/figures/fig3_pbmc.py (or run.py).

Inputs under <work_dir>: pbmc_neighbourhoods/ (neighbourhood metrics of demos/01_pbmc_thinning.py, under the file
names of the original run; analysis/README.md, "Not included") and pbmc_markers/ (representations/pbmc_markers/).

(a) each method in its own 10-D space, PC1-PC2 of that space   pbmc_neighbourhoods/latents/keep{100,010,005}_{seed0,pca}.npz
    (same display projection as the PBMC neighbourhood run, fig_embeddings/own_pc, seed 0)
(b) paired differences, BMI-scVI minus scVI and minus PCA:
    held-out top-50 marker F1, training-half HVGs, r = 1.0       pbmc_markers/paired_differences_T1T2.csv
    CD8 kNN recall, k = 30, 10-D                                   pbmc_neighbourhoods/paired_differences.csv
(c) distance ratio per CD8 cell and composition of CD8 cells' 30 NN
                                                                   pbmc_neighbourhoods/rho_distance_ratio.csv.gz,
                                                                   pbmc_neighbourhoods/neighbor_composition_k30.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import style as S

P15 = P.out("pbmc_neighbourhoods")
P25C = P.out("pbmc_markers")
# only the thinned population carries colour (blue, as in a); orange/aqua are the PCA/scVI identities in the
# method-coloured figures, so the other cell types are three greys of distinct lightness.
CT_COL = {"CD8 T": S.BLUE, "CD4 T": S.INK2, "NK": S.MUTED, "Other types": S.OTHER}
COMP_COL = {"scVI": S.M_SCVI, "PCA": S.M_PCA}   # panel b: colour of the comparator
METH = [("pca10", "PCA"), ("scvi", "scVI"), ("bmi", "BMI-scVI")]
METH_TITLE = {"pca10": "PCA", "scvi": "scVI", "bmi": "BMI-scVI"}
TAGS = ["keep100", "keep050", "keep020", "keep010", "keep005"]
RET = {"keep100": 1.0, "keep050": 0.5, "keep020": 0.2, "keep010": 0.1, "keep005": 0.05}
RARE = "CD8 T cells"


def own_pc(X):
    """Copied from the PBMC neighbourhood run script (display projection of a stored 10-D latent)."""
    Xc = X - X.mean(0)
    U, Sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T
    ev = Sv ** 2 / (Sv ** 2).sum()
    return P, ev[:2]


def panel_a(fig, src):
    """(a) PC1-PC2 of each method's own 10-D space at 100%, 10% and 5% CD8 retention (seed 0), CD8 T cells in blue."""
    S.letter(fig, 0, 1.5, "a")
    x0, y0, w, h, gx, gy = 13.0, 9.5, 23.5, 19.5, 3.2, 5.2
    for r, tag in enumerate(["keep100", "keep010", "keep005"]):
        z = np.load(P15 / "latents" / f"{tag}_seed0.npz", allow_pickle=True)
        p = np.load(P15 / "latents" / f"{tag}_pca.npz")
        rare = z["labels"] == RARE
        reps = {"pca10": p["pca10"], "scvi": z["scvi"], "bmi": z["bmi"]}
        for c, (m, _) in enumerate(METH):
            ax = S.ax_mm(fig, x0 + c * (w + gx), y0 + r * (h + gy), w, h)
            P, ev = own_pc(np.asarray(reps[m], dtype=np.float64))
            ax.scatter(P[~rare, 0], P[~rare, 1], s=0.12, c=S.OTHER, alpha=0.6, lw=0, rasterized=True)
            ax.scatter(P[rare, 0], P[rare, 1], s=0.9 if RET[tag] < 0.5 else 0.35, c=S.BLUE, alpha=0.95, lw=0,
                       rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"PC1 ({ev[0] * 100:.0f}%)", fontsize=S.FS_SMALL, color=S.INK2, labelpad=1)
            ax.set_ylabel(f"PC2 ({ev[1] * 100:.0f}%)", fontsize=S.FS_SMALL, color=S.INK2, labelpad=1)
            if r == 0:
                ax.set_title(METH_TITLE[m], fontsize=S.FS, color=S.INK, pad=2.5)
            if c == 0:
                ax.text(-0.22, 0.5, f"{int(RET[tag] * 100)}% CD8", transform=ax.transAxes,
                        rotation=90, ha="center", va="center", fontsize=S.FS, color=S.INK)
            src.append(dict(panel="a", tag=tag, method=m, n_cells=len(rare), n_cd8=int(rare.sum()),
                            pc1_var=ev[0], pc2_var=ev[1], source=f"pbmc_neighbourhoods/latents/{tag}_seed0.npz / _pca.npz"))
    # legend
    lg = S.ax_mm(fig, x0, y0 + 3 * h + 2 * gy + 4.2, 3 * w + 2 * gx, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg.scatter([0.01], [0.5], s=8, c=S.BLUE, lw=0)
    lg.text(0.03, 0.5, "CD8 T cells", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([0.27], [0.5], s=8, c=S.OTHER, lw=0)
    lg.text(0.29, 0.5, "other cells", fontsize=S.FS_SMALL, va="center", color=S.INK)


def forest_rows(ax, rows, xlim, xlabel, ticks):
    """Forest rows (est, lo, hi) coloured by comparator; filled marker = interval excludes 0. A gap separates the
    10% rows (first two) from the 5% rows."""
    for i, rr in enumerate(rows):
        y = -i - (1 if i >= 2 else 0) * 0.6
        excl = (rr["lo"] > 0) or (rr["hi"] < 0)
        col = COMP_COL[rr["comp"]]
        ax.plot([rr["lo"], rr["hi"]], [y, y], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
        ax.scatter([rr["est"]], [y], s=16, color=col if excl else S.SURF, edgecolor=col, linewidth=0.9,
                   zorder=3)
        rr["y"] = y
    ax.axvline(0, color=S.BASE, lw=0.6, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(min(r["y"] for r in rows) - 0.6, 0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel)
    S.xgrid(ax)


def panel_b(fig, src):
    """(b) BMI-scVI minus scVI and minus PCA at 10% and 5% retention: held-out marker F1 and CD8 kNN recall
    (stored mean differences and bootstrap intervals; 25 replicates for F1 and 5 seeds for recall, asserted)."""
    S.letter(fig, 99, 1.5, "b")
    fig.text(105 / 180, 1 - 2.1 / fig.get_size_inches()[1] * S.MM, "BMI-scVI minus comparator",
             fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
    t2 = pd.read_csv(P25C / "paired_differences_T1T2.csv")
    t2 = t2[(t2.resolution == 1.0) & (t2.metric == "T2_marker_f1")]
    kn = pd.read_csv(P15 / "paired_differences.csv")
    kn = kn[kn.metric == "M1_recall_k30"]
    order = [("keep010", "bmi-scvi", "scVI"), ("keep010", "bmi-pca10", "PCA"),
             ("keep005", "bmi-scvi", "scVI"), ("keep005", "bmi-pca10", "PCA")]
    rows_m, rows_k = [], []
    for tag, comp, lab in order:
        a = t2[(t2.tag == tag) & (t2.comparison == comp)].iloc[0]
        b = kn[(kn.tag == tag) & (kn.comparison == comp)].iloc[0]
        rows_m.append(dict(tag=tag, comp=lab, est=a.mean_diff, lo=a.boot_lo, hi=a.boot_hi, n=int(a.n)))
        rows_k.append(dict(tag=tag, comp=lab, est=b.mean_diff, lo=b.boot_lo, hi=b.boot_hi, n=int(b.n)))
        src.append(dict(panel="b", metric="held-out top-50 marker F1 (training-half HVGs, r = 1.0)", tag=tag,
                        comparison=comp, est=a.mean_diff, lo=a.boot_lo, hi=a.boot_hi, n_replicates=int(a.n),
                        source="pbmc_markers/paired_differences_T1T2.csv"))
        src.append(dict(panel="b", metric="CD8 kNN recall, k = 30 (10-D)", tag=tag, comparison=comp, est=b.mean_diff,
                        lo=b.boot_lo, hi=b.boot_hi, n_replicates=int(b.n),
                        source="pbmc_neighbourhoods/paired_differences.csv"))
    assert all(r["n"] == 25 for r in rows_m) and all(r["n"] == 5 for r in rows_k)
    y0, h = 15.5, 41
    axl = S.ax_mm(fig, 97, y0, 23, h)
    axl.axis("off")
    ax1 = S.ax_mm(fig, 121, y0, 26, h)
    ax2 = S.ax_mm(fig, 151, y0, 26, h)
    forest_rows(ax1, rows_m, (-0.08, 0.36), "Δ held-out marker F1", [0, 0.1, 0.2, 0.3])
    forest_rows(ax2, rows_k, (-0.08, 0.36), "Δ CD8 kNN recall", [0, 0.1, 0.2, 0.3])
    axl.set_ylim(ax1.get_ylim())
    axl.set_xlim(0, 1)
    for i, rr in enumerate(rows_m):
        axl.text(0.98, rr["y"], f"vs {rr['comp']}", ha="right", va="center", fontsize=S.FS, color=S.INK)
        if i in (0, 2):
            axl.text(0.0, rr["y"] - 0.5, f"{int(RET[rr['tag']] * 100)}% CD8", ha="left", va="center", fontsize=S.FS,
                     color=S.INK, fontweight="bold")
    # legend
    lg = S.ax_mm(fig, 121, y0 + h + 8.5, 56, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 56)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=12, c=S.INK2, lw=0.8, edgecolor=S.INK2)
    lg.text(2.5, 0.5, "CI excludes 0", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([24], [0.5], s=12, c=S.SURF, lw=0.8, edgecolor=S.INK2)
    lg.text(25.5, 0.5, "includes 0", fontsize=S.FS_SMALL, va="center", color=S.INK)


def panel_c(fig, src, ytop):
    """(c) left: log2 distance ratio per CD8 cell (box 25-75%, whiskers 5-95%, line median; 5 seeds pooled);
    right: composition of the 30 nearest neighbours of CD8 cells (mean of 5 seeds), by retention and method."""
    S.letter(fig, 0, ytop, "c")
    H = fig.get_size_inches()[1] / S.MM
    rho = pd.read_csv(P15 / "rho_distance_ratio.csv.gz")
    comp = pd.read_csv(P15 / "neighbor_composition_k30.csv")
    meths = [m for m, _ in METH]
    short = {"pca10": "PCA", "scvi": "scVI", "bmi": "BMI"}
    # distance ratio
    fig.text(6 / 180, 1 - (ytop + 0.6) / H, "Distance ratio per CD8 cell", fontsize=S.FS, fontweight="bold",
             color=S.INK, va="top")
    ax = S.ax_mm(fig, 13, ytop + 8, 72, 33)
    pos, ticks, labs, centers = 0.0, [], [], []
    for tag in TAGS:
        for m in meths:
            v = rho[(rho.tag == tag) & (rho.method == m)].rho.to_numpy(float)
            q05, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
            ax.plot([pos, pos], [q05, q95], color=S.INK2, lw=0.6, zorder=2)
            ax.add_patch(Rectangle((pos - 0.3, q25), 0.6, q75 - q25, fc=S.OTHER,
                                   ec="none", zorder=2))
            ax.plot([pos - 0.3, pos + 0.3], [q50, q50], color=S.INK, lw=1.0, zorder=3, solid_capstyle="butt")
            ticks.append(pos)
            labs.append(short[m])
            src.append(dict(panel="c_ratio", tag=tag, method=m, n_values=len(v), q05=q05, q25=q25, median=q50, q75=q75,
                            q95=q95, source="pbmc_neighbourhoods/rho_distance_ratio.csv.gz (5 seeds pooled)"))
            pos += 1
        centers.append(pos - 2)
        pos += 0.7
    ax.axhline(0, color=S.INK2, lw=0.5, zorder=1)
    ax.set_ylim(-1.95, 1.75)
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xticks(ticks, labs, rotation=90, fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", length=0, pad=1.5)
    for cx, tag in zip(centers, TAGS):
        ax.text(cx, -0.25, f"{int(RET[tag] * 100)}%", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=S.FS, color=S.INK)
    ax.set_xlim(-0.7, pos - 0.7)
    ax.set_ylabel("log2 distance ratio")
    S.ygrid(ax)
    ax.text(0.5, -0.37, "CD8 T-cell retention", transform=ax.transAxes, fontsize=S.FS, color=S.INK, ha="center",
            va="top")

    # neighbour composition
    fig.text(97 / 180, 1 - (ytop + 0.6) / H, "CD8 cells' 30 nearest neighbors",
             fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
    ax = S.ax_mm(fig, 108, ytop + 9, 72, 32)
    cats = ["CD8 T", "CD4 T", "NK", "Other types"]
    mc = comp[comp.method.isin(meths)].groupby(["tag", "method"])[cats].mean()
    pos, ticks, labs, centers = 0.0, [], [], []
    for tag in TAGS:
        for m in meths:
            bottom = 0.0
            for c in cats:
                v = float(mc.loc[(tag, m), c])
                ax.bar(pos, v, bottom=bottom, width=0.72, color=CT_COL[c], edgecolor=S.SURF, linewidth=0.5, zorder=2)
                bottom += v
            src.append(dict(panel="c_composition", tag=tag, method=m, **{c: float(mc.loc[(tag, m), c]) for c in cats},
                            source="pbmc_neighbourhoods/neighbor_composition_k30.csv (mean of 5 seeds)"))
            ticks.append(pos)
            labs.append(short[m])
            pos += 1
        centers.append(pos - 2)
        pos += 0.7
    ax.set_xticks(ticks, labs, rotation=90, fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", length=0, pad=1.5)
    for cx, tag in zip(centers, TAGS):
        ax.text(cx, -0.25, f"{int(RET[tag] * 100)}%", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=S.FS, color=S.INK)
    ax.set_xlim(-0.7, pos - 0.7)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Fraction of 30 NN")
    # direct labels on the 100% PCA bar where segments are tall enough are not possible; legend instead
    ax.text(0.5, -0.37, "CD8 T-cell retention", transform=ax.transAxes, fontsize=S.FS, color=S.INK, ha="center",
            va="top")
    lg = S.ax_mm(fig, 108, ytop + 3.6, 72, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 72)
    lg.set_ylim(0, 1)
    xx = 0.0
    for c in cats:
        lg.add_patch(Rectangle((xx, 0.2), 2.6, 0.6, fc=CT_COL[c], ec="none"))
        lab = {"Other types": "other types"}.get(c, c)
        lg.text(xx + 3.4, 0.5, lab, fontsize=S.FS_SMALL, va="center", color=S.INK)
        xx += 3.4 + 1.3 * len(lab) + 3.5


def main():
    """Draw panels a-c and write the panel source table."""
    src = []
    H = 146
    fig = S.figure(H)
    panel_a(fig, src)
    panel_b(fig, src)
    panel_c(fig, src, 89.5)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig3_values.csv", index=False)
    print(S.save(fig, "fig3_pbmc"))


if __name__ == "__main__":
    main()
