"""Extended Data Fig. 8 (file name figS5): the complete PBMC benchmark for a thinned CD8 T-cell population.

Reads stored outputs only (paths relative to work_dir; r = Leiden resolution):
(a) neighbourhood metrics by retention, 5 seeds      pbmc_neighbourhoods/metrics_per_replicate.csv, metrics_summary_by_level.csv
(b) paired differences of (a) at 10% and 5%          pbmc_neighbourhoods/paired_differences.csv
(c,d) cluster F1 and held-out marker F1, r = 1.0       pbmc_markers/per_replicate_T1T2.csv
(e) BMI-scVI minus scVI / PCA at r = 0.5, 1.0, 1.5      pbmc_markers/paired_differences_T1T2.csv
(f) F1 at matched cluster numbers (descriptive)        pbmc_markers/posthoc_granularity.csv
(g) graph comparison (MSE / Pearson graphs)            pbmc_markers/per_replicate_T1T2.csv, paired_differences_T1T2.csv
pbmc_neighbourhoods/ holds the neighbourhood metrics of demos/01_pbmc_thinning.py under the file names of the
original run (analysis/README.md, "Not included"); pbmc_markers/ is written by representations/pbmc_markers/.
Metric codes: M1 kNN recall, M1v vote recall, M2 contamination, M2b contaminated fraction, M3 / M3k PR-AUC of a
logistic classifier / kNN score; T1 = CD8-matched cluster F1, T2 = held-out top-50 marker F1; tags keepNNN =
CD8 retention in percent; arms mse_dm / pearson_dm = matched degree, *_k32 = 32 nearest neighbours.

Writes <figures_dir>/supp/figS5_pbmc_metrics.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S5_panel_sources.csv.
Run: python analysis/supplement/figures/figS5_pbmc_metrics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import csv

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from supp_style import *  # noqa: F401,F403

P15 = P.out("pbmc_neighbourhoods")
P25C = P.out("pbmc_markers")
REL15 = "pbmc_neighbourhoods/"
REL25 = "pbmc_markers/"

TAGS = ["keep100", "keep050", "keep020", "keep010", "keep005"]
RETLAB = ["100", "50", "20", "10", "5"]
# one colour per representation, identical in every method-coloured figure (style.py M_*); PCA 50 = PCA hue, dashed
METH = [("pca50", "PCA (50, refit)", M_PCA), ("pca10", "PCA (10, refit)", M_PCA), ("scvi", "scVI", M_SCVI),
        ("bmi", "BMI-scVI", M_BMI)]
COL = {"pca10": M_PCA, "scvi": M_SCVI, "bmi": M_BMI, "pca50": M_PCA, "mse_dm": M_MSE, "pearson_dm": M_PEARSON,
       "mse_k32": M_MSE, "pearson_k32": M_PEARSON}
METRICS = [
    ("M1_recall_k15", "kNN recall, k = 15", "recall"),
    ("M1_recall_k30", "kNN recall, k = 30", "recall"),
    ("M1v_vote_recall_k30", "Vote recall, k = 30", None),
    ("M2b_contam_frac_k30", "Non-CD8 with CD8 neighbor (L)", None),
    ("M2_contam_k15", "Contamination, k = 15 (L)", None),
    ("M2_contam_k30", "Contamination, k = 30 (L)", None),
    ("M3_prauc_logit", "PR-AUC, linear classifier", "prev"),
    ("M3k_prauc_knn", "PR-AUC, kNN score", "prev"),
]
SHORT = {"M1_recall_k15": "kNN recall, k = 15", "M1_recall_k30": "kNN recall, k = 30",
         "M1v_vote_recall_k30": "Vote recall, k = 30", "M2_contam_k15": "Contamination, k = 15 (L)",
         "M2_contam_k30": "Contamination, k = 30 (L)", "M2b_contam_frac_k30": "Non-CD8 with CD8 nbr (L)",
         "M3_prauc_logit": "PR-AUC, linear classifier", "M3k_prauc_knn": "PR-AUC, kNN score"}

rows_src = []


def src(panel, quantity, value, file, field, note=""):
    rows_src.append(dict(figure="S5", panel=panel, quantity=quantity,
                         value=(f"{value:.4f}" if isinstance(value, (float, np.floating)) else value),
                         source_file=file, source_field=field, note=note))


def label(ax, s, x=0.0, y=1.02, ha="left"):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS, color=INK, ha=ha, va="bottom")


def fill_ok(lo, hi):
    return (lo > 0) or (hi < 0)


# ---------------------------------------------------------------- (a)
def panel_a(fig):
    """(a) Eight neighbourhood metrics across CD8 retention levels: dots per training seed, lines = means
    (PCA 50 dashed, means only); dotted grey = chance level (recall) or CD8 prevalence (PR-AUC)."""
    letter(fig, 0, 1.0, "a")
    per = pd.read_csv(P15 / "metrics_per_replicate.csv")
    summ = pd.read_csv(P15 / "metrics_summary_by_level.csv")
    x = np.arange(len(TAGS))
    W, H = 33.0, 17.0
    xs = [11, 56, 101, 145]
    ys = [8.5, 37.5]
    for i, (m, title, chance) in enumerate(METRICS):
        ax = ax_mm(fig, xs[i % 4], ys[i // 4], W, H)
        for code, name, c in METH:
            sm = summ[summ.method == code].set_index("tag").loc[TAGS]
            ax.plot(x, sm[m].values, color=c, lw=0.9 if code != "pca50" else 0.7,
                    ls="-" if code != "pca50" else (0, (2, 1.5)), zorder=3 if code == "bmi" else 2)
            if code != "pca50":
                pr = per[per.method == code]
                for j, t in enumerate(TAGS):
                    v = pr[pr.tag == t][m].values
                    ax.scatter(np.full(len(v), j) + {"pca10": -0.12, "scvi": 0.0, "bmi": 0.12}[code], v, s=2.0,
                               color=c, lw=0, alpha=0.8, zorder=3)
            for j, t in enumerate(TAGS):
                src("a", f"{m} mean over 5 seeds, {code}, retention {RETLAB[j]}%", float(sm.loc[t, m]),
                    REL15 + "metrics_summary_by_level.csv", f"method={code}, tag={t}, column {m}")
        if chance == "recall":
            sm = summ[summ.method == "bmi"].set_index("tag").loc[TAGS]
            ax.plot(x, sm["chance_recall"].values, color=MUTED, lw=0.6, ls=(0, (1, 1.2)), zorder=1)
        if chance == "prev":
            sm = summ[summ.method == "bmi"].set_index("tag").loc[TAGS]
            ax.plot(x, sm["prevalence"].values, color=MUTED, lw=0.6, ls=(0, (1, 1.2)), zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(RETLAB)
        ax.set_xlim(-0.4, len(TAGS) - 0.6)
        lo = 0 if m.startswith(("M1", "M3")) else None
        ax.set_ylim(bottom=0)
        if m.startswith(("M1", "M3")):
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.5, 1.0])
        ygrid(ax)
        label(ax, title)
        if i // 4 == 1:
            ax.set_xlabel("CD8 T-cell retention (%)", labelpad=1)
        else:
            ax.set_xticklabels([])
    # legend
    lg = ax_mm(fig, 72, 0.6, 106, 4)
    lg.axis("off")
    pos = [0.0, 0.17, 0.31, 0.55, 0.81]
    for xx, (code, name, c) in zip(pos, METH[::-1]):
        lg.plot([xx, xx + 0.045], [0.5, 0.5], color=c, lw=0.9, ls="-" if code != "pca50" else (0, (2, 1.5)))
        lg.text(xx + 0.055, 0.5, name, fontsize=FS_SMALL, va="center", color=INK)
    lg.plot([pos[-1], pos[-1] + 0.045], [0.5, 0.5], color=MUTED, lw=0.6, ls=(0, (1, 1.2)))
    lg.text(pos[-1] + 0.055, 0.5, "chance", fontsize=FS_SMALL, va="center", color=INK)
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)


# ---------------------------------------------------------------- forest helper
def forest(ax, entries, xlim, ticks, band=None):
    """entries: list of dict(y, est, lo, hi, color, marker)."""
    if band is not None:
        ax.axvspan(-band, band, color=NEUTRAL, zorder=0, lw=0)
    for e in entries:
        lo, hi = e["lo"], e["hi"]
        ax.plot([max(lo, xlim[0]), min(hi, xlim[1])], [e["y"], e["y"]], color=e["color"], lw=0.8,
                solid_capstyle="butt", zorder=2)
        filled = fill_ok(lo, hi)
        ax.scatter([e["est"]], [e["y"]], s=e.get("s", 10), marker=e.get("marker", "o"),
                   color=e["color"] if filled else SURF, edgecolor=e["color"], linewidth=0.8, zorder=3)
    ax.axvline(0, color=INK2, lw=0.5, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    xgrid(ax)


# ---------------------------------------------------------------- (b)
def panel_b(fig):
    """(b) BMI-scVI minus scVI and minus PCA (10) for the metrics of (a) at 10% and 5% retention
    (paired bootstrap 95% CIs; open marker when the CI includes 0)."""
    letter(fig, 0, 66.0, "b")
    pdiff = pd.read_csv(P15 / "paired_differences.csv")
    order = ["M1_recall_k15", "M1_recall_k30", "M1v_vote_recall_k30", "M2_contam_k15", "M2_contam_k30",
             "M2b_contam_frac_k30", "M3_prauc_logit", "M3k_prauc_knn"]
    y0, h = 73.0, 30.0
    for k, (tag, lev) in enumerate([("keep010", "10%"), ("keep005", "5%")]):
        ax = ax_mm(fig, 35 + k * 29, y0, 26, h)
        ents = []
        for i, m in enumerate(order):
            for comp, c, dy in [("bmi-scvi", M_SCVI, -0.17), ("bmi-pca10", M_PCA, 0.17)]:
                r = pdiff[(pdiff.comparison == comp) & (pdiff.tag == tag) & (pdiff.metric == m)].iloc[0]
                ents.append(dict(y=-i + dy, est=r.mean_diff, lo=r.boot_lo, hi=r.boot_hi, color=c, s=8))
                src("b", f"{m}, {comp}, {lev}: mean difference [paired bootstrap 95% CI]",
                    f"{r.mean_diff:+.3f} [{r.boot_lo:+.3f}, {r.boot_hi:+.3f}]", REL15 + "paired_differences.csv",
                    f"comparison={comp}, tag={tag}, metric={m}; mean_diff, boot_lo, boot_hi")
        forest(ax, ents, (-0.5, 0.5), [-0.4, 0, 0.4])
        ax.set_ylim(-len(order) + 0.45, 0.6)
        label(ax, f"{lev} retention", x=0.5, ha="center")
        if k == 0:
            ax.text(1.06, -0.2, "BMI-scVI minus comparator", transform=ax.transAxes, ha="center", va="top",
                    fontsize=FS, color=INK)
            for i, m in enumerate(order):
                ax.text(-0.53, -i, SHORT[m], ha="right", va="center", fontsize=FS_SMALL, color=INK,
                        transform=ax.transData)
    lg = ax_mm(fig, 4, 111.5, 70, 3.5)
    lg.axis("off")
    for xx, c, t in [(0.0, M_SCVI, "minus scVI"), (0.33, M_PCA, "minus PCA (10)")]:
        lg.scatter([xx + 0.02], [0.5], s=8, color=c, lw=0)
        lg.text(xx + 0.05, 0.5, t, fontsize=FS_SMALL, va="center", color=INK)
    lg.text(0.75, 0.5, "(L): lower is better", fontsize=FS_SMALL, va="center", color=INK2)
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)


# ---------------------------------------------------------------- (c,d)
def strips(ax, df, arms, metric, levels, panel, rel_file):
    """Per-replicate values of one metric as jittered strips with a mean bar, one group per retention level."""
    gap = len(arms) + 1.2
    rng = np.random.default_rng(0)
    xt, xl = [], []
    for li, (tag, lev) in enumerate(levels):
        for ai, (arm, name) in enumerate(arms):
            xpos = li * gap + ai
            v = df[(df.tag == tag) & (df.arm == arm)][metric].values
            ax.scatter(xpos + rng.uniform(-0.22, 0.22, len(v)), v, s=2.2, color=COL[arm], lw=0, alpha=0.8, zorder=3)
            ax.plot([xpos - 0.34, xpos + 0.34], [v.mean(), v.mean()], color=INK, lw=1.0, zorder=4,
                    solid_capstyle="butt")
            xt.append(xpos)
            xl.append(name)
            src(panel, f"{metric} mean over {len(v)} replicates, {arm}, {lev}", float(v.mean()), rel_file,
                f"tag={tag}, arm={arm}, resolution=1.0; mean of column {metric}")
        ax.text(li * gap + (len(arms) - 1) / 2, 1.0, f"{lev} retention", ha="center", va="bottom", fontsize=FS_SMALL,
                color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, rotation=90)
    ax.set_xlim(-0.7, xt[-1] + 0.7)
    ygrid(ax)


def panel_cd(fig):
    """(c, d) CD8-matched cluster F1 and held-out top-50 marker F1 at resolution 1.0 (25 replicates per arm)."""
    per = pd.read_csv(P25C / "per_replicate_T1T2.csv")
    per = per[per.resolution == 1.0]
    arms = [("pca10", "PCA"), ("scvi", "scVI"), ("bmi", "BMI-scVI")]
    levels = [("keep010", "10%"), ("keep005", "5%")]
    for k, (metric, lab, let, x0) in enumerate([("T1_f1", "Matched-cluster F1", "c", 104),
                                                 ("T2_marker_f1", "Held-out top-50 marker F1", "d", 146)]):
        letter(fig, x0 - 10, 66.0, let)
        ax = ax_mm(fig, x0, 73.0, 32, 26)
        strips(ax, per, arms, metric, levels, let, REL25 + "per_replicate_T1T2.csv")
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel(lab, labelpad=1)


# ---------------------------------------------------------------- (e)
def panel_e(fig):
    """(e) BMI-scVI minus scVI / PCA for marker F1 and cluster F1 at Leiden resolutions 0.5, 1.0 and 1.5."""
    letter(fig, 0, 122.0, "e")
    pdf = pd.read_csv(P25C / "paired_differences_T1T2.csv")
    rowsdef = [("T2_marker_f1", "bmi-scvi", "Marker F1, minus scVI", M_SCVI),
               ("T2_marker_f1", "bmi-pca10", "Marker F1, minus PCA", M_PCA),
               ("T1_f1", "bmi-scvi", "Cluster F1, minus scVI", M_SCVI),
               ("T1_f1", "bmi-pca10", "Cluster F1, minus PCA", M_PCA)]
    marks = {0.5: ("v", -0.25), 1.0: ("o", 0.0), 1.5: ("s", 0.25)}
    for k, (tag, lev) in enumerate([("keep010", "10%"), ("keep005", "5%")]):
        ax = ax_mm(fig, 27 + k * 25, 129.0, 22, 27)
        ents = []
        for i, (met, comp, name, c) in enumerate(rowsdef):
            for res, (mk, dy) in marks.items():
                r = pdf[(pdf.tag == tag) & (pdf.comparison == comp) & (pdf.metric == met) &
                        (pdf.resolution == res)].iloc[0]
                ents.append(dict(y=-i + dy, est=r.mean_diff, lo=r.boot_lo, hi=r.boot_hi, color=c, marker=mk, s=8))
                src("e", f"{met}, {comp}, {lev}, resolution {res}: mean difference [paired bootstrap 95% CI]",
                    f"{r.mean_diff:+.3f} [{r.boot_lo:+.3f}, {r.boot_hi:+.3f}]", REL25 + "paired_differences_T1T2.csv",
                    f"tag={tag}, comparison={comp}, metric={met}, resolution={res}; mean_diff, boot_lo, boot_hi")
        forest(ax, ents, (-0.2, 0.35), [-0.2, 0, 0.2])
        ax.set_ylim(-len(rowsdef) + 0.5, 0.55)
        label(ax, f"{lev} retention", x=0.5, ha="center")
        if k == 0:
            ax.text(1.06, -0.2, "BMI-scVI minus comparator", transform=ax.transAxes, ha="center", va="top",
                    fontsize=FS, color=INK)
            for i, (met, comp, name, c) in enumerate(rowsdef):
                ax.text(-0.215, -i, name, ha="right", va="center", fontsize=FS_SMALL, color=INK)
    lg = ax_mm(fig, 2, 168.5, 75, 3.5)
    lg.axis("off")
    xx = 0.0
    for res, (mk, dy) in marks.items():
        lg.scatter([xx + 0.02], [0.5], s=8, marker=mk, color=INK2, lw=0)
        lg.text(xx + 0.045, 0.5, f"resolution {res}", fontsize=FS_SMALL, va="center", color=INK)
        xx += 0.33
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)


# ---------------------------------------------------------------- (f)
def panel_f(fig):
    """(f) Marker and cluster F1 of BMI-scVI (blue) and scVI (aqua) at resolutions that give about the same
    number of clusters (about 12 or 19; the tick labels are fixed text, the stored cluster counts go to the
    panel sources)."""
    letter(fig, 79, 122.0, "f")
    g = pd.read_csv(P25C / "posthoc_granularity.csv")
    ax = ax_mm(fig, 90, 129.0, 16, 27)
    xt, xl = [], []
    order = [(0.5, "keep010"), (0.5, "keep005"), (1.0, "keep010"), (1.0, "keep005")]
    for j, (bres, tag) in enumerate(order):
        r = g[(g.bmi_resolution == bres) & (g.tag == tag)].iloc[0]
        lev = "10%" if tag == "keep010" else "5%"
        ncl = "≈12" if bres == 0.5 else "≈19"
        for bcol, scol, mk, lab in [("bmi_T2", "scvi_T2", "o", "Marker F1"), ("bmi_T1", "scvi_T1", "^", "Cluster F1")]:
            ax.plot([j, j], [r[scol], r[bcol]], color=BASE, lw=0.6, zorder=1)
            ax.scatter([j], [r[scol]], s=9, marker=mk, color=M_SCVI, lw=0, zorder=3)
            ax.scatter([j], [r[bcol]], s=9, marker=mk, color=M_BMI, lw=0, zorder=3)
            for arm, col, nc, res in [("bmi", bcol, "bmi_n_clusters", "bmi_resolution"),
                                      ("scvi", scol, "scvi_n_clusters", "scvi_resolution")]:
                src("f", f"{lab} at matched cluster number, {arm}, {lev}, resolution {r[res]} "
                    f"({r[nc]:.2f} clusters)", float(r[col]), REL25 + "posthoc_granularity.csv",
                    f"tag={tag}, bmi_resolution={bres}; column {col}")
        xt.append(j)
        xl.append(f"{ncl[1:]}, {lev}")
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, rotation=90)
    ax.set_xlim(-0.6, len(xt) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel("F1 (mean of 25)", labelpad=1)
    ygrid(ax)
    ax.set_title("Matched cluster count", fontsize=FS, color=INK, pad=5, loc="center")
    ax.text(0.5, -0.36, "clusters, retention", transform=ax.transAxes, ha="center", va="top", fontsize=FS_SMALL,
            color=INK2)
    lg = ax_mm(fig, 79, 168.5, 28, 6)
    lg.axis("off")
    lg.scatter([0.04], [0.75], s=8, marker="o", color=INK2, lw=0)
    lg.text(0.1, 0.75, "marker F1", fontsize=FS_SMALL, va="center", color=INK)
    lg.scatter([0.04], [0.2], s=8, marker="^", color=INK2, lw=0)
    lg.text(0.1, 0.2, "cluster F1", fontsize=FS_SMALL, va="center", color=INK)
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)


# ---------------------------------------------------------------- (g)
def panel_g(fig):
    """(g) Graph substitution inside the same model: each graph arm minus scVI (top block) and BMI-scVI minus
    each graph arm (bottom block), held-out marker F1 at resolution 1.0; shaded band = +/-0.05 equivalence margin."""
    letter(fig, 114, 122.0, "g")
    pdf = pd.read_csv(P25C / "paired_differences_T1T2.csv")
    pdf = pdf[(pdf.resolution == 1.0) & (pdf.metric == "T2_marker_f1")]
    rowsdef = [("bmi-scvi", "BMI-scVI", M_BMI, 0), ("mse_dm-scvi", "MSE, m.d.", M_MSE, 0),
               ("pearson_dm-scvi", "Pearson, m.d.", M_PEARSON, 0), ("mse_k32-scvi", "MSE, 32-NN", M_MSE, 0),
               ("pearson_k32-scvi", "Pearson, 32-NN", M_PEARSON, 0),
               ("bmi-mse_dm", "MSE, m.d.", M_MSE, 1), ("bmi-pearson_dm", "Pearson, m.d.", M_PEARSON, 1),
               ("bmi-mse_k32", "MSE, 32-NN", M_MSE, 1), ("bmi-pearson_k32", "Pearson, 32-NN", M_PEARSON, 1)]
    ax = ax_mm(fig, 136, 129.0, 41, 31)
    ents = []
    ys = []
    for i, (comp, name, c, blk) in enumerate(rowsdef):
        y = -i - 1.5 * blk
        ys.append(y)
        for tag, lev, dy, mk in [("keep010", "10%", 0.18, "o"), ("keep005", "5%", -0.18, "D")]:
            r = pdf[(pdf.tag == tag) & (pdf.comparison == comp)].iloc[0]
            ents.append(dict(y=y + dy, est=r.mean_diff, lo=r.boot_lo, hi=r.boot_hi, color=c, marker=mk,
                             s=6 if mk == "D" else 8))
            src("g", f"T2 marker F1 (r = 1.0), {comp}, {lev}: mean difference [paired bootstrap 95% CI]",
                f"{r.mean_diff:+.3f} [{r.boot_lo:+.3f}, {r.boot_hi:+.3f}]", REL25 + "paired_differences_T1T2.csv",
                f"tag={tag}, comparison={comp}, metric=T2_marker_f1, resolution=1.0; mean_diff, boot_lo, boot_hi; "
                f"call={r.call}")
    ax.fill_between([-0.05, 0.05], ys[5] + 0.5, ys[-1] - 0.5, color=NEUTRAL, lw=0, zorder=0)
    forest(ax, ents, (-0.1, 0.27), [-0.05, 0, 0.1, 0.2])
    ax.set_ylim(ys[-1] - 0.55, 1.35)
    ax.set_xticklabels(["−0.05", "0", "0.1", "0.2"])
    for i, (comp, name, c, blk) in enumerate(rowsdef):
        ax.text(-0.108, ys[i], name, ha="right", va="center", fontsize=FS_SMALL, color=INK)
    ax.text(-0.108, 0.95, "minus scVI:", ha="right", va="center", fontsize=FS_SMALL, color=INK, fontweight="bold")
    ax.text(-0.108, ys[5] + 0.95, "BMI-scVI minus:", ha="right", va="center", fontsize=FS_SMALL, color=INK,
            fontweight="bold")
    ax.set_xlabel("Δ held-out marker F1", labelpad=1)
    label(ax, "Same model, graph changed", x=0.5, ha="center")
    lg = ax_mm(fig, 112, 168.5, 68, 6)
    lg.axis("off")
    for xx, mk, t in [(0.0, "o", "10% retention"), (0.3, "D", "5% retention")]:
        lg.scatter([xx + 0.02], [0.75], s=8, marker=mk, color=INK2, lw=0)
        lg.text(xx + 0.05, 0.75, t, fontsize=FS_SMALL, va="center", color=INK)
    lg.add_patch(__import__("matplotlib").patches.Rectangle((0.0, 0.05), 0.04, 0.3, color=NEUTRAL, lw=0))
    lg.text(0.05, 0.2, "±0.05 margin; open, CI includes 0", fontsize=FS_SMALL, va="center",
            color=INK)
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)


def main():
    """Draw all panels, save the figure and write the panel sources (plus the cluster numbers quoted in the
    caption)."""
    fig = figure(175)
    panel_a(fig)
    panel_b(fig)
    panel_cd(fig)
    panel_e(fig)
    panel_f(fig)
    panel_g(fig)
    save(fig, "figS5_pbmc_metrics")
    # caption numbers quoted from the stored tables
    per = pd.read_csv(P25C / "per_replicate_T1T2.csv")
    per = per[per.resolution == 1.0]
    for tag in ["keep010", "keep005"]:
        for arm in ["pca10", "scvi", "bmi", "mse_dm", "pearson_dm", "mse_k32", "pearson_k32"]:
            v = per[(per.tag == tag) & (per.arm == arm)]
            src("c,g", f"mean number of Leiden clusters (r = 1.0), {arm}, {tag}", float(v.n_clusters.mean()),
                REL25 + "per_replicate_T1T2.csv", f"tag={tag}, arm={arm}, resolution=1.0; mean of n_clusters")
            src("g", f"T2 marker F1 mean, {arm}, {tag}", float(v.T2_marker_f1.mean()),
                REL25 + "per_replicate_T1T2.csv", f"tag={tag}, arm={arm}, resolution=1.0; mean of T2_marker_f1")
    with (PANEL_SOURCES / "S5_panel_sources.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_src[0]))
        w.writeheader()
        w.writerows(rows_src)
    print(len(rows_src), "panel-source rows")


if __name__ == "__main__":
    main()
