"""Fig. 9 (a)-(h): shared endocrine hilltop on the original percentile-selected pancreas gateway sets.
Panel (i) is drawn by fig10j_crossstage.py.

Two files: <figures_dir>/fig10af_pancreas (a-f, first float; fig_af) and fig10gi_pancreas (g, h; fig_gi; "Fig. 9
continued", above the cross-stage panel i in fig10j_crossstage); panel source
<work_dir>/figures/panel_sources/fig10_values.csv. The file names keep the number they were written under.
Run: python analysis/figures/fig10_pancreas_hilltop.py (or run.py).
Sources (stored outputs of the original analysis; nothing is recomputed except plot-level display elements and the
Spearman rho of d-f, which is recomputed and asserted equal to the stored value):
  <work_dir>/original_analysis/pancreas/results/derived/pancreas/ (written by
  original_analysis/pancreas/build_pancreas_derived_tables.py):
    hilltop_classifier_projection.csv   (a, g, h)  per-cell classifier P(Alpha), is_hilltop
    hilltop_classifier_metrics.json     (g, h)     cross-validated accuracy (0.82)
    hilltop_threshold_sweep.csv         (a, b)     thresholds and Jaccard at the 93rd-97th percentiles
    hilltop_cells_95.csv                (a, d-f)   the 54 hilltop cells
    hilltop_tf_correlations.csv         (c, d-f)   Spearman rho with fate bias
    hilltop_fate_bias_table.csv         (d-f)      fate bias (pull Alpha - pull Beta, k = 30) of cells near the hilltop
  <original_root>/analysis/exp/pancreas/results/gateway/pancreas/Pre-endocrine_{Alpha,Beta}/bridge_diffused.npy
                                                                            (a) smoothed score
  <original_root>/original/bmi_paper/exp/pancreas/results/pancreas/trained/embeddings.h5ad  (a) X_umap, clusters
  <original_root>/original/bmi_paper/exp/pancreas/results/inputs/pancreas_full.h5ad         (d-f) counts (log1p)
Display element reproduced from the original renderer (pancreas_figures.plot_bias_scatter): least-squares trend line
in (d-f). Paths come from pancreas_common.py (imported as P here).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

import pancreas_common as P
import style as S

H_AF, H_GI = 116.0, 52.0


def txt(fig, H, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / H, s, va="top", **kw)


def panel_a(fig, B, proj, src):
    """(a) hilltop cells (in both the alpha-exit and the beta-exit 95th-percentile sets, Pre-endocrine/Alpha/Beta
    corridor) coloured by classifier P(Alpha), with the cells of only one exit set; counts asserted (54 hilltop)."""
    S.letter(fig, 0, 1.5, "a")
    txt(fig, H_AF, 6, 2.1, "Hilltop cells by P(Alpha)", fontweight="bold")
    a_core, b_core, sw = P.v1_cores(B, 95, corridor=True)
    hill = a_core & b_core
    hm = P.hilltop_mask(B)
    assert hill.sum() == 54 and (hill == hm).all() and a_core.sum() == sw.n_alpha_core and b_core.sum() == sw.n_beta_core
    assert (proj.barcode.values == B.obs_names).all() and (proj.is_hilltop.values.astype(bool) == hm).all()
    ax = S.ax_mm(fig, 3, 9, 52, 44)
    xy = B.umap
    focus = a_core | b_core
    c = xy[focus]
    cx, cy = c.mean(0)
    span = max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * 1.55
    view = (np.abs(xy[:, 0] - cx) < span * 52 / 44 / 2) & (np.abs(xy[:, 1] - cy) < span / 2)
    ax.scatter(xy[:, 0], xy[:, 1], s=1.2, c="#e6e5df", lw=0, rasterized=True, zorder=1)
    for t in ("Pre-endocrine", "Alpha", "Beta"):
        m = (B.cell_types == t) & view
        ax.scatter(xy[m, 0], xy[m, 1], s=1.2, c=P.TYPE_COL[t], alpha=0.25, lw=0, rasterized=True, zorder=1)
    ao, bo = a_core & ~hill, b_core & ~hill
    ax.scatter(xy[ao, 0], xy[ao, 1], marker="^", s=9, c=S.GATEWAY, lw=0, alpha=0.9, zorder=3)
    ax.scatter(xy[bo, 0], xy[bo, 1], marker="v", s=9, facecolor="none", edgecolor=S.GATEWAY, lw=0.6, zorder=3)
    pa = proj.p_alpha.values[hill]
    o = np.argsort(pa)
    sc = ax.scatter(xy[hill][o, 0], xy[hill][o, 1], s=16, c=pa[o], cmap=P.grey_cmap(), vmin=0, vmax=1,
                    edgecolor=S.GATEWAY, linewidth=0.8, zorder=4)
    ax.set_xlim(cx - span * 52 / 44 / 2, cx + span * 52 / 44 / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal", adjustable="box")
    for t in ("Pre-endocrine", "Alpha", "Beta"):
        m = (B.cell_types == t) & view
        d = np.median(xy[m], axis=0) - np.array([cx, cy])
        mx, my = np.array([cx, cy]) + d / np.linalg.norm(d) * 0.40 * span
        ax.text(mx, my, t, fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc=S.SURF, ec="none", alpha=0.8))
    P.umap_frame(ax, xy)
    cax = S.ax_mm(fig, 60, 15.5, 2.4, 22)
    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks([0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=S.FS_SMALL, length=1.5)
    cax.set_title("P(Alpha)", fontsize=S.FS_SMALL, color=S.INK, pad=5, loc="left")
    lg = S.ax_mm(fig, 58, 40, 14, 14)
    lg.axis("off")
    lg.set_xlim(0, 14)
    lg.set_ylim(14, 0)
    lg.scatter([1], [1.5], s=16, c="#a9a8a2", edgecolor=S.GATEWAY, lw=0.8)
    lg.text(2.4, 1.5, "hilltop", fontsize=S.FS_SMALL, va="center", linespacing=1.0)
    lg.scatter([1], [6.0], marker="^", s=9, c=S.GATEWAY, lw=0)
    lg.text(2.4, 6.0, "alpha-exit\ngateway", fontsize=S.FS_SMALL, va="center", linespacing=1.0)
    lg.scatter([1], [10.5], marker="v", s=9, facecolor="none", edgecolor=S.GATEWAY, lw=0.6)
    lg.text(2.4, 10.5, "beta-exit\ngateway", fontsize=S.FS_SMALL, va="center", linespacing=1.0)
    src.append(dict(panel="a", n_hilltop=int(hill.sum()), n_alpha_core=int(a_core.sum()), n_beta_core=int(b_core.sum()),
                    threshold_alpha=sw.threshold_alpha, threshold_beta=sw.threshold_beta,
                    p_alpha_hilltop_min=float(pa.min()), p_alpha_hilltop_max=float(pa.max()),
                    source="derived/pancreas/hilltop_threshold_sweep.csv; hilltop_cells_95.csv; "
                           "hilltop_classifier_projection.csv; gateway/pancreas/*/bridge_diffused.npy; embeddings X_umap"))


def panel_b(fig, src):
    """(b) Jaccard overlap of the alpha-exit and beta-exit sets at the 93rd-97th percentile thresholds."""
    S.letter(fig, 74, 1.5, "b")
    txt(fig, H_AF, 80, 2.1, "Overlap across thresholds", fontweight="bold")
    sw = pd.read_csv(P.V1_DER / "hilltop_threshold_sweep.csv")
    ax = S.ax_mm(fig, 86, 12, 30, 34)
    ax.plot(sw.percentile, sw.observed_jaccard, color=S.INK, lw=1.0, zorder=2)
    ax.scatter(sw.percentile, sw.observed_jaccard, s=14, color=S.INK, edgecolor=S.SURF, lw=0.8, zorder=3)
    for _, r in sw.iterrows():
        if int(r.percentile) == 95:   # operating point: the one value labelled
            ax.text(r.percentile + 0.15, r.observed_jaccard + 0.008, f"{r.observed_jaccard:.2f}", fontsize=S.FS_SMALL,
                    color=S.INK2, ha="left", va="bottom")
        src.append(dict(panel="b", percentile=int(r.percentile), jaccard=r.observed_jaccard,
                        overlap=int(r.observed_overlap), n_alpha=int(r.n_alpha_core), n_beta=int(r.n_beta_core),
                        source="derived/pancreas/hilltop_threshold_sweep.csv"))
    ax.set_xticks(sw.percentile)
    ax.set_xlim(92.6, 97.9)
    ax.set_ylim(0, 0.34)
    ax.set_xlabel("Percentile threshold")
    ax.set_ylabel("Jaccard overlap")
    S.ygrid(ax)


CAT = {"alpha": (P.ALPHA_C, "alpha determinants"), "beta": (P.BETA_C, "beta-skewed"),
       "neutral": ("#898781", "near-neutral")}


def panel_c(fig, src):
    """(c) Spearman rho of each transcription factor with fate bias near the hilltop, coloured by stored category."""
    S.letter(fig, 124, 1.5, "c")
    txt(fig, H_AF, 130, 2.1, "Correlation with fate bias", fontweight="bold")
    d = pd.read_csv(P.V1_DER / "hilltop_tf_correlations.csv").sort_values("rho")
    ax = S.ax_mm(fig, 138, 9, 38, 38)
    y = np.arange(len(d))
    ax.barh(y, d.rho, height=0.62, color=[CAT[c][0] for c in d.category], zorder=2)
    ax.axvline(0, color=S.INK2, lw=0.6, zorder=3)
    ax.set_yticks(y, d.gene, fontstyle="italic", fontsize=S.FS_SMALL)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.75, 0.75)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_xlabel("Spearman rho")
    S.xgrid(ax)
    for _, r in d.iterrows():
        src.append(dict(panel="c", gene=r.gene, category=r.category, rho=r.rho, p=r.p_value,
                        source="derived/pancreas/hilltop_tf_correlations.csv"))
    lg = S.ax_mm(fig, 124, 56.0, 56, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 56)
    lg.set_ylim(0, 1)
    for k, xx in zip(("alpha", "beta", "neutral"), (0, 22, 38)):
        col, lab = CAT[k]
        lg.add_patch(Rectangle((xx, 0.2), 2.4, 0.6, color=col))
        lg.text(xx + 3.2, 0.5, lab, fontsize=S.FS_SMALL, va="center")


def bias_panels(fig, B, src, y0):
    """(d-f) Arx, Pdx1 and Gch1 log1p counts against fate bias for the cells near the hilltop, with a least-squares
    trend line (display only)."""
    bias = pd.read_csv(P.V1_DER / "hilltop_fate_bias_table.csv")
    corr = pd.read_csv(P.V1_DER / "hilltop_tf_correlations.csv").set_index("gene")
    idx = pd.Index(B.obs_names).get_indexer(bias.barcode.astype(str))
    assert (idx >= 0).all()
    hill = bias.is_hilltop.values.astype(bool)
    fb = bias.fate_bias.values.astype(float)
    left, right = (~hill) & (fb < 0), (~hill) & (fb >= 0)
    for k, (gene, lab) in enumerate((("Arx", "d"), ("Pdx1", "e"), ("Gch1", "f"))):
        x0 = 12 + k * 60
        S.letter(fig, x0 - 12, y0, lab)
        txt(fig, H_AF, x0 - 6, y0 + 0.6, gene, fontweight="bold", fontstyle="italic")
        ax = S.ax_mm(fig, x0, y0 + 8, 44, 32)
        expr = B.log1p(gene)[idx]
        rho_chk = spearmanr(fb, expr).statistic
        assert abs(rho_chk - corr.loc[gene, "rho"]) < 1e-9, (gene, rho_chk)
        ax.scatter(fb[left], expr[left], s=3.5, c=P.BETA_C, alpha=0.55, lw=0, rasterized=True, zorder=2)
        ax.scatter(fb[right], expr[right], s=3.5, c=P.ALPHA_C, alpha=0.55, lw=0, rasterized=True, zorder=2)
        ax.scatter(fb[hill], expr[hill], s=7, c=S.GATEWAY, edgecolor=S.SURF, lw=0.5, zorder=3)
        slope, icpt = np.polyfit(fb, expr, 1)  # display trend, as in the original renderer
        xl = np.linspace(fb.min(), fb.max(), 50)
        ax.plot(xl, slope * xl + icpt, color=S.INK, lw=1.0, zorder=4)
        ax.text(0.02, 0.97, f"rho = {corr.loc[gene, 'rho']:.2f}", transform=ax.transAxes, fontsize=S.FS_SMALL,
                va="top", ha="left", color=S.INK)
        ax.set_xlim(-1.05, 1.0)
        ax.set_xlabel("Fate bias (pull to Alpha − pull to Beta)")
        ax.set_ylabel(f"{gene} log1p counts")
        S.ygrid(ax)
        src.append(dict(panel=lab, gene=gene, n_cells=len(fb), n_hilltop=int(hill.sum()), rho=corr.loc[gene, "rho"],
                        trend_slope=slope, trend_intercept=icpt,
                        source="derived/pancreas/hilltop_fate_bias_table.csv; hilltop_tf_correlations.csv; "
                               "pancreas_full.h5ad counts"))
    lg = S.ax_mm(fig, 12, y0 + 48.5, 160, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 160)
    lg.set_ylim(0, 1)
    items = [(P.BETA_C, "bias < 0 (Beta-ward)"),
             (S.GATEWAY, "hilltop cells"), (P.ALPHA_C, "bias ≥ 0 (Alpha-ward)")]
    xx = 0
    for col, lab in items:
        lg.scatter([xx + 1], [0.5], s=8, c=col, lw=0)
        lg.text(xx + 2.5, 0.5, lab, fontsize=S.FS_SMALL, va="center")
        xx += 2.5 + 1.0 * len(lab) + 5
    lg.plot([xx, xx + 3.5], [0.5, 0.5], color=S.INK, lw=1.0)
    lg.text(xx + 4.5, 0.5, "least-squares trend", fontsize=S.FS_SMALL, va="center")


def fig_af(B, proj, src):
    fig = S.figure(H_AF)
    panel_a(fig, B, proj, src)
    panel_b(fig, src)
    panel_c(fig, src)
    bias_panels(fig, B, src, 62.0)
    return S.save(fig, "fig10af_pancreas")


def fig_gi(proj, src):
    """Second page: (g) histogram of the classifier P(Alpha) of the hilltop cells; (h) P(Alpha) by cell label
    (dots, IQR box; the bar is the mean)."""
    met = json.load(open(P.V1_DER / "hilltop_classifier_metrics.json"))
    fig = S.figure(H_GI)
    hill = proj[proj.is_hilltop == 1]
    S.letter(fig, 0, 1.5, "g")
    txt(fig, H_GI, 6, 2.1, "Classifier trained on exit cells", fontweight="bold")
    ax = S.ax_mm(fig, 14, 13, 66, 30)
    bins = np.linspace(0, 1, 16)
    ax.hist(hill.p_alpha, bins=bins, color=S.GATEWAY, edgecolor=S.SURF, linewidth=0.6, zorder=2)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted P(Alpha)")
    ax.set_ylabel("Hilltop cells")
    S.ygrid(ax)
    src.append(dict(panel="g", n_hilltop=len(hill), cv_accuracy=met["cv_accuracy_mean"], bins="np.linspace(0,1,16)",
                    source="derived/pancreas/hilltop_classifier_projection.csv; hilltop_classifier_metrics.json"))
    S.letter(fig, 96, 1.5, "h")
    txt(fig, H_GI, 102, 2.1, "Hilltop cells by label", fontweight="bold")
    ax = S.ax_mm(fig, 112, 13, 64, 30)
    rng = np.random.default_rng(0)  # jitter only
    groups = [("Pre-endocrine", P.PRE_C), ("Alpha", P.ALPHA_C), ("Beta", P.BETA_C)]
    for i, (t, col) in enumerate(groups):
        v = hill.loc[hill.cell_type == t, "p_alpha"].to_numpy(float)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(Rectangle((i - 0.22, q1), 0.44, q3 - q1, fc=col, alpha=0.18, ec="none", zorder=1))
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, c=col, edgecolor=S.SURF, lw=0.4, zorder=2)
        m = v.mean()
        ax.plot([i - 0.3, i + 0.3], [m, m], color=S.INK, lw=1.3, zorder=3, solid_capstyle="butt")
        src.append(dict(panel="h", label=t, n=len(v), mean=m, median=med, q25=q1, q75=q3,
                        source="derived/pancreas/hilltop_classifier_projection.csv"))
    ax.set_xticks(range(3), [t for t, _ in groups], fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Predicted P(Alpha)")
    S.ygrid(ax)
    return S.save(fig, "fig10gi_pancreas")


def main():
    """Draw both pages (a-f, g-h) and write the panel source table."""
    src = []
    B = P.Bundle()
    proj = pd.read_csv(P.V1_DER / "hilltop_classifier_projection.csv")
    print(fig_af(B, proj, src))
    print(fig_gi(proj, src))
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig10_values.csv", index=False)


if __name__ == "__main__":
    main()
