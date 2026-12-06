"""Matched-size permutation support for the pancreatic hilltop (original percentile sets; panels a-d; output
ed7_pancreas_hilltop_permutation). The values are reported in the pancreas Results and Fig. 9; this figure is not a
figure of the paper. The ed<n> prefix of the file name is not an Extended Data number of the paper. Hilltop cells are
gateway cells and are drawn in the gateway blue.

Sources (stored outputs of the original compute_hilltop_analysis; nothing recomputed; paths in
pancreas_common.py, imported as P here; derived/ = <work_dir>/original_analysis/pancreas/results/derived/pancreas/):
  derived/hilltop_threshold_sweep.csv  (a thresholds; b observed and null mean; c observed, null mean, null SD;
      d Jaccard, enrichment over null; hypergeometric P)
  derived/hilltop_null_95.npy          (b) 100,000 matched-size null overlaps
  derived/hilltop_cells_95.csv         (a) the 54 hilltop cells
  <original_root>/analysis/exp/pancreas/results/gateway/pancreas/Pre-endocrine_{Alpha,Beta}/bridge_diffused.npy
                                       (a) exit sets
  <original_root>/original/bmi_paper/exp/pancreas/results/pancreas/trained/embeddings.h5ad    (a) X_umap, clusters
Outputs: <figures_dir>/ed7_pancreas_hilltop_permutation.{pdf,png}; <work_dir>/figures/panel_sources/ed7_values.csv.
Run: python analysis/figures/ed7_pancreas_hilltop_permutation.py (or run.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import pancreas_common as P
import style as S

H = 104.0


def txt(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / H, s, va="top", **kw)


def main():
    """Draw panels a-d (observed hilltop, null at the 95th percentile, overlap and Jaccard across thresholds)."""
    src = []
    B = P.Bundle()
    sw = pd.read_csv(P.V1_DER / "hilltop_threshold_sweep.csv")
    r95 = sw[sw.percentile == 95].iloc[0]
    null = np.load(P.V1_DER / "hilltop_null_95.npy")
    fig = S.figure(H)

    # (a) observed hilltop
    S.letter(fig, 0, 1.5, "a")
    txt(fig, 6, 2.1, "Observed 95th-percentile hilltop", fontweight="bold")
    a_core, b_core, _ = P.v1_cores(B, 95, corridor=True)
    hill = a_core & b_core
    assert hill.sum() == int(r95.observed_overlap) == 54 and (hill == P.hilltop_mask(B)).all()
    ax = S.ax_mm(fig, 4, 9, 52, 40)
    xy = B.umap
    focus = a_core | b_core
    c = xy[focus]
    cx, cy = c.mean(0)
    span = max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * 1.55
    ax.scatter(xy[:, 0], xy[:, 1], s=1.2, c="#e6e5df", lw=0, rasterized=True, zorder=1)
    view = (np.abs(xy[:, 0] - cx) < span * 52 / 40 / 2) & (np.abs(xy[:, 1] - cy) < span / 2)
    for t in ("Pre-endocrine", "Alpha", "Beta"):
        m = (B.cell_types == t) & view
        ax.scatter(xy[m, 0], xy[m, 1], s=1.2, c=P.TYPE_COL[t], alpha=0.25, lw=0, rasterized=True, zorder=1)
    ao, bo = a_core & ~hill, b_core & ~hill
    ax.scatter(xy[ao, 0], xy[ao, 1], marker="^", s=9, c=S.GATEWAY, lw=0, alpha=0.75, zorder=3)
    ax.scatter(xy[bo, 0], xy[bo, 1], marker="v", s=9, facecolor="none", edgecolor=S.GATEWAY, lw=0.6, zorder=3)
    ax.scatter(xy[hill, 0], xy[hill, 1], s=16, c=S.GATEWAY, edgecolor=S.INK, lw=0.6, zorder=4)
    ax.set_xlim(cx - span * 52 / 40 / 2, cx + span * 52 / 40 / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal", adjustable="box")
    for t in ("Pre-endocrine", "Alpha", "Beta"):
        m = (B.cell_types == t) & view
        dvec = np.median(xy[m], axis=0) - np.array([cx, cy])
        mx, my = np.array([cx, cy]) + dvec / np.linalg.norm(dvec) * 0.40 * span
        ax.text(mx, my, t, fontsize=S.FS_SMALL, ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc=S.SURF, ec="none", alpha=0.8))
    P.umap_frame(ax, xy)
    lg = S.ax_mm(fig, 58, 14, 30, 16)
    lg.axis("off")
    lg.set_xlim(0, 30)
    lg.set_ylim(16, 0)
    lg.scatter([1], [1.5], s=16, c=S.GATEWAY, edgecolor=S.INK, lw=0.6)
    lg.text(2.6, 1.5, "hilltop (both sets)", fontsize=S.FS_SMALL, va="center")
    lg.scatter([1], [6.0], marker="^", s=9, c=S.GATEWAY, lw=0)
    lg.text(2.6, 6.0, "alpha-exit set only", fontsize=S.FS_SMALL, va="center")
    lg.scatter([1], [10.5], marker="v", s=9, facecolor="none", edgecolor=S.GATEWAY, lw=0.6)
    lg.text(2.6, 10.5, "beta-exit set only", fontsize=S.FS_SMALL, va="center")
    src.append(dict(panel="a", n_hilltop=int(hill.sum()), n_alpha_only=int(ao.sum()), n_beta_only=int(bo.sum()),
                    source="hilltop_threshold_sweep.csv thresholds; bridge_diffused.npy; hilltop_cells_95.csv"))

    # (b) permutation null at the 95th percentile
    S.letter(fig, 96, 1.5, "b")
    txt(fig, 102, 2.1, "Matched-size null, 95th percentile", fontweight="bold")
    ax = S.ax_mm(fig, 108, 12, 68, 32)
    vals, cnt = np.unique(null, return_counts=True)
    ax.bar(vals, cnt, width=0.8, color=S.OTHER, zorder=2)
    obs = int(r95.observed_overlap)
    ax.axvline(obs, color=S.GATEWAY, lw=1.4, zorder=3)
    ax.axvline(r95.null_mean_overlap, color=S.INK2, lw=0.8, zorder=3)
    ax.text(obs - 0.8, cnt.max() * 0.95, f"observed\n{obs}", ha="right", va="top", fontsize=S.FS_SMALL,
            color=S.INK)
    # null-mean label above the bars (the axis is extended to make room), not over them
    ax.text(r95.null_mean_overlap + 0.8, cnt.max() * 1.1, f"null mean {r95.null_mean_overlap:.1f}", ha="left",
            va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.set_ylim(0, cnt.max() * 1.2)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Overlap of the two exit sets (cells)")
    ax.set_ylabel("Permutations (of 100,000)")
    S.ygrid(ax)
    src.append(dict(panel="b", observed=obs, null_mean=r95.null_mean_overlap, null_max=int(null.max()),
                    n_perm=len(null), hypergeom_p=r95.hypergeom_p, source="hilltop_null_95.npy; hilltop_threshold_sweep.csv"))

    # (c) observed overlap vs null across thresholds
    S.letter(fig, 0, 56, "c")
    txt(fig, 6, 56.6, "Overlap across thresholds", fontweight="bold")
    ax = S.ax_mm(fig, 16, 66, 62, 28)
    x = sw.percentile.to_numpy()
    ax.fill_between(x, sw.null_mean_overlap - sw.null_sd_overlap, sw.null_mean_overlap + sw.null_sd_overlap,
                    color=S.OTHER, alpha=0.6, lw=0, zorder=1)
    ax.plot(x, sw.null_mean_overlap, color=S.INK2, lw=0.9, zorder=2)
    ax.plot(x, sw.observed_overlap, color=S.GATEWAY, lw=1.0, zorder=3)
    ax.scatter(x, sw.observed_overlap, s=14, color=S.GATEWAY, edgecolor=S.SURF, lw=0.8, zorder=4)
    ax.text(x[0] + 0.15, sw.observed_overlap.iloc[0], "observed", fontsize=S.FS_SMALL, va="center", ha="left")
    ax.text(x[0] + 0.05, 10, "null mean ± 1 SD",
            fontsize=S.FS_SMALL, va="center", ha="left", color=S.INK2)
    ax.set_xticks(x)
    ax.set_xlim(92.6, 97.3)
    ax.set_xlabel("Percentile threshold")
    ax.set_ylabel("Overlap (cells)")
    S.ygrid(ax)
    for _, r in sw.iterrows():
        src.append(dict(panel="c", percentile=int(r.percentile), observed=int(r.observed_overlap),
                        null_mean=r.null_mean_overlap, null_sd=r.null_sd_overlap, source="hilltop_threshold_sweep.csv"))

    # (d) Jaccard with enrichment over the null
    S.letter(fig, 96, 56, "d")
    txt(fig, 102, 56.6, "Jaccard and enrichment", fontweight="bold")
    ax = S.ax_mm(fig, 108, 66, 60, 28)
    ax.plot(x, sw.observed_jaccard, color=S.GATEWAY, lw=1.0, zorder=2)
    ax.scatter(x, sw.observed_jaccard, s=14, color=S.GATEWAY, edgecolor=S.SURF, lw=0.8, zorder=3)
    for _, r in sw.iterrows():
        if int(r.percentile) == 95:   # operating point: the one enrichment labelled (all five are in the caption)
            ax.text(r.percentile + 0.12, r.observed_jaccard + 0.012, f"{r.enrichment_over_null:.1f}× null",
                    ha="left", va="bottom", fontsize=S.FS_SMALL, color=S.INK)
        src.append(dict(panel="d", percentile=int(r.percentile), jaccard=r.observed_jaccard,
                        enrichment=r.enrichment_over_null, source="hilltop_threshold_sweep.csv"))
    ax.set_xticks(x)
    ax.set_xlim(92.6, 97.4)
    ax.set_ylim(0, 0.36)
    ax.set_xlabel("Percentile threshold")
    ax.set_ylabel("Jaccard overlap")
    S.ygrid(ax)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed7_values.csv", index=False)
    print(S.save(fig, "ed7_pancreas_hilltop_permutation"))


if __name__ == "__main__":
    main()
