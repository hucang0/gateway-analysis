"""Fig. 8: hub entry and the endocrine exits at E15.5, on the full-depth gateway sets.

Sources (archive paths under <original_root>, the others under <work_dir>):
  (a)    original/bmi_paper/exp/pancreas/results/pancreas/trained/embeddings.h5ad (X_umap, clusters)
  (b-d)  smoothed gateway score: analysis/exp/pancreas/results/gateway/pancreas/<pair>/bridge_diffused.npy (stored score
         of the original pipeline on the trained latent X_bmi_joint; display only, square-root scale up to the 99th
         percentile; Supplementary Note 5); gateway cells of the full-depth sets:
         comparators/contact_sets/pancreas__<pair>_cells.csv (86/159/162)
  (e-g)  heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/
         e15_genetest_<pair>.csv.gz (E15.5 glmGamPoi on the full-depth set; all tested genes),
         replication_<pair>_genes.csv (discovery bell/valley genes; confirmed_family = replicated, q < 0.1 with BH
         within the bell or valley family, in E14.5 cells selected without the tested genes),
         replication_e15_to_e14.csv (replicated/K, column confirmed)
  (h)    replication state of five genes across the three boundaries (replication_<pair>_genes.csv)
  (i,j)  pancreas_full.h5ad counts (log1p) in Pre-endocrine, gateway and endpoint cells (gateway cells removed from the
         two label groups); no test is drawn
  (k)    pancreas_full.h5ad counts; hilltop cells at the original operating point:
         original_analysis/pancreas/results/derived/pancreas/hilltop_cells_95.csv (group means z-scored across the four
         groups, as in the original renderer plot_expression_summary_heatmap)
Paths come from pancreas_common.py (imported as P here).
Outputs: <figures_dir>/fig9_pancreas.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig9_values.csv. Run: python analysis/figures/fig9_pancreas.py (or run.py).
Needs the adjustText package (labels in a and e-g).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.patches import Rectangle

import pancreas_common as P
import style as S

H = 168.0
PAIRS = [("Ngn3_high_EP__Pre-endocrine", "Ngn3 high EP_Pre-endocrine", "Hub entry", "Ngn3 high EP", "Pre-endocrine", 86),
         ("Pre-endocrine__Alpha", "Pre-endocrine_Alpha", "Alpha exit", "Pre-endocrine", "Alpha", 159),
         ("Pre-endocrine__Beta", "Pre-endocrine_Beta", "Beta exit", "Pre-endocrine", "Beta", 162)]
LABEL_GENES = {"Ngn3_high_EP__Pre-endocrine": ["Cck", "Tox3", "Spint1", "Krt7", "Rgs17", "Ttr", "Vim"],
               "Pre-endocrine__Alpha": ["Gch1", "Id2", "Lrpprc", "Pam", "Arx", "Ghrl", "Tmsb4x", "Tubb2b"],
               "Pre-endocrine__Beta": ["Pam", "Id2", "Lrpprc", "Ppib", "Tubb3"]}
DECISION_STATE_GENES = ["Gch1", "Qdpr", "Ddc", "Id2", "Pax6", "Ins1", "Gcg"]


def txt(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / H, s, va="top", **kw)


def panel_a(fig, B, src):
    """(a) E15.5 UMAP coloured by cell type, with direct labels."""
    S.letter(fig, 0, 1.5, "a")
    txt(fig, 6, 2.1, "Cell type", fontweight="bold")
    ax = S.ax_mm(fig, 4.5, 8, 40, 42)
    xy = B.umap
    order = ["Ductal", "Ngn3 low EP", "Delta", "Epsilon", "Ngn3 high EP", "Pre-endocrine", "Beta", "Alpha"]
    for t in order:
        m = B.cell_types == t
        ax.scatter(xy[m, 0], xy[m, 1], s=0.9, c=P.TYPE_COL[t], lw=0, rasterized=True, alpha=0.9)
    P.umap_axes(ax, xy)
    texts = []
    for t in order:
        m = B.cell_types == t
        mx, my = np.median(xy[m], axis=0)
        texts.append(ax.text(mx, my, t, fontsize=S.FS_SMALL, ha="center", va="center", color=S.INK,
                             bbox=dict(boxstyle="round,pad=0.12", fc=S.SURF, ec="none", alpha=0.75)))
        src.append(dict(panel="a", cell_type=t, n=int(m.sum()), colour=P.TYPE_COL[t],
                        source="embeddings.h5ad (X_umap, clusters)"))
    adjust_text(texts, ax=ax, expand=(1.1, 1.3), arrowprops=dict(arrowstyle="-", lw=0.4, color=S.INK2))
    P.umap_frame(ax, xy)


def panel_bcd(fig, B, src):
    """(b-d) smoothed gateway score of the original pipeline with the full-depth gateway cells (crosses), per pair."""
    cmap = S.seq_cmap("orange")
    for k, (tag, v1dir, lab, a, b, n) in enumerate(PAIRS):
        x0 = 47 + k * 44
        S.letter(fig, x0 - 1, 1.5, "bcd"[k])
        txt(fig, x0 + 5, 2.1, lab, fontweight="bold")
        txt(fig, x0 + 5, 5.4, f"{a}–{b}", fontsize=S.FS_SMALL, color=S.INK2)
        ax = S.ax_mm(fig, x0, 8, 40, 40)
        s = P.v1_smoothed(v1dir)
        q99 = float(np.percentile(s, 99))
        sc = np.sqrt(np.clip(s / q99, 0, 1))   # display: square-root scale
        z0 = s <= 0
        ax.scatter(B.umap[z0, 0], B.umap[z0, 1], s=0.9, c="#e6e5df", lw=0, rasterized=True)
        o = np.where(~z0)[0][np.argsort(sc[~z0])]
        ax.scatter(B.umap[o, 0], B.umap[o, 1], s=0.9, c=sc[o], cmap=cmap, vmin=0, vmax=1, lw=0, rasterized=True)
        g = P.frozen_gateway_mask(B.obs_names, tag)
        assert g.sum() == n
        ax.scatter(B.umap[g, 0], B.umap[g, 1], marker="x", s=3.5, c=S.GATEWAY, lw=0.4, zorder=3)
        P.umap_axes(ax, B.umap)
        src.append(dict(panel="bcd"[k], pair=f"{a}|{b}", n_gateway_frozen=int(g.sum()), score_max=float(s.max()),
                        score_q99=q99, share_zero=float(z0.mean()),
                        source=f"gateway/pancreas/{v1dir}/bridge_diffused.npy; comparators/contact_sets/"
                               f"pancreas__{tag}_cells.csv"))
    # shared legend / colour bar
    cax = S.ax_mm(fig, 90, 51.0, 21, 1.8)
    import matplotlib as mpl
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, orientation="horizontal",
                                   norm=mpl.colors.Normalize(0, 1))
    cb.set_ticks([0, 1], labels=["0", "99th pct."])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=S.FS_SMALL, length=1.5, pad=1)
    txt(fig, 117, 50.6, "smoothed gateway score", fontsize=S.FS_SMALL, color=S.INK2)
    lg = S.ax_mm(fig, 47, 50.0, 40, 4)
    lg.axis("off")
    lg.set_xlim(0, 40)
    lg.set_ylim(0, 1)
    lg.scatter([1.5], [0.5], marker="x", s=10, c=S.GATEWAY, lw=0.7)
    lg.text(3.2, 0.5, "full-depth gateway set", fontsize=S.FS_SMALL, va="center")


def quadrant(fig, ax, tag, src, letter_):
    """One of panels e-g: E15.5 effects against both flanks for all tested genes (grey) and the discovery genes
    (filled if replicated at E14.5); genes at the +-10 glmGamPoi clamp are drawn as squares in the corner."""
    e = pd.read_csv(P.REP / f"e15_genetest_{tag}.csv.gz")
    g = pd.read_csv(P.REP / f"replication_{tag}_genes.csv")
    x_all, y_all = -e.lfc_A.to_numpy(float), -e.lfc_B.to_numpy(float)
    ax.scatter(x_all, y_all, s=1.0, c="#d6d5cf", lw=0, rasterized=True, zorder=1)
    gx, gy = -g.lfc_A.to_numpy(float), -g.lfc_B.to_numpy(float)
    conf = g.confirmed_family.to_numpy(bool)
    ax.scatter(gx[conf], gy[conf], s=10, c=S.INK, lw=0, zorder=3)
    ax.scatter(gx[~conf], gy[~conf], s=10, facecolor=S.SURF, edgecolor=S.INK, lw=0.7, zorder=3)
    capped = (np.abs(gx) >= 9.99) | (np.abs(gy) >= 9.99)   # glmGamPoi lfc capped at +/-10
    lim = max(np.abs(gx[~capped]).max(), np.abs(gy[~capped]).max()) * 1.18
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    for i in np.where(capped)[0]:
        ax.scatter([np.sign(gx[i]) * lim * 0.95], [np.sign(gy[i]) * lim * 0.95], marker="s", s=9, facecolor=S.SURF,
                   edgecolor=S.INK, lw=0.7, zorder=4)
        ax.text(np.sign(gx[i]) * lim * 0.88, np.sign(gy[i]) * lim * 0.95, f"{g.gene.iloc[i]} (off scale)",
                fontsize=S.FS_SMALL, fontstyle="italic", ha="left", va="center", color=S.INK2)
    ax.axhline(0, color=S.BASE, lw=0.5, zorder=0)
    ax.axvline(0, color=S.BASE, lw=0.5, zorder=0)
    texts = []
    pts = list(zip(gx[~capped], gy[~capped]))
    for gene in LABEL_GENES[tag]:
        r = g[g.gene == gene]
        if r.empty:
            continue
        r = r.iloc[0]
        texts.append(ax.text(-r.lfc_A, -r.lfc_B, gene, fontsize=S.FS_SMALL, fontstyle="italic",
                             fontweight="bold" if r.confirmed_family else "normal", color=S.INK, zorder=5))
    adjust_text(texts, x=[p_[0] for p_ in pts], y=[p_[1] for p_ in pts], ax=ax, expand=(1.3, 1.5),
                arrowprops=dict(arrowstyle="-", lw=0.4, color=S.INK2))
    rep = pd.read_csv(P.REP / "replication_e15_to_e14.csv")
    pair = {"Ngn3_high_EP__Pre-endocrine": "Ngn3 high EP|Pre-endocrine", "Pre-endocrine__Alpha": "Pre-endocrine|Alpha",
            "Pre-endocrine__Beta": "Pre-endocrine|Beta"}[tag]
    rb = rep[(rep.pair == pair) & (rep.family == "bell")].iloc[0]
    rv = rep[(rep.pair == pair) & (rep.family == "valley")].iloc[0]
    nb, nv = int((g.direction == "bell").sum()), int((g.direction == "valley").sum())
    assert nb == rb.K and nv == rv.K
    assert int((conf & (g.direction == "bell")).sum()) == rb.confirmed
    ax.text(0.03, 0.97, f"bell {int(rb.confirmed)}/{nb}", transform=ax.transAxes, fontsize=S.FS_SMALL,
            va="top", ha="left", color=S.INK)
    ax.text(0.97, 0.03, f"valley {int(rv.confirmed)}/{nv}", transform=ax.transAxes, fontsize=S.FS_SMALL,
            va="bottom", ha="right", color=S.INK)
    S.xgrid(ax)
    S.ygrid(ax)
    src.append(dict(panel=letter_, pair=pair, n_tested=len(e), bell_K=nb, bell_confirmed=int(rb.confirmed), valley_K=nv,
                    valley_confirmed=int(rv.confirmed), labelled=";".join(LABEL_GENES[tag]),
                    source=f"gate2_tmm_groups/e15_genetest_{tag}.csv.gz; replication_{tag}_genes.csv; "
                           "replication_e15_to_e14.csv"))


def panels_eh(fig, src, y0):
    """Panels e-g (one quadrant per boundary) and h (replication of five genes across the boundaries)."""
    for k, (tag, v1dir, lab, a, b, n) in enumerate(PAIRS):
        x0 = 11 + k * 45
        S.letter(fig, x0 - 11, y0, "efg"[k])
        txt(fig, x0 - 5, y0 + 0.6, f"{lab}", fontweight="bold")
        ax = S.ax_mm(fig, x0, y0 + 7, 32, 32)
        quadrant(fig, ax, tag, src, "efg"[k])
        ax.set_xlabel(f"log2 (gateway / {a})", fontsize=S.FS_SMALL, labelpad=1)
        ax.set_ylabel(f"log2 (gateway / {b})", fontsize=S.FS_SMALL, labelpad=1)
    # (h) cross-boundary replication matrix
    S.letter(fig, 137, y0, "h")
    txt(fig, 143, y0 + 0.6, "Across boundaries", fontweight="bold")
    ax = S.ax_mm(fig, 152, y0 + 9, 26, 26)
    genes = ["Cck", "Pam", "Id2", "Lrpprc", "Gch1"]
    for j, (tag, _, lab, _, _, _) in enumerate(PAIRS):
        g = pd.read_csv(P.REP / f"replication_{tag}_genes.csv").set_index("gene")
        for i, gene in enumerate(genes):
            if gene in g.index:
                r = g.loc[gene]
                ax.scatter([j], [i], s=24, marker="o" if r.direction == "bell" else "v",
                           facecolor=S.INK if r.confirmed_family else S.SURF, edgecolor=S.INK, lw=0.8, zorder=3)
                state = "confirmed" if r.confirmed_family else "discovery, not replicated"
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=S.FS_SMALL, color=S.MUTED)
                state = "not frozen"
            src.append(dict(panel="h", gene=gene, boundary=lab, state=state,
                            source=f"gate2_tmm_groups/replication_{tag}_genes.csv"))
    ax.set_xticks(range(3), ["hub\nentry", "alpha\nexit", "beta\nexit"], fontsize=S.FS_SMALL)
    ax.set_yticks(range(len(genes)), genes, fontstyle="italic", fontsize=S.FS_SMALL)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(len(genes) - 0.5, -0.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(len(genes) - 1):
        ax.axhline(i + 0.5, color=S.GRID, lw=0.4)
    lg2 = S.ax_mm(fig, 11, y0 + 46, 120, 3.5)
    lg2.axis("off")
    lg2.set_xlim(0, 120)
    lg2.set_ylim(0, 1)
    lg2.scatter([1], [0.5], s=4, c="#d6d5cf", lw=0)
    lg2.text(2.5, 0.5, "all tested genes", fontsize=S.FS_SMALL, va="center")
    lg2.scatter([27], [0.5], s=10, c=S.INK, lw=0)
    lg2.text(28.5, 0.5, "replicated at E14.5", fontsize=S.FS_SMALL, va="center")
    lg2.scatter([54], [0.5], s=10, facecolor=S.SURF, edgecolor=S.INK, lw=0.7)
    lg2.text(55.5, 0.5, "discovery, not replicated", fontsize=S.FS_SMALL, va="center")


def gch1_panel(fig, B, ax, tag, endpoint, src, letter_):
    """One of panels i, j: Gch1 log1p counts in Pre-endocrine, gateway and endpoint cells (median and IQR)."""
    g = P.frozen_gateway_mask(B.obs_names, tag)
    pre = (B.cell_types == "Pre-endocrine") & ~g
    end = (B.cell_types == endpoint) & ~g
    x = B.log1p("Gch1")
    groups = [("Pre-endocrine", pre, P.PRE_C), ("Gateway", g, S.GATEWAY), (endpoint, end, P.TYPE_COL[endpoint])]
    rng = np.random.default_rng(0)  # jitter only
    for i, (lab, m, col) in enumerate(groups):
        v = x[m]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(Rectangle((i - 0.24, q1), 0.48, max(q3 - q1, 0.02), fc=col, alpha=0.2, ec="none", zorder=1))
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v + rng.uniform(-0.06, 0.06, len(v)), s=2.2, c=col,
                   alpha=0.6 if lab != "Gateway" else 0.85, lw=0, rasterized=True, zorder=2)
        ax.plot([i - 0.3, i + 0.3], [med, med], color=S.INK, lw=1.2, zorder=3, solid_capstyle="butt")
        src.append(dict(panel=letter_, group=lab, n=int(m.sum()), median=med, q25=q1, q75=q3,
                        source=f"pancreas_full.h5ad counts (Gch1); contact_sets/pancreas__{tag}_cells.csv"))
    ax.set_xticks(range(3), [lab for lab, _, _ in groups], fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylabel("Gch1 log1p counts")
    S.ygrid(ax)


def panel_k(fig, B, ax, src):
    """(k) mean log1p counts of decision-state genes per group, z-scored across the four groups (population SD).
    The groups overlap: hilltop cells keep their labels and also count in the Pre-endocrine, Alpha or Beta group."""
    hill = P.hilltop_mask(B)
    groups = [("Pre-endocrine", B.cell_types == "Pre-endocrine"), ("Hilltop", hill), ("Alpha", B.cell_types == "Alpha"),
              ("Beta", B.cell_types == "Beta")]
    mat = np.array([[B.log1p(gn)[m].mean() for _, m in groups] for gn in DECISION_STATE_GENES])
    z = (mat - mat.mean(1, keepdims=True)) / np.maximum(mat.std(1, keepdims=True), 1e-6)
    im = ax.imshow(z, aspect="auto", cmap=P.diverging_cmap(), vmin=-2, vmax=2)
    ax.set_xticks(range(4), [gname for gname, _ in groups], fontsize=S.FS_SMALL, rotation=30, ha="right")
    ax.set_yticks(range(len(DECISION_STATE_GENES)), DECISION_STATE_GENES, fontstyle="italic", fontsize=S.FS_SMALL)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(DECISION_STATE_GENES), 1), minor=True)
    ax.grid(which="minor", color=S.SURF, lw=1.0)
    ax.tick_params(which="minor", length=0)
    for i, gn in enumerate(DECISION_STATE_GENES):
        for j, (gname, m) in enumerate(groups):
            src.append(dict(panel="k", gene=gn, group=gname, n=int(m.sum()), mean_log1p=mat[i, j], z=z[i, j],
                            source="pancreas_full.h5ad counts; derived/pancreas/hilltop_cells_95.csv"))
    return im


def main():
    """Draw panels a-k and write the panel source table."""
    src = []
    B = P.Bundle()
    fig = S.figure(H)
    panel_a(fig, B, src)
    panel_bcd(fig, B, src)
    panels_eh(fig, src, 58.0)
    y0 = 115.0
    for k, (tag, endpoint, letter_) in enumerate((("Pre-endocrine__Alpha", "Alpha", "i"),
                                                   ("Pre-endocrine__Beta", "Beta", "j"))):
        x0 = 12 + k * 56
        S.letter(fig, x0 - 12, y0, letter_)
        txt(fig, x0 - 6, y0 + 0.6, f"Gch1, {endpoint.lower()} exit", fontweight="bold")
        ax = S.ax_mm(fig, x0, y0 + 8, 42, 36)
        gch1_panel(fig, B, ax, tag, endpoint, src, letter_)
    S.letter(fig, 122, y0, "k")
    txt(fig, 128, y0 + 0.6, "Top-percentile set (95th)", fontweight="bold")
    ax = S.ax_mm(fig, 140, y0 + 8, 26, 34)
    im = panel_k(fig, B, ax, src)
    cax = S.ax_mm(fig, 168, y0 + 8, 2.0, 20)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-2, 0, 2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=S.FS_SMALL, length=1.5)
    cax.set_title("z", fontsize=S.FS_SMALL, pad=3)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig9_values.csv", index=False)
    print(S.save(fig, "fig9_pancreas"))


if __name__ == "__main__":
    main()
