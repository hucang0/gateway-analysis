"""Fig. 10: a replicable injury-associated program at proximal-tubule boundaries in mouse kidney.

(a, b) UMAP (obsm X_umap_bmi, as the original kidney figure) of the trained kidney embedding <original_root>/
       original/bmi_paper/exp/kidney/results/kidney/trained/embeddings.h5ad (config/datasets.json), obs cell_type and
       timepoint. Cell-type label positions are the median UMAP coordinates of each type (display only).
(c)    gateway cells of the full-depth sets at three boundaries: <work_dir>/comparators/contact_sets/
       kidney__<pair>_cells.csv (role = gateway; locked interface test on the trained BMI-scVI latent X_bmi_joint;
       counts identical to gate1_calibration/boundaries27.csv)
(d)    PTS3-NewPT1 bell genes of the discovery animals, tested in the held-out animals (strict design):
       <work_dir>/heldout/atlases/kidney/strict/gate2_tmm_groups/replication_PTS3__NewPT1_genes.csv
       (lfc_A, lfc_B = discovery log2(flank/gateway); lfc_A_conf, lfc_B_conf = held-out animals; confirmed_allK,
       q_conf_allK = replicated at q < 0.1, BH over all discovery genes of the boundary)
(e)    <work_dir>/heldout/atlases/kidney/replication_kidney_strict.csv (family = bell; identical to
       strict/.../replication_kidney.csv) and strict/gate2_tmm_groups/replication_<pair>_null_bell.npy (1,000
       expression-matched gene sets), for the three boundaries with the most discovery bell genes. PTS2-NewPT1 of
       panel c has no interface in the discovery animals, so (e) shows PTS1-NewPT1 instead.
(f)    <work_dir>/heldout/atlases/kidney/kidney_frozen_genes_confirmation_strict.csv (bell genes replicated at >= 2
       pairs)
Outputs: <figures_dir>/fig11_kidney.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig11_values.csv. Run: python analysis/figures/fig11_kidney.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import anndata as ad
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import style as S

EMB = P.original("original/bmi_paper/exp/kidney/results/kidney/trained/embeddings.h5ad")
CS = P.out("comparators") / "contact_sets"
KID = P.out("heldout/atlases") / "kidney"
STR = KID / "strict/gate2_tmm_groups"
MT = P.out("evidence_table") / "master_table.csv"
TIMES = ["sham", "4h", "12h", "2d", "14d", "6w"]
TIME_COL = [S.BG_CELLS] + [S.SEQ_BLUE_STEPS[i] for i in (3, 5, 7, 9, 11)]  # sham grey; IRI 4h-6w: steps 250-650
PT_TYPES = ["PTS1", "PTS2", "PTS3", "NewPT1", "NewPT2"]
EMPH = "#6f6e69"                                                  # emphasis grey for proximal-tubule types in (a)
BOUND = [("PTS3", "NewPT1"), ("PTS2", "PTS1"), ("PTS2", "NewPT1")]
REP_PAIRS = [("PTS2|PTS1", "PTS2__PTS1"), ("PTS3|NewPT1", "PTS3__NewPT1"), ("PTS1|NewPT1", "PTS1__NewPT1")]
H_FIG = 209.0


def text_fig(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / H_FIG, s, va="top", **kw)


def repel_labels(ax, xy, labels, fs, iters=400):
    """Nudge label anchors apart in display space so their boxes do not overlap (display only)."""
    fig = ax.figure
    dpi = fig.dpi
    pos = ax.transData.transform(np.asarray(xy, float))
    w = np.array([0.62 * fs * len(s) / 72 * dpi + 4 for s in labels])
    h = np.full(len(labels), 1.15 * fs / 72 * dpi)
    p = pos.copy()
    for _ in range(iters):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                dx, dy = p[j] - p[i]
                ox = (w[i] + w[j]) / 2 - abs(dx)
                oy = (h[i] + h[j]) / 2 - abs(dy)
                if ox > 0 and oy > 0:
                    moved = True
                    if oy < ox:
                        s_ = np.sign(dy) if dy != 0 else (1 if j % 2 else -1)
                        p[i, 1] -= s_ * oy / 2 * 1.05
                        p[j, 1] += s_ * oy / 2 * 1.05
                    else:
                        s_ = np.sign(dx) if dx != 0 else 1
                        p[i, 0] -= s_ * ox / 2 * 1.05
                        p[j, 0] += s_ * ox / 2 * 1.05
        if not moved:
            break
    return ax.transData.inverted().transform(p), ax.transData.inverted().transform(pos)


def umap_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)


def panel_ab(fig, U, obs, src):
    """(a) cell types, proximal-tubule types emphasized and labels repelled; (b) time after ischemia-reperfusion."""
    rng = np.random.default_rng(0)  # plotting order only
    order = rng.permutation(len(obs))
    ct = obs.cell_type.astype(str).to_numpy()
    # (a) cell types
    S.letter(fig, 0, 1.5, "a")
    text_fig(fig, 6, 2.1, "Cell types", fontweight="bold")
    ax = S.ax_mm(fig, 2, 8, 84, 54)
    pt = np.isin(ct, PT_TYPES)
    ax.scatter(U[order][~pt[order], 0], U[order][~pt[order], 1], s=0.05, c=S.BG_CELLS, lw=0, rasterized=True)
    ax.scatter(U[order][pt[order], 0], U[order][pt[order], 1], s=0.05, c=EMPH, lw=0, rasterized=True)
    umap_axes(ax)
    types = obs.cell_type.value_counts().index.tolist()
    cen = np.array([np.median(U[ct == t], axis=0) for t in types])
    new, old = repel_labels(ax, cen, types, S.FS_SMALL)
    for t, (x, y), (x0, y0) in zip(types, new, old):
        if np.hypot(*(ax.transData.transform((x, y)) - ax.transData.transform((x0, y0)))) > 6:
            ax.plot([x0, x], [y0, y], color=S.INK2, lw=0.4, zorder=3)
        ax.text(x, y, t, fontsize=S.FS_SMALL, ha="center", va="center", zorder=4,
                color=S.INK, fontweight="bold" if t in PT_TYPES else "normal",
                bbox=dict(boxstyle="square,pad=0.05", fc=(1, 1, 1, 0.7), ec="none"))
        src.append(dict(panel="a", cell_type=t, n=int((ct == t).sum()), umap1_median=x0, umap2_median=y0))
    # (b) time points (ordinal, single-hue ramp)
    S.letter(fig, 92, 1.5, "b")
    text_fig(fig, 98, 2.1, "Time after ischemia–reperfusion", fontweight="bold")
    ax = S.ax_mm(fig, 94, 8, 84, 54)
    tp = obs.timepoint.astype(str).to_numpy()
    cols = np.array([TIME_COL[TIMES.index(t)] for t in tp])
    ax.scatter(U[order, 0], U[order, 1], s=0.05, c=cols[order], lw=0, rasterized=True)
    umap_axes(ax)
    for i, (t, c) in enumerate(zip(TIMES, TIME_COL)):
        n = int((tp == t).sum())
        ax.add_patch(Rectangle((0.02 + i * 0.16, -0.075), 0.035, 0.03, transform=ax.transAxes, fc=c, ec="none",
                               clip_on=False))
        ax.text(0.06 + i * 0.16, -0.06, t, transform=ax.transAxes, fontsize=S.FS_SMALL, va="center", color=S.INK)
        src.append(dict(panel="b", timepoint=t, n=n, colour=c))


def panel_c(fig, U, obs, src, y0):
    """(c) flank cells and full-depth gateway cells of the three boundaries in BOUND, on the proximal-tubule region;
    asserts the gateway counts and the category (broad overlap zone) against the evidence table."""
    S.letter(fig, 0, y0, "c")
    text_fig(fig, 6, y0 + 0.6, "Gateway cells at three boundaries", fontweight="bold")
    ct = obs.cell_type.astype(str).to_numpy()
    mt = pd.read_csv(MT)
    ptmask = np.isin(ct, PT_TYPES)
    lo, hi = np.percentile(U[ptmask], [0.5, 99.5], axis=0)
    pad = 0.06 * (hi - lo)
    for k, (a, b) in enumerate(BOUND):
        tag = f"kidney__{a}__{b}"
        c = pd.read_csv(CS / f"{tag}_cells.csv")
        g = c.loc[c.role == "gateway", "row"].to_numpy()
        row = mt[(mt.atlas == "Kidney") & (mt.pair_short == f"{a}–{b}")].iloc[0]
        assert len(g) == int(row.g1_n_gateway) and row.category == "broad overlap zone"
        ax = S.ax_mm(fig, 2 + k * 60, y0 + 8, 55, 38)
        isg = np.zeros(len(ct), bool)
        isg[g] = True
        oth = ~(np.isin(ct, [a, b]) | isg)
        ax.scatter(U[oth, 0], U[oth, 1], s=0.05, c=S.BG_CELLS, lw=0, rasterized=True)
        for lab, col in ((a, S.FLANK_A), (b, S.FLANK_B)):
            m = (ct == lab) & ~isg
            ax.scatter(U[m, 0], U[m, 1], s=0.05, c=col, alpha=0.6, lw=0, rasterized=True)
        ax.scatter(U[isg, 0], U[isg, 1], s=0.12, c=S.GATEWAY, lw=0, rasterized=True)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        umap_axes(ax)
        ax.set_title(f"{a}–{b}", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
        # legend per panel
        for j, (lab, col) in enumerate(((a, S.FLANK_A), (b, S.FLANK_B), ("gateway", S.GATEWAY))):
            ax.scatter([0.03 + j * 0.27], [-0.05], s=9, c=col, lw=0, transform=ax.transAxes, clip_on=False)
            ax.text(0.055 + j * 0.27, -0.05, lab, transform=ax.transAxes, fontsize=S.FS_SMALL, va="center",
                    color=S.INK)
        src.append(dict(panel="c", pair=f"{a}|{b}", n_gateway=len(g), n_A=int((ct == a).sum()), n_B=int((ct == b).sum()),
                        third_state_full=bool(row.g1_third_state), category=row.category,
                        source=f"comparators/contact_sets/{tag}_cells.csv"))


def panel_d(fig, src, y0):
    """(d) the 25 PTS3-NewPT1 discovery bell genes: effects against each flank in the discovery and the held-out
    animals; replicated genes (22, asserted) in bold with a check mark."""
    S.letter(fig, 0, y0, "d")
    text_fig(fig, 6, y0 + 0.6, "PTS3–NewPT1 bell genes", fontweight="bold")
    g = pd.read_csv(STR / "replication_PTS3__NewPT1_genes.csv")
    g = g[g.direction == "bell"].copy()
    assert len(g) == 25 and int(g.confirmed_allK.sum()) == 22
    g["min_conf"] = np.minimum(-g.lfc_A_conf, -g.lfc_B_conf)
    g = g.sort_values(["confirmed_allK", "q_conf_allK"], ascending=[False, True]).reset_index(drop=True)
    n = len(g)
    top = y0 + 11
    hgt = 60
    axs = []
    for k, (title, ca, cb) in enumerate((("Discovery animals", "lfc_A", "lfc_B"),
                                        ("Held-out animals", "lfc_A_conf", "lfc_B_conf"))):
        ax = S.ax_mm(fig, 22 + k * 36, top, 31, hgt)
        for i, r in g.iterrows():
            va, vb = -r[ca], -r[cb]
            ax.plot([0, max(va, vb)], [i, i], color=S.GRID, lw=0.5, zorder=1)
            ax.scatter([va], [i], s=8, facecolor=S.SURF, edgecolor=S.INK, linewidth=0.6, zorder=3)
            ax.scatter([vb], [i], s=8, facecolor=S.INK, edgecolor=S.INK, linewidth=0.6, zorder=3)
        ax.axvline(0, color=S.INK2, lw=0.5)
        ax.set_ylim(n - 0.4, -0.8)
        ax.set_xlim(-0.6, 5.0)
        ax.set_xticks([0, 2, 4])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("log2 (gateway / flank)", labelpad=1)
        ax.set_title(title, fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
        S.xgrid(ax)
        axs.append(ax)
    for i, r in g.iterrows():
        conf = bool(r.confirmed_allK)
        axs[0].text(-0.08, i, r.gene, transform=axs[0].get_yaxis_transform(), ha="right", va="center",
                    fontsize=S.FS_SMALL, style="italic", color=S.INK if conf else S.MUTED,
                    fontweight="bold" if conf else "normal")
        axs[1].text(1.03, i, "✓" if conf else "✗",
                    transform=axs[1].get_yaxis_transform(), ha="left", va="center", fontsize=S.FS_SMALL,
                    color=S.INK if conf else S.MUTED, fontfamily=["DejaVu Sans"])
        src.append(dict(panel="d", gene=r.gene, disc_log2_gw_over_PTS3=-r.lfc_A, disc_log2_gw_over_NewPT1=-r.lfc_B,
                        disc_q=r.q, conf_log2_gw_over_PTS3=-r.lfc_A_conf, conf_log2_gw_over_NewPT1=-r.lfc_B_conf,
                        conf_q_allK=r.q_conf_allK, confirmed=conf,
                        source="heldout/atlases/kidney/strict/gate2_tmm_groups/replication_PTS3__NewPT1_genes.csv"))
    # legend
    lg = S.ax_mm(fig, 2, top + hgt + 8.5, 100, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 100)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=9, facecolor=S.SURF, edgecolor=S.INK, linewidth=0.6)
    lg.text(2.5, 0.5, "vs PTS3", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([14], [0.5], s=9, facecolor=S.INK, edgecolor=S.INK, linewidth=0.6)
    lg.text(15.5, 0.5, "vs NewPT1", fontsize=S.FS_SMALL, va="center", color=S.INK)


def panel_e(fig, src, y0):
    """(e) share of discovery bell genes replicated (Wilson CI) against 1,000 expression-matched gene sets."""
    S.letter(fig, 104, y0, "e")
    text_fig(fig, 110, y0 + 0.6, "Replication of discovery bell lists", fontweight="bold")
    rep = pd.read_csv(KID / "replication_kidney_strict.csv")
    rep = rep[rep.family == "bell"].set_index("pair")
    ax = S.ax_mm(fig, 130, y0 + 11, 38, 26)
    for i, (pair, fkey) in enumerate(REP_PAIRS):
        r = rep.loc[pair]
        null = np.load(STR / f"replication_{fkey}_null_bell.npy")
        assert len(null) == 1000
        vals, cnt = np.unique(np.round(null, 10), return_counts=True)
        for v_, c_ in zip(vals, cnt):
            hh = 0.62 * c_ / cnt.max()
            ax.plot([v_, v_], [i + 0.31 - hh, i + 0.31], color="#a9a8a2", lw=1.4, solid_capstyle="butt", zorder=1)
        ax.plot([r.null_q99] * 2, [i - 0.3, i + 0.3], color=S.INK2, lw=0.7, zorder=2)
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=S.INK, lw=1.0, zorder=3, solid_capstyle="butt")
        ax.scatter([r.rate], [i], s=16, color=S.GATEWAY, edgecolor=S.SURF, linewidth=0.8, zorder=4, clip_on=False)
        ax.text(-0.04, i, pair.replace("|", "–"), ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK,
                transform=ax.get_yaxis_transform())
        src.append(dict(panel="e", pair=pair, K=int(r.K), confirmed=int(r.confirmed), rate=r.rate, lo=r.ci_lo,
                        hi=r.ci_hi, null_mean=r.null_mean, null_q99=r.null_q99, p_vs_null=r.p_vs_null,
                        source=f"heldout/atlases/kidney/replication_kidney_strict.csv; "
                               f"strict/gate2_tmm_groups/replication_{fkey}_null_bell.npy"))
    ax.set_ylim(2.6, -0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.02, 1.03)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_xlabel("Share replicated", labelpad=1)
    S.xgrid(ax)
    lg = S.ax_mm(fig, 106, y0 + 5.2, 74, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 74)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=12, color=S.GATEWAY, lw=0)
    lg.text(2.4, 0.5, "observed", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.plot([15, 15], [0.2, 0.8], color="#a9a8a2", lw=1.4, solid_capstyle="butt")
    lg.text(16.4, 0.5, "matched gene sets", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.plot([39, 39], [0.15, 0.85], color=S.INK2, lw=0.7)
    lg.text(40.2, 0.5, "null 99th percentile", fontsize=S.FS_SMALL, va="center", color=S.INK)


def panel_f(fig, src, y0):
    """(f) bell genes replicated at two or more boundaries, with their state at each of the five boundaries."""
    S.letter(fig, 104, y0, "f")
    text_fig(fig, 110, y0 + 0.6, "Replicated bell genes shared across pairs", fontweight="bold")
    a = pd.read_csv(KID / "kidney_frozen_genes_confirmation_strict.csv")
    bell = a[a.direction == "bell"]
    conf = bell[bell.confirmed_allK.astype(bool)]
    vc = conf.gene.value_counts()
    genes = sorted(vc[vc >= 2].index.tolist(), key=lambda gname: (-vc[gname], gname))
    assert set(genes) == {"Vcam1", "Dock10", "Cp", "Rad51b", "Xkr4"}
    pairs = ["PTS2|PTS1", "PTS3|NewPT1", "PTS1|NewPT1", "PTS2|NewPT2", "PC1|PC2"]
    ax = S.ax_mm(fig, 125, y0 + 7, 45, 18)
    for j, p in enumerate(pairs):
        for i, gname in enumerate(genes):
            q = bell[(bell.pair == p) & (bell.gene == gname)]
            if q.empty:
                ax.scatter([j], [i], s=3, color=S.MUTED, lw=0)
                state = "not frozen"
            elif bool(q.confirmed_allK.iloc[0]):
                ax.scatter([j], [i], s=24, color=S.INK, lw=0)
                state = "confirmed"
            else:
                ax.scatter([j], [i], s=24, facecolor=S.SURF, edgecolor=S.INK, linewidth=0.7)
                state = "frozen, not confirmed"
            src.append(dict(panel="f", gene=gname, pair=p, state=state,
                            source="heldout/atlases/kidney/kidney_frozen_genes_confirmation_strict.csv"))
    ax.set_xlim(-0.6, len(pairs) - 0.4)
    ax.set_ylim(len(genes) - 0.5, -0.5)
    ax.set_xticks(range(len(pairs)), [p.replace("|", "–") for p in pairs], rotation=35, ha="right",
                  fontsize=S.FS_SMALL)
    ax.set_yticks(range(len(genes)), genes, fontsize=S.FS_SMALL, style="italic")
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=S.GRID, lw=0.4)
    lg = S.ax_mm(fig, 104, y0 + 36, 76, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 76)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=14, color=S.INK, lw=0)
    lg.text(2.4, 0.5, "replicated", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([17.5], [0.5], s=14, facecolor=S.SURF, edgecolor=S.INK, linewidth=0.7)
    lg.text(18.9, 0.5, "discovery, not replicated", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([52], [0.5], s=3, color=S.MUTED, lw=0)
    lg.text(53.4, 0.5, "not in discovery", fontsize=S.FS_SMALL, va="center", color=S.INK)


def main():
    """Draw panels a-f and write the panel source table."""
    src = []
    a = ad.read_h5ad(EMB, backed="r")
    obs = a.obs[["cell_type", "timepoint"]].copy()
    U = np.asarray(a.obsm["X_umap_bmi"], dtype=float)
    a.file.close()
    assert len(obs) == 126578 and obs.cell_type.nunique() == 26
    fig = S.figure(H_FIG)
    panel_ab(fig, U, obs, src)
    panel_c(fig, U, obs, src, 69.0)
    panel_d(fig, src, 122.0)
    panel_e(fig, src, 122.0)
    panel_f(fig, src, 169.5)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig11_values.csv", index=False)
    print(S.save(fig, "fig11_kidney"))


if __name__ == "__main__":
    main()
