"""Fig. 6: gateway cells at gastrulation fate boundaries.

(a)        full-atlas UMAP (obsm X_umap; obs celltype_gateway) of <original_root>/
           original/bmi_paper/exp/gastrulation/results/gastrulation/trained/embeddings.h5ad (config/datasets.json);
           the eight cell types of the four tested boundaries in darker grey with direct labels (letters of their
           panels b, e, h, k).
(b,e,h,k)  gateway cells of the full-depth sets: <work_dir>/comparators/contact_sets/gastrulation__<pair>.npz
           (gateway_idx; locked interface test on the trained BMI-scVI latent X_bmi_joint, identical to the
           interface-test calibration run, contact_sets_summary.csv); boundary category and third-state flag from
           <work_dir>/evidence_table/master_table.csv.
(c,f,i)    discovery genes (discovery pools), discovery effect vs held-out effect, each at the binding flank (the
           weaker of the two flank contrasts): <work_dir>/heldout/gastrulation/out/run_offset_tmm_groups/
           frozen_genes.csv and confirmation/confirmed_<B>.csv. A gene replicates at q < 0.1 (one-sided test in its
           discovery direction, BH over the discovery genes of the boundary; column confirmed).
(d,g,j)    replicated genes, held-out effect against each flank: confirmation/confirmed_<B>.csv (lfc_A_conf, lfc_B_conf)
lfc = log2(flank / gateway) (gene-test convention); drawn as log2(gateway / flank) = -lfc.
Outputs: <figures_dir>/fig7_gastrulation.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig7_values.csv. Run: python analysis/figures/fig7_gastrulation.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import h5py
import numpy as np
import pandas as pd

import style as S

EMB = P.original("original/bmi_paper/exp/gastrulation/results/gastrulation/trained/embeddings.h5ad")
CS = P.out("comparators") / "contact_sets"
R = P.out("heldout/gastrulation") / "out/run_offset_tmm_groups"
MT = P.out("evidence_table") / "master_table.csv"
B = [  # key, A, B, pair_short (master table), tag, short A, short B, panel letters (UMAP crop, discovery vs held-out,
      # held-out vs each flank)
    ("APS_DE", "Anterior Primitive Streak", "Def. endoderm", "APS–DE",
     "gastrulation__Anterior_Primitive_Streak__Def._endoderm", "APS", "DE", ("b", "c", "d")),
    ("PAR_SOM", "Paraxial mesoderm", "Somitic mesoderm", "Paraxial–Somitic",
     "gastrulation__Paraxial_mesoderm__Somitic_mesoderm", "paraxial", "somitic", ("e", "f", "g")),
    ("FMH_NC", "Forebrain-Midbrain-Hindbrain", "Neural crest", "FMH–NC",
     "gastrulation__Forebrain-Midbrain-Hindbrain__Neural_crest", "FMH", "neural crest", ("h", "i", "j")),
    ("HAE_MIX", "Haematoendothelial progenitors", "Mixed mesoderm", "Haemato.–Mixed",
     "gastrulation__Haematoendothelial_progenitors__Mixed_mesoderm", "haemato-endothelial", "mixed mesoderm",
     ("k", None, None)),
]
TITLE = {"APS_DE": "Anterior primitive streak–definitive endoderm", "PAR_SOM": "Paraxial–somitic mesoderm",
         "FMH_NC": "Fore/mid/hindbrain–neural crest", "HAE_MIX": "Haemato-endothelial progenitors–mixed mesoderm"}
LABEL_SHORT = {"Anterior Primitive Streak": "Anterior primitive streak", "Def. endoderm": "Definitive endoderm",
               "Forebrain-Midbrain-Hindbrain": "Fore/mid/hindbrain", "Haematoendothelial progenitors":
               "Haemato-endothelial progenitors"}
H = 197.5  # no footer
ROW_TITLE = {"APS_DE": "Anterior primitive streak (A)–definitive endoderm (B)",
             "PAR_SOM": "Paraxial mesoderm (A)–somitic mesoderm (B)",
             "FMH_NC": "Forebrain/midbrain/hindbrain (A)–neural crest (B)"}


def load_atlas():
    """UMAP coordinates, celltype_gateway labels and cell names of the gastrulation embedding (read with h5py)."""
    with h5py.File(EMB, "r") as f:
        o = f["obs"]
        ct = o["celltype_gateway"]
        cats = np.array([c.decode() if isinstance(c, bytes) else c for c in ct["categories"][:]])
        lab = cats[ct["codes"][:]]
        idx = np.array([i.decode() for i in o[o.attrs["_index"]][:]])
        U = f["obsm"]["X_umap"][:]
    return U, lab, idx


def text(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / 180, 1 - y / H, s, va="top", **kw)


def crop(U, mask, pad=0.18):
    lo = np.percentile(U[mask], 3, axis=0)
    hi = np.percentile(U[mask], 97, axis=0)
    c, half = (lo + hi) / 2, (hi - lo).max() / 2 * (1 + pad)
    return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)


def binding(a, b, direction):
    """Binding-flank effect: the smaller of the two log2(gateway / flank) values for bell genes, the larger for valley
    genes (the contrast that limits the call)."""
    e = np.c_[a, b]
    return np.where(direction == "bell", e.min(1), e.max(1))


def side_labels(ax, items, xlim, ylim):
    """items: (text, x, y). Labels in left/right margin columns with leader lines to (x, y)."""
    (x0, x1), (y0, y1) = xlim, ylim
    xc = (x0 + x1) / 2
    for side in ("L", "R"):
        sub = sorted([t for t in items if (t[1] <= xc) == (side == "L")], key=lambda t: -t[2])
        if not sub:
            continue
        n = len(sub)
        ys = np.linspace(y1 - 0.12 * (y1 - y0), y0 + 0.12 * (y1 - y0), n) if n > 1 else [sub[0][2]]
        xl = x0 + 0.005 * (x1 - x0) if side == "L" else x1 - 0.005 * (x1 - x0)
        for (t, x, y), yl in zip(sub, ys):
            ax.annotate(t, (x, y), (xl, yl), fontsize=S.FS_SMALL, color=S.INK, ha="left" if side == "L" else "right",
                        va="center", zorder=6, arrowprops=dict(arrowstyle="-", lw=0.4, color=S.INK2, shrinkA=1,
                                                               shrinkB=1))


def main():
    """Draw panels a-k and write the panel source table."""
    U, lab, idx = load_atlas()
    mt = pd.read_csv(MT)
    mt = mt[mt.atlas == "Gastrulation"].set_index("pair_short")
    fz = pd.read_csv(R / "frozen_genes.csv")
    src = []
    fig = S.figure(H)
    rng = np.random.default_rng(0)  # draw order only
    order = rng.permutation(len(U))

    # ---------------- (a) atlas ------------------------------------------------------------------------------
    S.letter(fig, 0, 1.5, "a")
    text(fig, 6, 2.1, "Gastrulation atlas", fontweight="bold")
    axA = S.ax_mm(fig, 2, 7.5, 106, 44)
    focal = [b[1] for b in B] + [b[2] for b in B]
    is_f = np.isin(lab, focal)
    axA.scatter(U[order, 0], U[order, 1], s=0.12, color="#dedcd6", lw=0, rasterized=True, zorder=1)
    axA.scatter(U[is_f, 0], U[is_f, 1], s=0.12, color="#8f8d87", lw=0, rasterized=True, zorder=2)
    xr = U[:, 0].max() - U[:, 0].min()
    xl = (U[:, 0].min() - 0.42 * xr, U[:, 0].max() + 0.42 * xr)
    yl = (U[:, 1].min() - 0.02 * xr, U[:, 1].max() + 0.02 * xr)
    axA.set_xlim(*xl)
    axA.set_ylim(*yl)
    axA.set_aspect("equal", adjustable="datalim")
    axA.axis("off")
    items = []
    letter_of = {}
    for key, a, bb, ps, tag, sa, sb, lets in B:
        letter_of[a] = letter_of[bb] = lets[0]
    for t in focal:
        cx, cy = np.median(U[lab == t], axis=0)
        items.append((f"{LABEL_SHORT.get(t, t)} ({letter_of[t]})", cx, cy))
        src.append(dict(panel="a", cell_type=t, n_cells=int((lab == t).sum()), umap_median_x=cx, umap_median_y=cy,
                        source="embeddings.h5ad obs celltype_gateway, obsm X_umap"))
    side_labels(axA, items, axA.get_xlim(), axA.get_ylim())

    # ---------------- (b, e, h, k) UMAP crops: flank cells and full-depth gateway cells per boundary -----------------
    rows = {"APS_DE": 57.5, "PAR_SOM": 102.5, "FMH_NC": 147.5}
    umap_w = 31.0
    for key, a, bb, ps, tag, sa, sb, lets in B:
        z = np.load(CS / f"{tag}.npz")
        g = z["gateway_idx"]
        cells = pd.read_csv(CS / f"{tag}_cells.csv")
        assert (idx[cells.row.to_numpy()] == cells.obs_name.to_numpy()).all()
        r = mt.loc[ps]
        assert int(r.g1_n_gateway) == len(g)
        if key == "HAE_MIX":
            x0, y0, w = 134.0, 13.0, 37.0
            S.letter(fig, 114.0, 1.5, lets[0])
            text(fig, 120.0, 2.1, "Haemato-endothelial progenitors (A)–", fontweight="bold")
            text(fig, 120.0, 5.2, "mixed mesoderm (B)", fontweight="bold")
        else:
            Y = rows[key]
            x0, y0, w = 12.0, Y + 11.0, umap_w
            S.letter(fig, 0, Y + 6.0, lets[0])
            text(fig, 2, Y, ROW_TITLE[key], fontweight="bold")
        crop_ = crop(U, np.isin(lab, [a, bb]))
        ax = S.ax_mm(fig, x0, y0, w, w)
        (cx0, cx1), (cy0, cy1) = crop_
        inb = (U[:, 0] > cx0) & (U[:, 0] < cx1) & (U[:, 1] > cy0) & (U[:, 1] < cy1)
        mA, mB = lab == a, lab == bb
        oth = inb & ~mA & ~mB
        ax.scatter(U[oth, 0], U[oth, 1], s=0.5, color=S.BG_CELLS, alpha=0.6, lw=0, rasterized=True, zorder=1)
        for m, col in ((mA, S.FLANK_A), (mB, S.FLANK_B)):
            sel = m & inb
            ax.scatter(U[sel, 0], U[sel, 1], s=0.8, color=col, alpha=0.75, lw=0, rasterized=True, zorder=2)
        ax.scatter(U[g, 0], U[g, 1], s=2.6, color=S.GATEWAY, edgecolor=S.SURF, linewidth=0.2, rasterized=True,
                   zorder=3)
        ax.set_xlim(cx0, cx1)
        ax.set_ylim(cy0, cy1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(S.BASE)
            sp.set_linewidth(0.5)
        flag = str(r.g1_third_state) == "True"
        desc = r.category + ("; third-state contact" if flag else "")
        ax.set_title(desc, fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
        src.append(dict(panel=lets[0], boundary=key, n_gateway=len(g), n_A=int(mA.sum()), n_B=int(mB.sum()),
                        category=r.category, third_state_full=flag,
                        source=f"comparators/contact_sets/{tag}.npz; evidence_table/master_table.csv"))
    # key for the UMAP panels (under k)
    lg = S.ax_mm(fig, 114, 52.0, 66, 3.4)
    lg.axis("off")
    lg.set_xlim(0, 66)
    lg.set_ylim(0, 1)
    for xx, col, t in ((0, S.GATEWAY, "gateway cells"), (20, S.FLANK_A, "state A"), (33.5, S.FLANK_B, "state B"),
                       (47, S.BG_CELLS, "other cells")):
        lg.scatter([xx + 1], [0.5], s=9, color=col, lw=0)
        lg.text(xx + 2.4, 0.5, t, fontsize=S.FS_SMALL, va="center", color=S.INK)

    # ---------------- gene panels (c,f,i) and (d,g,j) ---------------------------------------------------------------
    for key, a, bb, ps, tag, sa, sb, lets in B[:3]:
        Y = rows[key]
        y0 = Y + 11.0
        conf = pd.read_csv(R / f"confirmation/confirmed_{key}.csv").set_index("gene")
        fr = fz[fz.boundary == key].set_index("gene")
        conf = conf.reindex(fr.index)
        dirn = fr.direction.to_numpy()
        xd = binding(-fr.lfc_A.to_numpy(float), -fr.lfc_B.to_numpy(float), dirn)
        yc = binding(-conf.lfc_A_conf.to_numpy(float), -conf.lfc_B_conf.to_numpy(float), dirn)
        isc = conf.confirmed.astype(bool).to_numpy()
        tested = conf.tested_conf.astype(bool).to_numpy() & np.isfinite(yc)
        ok = np.abs(xd) < 9.99   # |log2 FC| = 10 is the glmGamPoi clamp: such genes are drawn at the edge as diamonds
        lim_lo = min(-0.8, np.nanmin(np.r_[xd[ok], yc[tested]]) - 0.3)
        lim_hi = max(1.5, np.nanmax(np.r_[xd[ok], yc[tested]]) + 0.3)
        pad = 0.025 * (lim_hi - lim_lo)
        clipped = (xd < lim_lo + pad) | (xd > lim_hi - pad)
        xd_d = np.clip(xd, lim_lo + pad, lim_hi - pad)
        # (c, f, i)
        ax = S.ax_mm(fig, 66, y0, 36, 28)
        S.letter(fig, 55.0, Y + 6.0, lets[1])
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=S.GRID, lw=0.6, zorder=0)
        ax.axhline(0, color=S.BASE, lw=0.5, zorder=0)
        ax.axvline(0, color=S.BASE, lw=0.5, zorder=0)
        for sel, fc in ((tested & isc, S.INK), (tested & ~isc, S.SURF)):
            for mk, cs in (("o", sel & ~clipped), ("D", sel & clipped)):
                ax.scatter(xd_d[cs], yc[cs], s=8, marker=mk, facecolor=fc, edgecolor=S.INK, lw=0.6, zorder=3)
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.set_xlabel("Discovery pools (binding flank)", labelpad=1)
        ax.set_ylabel("Held-out pools", labelpad=1)
        nb, nbc = int((dirn == "bell").sum()), int((isc & (dirn == "bell")).sum())
        nv, nvc = int((dirn == "valley").sum()), int((isc & (dirn == "valley")).sum())
        ax.set_title(f"{nbc} of {nb} bell genes replicated", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
        if key == "APS_DE":  # marker key (was in the footer)
            from matplotlib.lines import Line2D
            hd = [Line2D([], [], ls="", marker="o", ms=3.2, mfc=fc, mec=S.INK, mew=0.6) for fc in (S.INK, S.SURF)]
            ax.legend(hd, ["replicated", "not replicated"], loc="upper left", fontsize=S.FS_SMALL, handletextpad=0.2,
                      borderaxespad=0.3, labelspacing=0.3)
        if len(fr) <= 12:
            label_points(ax, [(gn, xd_d[i], yc[i]) for i, gn in enumerate(fr.index) if tested[i]], lim_lo, lim_hi)
        for gi, gn in enumerate(fr.index):
            src.append(dict(panel=lets[1], boundary=key, gene=gn, direction=dirn[gi], discovery_binding=xd[gi],
                            heldout_binding=yc[gi], confirmed=bool(isc[gi]), tested_conf=bool(tested[gi]),
                            source="heldout/gastrulation/out/run_offset_tmm_groups/frozen_genes.csv; "
                                   f"confirmation/confirmed_{key}.csv"))
        # (d, g, j)
        ax = S.ax_mm(fig, 129, y0, 36, 28)
        S.letter(fig, 117.5, Y + 6.0, lets[2])
        cg = fr.index[isc]
        xa = -conf.loc[cg, "lfc_A_conf"].to_numpy(float)
        ya = -conf.loc[cg, "lfc_B_conf"].to_numpy(float)
        lo2 = min(-0.8, np.nanmin(np.r_[xa, ya]) - 0.3)
        hi2 = max(1.5, np.nanmax(np.r_[xa, ya]) + 0.3)
        ax.axhline(0, color=S.BASE, lw=0.5, zorder=0)
        ax.axvline(0, color=S.BASE, lw=0.5, zorder=0)
        for v in (0.5, -0.5):
            ax.axhline(v, color=S.GRID, lw=0.4, zorder=0)
            ax.axvline(v, color=S.GRID, lw=0.4, zorder=0)
        ax.scatter(xa, ya, s=8, color=S.INK, lw=0, zorder=3)
        ax.set_xlim(lo2, hi2)
        ax.set_ylim(lo2, hi2)
        ax.set_xlabel(f"vs {sa} (A), held-out", labelpad=1)
        ax.set_ylabel(f"vs {sb} (B), held-out", labelpad=1)
        ax.set_title("Replicated genes against each flank", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
        if len(cg) <= 12:
            label_points(ax, [(gn, xa[i], ya[i]) for i, gn in enumerate(cg)], lo2, hi2)
        for gi, gn in enumerate(cg):
            src.append(dict(panel=lets[2], boundary=key, gene=gn, direction=fr.loc[gn, "direction"],
                            heldout_log2_gw_over_A=xa[gi], heldout_log2_gw_over_B=ya[gi], q_conf=conf.loc[gn, "q_conf"],
                            source=f"heldout/gastrulation/out/run_offset_tmm_groups/confirmation/confirmed_{key}.csv"))
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig7_values.csv", index=False)
    print(S.save(fig, "fig7_gastrulation"))


def label_points(ax, pts, lo, hi):
    """Italic gene labels with leader lines: two side columns for more than five points, otherwise greedy placement
    at the first non-overlapping offset inside the axes (a point gets no label if none fits)."""
    span = hi - lo
    if len(pts) > 5:  # side columns with leader lines
        step = 0.085 * span
        xc = np.median([p[1] for p in pts])
        for side in ("L", "R"):
            sub = sorted([p for p in pts if (p[1] <= xc) == (side == "L")], key=lambda t: -t[2])
            for k, (g, x, y) in enumerate(sub):
                yl = hi - 0.06 * span - k * step
                xl = lo + 0.03 * span if side == "L" else hi - 0.03 * span
                ax.annotate(g, (x, y), (xl, yl), fontsize=S.FS_SMALL, style="italic", color=S.INK,
                            ha="left" if side == "L" else "right", va="center", zorder=5,
                            arrowprops=dict(arrowstyle="-", lw=0.35, color=S.MUTED, shrinkA=1, shrinkB=2))
        return
    placed = []
    w_char, h = 0.033 * span, 0.065 * span
    offs = [(0.03, 0.03), (0.03, -0.05), (-0.03, 0.03), (-0.03, -0.05), (0.06, 0.10), (-0.06, 0.10),
            (0.06, -0.12), (-0.06, -0.12), (0.10, 0.0), (-0.10, 0.0), (0.0, 0.14), (0.0, -0.15)]
    for g, x, y in sorted(pts, key=lambda t: -t[2]):
        wl = w_char * len(g)
        for dx, dy in offs:
            ox, oy = x + dx * span, y + dy * span
            l = ox if dx >= 0 else ox - wl
            box = (l, oy - h / 2, l + wl, oy + h / 2)
            if box[0] < lo or box[2] > hi or box[1] < lo or box[3] > hi:
                continue
            if all(box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3] for p in placed):
                placed.append(box)
                ax.annotate(g, (x, y), (ox, oy), fontsize=S.FS_SMALL, style="italic", color=S.INK,
                            ha="left" if dx >= 0 else "right", va="center", zorder=5,
                            arrowprops=dict(arrowstyle="-", lw=0.35, color=S.MUTED, shrinkA=0, shrinkB=2))
                break


if __name__ == "__main__":
    main()
