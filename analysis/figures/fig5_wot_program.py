"""Fig. 4: an epithelial program marks the reprogramming transition window (WOT).

All panels use the count-split sets: gateway cells selected on the training fold (serum 81 cells, 2i/LIF 423 cells,
2i/LIF third-state flagged), genes tested on the test-fold counts (glmGamPoi, tmm_groups offset).

(a) serum bell genes against MET and iPSC cells sampled across the time course (channel-adjusted model):
    labels/gate2/wot_MET_IPS__none__table.csv (43 bell, 34 valley of 11,384 genes)
(b) pathway enrichment of those bell genes (pinned mouse libraries; background = genes tested, as 11,383 unique MGI
    symbols: Pisd and PISD collapse to one):
    enrichment/enrichment_all.csv.gz (source = the table above, list = bell)
(c) held-out genes against flanks from the same libraries (library-adjusted, primary analysis):
    heldout/wot/out/v2_serum_genes_glmgampoi_tmm_groups.csv.gz (3 bell, 4 valley)
    heldout/wot/out/v2_2i_genes_glmgampoi_tmm_groups.csv.gz (4 bell, 79 valley)
lfc_A, lfc_B are log2(flank / gateway) (gene-test convention); drawn as log2(gateway / flank) = -lfc. Genes beyond
the axis limits are drawn at the edge as diamonds. All inputs are under <work_dir>.
Outputs: <figures_dir>/fig5_wot_program.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig5_values.csv. Run: python analysis/figures/fig5_wot_program.py (or run.py).
Needs the adjustText package (gene labels).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from adjustText import adjust_text

import style as S

T23 = P.out("labels") / "gate2/wot_MET_IPS__none__table.csv"
ENR = P.out("enrichment") / "enrichment_all.csv.gz"
T14 = {"serum": P.out("heldout/wot") / "out/v2_serum_genes_glmgampoi_tmm_groups.csv.gz",
       "2i": P.out("heldout/wot") / "out/v2_2i_genes_glmgampoi_tmm_groups.csv.gz"}
XL, YL = (-4.0, 6.5), (-4.0, 4.6)
H = 115.0  # no subtitles or footers (115 mm)
LIB = {"KEGG_2019_Mouse": "KEGG", "MSigDB_MH_hallmark": "hallmark", "MSigDB_M2_Reactome": "Reactome",
       "MSigDB_M5_GOBP": "GO:BP"}


def clamp(v, lo, hi):
    """Clip v to 0.15 inside (lo, hi); also return the mask of clipped values."""
    out = np.clip(v, lo + 0.15, hi - 0.15)
    return out, (v < lo + 0.15) | (v > hi - 0.15)


def scatter(ax, d, label_genes, title, src, tag, label_valley=()):
    """Gene scatter log2(gateway / MET) vs log2(gateway / iPSC) for one gene table: bell genes filled, valley genes
    open, other tested genes grey, |log2 FC| = 0.5 call thresholds as lines; label_genes and label_valley are named."""
    x = -d.lfc_A.to_numpy(float)
    y = -d.lfc_B.to_numpy(float)
    xc, cx = clamp(x, *XL)
    yc, cy = clamp(y, *YL)
    edge = cx | cy
    bell = d.bell.to_numpy(bool)
    valley = d.valley.to_numpy(bool)
    rest = ~(bell | valley)
    ax.scatter(xc[rest], yc[rest], s=0.6, color=S.BG_CELLS, lw=0, alpha=0.7, rasterized=True, zorder=1)
    for m, fc, ec, mk in ((valley, S.SURF, S.INK2, "o"), (bell, S.INK, S.INK, "o")):
        for e, mk2 in ((~edge, mk), (edge, "D")):
            sel = m & e
            ax.scatter(xc[sel], yc[sel], s=7 if mk2 == "o" else 6, marker=mk2, facecolor=fc, edgecolor=ec,
                       linewidth=0.5, zorder=3)
    for v in (0.5,):
        ax.axvline(v, color=S.INK2, lw=0.4, zorder=0)
        ax.axhline(v, color=S.INK2, lw=0.4, zorder=0)
        ax.axvline(-v, color=S.GRID, lw=0.4, zorder=0)
        ax.axhline(-v, color=S.GRID, lw=0.4, zorder=0)
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_xticks([-4, -2, 0, 2, 4, 6])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel("log2 (gateway / MET)", labelpad=1)
    ax.set_ylabel("log2 (gateway / iPSC)", labelpad=1)
    ax.set_title(title, fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    texts = []
    gi = {g: i for i, g in enumerate(d.gene)}
    for g in list(label_genes) + list(label_valley):
        i = gi[g]
        texts.append(ax.text(xc[i], yc[i], g, fontsize=S.FS_SMALL, color=S.INK, style="italic", zorder=5,
                             path_effects=[pe.withStroke(linewidth=1.6, foreground=S.SURF)]))
    if texts:
        # Layout only. adjustText 1.3 stops on a 1-s clock by default (time_lim=1), so the label layout changed between
        # runs with machine load; a fixed iteration count (about what 1 s reached here) and a seeded RNG for its
        # random_shifts make re-renders identical.
        np.random.seed(0)
        adjust_text(texts, ax=ax, x=xc[bell | valley], y=yc[bell | valley], expand=(1.3, 1.5), iter_lim=3000,
                    arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.4), only_move={"text": "xy"})
    ax.text(0.02, 0.97, f"bell {bell.sum()} · valley {valley.sum()}",
            transform=ax.transAxes, ha="left", va="top", fontsize=S.FS_SMALL, color=S.INK2)
    for g in d.gene[bell | valley]:
        i = gi[g]
        src.append(dict(panel=tag, gene=g, call="bell" if bell[i] else "valley", log2_gateway_over_MET=x[i],
                        log2_gateway_over_iPSC=y[i], q_bell=d.q_bell.iat[i], q_valley=d.q_valley.iat[i],
                        drawn_at_axis_edge=bool(edge[i])))


def main():
    """Draw panels a-c and write the panel source table."""
    src = []
    fig = S.figure(H)
    fig.set_dpi(300)  # rasterized point layers at 300 dpi in the PDF
    Hm = H

    def ftxt(x, y, s, **kw):
        kw.setdefault("fontsize", S.FS)
        kw.setdefault("color", S.INK)
        fig.text(x / S.WIDTH_MM, 1 - y / Hm, s, va="top", **kw)

    # (a) ---------------------------------------------------------------------------------------------
    t23 = pd.read_csv(T23)
    assert int(t23.bell.sum()) == 43 and int(t23.valley.sum()) == 34 and len(t23) == 11384
    S.letter(fig, 0, 1.5, "a")
    ftxt(6, 2.0, "Serum bell genes on held-out counts", fontweight="bold")
    axa = S.ax_mm(fig, 13, 10, 50, 41)
    named = ["Cldn3", "Cldn6", "Cldn7", "Crb3", "Cgn", "Cdh1", "Esrp1", "Krt8"]
    scatter(axa, t23, named, "", src, "a")

    # (b) ---------------------------------------------------------------------------------------------
    e = pd.read_csv(ENR)
    e = e[(e.source == "labels/gate2/wot_MET_IPS__none__table.csv") & (e.list == "bell")]
    # terms with q < 0.05 (BH within each library, from enrichment/); the 12 smallest q are drawn
    sig = e[e.q < 0.05].sort_values(["q", "p"]).reset_index(drop=True)
    n_sig = len(sig)
    show = sig.head(12)
    assert abs(float(e[(e.library == "KEGG_2019_Mouse") & (e.term == "Tight junction")].q.iloc[0]) - 0.0107) < 1e-3
    S.letter(fig, 72, 1.5, "b")
    ftxt(78, 2.0, "Enrichment of serum bell genes", fontweight="bold")
    # The enrichment background (enrich.py) is the SET of MGI-mapped symbols of the 11,384 tested genes. The table
    # holds both "Pisd" and "PISD", which map to the same MGI symbol (Pisd; "PISD" via the case rule), so N = 11,383.
    # (symbol_mapping_background.csv: 10,525 current, 2 case, 750 synonym, 107 unmapped of 11,384.) Neither is a bell
    # gene. The subtitle therefore states the symbol count, not "11,383 genes tested".
    n_bg = int(e.N.iloc[0])
    assert e.N.nunique() == 1 and n_bg == 11383 and t23.gene.nunique() == len(t23) == 11384
    assert set(t23.gene) >= {"Pisd", "PISD"} and not t23[t23.gene.isin(["Pisd", "PISD"])].bell.any()
    axb = S.ax_mm(fig, 124, 8, 38, 40)
    ys = np.arange(len(show))
    vals = -np.log10(show.q.to_numpy(float))
    axb.barh(ys, vals, height=0.62, color=S.INK2, zorder=2)
    for yy, (_, r), v in zip(ys, show.iterrows(), vals):
        term = r.term
        if term.startswith(("GOBP_", "HALLMARK_", "REACTOME_")):
            term = term.split("_", 1)[1].replace("_", " ").lower()
            term = term.replace("cell cell", "cell–cell")
        term = term[0].upper() + term[1:]
        axb.text(-0.06, yy, f"{term} ({LIB[r.library]})", ha="right", va="center", fontsize=S.FS_SMALL,
                 color=S.INK, transform=axb.get_yaxis_transform())
        src.append(dict(panel="b", library=r.library, term=r.term, k=int(r.k), K=int(r.K), n_list=int(r.n),
                        N_background=int(r.N), p=r.p, q=r.q, genes=r.genes))
    axb.set_ylim(len(show) - 0.4, -0.6)
    axb.set_yticks([])
    axb.spines["left"].set_visible(False)
    axb.set_xlim(0, 4.0)
    axb.set_xticks([0, 1, 2, 3])
    axb.set_xlabel("−log10 q", labelpad=1)
    axb.axvline(-np.log10(0.05), color=S.INK2, lw=0.5, zorder=1)
    S.xgrid(axb)

    # (c) ---------------------------------------------------------------------------------------------
    S.letter(fig, 0, 58.5, "c")
    ftxt(6, 59.0, "Held-out genes, same-library flanks", fontweight="bold")
    for k, (cond, cl, x0) in enumerate((("serum", "Serum", 13), ("2i", "2i/LIF", 78))):
        d = pd.read_csv(T14[cond])
        nb, nv = int(d.bell.sum()), int(d.valley.sum())
        assert (nb, nv) == ((3, 4) if cond == "serum" else (4, 79))
        ax = S.ax_mm(fig, x0, 67.5, 50, 38)
        lab_b = d.gene[d.bell].tolist()
        lab_v = d.gene[d.valley].tolist() if cond == "serum" else []
        scatter(ax, d, lab_b, cl, src, f"c_{cond}", label_valley=lab_v)
    # legend and gene list
    lx = 136
    lg = S.ax_mm(fig, lx, 68.5, 42, 22)
    lg.axis("off")
    lg.set_xlim(0, 42)
    lg.set_ylim(22, 0)
    items = [("o", S.INK, S.INK, "bell gene (above both flanks)"), ("o", S.SURF, S.INK2, "valley gene (below both)"),
             ("o", S.BG_CELLS, S.BG_CELLS, "other genes tested"), ("D", S.INK, S.INK, "beyond axis (drawn at edge)")]
    for i, (mk, fc, ec, lab) in enumerate(items):
        lg.scatter([1.2], [1.5 + i * 3.3], marker=mk, s=8, facecolor=fc, edgecolor=ec, linewidth=0.5)
        lg.text(2.8, 1.5 + i * 3.3, lab, fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.plot([0.3, 2.1], [15.2, 15.2], color=S.INK2, lw=0.4)
    lg.text(2.8, 15.2, "±0.5 log2 call threshold", fontsize=S.FS_SMALL, va="center", color=S.INK)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig5_values.csv", index=False)
    print(S.save(fig, "fig5_wot_program"))


if __name__ == "__main__":
    main()
