"""Extended Data Fig. 14 (file name figS10): reference trajectory and fate-entropy methods on the real atlases
(CellRank, Slingshot + tradeSeq, Palantir; Supplementary Note 4).

Plots stored outputs only; nothing is refitted. Paths are relative to work_dir; comparators/ is written by
analysis/comparators/ (s1_contact_sets.py, s2_cellrank.py, s4_gene_overlap.py, overlap_kidney_strict.py,
s5_wot_rebuild.py, s6_summarize.py) and benchmark/wot/ by benchmark/run_wot.py.
(a-e) 23 boundaries that pass the interface test, primary comparator kernels:
  CellRank restricted to A and B: comparators/cellrank_summary.csv (overlap metrics),
    per-cell flags cellrank/<run>/<tag>_cells.parquet (top_primary) and labels cellrank/<run>/cache.h5ad (obs.label);
    recall expected at random: evidence_table/master_table.csv (cmp_cr_recall_random,
    cmp_cr_recall_AB_random), which carries the values of the comparator analysis.
  Slingshot + tradeSeq interior peaks: comparators/tradeseq_summary.csv (n_interior_peak).
  Gateway bell genes called interior peaks: comparators/gene_overlap/overlap.csv (primary lists) and, for kidney,
    the strict-design lists comparators/gene_overlap_strict/overlap_kidney_strict.csv (both mirrored in
    master_table.csv cmp_ts_*; asserted equal here).
(f,g) WOT CellRank / Palantir rebuilt: comparators/wot_rebuild/<cond>/comparison.csv.
(h,i) WOT serum, CellRank real-time kernel, fate toward day-18 iPSC: benchmark/wot/
    t1_wot_cells.csv.gz and t1_wot_summary.json; gateway cells (full-depth set, 66 cells):
    comparators/contact_sets/wot_serum__MET__IPS_cells.csv.
Reading cache.h5ad needs anndata. Set names in comparison.csv: "historical" / "N_hist" = top-percentile set and its
size, "v2" / "N_v2" = full-depth gateway set of the two-stage workflow and its size. The asserts fix the pooled
counts, medians and maxima quoted in the caption. A few caption values (comparator settings, pinned versions) are
written to the panel sources as fixed text.

Writes <figures_dir>/supp/figS10_comparators.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S10_panel_sources.csv; prints the boundary table.
Run: python analysis/supplement/figures/figS10_comparators.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from supp_style import *  # noqa: E402,F401,F403
import supp_style as S  # noqa: E402

C22 = P.out("comparators")
C16 = P.out("benchmark") / "wot"
MT = P.out("evidence_table") / "master_table.csv"
REL = lambda p: str(Path(p).relative_to(P.WORK))  # noqa: E731
ROWS = []


def src(panel, quantity, value, f, field, note=""):
    ROWS.append(dict(figure="S10", panel=panel, quantity=quantity, value=value, source_file=REL(f),
                     source_field=field, note=note))


# ---------------------------------------------------------------- boundary table (23 boundaries)
ATLAS_ORDER = ["WOT serum", "WOT 2i", "Gastrulation", "Pancreas E15.5", "Pancreas E14.5", "Kidney"]
GROUP = {"WOT serum": "WOT", "WOT 2i": "WOT", "Gastrulation": "Gastrulation", "Pancreas E15.5": "Pancreas E15.5",
         "Pancreas E14.5": "Pancreas E14.5", "Kidney": "Kidney"}
RUN = {"pancreas": "pancreas__velocity", "pancreas_e14": "pancreas_e14__velocity",
       "gastrulation": "gastrulation__velocity", "kidney": "kidney__pseudotime",
       "wot_serum": "wot_serum__realtime", "wot_2i": "wot_2i__realtime"}


def safe(s):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def load_boundaries():
    """One record per boundary that passes the interface test (23): CellRank overlap and recall, label composition
    of the top-|G| entropy cells, tradeSeq interior peaks and the share of gateway bell genes called interior
    peaks. Every value is checked against the copy in evidence_table/master_table.csv."""
    m = pd.read_csv(MT)
    m = m[m.cmp_cr_kernel.notna()].copy()
    assert len(m) == 23
    m["order"] = [ATLAS_ORDER.index(a) for a in m.atlas]
    m = m.sort_values(["order"], kind="stable").reset_index(drop=True)
    cr = pd.read_csv(C22 / "cellrank_summary.csv")
    cr = cr[cr.run.isin(RUN.values())]
    assert len(cr) == 23
    ts = pd.read_csv(C22 / "tradeseq_summary.csv")
    ov = pd.read_csv(C22 / "gene_overlap/overlap.csv")
    ovk = pd.read_csv(C22 / "gene_overlap_strict/overlap_kidney_strict.csv")
    recs = []
    for _, r in m.iterrows():
        a, b = r.a, r.b
        tag = f"{r.dataset}__{safe(a)}__{safe(b)}"
        c = cr[(cr.dataset == r.dataset) & (cr.pair == r.pair)]
        assert len(c) == 1, tag
        c = c.iloc[0]
        assert abs(c.jaccard_primary - r.cmp_cr_jaccard) < 1e-9 and abs(c.recall_of_G_primary - r.cmp_cr_recall) < 1e-9
        assert abs(c.recall_of_G_AB_only - r.cmp_cr_recall_AB) < 1e-9
        t = ts[ts.tag == tag]
        assert len(t) == 1 and int(t.iloc[0].n_interior_peak) == int(r.cmp_ts_n_interior_peak), tag
        # gateway bell genes called interior peaks
        if r.dataset == "kidney":
            o = ovk[(ovk.tag == tag) & (ovk.kind == "bell") & (ovk.primary == True)]  # noqa: E712
            ovfile, ovfield = C22 / "gene_overlap_strict/overlap_kidney_strict.csv", "held-out confirmed (strict), bell"
        else:
            o = ov[(ov.tag == tag) & (ov.kind == "bell") & (ov.primary == True)]  # noqa: E712
            ovfile, ovfield = C22 / "gene_overlap/overlap.csv", "primary list, bell"
        assert len(o) == 1, tag
        o = o.iloc[0]
        k, n = int(o.n_v2_called_by_tradeseq), int(o.n_v2_tested_by_tradeseq)
        assert k == int(r.cmp_ts_v2_bell_peak) and n == int(r.cmp_ts_v2_bell_tested), tag
        # composition of CellRank's top-|G| entropy cells (primary pool)
        if r.dataset.startswith("wot"):
            parts = [(lab.strip(), int(cnt)) for lab, cnt in re.findall(r"([^;]+?) (\d+)(?:;|$)", c.composition_primary)]
            tot = sum(x for _, x in parts)
            assert tot == int(c.n_G_primary), (tag, tot)
            nA = sum(x for l_, x in parts if l_ == a)
            nB = sum(x for l_, x in parts if l_ == b)
            others = [(l_, x) for l_, x in parts if l_ not in (a, b)]
            comp_src = (C22 / "cellrank_summary.csv", "composition_primary")
        else:
            pq = pd.read_parquet(C22 / "cellrank" / RUN[r.dataset] / f"{tag}_cells.parquet")
            import anndata as ad
            obs = ad.read_h5ad(C22 / "cellrank" / RUN[r.dataset] / "cache.h5ad", backed="r").obs
            assert (obs.index == pq.index).all(), tag
            lab = obs["label"].astype(str).to_numpy()
            sel = pq["top_primary"].to_numpy()
            assert sel.sum() == int(c.n_G_primary)
            vc = pd.Series(lab[sel]).value_counts()
            # the stored top-6 composition string must match these counts
            for l_, x in re.findall(r"([^;]+?) (\d+)(?:;|$)", c.composition_primary):
                assert int(vc.get(l_.strip(), -1)) == int(x), (tag, l_, x)
            nA, nB = int(vc.get(a, 0)), int(vc.get(b, 0))
            others = [(l_, int(x)) for l_, x in vc.items() if l_ not in (a, b)]
            comp_src = (C22 / "cellrank" / RUN[r.dataset] / f"{tag}_cells.parquet", "top_primary x cache.h5ad obs.label")
        nG = int(c.n_G_primary)
        top_other = max(others, key=lambda z: z[1]) if others else ("", 0)
        recs.append(dict(atlas=r.atlas, group=GROUP[r.atlas], pair=r.pair_short.replace("IPS", "iPSC"), tag=tag,
                         dataset=r.dataset, kernel=c.kernel, nG=nG, nA=nA, nB=nB, nO=nG - nA - nB,
                         top_other=top_other[0], top_other_n=top_other[1],
                         jac=float(c.jaccard_primary), rec=float(c.recall_of_G_primary),
                         rec_rand=float(r.cmp_cr_recall_random), rec_ab=float(c.recall_of_G_AB_only),
                         rec_ab_rand=float(r.cmp_cr_recall_AB_random), G_in_core=float(c.G_frac_in_core),
                         n_peak=int(t.iloc[0].n_interior_peak), n_fit=int(t.iloc[0].n_fit), k=k, n=n,
                         lo=float(o.frac_v2_called_lo) if n else np.nan, hi=float(o.frac_v2_called_hi) if n else np.nan,
                         list_type=str(o.get("list_type", o.get("v2_list", ""))), ovfile=ovfile, ovfield=ovfield,
                         comp_src=comp_src))
    return pd.DataFrame(recs)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rich(fig, x_mm, y_mm, parts, ha="left", va="center", size=None, color=None, weight="normal"):
    """Text with true subscripts drawn as separate >= 6 pt runs (mathtext would shrink them below 6 pt).
    parts: list of (string, is_subscript)."""
    size = size or S.FS
    color = color or S.INK
    W_, H_ = fig.get_size_inches() / S.MM
    r = fig.canvas.get_renderer()
    objs, widths = [], []
    for txt, sub in parts:
        t = fig.text(0, 0, txt, fontsize=S.FS_SMALL if sub else size, color=color, fontweight=weight, va=va,
                     ha="left")
        objs.append((t, sub))
        widths.append(t.get_window_extent(r).width / fig.dpi * 25.4)
    tot = sum(widths)
    x = x_mm - (tot / 2 if ha == "center" else 0)
    for (t, sub), w in zip(objs, widths):
        t.set_position((x / W_, 1 - (y_mm + (0.6 if sub else 0)) / H_))
        x += w
    return tot


# ---------------------------------------------------------------- drawing helpers
FS, FSS = S.FS, S.FS_SMALL
DARK = "#3d3c39"
RAND = "#9a9993"


def row_positions(df, top, pitch=2.62, gap=1.3):
    """Row positions in mm with a header line and a gap before each atlas group; returns (rows, headers, bottom)."""
    ys, y, prev = [], top, None
    heads = []
    for g in df.group:
        if g != prev:
            if prev is not None:
                y += gap
            heads.append((g, y))
            y += 2.5
            prev = g
        ys.append(y)
        y += pitch
    return np.array(ys), heads, y


def main():
    """Draw section 1 (panels a-e, 23 boundaries) and section 2 (panels f-i, WOT), save the figure and write the
    panel sources."""
    df = load_boundaries()
    H = 164.0
    fig = S.figure(H)

    # ======================= section 1: 23 boundaries
    top = 13.0
    ys, heads, ybot = row_positions(df, top)
    y0, y1 = top - 1.0, ybot + 0.2
    hgt = y1 - y0

    def colax(x, w):
        ax = S.ax_mm(fig, x, y0, w, hgt)
        ax.set_ylim(y1, y0)  # mm coordinates, top-down
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        return ax

    # row labels
    W = fig.get_size_inches()[0] / S.MM
    for g, yh in heads:
        fig.text(0.6 / W, 1 - (yh + 1.0) / H, g, fontsize=FS, fontweight="bold", color=S.INK, va="center")
    for yy, (_, r) in zip(ys, df.iterrows()):
        lab = r.pair + (f" ({r.atlas.split()[-1]})" if r.group == "WOT" else "")
        fig.text(1.6 / W, 1 - (yy + 1.0) / H, lab, fontsize=FSS, color=S.INK2, va="center")

    def row_bands(ax):
        for yy in ys[::2]:
            ax.axhspan(yy - 0.25, yy + 2.25, color=S.NEUTRAL, lw=0, zorder=0)

    # (a) composition of CellRank's top-|G| entropy cells
    ax = colax(35, 27)
    row_bands(ax)
    for yy, (_, r) in zip(ys, df.iterrows()):
        fa, fb = r.nA / r.nG, r.nB / r.nG
        fo = 1 - fa - fb
        yc = yy + 1.0
        ax.barh(yc, fa, height=1.7, left=0, color=S.FLANK_A, lw=0, zorder=2)
        ax.barh(yc, fb, height=1.7, left=fa, color=S.FLANK_B, lw=0, zorder=2)
        ax.barh(yc, fo, height=1.7, left=fa + fb, color=S.OTHER, lw=0, zorder=2)
        src("a", f"{r.tag}: top-|G| CellRank cells labelled A / B / other", f"{r.nA}/{r.nB}/{r.nO} of {r.nG}",
            r.comp_src[0], r.comp_src[1], f"largest other label: {r.top_other} ({r.top_other_n})")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Share of top-|G| entropy cells", labelpad=1)
    S.letter(fig, 33, 1.0, "a")
    fig.text(36 / W, 1 - 4.2 / H, "Top-|G| CellRank\nlabels", fontsize=FS, color=S.INK, va="top")
    # legend for (a)
    lx = 35
    for i, (col, t) in enumerate([(S.FLANK_A, "A"), (S.FLANK_B, "B"), (S.OTHER, "other / unlabeled")]):
        fig.patches.append(__import__("matplotlib").patches.Rectangle(
            ((lx + [0, 6, 12][i]) / W, 1 - (y1 + 8.6) / H), 1.8 / W, 1.6 / H, transform=fig.transFigure,
            color=col, lw=0))
        fig.text((lx + [0, 6, 12][i] + 2.3) / W, 1 - (y1 + 7.8) / H, t, fontsize=FSS, color=S.INK2, va="center")

    # (b), (c) recall of gateway cells vs random draw
    def recall_panel(x, letter, col_rec, col_rand, title, field, field_rand):
        """(b) or (c): recall of gateway cells by CellRank's top-|G| entropy cells (green dot) against the recall
        expected for a size-matched random draw (grey tick)."""
        ax = colax(x, 22)
        row_bands(ax)
        for yy, (_, r) in zip(ys, df.iterrows()):
            yc = yy + 1.0
            ax.plot([r[col_rand]] * 2, [yc - 0.9, yc + 0.9], color=RAND, lw=0.9, zorder=2, solid_capstyle="butt")
            ax.plot([r[col_rand], r[col_rec]], [yc, yc], color=S.BASE, lw=0.5, zorder=2)
            ax.scatter([r[col_rec]], [yc], s=8, color=S.M_CELLRANK, lw=0, zorder=3)
            src(letter, f"{r.tag}: recall of gateway cells by top-|G| entropy cells ({title})", round(r[col_rec], 4),
                C22 / "cellrank_summary.csv", field)
            src(letter, f"{r.tag}: recall expected for a random draw ({title})", round(r[col_rand], 4), MT,
                field_rand, "values carried from the comparator analysis")
        ax.set_xlim(-0.02, 0.8)
        ax.set_xticks([0, 0.4, 0.8])
        ax.set_xticklabels(["0", "0.4", "0.8"])
        ax.set_xlabel("Recall of gateway cells", labelpad=1)
        S.letter(fig, x - 2.5, 1.0, letter)
        fig.text((x + 1) / W, 1 - 4.2 / H, title, fontsize=FS, color=S.INK, va="top")
        return ax

    recall_panel(66, "b", "rec", "rec_rand", "All transient cells", "recall_of_G_primary",
                 "cmp_cr_recall_random")
    recall_panel(93, "c", "rec_ab", "rec_ab_rand", "A/B-labeled\ntransient cells", "recall_of_G_AB_only",
                 "cmp_cr_recall_AB_random")
    # legend for (b,c)
    axl_bc = S.ax_mm(fig, 71, y1 + 6.3, 50, 3)
    axl_bc.axis("off")
    axl_bc.set_xlim(0, 50)
    axl_bc.set_ylim(0, 3)
    axl_bc.scatter([1.0], [1.5], s=8, color=S.M_CELLRANK, lw=0)
    axl_bc.text(2.4, 1.5, "CellRank top-|G| cells", fontsize=FSS, color=S.INK2, va="center")
    axl_bc.plot([27.5, 27.5], [0.6, 2.4], color=RAND, lw=0.9, solid_capstyle="butt")
    axl_bc.text(29.0, 1.5, "random draw", fontsize=FSS, color=S.INK2, va="center")

    # (d) tradeSeq interior peaks
    xd = 121
    ax = colax(xd, 22)
    row_bands(ax)
    for yy, (_, r) in zip(ys, df.iterrows()):
        yc = yy + 1.0
        ax.barh(yc, r.n_peak + 1, height=1.6, left=0, color=S.M_SLINGSHOT, lw=0, zorder=2)
        src("d", f"{r.tag}: tradeSeq interior peaks (q < 0.05, log2FC >= 0.5 vs both ends; {r.n_fit} cells fitted)",
            r.n_peak, C22 / "tradeseq_summary.csv", "n_interior_peak")
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_xticks([1, 11, 101, 1001])
    ax.set_xticklabels(["0", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("Interior peaks (count + 1, log)", labelpad=1)
    S.letter(fig, xd - 2.5, 1.0, "d")
    fig.text((xd + 1) / W, 1 - 4.2 / H, "tradeSeq\ninterior peaks", fontsize=FS, color=S.INK, va="top")

    # (e) gateway bell genes called interior peaks
    xe = 150
    ax = colax(xe, 22)
    row_bands(ax)
    for yy, (_, r) in zip(ys, df.iterrows()):
        yc = yy + 1.0
        if r.n == 0:
            ax.text(0.02, yc, "no list", fontsize=FSS, color=S.MUTED, va="center", ha="left", style="italic")
            src("e", f"{r.tag}: gateway bell genes called interior peaks", "no list tested", r.ovfile, r.ovfield)
            continue
        ax.plot([r.lo, r.hi], [yc, yc], color=S.M_SLINGSHOT, lw=1.0, zorder=2)
        ax.scatter([r.k / r.n], [yc], s=9, color=S.M_SLINGSHOT, edgecolor=S.INK2, lw=0.3, zorder=3)
        src("e", f"{r.tag}: gateway bell genes called interior peaks ({r.list_type})", f"{r.k}/{r.n}",
            r.ovfile, f"{r.ovfield}: n_v2_called_by_tradeseq / n_v2_tested_by_tradeseq",
            f"Wilson 95% CI {r.lo:.3f}-{r.hi:.3f} (frac_v2_called_lo/hi)")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Share called interior peak", labelpad=1)
    S.letter(fig, xe - 2.5, 1.0, "e")
    fig.text((xe + 1) / W, 1 - 4.2 / H, "Gateway bell genes\ncalled by tradeSeq", fontsize=FS,
             color=S.INK, va="top")

    # pooled values used in the caption (asserted against the stored numbers)
    pan15 = df[df.dataset == "pancreas"].query("n > 0 and list_type.str.contains('held-out')", engine="python")
    pan14 = df[df.dataset == "pancreas_e14"]
    gas = df[df.dataset == "gastrulation"]
    wot = df[df.dataset.str.startswith("wot")]
    kid = df[df.dataset == "kidney"]
    pooled = {"pancreas_E15.5_fit": (pan15.k.sum(), pan15.n.sum()), "pancreas_E14.5_fit": (pan14.k.sum(), pan14.n.sum()),
              "gastrulation": (gas.k.sum(), gas.n.sum()), "wot": (wot.k.sum(), wot.n.sum()),
              "kidney_strict": (kid.k.sum(), kid.n.sum())}
    assert pooled["pancreas_E15.5_fit"] == (30, 49) and pooled["pancreas_E14.5_fit"] == (42, 49)
    assert pooled["gastrulation"] == (4, 100) and pooled["wot"] == (0, 7) and pooled["kidney_strict"] == (0, 52)
    kp = pd.read_csv(C22 / "gene_overlap_strict/overlap_kidney_strict.csv")
    kp = kp[(kp.tag == "kidney__pooled") & (kp.kind == "bell")].iloc[0]
    assert int(kp.n_v2_called_by_tradeseq) == 0 and int(kp.n_v2_tested_by_tradeseq) == 52
    for kk, (k, n) in pooled.items():
        src("e (caption)", f"pooled gateway bell genes called interior peaks, {kk}", f"{k}/{n}",
            C22 / ("gene_overlap_strict/overlap_kidney_strict.csv" if kk == "kidney_strict" else "gene_overlap/overlap.csv"),
            "pooled row kidney__pooled" if kk == "kidney_strict" else "sum of primary rows",
            "Wilson 95% CI pancreas 0.47-0.74 and 0.73-0.93; gastrulation 0.02-0.10; kidney 0.00-0.07 (stored)")
    R22 = C22  # settings of the comparator analysis (Methods, Reference methods)
    src("d (caption)", "tradeSeq fitGAM subsample cap; offset", "at most 1,000 A and B cells (seed 42); log total UMI",
        R22, "tradeSeq settings")
    src("d (caption)", "interior-peak call rule", "maximum at grid point 6-95 of 100; q < 0.05 and log2FC >= 0.5 "
        "against both ends (one-sided Wald, intersection-union, BH)", R22, "tradeSeq settings")
    src("d (caption)", "counts are lower bounds (APS-DE interior peaks at 1,000 vs 1,994 cells)", "166 vs 337", R22,
        "tradeSeq subsampling")
    src("a-c (caption)", "CellRank comparator graph and terminal states",
        "PCA (30) of log-normalised counts, k = 30; cores = A (B) cells with no B (A) neighbour",
        R22, "CellRank settings")
    kid_peaks = sorted(kid.n_peak)
    assert kid_peaks[0] == 0 and kid_peaks[-1] == 7
    # summary statistics of (b,c) quoted in the caption
    med = dict(jac=np.median(df.jac), rec=np.median(df.rec), rec_rand=np.median(df.rec_rand),
               rec_ab=np.median(df.rec_ab), rec_ab_rand=np.median(df.rec_ab_rand),
               above=int((df.rec > df.rec_rand).sum()), above_ab=int((df.rec_ab > df.rec_ab_rand).sum()))
    assert round(med["jac"], 2) == 0.06 and round(med["rec"], 2) == 0.12 and round(med["rec_rand"], 2) == 0.03
    assert round(med["rec_ab"], 2) == 0.48 and round(med["rec_ab_rand"], 2) == 0.45
    assert med["above"] == 22 and med["above_ab"] == 16
    for kk, v in med.items():
        src("b,c (caption)", f"median over 23 boundaries: {kk}", round(float(v), 4), C22 / "cellrank_summary.csv",
            "medians over the 23 boundaries, computed from cellrank_summary.csv")

    # ======================= section 2: WOT
    ys2 = y1 + 14.0
    S.letter(fig, 0, ys2 - 2.5, "f")
    rich(fig, 4, ys2 - 0.9, [("WOT: median F", False), ("iPSC", True), (" per selection", False)], weight="bold")
    S.letter(fig, 79, ys2 - 2.5, "g")
    fig.text(83 / W, 1 - (ys2 - 2.0) / H, "Overlap", fontsize=FS, color=S.INK, va="top",
             fontweight="bold")
    # (f) median F_iPSC of each selection (vertical blue lines: the gateway sets) and (g) its Jaccard with the
    # gateway set of the same size; filled = top-percentile size, open = full-depth set size; per condition
    SETS = [("gateway", "Gateway (BMI-scVI)", S.GATEWAY),
            ("palantir_H", "Palantir (standard)", DARK),
            ("cellrank_H", "CellRank (pt + conn.)", S.M_CELLRANK),
            ("cellrank_RT_MET_IPS", "CellRank RT (MET–iPSC)", S.M_CELLRANK),
            ("cellrank_RT_IPS_Stromal", "CellRank RT (iPSC–stromal)†", S.M_CELLRANK)]
    pitch2 = 3.6
    yc_ = ys2 + 3.5
    for cond, cname in (("serum", "Serum"), ("2i", "2i/LIF")):
        cmp_ = pd.read_csv(C22 / "wot_rebuild" / cond / "comparison.csv").set_index("set")
        nh, nv = int(cmp_.loc["gateway_historical", "n"]), int(cmp_.loc["gateway_v2", "n"])
        fig.text(1.0 / W, 1 - (yc_ + 0.6) / H, cname, fontsize=FS, color=S.INK,
                 va="center", fontweight="bold")
        rows_y = yc_ + 3.0 + np.arange(len(SETS)) * pitch2
        axf = S.ax_mm(fig, 46, rows_y[0] - 1.6, 30, rows_y[-1] - rows_y[0] + 3.2)
        axg = S.ax_mm(fig, 81, rows_y[0] - 1.6, 20, rows_y[-1] - rows_y[0] + 3.2)
        for a_ in (axf, axg):
            a_.set_ylim(rows_y[-1] + 1.6, rows_y[0] - 1.6)
            a_.set_yticks([])
            a_.spines["left"].set_visible(False)
            for yy in rows_y[::2]:
                a_.axhspan(yy - pitch2 / 2, yy + pitch2 / 2, color=S.NEUTRAL, lw=0, zorder=0)
        gref = {}
        for yy, (key, lab, col) in zip(rows_y, SETS):
            fig.text(1.6 / W, 1 - yy / H, lab, fontsize=FSS, color=S.INK2, va="center")
            for size, mk, fc in (("hist", "o", col), ("v2", "o", "white")):
                k = (f"gateway_{'historical' if size == 'hist' else 'v2'}" if key == "gateway"
                     else f"{key}_N_{size}")
                row = cmp_.loc[k]
                med_f = float(row.median_F_new)
                off = -0.55 if size == "hist" else 0.55
                axf.scatter([med_f], [yy + off], s=11, marker=mk, facecolor=fc, edgecolor=col, lw=0.7, zorder=3)
                src("f", f"WOT {cond} {k}: median F_iPSC (n = {int(row.n)})", f"{med_f:.3g}",
                    C22 / "wot_rebuild" / cond / "comparison.csv", f"set={k}; median_F_new",
                    "serum: verified expression maps; 2i/LIF: recomputed expression maps")
                if key == "gateway":
                    gref[size] = med_f
                    continue
                jac = float(row.jaccard_vs_hist_gateway if size == "hist" else row.jaccard_vs_v2_gateway)
                axg.scatter([jac], [yy + off], s=11, marker=mk, facecolor=fc, edgecolor=col, lw=0.7, zorder=3)
                src("g", f"WOT {cond} {k}: Jaccard with the {'original' if size == 'hist' else 'frozen full-depth'} "
                    f"gateway set", round(jac, 4), C22 / "wot_rebuild" / cond / "comparison.csv",
                    f"set={k}; {'jaccard_vs_hist_gateway' if size == 'hist' else 'jaccard_vs_v2_gateway'}")
        for size, ls in (("hist", "-"), ("v2", (0, (2, 1.5)))):
            axf.axvline(gref[size], color=S.GATEWAY, lw=0.5, ls=ls, zorder=1)
        axf.set_xscale("log")
        axf.set_xlim(4e-7, 1e-4)
        axf.set_xticks([1e-6, 1e-5, 1e-4])
        axf.set_xticklabels(["1", "10", "100"])
        axf.minorticks_off()
        axg.set_xlim(-0.005, 0.1)
        axg.set_xticks([0, 0.05, 0.1])
        axg.set_xticklabels(["0", "0.05", "0.1"])
        if cond == "2i":
            rich(fig, 46 + 15, rows_y[-1] + 1.6 + 5.6, [("Median F", False), ("iPSC", True),
                                                        (" (per million)", False)], ha="center")
            axg.set_xlabel("Jaccard", labelpad=1)
        else:
            axf.set_xticklabels([])
            axg.set_xticklabels([])
        yc_ = rows_y[-1] + 6.0
    jmax = max(float(r.value) for r in [pd.Series(x) for x in ROWS] if r.panel == "g")
    assert abs(jmax - 0.085) < 0.0005, jmax
    src("g (caption)", "largest Jaccard of any comparator selection with the gateway set of the same size",
        round(jmax, 4), C22 / "wot_rebuild/serum/comparison.csv", "palantir_H_N_hist; jaccard_vs_hist_gateway")
    src("f,g (caption)", "pinned versions", "CellRank 2.0.7, Palantir 1.4.2, scanpy 1.11.5",
        C22 / "wot_rebuild/serum/run_meta.json", "versions")
    # legend for (f,g)
    ly = yc_ + 4.6
    axl = S.ax_mm(fig, 1, ly - 1.5, 100, 3)
    axl.axis("off")
    axl.set_xlim(0, 100)
    axl.set_ylim(0, 3)
    axl.scatter([1.2], [1.5], s=11, facecolor=DARK, edgecolor=DARK, lw=0.7)
    axl.text(2.8, 1.5, "top-percentile size", fontsize=FSS, color=S.INK2, va="center")
    axl.scatter([24], [1.5], s=11, facecolor="white", edgecolor=DARK, lw=0.7)
    axl.text(25.6, 1.5, "full-depth set size", fontsize=FSS, color=S.INK2, va="center")

    # (h,i) WOT serum real-time kernel toward day-18 iPSC
    t1 = pd.read_csv(C16 / "t1_wot_cells.csv.gz")
    js = json.load(open(C16 / "t1_wot_summary.json"))
    gw = pd.read_csv(C22 / "contact_sets/wot_serum__MET__IPS_cells.csv")
    gw = set(gw.loc[gw.role == "gateway", "obs_name"])
    assert len(gw) == 66 and t1.cell.isin(gw).sum() == 66
    pop = t1.label.isin(["MET", "IPS"]).to_numpy()
    isg = t1.cell.isin(gw).to_numpy()
    assert int((isg & pop).sum()) == js["n_v2_in_pop"] == 55
    rng = np.random.default_rng(0)
    day = t1.day.to_numpy()
    jit = rng.uniform(-0.18, 0.18, size=day.size)
    for i, (var, title, letter) in enumerate((("IPS_vs_nonIPS", "Serum: iPSC vs other,\nday 18", "h"),
                                              ("IPS_vs_Stromal", "Serum: iPSC vs stromal,\nday 18", "i"))):
        H_ = t1[f"H__{var}"].to_numpy()
        hp = np.where(pop, H_, -np.inf)
        topi = np.argsort(-hp, kind="stable")[:66]
        top = np.zeros(len(t1), bool)
        top[topi] = True
        jsv = js[var]
        # reproduce the stored summary exactly
        assert int((top & isg).sum()) == jsv["top66_vs_v2"]["overlap"]
        labs = pd.Series(t1.label[top]).value_counts().to_dict()
        assert labs == jsv["top66_labels"], (labs, jsv["top66_labels"])
        dd = pd.Series(day[top]).value_counts().sort_index()
        assert {float(k): int(v) for k, v in dd.items()} == {float(k): int(v) for k, v in jsv["top66_days"].items()}
        rk = pd.Series(H_[pop]).rank(pct=True).to_numpy()
        rank_full = np.full(len(t1), np.nan)
        rank_full[pop] = rk
        pct = float(np.nanmedian(rank_full[isg & pop]))
        assert abs(pct - jsv["v2_entropy_percentile_median"]) < 1e-12
        x0 = 117 + i * 32
        axh = S.ax_mm(fig, x0, ys2 + 6.5, 28, 36)
        S.letter(fig, x0 - (8.5 if i == 0 else 4.5), ys2 - 2.5, letter)
        fig.text((x0 - (4.5 if i == 0 else 0.5)) / W, 1 - (ys2 - 2.0) / H, title, fontsize=FS, color=S.INK, va="top")
        met = pop & (t1.label.to_numpy() == "MET") & ~isg
        ips = pop & (t1.label.to_numpy() == "IPS") & ~isg
        axh.scatter(day[met] + jit[met], H_[met], s=0.6, color=S.FLANK_A, alpha=0.35, lw=0, rasterized=True, zorder=1)
        axh.scatter(day[ips] + jit[ips], H_[ips], s=0.6, color=S.FLANK_B, alpha=0.35, lw=0, rasterized=True, zorder=1)
        axh.scatter(day[top] + jit[top], H_[top], s=7, facecolor="none", edgecolor=S.INK, lw=0.5, zorder=3)
        g = isg & pop
        axh.scatter(day[g] + jit[g], H_[g], s=9, marker="x", color=S.GATEWAY, lw=0.7, zorder=4)
        axh.set_xlim(6.5, 18.5)
        axh.set_xticks([8, 12, 16])
        axh.set_ylim(-0.03, 1.08)
        axh.set_yticks([0, 0.5, 1])
        axh.set_xlabel("Day", labelpad=1)
        if i == 0:
            axh.set_ylabel("Two-state entropy (bits)", labelpad=1)
        else:
            axh.set_yticklabels([])
        ov = jsv["top66_vs_v2"]["overlap"]
        lab_txt = ", ".join(f"{v} {k.replace('IPS', 'iPSC')}" for k, v in labs.items())
        fig.text((x0 + 0.5) / W, 1 - (ys2 + 50.3) / H, f"shared w/ gateway: {ov}", fontsize=FSS,
                 color=S.INK2, va="top")
        src(letter, f"WOT serum real-time kernel {var}: top-66 entropy cells among MET and iPSC cells, labels",
            lab_txt, C16 / "t1_wot_summary.json", f"{var}.top66_labels")
        src(letter, f"WOT serum real-time kernel {var}: top-66 days", f"{min(dd.index)}-{max(dd.index)}",
            C16 / "t1_wot_summary.json", f"{var}.top66_days")
        src(letter, f"WOT serum real-time kernel {var}: top-66 shared with the 66 gateway cells", ov,
            C16 / "t1_wot_summary.json", f"{var}.top66_vs_v2.overlap")
        src(letter, f"WOT serum real-time kernel {var}: median entropy percentile of gateway cells (55 of 66 in "
            f"MET/iPSC pool)", round(pct, 4), C16 / "t1_wot_summary.json", f"{var}.v2_entropy_percentile_median")
        src(letter, f"WOT serum real-time kernel {var}: per-cell entropy (plotted)", "83,037 cells, days 7-18",
            C16 / "t1_wot_cells.csv.gz", f"H__{var}, day, label")
    # legend for (h,i)
    axl2 = S.ax_mm(fig, 113, ys2 + 55.0, 66, 3)
    axl2.axis("off")
    axl2.set_xlim(0, 66)
    axl2.set_ylim(0, 3)
    axl2.scatter([1], [1.5], s=6, color=S.FLANK_A, lw=0)
    axl2.text(2.3, 1.5, "MET", fontsize=FSS, color=S.INK2, va="center")
    axl2.scatter([10], [1.5], s=6, color=S.FLANK_B, lw=0)
    axl2.text(11.3, 1.5, "iPSC", fontsize=FSS, color=S.INK2, va="center")
    axl2.scatter([20], [1.5], s=9, marker="x", color=S.GATEWAY, lw=0.7)
    axl2.text(21.4, 1.5, "gateway", fontsize=FSS, color=S.INK2, va="center")
    axl2.scatter([34], [1.5], s=7, facecolor="none", edgecolor=S.INK, lw=0.5)
    axl2.text(35.4, 1.5, "top-66 entropy", fontsize=FSS, color=S.INK2, va="center")

    S.save(fig, "figS10_comparators")
    out = S.PANEL_SOURCES / "S10_panel_sources.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["figure", "panel", "quantity", "value", "source_file", "source_field", "note"])
        w.writeheader()
        w.writerows(ROWS)
    print(df[["atlas", "pair", "nG", "nA", "nB", "nO", "top_other", "rec", "rec_rand", "rec_ab", "rec_ab_rand",
              "n_peak", "k", "n"]].to_string())
    print("pooled", pooled, "medians", med)


if __name__ == "__main__":
    main()
