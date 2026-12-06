"""Extended Data Fig. 13 (file name figS9): summed-doublet upper limits and depth diagnostics for the full-depth
gateway sets of the 23 boundaries that pass the interface test.

Stored inputs only (no fit, no test is rerun); paths relative to work_dir:
  evidence_table/master_table.csv              row order, category, labels; dbl_* columns (copied from the doublet
                                               analysis; asserted equal to the doublet outputs below)
  doublets/out/d1_bounds_reported.csv          f_hat, Lambda0, outward limit (doublets/report_outward.py)
  doublets/out/d1_spikein_coverage_outward.csv coverage per fraction (outward, unrounded crossing, inward grid point)
  depth/e4b/e4b_depth.csv                      median UMI / detected genes of gateway cells, both flanks and
                                               simulated summed doublets (doublets/depth.py)
Display summaries only: minimum over the four spike-in fractions; medians divided by the deeper flank's median.
(a) upper limit (bar, rounded outward), unrounded crossing (tick), fitted fraction (dot, filled when
    Lambda(0) > 2.71); (b) lowest spike-in coverage of the reported limit (filled) and of the unrounded crossing
    (open); (c, d) median total UMIs and detected genes relative to the deeper flank.
The row layout assumes the master-table order: 8 localized interfaces, then 15 broad overlap zones.

Writes <figures_dir>/supp/figS9_doublet_depth.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S9_panel_sources.csv.
Run: python analysis/supplement/figures/figS9_doublet_depth.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd

from supp_style import *  # noqa: F401,F403

MT = P.out("evidence_table") / "master_table.csv"
BND = P.out("doublets") / "out/d1_bounds_reported.csv"
COV = P.out("doublets") / "out/d1_spikein_coverage_outward.csv"
DEP = P.out("depth") / "e4b/e4b_depth.csv"
REL = lambda p: str(p).replace(str(P.WORK) + "/", "")  # noqa: E731

CAT_ORDER = ["localized interface", "broad overlap zone"]
ATLAS_ORDER = ["WOT serum", "WOT 2i", "Gastrulation", "Pancreas E15.5", "Pancreas E14.5", "Kidney"]
ATLAS_LABEL = {"WOT serum": "WOT serum", "WOT 2i": "WOT 2i/LIF", "Gastrulation": "Gastrulation",
               "Pancreas E15.5": "Panc. E15.5", "Pancreas E14.5": "Panc. E14.5", "Kidney": "Kidney"}
PAIR_LABEL = {"Ngn3 low EP–Ngn3 high EP": "Ngn3 low–Ngn3 high EP"}

src = []


def add(panel, quantity, value, source, field, note=""):
    src.append(dict(figure="S9", panel=panel, quantity=quantity, value=value, source_file=REL(source),
                    source_field=field, note=note))


def rows():
    """The 23 boundaries that pass the interface test in figure order (category, atlas, master-table order),
    joined with the doublet limits, the minimum spike-in coverage and the depth table. Returns (rows, coverage
    table)."""
    m = pd.read_csv(MT)
    m = m[m.g1_pass.astype(str) == "True"].copy()
    assert len(m) == 23
    m["cat_i"] = m.category.map({c: i for i, c in enumerate(CAT_ORDER)})
    m["atlas_i"] = m.atlas.map({a: i for i, a in enumerate(ATLAS_ORDER)})
    m["row_i"] = np.arange(len(m))
    m = m.sort_values(["cat_i", "atlas_i", "row_i"]).reset_index(drop=True)
    b = pd.read_csv(BND)
    b = b[b.variant == "primary"][["dataset", "pair", "n_set", "f_hat", "Lambda0", "f_U_interp_stored",
                                   "bound_reported_pct", "spikein_passes_90pct_check"]]
    cv = pd.read_csv(COV)
    cv = cv[cv.variant == "primary"]
    cmin = cv.groupby(["dataset", "pair"]).agg(cov_out=("coverage_outward", "min"),
                                                cov_interp=("coverage_interp", "min"),
                                                cov_in=("coverage_inward_stored", "min")).reset_index()
    d = pd.read_csv(DEP)
    x = m.merge(b, on=["dataset", "pair"], how="left").merge(cmin, on=["dataset", "pair"], how="left") \
        .merge(d, on=["dataset", "pair"], how="left", suffixes=("", "_e4b"))
    assert x.bound_reported_pct.notna().all() and x.med_umi_G.notna().all()
    # consistency with the master table (which copies the doublet analysis)
    assert np.allclose(x.dbl_fU * 100, x.bound_reported_pct)
    assert np.allclose(x.dbl_cov_min, x.cov_out)
    x["label_atlas"] = x.atlas.map(ATLAS_LABEL)
    x["label_pair"] = [PAIR_LABEL.get(p, p).replace("IPS", "iPSC") for p in x.pair_short]
    return x, cv


def main():
    """Draw panels (a)-(d) with row labels and legend, save the figure and write the panel sources."""
    x, cv = rows()
    n = len(x)
    H = 118.0
    fig = figure(H)
    row_h = 3.55
    top = 12.0
    y_of = lambda i: top + i * row_h + (4.0 if i >= 8 else 0)  # noqa: E731  gap after the 8 localized interfaces
    y_end = y_of(n - 1) + row_h

    # ---------------- row labels ----------------
    lab_x0 = 1.0
    prev = None
    for i, r in x.iterrows():
        yc = y_of(i) + row_h / 2
        if (r.category, r.label_atlas) != prev:   # atlas named once per block
            fig.text(lab_x0 / WIDTH_MM, 1 - yc / H, r.label_atlas, fontsize=FS_SMALL, color=INK2, va="center")
        prev = (r.category, r.label_atlas)
        fig.text((lab_x0 + 14.5) / WIDTH_MM, 1 - yc / H, r.label_pair, fontsize=FS_SMALL, color=INK, va="center")
    fig.text(lab_x0 / WIDTH_MM, 1 - (y_of(0) - 1.6) / H, "Localized interfaces", fontsize=FS, color=INK,
             fontweight="bold", va="bottom")
    fig.text(lab_x0 / WIDTH_MM, 1 - (y_of(8) - 0.3) / H, "Broad overlap zones", fontsize=FS, color=INK,
             fontweight="bold", va="bottom")

    def row_axes(x0, w, title, letter_s):
        """Axes spanning all rows (y in mm, top-down), alternate rows shaded, with title and panel letter."""
        ax = ax_mm(fig, x0, top - 0.2, w, y_end - top + 0.4)
        ax.set_ylim(y_end + 0.2, top - 0.2)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for i in range(n):
            if i % 2 == 0:
                ax.axhspan(y_of(i), y_of(i) + row_h, color=NEUTRAL, lw=0, zorder=0)
        ax.set_title(title, fontsize=FS, loc="left", pad=3, color=INK)
        letter(fig, x0 - 3.0, 1.5, letter_s)
        return ax

    # ---------------- (a) upper limit ----------------
    axA = row_axes(46, 24, "Summed A+B doublets", "a")
    for i, r in x.iterrows():
        yc = y_of(i) + row_h / 2
        lim = r.bound_reported_pct
        axA.barh(yc, lim, height=row_h * 0.55, color=OTHER, lw=0, zorder=2)
        axA.plot([r.f_U_interp_stored * 100] * 2, [yc - row_h * 0.3, yc + row_h * 0.3], color=INK2, lw=0.7, zorder=3)
        fc = INK if r.Lambda0 > 2.71 else SURF
        axA.scatter(r.f_hat * 100, yc, s=9, marker="o", facecolor=fc, edgecolor=INK, lw=0.6, zorder=4, clip_on=False)
        add("a", f"{r.dataset} {r.pair}: reported upper limit (%)", int(lim), BND, "bound_reported_pct")
        add("a", f"{r.dataset} {r.pair}: interpolated crossing (%)", round(r.f_U_interp_stored * 100, 2), BND,
            "f_U_interp_stored")
        add("a", f"{r.dataset} {r.pair}: fitted fraction f_hat (%)", round(r.f_hat * 100, 1), BND, "f_hat")
        add("a", f"{r.dataset} {r.pair}: Lambda(0)", round(r.Lambda0, 2), BND, "Lambda0",
            "filled dot when > 2.71 (non-zero component favoured)")
        add("a", f"{r.dataset} {r.pair}: gateway cells n", int(r.n_set), BND, "n_set")
    axA.set_xlim(0, 10)
    axA.set_xticks([0, 5, 10])
    axA.set_xticks(range(11), minor=True)
    axA.tick_params(axis="x", which="minor", length=1.2, width=0.4, color=BASE)
    axA.set_xlabel("% of set", labelpad=1)
    axA.spines["bottom"].set_bounds(0, 10)

    # ---------------- (b) coverage ----------------
    axB = row_axes(84, 27, "Spike-in coverage", "b")
    lo = 0.80
    for i, r in x.iterrows():
        yc = y_of(i) + row_h / 2
        assert abs(r.cov_in - r.cov_interp) < 1e-12
        for v, fc, off in [(r.cov_interp, SURF, 0.75), (r.cov_out, INK, -0.75)]:
            vv = max(v, lo)
            axB.scatter(vv, yc + off, s=11, marker="o", facecolor=fc, edgecolor=INK, lw=0.6, zorder=4)
            if v < lo:
                axB.text(lo - 0.015, yc + off, f"{v:.3f}".rstrip("0") if v < 0.1 else f"{v:.3f}", fontsize=5.6,
                         va="center", ha="right", color=MUTED)
        add("b", f"{r.dataset} {r.pair}: lowest coverage, reported limit", round(r.cov_out, 3), COV,
            "min over f_true of coverage_outward")
        add("b", f"{r.dataset} {r.pair}: lowest coverage, unrounded crossing", round(r.cov_interp, 3), COV,
            "min over f_true of coverage_interp")
        add("b", f"{r.dataset} {r.pair}: lowest coverage, grid point below crossing", round(r.cov_in, 3), COV,
            "min over f_true of coverage_inward_stored")
    axB.axvline(0.90, color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=1)
    axB.axvline(0.95, color=MUTED, lw=0.5, zorder=1)
    axB.set_xlim(lo - 0.002, 1.005)
    axB.set_xticks([0.8, 0.9, 1.0])
    axB.set_xticklabels(["≤0.8", "0.9", "1.0"])
    axB.set_xlabel("Coverage", labelpad=1)
    for f in sorted(cv.f_true.unique()):
        s = cv[cv.f_true == f]
        add("b", f"coverage of reported limit at true {f:.0%}: min over 23 boundaries", round(s.coverage_outward.min(), 3),
            COV, "coverage_outward")
        add("b", f"coverage of reported limit at true {f:.0%}: median over 23", round(s.coverage_outward.median(), 3),
            COV, "coverage_outward")
    add("b", "boundaries with lowest coverage >= 0.90, reported limit", int((x.cov_out >= 0.9).sum()), COV,
        "count over 23")
    add("b", "boundaries with lowest coverage >= 0.90, grid point below crossing", int((x.cov_in >= 0.9).sum()), COV,
        "count over 23")
    add("b", "boundaries with lowest coverage >= 0.90, unrounded crossing", int((x.cov_interp >= 0.9).sum()), COV,
        "count over 23")
    add("b", "lowest coverage of reported limit, any boundary", round(x.cov_out.min(), 3), COV, "coverage_outward")

    # ---------------- (c,d) depth relative to the deeper flank ----------------
    def depth_panel(x0, kind, title, let):
        """(c) or (d): medians of gateway cells, both flanks and simulated summed doublets divided by the deeper
        flank's median; triangle when gateway > both flanks (one-sided Mann-Whitney p <= 0.05 for both)."""
        ax = row_axes(x0, 24, title, let)
        g, a, b_, dd = (f"med_{kind}_G", f"med_{kind}_Aflank", f"med_{kind}_Bflank",
                        f"dbl_summed_median_{kind}")
        for i, r in x.iterrows():
            yc = y_of(i) + row_h / 2
            deeper = max(r[a], r[b_])
            vals = {"A": r[a] / deeper, "B": r[b_] / deeper, "D": r[dd] / deeper, "G": r[g] / deeper}
            ax.plot([min(vals.values()), max(vals.values())], [yc, yc], color=GRID, lw=0.6, zorder=1)
            ax.scatter(vals["A"], yc, s=10, color=FLANK_A, lw=0, zorder=3)
            ax.scatter(vals["B"], yc, s=10, color=FLANK_B, lw=0, zorder=3)
            ax.scatter(vals["D"], yc, s=11, marker="D", facecolor=SURF, edgecolor=INK, lw=0.6, zorder=3)
            ax.scatter(vals["G"], yc, s=13, color=GATEWAY, lw=0, zorder=4)
            p_a, p_b = r[f"p_{kind}_G_gt_A"], r[f"p_{kind}_G_gt_B"]
            if p_a <= 0.05 and p_b <= 0.05:
                ax.text(2.45, yc, "▲", fontsize=FS_SMALL, va="center", ha="center", color=GATEWAY)
            for k, col in [("G", g), ("A", a), ("B", b_), ("D", dd)]:
                add(let, f"{r.dataset} {r.pair}: median {kind} {k}", r[col], DEP, col)
            add(let, f"{r.dataset} {r.pair}: one-sided MW p gateway > A / > B ({kind})",
                f"{p_a:.3g} / {p_b:.3g}", DEP, f"p_{kind}_G_gt_A, p_{kind}_G_gt_B")
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.35, 2.6)
        ax.set_xticks([0.5, 1, 2])
        ax.set_xticklabels(["0.5", "1", "2"])
        ax.minorticks_off()
        ax.axvline(1, color=MUTED, lw=0.5, zorder=1)
        ax.set_xlabel("Median / deeper flank", labelpad=1)
        return ax

    depth_panel(122, "umi", "Total UMIs", "c")
    depth_panel(153, "genes", "Detected genes", "d")

    add("a", "boundaries with Lambda(0) > 2.71", int((x.Lambda0 > 2.71).sum()), BND, "Lambda0",
        "f_hat range at these: " + f"{x[x.Lambda0 > 2.71].f_hat.min():.2f}-{x[x.Lambda0 > 2.71].f_hat.max():.2f}")
    add("a", "max reported limit by atlas", "; ".join(f"{k}: {int(v)}%" for k, v in
        x.groupby("atlas").bound_reported_pct.max().items()), BND, "bound_reported_pct")
    add("c", "simulated summed doublets per boundary (range)", f"{int(x.n_doublets_sim.min())}-{int(x.n_doublets_sim.max())}",
        DEP, "n_doublets_sim", "n = 0.25 (n_A + n_B), clipped to 200-20,000 (depth diagnostics setting)")
    # ratios quoted in the caption
    deeper = np.maximum(x.med_umi_Aflank, x.med_umi_Bflank)
    add("c", "gateway median / simulated doublet median, range", f"{(x.med_umi_G / x.dbl_summed_median_umi).min():.2f}"
        f"–{(x.med_umi_G / x.dbl_summed_median_umi).max():.2f}", DEP, "med_umi_G / dbl_summed_median_umi",
        "also stated in the depth run summary (0.26–0.62)")
    add("c", "simulated doublet median / deeper flank, range",
        f"{(x.dbl_summed_median_umi / deeper).min():.2f}–{(x.dbl_summed_median_umi / deeper).max():.2f}", DEP,
        "dbl_summed_median_umi / max(flank medians)", "depth run summary: 1.40–2.04")
    add("c", "gateway median / deeper flank, range", f"{(x.med_umi_G / deeper).min():.2f}–{(x.med_umi_G / deeper).max():.2f}",
        DEP, "med_umi_G / max(flank medians)", "depth run summary: 0.42–1.10")
    add("c", "boundaries with gateway UMI above both flanks (p<=0.05 both)",
        ";".join(x[(x.p_umi_G_gt_A <= 0.05) & (x.p_umi_G_gt_B <= 0.05)].pair), DEP, "p_umi_G_gt_A, p_umi_G_gt_B")
    add("d", "boundaries with gateway detected genes above both flanks (p<=0.05 both)",
        ";".join(x[(x.p_genes_G_gt_A <= 0.05) & (x.p_genes_G_gt_B <= 0.05)].pair), DEP,
        "p_genes_G_gt_A, p_genes_G_gt_B")

    # ---------------- legend strip (bottom): two compact rows ----------------
    ly = y_end + 7.0
    axL = ax_mm(fig, 1, ly, 178, 9)
    axL.set_xlim(0, 178)
    axL.set_ylim(9, 0)
    axL.axis("off")
    items = [
        (2, 2, dict(marker="s", s=14, color=OTHER), "(a) upper limit"),
        (24, 2, dict(marker="|", s=20, color=INK2), "unrounded crossing"),
        (50, 2, dict(marker="o", s=9, facecolor=INK, edgecolor=INK), "fitted fraction (open: Λ(0) ≤ 2.71)"),
        (101, 2, dict(marker="o", s=11, facecolor=INK, edgecolor=INK), "(b) reported limit"),
        (126, 2, dict(marker="o", s=11, facecolor=SURF, edgecolor=INK), "unrounded crossing"),
        (2, 7, dict(marker="o", s=13, color=GATEWAY), "(c, d) gateway cells"),
        (31, 7, dict(marker="o", s=10, color=FLANK_A), "flank A"),
        (46, 7, dict(marker="o", s=10, color=FLANK_B), "flank B"),
        (61, 7, dict(marker="D", s=11, facecolor=SURF, edgecolor=INK), "simulated summed A+B doublets"),
        (101, 7, dict(marker="$▲$", s=14, color=GATEWAY), "gateway above both flanks"),
    ]
    for xx, yy, kw, txt in items:
        axL.scatter([xx], [yy], lw=0.6, clip_on=False, **kw)
        axL.text(xx + 2.5, yy, txt, fontsize=FS_SMALL, va="center", color=INK)

    pd.DataFrame(src).to_csv(PANEL_SOURCES / "S9_panel_sources.csv", index=False)
    print(save(fig, "figS9_doublet_depth"))


if __name__ == "__main__":
    main()
