"""WOT gateway cells, CellRank and Palantir (rebuilt comparison of the comparator analysis; output
ed6_wot_cellrank_palantir). An additional figure; not a figure of the paper. The paper shows summaries of the same
comparison in Extended Data Fig. 14f, g (supplement/figures/figS10_comparators.py; Supplementary Note 4). The ed<n> prefix of the file name is not an Extended Data number of the paper.

(a-f) UMAP (BMI-scVI, stored X_umap in <original_root>/analysis/exp/wot/results/wot_{cond}/trained/embeddings.h5ad)
      with the original percentile-selected gateway set (<original_root>/analysis/exp/wot/results/gateway/wot_{cond}/
      MET_IPS/is_gateway.npy) and the top-entropy CellRank / Palantir cells of the original design replayed with pinned
      versions, same size (<work_dir>/comparators/wot_rebuild/{cond}/selected_{cellrank,palantir}_H_N_hist.npy).
      Rows: serum (a-c), 2i/LIF (d-f); Jaccard with the gateway set recomputed and asserted.
(g)   median F_iPSC of each selection: wot_rebuild/{cond}/comparison.csv (median_F_new; serum verified maps,
      2i/LIF recomputed maps).
(h)   Jaccard of each comparator selection with the gateway set: comparison.csv (jaccard_vs_hist_gateway).
Outputs: <figures_dir>/ed6_wot_cellrank_palantir.{pdf,png}; <work_dir>/figures/panel_sources/ed6_values.csv.
Run: python analysis/figures/ed6_wot_cellrank.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd

import ed_wot_common as W
import style as S

# F_iPSC set as in the other WOT figures: Arial, italic F, subscript iPSC at >= 6 pt (0.93 x a 6.5-pt label;
# SHRINK_FACTOR is a private matplotlib setting)
import matplotlib as _mpl  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.93
_mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                      "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial"})
FIPSC = r"$\mathit{F}_{\mathrm{iPSC}}$"

RB = P.out("comparators") / "wot_rebuild"
SETS = [("gateway_historical", None, "BMI-scVI gateway"),
        ("cellrank_H_N_hist", "selected_cellrank_H_N_hist.npy", "CellRank"),
        ("palantir_H_N_hist", "selected_palantir_H_N_hist.npy", "Palantir")]
# short panel titles; no n or composition subtitles (three largest WOT labels of each selection), no bar value
# labels in (g, h) and no footnote (values are in panel_sources/ed6_values.csv; the caption carries them).
CTRL = "#8f8e88"


def main():
    """Draw panels a-h and write the panel source table."""
    H = 150.0
    fig = S.figure(H)
    src = []
    rng = np.random.default_rng(0)  # draw order only
    letters = iter("abcdef")
    comp = {}
    for r, cond in enumerate(("serum", "2i")):
        um, _, _ = W.umap_and_labels("bmi", cond)
        major = W.fine_labels("bmi", cond)
        gw, _ = W.original_set("bmi", cond)
        gi = np.flatnonzero(gw)
        cmp_ = pd.read_csv(RB / cond / "comparison.csv").set_index("set")
        comp[cond] = cmp_
        order = rng.permutation(um.shape[0])
        cols = np.full(um.shape[0], S.BG_CELLS, dtype=object)
        cols[major == "MET"] = S.FLANK_A
        cols[major == "IPS"] = S.FLANK_B
        for c, (key, fname, lab) in enumerate(SETS):
            sel = gi if fname is None else np.load(RB / cond / fname).astype(int)
            row = cmp_.loc[key]
            assert len(sel) == int(row.n)
            jac = np.intersect1d(sel, gi).size / np.union1d(sel, gi).size
            assert abs(jac - row.jaccard_vs_hist_gateway) < 1e-12
            x0, y0 = 1 + c * 60, 15 + r * 52
            S.letter(fig, x0, y0 - 5.5, next(letters))
            fig.text((x0 + 5) / 180, 1 - (y0 - 4.6) / H, f"{W.COND_LABEL[cond]} · {lab}",
                     fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
            ax = S.ax_mm(fig, x0 + 3, y0 + 1, 55, 42)
            ax.scatter(um[order, 0], um[order, 1], s=0.05, c=cols[order], alpha=0.55, lw=0, rasterized=True, zorder=1)
            ax.scatter(um[sel, 0], um[sel, 1], s=9, marker="x", c=S.GATEWAY if fname is None else S.INK, lw=0.7,
                       zorder=4)
            W.umap_axis(ax)
            src.append(dict(panel="a-f", condition=cond, set=key, n=len(sel), jaccard_vs_gateway=jac,
                            composition=row.composition,
                            source=("analysis/exp/wot/results/gateway/wot_%s/MET_IPS/is_gateway.npy" % cond)
                            if fname is None else f"comparators/wot_rebuild/{cond}/{fname}"))
    # legend for a-f
    lg = S.ax_mm(fig, 6, 3.0, 172, 4)
    lg.axis("off")
    lg.set_xlim(0, 172)
    lg.set_ylim(0, 1)
    items = [(S.FLANK_A, "MET"), (S.FLANK_B, "iPSC"), (S.BG_CELLS, "other states")]
    xx = 0
    for col, lab in items:
        lg.scatter([xx + 1], [0.5], s=10, c=col, lw=0)
        lg.text(xx + 2.6, 0.5, lab, fontsize=S.FS_SMALL, va="center", color=S.INK)
        xx += 6 + 1.25 * len(lab)
    lg.scatter([xx + 4], [0.5], s=12, marker="x", c=S.GATEWAY, lw=0.8)
    lg.text(xx + 5.8, 0.5, "gateway cells (top-percentile)", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([xx + 38], [0.5], s=12, marker="x", c=S.INK, lw=0.8)
    lg.text(xx + 39.8, 0.5, "comparator top-entropy cells", fontsize=S.FS_SMALL, va="center", color=S.INK)

    # (g) median F_iPSC and (h) Jaccard
    yb = 118
    S.letter(fig, 1, yb - 4.5, "g")
    S.letter(fig, 92, yb - 4.5, "h")
    axg = S.ax_mm(fig, 16, yb, 68, 22)
    axh = S.ax_mm(fig, 107, yb, 68, 22)
    labs_x = ["BMI-scVI\ngateway", "CellRank", "Palantir"]
    for k, cond in enumerate(("serum", "2i")):
        cmp_ = comp[cond]
        for j, (key, fname, lab) in enumerate(SETS):
            x = k * 4 + j
            v = float(cmp_.loc[key, "median_F_new"]) * 1e6
            axg.bar(x, v, width=0.62, color=S.GATEWAY if fname is None else CTRL, zorder=2)
            src.append(dict(panel="g", condition=cond, set=key, median_F=v / 1e6,
                            maps=("verified stored maps" if cond == "serum" else "recomputed maps"),
                            source=f"comparators/wot_rebuild/{cond}/comparison.csv"))
            if fname is not None:
                jv = float(cmp_.loc[key, "jaccard_vs_hist_gateway"])
                xh = k * 3 + (j - 1)
                axh.bar(xh, jv, width=0.62, color=CTRL, zorder=2)
                if jv == 0:  # a zero bar is invisible: say so
                    axh.text(xh, 0.004, "0", ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK)
                src.append(dict(panel="h", condition=cond, set=key, jaccard_vs_gateway=jv,
                                jaccard_vs_v2_gateway=float(cmp_.loc[key, "jaccard_vs_v2_gateway"]),
                                source=f"comparators/wot_rebuild/{cond}/comparison.csv"))
    axg.set_xticks([0, 1, 2, 4, 5, 6], labs_x * 2, fontsize=S.FS_SMALL)
    axg.tick_params(axis="x", length=0)
    for k, cond in enumerate(("serum", "2i")):
        axg.text(k * 4 + 1, -0.22, W.COND_LABEL[cond], transform=axg.get_xaxis_transform(), ha="center", va="top",
                 fontsize=S.FS, color=S.INK, fontweight="bold")
        axh.text(k * 3 + 0.5, -0.22, W.COND_LABEL[cond], transform=axh.get_xaxis_transform(), ha="center", va="top",
                 fontsize=S.FS, color=S.INK, fontweight="bold")
    axg.set_ylabel("Median " + FIPSC + "\n(per million)", labelpad=1)
    axg.set_ylim(0, 23)
    S.ygrid(axg)
    axg.set_title("iPSC fate of each selection", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    axh.set_xticks([0, 1, 3, 4], ["CellRank", "Palantir"] * 2, fontsize=S.FS_SMALL)
    axh.tick_params(axis="x", length=0)
    axh.set_xlim(-0.7, 4.7)
    axh.set_ylim(0, 0.12)
    axh.set_yticks([0, 0.05, 0.1], ["0", "0.05", "0.10"])
    axh.set_ylabel("Jaccard", labelpad=1)
    S.ygrid(axh)
    axh.set_title("Overlap with the gateway set", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed6_values.csv", index=False)
    print(S.save(fig, "ed6_wot_cellrank_palantir"))


if __name__ == "__main__":
    main()
