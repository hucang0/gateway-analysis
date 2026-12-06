"""Fig. 9 (i): replication from E15.5 to E14.5 (pancreas), as a stand-alone panel (file fig10j_crossstage).

Source folder: <work_dir>/heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/ (offset tmm_groups).
  left : replication_e15_to_e14.csv (family = bell: replicated/K in column confirmed, rate, Wilson CI) and
         replication_<pair>_null_bell.npy (1,000 expression-matched gene sets tested the same way)
  right: replication_<pair>_genes.csv (discovery lfc_A, lfc_B, q; replication unit lfc_A_conf, lfc_B_conf,
         q_conf_allK = BH over all discovery genes of the boundary) and e15_genetest_<pair>.csv.gz /
         e14_genetest_<pair>.csv.gz (per-flank one-sided p, p1_bell_A, p1_bell_B; in the panel source only)
lfc_A, lfc_B are log2(flank / gateway) (gene-test convention); drawn here as log2(gateway / flank) = -lfc.
The gene test stores estimates and p values, not standard errors, so no interval is drawn for the fold changes.
Outputs: <figures_dir>/fig10j_crossstage.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig10j_values.csv. Run: python analysis/figures/fig10j_crossstage.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd

import style as S

D = P.out("heldout/atlases") / "pancreas_e15_to_e14/gate2_tmm_groups"
PAIRS = [("Ngn3 high EP|Pre-endocrine", "Ngn3_high_EP__Pre-endocrine", "Hub entry", "Ngn3 high EP", "Pre-endocrine"),
         ("Pre-endocrine|Alpha", "Pre-endocrine__Alpha", "Alpha exit", "Pre-endocrine", "Alpha"),
         ("Pre-endocrine|Beta", "Pre-endocrine__Beta", "Beta exit", "Pre-endocrine", "Beta")]
GENES = [("Cck", 0), ("Gch1", 1)]


def fmt_p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m}e−{abs(int(e))}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def main():
    """Draw panel i (left: replication rates against matched gene sets; right: Cck and Gch1) and its panel source."""
    src = []
    H = 58.0
    fig = S.figure(H)
    S.letter(fig, 0, 1.5, "i")
    fig.text(6 / 180, 1 - 2.1 / H, "Replication from E15.5 to E14.5", fontsize=S.FS,
             fontweight="bold", color=S.INK, va="top")
    rep = pd.read_csv(D / "replication_e15_to_e14.csv")
    rep = rep[rep.family == "bell"].set_index("pair")

    # left: replication rate of the discovery bell genes (Wilson CI) against expression-matched gene sets
    ax = S.ax_mm(fig, 30, 13, 52, 30)
    rng = np.random.default_rng(0)  # jitter only
    for i, (pair, fkey, lab, a, b) in enumerate(PAIRS):
        r = rep.loc[pair]
        null = np.load(D / f"replication_{fkey}_null_bell.npy")
        assert len(null) == 1000
        vals, cnt = np.unique(np.round(null, 10), return_counts=True)
        for v_, c_ in zip(vals, cnt):
            hh = 0.62 * c_ / cnt.max()
            ax.plot([v_, v_], [i + 0.31 - hh, i + 0.31], color="#a9a8a2", lw=1.4, solid_capstyle="butt", zorder=1)
        ax.plot([r.null_q99] * 2, [i - 0.3, i + 0.3], color=S.INK2, lw=0.7, zorder=2)
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=S.INK, lw=1.0, zorder=3, solid_capstyle="butt")
        ax.scatter([r.rate], [i], s=16, color=S.BLUE, edgecolor=S.SURF, linewidth=0.8, zorder=4, clip_on=False)
        ax.text(-0.03, i, f"{lab}\n{a}–{b}", ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK,
                transform=ax.get_yaxis_transform(), linespacing=1.0)
        src.append(dict(panel="i_left", pair=pair, K=int(r.K), confirmed=int(r.confirmed), rate=r.rate, lo=r.ci_lo,
                        hi=r.ci_hi, null_mean=r.null_mean, null_q99=r.null_q99, p_vs_null=r.p_vs_null,
                        source=f"gate2_tmm_groups/replication_e15_to_e14.csv; replication_{fkey}_null_bell.npy"))
    ax.set_ylim(2.6, -0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.02, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Bell genes replicated at E14.5 (share)", labelpad=1)
    S.xgrid(ax)
    lg = S.ax_mm(fig, 1, 52.5, 90, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 90)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=12, color=S.BLUE, lw=0)
    lg.text(2.4, 0.5, "observed", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.plot([15.5, 15.5], [0.2, 0.8], color="#a9a8a2", lw=1.4, solid_capstyle="butt")
    lg.text(17, 0.5, "expression-matched gene sets", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.plot([47, 47], [0.15, 0.85], color=S.INK2, lw=0.7)
    lg.text(48.2, 0.5, "null 99th percentile", fontsize=S.FS_SMALL, va="center", color=S.INK)

    # right: Cck (hub entry) and Gch1 (alpha exit), discovery (E15.5) vs replication (E14.5) cells
    ax = S.ax_mm(fig, 141, 13, 22, 34)
    rows = []
    for gene, pi in GENES:
        pair, fkey, lab, a, b = PAIRS[pi]
        g = pd.read_csv(D / f"replication_{fkey}_genes.csv").set_index("gene").loc[gene]
        e15 = pd.read_csv(D / f"e15_genetest_{fkey}.csv.gz").set_index("gene").loc[gene]
        e14 = pd.read_csv(D / f"e14_genetest_{fkey}.csv.gz").set_index("gene").loc[gene]
        assert abs(e15.lfc_A - g.lfc_A) < 1e-9 and abs(e14.lfc_A - g.lfc_A_conf) < 1e-9 and bool(g.confirmed_allK)
        rows.append(dict(gene=gene, lab=lab, a=a, b=b, unit="E15.5", sel="discovery: frozen full-depth set",
                         gA=-g.lfc_A, gB=-g.lfc_B, pA=e15.p1_bell_A, pB=e15.p1_bell_B, q=g.q))
        rows.append(dict(gene=gene, lab=lab, a=a, b=b, unit="E14.5", sel="selected without the tested genes",
                         gA=-g.lfc_A_conf, gB=-g.lfc_B_conf, pA=e14.p1_bell_A, pB=e14.p1_bell_B, q=g.q_conf_allK))
    ys = [0, 1, 3.2, 4.2]
    ax.set_ylim(4.75, -1.65)
    for y, r in zip(ys, rows):
        ax.plot([0, max(r["gA"], r["gB"])], [y, y], color=S.GRID, lw=0.6, zorder=1)
        ax.scatter([r["gA"]], [y], marker="o", s=14, facecolor=S.SURF, edgecolor=S.INK, linewidth=0.8, zorder=3)
        ax.scatter([r["gB"]], [y], marker="o", s=14, facecolor=S.INK, edgecolor=S.INK, linewidth=0.8, zorder=3)
        ax.text(-0.06, y, f"{r['unit']}", ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK,
                transform=ax.get_yaxis_transform())
        src.append(dict(panel="i_right", gene=r["gene"], boundary=r["lab"], unit=r["unit"], selection=r["sel"],
                        log2_gateway_over_A=r["gA"], log2_gateway_over_B=r["gB"], p_one_sided_A=r["pA"],
                        p_one_sided_B=r["pB"], q=r["q"],
                        source="gate2_tmm_groups/replication_*_genes.csv; e15/e14_genetest_*.csv.gz"))
    for yy, (gene, pi) in zip((-1.2, 2.0), GENES):
        pair, fkey, lab, a, b = PAIRS[pi]
        ax.text(-0.06, yy, f"{gene}, {lab.lower()}", ha="right", va="center", fontsize=S.FS, color=S.INK,
                fontweight="bold", transform=ax.get_yaxis_transform(), style="italic")
        ax.text(-0.06, yy + 0.6, f"○ {a}   ● {b}", ha="right", va="center", fontsize=S.FS_SMALL,
                color=S.INK2, transform=ax.get_yaxis_transform(), fontfamily=["DejaVu Sans"])
    ax.axvline(0, color=S.INK2, lw=0.6, zorder=0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.2, 2.2)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("log2 (gateway / flank)", labelpad=1)
    S.xgrid(ax)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig10j_values.csv", index=False)
    print(S.save(fig, "fig10j_crossstage"))


if __name__ == "__main__":
    main()
