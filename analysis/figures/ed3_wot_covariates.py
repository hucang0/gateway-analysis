"""Extended Data Fig. 12: technical covariates of the original (top-percentile) WOT gateway sets (serum n = 83,
2i/LIF n = 85). Output <figures_dir>/ed3_wot_covariates.{pdf,png} (the file name keeps the number it was written
under); panel source <work_dir>/figures/panel_sources/ed3_values.csv. Run: python analysis/figures/ed3_wot_covariates.py
(or run.py).

Sources: <work_dir>/original_analysis/wot/results/derived/ (written by original_analysis/wot/render_ed_confound.py
from the archive of the original analysis):
  (a,b,d / f,g,i) count-matrix total, mitochondrial %, ribosomal %: ed_confound_stats.csv (gateway / other medians and
                  means, two-sided Mann-Whitney p, rank-biserial r). Per-cell values of these three metrics are NOT
                  stored, so the panels show the stored summaries, not distributions.
                  "lib_size" is NOT a raw UMI total: render_ed_confound.py sums layers['counts'] of
                  <original_root>/analysis/exp/wot/results/inputs/wot_{serum,2i}_full.h5ad (-> traj_full_{serum,2i}.h5ad), which is
                  rint(counts per 10,000) of the WOT tutorial matrix (X == counts; row sums 8,983-10,970 in the first
                  3,000 serum cells). The row sums of that layer over the 83 serum / 85 2i gateway cells have medians
                  10,213 / 10,381, the stored gateway medians. Hence the label "Count-matrix total (CP10k-scaled)".
  (c / h)         cell-cycle phase fractions and chi-square p: ed_confound_phase_fractions.csv
  (e / j)         Scrublet doublet scores per cell: ed_confound_doublet_scores_{serum,2i}.csv.gz;
                  medians, called doublets and p: ed_confound_doublet_stats.json
Panel letters: row 1 a-e (serum), row 2 f-j (2i/LIF).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import json

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import style as S

D = P.out("original_analysis/wot") / "results/derived"
COND = [("serum", "Serum"), ("2i", "2i/LIF")]
PHASE_COL = {"G1": "#a9a8a2", "S": "#7d7c77", "G2M": "#3f3e3b"}  # ordinal grey ramp (cycle order)
PHASE_TXT = {"G1": S.INK, "S": "#ffffff", "G2M": "#ffffff"}
CTRL = "#8f8e88"


def fmt_p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m}e−{abs(int(e))}"
    return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def summary_panel(ax, r, ylabel, unit_fmt):
    """Stored gateway and other-cell median (dot) and mean (diamond) of one metric, with Mann-Whitney p and
    rank-biserial r (per-cell values are not stored)."""
    for x, med, mean, col in ((0, r.gateway_median, r.gateway_mean, S.GATEWAY),
                              (1, r.non_gateway_median, r.non_gateway_mean, CTRL)):
        ax.scatter([x], [med], s=22, color=col, zorder=3, edgecolor=S.SURF, linewidth=0.8)
        ax.scatter([x + 0.22], [mean], s=18, marker="D", facecolor=S.SURF, edgecolor=col, linewidth=0.9, zorder=3)
    vals = [r.gateway_median, r.gateway_mean, r.non_gateway_median, r.non_gateway_mean]
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.6, abs(hi) * 0.08)
    ax.set_ylim(lo - pad, hi + pad * 1.6)
    ax.set_xlim(-0.75, 1.5)
    ax.set_xticks([0, 1], ["Gateway", "Other"])  # n and median values are in the caption
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylabel, labelpad=1)
    S.ygrid(ax)
    ax.text(0.5, 0.97, f"p = {fmt_p(r.p_value)}; r = {r.rank_biserial:+.2f}", transform=ax.transAxes,
            ha="center", va="top", fontsize=S.FS_SMALL, color=S.INK2)


def phase_panel(ax, ph):
    """Stacked cell-cycle phase fractions of gateway and other cells, G2M share labelled, chi-square p."""
    for x, grp, lab in ((0, "gateway", "Gateway"), (1, "non_gateway", "Other")):
        sub = ph[ph.group == grp].set_index("phase")
        bottom = 0.0
        for p in ("G1", "S", "G2M"):
            f = float(sub.loc[p, "fraction"])
            ax.bar(x, f, bottom=bottom, width=0.6, color=PHASE_COL[p], edgecolor=S.SURF, linewidth=0.6, zorder=2)
            if p == "G2M":  # only the G2M share (the panel's message) is labelled
                lab_ = f"{p}\n{f * 100:.0f}%"
                ax.text(x, bottom + f / 2, lab_, ha="center", va="center", fontsize=S.FS_SMALL,
                        color=PHASE_TXT[p], zorder=3, linespacing=1.0)
            bottom += f
    n_g = int(ph[ph.group == "gateway"].group_total.iloc[0])
    n_o = int(ph[ph.group == "non_gateway"].group_total.iloc[0])
    ax.set_xticks([0, 1], ["Gateway", "Other"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_ylabel("Fraction of cells", labelpad=1)
    ax.text(0.5, 0.995, f"χ² p = {fmt_p(float(ph.chi2_p_value.iloc[0]))}", transform=ax.transAxes,
            ha="center", va="top", fontsize=S.FS_SMALL, color=S.INK2)


def doublet_panel(ax, df, st, rng):
    """Scrublet scores: gateway cells as jittered dots with their median, other cells as a box (5-25-50-75-95%)."""
    g = df.loc[df.is_gateway == 1, "doublet_score"].to_numpy(float)
    o = df.loc[df.is_gateway == 0, "doublet_score"].to_numpy(float)
    assert len(g) == st["n_gateway"] and len(o) == st["n_non_gateway"]
    ax.scatter(rng.uniform(-0.22, 0.22, len(g)), g, s=3.0, color=S.GATEWAY, alpha=0.85, lw=0, zorder=2)
    ax.plot([-0.3, 0.3], [st["median_gateway"]] * 2, color=S.INK, lw=1.1, zorder=3)
    q05, q25, q50, q75, q95 = np.percentile(o, [5, 25, 50, 75, 95])
    ax.plot([1, 1], [q05, q95], color=S.INK2, lw=0.6, zorder=2)
    ax.add_patch(Rectangle((0.8, q25), 0.4, q75 - q25, fc=S.BG_CELLS, ec="none", zorder=2))
    ax.plot([0.8, 1.2], [q50, q50], color=S.INK, lw=1.1, zorder=3)
    top = max(np.percentile(g, 100), q95) * 1.35
    ax.set_ylim(0, top)
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1], ["Gateway", "Other"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Scrublet doublet score", labelpad=1)
    S.ygrid(ax)
    ax.text(0.5, 0.97, f"p = {fmt_p(st['p_value'])}",
            transform=ax.transAxes, ha="center", va="top", fontsize=S.FS_SMALL, color=S.INK2, linespacing=1.0)
    return dict(q05=q05, q25=q25, q50=q50, q75=q75, q95=q95, n_gateway=len(g), n_other=len(o))


def main():
    """Draw panels a-j (row 1 serum, row 2 2i/LIF) and write the panel source table."""
    stats = pd.read_csv(D / "ed_confound_stats.csv")
    phases = pd.read_csv(D / "ed_confound_phase_fractions.csv")
    dstats = json.load(open(D / "ed_confound_doublet_stats.json"))
    H = 101.0
    fig = S.figure(H)
    rng = np.random.default_rng(0)  # jitter only
    src = []
    letters = [["a", "b", "c", "d", "e"], ["f", "g", "h", "i", "j"]]
    xs = [14, 49.5, 85, 120, 155]
    w = 23
    metrics = [("lib_size", "Count-matrix total\n(CP10k-scaled)", lambda v: f"{v:,.0f}"),
               ("mito_frac", "Mitochondrial reads (%)", lambda v: f"{v:.1f}"),
               (None, None, None),
               ("ribo_frac", "Ribosomal reads (%)", lambda v: f"{v:.1f}")]
    for r, (cond, clab) in enumerate(COND):
        y0 = 15 + r * 46
        fig.text(1.0 / 180, 1 - (y0 - 7.5) / H, clab, fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
        for j, x in enumerate(xs):
            ax = S.ax_mm(fig, x, y0, w, 29)
            S.letter(fig, x - 13, y0 - 3.6, letters[r][j])
            if j in (0, 1, 3):
                key, lab, fmt = metrics[j]
                row = stats[(stats.condition == cond) & (stats.metric == key)].iloc[0]
                summary_panel(ax, row, lab, fmt)
                src.append(dict(condition=cond, panel=letters[r][j], metric=key, gateway_median=row.gateway_median,
                                other_median=row.non_gateway_median, gateway_mean=row.gateway_mean,
                                other_mean=row.non_gateway_mean, p=row.p_value, rank_biserial=row.rank_biserial,
                                source="analysis/exp/wot/results/derived/ed_confound_stats.csv"))
            elif j == 2:
                ph = phases[phases.condition == cond]
                phase_panel(ax, ph)
                for _, q in ph.iterrows():
                    src.append(dict(condition=cond, panel=letters[r][j], metric=f"phase {q.phase} ({q.group})",
                                    fraction=q.fraction, n=q.n_cells, p=q.chi2_p_value,
                                    source="analysis/exp/wot/results/derived/ed_confound_phase_fractions.csv"))
            else:
                df = pd.read_csv(D / f"ed_confound_doublet_scores_{cond}.csv.gz")
                q = doublet_panel(ax, df, dstats[cond], rng)
                src.append(dict(condition=cond, panel=letters[r][j], metric="scrublet doublet score",
                                gateway_median=dstats[cond]["median_gateway"],
                                other_median=dstats[cond]["median_non_gateway"], p=dstats[cond]["p_value"],
                                called_gateway=dstats[cond]["predicted_doublet_gateway"], **q,
                                source=f"analysis/exp/wot/results/derived/ed_confound_doublet_scores_{cond}.csv.gz; "
                                       "ed_confound_doublet_stats.json"))
    lg = S.ax_mm(fig, 2, H - 6.5, 176, 4)
    lg.axis("off")
    lg.set_xlim(0, 176)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=14, color=S.INK2, lw=0)
    lg.text(2.6, 0.5, "median", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([15], [0.5], s=12, marker="D", facecolor=S.SURF, edgecolor=S.INK2, linewidth=0.9)
    lg.text(16.6, 0.5, "mean", fontsize=S.FS_SMALL, va="center", color=S.INK)
    for k_, ph_ in enumerate(("G1", "S", "G2M")):
        lg.add_patch(Rectangle((78 + k_ * 9, 0.2), 2.4, 0.6, fc=PHASE_COL[ph_], ec="none"))
        lg.text(81 + k_ * 9, 0.5, ph_, fontsize=S.FS_SMALL, va="center", color=S.INK)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed3_values.csv", index=False)
    print(S.save(fig, "ed3_wot_covariates"))


if __name__ == "__main__":
    main()
