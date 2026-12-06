"""Alternative layout of Fig. 2 (graph comparison, calibration and benchmark on simulations in one figure; output
fig2_simulations, not a figure of the paper). In the paper the graph comparison (a) is Extended Data Fig. 5, drawn by
supplement/figures/figS4_graph_comparison.py (ed_graph_comparison.py draws a stand-alone layout of panel a with
load_graph_comparison() and regime_ax() below), and (b, c) correspond to Fig. 2a, b, which fig2_simulations_v2.py
draws with plain-language labels and without the fixed-percentile baseline.
Run: python analysis/figures/fig2_simulations.py (run.py runs it). Outputs: <figures_dir>/fig2_simulations.{pdf,png},
<work_dir>/figures/panel_sources/fig2sim_values.csv.

(a) graph comparison (inputs shared with Extended Data Fig. 5):
    per-replicate raw contact-score (s0) ranking AUPRC   graph_comparison/sim_auprc.csv (10 replicates per regime x arm)
    BMI-scVI minus the best alternative, paired t CI     graph_comparison/sim_verdict.csv (set secondary_reps0-9, BMI)
(b) calibration       = fig1_overview.panel_d (simulations, benchmark)
(c) head-to-head      = fig1_overview.panel_e (benchmark)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd

import fig1_overview as F1
import style as S

GRAPHS = P.out("graph_comparison")
H = 141.0
# simulated regimes of the graph comparison: P1 low-copy flank markers and bridge; ED high-copy (abundant) flank
# markers; REV the reverse, a high-copy (abundant) bridge program
REGIMES = [("P1", "Low-copy markers and bridge (P1)"), ("ED", "High-copy flank markers (ED)"),
           ("REV", "High-copy bridge (REV)")]
ARMS = [("PCA", "PCA"), ("scVI", "scVI"), ("MSE", "MSE\ngraph"), ("Pearson", "Pearson\ngraph"),
        ("BMI", "BMI-scVI")]
# dots wear the method identity colour (style.M_*); means and text stay ink
ARM_COL = {"PCA": S.M_PCA, "scVI": S.M_SCVI, "MSE": S.M_MSE, "Pearson": S.M_PEARSON, "BMI": S.M_BMI}
BEST_LABEL = {"PCA": "PCA", "scVI": "scVI", "MSE": "MSE graph", "Pearson": "Pearson graph"}


def tfig(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / H, s, va="top", **kw)


def load_graph_comparison():
    """Per-replicate AUPRC and the BMI-scVI-minus-best-alternative verdicts (set secondary_reps0-9)."""
    d = pd.read_csv(GRAPHS / "sim_auprc.csv")
    v = pd.read_csv(GRAPHS / "sim_verdict.csv")
    v = v[(v.set == "secondary_reps0-9") & (v.bmi_arm == "BMI")].set_index("regime")
    p1 = v.loc["P1"]
    assert (round(p1.mean_diff, 3), round(p1.ci_lo, 3), round(p1.ci_hi, 3)) == (0.062, 0.019, 0.104)
    return d, v


def regime_ax(ax, reg, d, v, rng, src, panel="a", ylabel=True, title=None):
    """One regime: dots = 10 replicates per arm (method colours), bar = mean. Shared by panel_a below and by
    ed_graph_comparison.py, so both draw the same plot."""
    sub = d[d.regime == reg]
    for j, (arm, lab) in enumerate(ARMS):
        vals = sub[sub.arm == arm].sort_values("rep").auprc.to_numpy(float)
        assert len(vals) == 10, (reg, arm, len(vals))
        ax.scatter(j + rng.uniform(-0.18, 0.18, len(vals)), vals, s=5, color=ARM_COL[arm], alpha=0.9, lw=0,
                   zorder=2)
        ax.plot([j - 0.32, j + 0.32], [vals.mean()] * 2, color=S.INK, lw=1.3, solid_capstyle="butt", zorder=3)
        src.append(dict(panel=panel, regime=reg, arm=arm, n=len(vals), mean=vals.mean(),
                        source="graph_comparison/sim_auprc.csv"))
    r = v.loc[reg]
    assert int(r.n) == 10
    ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS], fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.6, len(ARMS) - 0.4)
    ax.set_ylim(0, 0.9)
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    if ylabel:
        ax.set_ylabel("Raw contact-score\nranking AUPRC")
    S.ygrid(ax)
    if title:
        ax.set_title(title, fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=3)
    # the paired-t difference is in the caption and the source table, not on the panel
    src.append(dict(panel=panel, regime=reg, comparison=f"BMI - {r.best_comparator} (best alternative)",
                    diff=r.mean_diff, lo=r.ci_lo, hi=r.ci_hi, n=int(r.n), verdict=r.verdict,
                    source="graph_comparison/sim_verdict.csv (secondary_reps0-9)"))


def panel_a(fig, y0, src):
    """Panel a: one regime_ax per simulated regime, side by side, y0 mm below the top of fig."""
    S.letter(fig, 0, y0, "a")
    tfig(fig, 6, y0 + 0.6, "Matched graph-model comparison", fontweight="bold")
    d, v = load_graph_comparison()
    rng = np.random.default_rng(2)  # horizontal jitter only
    for k, (reg, title) in enumerate(REGIMES):
        ax = S.ax_mm(fig, 13 + k * 57.5, y0 + 9.5, 48, 26)
        regime_ax(ax, reg, d, v, rng, src, panel="a", ylabel=(k == 0), title=title)


def main():
    """Draw the three-part layout (a graph comparison, b calibration, c benchmark) and its panel sources."""
    src = []
    fig = S.figure(H)
    panel_a(fig, 1.5, src)
    F1.panel_d(fig, 46.5, src, letter="b")
    F1.panel_e(fig, 104.0, src, letter="c")
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig2sim_values.csv", index=False)
    print(S.save(fig, "fig2_simulations"))


if __name__ == "__main__":
    main()
