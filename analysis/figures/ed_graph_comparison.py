"""Matched graph-model comparison on simulations with known truth (output ed_graph_comparison). This was Extended
Data Fig. 2 of an earlier draft; the paper shows the comparison in Supplementary Fig. S4 (figS4_graph_comparison.py),
so this output is not a figure of the paper.

Raw contact-score ranking AUPRC of the true transition cells, one panel per regime:
(a) P1, low-copy flank markers and bridge; (b) ED, high-copy flank markers; (c) REV, high-copy bridge.
Arms PCA, scVI, MSE graph, Pearson graph, BMI-scVI; dots = 10 simulated datasets, bars = means.
Same plotting code (fig2_simulations.regime_ax), sources and jitter seed as panel a of the earlier Fig. 2 layout
(fig2_simulations.py):
    graph_comparison/sim_auprc.csv, graph_comparison/sim_verdict.csv (set secondary_reps0-9, BMI; P1 asserted)
Panel source: <work>/figures/panel_sources/ed_graph_comparison_values.csv (the panel-a rows of fig2sim_values.csv,
lettered a-c by regime).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fig2_simulations as F2
import style as S

H = 46.0
LETTER_X = (0.0, 61.0, 118.5)    # panel letters (mm)
AX_X = (13.0, 70.5, 128.0)       # axes left edges, as in the earlier layout
AX_TOP, AX_W, AX_H = 7.5, 48.0, 30.0


def main():
    src = []
    fig = S.figure(H)
    d, v = F2.load_graph_comparison()
    rng = np.random.default_rng(2)  # horizontal jitter only; same seed and order as the earlier layout
    for k, ((reg, title), lt) in enumerate(zip(F2.REGIMES, "abc")):
        S.letter(fig, LETTER_X[k], 1.5, lt)
        fig.text((LETTER_X[k] + 6) / S.WIDTH_MM, 1 - 2.1 / H, title, va="top", fontsize=S.FS, fontweight="bold",
                 color=S.INK)
        ax = S.ax_mm(fig, AX_X[k], AX_TOP, AX_W, AX_H)
        F2.regime_ax(ax, reg, d, v, rng, src, panel=lt, ylabel=(k == 0), title=None)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed_graph_comparison_values.csv", index=False)
    print(S.save(fig, "ed_graph_comparison"))


if __name__ == "__main__":
    main()
