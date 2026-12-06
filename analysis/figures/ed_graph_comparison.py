"""Stand-alone layout of the matched graph-model comparison on simulations with known truth (output
ed_graph_comparison; not a figure of the paper). The paper's Extended Data Fig. 5 is drawn by
supplement/figures/figS4_graph_comparison.py, not by this script.

Raw contact-score ranking AUPRC of the true transition cells, one panel per regime:
(a) P1, low-copy flank markers and bridge; (b) ED, high-copy (abundant) flank markers; (c) REV, high-copy (abundant)
bridge.
Arms PCA, scVI, MSE graph, Pearson graph, BMI-scVI; dots = 10 simulated datasets, bars = means.
Same plotting code (fig2_simulations.regime_ax), sources and jitter seed as panel a of the alternative Fig. 2 layout
(fig2_simulations.py):
    graph_comparison/sim_auprc.csv, graph_comparison/sim_verdict.csv (set secondary_reps0-9, BMI; P1 asserted)
(<work_dir>/graph_comparison/, written by representations/graph_comparison/).
Outputs: <figures_dir>/ed_graph_comparison.{pdf,png}; panel source
<work_dir>/figures/panel_sources/ed_graph_comparison_values.csv (the panel-a rows of fig2sim_values.csv, lettered a-c
by regime). Run: python analysis/figures/ed_graph_comparison.py (or run.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fig2_simulations as F2
import style as S

H = 46.0
LETTER_X = (0.0, 61.0, 118.5)    # panel letters (mm)
AX_X = (13.0, 70.5, 128.0)       # axes left edges, as in fig2_simulations.py
AX_TOP, AX_W, AX_H = 7.5, 48.0, 30.0


def main():
    """Draw the three regime panels with fig2_simulations.regime_ax and write the panel source table."""
    src = []
    fig = S.figure(H)
    d, v = F2.load_graph_comparison()
    rng = np.random.default_rng(2)  # horizontal jitter only; same seed and order as fig2_simulations.py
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
