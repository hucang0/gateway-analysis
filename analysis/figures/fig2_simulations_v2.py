"""Fig. 2: calibration and head-to-head benchmark on simulations with known truth (output fig2_simulations_v2).

(a) calibration     = fig1_overview.panel_d (simulations, benchmark)
(b) head-to-head    = fig1_overview.panel_e (benchmark)
The graph comparison is in Supplementary Fig. S4 (ed_graph_comparison.py draws its earlier stand-alone
version). Both panels are drawn by the same code and
jitter seed as panels b and c of the earlier layout fig2_simulations.py, moved up and relettered.
Panel source: <work>/figures/panel_sources/fig2sim_v2_values.csv (sub-panel ids d.1-d.3 -> a.1-a.3, e.1-e.3 ->
b.1-b.3).
"""
from __future__ import annotations

import pandas as pd

import fig1_overview as F1
import style as S

H = 97.0
Y_A, Y_B = 1.5, 60.0      # panel_d spans ~57 mm (forest-plot x label ends at Y_A + 56); panel_e ~34 mm
RELETTER = {"d": "a", "e": "b"}


def main():
    src = []
    fig = S.figure(H)
    F1.panel_d(fig, Y_A, src, letter="a")
    F1.panel_e(fig, Y_B, src, letter="b")
    for r in src:
        r["panel"] = RELETTER[r["panel"][0]] + r["panel"][1:]
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig2sim_v2_values.csv", index=False)
    print(S.save(fig, "fig2_simulations_v2"))


if __name__ == "__main__":
    main()
