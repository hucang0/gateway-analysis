"""Extended Data Fig. 1: the BMI-scVI representation (output ed_bmi_pipeline).

The five-step drawing of fig1_principle_workflow.panel_c (panel c of the alternative Fig. 1 layout):
(1) binarize at tau_UMI = 2; (2) binary MI with the four-gene worked example (1100 vs 1100 = 1 bit, 1100 vs 1010 =
0 bits; computed and asserted in panel_c); (3) permutation-filtered graph; (4) fixed BMI weights; (5) graph-Laplacian
penalty. Schematic; no data table. One panel: the steps keep their in-figure numbers 1-5, so no panel letter is drawn.
No input files. Output: <figures_dir>/ed_bmi_pipeline.{pdf,png}.
Run: python analysis/figures/ed_bmi_pipeline.py (or run.py).
"""
from __future__ import annotations

import fig1_principle_workflow as P
import style as S

H = 37.5


def main():
    fig = S.figure(H)
    fig.text(0.4 / S.WIDTH_MM, 1 - 1.4 / H, "BMI-scVI: a co-detection graph prior", va="top", fontsize=S.FS,
             fontweight="bold", color=S.INK)
    P.panel_c(fig, 5.0)              # 180 x 32 mm canvas; boxes end at 30.5 mm
    print(S.save(fig, "ed_bmi_pipeline"))


if __name__ == "__main__":
    main()
