"""Fig. 1: fate-decision geometries and the gateway workflow (output fig1_principle_workflow_v2).

(a, b) the original painting, untouched: fig1ab_principle_MET.png (figures folder; written by fig1ab_met_fix.py, run
       it first) embedded at its native 2816 x 1504 resolution (imshow interpolation 'none'), exactly as in
       fig1_principle_workflow.py.
(c)    the two-stage gateway workflow (fig1_overview.schematic_c). The input box names the representation generically
       ("counts and a representation (e.g. PCA, scVI or BMI-scVI)"; the earlier layout said "counts and BMI-scVI").
The BMI-scVI pipeline is Extended Data Fig. 1 (ed_bmi_pipeline.py). fig1_principle_workflow.py is the earlier layout
with the pipeline as panel c.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

import fig1_overview as F1
import style as S

ART = S.OUT / "fig1ab_principle_MET.png"
INPUT_TEXT = "counts and a\nrepresentation\n(e.g. PCA, scVI\nor BMI-scVI)"
INPUT_ROWS = (11.8, 16.0, 24.2)   # y (mm) of state A, state B and the text block inside the input box
INPUT_LINESPACING = 1.15          # four lines with parentheses need more than the 1.0 of the two-line original


def main():
    img = np.asarray(Image.open(ART))
    h_art = S.WIDTH_MM * img.shape[0] / img.shape[1]
    y_c = 4.5 + h_art + 2.0          # letter c (same gap below the art as before)
    y_s = y_c + 4.5                  # schematic canvas (34 mm; boxes end at 33 mm)
    H = round(y_s + 34.5, 1)
    fig = S.figure(H)

    def tfig(x, y, s, **kw):
        kw.setdefault("fontsize", S.FS)
        kw.setdefault("color", S.INK)
        fig.text(x / S.WIDTH_MM, 1 - y / H, s, va="top", **kw)

    # (a, b) original painting, native resolution, aspect kept, full width
    ax = S.ax_mm(fig, 0, 4.5, S.WIDTH_MM, h_art)
    ax.imshow(img, interpolation="none", extent=(0, img.shape[1], img.shape[0], 0))
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.axis("off")
    S.letter(fig, 0, 1.0, "a")
    S.letter(fig, 90.6, 1.0, "b")
    # (c) workflow; states A/B echo the painting (violet/green, validated pair) as in fig1_principle_workflow.py
    S.letter(fig, 0, y_c, "c")
    tfig(6, y_c + 0.6, "Two-stage gateway workflow", fontweight="bold")
    F1.A_COL, F1.B_COL = "#6250d6", "#008300"
    F1.schematic_c(fig, y_s, input_text=INPUT_TEXT, input_rows=INPUT_ROWS,
                   input_linespacing=INPUT_LINESPACING)
    print("art height mm", round(h_art, 2), "bottom of (c) mm", round(y_s + 34, 1), "page", H)
    print(S.save(fig, "fig1_principle_workflow_v2"))


if __name__ == "__main__":
    main()
