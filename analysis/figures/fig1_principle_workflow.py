"""Alternative layout of Fig. 1 (output fig1_principle_workflow, not a figure of the paper): fate-decision geometries,
the BMI-scVI representation and the gateway workflow. In the paper, (a, b) are Fig. 1a, b and (d) corresponds to
Fig. 1c, which fig1_principle_workflow_v2.py draws as a separate schematic; panel_c below draws Extended Data Fig. 1
(ed_bmi_pipeline.py).
Input: <figures_dir>/fig1ab_principle_MET.png (fig1ab_met_fix.py). Output: <figures_dir>/fig1_principle_workflow.{pdf,png}.
Run: python analysis/figures/fig1_principle_workflow.py (run.py runs it).

(a, b) the ORIGINAL hand-drawn painting fig_principle.png with "EMT" -> "MET" corrected by glyph-tile
       swapping (fig1ab_met_fix.py -> fig1ab_principle_MET.png in the figures folder; run it first), embedded
       unresampled (imshow interpolation 'none': the PDF carries the 2816 x 1504 raster at its native resolution).
(c)    BMI-scVI pipeline, condensed from the pipeline schematic of fig2_bmi_pipeline.py (schematic; the only
       quantitative content is the four-gene worked example, computed and asserted: 1100 vs 1100 = 1 bit,
       1100 vs 1010 = 0 bits).
(d)    the two-stage gateway workflow (schematic_c from fig1_overview.py).
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

import fig1_overview as F1
import style as S
from fig2_bmi_pipeline import block_matrix, mi_bits

ART = S.OUT / "fig1ab_principle_MET.png"
H = 180.1


def tfig(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / H, s, va="top", **kw)


def box(ax, x, y, w, h, fc=S.NEUTRAL, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec="none", zorder=z))


def harrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>,head_length=2.0,head_width=1.1", mutation_scale=1,
                                 color=S.INK2, lw=0.8, shrinkA=0, shrinkB=0, zorder=3))


def grid(ax, x, y, vals, c, on_fn=None, numbers=False):
    """Matrix of square cells of size c (mm) at (x, y); cells where on_fn(value) is true are filled in ink,
    numbers=True writes each value in its cell."""
    for r in range(vals.shape[0]):
        for k in range(vals.shape[1]):
            v = vals[r, k]
            on = on_fn(v) if on_fn else False
            ax.add_patch(Rectangle((x + k * c, y + r * c), c, c, fc=S.INK if on else S.SURF, ec=S.GRID, lw=0.35,
                                   zorder=2))
            if numbers:
                ax.text(x + (k + 0.5) * c, y + (r + 0.5) * c, str(v), ha="center", va="center", fontsize=S.FS_SMALL,
                        color=S.INK, zorder=3)


def heat(ax, x, y, w, m, cmap, mask=None):
    """Square heat map of matrix m (values in [0, 1]) of width w (mm); entries where mask is False are left blank."""
    n = m.shape[0]
    c = w / n
    for i in range(n):
        for j in range(n):
            if mask is not None and not mask[i, j]:
                continue
            ax.add_patch(Rectangle((x + j * c, y + i * c), c, c, fc=cmap(m[i, j]), ec="none", zorder=2))
    ax.add_patch(Rectangle((x, y), w, w, fc="none", ec=S.BASE, lw=0.5, zorder=3))


def panel_c(fig, y0):
    """Five-step BMI-scVI pipeline in one row (180 x 32 mm canvas, units = mm). One short line per box (the
    caption carries the details); graph edges and springs in ink, because orange is PCA's identity colour."""
    ax = S.ax_mm(fig, 0, y0, 180, 32)
    ax.set_xlim(0, 180)
    ax.set_ylim(32, 0)
    ax.axis("off")
    bw, gap, top, bh = 32.6, 3.75, 1.0, 29.5
    xs = [0.5 + k * (bw + gap) for k in range(5)]
    titles = ["1  Binarize", "2  Binary MI", "3  Permutation filter", "4  Fixed BMI weights", "5  BMI-scVI"]
    for k, x in enumerate(xs):
        box(ax, x, top, bw, bh)
        ax.text(x + 1.6, top + 3.2, titles[k], fontsize=S.FS, fontweight="bold", color=S.INK, va="center")
        if k < 4:
            harrow(ax, x + bw + 0.3, x + bw + gap - 0.3, top + bh / 2)
    # 1 binarize at tau_UMI = 2
    x = xs[0]
    counts = np.array([[4, 0, 1, 3], [0, 2, 0, 5], [3, 1, 0, 0], [1, 0, 6, 2]])
    grid(ax, x + 2.0, top + 9.0, counts, 3.0, numbers=True)
    ax.add_patch(FancyArrowPatch((x + 14.6, top + 15.0), (x + 18.2, top + 15.0), arrowstyle="-|>,head_length=1.6,"
                                 "head_width=0.9", mutation_scale=1, color=S.INK2, lw=0.6, zorder=3))
    grid(ax, x + 19.0, top + 9.0, counts, 3.0, on_fn=lambda v: v >= 2)
    ax.text(x + 1.6, top + 26.0, "ON if ≥ 2 UMIs", fontsize=S.FS_SMALL, color=S.INK, va="center")
    # 2 binary MI, four-gene worked example
    x = xs[1]
    a, b, c = (1, 1, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0)
    assert abs(mi_bits(a, b) - 1) < 1e-12 and abs(mi_bits(a, c)) < 1e-12
    cs = 2.8
    for r, (lab, bits) in enumerate((("a", a), ("b", b), ("c", c))):
        yy = top + 8.0 + r * 3.6
        ax.text(x + 6.6, yy + cs / 2, f"cell {lab}", ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK)
        for kb, bit in enumerate(bits):
            ax.add_patch(Rectangle((x + 7.4 + kb * cs, yy), cs, cs, fc=S.INK if bit else S.SURF, ec=S.BASE, lw=0.35,
                                   zorder=2))
            ax.text(x + 7.4 + (kb + 0.5) * cs, yy + cs / 2, str(bit), ha="center", va="center", fontsize=S.FS_SMALL,
                    color=S.SURF if bit else S.INK, zorder=3)
    ax.text(x + 20.2, top + 9.4, "MI(a, b)", fontsize=S.FS_SMALL, color=S.INK, va="center")
    ax.text(x + 20.2, top + 12.2, "= 1 bit", fontsize=S.FS_SMALL, color=S.INK, va="center", fontweight="bold")
    ax.text(x + 20.2, top + 16.4, "MI(a, c)", fontsize=S.FS_SMALL, color=S.INK, va="center")
    ax.text(x + 20.2, top + 19.2, "= 0 bits", fontsize=S.FS_SMALL, color=S.INK, va="center", fontweight="bold")
    ax.text(x + 1.6, top + 26.0, "joint ON/OFF states", fontsize=S.FS_SMALL, color=S.INK, va="center")
    # 3 permutation-filtered graph (illustrative: entries below the 70th percentile of the matrix stand for the
    #   entries below the permutation null and are dropped)
    x = xs[2]
    m, _ = block_matrix()
    cm = S.seq_cmap("blue")
    heat(ax, x + 2.0, top + 8.0, 12.5, m, cm)
    ax.add_patch(FancyArrowPatch((x + 15.2, top + 14.2), (x + 18.0, top + 14.2), arrowstyle="-|>,head_length=1.6,"
                                 "head_width=0.9", mutation_scale=1, color=S.INK2, lw=0.6, zorder=3))
    q = np.quantile(m, 0.70)
    heat(ax, x + 18.6, top + 8.0, 12.5, np.where(m >= q, m, 0), cm, mask=m >= q)
    ax.text(x + 1.6, top + 26.0, "MI below null set to 0", fontsize=S.FS_SMALL, color=S.INK, va="center")
    # 4 fixed BMI weights (neighbourhood of one cell; illustrative weights, rows sum to 1)
    x = xs[3]
    wts = np.array([0.36, 0.22, 0.18, 0.14, 0.10, 0.0, 0.0])
    cx, cy, r = x + 16.5, top + 15.0, 7.0
    for kb, wv in enumerate(wts):
        ang = np.pi / 2 + 2 * np.pi * kb / len(wts)
        px, py = cx + r * np.cos(ang), cy - r * np.sin(ang)
        if wv > 0:
            ax.plot([cx, px], [cy, py], color=S.INK2, lw=0.6 + 6.0 * wv, solid_capstyle="round", zorder=2)
            ax.add_patch(Circle((px, py), 1.2, fc=S.SURF, ec=S.INK2, lw=0.6, zorder=3))
        else:
            ax.add_patch(Circle((px, py), 1.2, fc=S.SURF, ec=S.BASE, lw=0.6, zorder=3))
    ax.add_patch(Circle((cx, cy), 1.6, fc=S.INK2, ec=S.SURF, lw=0.6, zorder=4))
    ax.text(x + 1.6, top + 26.0, "32 neighbors per cell", fontsize=S.FS_SMALL, color=S.INK, va="center")
    # 5 BMI-scVI: graph-Laplacian penalty (local springs)
    x = xs[4]

    def flower(n, ccx, ccy, rad):
        kk = np.arange(n) + 0.5
        rr = rad * np.sqrt(kk / n)
        th = kk * np.pi * (3 - np.sqrt(5))
        return np.c_[ccx + rr * np.cos(th), ccy + rr * np.sin(th)]
    maj = flower(26, x + 10.5, top + 14.5, 6.5)
    rare = flower(7, x + 25.0, top + 14.5, 2.6)
    for P, thr in ((rare, 2.6), (maj, 2.2)):
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if np.hypot(*(P[i] - P[j])) < thr:
                    t = np.linspace(0, 1, 16)
                    (x1, y1), (x2, y2) = P[i], P[j]
                    nx, ny = -(y2 - y1), (x2 - x1)
                    nn = np.hypot(nx, ny) + 1e-9
                    amp = 0.22 * np.sin(t * 2 * np.pi * 3)
                    ax.plot(x1 + (x2 - x1) * t + amp * nx / nn, y1 + (y2 - y1) * t + amp * ny / nn, color=S.INK2,
                            lw=0.45, zorder=2)
    ax.scatter(maj[:, 0], maj[:, 1], s=4, color=S.OTHER, edgecolor=S.SURF, linewidth=0.3, zorder=3)
    ax.scatter(rare[:, 0], rare[:, 1], s=5, color=S.BLUE, edgecolor=S.SURF, linewidth=0.3, zorder=4)
    ax.text(x + 1.6, top + 26.0, "Laplacian penalty (springs)", fontsize=S.FS_SMALL, color=S.INK, va="center")


def main():
    """Draw the painting (a, b), the BMI-scVI pipeline (c) and the workflow schematic (d)."""
    fig = S.figure(H)
    # (a, b) original painting, native resolution, aspect kept, full width
    img = np.asarray(Image.open(ART))
    h_art = S.WIDTH_MM * img.shape[0] / img.shape[1]
    ax = S.ax_mm(fig, 0, 4.5, S.WIDTH_MM, h_art)
    ax.imshow(img, interpolation="none", extent=(0, img.shape[1], img.shape[0], 0))
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.axis("off")
    S.letter(fig, 0, 1.0, "a")
    S.letter(fig, 90.6, 1.0, "b")
    y = 4.5 + h_art + 2.0
    S.letter(fig, 0, y, "c")
    tfig(fig, 6, y + 0.6, "BMI-scVI: a co-detection graph prior", fontweight="bold")
    panel_c(fig, y + 5.0)
    y2 = y + 5.0 + 32.0 + 1.5
    S.letter(fig, 0, y2, "d")
    tfig(fig, 6, y2 + 0.6, "Two-stage gateway workflow", fontweight="bold")
    # states A/B in (d) take the colours of the painting (A violet, B green; a pair that stays distinct under
    # colour-vision deficiency) instead of the default orange/aqua flank colours
    F1.A_COL, F1.B_COL = "#6250d6", "#008300"
    F1.schematic_c(fig, y2 + 4.5)
    print("art height mm", round(h_art, 2), "bottom of (d) mm", round(y2 + 4.5 + 34, 1), "page", H)
    print(S.save(fig, "fig1_principle_workflow"))


if __name__ == "__main__":
    main()
