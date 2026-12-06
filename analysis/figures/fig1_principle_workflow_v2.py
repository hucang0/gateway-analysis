"""Fig. 1: fate-decision geometries and the gateway workflow (output fig1_principle_workflow_v2).

(a, b) the original painting with the MET label: <figures_dir>/fig1ab_principle_MET.png (written by
       fig1ab_met_fix.py, run it first) embedded at its native 2816 x 1504 resolution (imshow interpolation 'none').
(c)    the two-stage gateway workflow, schematic (drawn here): input (counts and a representation), stage 1 interface
       test (border contact: >= 10% of each state among the 30 nearest neighbours, at least 3 each; bridge versus
       noise: >= 5 linked cells ordered from A to B are kept, coherence J < 0.5, specks of < 5 cells and doublet-like
       mixtures give no cells), localization (descriptive: localized neck or broad overlap), stage 2 program test
       (negative-binomial test against both flanks on held-out counts or cohorts, with the pseudo-boundary null) and
       the named program. The cartoon cells are drawn from fixed seeds; they are not data.
Drawn with matplotlib's default settings (not the rcParams of style.py) and text in DejaVu Sans. No data table. Output: <figures_dir>/fig1_principle_workflow_v2.{pdf,png}.
Run: python analysis/figures/fig1_principle_workflow_v2.py (or run.py).
The BMI-scVI pipeline is Extended Data Fig. 1 (ed_bmi_pipeline.py). fig1_principle_workflow.py and
fig1_overview.schematic_c draw alternative layouts; the suffix _v2 tells them apart (fig1_principle_workflow_v2 is the
paper's Fig. 1).
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

import style as S

ART = S.OUT / "fig1ab_principle_MET.png"
FONT = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42}
CANVAS_H = 46.5          # height (mm) of the schematic of panel c

# palette of panel c: states A / B in the violet and green of the painting, gateway cells blue
P_A = "#6250d6"          # state A (MET)
P_B = "#14803c"          # state B (iPSC)
P_GW = "#1d5fd6"         # gateway cells
P_VAL = "#d95f02"        # valley profile
P_REJ = "#dc2626"        # rejected
P_KEEP = "#15803d"       # kept
P_PANEL = "#f2f1ed"      # box fill
P_BORDER = "#d6d4cc"
P_INK = "#111827"
P_MUTED = "#4b5563"


def rbox(ax, x, y, w, h, fc, ec="none", lw=0.6, rad=2.2, z=1):
    """Rounded box with its lower-left corner at (x, y) in canvas mm."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))


def arrow(ax, x0, x1, y):
    """Horizontal arrow between two boxes."""
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8.5, lw=1.1, color="#374151",
                                 zorder=8))


def mini_cloud(ax, cx, cy, rx, ry, n, col, seed, s=11, alpha=0.80):
    """Cartoon cell cloud: n dots uniform in an ellipse around (cx, cy) with a light halo (fixed seed)."""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = np.sqrt(rng.uniform(0, 1, n))
    xs = cx + rx * rad * np.cos(ang)
    ys = cy + ry * rad * np.sin(ang)
    ax.add_patch(Circle((cx, cy), radius=(rx + ry) * 0.56, facecolor=col, alpha=0.13, edgecolor="none", zorder=2))
    ax.scatter(xs, ys, s=s, color=col, alpha=alpha, edgecolors="white", linewidths=0.25, zorder=3)


def schematic_c(axc):
    """Panel c on a canvas in mm (x 0-180, y 0-CANVAS_H, y = 0 at the bottom): five boxes joined by arrows."""
    # input
    rbox(axc, 0.5, 1.0, 24.5, 44.5, P_PANEL, P_BORDER, lw=0.7, rad=2.4)
    axc.text(12.75, 41.8, "Input", fontsize=7.6, fontweight="bold", color=P_INK, ha="center", va="center")
    rbox(axc, 2.3, 17.8, 20.9, 20.8, "white", "#e2e0d8", lw=0.6, rad=1.8, z=2)
    mini_cloud(axc, 7.6, 29.8, 3.4, 4.9, 15, P_A, 11, s=10)
    mini_cloud(axc, 17.9, 29.8, 3.4, 4.9, 15, P_B, 12, s=10)
    axc.text(7.6, 20.6, "State A", fontsize=6.3, fontweight="bold", color=P_A, ha="center", va="center", zorder=5)
    axc.text(17.9, 20.6, "State B", fontsize=6.3, fontweight="bold", color=P_B, ha="center", va="center", zorder=5)
    axc.text(12.75, 9.8, "Counts + latent\n(PCA, scVI,\nor BMI-scVI)", fontsize=6.3, color=P_MUTED,
             ha="center", va="center", linespacing=1.22)
    arrow(axc, 25.3, 28.4, 23.25)

    # stage 1: interface test
    rbox(axc, 28.7, 1.0, 72.5, 44.5, P_PANEL, P_BORDER, lw=0.7, rad=2.4)
    axc.text(64.95, 41.8, "Stage 1 · Interface test", fontsize=7.8, fontweight="bold", color=P_INK, ha="center",
             va="center")
    # 1. border contact: a cell whose 30 nearest neighbours include both states
    rbox(axc, 30.7, 8.8, 33.3, 29.8, "white", "#e2e0d8", lw=0.6, rad=1.8, z=2)
    axc.text(47.35, 35.9, "1. Border contact", fontsize=6.8, fontweight="bold", color=P_INK, ha="center",
             va="center", zorder=5)
    mini_cloud(axc, 38.2, 25.2, 4.5, 5.2, 18, P_A, 21, s=10)
    mini_cloud(axc, 56.5, 25.2, 4.5, 5.2, 18, P_B, 22, s=10)
    bx_c = np.array([44.0, 46.0, 47.35, 49.1, 50.8])
    by_c = np.array([26.2, 23.6, 25.2, 26.8, 24.2])
    axc.scatter(bx_c, by_c, s=13, color=[P_A, P_A, P_A, P_B, P_B], edgecolors="white", linewidths=0.25, zorder=4)
    axc.add_patch(Circle((47.35, 25.2), radius=5.4, facecolor=P_GW, alpha=0.11, edgecolor=P_GW, linestyle="--",
                         linewidth=1.05, zorder=5))
    axc.scatter([47.35], [25.2], s=30, facecolor=P_A, edgecolor=P_GW, linewidths=1.35, zorder=6)
    axc.text(47.35, 13.4, "30-NN: ≥10% A & ≥10% B\n(≥3 each; label open)", fontsize=6.1,
             fontweight="bold", color=P_GW, ha="center", va="center", linespacing=1.20, zorder=6)
    # 2. bridge versus noise: an ordered, linked bridge is kept; specks and mixtures are rejected
    rbox(axc, 65.8, 8.8, 33.4, 29.8, "white", "#e2e0d8", lw=0.6, rad=1.8, z=2)
    axc.text(82.5, 35.9, "2. Bridge vs. noise", fontsize=6.8, fontweight="bold", color=P_INK, ha="center",
             va="center", zorder=5)
    mini_cloud(axc, 70.6, 28.4, 2.5, 3.1, 10, P_A, 31, s=7)
    mini_cloud(axc, 85.4, 28.4, 2.5, 3.1, 10, P_B, 32, s=7)
    gx = np.array([74.6, 76.4, 78.0, 79.8, 81.4])
    gy = np.array([29.1, 27.3, 29.3, 27.5, 28.9])
    for i in range(len(gx) - 1):
        axc.plot([gx[i], gx[i + 1]], [gy[i], gy[i + 1]], color=P_GW, lw=0.85, alpha=0.65, zorder=4)
    axc.scatter(gx, gy, s=20, facecolor=[P_A, P_A, P_A, P_B, P_B], edgecolor=P_GW, linewidths=1.05, zorder=5)
    axc.text(93.6, 28.5, "KEPT", fontsize=6.0, fontweight="bold", color="white", ha="center", va="center", zorder=7,
             bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.2", facecolor=P_KEEP, edgecolor="none"))
    axc.text(82.5, 22.3, "≥5 linked, ordered A → B", fontsize=6.0, color=P_KEEP, fontweight="bold", ha="center",
             va="center", zorder=6)
    axc.plot([67.8, 97.2], [19.8, 19.8], color="#e5e7eb", lw=0.65, zorder=3)
    sx_r = np.array([70.5, 72.7, 78.2, 80.1, 82.0, 83.9])
    sy_r = np.array([16.0, 15.1, 16.5, 14.5, 16.3, 14.7])
    axc.plot([70.5, 72.7], [16.0, 15.1], color=P_REJ, lw=0.8, ls="--", zorder=4)
    axc.scatter(sx_r, sy_r, s=16, facecolor=[P_A, P_B, P_B, P_A, P_B, P_A], edgecolor=P_REJ, linewidths=0.9, zorder=5)
    axc.text(93.6, 15.6, "0 cells", fontsize=6.0, fontweight="bold", color="white", ha="center", va="center", zorder=7,
             bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.2", facecolor=P_REJ, edgecolor="none"))
    axc.text(82.5, 11.2, "J < 0.5, <5 speck, doublets", fontsize=5.95, color=P_REJ, fontweight="bold", ha="center",
             va="center", zorder=6)
    axc.text(64.95, 4.7, "Geometry sets size · >20% 3rd state kept & flagged", fontsize=6.3, color=P_MUTED,
             ha="center", va="center")
    arrow(axc, 101.5, 104.5, 23.25)

    # localization (descriptive)
    rbox(axc, 104.8, 1.0, 25.7, 44.5, P_PANEL, P_BORDER, lw=0.7, rad=2.4)
    axc.text(117.65, 41.8, "Localization", fontsize=7.6, fontweight="bold", color=P_INK, ha="center", va="center")
    rbox(axc, 106.6, 23.8, 22.1, 14.8, "white", "#e2e0d8", lw=0.6, rad=1.6, z=2)
    mini_cloud(axc, 112.0, 32.8, 2.9, 3.3, 12, P_A, 41, s=7)
    mini_cloud(axc, 123.3, 32.8, 2.9, 3.3, 12, P_B, 42, s=7)
    axc.scatter([117.0, 118.3], [33.0, 32.5], s=14, color=P_GW, edgecolors="white", linewidths=0.25, zorder=5)
    axc.text(117.65, 26.2, "Localized neck", fontsize=6.2, fontweight="bold", color=P_GW, ha="center", va="center",
             zorder=6)
    rbox(axc, 106.6, 8.8, 22.1, 13.8, "white", "#e2e0d8", lw=0.6, rad=1.6, z=2)
    mini_cloud(axc, 113.7, 17.2, 3.2, 3.3, 12, P_A, 43, s=7)
    mini_cloud(axc, 121.6, 17.2, 3.2, 3.3, 12, P_B, 44, s=7)
    r_w = np.random.default_rng(45)
    axc.scatter(r_w.uniform(115.9, 119.4, 11), r_w.uniform(14.7, 19.7, 11), s=11, color=P_GW, edgecolors="white",
                linewidths=0.2, zorder=5)
    axc.text(117.65, 11.2, "Broad overlap", fontsize=6.2, fontweight="bold", color="#0f766e", ha="center",
             va="center", zorder=6)
    axc.text(117.65, 4.7, "Descriptive: both →", fontsize=6.1, color=P_MUTED, ha="center", va="center")
    arrow(axc, 130.8, 133.8, 23.25)

    # stage 2: program test (bell and valley profiles across A, gateway, B)
    rbox(axc, 134.1, 1.0, 34.4, 44.5, P_PANEL, P_BORDER, lw=0.7, rad=2.4)
    axc.text(151.3, 41.8, "Stage 2 · Program test", fontsize=7.6, fontweight="bold", color=P_INK, ha="center",
             va="center")
    rbox(axc, 136.0, 14.8, 30.6, 23.8, "white", "#e2e0d8", lw=0.6, rad=1.8, z=2)
    axc.text(151.3, 36.2, "Held-out counts / cohorts", fontsize=5.95, fontweight="bold", color=P_INK, ha="center",
             va="center", zorder=5)
    xs_p = np.linspace(139.0, 163.6, 60)
    t_p = (xs_p - 151.3) / 4.8
    y_bell = 26.2 + 5.3 * np.exp(-0.5 * t_p ** 2)
    y_val = 24.4 - 5.2 * np.exp(-0.5 * t_p ** 2)
    axc.plot([138.6, 164.0], [18.2, 18.2], color="#cbd5e1", lw=0.7, zorder=3)
    axc.plot(xs_p, y_bell, color=P_GW, lw=1.65, zorder=5)
    axc.plot(xs_p, y_val, color=P_VAL, lw=1.45, ls="--", zorder=5)
    axc.text(151.3, 33.2, "Bell (peak)", fontsize=6.05, fontweight="bold", color=P_GW, ha="center", va="center",
             zorder=6)
    axc.text(151.3, 23.0, "Valley (dip)", fontsize=5.85, fontweight="bold", color=P_VAL, ha="center", va="center",
             zorder=7, bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.92))
    axc.text(140.5, 16.5, "A", fontsize=6.2, fontweight="bold", color=P_A, ha="center", va="center", zorder=6)
    axc.text(151.3, 16.5, "GW", fontsize=6.2, fontweight="bold", color=P_GW, ha="center", va="center", zorder=6)
    axc.text(162.1, 16.5, "B", fontsize=6.2, fontweight="bold", color=P_B, ha="center", va="center", zorder=6)
    rbox(axc, 136.0, 2.8, 30.6, 10.6, "white", "#e2e0d8", lw=0.6, rad=1.6, z=2)
    axc.text(151.3, 8.1, "NB test vs. both flanks\n& pseudo-boundary null", fontsize=6.1, color=P_MUTED,
             ha="center", va="center", linespacing=1.22, zorder=5)
    arrow(axc, 168.8, 171.7, 23.25)

    # output
    rbox(axc, 172.0, 9.5, 7.6, 27.5, "#374151", "none", rad=2.0, z=4)
    axc.text(175.8, 23.25, "Named\nprogram", fontsize=6.8, fontweight="bold", color="white",
             ha="center", va="center", rotation=90, linespacing=1.08, zorder=6)


def main():
    """Draw the painting (a, b) at full width and the workflow schematic (c) below it."""
    matplotlib.rcdefaults()          # style.py is used for its paths and sizes only
    plt.rcParams.update(FONT)
    img = np.asarray(Image.open(ART))
    h_art = S.WIDTH_MM * img.shape[0] / img.shape[1]   # 96.14 mm
    y_c = 4.5 + h_art + 2.0                            # letter c
    y_s = y_c + 4.8                                    # top of the schematic canvas
    H = round(y_s + CANVAS_H + 1.2, 1)
    fig = plt.figure(figsize=(S.WIDTH_MM * S.MM, H * S.MM), dpi=300)
    fig.patch.set_facecolor("white")

    def ax_mm(x, y, w, h):
        return fig.add_axes([x / S.WIDTH_MM, 1.0 - (y + h) / H, w / S.WIDTH_MM, h / H])

    def tfig(x, y, s, **kw):
        fig.text(x / S.WIDTH_MM, 1.0 - y / H, s, va="top", ha="left", **kw)

    # (a, b) original painting, native resolution, aspect kept, full width
    ax_ab = ax_mm(0, 4.5, S.WIDTH_MM, h_art)
    ax_ab.imshow(img, interpolation="none", extent=(0, img.shape[1], img.shape[0], 0))
    ax_ab.set_xlim(0, img.shape[1])
    ax_ab.set_ylim(img.shape[0], 0)
    ax_ab.axis("off")
    tfig(0.0, 1.0, "a", fontsize=9.0, fontweight="bold", color="#0b0b0b")
    tfig(90.6, 1.0, "b", fontsize=9.0, fontweight="bold", color="#0b0b0b")
    tfig(0.0, y_c, "c", fontsize=9.0, fontweight="bold", color="#0b0b0b")
    tfig(5.5, y_c + 0.4, "Two-stage gateway workflow", fontsize=8.4, fontweight="bold", color="#0b0b0b")

    # (c) workflow schematic
    axc = ax_mm(0, y_s, S.WIDTH_MM, CANVAS_H)
    axc.set_xlim(0, 180)
    axc.set_ylim(0, CANVAS_H)
    axc.axis("off")
    schematic_c(axc)

    S.OUT.mkdir(parents=True, exist_ok=True)
    out = S.OUT / "fig1_principle_workflow_v2.pdf"
    fig.savefig(out, bbox_inches=None, pad_inches=0.0)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print("art height mm", round(h_art, 2), "page", H)
    print(out, out.with_suffix(".png"))


if __name__ == "__main__":
    main()
