"""Panel library for Extended Data Fig. 1 (block_matrix, mi_bits; imported by fig1_principle_workflow.py, whose
panel_c draws that figure for ed_bmi_pipeline.py). Run as a script, it draws the full BMI computational pipeline
schematic (vector redraw; output <figures_dir>/fig2_bmi_pipeline.{pdf,png}, not a figure of the paper; run.py does not
run it). The file name keeps the figure number it was written under.

No editable source of the original raster (artwork fig1_bmi_pipeline3.png) exists, so the whole figure is redrawn.
All matrices and points are illustrative (deterministic, no data); the only quantitative content is the four-gene
worked example in (b), which is exact:
  1100 vs 1100: p(1,1) = p(0,0) = 1/2  ->  MI = 2 * 1/2 * log2(0.5 / 0.25) = 1 bit
  1100 vs 1010: p(u,v) = 1/4 for all four states  ->  MI = 0 bits
Panel (e) uses "BMI weights"; (a) binarizes at tau_UMI = 2 (ON if count >= 2).
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import style as S

H = 104.0


def mi_bits(x, y):
    """Mutual information (bits) between two binary vectors, from their empirical joint ON/OFF frequencies."""
    x, y = np.asarray(x), np.asarray(y)
    out = 0.0
    for u in (0, 1):
        for v in (0, 1):
            p = np.mean((x == u) & (y == v))
            if p > 0:
                out += p * np.log2(p / (np.mean(x == u) * np.mean(y == v)))
    return out


def canvas(fig, x, y, w, h):
    ax = S.ax_mm(fig, x, y, w, h)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def arrow(ax, p0, p1, lw=0.8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=2.0,head_width=1.1", mutation_scale=1,
                                 color=S.INK2, lw=lw, shrinkA=0, shrinkB=0))


def title(fig, x, y, letter, text):
    S.letter(fig, x, y, letter)
    fig.text((x + 6) / S.WIDTH_MM, 1 - (y + 0.6) / H, text, fontsize=S.FS, fontweight="bold", color=S.INK, va="top")


def block_matrix(n=24, sizes=(10, 9, 5)):
    """Deterministic, symmetric block-structured similarity (illustration only)."""
    lab = np.repeat(np.arange(len(sizes)), sizes)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    same = lab[i] == lab[j]
    m = np.where(same, 0.55 + 0.35 * np.cos((i - j) * 0.35) ** 2, 0.10 + 0.08 * np.cos((i + 2 * j) * 0.9) ** 2)
    m = (m + m.T) / 2
    np.fill_diagonal(m, 1.0)
    return m, lab


def panel_a(fig):
    """(a) binarization of an illustrative count matrix at tau_UMI = 2."""
    title(fig, 0, 1.5, "a", "Binarization (τ = 2 UMIs)")
    ax = canvas(fig, 2, 9, 58, 42)
    counts = np.array([[4, 0, 1, 3, 0, 2, 0, 1],
                       [0, 2, 0, 5, 1, 0, 3, 0],
                       [3, 1, 0, 0, 2, 4, 0, 0],
                       [1, 0, 6, 2, 0, 0, 1, 2],
                       [0, 3, 2, 0, 0, 1, 2, 4],
                       [2, 0, 0, 1, 3, 0, 0, 2]])
    on = counts >= 2
    c = 2.6
    x0, y0 = 4.5, 6.0
    ax.text(x0 + 4 * c, y0 - 2.2, "counts (genes)", ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(x0 - 1.4, y0 + 3 * c, "cells", ha="right", va="center", rotation=90, fontsize=S.FS_SMALL, color=S.INK2)
    for r in range(6):
        for k in range(8):
            ax.add_patch(Rectangle((x0 + k * c, y0 + r * c), c, c, fc=S.SURF, ec=S.GRID, lw=0.4))
            ax.text(x0 + (k + 0.5) * c, y0 + (r + 0.5) * c, str(counts[r, k]), ha="center", va="center",
                    fontsize=S.FS_SMALL, color=S.INK)
    arrow(ax, (x0 + 8 * c + 1.5, y0 + 3 * c), (x0 + 8 * c + 7.5, y0 + 3 * c))
    ax.text(x0 + 8 * c + 4.5, y0 + 3 * c - 1.4, "≥ 2", ha="center", va="bottom", fontsize=S.FS_SMALL,
            color=S.INK2)
    x1 = x0 + 8 * c + 9.0
    ax.text(x1 + 4 * c, y0 - 2.2, "binary (ON / OFF)", ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
    for r in range(6):
        for k in range(8):
            ax.add_patch(Rectangle((x1 + k * c, y0 + r * c), c, c, fc=S.INK if on[r, k] else S.SURF, ec=S.GRID,
                                   lw=0.4))
    ly = y0 + 6 * c + 4.0
    ax.add_patch(Rectangle((x1, ly - 1.0), 2.0, 2.0, fc=S.INK, ec=S.GRID, lw=0.4))
    ax.text(x1 + 2.8, ly, "ON (≥ 2 UMIs)", va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.add_patch(Rectangle((x1, ly + 2.8 - 1.0), 2.0, 2.0, fc=S.SURF, ec=S.BASE, lw=0.4))
    ax.text(x1 + 2.8, ly + 2.8, "OFF", va="center", fontsize=S.FS_SMALL, color=S.INK)


def gene_row(ax, x, y, bits, label, c=3.2):
    ax.text(x - 1.2, y + c / 2, label, ha="right", va="center", fontsize=S.FS, color=S.INK)
    for k, b in enumerate(bits):
        ax.add_patch(Rectangle((x + k * c, y), c, c, fc=S.INK if b else S.SURF, ec=S.BASE, lw=0.4))
        ax.text(x + (k + 0.5) * c, y + c / 2, str(b), ha="center", va="center", fontsize=S.FS_SMALL,
                color=S.SURF if b else S.INK)


def joint_table(ax, x, y, tab, rowlab, collab, c=3.6):
    """2 x 2 table of joint ON/OFF counts (rows: rowlab 1/0, columns: collab 1/0) with cell size c (mm)."""
    ax.text(x + c, y - 3.0, collab, ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(x - 2.6, y + c, rowlab, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK2, rotation=90)
    for i, ru in enumerate((1, 0)):
        for j, cv in enumerate((1, 0)):
            ax.add_patch(Rectangle((x + j * c, y + i * c), c, c, fc=S.NEUTRAL if tab[i][j] else S.SURF, ec=S.BASE,
                                   lw=0.4))
            ax.text(x + (j + 0.5) * c, y + (i + 0.5) * c, str(tab[i][j]), ha="center", va="center",
                    fontsize=S.FS_SMALL, color=S.INK)
    for j, t in enumerate(("1", "0")):
        ax.text(x + (j + 0.5) * c, y - 0.2, t, ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
    for i, t in enumerate(("1", "0")):
        ax.text(x - 0.3, y + (i + 0.5) * c, t, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK2)


def panel_b(fig):
    """(b) four-gene worked example of binary MI (1 bit and 0 bits, asserted with mi_bits)."""
    title(fig, 62, 1.5, "b", "Binary MI: four-gene worked example")
    ax = canvas(fig, 62, 9, 62, 44)
    a, b, c = (1, 1, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0)
    assert abs(mi_bits(a, b) - 1.0) < 1e-12 and abs(mi_bits(a, c)) < 1e-12
    x = 9.0
    for k in range(4):
        ax.text(x + (k + 0.5) * 3.2, 2.4, f"g{k + 1}", ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
    gene_row(ax, x, 3.0, a, "cell a")
    gene_row(ax, x, 7.2, b, "cell b")
    gene_row(ax, x, 11.4, c, "cell c")
    ax.text(1.0, 20.5, "MI(x, y) = Σ p(u, v) · log2 [ p(u, v) / (p(u) p(v)) ]", fontsize=S.FS_SMALL,
            color=S.INK, va="center")
    ax.text(1.0, 23.4, "over the joint ON/OFF states (u, v) of the genes", fontsize=S.FS_SMALL, color=S.INK2,
            va="center")
    tab_ab = [[2, 0], [0, 2]]
    tab_ac = [[1, 1], [1, 1]]
    joint_table(ax, 5.5, 31.0, tab_ab, "cell a", "cell b")
    ax.text(14.0, 31.8, "1100 vs 1100", fontsize=S.FS_SMALL, color=S.INK, va="center")
    ax.text(14.0, 34.6, "p(1,1) = p(0,0) = ½", fontsize=S.FS_SMALL, color=S.INK2, va="center")
    ax.text(14.0, 37.4, f"MI = {mi_bits(a, b):.0f} bit", fontsize=S.FS, color=S.INK, va="center", fontweight="bold")
    joint_table(ax, 37.5, 31.0, tab_ac, "cell a", "cell c")
    ax.text(46.0, 31.8, "1100 vs 1010", fontsize=S.FS_SMALL, color=S.INK, va="center")
    ax.text(46.0, 34.6, "each state ¼", fontsize=S.FS_SMALL, color=S.INK2, va="center")
    ax.text(46.0, 37.4, f"MI = {abs(mi_bits(a, c)):.0f} bits", fontsize=S.FS, color=S.INK, va="center",
            fontweight="bold")
    ax.text(30.0, 6.5, "a and b share their ON/OFF pattern;\nc is independent of a", fontsize=S.FS_SMALL,
            color=S.INK2, va="center", linespacing=1.1)


def heat(ax, x, y, w, m, cmap, mask=None):
    """Square heat map of matrix m (values in [0, 1]) of width w (mm); entries where mask is False are left blank."""
    n = m.shape[0]
    c = w / n
    for i in range(n):
        for j in range(n):
            if mask is not None and not mask[i, j]:
                continue
            ax.add_patch(Rectangle((x + j * c, y + i * c), c, c, fc=cmap(m[i, j]), ec="none"))
    ax.add_patch(Rectangle((x, y), w, w, fc="none", ec=S.BASE, lw=0.5))


def panel_c(fig):
    """(c) illustrative N x N MI matrix (block_matrix) with a colour key."""
    title(fig, 126, 1.5, "c", "N × N MI matrix")
    ax = canvas(fig, 126, 9, 54, 44)
    m, lab = block_matrix()
    cm = S.seq_cmap("blue")
    heat(ax, 9.0, 3.0, 34.0, m, cm)
    ax.text(26.0, 39.0, "cells 1 … N", ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(6.5, 20.0, "cells 1 … N", ha="center", va="center", rotation=90, fontsize=S.FS_SMALL, color=S.INK2)
    for k in range(6):
        ax.add_patch(Rectangle((46.0, 3.0 + k * 3.0), 2.4, 3.0, fc=cm(1 - k / 5), ec="none"))
    ax.text(49.2, 3.6, "high", va="center", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(49.2, 20.4, "low", va="center", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(47.2, 23.6, "MI", ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK2)


def panel_d(fig):
    """(d) column-permuted null and the filtered graph (illustrative: entries below the 70th percentile dropped)."""
    title(fig, 0, 58.0, "d", "Null model and filtered MI graph")
    ax = canvas(fig, 2, 65, 72, 38)
    m, lab = block_matrix()
    cm = S.seq_cmap("blue")
    heat(ax, 2.0, 6.0, 20.0, m, cm)
    ax.text(12.0, 3.6, "MI", ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK)
    arrow(ax, (23.5, 16.0), (27.0, 16.0))
    # null distribution of column-permuted MI (schematic density)
    xs = np.linspace(0, 1, 120)
    dens = xs ** 2.2 * np.exp(-xs * 9.0)
    dens = dens / dens.max()
    bx, by, bw, bh = 28.0, 6.0, 20.0, 20.0
    ax.add_patch(Rectangle((bx, by), bw, bh, fc=S.SURF, ec=S.BASE, lw=0.5))
    ax.fill_between(bx + 1 + xs * (bw - 2), by + bh - 2, by + bh - 2 - dens * (bh - 6), color=S.OTHER, lw=0)
    thr = 0.42
    ax.plot([bx + 1 + thr * (bw - 2)] * 2, [by + 3, by + bh - 1.5], color=S.INK, lw=0.8)
    ax.text(bx + bw / 2, 3.6, "column-permuted null", ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.text(bx + 1 + thr * (bw - 2) + 0.8, by + 4.0, "threshold", ha="left", va="center", fontsize=S.FS_SMALL,
            color=S.INK)
    ax.text(bx + bw / 2, by + bh + 2.4, "null MI", ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK2)
    arrow(ax, (49.5, 16.0), (53.0, 16.0))
    q = np.quantile(m, 0.70)
    heat(ax, 54.0, 6.0, 20.0, np.where(m >= q, m, 0), cm, mask=m >= q)
    ax.text(64.0, 3.6, "filtered (sparse) graph", ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.text(2.0, 33.0, "Entries below the null threshold are set to zero.", fontsize=S.FS_SMALL, color=S.INK2)


def panel_e(fig):
    """(e) row-normalized BMI weights of an illustrative 8-cell graph and the weighted neighbourhood of cell a."""
    title(fig, 78, 58.0, "e", "BMI weights")
    ax = canvas(fig, 78, 65, 52, 38)
    # row-normalized weights for 8 cells; masked (disconnected) pairs are exactly zero
    raw = np.array([[0, 5, 3, 0, 2, 0, 0, 1],
                    [5, 0, 4, 1, 0, 0, 0, 0],
                    [3, 4, 0, 2, 0, 0, 1, 0],
                    [0, 1, 2, 0, 0, 3, 0, 0],
                    [2, 0, 0, 0, 0, 4, 2, 0],
                    [0, 0, 0, 3, 4, 0, 3, 2],
                    [0, 0, 1, 0, 2, 3, 0, 4],
                    [1, 0, 0, 0, 0, 2, 4, 0]], float)
    w = raw / raw.sum(1, keepdims=True)
    cm = S.seq_cmap("orange")
    n, c, x0, y0 = 8, 2.6, 2.0, 6.0
    for i in range(n):
        for j in range(n):
            fc = cm(0.15 + 0.85 * w[i, j] / w.max()) if w[i, j] > 0 else S.SURF
            ax.add_patch(Rectangle((x0 + j * c, y0 + i * c), c, c, fc=fc, ec=S.GRID, lw=0.3))
            if w[i, j] == 0:
                ax.text(x0 + (j + 0.5) * c, y0 + (i + 0.5) * c, "0", ha="center", va="center", fontsize=S.FS_SMALL,
                        color=S.MUTED)
    ax.text(x0 + n * c / 2, 3.6, "weights (rows sum to 1)", ha="center", va="center", fontsize=S.FS_SMALL,
            color=S.INK)
    ax.text(x0, y0 + n * c + 2.6, "masked softmax:", ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(x0, y0 + n * c + 5.2, "no edge → weight 0", ha="left", va="center", fontsize=S.FS_SMALL,
            color=S.INK2)
    arrow(ax, (24.0, 16.0), (27.5, 16.0))
    # neighbourhood of cell a (row 0)
    cx, cy, r = 39.5, 16.0, 9.0
    nb = [j for j in range(1, n)]
    for k, j in enumerate(nb):
        ang = np.pi / 2 + 2 * np.pi * k / len(nb)
        px, py = cx + r * np.cos(ang), cy - r * np.sin(ang)
        if w[0, j] > 0:
            ax.plot([cx, px], [cy, py], color=S.ORANGE, lw=0.6 + 5.0 * w[0, j], solid_capstyle="round", zorder=1)
            ax.add_patch(Circle((px, py), 1.4, fc=S.SURF, ec=S.INK2, lw=0.6, zorder=2))
        else:
            ax.add_patch(Circle((px, py), 1.4, fc=S.SURF, ec=S.BASE, lw=0.6, zorder=2))
    ax.add_patch(Circle((cx, cy), 1.9, fc=S.INK2, ec=S.SURF, lw=0.6, zorder=3))
    ax.text(cx + 1.0, cy + r + 5.0, "cell a and its neighbors\nedge width = weight;\ngray node = weight 0",
            ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK2, linespacing=1.1)


def panel_f(fig):
    """(f) latent space with graph springs inside a majority and a rare population (illustration)."""
    title(fig, 132, 58.0, "f", "BMI-regularized latent space")
    ax = S.ax_mm(fig, 136, 65, 42, 33)
    # deterministic sunflower layouts (illustration only)
    def flower(n, cx, cy, rad):
        k = np.arange(n) + 0.5
        rr = rad * np.sqrt(k / n)
        th = k * np.pi * (3 - np.sqrt(5))
        return np.c_[cx + rr * np.cos(th), cy + rr * np.sin(th)]
    maj = flower(70, 0.33, 0.52, 0.24)
    rare = flower(12, 0.80, 0.52, 0.09)
    def springs(P, pairs):
        for i, j in pairs:
            (x1, y1), (x2, y2) = P[i], P[j]
            t = np.linspace(0, 1, 30)
            nx, ny = -(y2 - y1), (x2 - x1)
            nn = np.hypot(nx, ny) + 1e-9
            amp = 0.010 * np.sin(t * 2 * np.pi * 4)
            ax.plot(x1 + (x2 - x1) * t + amp * nx / nn, y1 + (y2 - y1) * t + amp * ny / nn, color=S.ORANGE, lw=0.7,
                    zorder=1)
    springs(rare, [(i, j) for i in range(12) for j in range(i + 1, 12) if np.hypot(*(rare[i] - rare[j])) < 0.07])
    springs(maj, [(i, j) for i in range(0, 70, 3) for j in range(i + 1, 70)
                  if np.hypot(*(maj[i] - maj[j])) < 0.075][:45])
    ax.scatter(maj[:, 0], maj[:, 1], s=9, color=S.OTHER, edgecolor=S.SURF, linewidth=0.5, zorder=2)
    ax.scatter(rare[:, 0], rare[:, 1], s=11, color=S.BLUE, edgecolor=S.SURF, linewidth=0.5, zorder=3)
    ax.text(0.33, 0.13, "majority population", ha="center", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(0.80, 0.30, "rare\npopulation", ha="center", fontsize=S.FS_SMALL, color=S.INK2, linespacing=1.0)
    ax.text(0.98, 0.95, "springs: BMI weights", ha="right", va="top", fontsize=S.FS_SMALL, color=S.INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.05, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("latent dimension 1", labelpad=2)
    ax.set_ylabel("latent dimension 2", labelpad=2)


def main():
    """Draw panels a-f of the stand-alone pipeline schematic."""
    fig = S.figure(H)
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    panel_d(fig)
    panel_e(fig)
    panel_f(fig)
    print(S.save(fig, "fig2_bmi_pipeline"))


if __name__ == "__main__":
    main()
