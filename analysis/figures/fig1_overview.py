"""Panel library of the alternative layouts of Figs. 1 and 2 (schematic_c: the two-stage workflow; panel_d: calibration;
panel_e: head-to-head benchmark), imported by fig1_principle_workflow.py and fig2_simulations.py. The paper's Fig. 1c
and Fig. 2 are drawn by fig1_principle_workflow_v2.py and fig2_simulations_v2.py, which hold their own drawing code
(plain-language labels; Fig. 2a without the fixed-percentile baseline of panel_d). Run as a script, this module draws
the combined overview figure of these panels (fig1_overview; not a figure of the paper).

Inputs (<work_dir>/...): simulations/summary_S1.csv, simulations/summary_nulls.csv, benchmark/sim_summary.csv,
benchmark/sim_metrics.csv, benchmark/paired_differences.csv. Output when run as a script:
<figures_dir>/fig1_overview.{pdf,png} and <work_dir>/figures/panel_sources/fig1_values.csv.

Overview figure: fate-decision geometries (a, b; vector redraw of fig_principle.png with corrected labels), the
two-stage workflow (c), calibration on simulations (d) and the head-to-head benchmark (e).

(a, b) schematic illustrations (no data). Redrawn because no editable source of fig_principle.png exists
       (only the raster in original/bmi_paper/figures/ and copies; identical SHA-256).
(c)    schematic.
(d)    Interface-test detection vs n_T:  simulations/summary_S1.csv (N = 5,000, capture 100%, amplitude 1.0)
       false programs on null scenarios: simulations/summary_nulls.csv (stored Wilson CIs fp_lo, fp_hi)
       percentile procedure, continuum:  benchmark/sim_summary.csv (S2 program, B0h and B3) and
                                          benchmark/paired_differences.csv (C3, B0h, Newcombe CI)
(e)    head-to-head at n_T = 100:         benchmark/sim_metrics.csv (per replicate),
                                          benchmark/paired_differences.csv (paired t CIs)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.interpolate import PchipInterpolator

import style as S

SIM = P.out("simulations")
BENCH = P.out("benchmark")
A_COL, B_COL, G_COL = S.FLANK_A, S.FLANK_B, S.GATEWAY  # gateway cells blue in every figure
GROUND, GROUND_LINE = "#efeee9", "#8f8e88"
H_FIG = 186.0


def text_fig(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / (fig.get_size_inches()[1] / S.MM), s, va="top", **kw)


# ----------------------------------------------------------------------------------- cartoons (a, b)
def landscape(ax, pts, x0, x1):
    xs, ys = zip(*pts)
    f = PchipInterpolator(xs, ys)
    xx = np.linspace(x0, x1, 400)
    yy = f(xx)
    ax.add_patch(Polygon(np.c_[np.r_[xx, x1, x0], np.r_[yy, -1, -1]], fc=GROUND, ec="none", zorder=1))
    ax.plot(xx, yy, color=GROUND_LINE, lw=0.9, zorder=2)
    return f


def fill_cells(ax, f, xc, half, top, col, r=1.45, seed=0):
    """Pack cell glyphs in a well: rows from the floor up to `top`, inside the ground curve."""
    rng = np.random.default_rng(seed)  # glyph placement jitter only (schematic)
    y = float(f(xc)) + r * 0.95
    row = 0
    while y < top:
        off = (r if row % 2 else 0.0)
        xs = np.arange(xc - half + off, xc + half, 2 * r * 0.98)
        for x in xs:
            if f(x - r * 0.6) <= y - r * 0.55 and f(x + r * 0.6) <= y - r * 0.55:
                jx, jy = rng.uniform(-0.15, 0.15, 2)
                ax.add_patch(Circle((x + jx, y + jy), r, fc=col, ec=S.SURF, lw=0.5, alpha=0.9, zorder=3))
                ax.add_patch(Circle((x + jx, y + jy), r * 0.38, fc="none", ec=S.SURF, lw=0.4, alpha=0.8, zorder=4))
        y += 2 * r * 0.86
        row += 1


def cell(ax, x, y, r, col, z=6):
    ax.add_patch(Circle((x, y), r, fc=col, ec=S.SURF, lw=0.6, zorder=z))
    ax.add_patch(Circle((x, y), r * 0.38, fc="none", ec=S.SURF, lw=0.5, zorder=z + 1))


def arrow(ax, p0, p1, rad=0.25, z=7, lw=0.9):
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>,head_length=2.2,head_width=1.2",
                                 mutation_scale=1.0, color=S.INK, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def inset_axes_box(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fc=S.SURF, ec=S.BASE, lw=0.5, zorder=8))
    ax.text(x + w / 2, y - 1.0, "UMAP 1", ha="center", va="top", fontsize=S.FS_SMALL, color=S.INK2, zorder=9)
    ax.text(x - 1.0, y + h / 2, "UMAP 2", ha="right", va="center", rotation=90, fontsize=S.FS_SMALL, color=S.INK2,
            zorder=9)


def cartoon_a(fig):
    """Panel a of the overview figure: barrier crossing between two basins, with an inset of two separated clusters."""
    ax = S.ax_mm(fig, 8, 9.5, 72, 37)
    ax.set_xlim(0, 86)
    ax.set_ylim(0, 44)
    ax.set_aspect("equal")
    ax.axis("off")
    pts = [(0, 27), (5, 26), (11, 17), (18, 6.5), (25, 16), (31, 25), (36.5, 31.5), (39, 33.2), (41.5, 31.5),
           (47, 25), (53, 16), (60, 6.5), (67, 17), (73, 26), (78, 27)]
    f = landscape(ax, pts, 0, 78)
    fill_cells(ax, f, 18, 9.5, 16.5, A_COL, seed=1)
    fill_cells(ax, f, 60, 9.5, 16.5, B_COL, seed=2)
    for x, y in ((39, 35.2), (36.4, 33.6), (41.6, 33.6)):
        cell(ax, x, y, 1.45, G_COL)
    arrow(ax, (23.0, 19.5), (35.0, 36.2), rad=-0.25)
    arrow(ax, (43.0, 36.2), (55.0, 19.5), rad=-0.25)
    ax.text(39, 38.6, "Gateway cells", ha="center", va="bottom", fontsize=S.FS, color=S.INK)
    ax.text(18, 2.2, "MET state", ha="center", va="center", fontsize=S.FS, color=S.INK)
    ax.text(60, 2.2, "iPSC state", ha="center", va="center", fontsize=S.FS, color=S.INK)
    # inset: two separated clusters with the gateway cells between them
    ix, iy, iw, ih = 66.5, 30.0, 17.5, 12.0
    inset_axes_box(ax, ix, iy, iw, ih)
    ax.add_patch(Ellipse((ix + 4.3, iy + 6.0), 6.0, 8.0, fc=A_COL, ec="none", alpha=0.85, zorder=9))
    ax.add_patch(Ellipse((ix + 13.2, iy + 6.0), 6.0, 8.0, fc=B_COL, ec="none", alpha=0.85, zorder=9))
    for dy in (-1.1, 0.0, 1.1):
        ax.add_patch(Circle((ix + 8.75, iy + 6.0 + dy), 0.55, fc=G_COL, ec=S.SURF, lw=0.3, zorder=10))


def cartoon_b(fig):
    """Panel b of the overview figure: two touching basins below a shared hilltop, with an inset of touching clusters."""
    ax = S.ax_mm(fig, 100, 9.5, 72, 37)
    ax.set_xlim(0, 86)
    ax.set_ylim(0, 44)
    ax.set_aspect("equal")
    ax.axis("off")
    # upstream ridge (shared hilltop) behind the two basins
    up = PchipInterpolator([6, 13, 21, 30, 38, 46], [37.5, 42.5, 41.5, 33.0, 24.5, 19.6])
    lo = PchipInterpolator([6, 12, 20, 28, 36, 46], [33.5, 33.0, 28.5, 23.5, 20.4, 18.9])
    xu = np.linspace(6, 46, 80)
    ridge = np.r_[np.c_[xu, up(xu)], np.c_[xu[::-1], lo(xu[::-1])]]
    ax.add_patch(Polygon(ridge, closed=True, fc="#e4e3dd", ec=GROUND_LINE, lw=0.7, zorder=1.5, joinstyle="round"))
    pts = [(0, 25), (5, 24), (11, 15), (18, 6.5), (25, 11.5), (32, 16.5), (39, 18.6), (43, 18.6), (50, 16.5),
           (57, 11.5), (64, 6.5), (71, 15), (77, 24), (80, 25)]
    f = landscape(ax, pts, 0, 80)
    fill_cells(ax, f, 18, 9.0, 13.0, A_COL, seed=3)
    fill_cells(ax, f, 64, 9.0, 13.0, B_COL, seed=4)
    # interface cells line the ridge between the basins
    for x in np.linspace(29.5, 52.5, 9):
        cell(ax, x, float(f(x)) + 1.05, 0.95, G_COL, z=5)
    # shared pre-commitment (hilltop) cell and diverging flow
    cell(ax, 35.0, 28.0, 1.7, G_COL, z=8)
    arrow(ax, (15.0, 36.5), (32.6, 29.3), rad=-0.05, lw=0.8)
    arrow(ax, (33.2, 26.0), (25.5, 14.6), rad=0.15)
    arrow(ax, (37.2, 26.4), (55.5, 14.6), rad=-0.2)
    ax.text(39.0, 30.5, "Shared hilltop\n(pre-commitment)", ha="left", va="bottom", fontsize=S.FS, color=S.INK,
            linespacing=1.0)
    ax.text(41.0, 12.0, "interface cells", ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(18, 2.2, "Basin A", ha="center", va="center", fontsize=S.FS, color=S.INK)
    ax.text(64, 2.2, "Basin B", ha="center", va="center", fontsize=S.FS, color=S.INK)
    # inset: two touching clusters with interface cells along the shared border
    ix, iy, iw, ih = 66.5, 30.0, 17.5, 12.0
    inset_axes_box(ax, ix, iy, iw, ih)
    ax.add_patch(Polygon([(ix + 1.5, iy + 1.5), (ix + 8.6, iy + 1.5), (ix + 9.4, iy + 4.5), (ix + 8.4, iy + 7.5),
                          (ix + 9.2, iy + 10.5), (ix + 1.5, iy + 10.5)], fc=A_COL, ec="none", alpha=0.85, zorder=9))
    ax.add_patch(Polygon([(ix + 8.6, iy + 1.5), (ix + 16.0, iy + 1.5), (ix + 16.0, iy + 10.5), (ix + 9.2, iy + 10.5),
                          (ix + 8.4, iy + 7.5), (ix + 9.4, iy + 4.5)], fc=B_COL, ec="none", alpha=0.85, zorder=9))
    for yy, xx in zip(np.linspace(iy + 2.0, iy + 10.0, 7), [8.7, 9.1, 9.3, 8.8, 8.5, 8.8, 9.1]):
        ax.add_patch(Circle((ix + xx, yy), 0.5, fc=G_COL, ec=S.SURF, lw=0.3, zorder=10))


# ----------------------------------------------------------------------------------- schematic (c)
def box(ax, x, y, w, h, fc=S.NEUTRAL, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec="none", zorder=z))


def harrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>,head_length=2.0,head_width=1.1", mutation_scale=1,
                                 color=S.INK2, lw=0.8, shrinkA=0, shrinkB=0, zorder=3))


INPUT_TEXT = "counts and\nBMI-scVI"   # input-box text of fig1_principle_workflow.py


def schematic_c(fig, y0, input_text=INPUT_TEXT, input_rows=(13.0, 17.6, 23.6), input_linespacing=1.0):
    """Two-stage workflow schematic (panel c of the overview, panel d of fig1_principle_workflow.py): input, interface test, localization test, program test, named program.

    Drawn on a 180 x 34 mm canvas starting y0 mm below the top of fig. input_text, input_rows (y of state A, state B
    and the text block, mm) and input_linespacing set the input box; the defaults reproduce the drawing of
    fig1_principle_workflow.py exactly. The colours of states A and B are the module globals A_COL and B_COL (callers may reset them)."""
    ax = S.ax_mm(fig, 0, y0, 180, 34)
    ax.set_xlim(0, 180)
    ax.set_ylim(34, 0)
    ax.axis("off")
    ym = 17.5
    # inputs
    box(ax, 1, 4, 23, 27)
    ax.text(12.5, 7.0, "Input", ha="center", va="center", fontsize=S.FS, fontweight="bold", color=S.INK)
    ya, yb, yt = input_rows
    ax.add_patch(Circle((5.5, ya), 1.3, fc=A_COL, ec="none"))
    ax.text(7.6, ya, "state A", va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.add_patch(Circle((5.5, yb), 1.3, fc=B_COL, ec="none"))
    ax.text(7.6, yb, "state B", va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.text(3.5, yt, input_text, va="center", fontsize=S.FS_SMALL, color=S.INK2, linespacing=input_linespacing)
    harrow(ax, 24.4, 28.6, ym)
    # Stage 1
    box(ax, 29, 1, 58, 32)
    ax.text(31, 4.6, "Stage 1 · interface test", va="center", fontsize=S.FS, fontweight="bold", color=S.INK)
    chips = ["label coherence", "contact with A and B", "A–B ordering\n(when assessable)", "third-state flag"]  # short chips
    for i, t in enumerate(chips):
        cx, cy = 31 + (i % 2) * 27.5, 8.0 + (i // 2) * 11.0
        box(ax, cx, cy, 26, 9.6, fc=S.SURF, z=2)
        ax.text(cx + 13, cy + 4.8, t, ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK, linespacing=1.0,
                zorder=3)
    ax.text(58, 31.4, "Coherence fails or no component retained → no interface", ha="center", va="center",
            fontsize=S.FS_SMALL - 0.5, color=S.INK2)
    harrow(ax, 87.4, 91.6, ym)
    # localization
    box(ax, 92, 1, 30, 32)
    ax.text(107, 4.6, "Localization test", ha="center", va="center", fontsize=S.FS, fontweight="bold", color=S.INK)
    box(ax, 94, 8.0, 26, 9.6, fc=S.SURF, z=2)
    ax.text(107, 12.8, "contact ratio\nvs relabelings", ha="center", va="center",
            fontsize=S.FS_SMALL, color=S.INK, linespacing=1.0, zorder=3)
    ax.text(107, 24.6, "localized interface\nor broad overlap zone", ha="center", va="center",
            fontsize=S.FS_SMALL, color=S.INK2, linespacing=1.05)
    harrow(ax, 122.4, 126.6, ym)
    # Stage 2
    box(ax, 127, 1, 38.5, 32)
    ax.text(129, 4.6, "Stage 2 · program test", va="center", fontsize=S.FS, fontweight="bold", color=S.INK)
    steps = ["held-out counts or units", "bell and valley genes\nvs both flanks", "pseudo-boundary null"]
    for i, t in enumerate(steps):
        cy = 7.4 + i * 8.5
        box(ax, 129, cy, 34.5, 7.6, fc=S.SURF, z=2)
        ax.text(146.25, cy + 3.8, t, ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK, linespacing=1.0,
                zorder=3)
    harrow(ax, 165.9, 169.6, ym)
    box(ax, 170, 9.5, 9.6, 16, fc=S.INK2)
    ax.text(174.8, 17.5, "named\nprogram", ha="center", va="center", fontsize=S.FS_SMALL, color=S.SURF,
            linespacing=1.0, rotation=90, zorder=3)


# ----------------------------------------------------------------------------------- calibration (d)


# representations wear their method colours (style.M_*); marker shapes kept
REP_STYLE = {"pca": ("PCA", "o", S.M_PCA, S.SURF), "scvi": ("scVI", "s", S.M_SCVI, S.M_SCVI),
             "bmi": ("BMI-scVI", "D", S.M_BMI, S.M_BMI)}


def panel_d(fig, y0, src, letter="d"):
    """Calibration on simulations (panel d of the overview, panel b of fig2_simulations.py), y0 mm below the
    top of fig.

    d.1 (left): interface detection rate with Wilson CI against the number of transition cells (S1,
        N = 5,000, full capture, amplitude 1.0; PCA and scVI arms).
    d.3: false-program rate of the fixed-percentile procedure (benchmark arm B0h) and the two-stage workflow (B3) on
        smooth continua (S2); counts asserted (16/20 and 0/20).
    d.2 (right): false-program rate with Wilson CI for each null scenario and representation.
    Appends one row per plotted value to src (panel ids d.1-d.3)."""
    S.letter(fig, 0, y0, letter)
    text_fig(fig, 6, y0 + 0.6, "Calibration on simulations", fontweight="bold")
    # d.1 detection vs n_T -----------------------------------------------------------------------------
    s1 = pd.read_csv(SIM / "summary_S1.csv")
    s1 = s1[s1.config.str.startswith("S1_N5000_c1_") & (s1.amplitude == 1.0) & s1.arm.isin(["pca", "scvi"])]
    ax = S.ax_mm(fig, 11, y0 + 10, 30, 20)
    handles = []
    for arm, dx in (("pca", 0.96), ("scvi", 1.04)):
        t = s1[s1.arm == arm].sort_values("n_T")
        lab, mk, ec, fc = REP_STYLE[arm]
        x = t.n_T.to_numpy(float) * dx
        ax.plot(x, t.detection, color=ec, lw=0.9, zorder=2)
        ax.vlines(x, t.det_lo, t.det_hi, color=ec, lw=0.6, zorder=2)
        h = ax.scatter(x, t.detection, marker=mk, s=13, facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=3,
                       label=lab)
        handles.append(h)
        for _, r in t.iterrows():
            src.append(dict(panel="d.1", arm=arm, n_T=r.n_T, n_reps=r.n_reps, detection=r.detection, lo=r.det_lo,
                            hi=r.det_hi, source="simulations/summary_S1.csv (" + r.config + ")"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.04, 1.0), ncol=2, fontsize=S.FS_SMALL,
              handletextpad=0.1, borderaxespad=0.1, columnspacing=0.8)
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_xlim(2.2, 420)
    ax.set_ylim(-0.04, 1.06)
    ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_xlabel("Transition cells per 5,000", labelpad=1)
    ax.set_ylabel("Interface detection (S1)")
    S.ygrid(ax)

    # d.3 percentile procedure on smooth continua (benchmark, S2) -------------------------------------
    ss = pd.read_csv(BENCH / "sim_summary.csv")
    pdiff = pd.read_csv(BENCH / "paired_differences.csv")
    r0 = ss[(ss.config == "S2") & (ss.metric == "program") & (ss.arm == "B0h")].iloc[0]
    r3 = ss[(ss.config == "S2") & (ss.metric == "program") & (ss.arm == "B3")].iloc[0]
    c3 = pdiff[(pdiff.claim == "C3") & (pdiff.config == "S2") & (pdiff.v2_arm == "B3") &
               (pdiff.comparator_variant == "B0h")].iloc[0]
    kb0, n0 = int(round(r0["mean"] * r0["count"])), int(r0["count"])
    kb3, n3 = int(round(r3["mean"] * r3["count"])), int(r3["count"])
    assert (kb0, n0, kb3, n3) == (16, 20, 0, 20)
    ax = S.ax_mm(fig, 22, y0 + 43.5, 19, 7.5)
    ax.barh([0, 1], [kb0 / n0, kb3 / n3], height=0.55, color=[S.M_ORIGINAL, S.M_BMI], zorder=2)
    ax.set_yticks([0, 1], ["fixed-percentile", "two-stage workflow"], fontsize=S.FS_SMALL)
    ax.tick_params(axis="y", length=0)
    ax.text(kb0 / n0 + 0.04, 0, f"{kb0}/{n0}", va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.text(0.04, 1, f"{kb3}/{n3}", va="center", fontsize=S.FS_SMALL, color=S.INK)
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_ylim(1.5, -0.5)
    ax.set_xlabel("False-program rate", labelpad=1)
    ax.spines["left"].set_visible(False)
    S.xgrid(ax)
    text_fig(fig, 1.5, y0 + 39.3, "Smooth continuum (S2)", fontsize=S.FS_SMALL)
    src.append(dict(panel="d.3", arm="B0h original percentile (same-data test)", k=kb0, n=n0,
                    source="benchmark/sim_summary.csv (S2, program)"))
    src.append(dict(panel="d.3", arm="B3 two-stage (BMI-scVI)", k=kb3, n=n3, diff=c3.diff_mean, lo=c3.ci_lo, hi=c3.ci_hi,
                    source="benchmark/paired_differences.csv (C3, Newcombe paired)"))

    # d.2 false programs per null scenario x representation -----------------------------------------
    nl = pd.read_csv(SIM / "summary_nulls.csv")
    rows = [("S2", "gen", "S2 smooth continuum"), ("S3", "random", "S3 doublets, random labels"),
            ("S3", "position", "S3 doublets, position labels"), ("S4", "2means", "S4 homogeneous, 2-means labels"),
            ("S4", "shuffled", "S4 homogeneous, shuffled labels"), ("S4", "hyperplane", "S4 homogeneous, hyperplane"),
            ("S5a", "gen", "S5a interface, stress module"), ("S5b", "gen", "S5b interface, side population"),
            ("EDnull_nT100", "gen", "ED null, 100 transition cells"), ("REVnull_nT100", "gen", "REV null, 100 transition cells")]
    # EDnull / REVnull: the abundant-flank (ED) and abundant-bridge (REV) regimes of the graph comparison
    # (Extended Data Fig. 5b, c) with the bridge program removed (PCA arm only)
    top = y0 + 10
    # no per-cell count table (programs / replicates) is drawn; counts stay in the source table
    ax = S.ax_mm(fig, 88, top, 84, 41)
    nrow = len(rows)
    ax.set_ylim(nrow - 0.5, -0.5)
    offs = {"pca": -0.25, "scvi": 0.0, "bmi": 0.25}
    leg = []
    for arm in ("pca", "scvi", "bmi"):
        lab, mk, ec, fc = REP_STYLE[arm]
        leg.append(ax.scatter([], [], marker=mk, s=11, facecolor=fc, edgecolor=ec, linewidth=0.8, label=lab))
    ax.legend(handles=leg, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=S.FS_SMALL,
              handletextpad=0.1, borderaxespad=0.3, columnspacing=1.0)
    for i, (cfg, var, lab) in enumerate(rows):
        ax.text(-0.015, i, lab, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK,
                transform=ax.get_yaxis_transform())
        for j, arm in enumerate(("pca", "scvi", "bmi")):
            q = nl[(nl.config == cfg) & (nl.variant == var) & (nl.arm == arm)]
            if q.empty:
                continue
            r = q.iloc[0]
            _, mk, ec, fc = REP_STYLE[arm]
            y = i + offs[arm]
            ax.plot([r.fp_lo, r.fp_hi], [y, y], color=ec, lw=0.7, zorder=2, solid_capstyle="butt")
            ax.scatter([r.false_program_rate], [y], marker=mk, s=9, facecolor=fc, edgecolor=ec, linewidth=0.7,
                       zorder=3, clip_on=False)
            src.append(dict(panel="d.2", scenario=cfg, variant=var, arm=arm, k=int(r.false_programs),
                            n=int(r.n_reps), rate=r.false_program_rate, lo=r.fp_lo, hi=r.fp_hi,
                            source="simulations/summary_nulls.csv"))
        if i < nrow - 1:
            ax.axhline(i + 0.5, color=S.GRID, lw=0.4, zorder=0)
    ax.axvline(0.05, color=S.INK2, lw=0.6, zorder=1)
    ax.text(0.053, -0.82, "nominal 5%", fontsize=S.FS_SMALL, color=S.INK2, va="center", ha="left", clip_on=False)
    ax.set_xlim(-0.006, 0.2)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2], ["0", "0.05", "0.10", "0.15", "0.20"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("False-program rate", labelpad=1)
    ax.set_title("False programs on null scenarios", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=9)


ARMS = [("B3", "Gateway analysis", S.M_BMI), ("T1", "CellRank", S.M_CELLRANK),
        ("G1", "Slingshot + tradeSeq", S.M_SLINGSHOT)]


def hrow_dots(ax, vals, rng):
    """One row per arm of ARMS: jittered per-dataset values (dots) and their mean (vertical bar), x range 0-1."""
    for i, (v, (_, _, col)) in enumerate(zip(vals, ARMS)):
        y = i + rng.uniform(-0.2, 0.2, len(v))
        ax.scatter(v, y, s=5, color=col, alpha=0.9, lw=0, zorder=2)
        ax.plot([v.mean()] * 2, [i - 0.36, i + 0.36], color=S.INK, lw=1.3, zorder=3, solid_capstyle="butt")
    ax.set_ylim(2.55, -0.55)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
    S.xgrid(ax)


def side_text(fig, ax, x_mm, rows):
    """rows: list of (line1, line2 or None) per arm row, drawn in figure mm at the row heights of ax.
    Not called by the current figures."""
    H = fig.get_size_inches()[1] / S.MM
    for i, (l1, l2) in enumerate(rows):
        yf = fig.transFigure.inverted().transform(ax.transData.transform((0, i)))[1]
        if l2:
            fig.text(x_mm / S.WIDTH_MM, yf + 1.15 / H, l1, ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK)
            fig.text(x_mm / S.WIDTH_MM, yf - 1.35 / H, l2, ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK2)
        else:
            fig.text(x_mm / S.WIDTH_MM, yf, l1, ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK)


def panel_e(fig, y0, src, letter="e"):
    """Head-to-head benchmark at 100 transition cells per 5,000 (panel e of the overview, panel c of
    fig2_simulations.py).

    Arms: gateway analysis (B3, BMI-scVI), CellRank (connectivity kernel: T1conn_matched, set matched to the
    contact-set size, for recall; T1conn_tr for AUPRC) and Slingshot + tradeSeq (G1native; G1native_cell for AUPRC).
    e.1: peak-gene recall at 5% realized FDP with the paired-t difference to CellRank; e.2: interface-cell AUPRC on
    the training fold; e.3: false-program rate on smooth continua (S2). 20 paired datasets per arm; the recall means
    and the S2 counts are asserted against the stored values."""
    S.letter(fig, 0, y0, letter)
    text_fig(fig, 6, y0 + 0.6, "Head-to-head benchmark", fontweight="bold")
    sm = pd.read_csv(BENCH / "sim_metrics.csv")
    pdiff = pd.read_csv(BENCH / "paired_differences.csv")
    ss = pd.read_csv(BENCH / "sim_summary.csv")
    rng = np.random.default_rng(1)  # vertical jitter only

    def vals(arm, metric, cfg="P1_nT100"):
        q = sm[(sm.config == cfg) & (sm.arm == arm) & (sm.metric == metric)].sort_values("r")
        assert len(q) == 20, (arm, metric, len(q))
        return q.value.to_numpy(float)

    def pd_row(claim, comp):
        return pdiff[(pdiff.claim == claim) & (pdiff.config == ("S2" if claim == "C3" else "P1_nT100")) &
                     (pdiff.v2_arm == "B3") & (pdiff.comparator_variant == comp)].iloc[0]

    top, h = y0 + 10.5, 15.0
    # e.1 recall (main readout)
    v = [vals("B3", "recall_peak_efdr"), vals("T1conn_matched", "recall_peak_efdr"), vals("G1native", "recall_peak_efdr")]
    m = [x.mean() for x in v]
    assert np.allclose(m, [0.541, 0.462, 0.073], atol=5e-4)
    ax1 = S.ax_mm(fig, 33, top, 44, h)
    hrow_dots(ax1, v, rng)
    ax1.set_xlabel("Recall at 5% realized FDP", labelpad=1)
    ax1.set_title("Peak-gene recall", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    dr1, dr2 = pd_row("C2", "T1conn_matched"), pd_row("C2", "G1native")
    # one message number shown (gateway analysis minus the closest comparator, main readout)
    ax1.text(0.73, 1, f"Δ {dr1.diff_mean:+.2f} [{dr1.ci_lo:.2f}, {dr1.ci_hi:.2f}]", va="center", ha="left",
             fontsize=S.FS_SMALL, color=S.INK, clip_on=False, zorder=4)
    for d in (dr1, dr2):
        src.append(dict(panel="e.1", comparator=d.comparator_variant, mean_v2=d.mean_v2, mean_comp=d.mean_comparator,
                        diff=d.diff_mean, lo=d.ci_lo, hi=d.ci_hi, ci="paired t, n = 20",
                        source="benchmark/paired_differences.csv (C2); sim_metrics.csv (recall_peak_efdr)"))
    # e.2 AUPRC (secondary)
    v = [vals("B3", "auprc_s"), vals("T1conn_tr", "auprc"), vals("G1native", "auprc_cell")]
    m = [x.mean() for x in v]
    ax2 = S.ax_mm(fig, 100, top, 42, h)
    hrow_dots(ax2, v, rng)
    ax2.set_xlabel("Interface-cell AUPRC\n(training fold)", labelpad=1)
    ax2.set_title("Interface cells", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    dA, dB = pd_row("C1", "T1conn_tr"), pd_row("C1", "G1native_cell")
    for d in (dA, dB):
        src.append(dict(panel="e.2", comparator=d.comparator_variant, mean_v2=d.mean_v2, mean_comp=d.mean_comparator,
                        diff=d.diff_mean, lo=d.ci_lo, hi=d.ci_hi, ci="paired t, n = 20",
                        source="benchmark/paired_differences.csv (C1); sim_metrics.csv"))
    # e.3 false programs on smooth continua (S2)
    ax3 = S.ax_mm(fig, 155, top, 20, h)
    ks = []
    for arm in ("B3", "T1conn_matched", "G1native"):
        r = ss[(ss.config == "S2") & (ss.metric == "program") & (ss.arm == arm)].iloc[0]
        ks.append((int(round(r["mean"] * r["count"])), int(r["count"])))
    assert ks == [(0, 20), (1, 20), (0, 20)]
    for i, ((k, n), (_, _, col)) in enumerate(zip(ks, ARMS)):
        ax3.barh(i, k / n, height=0.5, color=col, zorder=2)
        ax3.text(k / n + 0.015, i, f"{k}/{n}", va="center", fontsize=S.FS_SMALL, color=S.INK)
        src.append(dict(panel="e.3", arm=["B3", "T1conn_matched", "G1native"][i], k=k, n=n,
                        source="benchmark/sim_summary.csv (S2, program)"))
    ax3.set_ylim(2.55, -0.55)
    ax3.set_yticks([])
    ax3.spines["left"].set_visible(False)
    ax3.set_xlim(0, 0.2)
    ax3.set_xticks([0, 0.1, 0.2], ["0", "0.1", "0.2"])
    ax3.set_xlabel("False-program rate", labelpad=1)
    ax3.set_title("Smooth continuum (S2)", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    S.xgrid(ax3)
    # arm labels (shared rows), left of e.1
    H = fig.get_size_inches()[1] / S.MM
    for i, (_, lab, col) in enumerate(ARMS):
        yf = fig.transFigure.inverted().transform(ax1.transData.transform((0, i)))[1]
        fig.text(31.5 / S.WIDTH_MM, yf, lab, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK)


def main():
    """Draw the combined overview figure (a-e) and write its panel source table."""
    src = []
    fig = S.figure(H_FIG)
    S.letter(fig, 0, 1.5, "a")
    text_fig(fig, 6, 2.0, "Gateway / barrier crossing", fontweight="bold")
    text_fig(fig, 6, 5.6, "(e.g., MET to iPSC)", color=S.INK2)
    S.letter(fig, 92, 1.5, "b")
    text_fig(fig, 98, 2.0, "Branch interface / ridge bifurcation", fontweight="bold")
    text_fig(fig, 98, 5.6, "(e.g., pancreatic endocrine bifurcation)", color=S.INK2)
    cartoon_a(fig)
    cartoon_b(fig)
    S.letter(fig, 0, 49.0, "c")
    text_fig(fig, 6, 49.6, "Two-stage workflow for annotated states A and B", fontweight="bold")
    schematic_c(fig, 53.5)
    panel_d(fig, 88.0, src)
    panel_e(fig, 147.5, src)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig1_values.csv", index=False)
    print(S.save(fig, "fig1_overview"))


if __name__ == "__main__":
    main()
