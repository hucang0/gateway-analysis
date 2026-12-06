"""Shared figure style for the scripts of this folder and for supplement/figures/figS*.py.

All figures are drawn at their final print size: 180 mm wide (A4 text width of the paper is 179.5 mm),
so font sizes here are the sizes on the page. Minimum text size is 6 pt. The font list is Arial, then Liberation Sans,
then DejaVu Sans (shipped with matplotlib): the first one installed is used.

Colours come from one categorical palette whose slots were checked for colour-vision deficiency:
  slot 1 blue   #2a78d6   slot 2 orange #eb6834   slot 3 aqua #1baf7a
  neutral "other" fold    #c9c8c2 (recessive grey; never carries identity alone)
Ink, grid and surface colours are defined below.
Rendered figures go to figures_dir of analysis/paths.yaml (save() below); panel source tables to
<work_dir>/figures/panel_sources (SRC).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = P.FIGURES
SRC = P.out("figures") / "panel_sources"

MM = 1 / 25.4
WIDTH_MM = 180.0

# palette tokens
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
OTHER = "#c9c8c2"
LIGHTBLUE = "#b7d3f6"          # sequential blue step 150 (partial / secondary state)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE = "#e1e0d9", "#c3c2b7"
NEUTRAL = "#f0efec"
SURF = "#ffffff"               # print surface

# Cell-role colours, identical in every figure: gateway cells are always blue.
GATEWAY = BLUE                 # gateway / interface cells (all figures)
FLANK_A = ORANGE               # state A of a boundary (e.g. MET, Pre-endocrine)
FLANK_B = AQUA                 # state B of a boundary (e.g. iPSC, Alpha)
BG_CELLS = OTHER               # all other cells

# Sequential ramps (one hue, light -> dark). Blue: ordinal values such as days or time points. Orange: light -> dark
# around slot-2 orange; used for scores and fate maps that carry blue gateway marks on top.
SEQ_BLUE_STEPS = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
                  "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_ORANGE_STEPS = ["#fbe9df", "#f8d3bf", "#f4b896", "#f09a70", "#eb6834", "#d4561f", "#b04516", "#873511",
                    "#5f250c"]

# Method / representation identity colours. Used only in figures that compare methods or representations: Fig. 2
# (fig1_overview panels), Fig. 5d (fig6_wot), Extended Data Fig. 7 (fig3_pbmc), the alternative layouts and the
# graph-comparison layout of this folder, and the method comparisons drawn by supplement/figures/figS*.py. The other
# figures keep the cell-role colours above. One colour per method in each of these figures; text stays in ink.
# Further slots of the same palette, checked in the same way for every display order and every set of overlapping
# marks. Grey (OTHER, MUTED) stays for null distributions and background genes.
M_BMI = GATEWAY                # gateway analysis / two-stage workflow / BMI-scVI (slot 1 blue)
M_PCA = "#eb6834"              # PCA (slot 2 orange)
M_SCVI = "#1baf7a"             # scVI (slot 3 aqua)
M_SLINGSHOT = "#eda100"        # Slingshot + tradeSeq (slot 4 yellow)
M_ORIGINAL = "#e87ba4"         # original percentile procedure (slot 5 magenta)
M_CELLRANK = "#008300"         # CellRank (slot 6 green)
M_MSE = "#4a3aa7"              # MSE graph (slot 7 violet, darker step: #6250d6 is too close to the blue)
M_PEARSON = "#e34948"          # Pearson graph (slot 8 red)
M_BMI_T1 = "#86b6ef"           # BMI-scVI with tau = 1 (Extended Data Fig. 5 only): ordinal step of the BMI-scVI blue
METHOD = {"BMI-scVI": M_BMI, "gateway": M_BMI, "PCA": M_PCA, "scVI": M_SCVI, "Slingshot": M_SLINGSHOT,
          "original": M_ORIGINAL, "CellRank": M_CELLRANK, "MSE graph": M_MSE, "Pearson graph": M_PEARSON}

FS = 6.5        # base font size (pt)
FS_SMALL = 6.0  # minimum
FS_LETTER = 8.5

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": FS,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS_SMALL,
    "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL,
    "axes.edgecolor": BASE,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.4,
    "legend.frameon": False,
    "legend.handlelength": 1.2,
    "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2,
    "legend.columnspacing": 1.0,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,           # resolution of rasterized point layers inside the vector PDFs
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": SURF,
    "axes.facecolor": SURF,
    "savefig.facecolor": SURF,
    "hatch.color": "#a9a8a2",
    "hatch.linewidth": 0.4,
    "lines.linewidth": 1.0,
    "lines.solid_capstyle": "round",
    "mathtext.default": "regular",
})


def seq_cmap(name="orange"):
    """Sequential colour map from SEQ_ORANGE_STEPS (name="orange") or SEQ_BLUE_STEPS (any other name)."""
    from matplotlib.colors import LinearSegmentedColormap
    steps = SEQ_ORANGE_STEPS if name == "orange" else SEQ_BLUE_STEPS
    return LinearSegmentedColormap.from_list(f"seq_{name}", steps)


def figure(height_mm: float, width_mm: float = WIDTH_MM):
    """New figure of the given size in mm (full text width by default)."""
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def ax_mm(fig, x, y, w, h, **kw):
    """Axes placed in mm from the figure's top-left corner."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def letter(fig, x_mm, y_mm, s):
    """Bold panel letter s with its top-left corner at (x_mm, y_mm) from the top-left corner of the figure."""
    W, H = fig.get_size_inches() / MM
    fig.text((x_mm + 0.4) / W, 1 - y_mm / H, s, fontsize=FS_LETTER, fontweight="bold", color=INK, va="top", ha="left")


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def save(fig, name: str):
    """Write <figures_dir>/<name>.pdf and <name>.png (200 dpi), close the figure and return both paths.

    Prints a warning if any drawn content extends beyond the page (it would be clipped without notice)."""
    OUT.mkdir(parents=True, exist_ok=True)
    # content outside the page would be clipped silently: warn (pdftotext cannot see clipped words)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    if bb.x0 < -0.005 or bb.y0 < -0.005 or bb.x1 > w + 0.005 or bb.y1 > h + 0.005:
        print(f"WARNING {name}: content extends beyond the page: x {bb.x0 / MM:.1f}..{bb.x1 / MM:.1f} mm "
              f"(page {w / MM:.1f}), y {bb.y0 / MM:.1f}..{bb.y1 / MM:.1f} mm (page {h / MM:.1f})")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    return OUT / f"{name}.pdf", OUT / f"{name}.png"
