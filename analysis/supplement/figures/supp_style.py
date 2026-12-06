"""Shared style for the figure scripts in supplement/figures/ (figS<n>_*.py), which draw Extended Data Figs. 2-5,
8-11, 13, 14, 16 and 17 (the mapping from figS<n> to the paper's numbering is in analysis/README.md).

Re-uses the main-figure style (analysis/figures/style.py) unchanged (palette, 180 mm width, Arial with Liberation
Sans / DejaVu Sans fallback, >= 6 pt text, gateway cells blue) and only redirects the output folder to
<figures_dir>/supp/ (paths.yaml key figures_dir).

Usage in a figure script:
    from supp_style import *          # gives plt, BLUE/ORANGE/AQUA/OTHER..., figure(), ax_mm(), letter(), save()
    fig = figure(150)                 # height in mm; width 180 mm
    ...
    save(fig, "figS12_threshold_depth")  -> <figures_dir>/supp/figS12_threshold_depth.pdf/.png
Panel source tables (one row per plotted or quoted value, with its source file and field) go to
<work_dir>/supplement/figures/panel_sources/ (PANEL_SOURCES; created on import).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "figures"))
import style as _main_style  # noqa: E402
from style import *  # noqa: E402,F401,F403

SUPP = P.out("supplement/figures")
OUT = P.FIGURES / "supp"
PANEL_SOURCES = SUPP / "panel_sources"
PANEL_SOURCES.mkdir(parents=True, exist_ok=True)
MAX_HEIGHT_MM = 175.0   # figure + caption must fit one A4 page (text block 180 x 267 mm)

_main_style.OUT = OUT    # main-style save() reads the module-level OUT


def save(fig, name: str):
    """Save <figures_dir>/supp/<name>.pdf and .png with the main-figure save(); warn if taller than one page."""
    h_mm = fig.get_size_inches()[1] / MM
    if h_mm > MAX_HEIGHT_MM + 0.01:
        print(f"WARNING {name}: height {h_mm:.0f} mm exceeds {MAX_HEIGHT_MM:.0f} mm; it will be scaled on the page")
    return _main_style.save(fig, name)


def placeholder(ax, text: str):
    """A clearly marked placeholder panel for content that no stored result provides (not called by the current
    figure scripts)."""
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(ORANGE); s.set_linestyle((0, (3, 2))); s.set_linewidth(0.8)
    ax.text(0.5, 0.5, "PLACEHOLDER\n" + text, ha="center", va="center", fontsize=FS, color=ORANGE,
            transform=ax.transAxes, wrap=True)
