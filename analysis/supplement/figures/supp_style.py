"""Shared style for the Supplementary Figures. Re-uses the main-figure style (analysis/figures/style.py) unchanged
(palette, 180 mm width, Arial, >= 6 pt text, gateway cells blue) and only redirects the output folder.

Usage in a figure script:
    from supp_style import *          # gives plt, BLUE/ORANGE/AQUA/OTHER..., figure(), ax_mm(), letter(), save()
    fig = figure(150)                 # height in mm; width 180 mm
    ...
    save(fig, "figS12_threshold_depth")  -> <figures>/supp/figS12_threshold_depth.pdf/.png
Panel source tables go to <work>/supplement/figures/panel_sources/.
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
    h_mm = fig.get_size_inches()[1] / MM
    if h_mm > MAX_HEIGHT_MM + 0.01:
        print(f"WARNING {name}: height {h_mm:.0f} mm exceeds {MAX_HEIGHT_MM:.0f} mm; it will be scaled on the page")
    return _main_style.save(fig, name)


def placeholder(ax, text: str):
    """A clearly marked placeholder panel for content that no stored result provides."""
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(ORANGE); s.set_linestyle((0, (3, 2))); s.set_linewidth(0.8)
    ax.text(0.5, 0.5, "PLACEHOLDER\n" + text, ha="center", va="center", fontsize=FS, color=ORANGE,
            transform=ax.transAxes, wrap=True)
