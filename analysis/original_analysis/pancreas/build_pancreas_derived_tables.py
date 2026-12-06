#!/usr/bin/env python3
"""Driver: pancreas hilltop tables of the original analysis (Fig. 9a-h, drawn by figures/fig10_pancreas_hilltop.py;
the hilltop permutation support and threshold robustness reported in the pancreas Results, drawn by
figures/ed7_pancreas_hilltop_permutation.py and figures/ed8_pancreas_hilltop.py, figures not shown in the paper).

Inputs: the archive of the original analysis under original_root (analysis/exp/pancreas/results/; see
pancreas_figures.py). Outputs: <work_dir>/original_analysis/pancreas/results/derived/pancreas/.

Usage: python analysis/original_analysis/pancreas/build_pancreas_derived_tables.py [--force]
(--force recomputes tables that already exist; without it, existing tables are kept).
"""
from __future__ import annotations

from _shared import run_renderer
from pancreas_figures import build_pancreas_derived_tables


if __name__ == "__main__":
    run_renderer(
        "Build local derived pancreas tables used by the manuscript figure scripts.",
        build_pancreas_derived_tables,
    )
