#!/usr/bin/env python3
"""Driver: pancreas hilltop tables of the original analysis (Fig. 9a-h, Extended Data Figs. 9 and 10), written to
<work_dir>/original_analysis/pancreas/results/derived/pancreas/ (see pancreas_figures.py). --force recomputes tables
that already exist."""
from __future__ import annotations

from _shared import run_renderer
from pancreas_figures import build_pancreas_derived_tables


if __name__ == "__main__":
    run_renderer(
        "Build local derived pancreas tables used by the manuscript figure scripts.",
        build_pancreas_derived_tables,
    )
