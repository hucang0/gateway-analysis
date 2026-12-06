"""Extended Data Fig. 7: BMI-scVI preserves the neighbourhoods of a thinned population (output ed_pbmc_thinning).

The figure is drawn by fig3_pbmc.py; this script copies its outputs (<figures_dir>/fig3_pbmc.{pdf,png}) byte for byte
to <figures_dir>/ed_pbmc_thinning.{pdf,png} (run.py runs it after fig3_pbmc.py, so the copy always follows the current
drawing). Panel source: <work_dir>/figures/panel_sources/fig3_values.csv (written by fig3_pbmc.py).
Run: python analysis/figures/ed_pbmc_thinning.py, after fig3_pbmc.py.
"""
from __future__ import annotations

import filecmp
import shutil

import style as S

for ext in ("pdf", "png"):
    a, b = S.OUT / f"fig3_pbmc.{ext}", S.OUT / f"ed_pbmc_thinning.{ext}"
    shutil.copy2(a, b)
    assert filecmp.cmp(a, b, shallow=False), b
    print(b)
