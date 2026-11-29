"""Extended Data Fig. 3: BMI-scVI preserves the neighbourhoods of a thinned population (output ed_pbmc_thinning).

The figure is drawn by fig3_pbmc.py; this script copies its outputs byte for byte under the Extended Data name
(run.py runs it after fig3_pbmc.py, so the copy always follows the current drawing). Panel source:
<work>/figures/panel_sources/fig3_values.csv (written by fig3_pbmc.py).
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
