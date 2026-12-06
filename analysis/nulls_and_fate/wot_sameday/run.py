#!/usr/bin/env python
"""WOT same-day comparisons driver: per-cell tables (both conditions), analyses A1-A3, figure.

Methods, "WOT same-day comparisons"; Fig. 5a,b (drawn by figures/fig6_wot.py from out/figure_source/ and
out/a1_fipsc.csv, out/a2_pluripotency.csv) and Extended Data Fig. 11 (supplement/figures/figS8_wot_sameday.py).
Gateway cells are compared with matched MET (and, descriptively, iPSC) cells of the same sequencing library:
  A1  transport-map fate: top-decile F_iPSC within the day (primary analysis on the full-depth set)
  A2  pluripotency gene-set score on the held-out (test) fold of the count split (primary analysis on the
      count-split set)
  A3  within-library rank association, among MET cells, of the training-fold gateway score and a held-out
      score of the shared epithelial core genes (its outputs are not read by the paper's figure or table scripts)
Steps: prep.py serum, prep.py 2i, analyze.py, posthoc_adjusted.py, figure.py.
Inputs: wot_cellcycle, transport_maps, comparators (contact_sets), heldout/wot, archive (WOT embeddings,
original gateway scores, WOT tutorial gene sets), config/gate1_locked.yaml and config/wot_core_genes.csv.
Outputs: <work_dir>/wot_sameday/out.

    nice python run.py

Logs go to <work_dir>/wot_sameday/logs.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

PY = P.PYTHON
STEP = Path(__file__).resolve().parent
LOGS = P.out("wot_sameday") / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
for args in (["prep.py", "serum"], ["prep.py", "2i"], ["analyze.py"], ["posthoc_adjusted.py"], ["figure.py"]):
    name = "_".join(a.removesuffix(".py") for a in args)
    with open(LOGS / f"{name}.log", "w") as fh:
        rc = subprocess.run([PY, str(STEP / args[0]), *args[1:]], stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc:
        sys.exit(f"{name} failed (see logs/{name}.log)")
