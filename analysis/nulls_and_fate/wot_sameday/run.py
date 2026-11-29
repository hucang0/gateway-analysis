#!/usr/bin/env python
"""WOT same-day comparisons driver: per-cell tables (both conditions), analyses A1-A3, figure.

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
