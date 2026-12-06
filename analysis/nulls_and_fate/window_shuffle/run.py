#!/usr/bin/env python
"""Co-existence-window shuffle driver: interface test on window-shuffled WOT labels (Supplementary Note 1;
Extended Data Fig. 3). Runs run_window_shuffle.py, which writes work_dir/window_shuffle/out/.

    nice python run.py

Logs go to <work_dir>/window_shuffle/logs.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

PY = P.PYTHON
STEP = P.out("window_shuffle")
CODE = Path(__file__).resolve().parent
(STEP / "logs").mkdir(parents=True, exist_ok=True)
for script, log in (("run_window_shuffle.py", "run.log"),):
    with open(STEP / "logs" / log, "w") as fh:
        rc = subprocess.run([PY, str(CODE / script)], stdout=fh, stderr=subprocess.STDOUT, cwd=STEP).returncode
    if rc:
        sys.exit(f"{script} failed (see logs/{log})")
