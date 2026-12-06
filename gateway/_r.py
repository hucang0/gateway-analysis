"""Locating and calling Rscript (file exchange; no rpy2 dependency)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

R_DIR = Path(__file__).resolve().parent / "r"


def rscript() -> str:
    """Path of Rscript: ``$GATEWAY_RSCRIPT`` if set, else ``Rscript`` on PATH, else next to the Python executable."""
    env = os.environ.get("GATEWAY_RSCRIPT")
    if env:
        return env
    found = shutil.which("Rscript")
    if found:
        return found
    import sys

    cand = Path(sys.executable).parent / "Rscript"
    if cand.exists():
        return str(cand)
    raise FileNotFoundError("Rscript not found: install R (with glmGamPoi) or set GATEWAY_RSCRIPT")


def r_env(n_threads: int = 1) -> dict:
    """Environment for an R child process with BLAS / OpenMP threads capped at ``n_threads``."""
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = str(n_threads)
    return env


def r_available(packages=("glmGamPoi",)) -> bool:
    """True if Rscript runs and the R packages load."""
    try:
        exe = rscript()
    except FileNotFoundError:
        return False
    expr = ";".join(f"suppressMessages(library({p}))" for p in packages)
    try:
        cp = subprocess.run([exe, "-e", expr], capture_output=True, text=True, timeout=300, env=r_env(1))
    except Exception:
        return False
    return cp.returncode == 0


def run(script: str | Path, args, timeout: int = 48 * 3600, n_threads: int = 1) -> subprocess.CompletedProcess:
    """Run ``Rscript script args``; raises RuntimeError with the end of stderr if R fails."""
    cp = subprocess.run([rscript(), str(script), *map(str, args)], capture_output=True, text=True, env=r_env(n_threads),
                        timeout=timeout)
    if cp.returncode != 0:
        raise RuntimeError(f"Rscript {Path(script).name} failed:\n{cp.stderr[-4000:]}")
    return cp
