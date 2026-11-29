"""Locations used by the scripts in ``analysis/`` (read from ``analysis/paths.yaml``).

Every key of the yaml file can be overridden with an environment variable ``GATEWAY_<KEY>`` (upper
case); ``GATEWAY_ANALYSIS_PATHS`` selects a different yaml file. Relative paths are resolved against
the folder of the yaml file.

Attributes
----------
ANALYSIS        the ``analysis/`` folder (scripts)
REPO            the repository root
CONFIG          ``analysis/config`` (dataset definitions and locked settings shipped with the scripts)
WORK            root of the outputs written by these scripts; ``out(name)`` is ``WORK / name``
ORIGINAL_ROOT   archive of the original analysis (``original/``, ``analysis/``, ...)
DATA            public data folder (``raw/``, ``prepared/``)
FIGURES         rendered figures
ARTWORK         original artwork used as figure input
SCRATCH         temporary files
PYTHON          interpreter for driver scripts
RSCRIPT         Rscript executable
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

ANALYSIS = Path(__file__).resolve().parents[1]
REPO = ANALYSIS.parent
CONFIG = ANALYSIS / "config"

_YAML = Path(os.environ.get("GATEWAY_ANALYSIS_PATHS", ANALYSIS / "paths.yaml")).resolve()
_CFG = yaml.safe_load(_YAML.read_text()) or {}


def get(key: str, default: str = "") -> str:
    """Raw value of ``key`` (environment variable ``GATEWAY_<KEY>`` first, then the yaml file)."""
    v = os.environ.get(f"GATEWAY_{key.upper()}")
    if v is None:
        v = _CFG.get(key, default)
    return "" if v is None else str(v)


def path(key: str, default: str = "") -> Path:
    """``get(key)`` as an absolute path (relative values are resolved against the yaml folder)."""
    v = get(key, default)
    p = Path(os.path.expanduser(v))
    return p if p.is_absolute() else (_YAML.parent / p).resolve()


WORK = path("work_dir", "../outputs/analysis")
ORIGINAL_ROOT = path("original_root", "../original_analysis")
DATA = path("data_dir", "../data")
FIGURES = path("figures_dir", "../outputs/figures")
ARTWORK = path("artwork_dir", "../outputs/artwork")
SCRATCH = path("scratch_dir") if get("scratch_dir") else Path(tempfile.gettempdir())
PYTHON = get("python") or sys.executable
RSCRIPT = get("rscript") or os.environ.get("GATEWAY_RSCRIPT") or shutil.which("Rscript") or "Rscript"


def out(name: str) -> Path:
    """Output folder of one analysis: ``WORK / name`` (not created here)."""
    return WORK / name


def original(rel: str = "") -> Path:
    """A path inside the archive of the original analysis (``ORIGINAL_ROOT / rel``)."""
    return ORIGINAL_ROOT / rel if rel else ORIGINAL_ROOT


def scratch(name: str) -> Path:
    """A named folder under the scratch space (not created here)."""
    return SCRATCH / name
