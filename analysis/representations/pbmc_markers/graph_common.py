"""Shared helpers of the MSE- and Pearson-graph arms of the PBMC marker task (all-cell HVG version; used by
build_graphs.py, scoring.py and paired_stats.py). Reuses common.py (split, thinning, data builders, matched cluster).
Settings: config_graphs.yaml. The folder names under P.out("pbmc_graphs_allcell_hvg") are those of the all-cell HVG
graph arms; the fold-HVG analysis uses only CFG, ALLCELL, CA, LEVELS and set_threads from here and writes to its own folders
(lib.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = P.out("pbmc_graphs_allcell_hvg")              # outputs of the all-cell HVG graph arms
ALLCELL = P.out("pbmc_markers_allcell_hvg")          # outputs of the all-cell HVG analysis
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CA  # noqa: E402  (helpers of the all-cell HVG analysis, unchanged)

CFG = yaml.safe_load((Path(__file__).resolve().parent / "config_graphs.yaml").read_text())
NEW_ARMS = list(CFG["arms"]["new"])                    # mse_dm, pearson_dm, mse_k32, pearson_k32
TIER = {a: v["tier"] for a, v in CFG["arms"]["new"].items()}
LEVELS = CA.LEVELS
GR, LAT, MOD, LOG, CL, PARTS = (HERE / x for x in ("graphs", "latents", "models", "logs", "clusters", "parts"))


def set_threads(n: int) -> None:
    CA.set_threads(n)


def replicate_ids():
    return CA.replicate_ids()


def draws():
    return [(t, d) for t in LEVELS for d in range(len(CA.CFG["design"]["thin_seeds"][t]))]


def graph_path(tag, d, arm):
    return GR / f"{tag}_d{d}_{arm}.npz"
