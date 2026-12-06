"""Shared paths and loaders of the original WOT analysis (archive: analysis/exp/wot/scripts/_shared.py).

Only the parts used by the scripts in this folder are kept, unchanged: inputs (embeddings, original gateway sets, WOT
count matrices) are read from the archive of the original analysis under original_root (analysis/exp/wot/results/);
tables are written to work_dir/original_analysis/wot/results/derived/ (same layout as the original results folder).

The count matrices inputs/wot_{serum,2i}_full.h5ad hold the WOT tutorial matrix: their 'counts' layer is counts per
10,000 rounded to integers, not raw UMIs. RAW_PATHS is resolved at import, so importing this module fails when the
archive is absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402


EXP_DIR = P.original("analysis/exp/wot")
RESULTS_DIR = EXP_DIR / "results"
INPUT_DIR = RESULTS_DIR / "inputs"
OUT_DIR = P.out("original_analysis/wot")
FIG_DIR = OUT_DIR / "figures"
DERIVED_DIR = OUT_DIR / "results" / "derived"
MANIFEST_DIR = OUT_DIR / "manifests"
GATEWAY_DIRS = {
    "serum": RESULTS_DIR / "gateway" / "wot_serum" / "MET_IPS",
    "2i": RESULTS_DIR / "gateway" / "wot_2i" / "MET_IPS",
}
EMBEDDING_PATHS = {
    "serum": RESULTS_DIR / "wot_serum" / "trained" / "embeddings.h5ad",
    "2i": RESULTS_DIR / "wot_2i" / "trained" / "embeddings.h5ad",
}

FATE_COARSE_MAP = {
    "": "Unassigned",
    "MET": "MET",
    "IPS": "iPSC",
    "Epithelial": "Epithelial",
    "Neural": "Neural",
    "Stromal": "Stromal",
    "Trophoblast": "Trophoblast",
}


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def resolve_raw_path(condition: str) -> Path:
    local_full = INPUT_DIR / f"wot_{condition}_full.h5ad"
    if not local_full.exists():
        raise FileNotFoundError(
            f"Missing localized WOT raw input: {local_full}."
        )
    return local_full


RAW_PATHS = {condition: resolve_raw_path(condition) for condition in ("serum", "2i")}


def coarsen_fate(values: np.ndarray) -> np.ndarray:
    coarse = np.array([str(value).split(";")[0] if str(value) != "nan" else "" for value in values])
    return np.array([FATE_COARSE_MAP.get(label, label or "Unassigned") for label in coarse])


def load_condition(condition: str) -> dict:
    """Cell ids, day, coarse WOT fate, smoothed gateway score, top-percentile gateway set (is_gateway.npy) and its
    summary for one condition, in the cell order of the BMI-scVI embedding."""
    adata = ad.read_h5ad(EMBEDDING_PATHS[condition], backed="r")
    scores = np.load(GATEWAY_DIRS[condition] / "bridge_diffused.npy")
    is_gateway = np.load(GATEWAY_DIRS[condition] / "is_gateway.npy").astype(bool)
    summary = load_json(GATEWAY_DIRS[condition] / "summary.json")
    result = {
        "condition": condition,
        "cell_ids": np.array(adata.obs_names).astype(str),
        "day": np.array(adata.obs["day"]).astype(float),
        "fate": coarsen_fate(np.array(adata.obs["wot_fine"]).astype(str)),
        "scores": scores,
        "is_gateway": is_gateway,
        "threshold": float(summary["threshold"]),
        "summary": summary,
    }
    if len(result["cell_ids"]) != len(scores) or len(scores) != len(is_gateway):
        raise ValueError(f"Length mismatch in local {condition} inputs")
    adata.file.close()
    return result
