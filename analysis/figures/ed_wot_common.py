"""Shared readers for the WOT Extended Data figures (Extended Data Figs. 4, 5, 7 and 8). Read-only access to stored
outputs."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402

import style as S  # noqa: E402

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

V1 = P.original("analysis/exp/wot/results")
V1_OUT = P.out("original_analysis/wot") / "results"
EMB = {("bmi", c): V1 / f"wot_{c}/trained/embeddings.h5ad" for c in ("serum", "2i")}
EMB.update({("scvi", c): V1 / f"wot_scvi_{c}/trained/embeddings.h5ad" for c in ("serum", "2i")})
GW_DIR = {("bmi", c): V1 / f"gateway/wot_{c}/MET_IPS" for c in ("serum", "2i")}
GW_DIR.update({("scvi", c): V1 / f"gateway_scvi/wot_scvi_{c}/MET_IPS" for c in ("serum", "2i")})
COND_LABEL = {"serum": "Serum", "2i": "2i/LIF"}


def umap_and_labels(model: str, cond: str):
    """X_umap (stored in the embedding file) and the WOT major label (blank = MET, as in the original scripts)."""
    p = EMB[(model, cond)]
    with h5py.File(p, "r") as h:
        um = np.asarray(h["obsm"]["X_umap"][:], dtype=float)
    a = ad.read_h5ad(p, backed="r")
    try:
        major = np.asarray(a.obs["wot_major_simple"]).astype(str)
        names = np.asarray(a.obs_names).astype(str)
    finally:
        if a.file is not None:
            a.file.close()
    major = np.where((major == "") | (major == "nan"), "MET", major)
    return um, major, names


def original_set(model: str, cond: str):
    """Original percentile-selected gateway set and the diffused bridge score of that model (original outputs)."""
    d = GW_DIR[(model, cond)]
    return np.load(d / "is_gateway.npy").astype(bool), np.load(d / "bridge_diffused.npy").astype(float)


def umap_axis(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")


def fine_labels(model: str, cond: str):
    """obs wot_fine (the WOT annotation used by the original comparator figure; '' = unlabelled)."""
    a = ad.read_h5ad(EMB[(model, cond)], backed="r")
    try:
        return np.asarray(a.obs["wot_fine"]).astype(str)
    finally:
        if a.file is not None:
            a.file.close()
