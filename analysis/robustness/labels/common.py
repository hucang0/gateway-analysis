"""Shared helpers for the label perturbations and the k x m parameter sweep (Methods, "Label and parameter
sensitivity"; Supplementary Fig. S11).

Imports the v2 library (``_lib.core``) as is.
"""
from __future__ import annotations

import os

N_THREADS = int(os.environ.get("GW_THREADS", "4"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP_LABELS = P.out("labels")
STEP_PARAMS = P.out("parameters")

from _lib.core import limit_threads  # noqa: E402

limit_threads(N_THREADS)

from _lib.core import data, score  # noqa: E402

DATASETS = {d["name"]: d for d in json.load(open(P.CONFIG / "datasets.json"))}

# boundary_index order is part of the seed scheme
FOCAL = [
    dict(id="wot_MET_IPS", dataset="wot_serum", a="MET", b="IPS"),
    dict(id="panc_PE_Alpha", dataset="pancreas", a="Pre-endocrine", b="Alpha"),
    dict(id="panc_PE_Beta", dataset="pancreas", a="Pre-endocrine", b="Beta"),
    dict(id="gast_APS_DE", dataset="gastrulation", a="Anterior Primitive Streak", b="Def. endoderm"),
]
LEVELS = [0.05, 0.10, 0.20]
SEEDS = list(range(10))
EXPECTED_N_GATEWAY = {"wot_MET_IPS": 66, "panc_PE_Alpha": 159, "panc_PE_Beta": 162, "gast_APS_DE": 1005}


def emb_path(dataset: str) -> Path:
    return P.original(DATASETS[dataset]["embedding"])


def label_key(dataset: str) -> str:
    return DATASETS[dataset]["label_key"]


def locked_params(**over) -> score.Gate1Params:
    L = yaml.safe_load(open(P.CONFIG / "gate1_locked.yaml"))
    d = {k: v for k, v in L["gate1"].items() if k in score.Gate1Params.__dataclass_fields__}
    d.update(over)
    return score.Gate1Params(**d)


def sha256(path, block=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class Rep:
    """A representation with its kNN at one k (query cell excluded)."""

    name: str
    Z: np.ndarray
    idx: np.ndarray
    dist: np.ndarray


def make_rep(name: str, Z: np.ndarray, k: int = 30) -> Rep:
    idx, dist = score.knn_graph(Z, k=k, n_jobs=N_THREADS)
    return Rep(name, np.asarray(Z, dtype=np.float32), idx, dist)


def load_frozen(dataset: str):
    p = str(emb_path(dataset))
    Z = data.read_obsm(p, "X_bmi_joint").astype(np.float32)
    labels = data.read_obs_column(p, label_key(dataset)).astype(str)
    return Z, labels


# ------------------------------------------------------------------ Interface test
def run_gate1(rep: Rep, labels, a, b, P: score.Gate1Params | None = None, seed: int = 0) -> score.Gate1Result:
    P = P or locked_params()
    if rep.idx.shape[1] != P.k:
        raise ValueError("rep kNN k differs from params.k")
    pre = score.Gate1Precomputed(rep.idx, labels, a, b, Z=rep.Z, n_perm=P.n_perm, seed=seed, perm_quantile=P.perm_quantile)
    return pre.evaluate(P, with_compositions=True)


def jaccard(x, y) -> float:
    x, y = set(map(int, x)), set(map(int, y))
    u = x | y
    return float(len(x & y) / len(u)) if u else np.nan


def gate1_row(res: score.Gate1Result, ref_cells=None) -> dict:
    s = res.summary()
    row = {k: s[k] for k in ("passed", "coherence_pass", "coh_J", "coh_rho_A", "coh_rho_B", "coh_J_null_q", "n_contact", "n_components", "n_gateway", "flagged_third_state")}
    if ref_cells is not None:
        row["jaccard_gw"] = jaccard(res.gateway_cells, ref_cells)
        row["n_overlap_gw"] = int(len(set(map(int, res.gateway_cells)) & set(map(int, ref_cells))))
    return row
