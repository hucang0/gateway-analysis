"""Label-sensitivity analysis: overview, run order and shared helpers (Methods, "Label and parameter
sensitivity"; Extended Data Fig. 16, drawn by supplement/figures/figS11_labels_params.py).

The analysis asks how much the gateway cells and the held-out bell and valley genes of four focal boundaries
(``FOCAL``: WOT serum MET-iPSC, pancreas E15.5 Pre-endocrine-Alpha and Pre-endocrine-Beta, gastrulation
APS-DE) change when the annotation is perturbed. The perturbations (``perturb.py``) act on the boundary zone
Omega, the A and B cells with at least one A and one B neighbour among their k = 30 neighbours:

* uniform flip: 5, 10 or 20% of Omega drawn at random, A and B labels swapped (10 seeds per level);
* neighbour majority: the same cells take the majority label of their A/B neighbours;
* ranked flip: the cells of Omega with the highest s0 = min(c_A, c_B) / k are flipped;
* Leiden re-clustering of A u B, each cluster relabelled to its majority label (resolution 1 with
  10 seeds; resolutions 0.5 and 2 with seed 0).

Run order (all outputs under ``work_dir/labels``; 0.8 to 4.6 h per atlas):

1. ``python gate1_frozen.py``: every perturbation through the locked interface test on the full-depth
   BMI-scVI latent of the original analysis (``obsm['X_bmi_joint']``). Writes ``gate1_frozen_runs.csv``.
2. Count split and training-part representation of each atlas, in ``fold/<dataset>/``:
   ``python adopt_fold.py pancreas`` and ``python adopt_fold.py wot_serum`` reuse the count splits of
   ``nulls_and_fate/atlas_nulls/pancreas_split.py`` and ``heldout/wot/split_train.py`` (so these steps run
   after them); ``python train_fold.py gastrulation`` makes a new split and trains BMI-scVI on its training part.
3. ``python gate2.py <dataset>`` for pancreas, wot_serum and gastrulation: the perturbations (and the k x m
   sweep of ``robustness/parameters``) through the interface test on the training-part latent, then the program
   test (glmGamPoi) on the held-out test part of the counts. Writes ``gate2_runs_<dataset>.csv`` and the
   per-run gene calls in ``gate2/``.
4. ``python summarize.py``: Jaccard indices and bell-gene recall with seed-bootstrap intervals
   (``summary_gate1.csv``, ``summary_gate2.csv``, read by Extended Data Fig. 16) and the per-boundary
   verdict ``label_sensitivity_verdict.csv`` (read by ``evidence_table/scorecard.py``).

The unperturbed program-test table of the serum boundary (``gate2/wot_MET_IPS__none__table.csv``, sequencing
channel as batch covariate) is also the channel-adjusted count-split gene table of Fig. 4, Extended Data Fig. 11a
and result table R2. For a new dataset,
``gateway.label_sensitivity`` applies the same perturbations and seeds to any representation and labels.

This module holds the focal boundaries, perturbation levels and seeds, the dataset paths and the interface-test
helpers used by every step; it imports the analysis library ``_lib.core`` unchanged. The thread count is read
from the environment variable ``GW_THREADS`` (default 4).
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

# boundary_index order is part of the seed scheme (perturb._rng); do not reorder
FOCAL = [
    dict(id="wot_MET_IPS", dataset="wot_serum", a="MET", b="IPS"),
    dict(id="panc_PE_Alpha", dataset="pancreas", a="Pre-endocrine", b="Alpha"),
    dict(id="panc_PE_Beta", dataset="pancreas", a="Pre-endocrine", b="Beta"),
    dict(id="gast_APS_DE", dataset="gastrulation", a="Anterior Primitive Streak", b="Def. endoderm"),
]
LEVELS = [0.05, 0.10, 0.20]  # fraction of the boundary zone Omega that is relabelled
SEEDS = list(range(10))
# unperturbed gateway-cell counts on X_bmi_joint (as in gate1_calibration/boundaries27.csv); gate1_frozen.py stops on a mismatch
EXPECTED_N_GATEWAY = {"wot_MET_IPS": 66, "panc_PE_Alpha": 159, "panc_PE_Beta": 162, "gast_APS_DE": 1005}


def emb_path(dataset: str) -> Path:
    return P.original(DATASETS[dataset]["embedding"])


def label_key(dataset: str) -> str:
    return DATASETS[dataset]["label_key"]


def locked_params(**over) -> score.Gate1Params:
    """Locked interface-test profile (config/gate1_locked.yaml), with keyword overrides (k, m for the parameter sweep)."""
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
    """Full-depth BMI-scVI latent of the original analysis (``obsm['X_bmi_joint']``, cells x 10) and the published labels."""
    p = str(emb_path(dataset))
    Z = data.read_obsm(p, "X_bmi_joint").astype(np.float32)
    labels = data.read_obs_column(p, label_key(dataset)).astype(str)
    return Z, labels


# ------------------------------------------------------------------ Interface test
def run_gate1(rep: Rep, labels, a, b, P: score.Gate1Params | None = None, seed: int = 0) -> score.Gate1Result:
    """Interface test of A|B on the precomputed kNN of ``rep`` (locked profile unless ``P`` is given; ``P.k`` must match)."""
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
    """Summary row of one interface-test run; with ``ref_cells``, also the Jaccard index and overlap with that gateway set."""
    s = res.summary()
    row = {k: s[k] for k in ("passed", "coherence_pass", "coh_J", "coh_rho_A", "coh_rho_B", "coh_J_null_q", "n_contact", "n_components", "n_gateway", "flagged_third_state")}
    if ref_cells is not None:
        row["jaccard_gw"] = jaccard(res.gateway_cells, ref_cells)
        row["n_overlap_gw"] = int(len(set(map(int, res.gateway_cells)) & set(map(int, ref_cells))))
    return row
