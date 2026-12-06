"""T1/T2 scoring of one representation (`draw_context`, `score`), with the functions of cluster_markers.py and
common.py unchanged; imported by analyze.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_common as C

C.set_threads(1)

import json
import time
import warnings

import numpy as np
import pandas as pd

import cluster_markers as CM  # noqa: E402  (cluster_all, top_markers, RES, TOP; unchanged)

warnings.filterwarnings("ignore")
RES, TOP = CM.RES, CM.TOP
FIELDS = ["T1_f1", "T1_precision", "T1_recall", "matched_size", "matched_tp", "n_clusters", "T2_overlap", "T2_marker_f1"]


def draw_context(tag, d):
    """Inputs shared by all arms of one draw: cell names and CD8 mask of the thinned half A, its log-normalized
    expression over all .raw genes (AnnData), and the set of 50 half-B truth markers."""
    import anndata as ad
    split = C.CA.load_split()
    rows = C.CA.thinned_rows(tag, d, split)
    full = C.CA.load_full()
    X, genes = C.CA.raw_expression(full, rows)
    obs_names = np.asarray(full.obs_names)[rows]
    labels = full.obs[C.CA.LABEL_KEY].astype(str).to_numpy()[rows]
    del full
    expr = ad.AnnData(X=X, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=genes))
    truth = set(pd.read_csv(C.ALLCELL / "truth_markers_halfB.csv")["gene"].astype(str))
    assert len(truth) == TOP
    return obs_names, labels == C.CA.RARE, expr, truth


def score(arm, Z, rid, tag, d, s, obs_names, rare, expr, truth):
    """Cluster latent Z, match the CD8 cluster and score T1 and T2 at each resolution.

    Returns (clusters by resolution, T1/T2 rows, marker-list rows). Both marker lists have 50 genes, so the marker F1
    equals the overlap divided by 50."""
    cl = CM.cluster_all(Z, obs_names)
    rows, mrows = [], []
    for r in RES:
        m = C.CA.matched_cluster(cl[r], rare)
        mk = CM.top_markers(expr, cl[r] == m["cluster"])
        ov = len(truth.intersection(mk))
        rows.append({"rid": rid, "tag": tag, "retention": C.LEVELS[tag], "draw": d, "seed": s, "arm": arm,
                     "resolution": r, "T1_f1": m["f1"], "T1_precision": m["precision"], "T1_recall": m["recall"],
                     "matched_size": m["size"], "matched_tp": m["tp"], "n_clusters": m["n_clusters"],
                     "matched_label": m["cluster"], "T2_overlap": ov, "T2_marker_f1": ov / TOP,
                     "n_cells": len(rare), "n_cd8": int(rare.sum())})
        mrows.append({"rid": rid, "arm": arm, "resolution": r, "top50": ";".join(mk)})
    return cl, rows, mrows
