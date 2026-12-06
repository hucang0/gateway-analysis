"""Graph builders of the MSE- and Pearson-graph arms (dm: per-cell BMI degree; k32: 32 nearest neighbours) and their
diagnostics; loaded as a module by graphs.py (Methods "Comparison of neighbor graphs"; Extended Data Fig. 8g).
Graphs depend only on the thinned half-A counts of the draw, not on the training seed.

Weights (config_graphs.yaml): MSE, d_i(1) / d_ij with d the mean squared difference of log-normalized expression and
d_i(1) the distance to the nearest partner; Pearson, max(r_ij, 0) / max_j r_ij. graphs.py uses the imports `legacy`
(dense_train.py) and `G` (_lib/core/graphs.py) through this module; the option --only is not used (graphs.py passes
--threads only).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--only", default=None, help="tag:d")
ARGS = ap.parse_args()
C.set_threads(ARGS.threads)

import hashlib
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml

torch.set_num_threads(ARGS.threads)
import dense_train as legacy  # noqa: E402
from _lib.core import graphs as G  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def features(counts):
    """log1p(CP10k) of the training genes, library over those genes only; dense float32 (cells x genes)."""
    X = sp.csr_matrix(counts, dtype=np.float32)
    return G.lognorm_dense(X, np.ones(X.shape[1], dtype=bool))


def similarity_full(F, metric):
    """Full n x n similarity in float64 on the GPU; returns (score where larger = more similar, raw values)."""
    Ft = torch.from_numpy(F.astype(np.float64)).cuda()
    n, g = Ft.shape
    if metric == "pearson":
        Ft = Ft - Ft.mean(1, keepdim=True)
        sd = Ft.pow(2).mean(1, keepdim=True).sqrt()
        sd[sd == 0] = 1.0
        Ft = Ft / sd
        V = (Ft @ Ft.T) / g                          # correlation
        score = V.clone()
    else:
        sq = Ft.pow(2).sum(1)
        V = (sq[:, None] + sq[None, :] - 2.0 * (Ft @ Ft.T)).clamp_min_(0.0) / g   # mean squared difference
        score = -V
    idx = torch.arange(n, device="cuda")
    score[idx, idx] = -float("inf")
    return score, V


def degree_matched(F, metric, deg):
    """For each cell i keep the deg[i] most similar cells (stable order: ties to lower index)."""
    score, V = similarity_full(F, metric)
    n = score.shape[0]
    order = torch.sort(score, dim=1, descending=True, stable=True).indices   # (n, n)
    del score
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(n, device="cuda").expand(n, n))
    keep = rank < torch.as_tensor(deg, device="cuda")[:, None]
    del rank
    Vk = V.cpu().numpy()
    keep = keep.cpu().numpy()
    first = order[:, 0].cpu().numpy()
    del order, V
    torch.cuda.empty_cache()
    if metric == "pearson":
        r = np.where(keep, np.maximum(Vk, 0.0), 0.0)
        mx = r.max(1, keepdims=True)
        mx[mx < 1e-12] = 1.0
        W = r / mx
        nonpos = int((keep & (Vk <= 0)).sum())
    else:
        eps = 1e-12
        d1 = Vk[np.arange(n), first][:, None]
        W = np.where(keep, (d1 + eps) / (Vk + eps), 0.0)
        nonpos = 0
    np.fill_diagonal(W, 0.0)
    return W.astype(np.float32), {"partners_with_nonpositive_r": nonpos}


def to_dense_knn(idx, w, n):
    """Dense n x n weight matrix from kNN indices and weights (n x k); weights <= 1e-9 and the diagonal set to 0."""
    S = np.zeros((n, n), dtype=np.float32)
    rows = np.repeat(np.arange(n), idx.shape[1])
    ww = w.reshape(-1).copy()
    ww[ww <= 1e-9] = 0.0
    S[rows, idx.reshape(-1)] = ww
    np.fill_diagonal(S, 0.0)
    return S


def save_graph(path, S):
    """Save S as CSR arrays in an .npz file; returns the SHA-256 of the file."""
    M = sp.csr_matrix(S)
    np.savez_compressed(path, data=M.data, indices=M.indices, indptr=M.indptr, shape=np.asarray(M.shape))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnostics(S, B, rare):
    """Descriptive: active partners, effective partners (row-normalised), Jaccard with BMI, CD8 weight share."""
    act = S > 0
    deg = act.sum(1)
    W = S / (S.sum(1, keepdims=True) + 1e-8)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(W > 0, W * np.log(W), 0.0).sum(1)
    eff = np.exp(ent)
    bact = B > 0
    inter = (act & bact).sum(1)
    union = (act | bact).sum(1)
    jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    cd8_share = W[rare][:, rare].sum(1)
    return {"active_mean": float(deg.mean()), "active_median": float(np.median(deg)),
            "active_min": int(deg.min()), "active_max": int(deg.max()), "cells_deg0": int((deg == 0).sum()),
            "eff_partners_median": float(np.median(eff)), "jaccard_with_bmi_mean": float(jac.mean()),
            "symmetric_fraction": float((act & act.T).sum() / max(act.sum(), 1)),
            "cd8_weight_share_mean": float(cd8_share.mean()), "cd8_chance": float(rare.mean())}
