"""Clustering and marker call of the PBMC marker task (all-cell HVG analysis; used unchanged by scoring.py):
`cluster_all` (exact 15-NN, Leiden at the configured resolutions) and `top_markers` (Wilcoxon top 50).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

C.set_threads(1)

import json
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RES = [C.CFG["clustering"]["resolutions"]["primary"]] + list(C.CFG["clustering"]["resolutions"]["secondary"])
TOP = C.CFG["markers"]["top_n"]


def cluster_all(Z, obs_names):
    """Leiden clusters of a latent Z (cells x dims) at each resolution of RES; returns {resolution: labels}.

    Exact 15-NN graph (sklearn transformer, Euclidean) with UMAP connectivities; Leiden (leidenalg) with fixed
    random_state, run to convergence (n_iterations = -1)."""
    import anndata as ad
    import scanpy as sc
    nb = C.CFG["clustering"]["neighbors"]
    ld = C.CFG["clustering"]["leiden"]
    a = ad.AnnData(obs=pd.DataFrame(index=obs_names))
    a.obsm["Z"] = np.asarray(Z, dtype=np.float32)
    sc.pp.neighbors(a, n_neighbors=nb["n_neighbors"], use_rep="Z", metric=nb["metric"], transformer=nb["transformer"],
                    method=nb["method"], random_state=nb["random_state"])
    out = {}
    for r in RES:
        sc.tl.leiden(a, resolution=r, flavor=ld["flavor"], random_state=ld["random_state"],
                     n_iterations=ld["n_iterations"], use_weights=ld["use_weights"], key_added="leiden")
        out[r] = a.obs["leiden"].astype(str).to_numpy()
    return out


def top_markers(expr_ad, mask):
    """Top TOP (50) Wilcoxon markers of the cells in `mask` against the other cells of `expr_ad` (log-normalized)."""
    import scanpy as sc
    expr_ad.obs["_g"] = pd.Categorical(np.where(mask, "matched", "rest"), categories=["matched", "rest"])
    sc.tl.rank_genes_groups(expr_ad, groupby="_g", groups=["matched"], reference="rest", method="wilcoxon",
                            use_raw=False, n_genes=None, tie_correct=False, corr_method="benjamini-hochberg")
    return [str(x) for x in expr_ad.uns["rank_genes_groups"]["names"]["matched"][:TOP]]
