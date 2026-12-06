"""Trainers of the dense PBMC variant (Methods, "BMI computation", last paragraph): the scVI baseline (`train_scvi`),
the dense BMI matrix (`compute_global_mi`) and BMI-scVI (`train_bmi_scvi`, model class BmiSCVIJoint of dense_model.py).
Used by the PBMC marker task (train.py, graphs.py, through train_worker.py and build_graphs.py). Settings
come from analysis/config/pbmc.yaml (blocks 'model' and 'bmi'). The public package re-implements the same quantities
in gateway/bmi_dense.py. Requires CuPy and a CUDA GPU (dense_bmi_cuda.py).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
import scvi
import yaml
from anndata import AnnData

# dense_model.py and dense_bmi_cuda.py (this folder)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dense_bmi_cuda import compute_binary_mi_gpu, compute_bmi_null_threshold
from dense_model import BmiSCVIJoint, set_deterministic_seed


def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def save_json(obj: dict, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def get_counts_matrix(adata: AnnData, layer: str = "counts") -> np.ndarray:
    X = adata.layers[layer] if layer in adata.layers else adata.X
    return X.toarray() if sp.issparse(X) else np.asarray(X)


def compute_global_mi(adata: AnnData, config: dict) -> Tuple[np.ndarray, dict]:
    """Dense cell x cell BMI matrix of `adata` (layer 'counts') with the null threshold applied.

    A gene is ON in a cell if its count exceeds tau, the bin_pct (30th) percentile of the positive counts. BMI values
    below the null_percentile (90th) of BMI on null_n_perm (20) column-permuted copies of the binary matrix are set to
    0, and the diagonal is 0. mi_alpha = 1 in pbmc.yaml, so the power transform is not applied.
    Returns (BMI, float32 n_cells x n_cells; report with tau, null threshold and the number of nonzero entries)."""
    bmi_cfg = config["bmi"]

    X = get_counts_matrix(adata)
    nz = X[X > 0]
    if nz.size == 0:
        raise RuntimeError("No nonzero counts for binarization")

    tau = float(np.percentile(nz, bmi_cfg["bin_pct"]))
    binary = (X > tau).astype(np.uint8)

    # Null threshold
    thr = float(compute_bmi_null_threshold(
        binary,
        n_permutations=int(bmi_cfg["null_n_perm"]),
        percentile=float(bmi_cfg["null_percentile"])
    ))

    # Compute MI
    mi_raw = compute_binary_mi_gpu(binary).astype(np.float32)
    mi = mi_raw.copy()
    mi[mi < thr] = 0.0
    np.fill_diagonal(mi, 0.0)

    # Alpha power transformation
    alpha = float(bmi_cfg["mi_alpha"])
    if alpha != 1.0:
        pos = mi > 0
        mi[pos] = np.power(mi[pos], alpha)
        np.fill_diagonal(mi, 0.0)

    report = {
        "bin_pct": bmi_cfg["bin_pct"],
        "tau": float(tau),
        "null_percentile": bmi_cfg["null_percentile"],
        "null_threshold": float(thr),
        "mi_alpha": alpha,
        "n_cells": int(mi.shape[0]),
        "nnz_offdiag": int(np.count_nonzero(mi)),
    }
    return mi, report


def train_scvi(adata: AnnData, config: dict, seed: int) -> scvi.model.SCVI:
    """Train the scVI baseline (scvi-tools SCVI with default likelihood; n_latent, n_hidden, n_layers, epochs and
    batch size from config['model']; seed `seed`)."""
    model_cfg = config["model"]

    set_deterministic_seed(seed)
    scvi.settings.seed = seed

    scvi.model.SCVI.setup_anndata(
        adata,
        layer="counts" if "counts" in adata.layers else None
    )

    model = scvi.model.SCVI(
        adata,
        n_latent=model_cfg["n_latent"],
        n_hidden=model_cfg["n_hidden"],
        n_layers=model_cfg["n_layers"],
    )

    accelerator = model_cfg["accelerator"]
    if accelerator == "gpu" and not torch.cuda.is_available():
        accelerator = "cpu"

    model.train(
        max_epochs=model_cfg["epochs"],
        accelerator=accelerator,
        devices=1,
        batch_size=model_cfg["batch_size"],
    )
    return model


def train_bmi_scvi(
    adata: AnnData,
    mi_full: np.ndarray,
    config: dict,
    seed: int
) -> BmiSCVIJoint:
    """Train BMI-scVI (BmiSCVIJoint) with the cell x cell matrix `mi_full` (rows in the order of adata).

    With bmi.row_norm true (pbmc.yaml) the softmax temperature is set to 0, so the minibatch weights are the BMI
    values divided by their row sums within the minibatch; Sinkhorn is off (sinkhorn_iters = 0). The graph arms of
    the marker task pass an MSE or Pearson graph as `mi_full`."""
    model_cfg = config["model"]
    bmi_cfg = config["bmi"]

    set_deterministic_seed(seed)
    scvi.settings.seed = seed

    BmiSCVIJoint.setup_anndata(
        adata,
        layer="counts" if "counts" in adata.layers else None
    )

    effective_temp = 0.0 if bmi_cfg["row_norm"] else bmi_cfg["softmax_temp"]

    model = BmiSCVIJoint(
        adata,
        mi_full=mi_full,
        n_latent=model_cfg["n_latent"],
        n_hidden=model_cfg["n_hidden"],
        n_layers=model_cfg["n_layers"],
        lambda_bmi=float(bmi_cfg["lambda_bmi"]),
        softmax_temp=float(effective_temp),
        sinkhorn_iters=0,
        sinkhorn_diag_suppress=True,
    )

    accelerator = model_cfg["accelerator"]
    if accelerator == "gpu" and not torch.cuda.is_available():
        accelerator = "cpu"

    model.train(
        max_epochs=model_cfg["epochs"],
        accelerator=accelerator,
        devices=1,
        batch_size=model_cfg["batch_size"],
    )
    return model
