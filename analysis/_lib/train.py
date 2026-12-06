"""Training recipe of the original BMI-scVI atlas models (BMI graph on all genes, BmiSCVI on the HVG input, embeddings and UMAP)."""

from __future__ import annotations

import json
import os
import tempfile
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import torch
import umap
from scipy import sparse

from .constants import DEFAULT_TRAINING
from .bmi_model.bmi_sparse import compute_sparse_bmi_knn
from .bmi_model.model import BmiSCVI

@dataclass
class TrainConfig:
    """Settings of one BMI-scVI training run; defaults from ``constants.DEFAULT_TRAINING``.
    ``input_h5ad``: HVG counts (model input); ``bmi_input_h5ad``: all-gene counts of the same cells in
    the same order (BMI graph)."""

    dataset_name: str
    input_h5ad: Path
    bmi_input_h5ad: Path
    output_dir: Path
    n_latent: int = DEFAULT_TRAINING["n_latent"]
    n_hidden: int = DEFAULT_TRAINING["n_hidden"]
    n_layers: int = DEFAULT_TRAINING["n_layers"]
    epochs: int = DEFAULT_TRAINING["epochs"]
    batch_size: int = DEFAULT_TRAINING["batch_size"]
    learning_rate: float = DEFAULT_TRAINING["learning_rate"]
    early_stopping: bool = DEFAULT_TRAINING["early_stopping"]
    early_stopping_patience: int = DEFAULT_TRAINING["early_stopping_patience"]
    random_seed: int = DEFAULT_TRAINING["random_seed"]
    n_neighbors: int = DEFAULT_TRAINING["n_neighbors"]
    gene_det_lo: float = DEFAULT_TRAINING["gene_det_lo"]
    gene_det_hi: float = DEFAULT_TRAINING["gene_det_hi"]
    bmi_tau_absolute: int = DEFAULT_TRAINING["bmi_tau_absolute"]
    bmi_null_percentile: float = DEFAULT_TRAINING["bmi_null_percentile"]
    bmi_null_n_permutations: int = DEFAULT_TRAINING["bmi_null_n_permutations"]
    lambda_bmi: float = DEFAULT_TRAINING["lambda_bmi"]
    softmax_temp: float = DEFAULT_TRAINING["softmax_temp"]
    softmax_alpha: float = DEFAULT_TRAINING["softmax_alpha"]
    umap_n_neighbors: int = DEFAULT_TRAINING["umap_n_neighbors"]
    umap_min_dist: float = DEFAULT_TRAINING["umap_min_dist"]
    batch_key: str | None = None
    umap_method: str = "umap"
    require_gpu: bool = False
    accelerator: str = "auto"
    devices: str | int = "auto"


def set_deterministic_seed(seed: int) -> None:
    import scvi

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scvi.settings.seed = seed


def ensure_integer_counts(adata: ad.AnnData, layer: str = "counts") -> None:
    """Round the count layer in place if it is not integer. Only the first 200 cells are checked."""
    X = adata.layers.get(layer, adata.X)
    if sparse.issparse(X):
        sample = X[: min(200, X.shape[0])].toarray()
    else:
        sample = np.asarray(X[: min(200, X.shape[0])])
    if not np.allclose(sample, np.round(sample)):
        print("[train] WARNING: rounding non-integer counts in-place")
        if sparse.issparse(X):
            X = X.copy()
            X.data = np.round(X.data).astype(np.float32)
        else:
            X = np.round(X).astype(np.float32)
        if layer in adata.layers:
            adata.layers[layer] = X
        else:
            adata.X = X


def build_bmi_graph(adata_full: ad.AnnData, cfg: TrainConfig):
    """BMI graph on the all-gene counts with the recipe settings; returns (idx, w, report)."""
    X = adata_full.layers.get("counts", adata_full.X)
    return compute_sparse_bmi_knn(
        X,
        n_neighbors=cfg.n_neighbors,
        tau_absolute=cfg.bmi_tau_absolute,
        det_lo=cfg.gene_det_lo,
        det_hi=cfg.gene_det_hi,
        null_percentile=cfg.bmi_null_percentile,
        n_permutations=cfg.bmi_null_n_permutations,
        verbose=True,
    )


def compute_umap_coords(adata_out: ad.AnnData, cfg: TrainConfig) -> None:
    """2-D UMAP of ``obsm['X_bmi_joint']`` into ``obsm['X_umap']`` (umap-learn, or scanpy if requested)."""
    if cfg.umap_method == "scanpy":
        import scanpy as sc
        sc.pp.neighbors(adata_out, n_neighbors=cfg.umap_n_neighbors, use_rep="X_bmi_joint", random_state=cfg.random_seed)
        sc.tl.umap(adata_out, min_dist=cfg.umap_min_dist, random_state=cfg.random_seed)
        return
    reducer = umap.UMAP(
        n_neighbors=cfg.umap_n_neighbors,
        min_dist=cfg.umap_min_dist,
        n_components=2,
        random_state=cfg.random_seed,
    )
    adata_out.obsm["X_umap"] = reducer.fit_transform(adata_out.obsm["X_bmi_joint"])


def run_training(cfg: TrainConfig, force: bool = False) -> Path:
    """Build the BMI graph, train BmiSCVI and write <output_dir>/trained/embeddings.h5ad (all genes,
    ``obsm['X_bmi_joint']`` latent means, UMAP), the model under models/bmi_scvi, bmi_report.json and
    training_summary.json. Existing embeddings are reused unless ``force``. Returns the embeddings path."""
    if cfg.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("This training configuration requires a CUDA GPU")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = cfg.output_dir / "models" / "bmi_scvi"
    trained_dir = cfg.output_dir / "trained"
    trained_dir.mkdir(parents=True, exist_ok=True)
    emb_path = trained_dir / "embeddings.h5ad"

    if emb_path.exists() and not force:
        print(f"[train] Reusing existing embeddings: {emb_path}")
        return emb_path

    print(f"[train] Loading training input: {cfg.input_h5ad}")
    adata_hvg = ad.read_h5ad(cfg.input_h5ad)
    ensure_integer_counts(adata_hvg, layer="counts")

    print(f"[train] Loading BMI input: {cfg.bmi_input_h5ad}")
    adata_bmi = ad.read_h5ad(cfg.bmi_input_h5ad)
    ensure_integer_counts(adata_bmi, layer="counts")

    if adata_hvg.n_obs != adata_bmi.n_obs:
        raise ValueError(
            f"HVG and full inputs differ in cell count: {adata_hvg.n_obs} vs {adata_bmi.n_obs}"
        )

    set_deterministic_seed(cfg.random_seed)
    print(f"[train] Building BMI graph for {cfg.dataset_name}")
    t0 = time.time()
    neighbors_idx, neighbors_weight, bmi_report = build_bmi_graph(adata_bmi, cfg)
    print(f"[train] BMI graph ready in {time.time() - t0:.1f}s")

    BmiSCVI.setup_anndata(adata_hvg, layer="counts", batch_key=cfg.batch_key)
    model = BmiSCVI(
        adata_hvg,
        neighbors_idx=neighbors_idx,
        neighbors_weight=neighbors_weight,
        n_latent=cfg.n_latent,
        lambda_bmi=cfg.lambda_bmi,
        softmax_temp=cfg.softmax_temp,
        softmax_alpha=cfg.softmax_alpha,
        n_hidden=cfg.n_hidden,
        n_layers=cfg.n_layers,
    )

    print(
        f"[train] Training {cfg.dataset_name}: "
        f"epochs={cfg.epochs}, batch_size={cfg.batch_size}, lambda_bmi={cfg.lambda_bmi}"
    )
    t0 = time.time()
    model.train(
        max_epochs=cfg.epochs,
        accelerator="gpu" if torch.cuda.is_available() else cfg.accelerator,
        devices=1 if torch.cuda.is_available() else cfg.devices,
        batch_size=cfg.batch_size,
        plan_kwargs={"lr": cfg.learning_rate},
        early_stopping=cfg.early_stopping,
        early_stopping_patience=cfg.early_stopping_patience,
        check_val_every_n_epoch=5,
    )
    print(f"[train] Model fit in {time.time() - t0:.1f}s")

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_dir), overwrite=True)

    model.module.eval()
    adata_out = adata_bmi.copy()
    adata_out.obsm["X_bmi_joint"] = model.get_latent_representation()
    compute_umap_coords(adata_out, cfg)
    adata_out.write_h5ad(emb_path)

    with (trained_dir / "bmi_report.json").open("w") as handle:
        json.dump({k: v for k, v in bmi_report.items() if not isinstance(v, np.ndarray)}, handle, indent=2)
    with (trained_dir / "training_summary.json").open("w") as handle:
        json.dump(
            {
                "config": asdict(cfg) | {
                    "input_h5ad": str(cfg.input_h5ad),
                    "bmi_input_h5ad": str(cfg.bmi_input_h5ad),
                    "output_dir": str(cfg.output_dir),
                },
                "n_cells": adata_bmi.n_obs,
                "n_genes_total": adata_bmi.n_vars,
                "n_genes_hvg": adata_hvg.n_vars,
                "embeddings_path": str(emb_path),
            },
            handle,
            indent=2,
        )
    print(f"[train] Saved embeddings: {emb_path}")
    return emb_path
