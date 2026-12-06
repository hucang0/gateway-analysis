"""BMI-scVI: scVI with a fixed BMI-weighted graph-Laplacian penalty on the latent space.

Objective (Methods, Equation for L):

    L = L_scVI + lambda_BMI * sum_{(i,j) in E_B} w_ij ||z_i - z_j||^2 / sum_{(i,j) in E_B} w_ij

* w_ij >= 0 are computed once, before training, from the BMI graph (:func:`gateway.graphs.bmi_graph`):
  for each cell the BMI values of its 32 retained neighbours are divided by their maximum,
  multiplied by alpha = 1.0, divided by T = 0.25 and passed through a softmax over those neighbours;
  neighbours below the null threshold get zero weight. The weights are fixed BMI coefficients and are
  not learned.
* E_B is the set of graph edges whose two cells both fall in the minibatch B; the penalty is
  normalised by the sum of their weights.
* lambda_BMI = 0 gives scVI with the same architecture and training profile.

:func:`train_bmi_scvi` implements the training recipe of the analyses in the paper: seurat_v3 HVGs
(span 0.3) on the counts, the BMI graph on all genes, then BMI-scVI on the HVG counts
(n_latent 10, learning rate 1e-3, at most 400 epochs, early stopping, seed 42; network sizes in
the locked profile). Training is GPU-backed for full-scale analyses; CPU works for small data.
"""

from __future__ import annotations

import dataclasses
import random
import time
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse

from .config import section


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, torch (CPU and CUDA) and scvi-tools."""
    import scvi
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scvi.settings.seed = seed


def _model_classes():
    """Build the model classes lazily so that importing gateway does not require scvi-tools."""
    import torch
    import torch.nn.functional as F
    from anndata import AnnData
    from scvi import REGISTRY_KEYS
    from scvi.data import AnnDataManager
    from scvi.data.fields import (CategoricalJointObsField, CategoricalObsField, LayerField, NumericalJointObsField,
                                  NumericalObsField)
    from scvi.model.base import BaseModelClass, UnsupervisedTrainingMixin, VAEMixin
    from scvi.module import VAE

    class BmiVAE(VAE):
        """scVI VAE plus the minibatch BMI penalty."""

        def __init__(self, n_input: int, n_batch: int, n_latent: int, neighbors_idx: np.ndarray, neighbors_weight: np.ndarray,
                     lambda_bmi: float, softmax_temp: float, softmax_alpha: float, **kwargs):
            super().__init__(n_input=n_input, n_batch=n_batch, n_latent=n_latent, **kwargs)
            self.lambda_bmi = lambda_bmi
            self.register_buffer("neighbors_idx", torch.as_tensor(neighbors_idx, dtype=torch.int32), persistent=False)
            w = torch.as_tensor(neighbors_weight, dtype=torch.float32)
            if softmax_temp > 0:
                logits = (softmax_alpha * w) / softmax_temp
                logits[w <= 1e-9] = float("-inf")
                w = F.softmax(logits, dim=1)
                nan_rows = torch.isnan(w).any(dim=1)
                if nan_rows.any():
                    w[nan_rows] = 0.0
            else:
                w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
            self.register_buffer("neighbors_weight", w, persistent=False)

        def bmi_penalty(self, z, batch_indices):
            """Weighted mean of ||z_i - z_j||^2 over graph edges with both cells in the minibatch."""
            if self.lambda_bmi == 0.0:
                return z.new_tensor(0.0)
            device = z.device
            idx = batch_indices.view(-1).long().to(device)
            bsz = idx.shape[0]
            if bsz == 0:
                return z.new_tensor(0.0)
            neigh_idx = self.neighbors_idx[idx].long()
            neigh_w = self.neighbors_weight[idx]
            # global cell index -> position in the minibatch (-1: not in the minibatch)
            lut = torch.full((self.neighbors_idx.shape[0],), -1, dtype=torch.long, device=device)
            lut[idx] = torch.arange(bsz, device=device)
            local = lut[neigh_idx]
            valid = (local >= 0) & (neigh_w > 1e-9)
            if not valid.any():
                return z.new_tensor(0.0)
            src = torch.arange(bsz, device=device).unsqueeze(1).expand_as(local)[valid]
            dst = local[valid]
            w = neigh_w[valid]
            d2 = ((z[src] - z[dst]) ** 2).sum(dim=1)
            return torch.sum(w * d2) / (w.sum() + 1e-8)

        def loss(self, tensors, inference_outputs, generative_outputs, kl_weight=1.0):
            base = super().loss(tensors, inference_outputs, generative_outputs, kl_weight=kl_weight)
            if self.lambda_bmi == 0.0:
                return base
            pen = self.bmi_penalty(inference_outputs["z"], tensors[REGISTRY_KEYS.INDICES_KEY])
            return dataclasses.replace(base, loss=base.loss + self.lambda_bmi * pen,
                                       extra_metrics={**base.extra_metrics, "bmi_penalty": pen})

    class BmiSCVI(VAEMixin, UnsupervisedTrainingMixin, BaseModelClass):
        """scvi-tools model wrapper for :class:`BmiVAE`."""

        def __init__(self, adata: AnnData, neighbors_idx: np.ndarray, neighbors_weight: np.ndarray, n_latent: int = 10,
                     lambda_bmi: float = 1.0, softmax_temp: float = 0.25, softmax_alpha: float = 1.0, **model_kwargs):
            super().__init__(adata)
            self.module = BmiVAE(n_input=self.summary_stats["n_vars"], n_batch=self.summary_stats["n_batch"], n_latent=n_latent,
                                 neighbors_idx=neighbors_idx, neighbors_weight=neighbors_weight, lambda_bmi=lambda_bmi,
                                 softmax_temp=softmax_temp, softmax_alpha=softmax_alpha, **model_kwargs)
            self.init_params_ = self._get_init_params(locals())

        @classmethod
        def setup_anndata(cls, adata: AnnData, layer: Optional[str] = None, batch_key: Optional[str] = None, **kwargs) -> None:
            if "_scvi_index" not in adata.obs:
                adata.obs["_scvi_index"] = np.arange(adata.n_obs).astype(int)
            if "_dummy_labels" not in adata.obs:
                adata.obs["_dummy_labels"] = pd.Categorical(["0"] * adata.n_obs)
            setup_method_args = cls._get_setup_method_args(**locals())
            fields = [LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
                      CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
                      CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, "_dummy_labels"),
                      NumericalObsField(REGISTRY_KEYS.INDICES_KEY, "_scvi_index"),
                      NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, None, required=False),
                      CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, None),
                      NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, None)]
            mgr = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
            mgr.register_fields(adata, **kwargs)
            cls.register_manager(mgr)

    return BmiVAE, BmiSCVI


_CLASSES = None


def classes():
    """(BmiVAE, BmiSCVI), built on first use."""
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _model_classes()
    return _CLASSES


def __getattr__(name):  # BmiVAE / BmiSCVI on first use
    if name in ("BmiVAE", "BmiSCVI"):
        return dict(zip(("BmiVAE", "BmiSCVI"), classes()))[name]
    raise AttributeError(name)


def training_profile(kind: str = "small") -> dict:
    """Training settings: ``"atlas"`` (WOT, gastrulation, kidney) or ``"small"`` (pancreas, simulations)."""
    cfg = section("bmi_scvi")
    prof = dict(cfg["profiles"][kind])
    prof.update(n_latent=cfg["n_latent"], learning_rate=cfg["learning_rate"], max_epochs=cfg["max_epochs"])
    return prof


def select_hvgs(counts, var_names, n_top: int, batch=None) -> np.ndarray:
    """scanpy seurat_v3 HVGs (span 0.3) on raw counts; batch-aware when ``batch`` is given."""
    import anndata as ad
    import scanpy as sc

    var_names = np.asarray(var_names).astype(str)
    obs = pd.DataFrame(index=np.arange(counts.shape[0]).astype(str))
    if batch is not None:
        obs["batch"] = np.asarray(batch).astype(str)
    A = ad.AnnData(X=sparse.csr_matrix(counts, dtype=np.float32), obs=obs)
    A.var_names = pd.Index(var_names)
    A.layers["counts"] = A.X
    kw = dict(n_top_genes=n_top, flavor="seurat_v3", layer="counts", span=0.3)
    if batch is not None:
        kw["batch_key"] = "batch"
    sc.pp.highly_variable_genes(A, **kw)
    return var_names[A.var["highly_variable"].to_numpy()]


def fit_model(counts_hvg, hvg_names, idx, w, lambda_bmi: float, profile: dict, seed: int = 42, batch=None,
              accelerator: str = "auto", early_stopping: bool = True):
    """Train BMI-scVI on HVG counts with a precomputed graph (``idx``, raw ``w``). Returns the model."""
    import scvi

    from .io import make_anndata

    obs = pd.DataFrame(index=np.arange(counts_hvg.shape[0]).astype(str))
    if batch is not None:
        obs["batch"] = np.asarray(batch).astype(str)
    adata = make_anndata(counts_hvg, hvg_names, obs)
    scvi.settings.dl_num_workers = 0
    set_seed(seed)
    _, BmiSCVI = classes()
    BmiSCVI.setup_anndata(adata, layer="counts", batch_key="batch" if batch is not None else None)
    cfg = section("bmi")
    model = BmiSCVI(adata, neighbors_idx=idx, neighbors_weight=w, n_latent=profile["n_latent"], lambda_bmi=float(lambda_bmi),
                    softmax_temp=cfg["softmax_temp"], softmax_alpha=cfg["softmax_alpha"], n_hidden=profile["n_hidden"],
                    n_layers=profile["n_layers"])
    kw = dict(max_epochs=profile["max_epochs"], accelerator=accelerator, devices=1, batch_size=profile["batch_size"],
              plan_kwargs={"lr": profile["learning_rate"]}, enable_progress_bar=False, enable_model_summary=False)
    if early_stopping:
        kw.update(early_stopping=True, early_stopping_patience=profile["early_stopping_patience"], check_val_every_n_epoch=5)
    model.train(**kw)
    model.module.eval()
    return model


def train_bmi_scvi(counts, var_names, n_hvg: int, lambda_bmi: float, profile: dict | str = "small", seed: int = 42, batch=None,
                   exclude_genes=(), tau_umi: int | None = None, accelerator: str = "auto", graph_device: str = "auto",
                   max_gpu_gb: float = 20.0, return_model: bool = False) -> dict:
    """Full recipe: (genes in ``exclude_genes`` removed first) -> seurat_v3 HVGs -> BMI graph on all
    remaining genes -> BMI-scVI on the HVG counts. Returns dict(Z, hvg, graph_report, epochs, seconds)."""
    if isinstance(profile, str):
        profile = training_profile(profile)
    var_names = np.asarray(var_names).astype(str)
    keep = ~np.isin(var_names, list(exclude_genes))
    Xk = sparse.csr_matrix(counts)[:, np.flatnonzero(keep)].astype(np.float32).tocsr()
    var_k = var_names[keep]
    hvg = select_hvgs(Xk, var_k, n_hvg, batch=batch)
    set_seed(seed)
    from .graphs import bmi_graph

    t0 = time.time()
    idx, w, rep, _ = bmi_graph(Xk, tau_umi=tau_umi, device=graph_device, max_gpu_gb=max_gpu_gb)
    t_graph = time.time() - t0
    pos = {g: j for j, g in enumerate(var_k)}
    Xh = Xk[:, np.array([pos[g] for g in hvg])].tocsr()
    t0 = time.time()
    model = fit_model(Xh, hvg, idx, w, lambda_bmi, profile, seed=seed, batch=batch, accelerator=accelerator)
    Z = model.get_latent_representation().astype(np.float32)
    out = dict(Z=Z, hvg=hvg, graph_report=rep, graph_seconds=round(t_graph, 1), fit_seconds=round(time.time() - t0, 1),
               epochs=int(len(model.history["elbo_train"])), n_excluded=int((~keep).sum()), lambda_bmi=float(lambda_bmi),
               profile=profile, seed=seed)
    if return_model:
        out["model"] = model
    else:
        del model
    return out


def encode(model, counts, var_names, batch_size: int = 4096) -> np.ndarray:
    """Posterior means of new cells (e.g. a held-out unit) under a trained model; the model's genes are
    taken from ``counts`` by name (missing genes are zeros)."""
    import torch

    var_names = np.asarray(var_names).astype(str)
    genes = np.asarray(model.adata.var_names).astype(str)
    pos = {g: j for j, g in enumerate(var_names)}
    cols = np.array([pos.get(g, -1) for g in genes])
    X = sparse.csr_matrix(counts, dtype=np.float32)
    Xs = X[:, np.where(cols >= 0, cols, 0)].tolil()
    if (cols < 0).any():
        Xs[:, np.flatnonzero(cols < 0)] = 0
    Xs = sparse.csr_matrix(Xs, dtype=np.float32)
    m = model.module
    m.eval()
    dev = next(m.parameters()).device
    out = []
    with torch.no_grad():
        for s in range(0, Xs.shape[0], batch_size):
            xb = torch.tensor(Xs[s:s + batch_size].toarray(), dtype=torch.float32, device=dev)
            # batch index 0 for every cell: the scVI encoder does not use the batch covariate by default
            o = m.inference(xb, batch_index=torch.zeros(xb.shape[0], 1, device=dev))
            out.append(o["qz"].loc.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)
