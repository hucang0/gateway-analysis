"""Dense BMI-scVI variant used for the PBMC benchmark.

The PBMC benchmark used an earlier dense implementation of the same quantities as
:mod:`gateway.bmi_scvi` (Methods, "BMI computation", last paragraph):

* BMI between **all** cell pairs, computed on the training genes (2,000 HVGs);
* a gene is ON in a cell if its count exceeds the 30th percentile of the positive counts
  (ON at >= 2 UMIs in this dataset);
* null: 20 column permutations of the binarised matrix (all cells), 90th-percentile threshold;
  BMI values below it are set to zero;
* no 32-neighbour cap: every pair above the threshold is a partner;
* weights normalised within each minibatch: for the minibatch B, W = BMI[B, B] / row sums, and the
  penalty sum_ij W_ij ||z_i - z_j||^2 is divided by the minibatch size; lambda_BMI = 4,000;
* scVI part: scvi-tools defaults (ZINB likelihood), n_latent 10, n_hidden 128, one layer,
  400 epochs, batch size 512, no early stopping.

:func:`train_scvi` trains the matching scVI baseline (same settings, lambda = 0).
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd
from scipy import sparse

PBMC_PROFILE = dict(n_latent=10, n_hidden=128, n_layers=1, max_epochs=400, batch_size=512)
PBMC_BMI = dict(bin_pct=30.0, null_n_perm=20, null_percentile=90.0, lambda_bmi=4000.0)


# ----------------------------------------------------------------------------- dense BMI matrix
def _gpu_available() -> bool:
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _mi_full(binary: np.ndarray, use_gpu: bool) -> np.ndarray:
    """All-pairs BMI of the rows of a 0/1 matrix (cells x genes), diagonal 0, float32."""
    if use_gpu:
        from ._bmi_cuda import compute_binary_mi_full

        mi = compute_binary_mi_full(binary)
        mi = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        from .graphs import bmi_dense_cpu

        mi = bmi_dense_cpu(binary)
    np.fill_diagonal(mi, 0.0)
    return mi.astype(np.float32)


def _permuted(binary: np.ndarray, rng) -> np.ndarray:
    """Copy of ``binary`` with each gene (column) shuffled independently across cells."""
    sh = binary.copy()
    for g in range(sh.shape[1]):
        rng.shuffle(sh[:, g])
    return sh


def null_threshold(binary: np.ndarray, n_perm: int = 20, percentile: float = 90.0, use_gpu: bool | None = None,
                   max_bytes: float = 4e9) -> float:
    """Percentile of BMI over all entries (diagonal included, as zeros) of ``n_perm`` matrices of
    column-permuted data (rng seed 0).

    Exact. When the pooled null values exceed ``max_bytes`` they are not held in memory: a first pass
    histograms them (2^24 bins on [-1e-3, 1]), a second pass regenerates the same permutations and
    keeps only the values of the bins holding the required order statistics.
    """
    use_gpu = _gpu_available() if use_gpu is None else use_gpu
    n = binary.shape[0]
    total = n_perm * n * n
    if total * 4 <= max_bytes:
        rng = np.random.default_rng(0)
        vals = np.concatenate([_mi_full(_permuted(binary, rng), use_gpu).ravel() for _ in range(n_perm)])
        return float(np.percentile(vals, percentile))
    lo_edge, hi_edge, K = -1e-3, 1.0, 1 << 24
    width = (hi_edge - lo_edge) / K

    def bins_of(v):
        return np.clip(((v.astype(np.float64) - lo_edge) / width).astype(np.int64), 0, K - 1)

    hist = np.zeros(K, dtype=np.int64)
    rng = np.random.default_rng(0)
    for _ in range(n_perm):
        hist += np.bincount(bins_of(_mi_full(_permuted(binary, rng), use_gpu).ravel()), minlength=K)
    # NumPy's linear percentile interpolates between the order statistics floor(h) and ceil(h)
    h = (total - 1) * percentile / 100.0
    ranks = sorted({int(np.floor(h)), int(np.ceil(h))})
    cum = np.cumsum(hist)
    target = {r: int(np.searchsorted(cum, r + 1)) for r in ranks}
    wanted = sorted(set(target.values()))
    kept = {b: [] for b in wanted}
    rng = np.random.default_rng(0)
    for _ in range(n_perm):
        v = _mi_full(_permuted(binary, rng), use_gpu).ravel()
        b = bins_of(v)
        for bb in wanted:
            kept[bb].append(v[b == bb])
    order_stat = {}
    for r, bb in target.items():
        vals = np.sort(np.concatenate(kept[bb]))
        before = int(cum[bb - 1]) if bb > 0 else 0
        order_stat[r] = float(vals[r - before])
    lo_r, hi_r = int(np.floor(h)), int(np.ceil(h))
    return order_stat[lo_r] + (h - lo_r) * (order_stat[hi_r] - order_stat[lo_r])


def dense_bmi_matrix(counts, bin_pct: float = 30.0, null_n_perm: int = 20, null_percentile: float = 90.0,
                     device: str = "auto") -> tuple[np.ndarray, dict]:
    """All-pairs BMI of the cells of ``counts`` (cells x training genes) with the null threshold applied."""
    use_gpu = _gpu_available() if device == "auto" else device == "gpu"
    X = sparse.csr_matrix(counts)
    nz = X.data[X.data > 0]
    if nz.size == 0:
        raise ValueError("no positive counts")
    tau = float(np.percentile(nz, bin_pct))  # ON = count above the bin_pct percentile of the positive counts
    binary = (X > tau).toarray().astype(np.uint8)
    t0 = time.time()
    thr = null_threshold(binary, null_n_perm, null_percentile, use_gpu=use_gpu)
    mi = _mi_full(binary, use_gpu)
    mi[mi < thr] = 0.0
    np.fill_diagonal(mi, 0.0)
    rep = {"tau": tau, "null_threshold": thr, "n_cells": int(mi.shape[0]), "n_genes": int(X.shape[1]),
           "median_partners": float(np.median((mi > 0).sum(1))), "seconds": round(time.time() - t0, 1),
           "device": "gpu" if use_gpu else "cpu"}
    return mi, rep


# ----------------------------------------------------------------------------- model
def _classes():
    """Build the model classes lazily so that importing gateway does not require scvi-tools."""
    import torch
    import torch.nn.functional as F
    from scvi import REGISTRY_KEYS
    from scvi.data import AnnDataManager
    from scvi.data.fields import (CategoricalJointObsField, CategoricalObsField, LayerField, NumericalJointObsField,
                                  NumericalObsField)
    from scvi.model.base import BaseModelClass, UnsupervisedTrainingMixin, VAEMixin
    from scvi.module import VAE

    class DenseBmiVAE(VAE):
        """VAE plus the minibatch penalty with weights from a dense cell x cell BMI matrix."""

        def __init__(self, n_input, n_batch, n_latent, mi_full, lambda_bmi=4000.0, softmax_temp=0.0, **kwargs):
            super().__init__(n_input=n_input, n_batch=n_batch, n_latent=n_latent, **kwargs)
            self.lambda_bmi = float(lambda_bmi)
            self.softmax_temp = float(softmax_temp)
            self.register_buffer("mi_full", torch.as_tensor(mi_full, dtype=torch.float32), persistent=False)

        def _weights(self, mi_b):
            if self.softmax_temp > 0:  # alternative weighting (softmax over minibatch partners, self excluded)
                logits = mi_b / self.softmax_temp
                if logits.shape[0] > 1:
                    eye = torch.eye(logits.shape[0], device=logits.device, dtype=torch.bool)
                    logits = logits.masked_fill(eye, float("-inf"))
                return torch.nan_to_num(F.softmax(logits, dim=1), nan=0.0, posinf=0.0, neginf=0.0)
            s = mi_b.clamp_min(0.0)
            return s / (s.sum(dim=1, keepdim=True) + 1e-8)

        def bmi_penalty(self, z, batch_indices):
            """sum_ij W_ij ||z_i - z_j||^2 / |B| over the minibatch B (``batch_indices``: cell indices)."""
            if self.lambda_bmi == 0.0:
                return z.new_tensor(0.0)
            idx = batch_indices.view(-1).to(z.device)
            B = int(idx.shape[0])
            if B < 2:
                return z.new_tensor(0.0)
            W = self._weights(self.mi_full[idx][:, idx])
            d2 = (z.unsqueeze(1) - z.unsqueeze(0)).pow(2).sum(dim=2)
            return torch.nan_to_num(torch.sum(W * d2) / float(B), nan=0.0, posinf=0.0, neginf=0.0)

        def loss(self, tensors, inference_outputs, generative_outputs, kl_weight: float = 1.0):
            base = super().loss(tensors, inference_outputs, generative_outputs, kl_weight=kl_weight)
            if self.lambda_bmi == 0.0:
                return base
            z = inference_outputs.get("z", inference_outputs.get("qz_m"))
            pen = self.bmi_penalty(z, tensors[REGISTRY_KEYS.INDICES_KEY])
            extra = dict(base.extra_metrics or {})
            extra["bmi_penalty"] = pen
            return dataclasses.replace(base, loss=base.loss + self.lambda_bmi * pen, extra_metrics=extra)

    class DenseBmiSCVI(VAEMixin, UnsupervisedTrainingMixin, BaseModelClass):
        """scvi-tools model wrapper for :class:`DenseBmiVAE`; cell indices are registered so that the
        penalty can look up the BMI rows of each minibatch."""

        def __init__(self, adata, mi_full, n_latent=10, lambda_bmi=4000.0, softmax_temp=0.0, **model_kwargs):
            super().__init__(adata)
            self.module = DenseBmiVAE(n_input=self.summary_stats["n_vars"], n_batch=self.summary_stats["n_batch"],
                                      n_latent=n_latent, mi_full=mi_full, lambda_bmi=lambda_bmi, softmax_temp=softmax_temp,
                                      **model_kwargs)
            self.init_params_ = self._get_init_params(locals())

        @classmethod
        def setup_anndata(cls, adata, batch_key=None, layer=None, **kwargs):
            setup_method_args = cls._get_setup_method_args(**locals())
            if "_scvi_index" not in adata.obs:
                adata.obs["_scvi_index"] = np.arange(adata.n_obs).astype(int)
            fields = [LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
                      CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
                      CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, None),
                      NumericalObsField(REGISTRY_KEYS.INDICES_KEY, "_scvi_index"),
                      NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, None, required=False),
                      CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, None),
                      NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, None)]
            mgr = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
            mgr.register_fields(adata, **kwargs)
            cls.register_manager(mgr)

    return DenseBmiVAE, DenseBmiSCVI


_CLASSES = None


def classes():
    """(DenseBmiVAE, DenseBmiSCVI), built on first use."""
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _classes()
    return _CLASSES


def _seed(seed: int) -> None:
    import scvi
    import torch

    scvi.settings.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)


def _adata(counts, var_names):
    import anndata as ad

    X = sparse.csr_matrix(counts, dtype=np.float32)
    a = ad.AnnData(X=X.copy(), obs=pd.DataFrame(index=[f"c{i}" for i in range(X.shape[0])]),
                   var=pd.DataFrame(index=pd.Index(np.asarray(var_names).astype(str))))
    a.layers["counts"] = X
    a.obs["_scvi_index"] = np.arange(a.n_obs, dtype=int)
    return a


def _latent(model) -> np.ndarray:
    """Posterior means of the training cells, computed on CPU in eval mode."""
    model.to_device("cpu")
    model.module.eval()
    return np.asarray(model.get_latent_representation(), dtype=np.float32)


def _train_kwargs(profile, accelerator, max_epochs):
    return dict(max_epochs=int(max_epochs or profile["max_epochs"]), accelerator=accelerator, devices=1,
                batch_size=profile["batch_size"], enable_progress_bar=False, enable_model_summary=False)


def train_scvi(counts, var_names, seed: int, profile: dict | None = None, accelerator: str = "auto",
               max_epochs: int | None = None) -> np.ndarray:
    """scVI baseline of the PBMC benchmark; returns the posterior means (eval mode, CPU)."""
    import scvi

    profile = profile or PBMC_PROFILE
    a = _adata(counts, var_names)
    _seed(seed)
    scvi.settings.dl_num_workers = 0
    scvi.model.SCVI.setup_anndata(a, layer="counts")
    m = scvi.model.SCVI(a, n_latent=profile["n_latent"], n_hidden=profile["n_hidden"], n_layers=profile["n_layers"])
    m.train(**_train_kwargs(profile, accelerator, max_epochs))
    return _latent(m)


def train_dense_bmi_scvi(counts, var_names, seed: int, mi_full: np.ndarray | None = None, profile: dict | None = None,
                         lambda_bmi: float | None = None, accelerator: str = "auto", max_epochs: int | None = None,
                         graph_device: str = "auto") -> tuple[np.ndarray, dict]:
    """Dense BMI-scVI of the PBMC benchmark. Returns (posterior means, BMI report)."""
    import scvi

    profile = profile or PBMC_PROFILE
    lam = PBMC_BMI["lambda_bmi"] if lambda_bmi is None else lambda_bmi
    rep = {}
    if mi_full is None:
        mi_full, rep = dense_bmi_matrix(counts, PBMC_BMI["bin_pct"], PBMC_BMI["null_n_perm"], PBMC_BMI["null_percentile"],
                                        device=graph_device)
    a = _adata(counts, var_names)
    _seed(seed)
    scvi.settings.dl_num_workers = 0
    _, DenseBmiSCVI = classes()
    DenseBmiSCVI.setup_anndata(a, layer="counts")
    m = DenseBmiSCVI(a, mi_full=mi_full, n_latent=profile["n_latent"], lambda_bmi=float(lam), softmax_temp=0.0,
                     n_hidden=profile["n_hidden"], n_layers=profile["n_layers"])
    m.train(**_train_kwargs(profile, accelerator, max_epochs))
    return _latent(m), rep
