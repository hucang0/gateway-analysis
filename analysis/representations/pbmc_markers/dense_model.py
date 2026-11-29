"""dense_model.py

scVI wrapper with BMI penalty (BMI-scVI, dense PBMC variant).

Key fix vs earlier Sinkhorn experiments:
- Avoid NaNs when diagonal suppression sets a 1x1 batch to -inf:
    if batch_size < 2, BMI penalty is defined as 0 and skipped.

Sinkhorn support is left in place (but can be disabled from b_models.py by passing sinkhorn_iters=0).
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from anndata import AnnData

from scvi import REGISTRY_KEYS
from scvi.data import AnnDataManager
from scvi.data.fields import (
    LayerField,
    CategoricalObsField,
    NumericalObsField,
    CategoricalJointObsField,
    NumericalJointObsField,
)
from scvi.model.base import BaseModelClass, VAEMixin, UnsupervisedTrainingMixin
from scvi.module import VAE
from scvi.module.base import LossOutput


def set_deterministic_seed(seed: int = 0) -> None:
    import scvi
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)


class BmiVAE(VAE):
    """VAE with BMI regularization using a global MI prior."""

    def __init__(
        self,
        n_input: int,
        n_batch: int,
        n_latent: int,
        mi_full: np.ndarray,
        lambda_bmi: float = 0.01,
        softmax_temp: float = 1.0,
        sinkhorn_iters: int = 0,
        sinkhorn_diag_suppress: bool = False,
        sinkhorn_eps: float = 1e-8,
        **kwargs,
    ):
        super().__init__(
            n_input=n_input,
            n_batch=n_batch,
            n_latent=n_latent,
            **kwargs,
        )

        self.lambda_bmi = float(lambda_bmi)
        self.softmax_temp = float(softmax_temp)

        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sinkhorn_diag_suppress = bool(sinkhorn_diag_suppress)
        self.sinkhorn_eps = float(sinkhorn_eps)

        mi_tensor = torch.as_tensor(mi_full, dtype=torch.float32)
        if mi_tensor.dim() != 2 or mi_tensor.shape[0] != mi_tensor.shape[1]:
            raise ValueError("mi_full must be a square (N, N) matrix.")
        self.register_buffer("mi_full", mi_tensor, persistent=False)

    @staticmethod
    def _sinkhorn_logspace(logits: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
        """Log-space Sinkhorn-Knopp. Entries at -inf stay forbidden (weight 0)."""
        forbid = torch.isneginf(logits)
        logQ = logits.clone()

        for _ in range(iters):
            logQ = logQ - torch.logsumexp(logQ, dim=1, keepdim=True)
            logQ = logQ - torch.logsumexp(logQ, dim=0, keepdim=True)

        W = torch.exp(logQ)
        W = torch.where(forbid, torch.zeros_like(W), W)

        if eps and eps > 0:
            W = torch.where(forbid, W, W.clamp_min(eps))

        # Safety
        W = torch.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
        return W

    def _make_weights(self, mi_batch: torch.Tensor) -> torch.Tensor:
        """Build weight matrix W from MI[B,B]."""
        if self.softmax_temp > 0:
            logits = mi_batch / self.softmax_temp
        else:
            scores = mi_batch.clamp_min(0.0)
            row_sum = scores.sum(dim=1, keepdim=True) + 1e-8
            return scores / row_sum

        if self.sinkhorn_diag_suppress:
            B = logits.shape[0]
            if B > 1:
                eye = torch.eye(B, device=logits.device, dtype=torch.bool)
                logits = logits.masked_fill(eye, float("-inf"))

        if self.sinkhorn_iters and self.sinkhorn_iters > 0:
            W = self._sinkhorn_logspace(logits, iters=self.sinkhorn_iters, eps=self.sinkhorn_eps)
            return W

        # Row-softmax (original)
        W = F.softmax(logits, dim=1)
        W = torch.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
        return W

    def _bmi_penalty_batch(self, z: torch.Tensor, batch_indices: torch.Tensor) -> torch.Tensor:
        """Compute BMI penalty for the current minibatch."""
        if self.lambda_bmi == 0.0:
            return z.new_tensor(0.0)

        idx = batch_indices.view(-1).to(z.device)
        B = int(idx.shape[0])
        # CRITICAL FIX: if B < 2, diagonal suppression can create all -inf logits; penalty should be 0 anyway.
        if B < 2:
            return z.new_tensor(0.0)

        mi_batch = self.mi_full[idx][:, idx]  # (B,B)
        W = self._make_weights(mi_batch)      # (B,B)

        dist_sq = (z.unsqueeze(1) - z.unsqueeze(0)).pow(2).sum(dim=2)  # (B,B)
        pen = torch.sum(W * dist_sq) / float(B)
        pen = torch.nan_to_num(pen, nan=0.0, posinf=0.0, neginf=0.0)
        return pen

    def loss(
        self,
        tensors,
        inference_outputs,
        generative_outputs,
        kl_weight: float = 1.0,
    ) -> LossOutput:
        base_loss = super().loss(tensors, inference_outputs, generative_outputs, kl_weight=kl_weight)
        if self.lambda_bmi == 0.0:
            return base_loss

        z_latent = inference_outputs.get("z", inference_outputs.get("qz_m"))
        batch_indices = tensors[REGISTRY_KEYS.INDICES_KEY]
        bmi_pen = self._bmi_penalty_batch(z_latent, batch_indices)

        new_total = base_loss.loss + self.lambda_bmi * bmi_pen
        extra = base_loss.extra_metrics.copy() if base_loss.extra_metrics else {}
        extra["bmi_penalty"] = bmi_pen
        extra["sinkhorn_iters"] = torch.tensor(float(self.sinkhorn_iters), device=z_latent.device)

        return dataclasses.replace(base_loss, loss=new_total, extra_metrics=extra)


class MySCVI(VAEMixin, UnsupervisedTrainingMixin, BaseModelClass):
    def __init__(self, adata: AnnData, n_latent: int = 10, **model_kwargs) -> None:
        super().__init__(adata)
        self.module = VAE(
            n_input=self.summary_stats["n_vars"],
            n_batch=self.summary_stats["n_batch"],
            n_latent=n_latent,
            **model_kwargs,
        )
        self._model_summary_string = f"MySCVI Model (n_latent={n_latent})"
        self.init_params_ = self._get_init_params(locals())

    @classmethod
    def setup_anndata(
        cls,
        adata: AnnData,
        batch_key: Optional[str] = None,
        layer: Optional[str] = None,
        **kwargs,
    ):
        setup_method_args = cls._get_setup_method_args(**locals())

        if "_scvi_index" not in adata.obs:
            adata.obs["_scvi_index"] = np.arange(adata.n_obs).astype(int)

        fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
            CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, None),
            NumericalObsField(REGISTRY_KEYS.INDICES_KEY, "_scvi_index"),
            NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, None, required=False),
            CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, None),
            NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, None),
        ]
        adata_manager = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)


class BmiSCVIJoint(MySCVI):
    """scVI wrapper that swaps in BmiVAE (global MI prior + BMI penalty)."""

    def __init__(
        self,
        adata: AnnData,
        mi_full: np.ndarray,
        n_latent: int = 10,
        lambda_bmi: float = 0.01,
        softmax_temp: float = 1.0,
        sinkhorn_iters: int = 0,
        sinkhorn_diag_suppress: bool = True,
        sinkhorn_eps: float = 1e-8,
        **model_kwargs,
    ) -> None:
        self.lambda_bmi = float(lambda_bmi)
        self.softmax_temp = float(softmax_temp)
        self.sinkhorn_iters = int(sinkhorn_iters)

        BaseModelClass.__init__(self, adata)
        n_input = self.summary_stats["n_vars"]
        n_batch = self.summary_stats["n_batch"]

        self.module = BmiVAE(
            n_input=n_input,
            n_batch=n_batch,
            n_latent=n_latent,
            mi_full=mi_full,
            lambda_bmi=lambda_bmi,
            softmax_temp=softmax_temp,
            sinkhorn_iters=sinkhorn_iters,
            sinkhorn_diag_suppress=sinkhorn_diag_suppress,
            sinkhorn_eps=sinkhorn_eps,
            **model_kwargs,
        )

        self._model_summary_string = (
            "BmiSCVIJoint (global MI) params:\n"
            f"  n_latent={n_latent}\n"
            f"  lambda_bmi={lambda_bmi}\n"
            f"  softmax_temp={softmax_temp}\n"
            f"  sinkhorn_iters={sinkhorn_iters}\n"
            f"  diag_suppress={sinkhorn_diag_suppress}\n"
        )
        self.init_params_ = self._get_init_params(locals())
