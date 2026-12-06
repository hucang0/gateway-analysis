"""BMI-scVI: scVI with a fixed BMI-weighted graph-Laplacian penalty on the latent samples.

Loss = scVI loss + lambda_bmi * sum_e w_e ||z_i - z_j||^2 / sum_e w_e over the BMI-graph edges e = (i, j)
with both cells in the minibatch. z is the reparameterised latent sample of the scvi-tools VAE
(``inference_outputs["z"]``), not the posterior mean. Edge weights: row-wise softmax of
softmax_alpha * w / softmax_temp over the active slots (w > 1e-9) of the BMI graph.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from anndata import AnnData
from scvi import REGISTRY_KEYS
from scvi.data import AnnDataManager
from scvi.data.fields import (
    CategoricalJointObsField,
    CategoricalObsField,
    LayerField,
    NumericalJointObsField,
    NumericalObsField,
)
from scvi.model.base import BaseModelClass, UnsupervisedTrainingMixin, VAEMixin
from scvi.module import VAE


class BmiVAE(VAE):
    """scVI ``VAE`` with the BMI graph penalty added to the loss.

    ``neighbors_idx``, ``neighbors_weight``: (n_cells, k) graph over all training cells, addressed
    through the ``_scvi_index`` registered by :meth:`BmiSCVI.setup_anndata`. ``softmax_temp`` <= 0
    uses the row-normalised raw weights instead of the softmax.
    """

    def __init__(
        self,
        n_input: int,
        n_batch: int,
        n_latent: int,
        neighbors_idx: np.ndarray,
        neighbors_weight: np.ndarray,
        lambda_bmi: float,
        softmax_temp: float,
        softmax_alpha: float,
        **kwargs,
    ):
        super().__init__(n_input=n_input, n_batch=n_batch, n_latent=n_latent, **kwargs)
        self.lambda_bmi = lambda_bmi

        self.register_buffer(
            "neighbors_idx",
            torch.as_tensor(neighbors_idx, dtype=torch.int32),
            persistent=False,
        )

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

    def _bmi_penalty_batch(self, z: torch.Tensor, batch_indices: torch.Tensor) -> torch.Tensor:
        # weighted mean squared latent distance over graph edges whose two cells are both in the minibatch
        if self.lambda_bmi == 0.0:
            return z.new_tensor(0.0)

        device = z.device
        idx = batch_indices.view(-1).long().to(device)
        batch_size = idx.shape[0]
        if batch_size == 0:
            return z.new_tensor(0.0)

        neigh_idx = self.neighbors_idx[idx].long()
        neigh_w = self.neighbors_weight[idx]

        n_global = self.neighbors_idx.shape[0]
        lut = torch.full((n_global,), -1, dtype=torch.long, device=device)
        lut[idx] = torch.arange(batch_size, device=device)
        local_pos = lut[neigh_idx]
        valid = (local_pos >= 0) & (neigh_w > 1e-9)

        if not valid.any():
            return z.new_tensor(0.0)

        src_local = torch.arange(batch_size, device=device).unsqueeze(1).expand_as(local_pos)
        src = src_local[valid]
        dst = local_pos[valid]
        w = neigh_w[valid]

        dist_sq = ((z[src] - z[dst]) ** 2).sum(dim=1)
        return torch.sum(w * dist_sq) / (w.sum() + 1e-8)

    def loss(self, tensors, inference_outputs, generative_outputs, kl_weight=1.0):
        """scVI loss plus lambda_bmi times the minibatch graph penalty (logged as ``bmi_penalty``)."""
        base = super().loss(
            tensors,
            inference_outputs,
            generative_outputs,
            kl_weight=kl_weight,
        )
        if self.lambda_bmi == 0.0:
            return base

        z = inference_outputs["z"]
        batch_indices = tensors[REGISTRY_KEYS.INDICES_KEY]
        bmi_pen = self._bmi_penalty_batch(z, batch_indices)
        return dataclasses.replace(
            base,
            loss=base.loss + self.lambda_bmi * bmi_pen,
            extra_metrics={**base.extra_metrics, "bmi_penalty": bmi_pen},
        )


class BmiSCVI(VAEMixin, UnsupervisedTrainingMixin, BaseModelClass):
    """scvi-tools model class around :class:`BmiVAE` (train with ``.train()``, latent with
    ``.get_latent_representation()``). The graph must cover every cell of ``adata`` in its row order."""

    def __init__(
        self,
        adata: AnnData,
        neighbors_idx: np.ndarray,
        neighbors_weight: np.ndarray,
        n_latent: int = 10,
        lambda_bmi: float = 1.0,
        softmax_temp: float = 1.0,
        softmax_alpha: float = 1.0,
        **model_kwargs,
    ):
        super().__init__(adata)
        self.module = BmiVAE(
            n_input=self.summary_stats["n_vars"],
            n_batch=self.summary_stats["n_batch"],
            n_latent=n_latent,
            neighbors_idx=neighbors_idx,
            neighbors_weight=neighbors_weight,
            lambda_bmi=lambda_bmi,
            softmax_temp=softmax_temp,
            softmax_alpha=softmax_alpha,
            **model_kwargs,
        )
        self.init_params_ = self._get_init_params(locals())

    @classmethod
    def setup_anndata(
        cls,
        adata: AnnData,
        layer: Optional[str] = None,
        batch_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Register the count layer, an optional batch column and the cell index ``_scvi_index``
        that maps minibatch cells to rows of the BMI graph."""
        if "_scvi_index" not in adata.obs:
            adata.obs["_scvi_index"] = np.arange(adata.n_obs).astype(int)
        if "_dummy_labels" not in adata.obs:
            adata.obs["_dummy_labels"] = pd.Categorical(["0"] * adata.n_obs)

        setup_method_args = cls._get_setup_method_args(**locals())
        fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
            CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, "_dummy_labels"),
            NumericalObsField(REGISTRY_KEYS.INDICES_KEY, "_scvi_index"),
            NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, None, required=False),
            CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, None),
            NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, None),
        ]
        adata_manager = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)
