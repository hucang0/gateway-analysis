"""Representations used by the analyses.

* :class:`PCAEmbedding`: depth-normalise (target 1e4), log1p, z-score (clip 10), PCA.
  ``transform`` projects new cells (e.g. simulated doublets) with the fitted gene means,
  scales and loadings.
* :func:`scvi_embedding`: a plain scVI model (scvi-tools 1.3.3); ``transform`` encodes new
  cells with the trained encoder (posterior mean).
* :class:`BmiCheckpointEncoder`: the encoder of a trained BMI-scVI model, loaded from the original
  ``model.pt``. Re-encoding real pancreas cells reproduces ``obsm['X_bmi_joint']`` to 3e-8, so
  simulated doublets are projected into the same latent space as the real cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


def _lognorm(X, target_sum=1e4):
    X = sparse.csr_matrix(X, dtype=np.float64)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    Xn = sparse.diags(target_sum / lib) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn


@dataclass
class PCAEmbedding:
    """PCA representation: log1p(CP10k), per-gene z-score clipped at +-clip, ``n_comps`` components."""

    n_comps: int = 10
    target_sum: float = 1e4
    clip: float = 10.0
    seed: int = 0

    def fit(self, X):
        """Fit on counts X (cells x genes); stores gene means, SDs, the PCA and ``Z_`` (n, n_comps)."""
        from sklearn.decomposition import PCA

        L = _lognorm(X, self.target_sum).toarray()
        self.mean_ = L.mean(axis=0)
        sd = L.std(axis=0)
        sd[sd == 0] = 1.0
        self.sd_ = sd
        S = np.clip((L - self.mean_) / self.sd_, -self.clip, self.clip)
        self.pca_ = PCA(n_components=self.n_comps, random_state=self.seed, svd_solver="randomized").fit(S)
        self.Z_ = self.pca_.transform(S).astype(np.float32)
        return self

    def transform(self, X) -> np.ndarray:
        L = _lognorm(X, self.target_sum).toarray()
        S = np.clip((L - self.mean_) / self.sd_, -self.clip, self.clip)
        return self.pca_.transform(S).astype(np.float32)


class ScviEmbedding:
    """Plain scVI (n_latent=10, NB likelihood). ``fit`` trains, ``Z_`` holds the latent means."""

    def __init__(self, n_latent=10, max_epochs=200, batch_size=512, seed=0, accelerator="auto", early_stopping=True, n_hidden=128, n_layers=1):
        self.kw = dict(n_latent=n_latent, n_hidden=n_hidden, n_layers=n_layers)
        self.max_epochs, self.batch_size, self.seed = max_epochs, batch_size, seed
        self.accelerator, self.early_stopping = accelerator, early_stopping

    def _adata(self, X):
        import anndata as ad

        A = ad.AnnData(X=sparse.csr_matrix(X, dtype=np.float32))
        A.layers["counts"] = A.X.copy()
        return A

    def fit(self, X):
        """Train scVI on counts X (cells x genes); stores the model, ``Z_`` (n, n_latent) and ``epochs_``."""
        import scvi

        scvi.settings.seed = self.seed
        scvi.settings.verbosity = 0
        A = self._adata(X)
        scvi.model.SCVI.setup_anndata(A, layer="counts")
        self.model_ = scvi.model.SCVI(A, gene_likelihood="nb", **self.kw)
        self.model_.train(
            max_epochs=self.max_epochs,
            batch_size=self.batch_size,
            accelerator=self.accelerator,
            devices=1,
            early_stopping=self.early_stopping,
            enable_progress_bar=False,
            check_val_every_n_epoch=5 if self.early_stopping else None,
        )
        self.model_.module.eval()
        self.Z_ = self.model_.get_latent_representation().astype(np.float32)
        self.epochs_ = len(self.model_.history["elbo_train"])
        return self

    def transform(self, X) -> np.ndarray:
        A = self._adata(X)
        return self.model_.get_latent_representation(A).astype(np.float32)


class BmiCheckpointEncoder:
    """Encoder of a saved BMI-scVI model.pt, evaluation mode, CPU.

    ``transform(counts, var_names)`` takes a cells x genes count matrix whose columns are
    named by ``var_names``; it reorders/selects the model's HVGs (missing genes are zeros
    and reported in ``self.missing_``) and returns the posterior means (n, n_latent).
    """

    def __init__(self, model_pt: str):
        import torch
        from scvi.module import VAE

        d = torch.load(model_pt, map_location="cpu", weights_only=False)
        self.var_names = np.asarray(d["var_names"]).astype(str)
        ip = d["attr_dict"]["init_params_"]
        kw = ip["kwargs"].get("model_kwargs", {})
        n_latent = ip["non_kwargs"]["n_latent"]
        n_batch = d["attr_dict"]["registry_"]["field_registries"]["batch"]["summary_stats"]["n_batch"]
        self.module = VAE(n_input=len(self.var_names), n_batch=n_batch, n_latent=n_latent, **kw)
        missing, _ = self.module.load_state_dict(d["model_state_dict"], strict=False)
        enc_missing = [m for m in missing if m.startswith("z_encoder")]
        if enc_missing:
            raise RuntimeError(f"encoder weights missing: {enc_missing[:5]}")
        self.module.eval()
        self.n_latent = n_latent

    def transform(self, counts, var_names, batch_size: int = 4096) -> np.ndarray:
        import torch

        var_names = np.asarray(var_names).astype(str)
        pos = {g: j for j, g in enumerate(var_names)}
        cols = np.array([pos.get(g, -1) for g in self.var_names])
        self.missing_ = int((cols < 0).sum())
        X = sparse.csr_matrix(counts)
        Xs = X[:, np.where(cols >= 0, cols, 0)].tocsc()
        if self.missing_:
            Xs = Xs.tolil()
            Xs[:, np.flatnonzero(cols < 0)] = 0
        Xs = sparse.csr_matrix(Xs, dtype=np.float32)
        out = []
        with torch.no_grad():
            for s in range(0, Xs.shape[0], batch_size):
                xb = torch.tensor(Xs[s : s + batch_size].toarray(), dtype=torch.float32)
                o = self.module.inference(xb, batch_index=torch.zeros(xb.shape[0], 1))
                out.append(o["qz"].loc.numpy())
        return np.concatenate(out, axis=0).astype(np.float32) if out else np.zeros((0, self.n_latent), np.float32)
