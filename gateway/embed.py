"""Representations used in simulations and benchmarks (gateway analysis runs on any representation).

* :class:`PCAEmbedding`: library-size normalisation (1e4), log1p, z-score (clip 10), PCA (10 components);
  ``transform`` projects new cells with the fitted means, scales and loadings.
* :class:`ScviEmbedding`: plain scVI (scvi-tools; n_latent 10, NB likelihood).
* :func:`bmi_scvi_embedding`: BMI-scVI with the simulation profile.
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
    """PCA baseline: counts per 10,000, log1p, per-gene z-score clipped at +-10, PCA.

    ``fit(X)`` (cells x genes counts) stores the gene means, scales and loadings and the scores in
    ``Z_`` (cells x ``n_comps``); ``transform(X)`` applies them to new cells.
    """

    n_comps: int = 10
    target_sum: float = 1e4
    clip: float = 10.0
    seed: int = 0

    def fit(self, X):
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
        return self.pca_.transform(np.clip((L - self.mean_) / self.sd_, -self.clip, self.clip)).astype(np.float32)


class ScviEmbedding:
    """Plain scVI. ``fit(X)`` trains on counts; ``Z_`` holds the posterior means."""

    def __init__(self, n_latent=10, max_epochs=200, batch_size=512, seed=0, accelerator="auto", early_stopping=False,
                 n_hidden=128, n_layers=1):
        self.kw = dict(n_latent=n_latent, n_hidden=n_hidden, n_layers=n_layers)
        self.max_epochs, self.batch_size, self.seed = max_epochs, batch_size, seed
        self.accelerator, self.early_stopping = accelerator, early_stopping

    def fit(self, X):
        import scvi

        from .io import make_anndata

        scvi.settings.seed = self.seed
        scvi.settings.verbosity = 0
        scvi.settings.dl_num_workers = 0
        A = make_anndata(X, [f"g{j}" for j in range(X.shape[1])])
        scvi.model.SCVI.setup_anndata(A, layer="counts")
        self.model_ = scvi.model.SCVI(A, gene_likelihood="nb", **self.kw)
        self.model_.train(max_epochs=self.max_epochs, batch_size=self.batch_size, accelerator=self.accelerator, devices=1,
                          early_stopping=self.early_stopping, enable_progress_bar=False,
                          check_val_every_n_epoch=5 if self.early_stopping else None)
        self.model_.module.eval()
        self.Z_ = self.model_.get_latent_representation().astype(np.float32)
        self.epochs_ = len(self.model_.history["elbo_train"])
        return self


def bmi_scvi_embedding(X, seed: int = 0, lambda_bmi: float | None = None, accelerator: str = "auto") -> np.ndarray:
    """BMI-scVI on simulated counts (BMI graph on all genes; small profile; lambda_BMI = 300)."""
    from .bmi_scvi import fit_model, training_profile
    from .config import section
    from .graphs import bmi_graph

    lam = section("bmi_scvi")["lambda_bmi"]["simulation"] if lambda_bmi is None else lambda_bmi
    X = sparse.csr_matrix(X, dtype=np.float32)
    idx, w, _, _ = bmi_graph(X)
    model = fit_model(X, [f"g{j}" for j in range(X.shape[1])], idx, w, lam, training_profile("small"), seed=seed,
                      accelerator=accelerator)
    return model.get_latent_representation().astype(np.float32)
