"""Doublet filter for the interface test (evaluated during interface-test calibration; the locked profile uses none).

1. Simulate heterotypic A+B doublets: sum the UMIs of random (A cell, B cell) pairs and
   downsample each sum (binomial thinning) to a library size drawn from the observed
   library sizes of A u B. Use training-half counts in split designs.
2. Project the simulated doublets into the same representation as the real cells
   (``project`` callable: PCA ``transform``, scVI encoder, or the encoder of the trained BMI-scVI model).
3. pANN(i) = fraction of simulated doublets among the k nearest neighbours of real cell i
   in the merged set {all real cells} u {simulated doublets} (k = 30, self excluded).
   The number of simulated doublets is ``ratio`` x (n_A + n_B) (default 0.25, as
   DoubletFinder's pN = 0.25), at least ``min_n``.
4. The interface test removes contact cells with pANN above a fixed threshold (the locked profile uses no filter).

The evaluation of the filter (kept transition cells, removed doublets, contamination
before/after) is done by the step drivers, separately from the filter itself.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import sparse


def n_sim_doublets(n_a: int, n_b: int, ratio: float = 0.25, min_n: int = 200, max_n: int | None = 20000) -> int:
    n = max(int(round(ratio * (n_a + n_b))), min_n)
    return min(n, max_n) if max_n else n


def simulate_doublets(
    counts,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    n_doublets: int,
    seed: int = 0,
    lib_pool: np.ndarray | None = None,
    downsample: bool = True,
):
    """Return (doublet counts csr, parent pairs (n, 2)).

    ``lib_pool``: library sizes to sample targets from (default: totals of A u B cells).
    """
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(counts)
    ia = rng.choice(np.asarray(idx_a), size=n_doublets, replace=True)
    ib = rng.choice(np.asarray(idx_b), size=n_doublets, replace=True)
    D = (X[ia] + X[ib]).tocsr()
    D.data = D.data.astype(np.int64)
    if downsample:
        if lib_pool is None:
            lib_pool = np.asarray(X[np.concatenate([idx_a, idx_b])].sum(axis=1)).ravel()
        target = rng.choice(np.asarray(lib_pool), size=n_doublets, replace=True)
        lib = np.asarray(D.sum(axis=1)).ravel().astype(np.float64)
        p = np.minimum(1.0, target / np.maximum(lib, 1.0))
        prow = np.repeat(p, np.diff(D.indptr))
        D.data = rng.binomial(D.data, prow)
        D.eliminate_zeros()
    return D, np.column_stack([ia, ib])


def compute_pann(Z_real: np.ndarray, Z_dbl: np.ndarray, query: np.ndarray | None = None, k: int = 30, n_jobs: int = 6) -> np.ndarray:
    """pANN for real cells ``query`` (default all); returns an array of len(query)."""
    from sklearn.neighbors import NearestNeighbors

    Z_real = np.asarray(Z_real, dtype=np.float32)
    n_real = Z_real.shape[0]
    M = np.vstack([Z_real, np.asarray(Z_dbl, dtype=np.float32)])
    q = np.arange(n_real) if query is None else np.asarray(query)
    if q.size == 0:
        return np.zeros(0)
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=n_jobs).fit(M)
    _, idx = nn.kneighbors(Z_real[q])
    self_mask = idx == q[:, None]
    has_self = self_mask.any(axis=1)
    self_mask[~has_self, -1] = True
    idx = idx[~self_mask].reshape(q.size, k)
    return (idx >= n_real).mean(axis=1)


def pann_for_pair(
    counts,
    labels: np.ndarray,
    a: str,
    b: str,
    Z: np.ndarray,
    project: Callable[[sparse.csr_matrix], np.ndarray],
    query: np.ndarray | None = None,
    ratio: float = 0.25,
    k: int = 30,
    seed: int = 0,
    n_jobs: int = 6,
    lib_pool: np.ndarray | None = None,
    return_doublets: bool = False,
    downsample: bool = True,
    max_n: int | None = 20000,
):
    """Full filter pipeline for one pair. Returns pANN per cell (NaN outside ``query``).

    ``counts`` must have the same rows as ``Z`` (all real cells). ``downsample=False`` keeps the
    summed doublet library (Scrublet default; the 'depth' variant, evaluated during calibration as a
    deviation from the pre-specified downsampled variant).
    """
    lab = np.asarray(labels).astype(str)
    ia, ib = np.flatnonzero(lab == a), np.flatnonzero(lab == b)
    n_d = n_sim_doublets(ia.size, ib.size, ratio=ratio, max_n=max_n)
    D, parents = simulate_doublets(counts, ia, ib, n_d, seed=seed, lib_pool=lib_pool, downsample=downsample)
    Zd = project(D)
    q = np.arange(Z.shape[0]) if query is None else np.asarray(query)
    out = np.full(Z.shape[0], np.nan)
    out[q] = compute_pann(Z, Zd, q, k=k, n_jobs=n_jobs)
    if return_doublets:
        return out, Zd, D, parents
    return out
