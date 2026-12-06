"""Coherence of the discovery genes in held-out gateway cells.

1. The gene list (discovery genes) is fixed in the discovery unit (never on the held-out cells).
2. In the held-out unit, NB Pearson residuals are computed for the held-out gateway cells
   under the program-test model restricted to those cells: log mu = log L + b0 (+ S + G2M +
   batch), fitted with glmGamPoi (``de.run_glmgampoi_jobs(mode='residuals')``).
3. Statistic: mean pairwise Pearson correlation of the residuals of the discovery genes
   (genes with zero residual variance are dropped).
4. Null: ``n_null`` random gene sets matched gene-by-gene on mean-expression decile and
   detection decile (computed on the same cells), excluding the discovery genes.
5. One-sided p = (1 + #(null >= observed)) / (1 + n_null). Run with and without covariates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .de import DEConfig, run_glmgampoi_jobs


def mean_pairwise_corr(R: np.ndarray) -> float:
    """Mean of the upper-triangle Pearson correlations between the columns of R (cells x genes).
    Constant columns are dropped; NaN if fewer than two columns remain."""
    R = np.asarray(R, dtype=np.float64)
    sd = R.std(axis=0)
    R = R[:, sd > 0]
    if R.shape[1] < 2:
        return np.nan
    C = np.corrcoef(R, rowvar=False)
    iu = np.triu_indices_from(C, k=1)
    return float(np.nanmean(C[iu]))


def gene_stats(counts, cells: np.ndarray) -> pd.DataFrame:
    """Per-gene matching statistics on ``cells``: mean of median-depth-normalised counts and the
    fraction of cells with a non-zero count. Returns a DataFrame (genes x [mean, detect])."""
    X = sparse.csr_matrix(counts)[np.asarray(cells)]
    L = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    L[L == 0] = 1
    Xn = sparse.diags(np.median(L) / L) @ X
    return pd.DataFrame({"mean": np.asarray(Xn.mean(axis=0)).ravel(), "detect": np.asarray((X > 0).mean(axis=0)).ravel()})


def matched_gene_sets(stats: pd.DataFrame, frozen_idx: np.ndarray, n_sets: int = 1000, n_bins: int = 10, seed: int = 0, pool_idx: np.ndarray | None = None) -> list:
    """Gene-by-gene matched random sets (indices into ``stats``).

    Each discovery gene is replaced by a random pool gene from its own (mean decile, detection
    decile) bin; if that bin is empty, by any pool gene of the same mean decile, and if there is none,
    by any pool gene. Draws are independent per gene, so a set can contain a gene twice.
    Returns ``n_sets`` index arrays of length len(frozen_idx).
    """
    rng = np.random.default_rng(seed)
    st = stats.copy()
    st["mbin"] = pd.qcut(st["mean"].rank(method="first"), n_bins, labels=False)
    st["dbin"] = pd.qcut(st["detect"].rank(method="first"), n_bins, labels=False)
    frozen_idx = np.asarray(frozen_idx)
    pool = np.setdiff1d(np.arange(len(st)) if pool_idx is None else np.asarray(pool_idx), frozen_idx)
    pool_bins = {}
    for i in pool:
        pool_bins.setdefault((st["mbin"].iat[i], st["dbin"].iat[i]), []).append(i)
    pool_bins = {kk: np.array(v) for kk, v in pool_bins.items()}
    choices = []
    for g in frozen_idx:
        key = (st["mbin"].iat[g], st["dbin"].iat[g])
        cand = pool_bins.get(key)
        if cand is None or cand.size == 0:  # same mean bin, any detection bin; else the whole pool
            same_m = [v for kk, v in pool_bins.items() if kk[0] == key[0]]
            cand = np.concatenate(same_m) if same_m else pool
        choices.append(cand)
    sets = []
    for _ in range(n_sets):
        s = np.array([rng.choice(c) for c in choices])
        sets.append(s)
    return sets


def coherence_test(
    counts,
    gene_names,
    cells: np.ndarray,
    frozen_genes,
    covars: pd.DataFrame,
    with_covariates: bool = True,
    n_null: int = 1000,
    seed: int = 0,
    cfg: DEConfig | None = None,
    offset: str = "logL",
) -> dict:
    """Coherence of the discovery genes (``frozen_genes``) in held-out gateway cells. ``counts`` is
    cells x genes (rows aligned with ``covars``), ``cells`` the held-out gateway cells. ``offset``: "logL"
    (default), "poscounts" or "deconvolution" (computed on these cells); "excl_flank_markers" and
    "tmm_groups" need flanks and are not available for the residual model.

    Returns a dict with the observed statistic, the null array, p, gene and cell counts, the covariates
    used and the 95th percentile of the null. ``observed`` is NaN when fewer than two discovery genes
    have non-constant residuals; callers should treat p as undefined in that case."""
    cfg = cfg or DEConfig()
    cfg = DEConfig(**{**cfg.__dict__, "covariates": cfg.covariates if with_covariates else ()})
    gene_names = np.asarray(gene_names).astype(str)
    if offset in ("excl_flank_markers", "tmm_groups"):
        raise ValueError(f"{offset} needs flank groups and is undefined for the gateway-only residual model; use logL/poscounts/deconvolution")
    res = run_glmgampoi_jobs(counts, gene_names, covars, [{"cells": np.asarray(cells)}], cfg, mode="residuals", offset=offset)[0]
    tested = np.asarray(res.columns).astype(str)
    R = res.to_numpy()
    st_all = gene_stats(counts, cells)
    st_all.index = gene_names
    st = st_all.loc[tested].reset_index(drop=True)
    pos = {g: j for j, g in enumerate(tested)}
    frozen = [g for g in frozen_genes if g in pos]
    f_idx = np.array([pos[g] for g in frozen], dtype=int)
    obs = mean_pairwise_corr(R[:, f_idx])
    sets = matched_gene_sets(st, f_idx, n_sets=n_null, seed=seed)
    null = np.array([mean_pairwise_corr(R[:, s]) for s in sets])
    # one-sided permutation p; null sets with an undefined statistic (NaN) are not counted
    p = float((1 + np.sum(null >= obs)) / (1 + np.isfinite(null).sum()))
    return {
        "observed": obs,
        "null": null,
        "p": p,
        "n_frozen": len(list(frozen_genes)),
        "n_frozen_tested": int(f_idx.size),
        "n_cells": int(np.asarray(cells).size),
        "covariates_used": res.attrs.get("covariates_used", ""),
        "offset": offset,
        "null_q95": float(np.nanquantile(null, 0.95)),
    }
