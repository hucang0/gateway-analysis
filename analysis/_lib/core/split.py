"""Negative-binomial count splitting (count-split set: one fold selects the cells, the other is tested).

For two folds: X_train | X ~ BetaBinomial(X, eps * theta_g, (1 - eps) * theta_g) and
X_test = X - X_train (Neufeld et al., arXiv:2307.12985; R package ``countsplit``, which uses
the equivalent Dirichlet-multinomial). If X ~ NB(mu, theta) then
X_train ~ NB(eps * mu, eps * theta), X_test ~ NB((1 - eps) * mu, (1 - eps) * theta), and the
folds are independent, provided theta_g is right. theta = inf gives binomial (Poisson) thinning,
which is NOT used for overdispersed data.

Overdispersion (``estimate_theta``): a simple sctransform-style estimator, documented here.
1. mu_ig = L_i * p_g with L_i the cell total and p_g = sum_i x_ig / sum_i L_i.
2. Gene-wise method of moments: theta_g = sum_i mu_ig^2 / (sum_i (x_ig - mu_ig)^2 - sum_i mu_ig);
   non-positive excess variance gives theta_max.
3. Regularisation as in sctransform: LOWESS (frac 0.3) of log theta_g on log mean_g over
   genes with mean >= min_mean, evaluated for every gene; clipped to [theta_min, theta_max].
``estimate_theta_sctransform_r`` calls R ``sctransform::vst`` (glmGamPoi method) instead.

The split is drawn with NumPy for the non-zero entries of a sparse matrix only. The reported analyses
use eps = 0.5 (config/split_choice.yaml).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import io as spio
from scipy import sparse

from .. import paths as _paths

# Rscript executable: paths.yaml ``rscript`` (or GATEWAY_RSCRIPT); GW_RSCRIPT, if set, takes precedence.
RSCRIPT = os.environ.get("GW_RSCRIPT", _paths.RSCRIPT)


def library_sizes(X) -> np.ndarray:
    return np.asarray(sparse.csr_matrix(X).sum(axis=1)).ravel().astype(np.float64)


def theta_mom(X, lib: np.ndarray | None = None, theta_max: float = 1e4) -> tuple[np.ndarray, np.ndarray]:
    """Gene-wise method-of-moments theta under mu_ig = L_i p_g. Returns (theta, gene mean)."""
    X = sparse.csr_matrix(X, dtype=np.float64)
    L = library_sizes(X) if lib is None else np.asarray(lib, dtype=np.float64)
    p = np.asarray(X.sum(axis=0)).ravel() / L.sum()
    sum_mu = L.sum() * p
    sum_mu2 = (L**2).sum() * p**2
    # sum (x - mu)^2 = sum x^2 - 2 sum x mu + sum mu^2
    X2 = X.multiply(X)
    sum_x2 = np.asarray(X2.sum(axis=0)).ravel()
    sum_xmu = np.asarray(X.T @ L).ravel() * p
    ss = sum_x2 - 2 * sum_xmu + sum_mu2
    excess = ss - sum_mu
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.where(excess > 0, sum_mu2 / excess, theta_max)
    theta = np.clip(np.nan_to_num(theta, nan=theta_max, posinf=theta_max), 1e-3, theta_max)
    gmean = np.asarray(X.mean(axis=0)).ravel()
    return theta, gmean


def estimate_theta(X, lib: np.ndarray | None = None, theta_min: float = 0.01, theta_max: float = 1e4, frac: float = 0.3, min_mean: float = 1e-3, regularize: bool = True) -> np.ndarray:
    """sctransform-style regularised theta (see module docstring)."""
    theta, gmean = theta_mom(X, lib=lib, theta_max=theta_max)
    if not regularize:
        return np.clip(theta, theta_min, theta_max)
    from statsmodels.nonparametric.smoothers_lowess import lowess

    ok = (gmean >= min_mean) & (theta < theta_max)
    out = np.full_like(theta, theta_max)
    if ok.sum() < 10:
        return np.clip(theta, theta_min, theta_max)
    x = np.log(gmean[ok])
    y = np.log(theta[ok])
    fit = lowess(y, x, frac=frac, return_sorted=True)
    xs, ys = fit[:, 0], fit[:, 1]
    xs, uniq = np.unique(xs, return_index=True)
    ys = ys[uniq]
    has = gmean > 0
    out[has] = np.exp(np.interp(np.log(gmean[has]), xs, ys))
    return np.clip(out, theta_min, theta_max)


def estimate_theta_sctransform_r(X, n_threads: int = 1, timeout: int = 3600) -> np.ndarray:
    """theta from R sctransform::vst(method = 'glmGamPoi') (regularised), genes with no fit -> 1e4."""
    X = sparse.csr_matrix(X)
    with tempfile.TemporaryDirectory(prefix="gw_sct_") as td:
        td = Path(td)
        spio.mmwrite(str(td / "X.mtx"), X.T.tocoo())  # genes x cells
        script = td / "sct.R"
        script.write_text(
            """
suppressMessages({library(Matrix); library(sctransform)})
a <- commandArgs(TRUE)
Y <- as(readMM(file.path(a[1], 'X.mtx')), 'CsparseMatrix')
rownames(Y) <- paste0('g', seq_len(nrow(Y))); colnames(Y) <- paste0('c', seq_len(ncol(Y)))
v <- vst(Y, method = 'glmGamPoi', verbosity = 0, return_cell_attr = FALSE, residual_type = 'none', min_cells = 1)
th <- rep(1e4, nrow(Y)); names(th) <- rownames(Y)
th[rownames(v$model_pars_fit)] <- v$model_pars_fit[, 'theta']
write.csv(data.frame(theta = th), file.path(a[1], 'theta.csv'), row.names = FALSE)
"""
        )
        env = _r_env(n_threads)
        subprocess.run([RSCRIPT, str(script), str(td)], check=True, capture_output=True, env=env, timeout=timeout)
        import pandas as pd

        return pd.read_csv(td / "theta.csv")["theta"].to_numpy()


def nb_countsplit(X, eps: float = 0.5, theta: np.ndarray | float | None = None, seed: int = 0):
    """Two-fold NB count split. Returns (X_train, X_test) as int CSR matrices.

    ``theta``: per-gene NB size (array of n_genes), a scalar, or None (estimate_theta(X)).
    ``np.inf`` gives binomial thinning.
    """
    if not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    X = sparse.csr_matrix(X)
    X.sum_duplicates()
    if theta is None:
        theta = estimate_theta(X)
    theta = np.broadcast_to(np.asarray(theta, dtype=np.float64), (X.shape[1],))
    rng = np.random.default_rng(seed)
    x = np.rint(X.data).astype(np.int64)
    g = X.indices
    th = theta[g]
    # per non-zero entry: train fraction p ~ Beta(eps theta_g, (1 - eps) theta_g), then x_train ~ Binomial(x, p);
    # genes with theta = inf keep p = eps (binomial thinning)
    p = np.full(x.shape, eps, dtype=np.float64)
    fin = np.isfinite(th)
    if fin.any():
        p[fin] = rng.beta(eps * th[fin], (1 - eps) * th[fin])
    x1 = rng.binomial(x, p)
    Xtr = sparse.csr_matrix((x1, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    Xte = sparse.csr_matrix((x - x1, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    Xtr.eliminate_zeros()
    Xte.eliminate_zeros()
    return Xtr, Xte


def countsplit_r(X, eps: float, theta, seed: int = 0, timeout: int = 3600):
    """Reference implementation: R countsplit::countsplit (for validation only)."""
    X = sparse.csr_matrix(X)
    theta = np.broadcast_to(np.asarray(theta, dtype=np.float64), (X.shape[1],))
    with tempfile.TemporaryDirectory(prefix="gw_cs_") as td:
        td = Path(td)
        spio.mmwrite(str(td / "X.mtx"), X.tocoo())  # cells x genes (countsplit: n x p)
        np.savetxt(td / "theta.txt", np.where(np.isfinite(theta), theta, 1e12))
        script = td / "cs.R"
        script.write_text(
            f"""
suppressMessages({{library(Matrix); library(countsplit)}})
a <- commandArgs(TRUE)
X <- as(readMM(file.path(a[1], 'X.mtx')), 'CsparseMatrix')
th <- scan(file.path(a[1], 'theta.txt'), quiet = TRUE)
set.seed({int(seed)})
cs <- countsplit(X, folds = 2, epsilon = c({eps}, {1 - eps}), overdisps = th)
writeMM(as(cs[[1]], 'CsparseMatrix'), file.path(a[1], 'f1.mtx'))
writeMM(as(cs[[2]], 'CsparseMatrix'), file.path(a[1], 'f2.mtx'))
"""
        )
        subprocess.run([RSCRIPT, str(script), str(td)], check=True, capture_output=True, env=_r_env(1), timeout=timeout)
        f1 = sparse.csr_matrix(spio.mmread(str(td / "f1.mtx")))
        f2 = sparse.csr_matrix(spio.mmread(str(td / "f2.mtx")))
    return f1, f2


def fold_correlation(X_train, X_test, normalize: bool = True) -> np.ndarray:
    """Per-gene Pearson correlation across cells between depth-normalised train and test counts.

    Depth normalisation divides by each fold's own library size (x / L * median(L)).
    Genes with zero variance in either fold give NaN.
    """
    A = sparse.csr_matrix(X_train, dtype=np.float64)
    B = sparse.csr_matrix(X_test, dtype=np.float64)
    if normalize:
        la, lb = library_sizes(A), library_sizes(B)
        la[la == 0] = 1
        lb[lb == 0] = 1
        A = sparse.diags(np.median(la) / la) @ A
        B = sparse.diags(np.median(lb) / lb) @ B
    A = A.toarray()
    B = B.toarray()
    A -= A.mean(axis=0)
    B -= B.mean(axis=0)
    num = (A * B).sum(axis=0)
    den = np.sqrt((A**2).sum(axis=0) * (B**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def select_without_genes(counts, var_names, frozen_genes, selector: Callable, **kwargs):
    """Information-flow guard for the gene-excluded replication set.

    Calls ``selector(counts_without_genes, var_names_without_genes, **kwargs)``: the discovery
    genes (``frozen_genes``, the genes tested in the replication unit) are removed before the
    selector sees the matrix, so cell selection cannot use them.
    """
    var_names = np.asarray(var_names).astype(str)
    keep = ~np.isin(var_names, np.asarray(list(frozen_genes)).astype(str))
    return selector(sparse.csr_matrix(counts)[:, np.flatnonzero(keep)], var_names[keep], **kwargs)


def _r_env(n_threads: int = 1) -> dict:
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = str(n_threads)
    return env
