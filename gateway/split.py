"""Negative-binomial count splitting.

For two parts: X_train | X ~ BetaBinomial(X, eps * theta_g, (1 - eps) * theta_g) and
X_test = X - X_train (Neufeld et al.; equivalent to the Dirichlet-multinomial of the R package
``countsplit``). If X ~ NB(mu, theta) then X_train ~ NB(eps mu, eps theta) and
X_test ~ NB((1 - eps) mu, (1 - eps) theta), and the two parts are independent given each gene's
mean and overdispersion. The locked split uses eps = 0.5.

Overdispersion (:func:`estimate_theta`):
1. mu_ig = L_i p_g with L_i the cell total and p_g = sum_i x_ig / sum_i L_i;
2. gene-wise method of moments: theta_g = sum_i mu_ig^2 / (sum_i (x_ig - mu_ig)^2 - sum_i mu_ig)
   (no excess variance -> theta_max);
3. LOWESS (span 0.3) of log theta_g on log mean_g, evaluated for every gene and clipped to
   [0.01, 1e4].
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import sparse

from .config import section


def library_sizes(X) -> np.ndarray:
    """Total counts per cell (rows of ``X``)."""
    return np.asarray(sparse.csr_matrix(X).sum(axis=1)).ravel().astype(np.float64)


def theta_mom(X, lib: np.ndarray | None = None, theta_max: float = 1e4) -> tuple[np.ndarray, np.ndarray]:
    """Gene-wise method-of-moments theta under mu_ig = L_i p_g. Returns (theta, gene mean)."""
    X = sparse.csr_matrix(X, dtype=np.float64)
    L = library_sizes(X) if lib is None else np.asarray(lib, dtype=np.float64)
    p = np.asarray(X.sum(axis=0)).ravel() / L.sum()
    # sums over cells, per gene, without forming mu: sum mu, sum mu^2, sum x^2, sum x mu
    sum_mu = L.sum() * p
    sum_mu2 = (L**2).sum() * p**2
    sum_x2 = np.asarray(X.multiply(X).sum(axis=0)).ravel()
    sum_xmu = np.asarray(X.T @ L).ravel() * p
    excess = sum_x2 - 2 * sum_xmu + sum_mu2 - sum_mu  # in expectation: sum mu^2 / theta
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.where(excess > 0, sum_mu2 / excess, theta_max)
    theta = np.clip(np.nan_to_num(theta, nan=theta_max, posinf=theta_max), 1e-3, theta_max)
    return theta, np.asarray(X.mean(axis=0)).ravel()


def estimate_theta(X, lib: np.ndarray | None = None, theta_min: float | None = None, theta_max: float | None = None,
                   frac: float | None = None, min_mean: float = 1e-3, regularize: bool = True) -> np.ndarray:
    """Regularised gene-wise NB size (see module docstring)."""
    cfg = section("split")
    theta_min = cfg["theta_min"] if theta_min is None else theta_min
    theta_max = cfg["theta_max"] if theta_max is None else theta_max
    frac = cfg["theta_lowess_frac"] if frac is None else frac
    theta, gmean = theta_mom(X, lib=lib, theta_max=theta_max)
    if not regularize:
        return np.clip(theta, theta_min, theta_max)
    from statsmodels.nonparametric.smoothers_lowess import lowess

    # the trend is fitted on expressed genes with finite excess variance and evaluated for every
    # gene with a positive mean (np.interp holds the end values outside the fitted range)
    ok = (gmean >= min_mean) & (theta < theta_max)
    out = np.full_like(theta, theta_max)
    if ok.sum() < 10:
        return np.clip(theta, theta_min, theta_max)
    fit = lowess(np.log(theta[ok]), np.log(gmean[ok]), frac=frac, return_sorted=True)
    xs, uniq = np.unique(fit[:, 0], return_index=True)
    ys = fit[:, 1][uniq]
    has = gmean > 0
    out[has] = np.exp(np.interp(np.log(gmean[has]), xs, ys))
    return np.clip(out, theta_min, theta_max)


def nb_countsplit(X, eps: float | None = None, theta=None, seed: int = 0):
    """Two-part NB count split. Returns (X_train, X_test) as integer CSR matrices.

    ``theta``: per-gene NB size, a scalar, or None (:func:`estimate_theta` on ``X``). ``np.inf`` gives
    binomial thinning (not used for overdispersed data).
    """
    eps = section("split")["epsilon"] if eps is None else eps
    if not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    X = sparse.csr_matrix(X)
    X.sum_duplicates()
    if theta is None:
        theta = estimate_theta(X)
    theta = np.broadcast_to(np.asarray(theta, dtype=np.float64), (X.shape[1],))
    rng = np.random.default_rng(seed)
    # one Beta draw per nonzero entry with the gene's theta, then Binomial thinning; zeros stay zero
    x = np.rint(X.data).astype(np.int64)
    th = theta[X.indices]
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


def fold_correlation(X_train, X_test, normalize: bool = True) -> np.ndarray:
    """Per-gene Pearson correlation across cells between depth-normalised training and test parts
    (diagnostic; near zero within a homogeneous population when the NB model holds)."""
    A = sparse.csr_matrix(X_train, dtype=np.float64)
    B = sparse.csr_matrix(X_test, dtype=np.float64)
    if normalize:
        la, lb = library_sizes(A), library_sizes(B)
        la[la == 0] = 1
        lb[lb == 0] = 1
        A = sparse.diags(np.median(la) / la) @ A
        B = sparse.diags(np.median(lb) / lb) @ B
    A, B = A.toarray(), B.toarray()
    A -= A.mean(axis=0)
    B -= B.mean(axis=0)
    num = (A * B).sum(axis=0)
    den = np.sqrt((A**2).sum(axis=0) * (B**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def select_without_genes(counts, var_names, frozen_genes, selector: Callable, **kwargs):
    """Information-flow guard for held-out replication: ``selector`` never sees the discovery genes.

    ``frozen_genes``: the discovery genes. Calls ``selector(counts_without_genes,
    var_names_without_genes, **kwargs)`` and returns its result (e.g. a gene-excluded replication set).
    """
    var_names = np.asarray(var_names).astype(str)
    keep = ~np.isin(var_names, np.asarray(list(frozen_genes)).astype(str))
    return selector(sparse.csr_matrix(counts)[:, np.flatnonzero(keep)], var_names[keep], **kwargs)
