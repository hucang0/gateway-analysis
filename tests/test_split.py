"""Negative-binomial count splitting: parts add up, independence of the parts within a homogeneous
population (and its failure under binomial thinning), overdispersion estimate, gene exclusion."""

import numpy as np
from scipy import sparse

from gateway import split


def _nb(n=2000, g=200, theta=5.0, seed=0):
    rng = np.random.default_rng(seed)
    L = np.exp(rng.normal(0, 0.3, n))
    mu = L[:, None] * np.exp(rng.normal(0, 1, g))[None, :]
    return sparse.csr_matrix(rng.negative_binomial(theta, theta / (theta + mu))), theta


def test_split_parts_add_up_and_halve():
    X, theta = _nb()
    Xtr, Xte = split.nb_countsplit(X, eps=0.5, theta=np.full(X.shape[1], theta), seed=1)
    assert (Xtr + Xte - X).nnz == 0
    assert Xtr.min() >= 0 and Xte.min() >= 0
    frac = Xtr.sum() / X.sum()
    assert abs(frac - 0.5) < 0.01


def test_split_parts_are_uncorrelated_within_homogeneous_population():
    X, theta = _nb(seed=2)
    Xtr, Xte = split.nb_countsplit(X, eps=0.5, theta=np.full(X.shape[1], theta), seed=3)
    r = split.fold_correlation(Xtr, Xte)
    assert abs(np.nanmedian(r)) < 0.03


def test_binomial_thinning_leaves_correlation_for_overdispersed_data():
    X, _ = _nb(seed=4, theta=2.0)
    Xtr, Xte = split.nb_countsplit(X, eps=0.5, theta=np.inf, seed=5)
    assert np.nanmedian(split.fold_correlation(Xtr, Xte)) > 0.05


def test_theta_estimate_order_of_magnitude():
    X, theta = _nb(n=4000, g=300, theta=5.0, seed=6)
    th = split.estimate_theta(X)
    assert 2.0 < np.median(th) < 12.0
    assert th.min() >= 0.01 and th.max() <= 1e4


def test_select_without_genes_hides_frozen_genes():
    X = sparse.csr_matrix(np.arange(12).reshape(3, 4))
    seen = split.select_without_genes(X, ["a", "b", "c", "d"], ["b", "d"], lambda M, v: list(v))
    assert seen == ["a", "c"]
