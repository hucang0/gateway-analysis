"""Summed-doublet model and depth diagnostics for a gateway set.

For each interface-test set, log10 total UMIs and log10 detected genes of its cells are modelled as

    (1 - f) [w K_A + (1 - w) K_B] + f K_D,

with K_A and K_B Gaussian kernel density estimates (Scott bandwidth) from A-flank and B-flank cells
and K_D estimated from 5,000 simulated doublets formed by summing the counts of a random A-flank and
a random B-flank cell without downsampling. f and w are estimated by maximum likelihood on a grid
(step 0.01). The reported limit is the doublet fraction at which the profile likelihood-ratio
statistic reaches 2.71 (nominal 95% one-sided upper limit), linearly interpolated between grid
points and rounded up to a whole percent. The model covers summed (heterotypic) A+B doublets only.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .config import section

FLOOR = 1e-300


def features(counts) -> np.ndarray:
    """(log10 total UMIs, log10 detected genes) per cell."""
    M = sparse.csr_matrix(counts, copy=True)
    M.data = M.data.astype(np.float64)
    M.eliminate_zeros()
    tot = np.asarray(M.sum(axis=1)).ravel()
    det = np.diff(M.indptr).astype(np.float64)
    if (tot <= 0).any() or (det <= 0).any():
        raise ValueError("cells without counts")
    return np.column_stack([np.log10(tot), np.log10(det)])


def summed_doublets(counts, idx_a, idx_b, n: int | None = None, seed: int = 0, chunk: int = 1000) -> np.ndarray:
    """Features of ``n`` summed doublets: counts of a random A-flank cell + a random B-flank cell."""
    n = section("doublets")["n_simulated"] if n is None else n
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(counts)
    ia = rng.choice(np.asarray(idx_a), size=n, replace=True)
    ib = rng.choice(np.asarray(idx_b), size=n, replace=True)
    return np.vstack([features(X[ia[s:s + chunk]].astype(np.float64) + X[ib[s:s + chunk]].astype(np.float64))
                      for s in range(0, n, chunk)])


def densities(x_eval, xa, xb, xd, wa=None, wb=None) -> np.ndarray:
    """(J, 3) KDE densities K_A, K_B, K_D at the gateway cells' features."""
    from scipy.stats import gaussian_kde

    out = np.empty((x_eval.shape[0], 3))
    for j, (x, w) in enumerate(((xa, wa), (xb, wb), (xd, None))):
        out[:, j] = gaussian_kde(np.asarray(x, float).T, bw_method="scott", weights=w).evaluate(np.asarray(x_eval, float).T)
    return out


def fit_grid(P: np.ndarray, crossing: float | None = None, step: float | None = None) -> dict:
    """Grid MLE of (f, w) and the profile-likelihood upper limit of f.

    Returns f_hat, w_hat, f_upper_interp (interpolated crossing), f_upper (rounded up to a whole
    percent; 1 if the statistic never reaches the crossing above f_hat) and the profile.
    """
    cfg = section("doublets")
    crossing = cfg["lr_crossing"] if crossing is None else crossing
    step = cfg["grid_step"] if step is None else step
    # one grid serves both f (doublet fraction) and w (A share of the singlets)
    grid = np.round(np.arange(int(round(1 / step)) + 1) * step, 10)
    pA, pB, pD = P[:, 0], P[:, 1], P[:, 2]
    S = grid[:, None] * pA[None, :] + (1.0 - grid[:, None]) * pB[None, :]  # (W, J)
    ll = np.empty((grid.size, grid.size))
    for fi, f in enumerate(grid):
        ll[fi] = np.log(np.maximum((1.0 - f) * S + f * pD[None, :], FLOOR)).sum(axis=1)
    prof = ll.max(axis=1)  # profile log-likelihood of f (maximised over w); ll[f index, w index]
    fi_hat = int(np.argmax(prof))
    w_hat = float(grid[int(np.argmax(ll[fi_hat]))])
    # likelihood-ratio statistic; the limit is the first grid point above f_hat where it exceeds the crossing
    lam = 2.0 * (prof[fi_hat] - prof)
    above = np.flatnonzero((np.arange(grid.size) > fi_hat) & (lam > crossing))
    if above.size == 0:
        f_int = 1.0
    else:
        k = above[0]
        l0, l1 = lam[k - 1], lam[k]
        f_int = grid[k - 1] + step * (crossing - l0) / (l1 - l0) if l1 > l0 else grid[k - 1]
    f_up = float(min(np.ceil(np.round(100.0 * f_int, 6)) / 100.0, 1.0))  # rounding first avoids 0.07000001 -> 8%
    return {"f_hat": float(grid[fi_hat]), "w_hat": w_hat, "f_upper_interp": float(f_int), "f_upper": f_up,
            "lambda_at_zero": float(lam[0]), "profile": prof, "grid": grid}


def doublet_limit(counts, gateway, flank_a, flank_b, seed: int = 0) -> dict:
    """Upper limit of the summed-doublet fraction of a gateway set (plus depth diagnostics).

    ``counts``: cells x genes (all genes; totals and detected genes are computed on them);
    ``gateway``, ``flank_a``, ``flank_b``: row indices. Returns the :func:`fit_grid` estimates and
    median UMIs of the set, both flanks and the simulated doublets.
    """
    X = sparse.csr_matrix(counts)
    xg, xa, xb = features(X[np.asarray(gateway)]), features(X[np.asarray(flank_a)]), features(X[np.asarray(flank_b)])
    xd = summed_doublets(X, flank_a, flank_b, seed=seed)
    fit = fit_grid(densities(xg, xa, xb, xd))
    fit.pop("profile")
    fit.pop("grid")
    fit.update({"n_set": int(xg.shape[0]), "median_umi_set": float(10 ** np.median(xg[:, 0])),
                "median_umi_A": float(10 ** np.median(xa[:, 0])), "median_umi_B": float(10 ** np.median(xb[:, 0])),
                "median_umi_doublets": float(10 ** np.median(xd[:, 0]))})
    return fit


def spike_in_coverage(counts, flank_a, flank_b, fractions=(0.0, 0.05, 0.10, 0.20), n_rep: int = 200, n_set: int | None = None,
                      seed: int = 0) -> list[dict]:
    """Coverage check: half of each flank builds the references, the other half plus held-out summed
    doublets (fraction f) forms pseudo-sets; reports how often the limit covers the true fraction."""
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(counts)
    fa, fb = rng.permutation(np.asarray(flank_a)), rng.permutation(np.asarray(flank_b))
    ra, ha = fa[: fa.size // 2], fa[fa.size // 2:]
    rb, hb = fb[: fb.size // 2], fb[fb.size // 2:]
    xa, xb = features(X[ra]), features(X[rb])
    xd = summed_doublets(X, ra, rb, seed=seed + 1)
    xha, xhb = features(X[ha]), features(X[hb])
    xhd = summed_doublets(X, ha, hb, seed=seed + 2)
    n_set = n_set or min(200, ha.size + hb.size)
    out = []
    for f in fractions:
        cov = []
        for _ in range(n_rep):
            nd = int(round(f * n_set))
            ns = n_set - nd
            na = rng.binomial(ns, 0.5)
            pts = np.vstack([xha[rng.choice(xha.shape[0], na)], xhb[rng.choice(xhb.shape[0], ns - na)],
                             xhd[rng.choice(xhd.shape[0], nd)]])
            cov.append(fit_grid(densities(pts, xa, xb, xd))["f_upper"] >= f - 1e-9)
        out.append({"fraction": f, "coverage": float(np.mean(cov)), "n_rep": n_rep})
    return out
