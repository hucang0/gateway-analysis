"""Specificity nulls and the pseudo-boundary null of the boundary-level test.

* :func:`hyperplane_pseudo_boundaries` (null a): within a homogeneous population, draw a random
  unit direction u in the latent space and split at a random quantile q ~ U(0.3, 0.7) of the
  projection. The null contact set is the ``n_obs`` population cells nearest the hyperplane
  (smallest |projection - threshold|); the flanks are the remaining cells on each side.
  Depth matching: a draw is kept only if the contact set's median library size is within
  +-``tol`` (default 20%) of ``target_median_lib``. Nulls reuse the representation.
* :func:`remote_sets` (null c): kNN balls (centre + nearest population cells) whose cells all
  have s0 = 0 for the pair, of the same size as the real contact set.
* :func:`permute_labels_within` (null d): label permutation within strata (e.g. day/stage).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PseudoBoundary:
    contact: np.ndarray
    flank_a: np.ndarray
    flank_b: np.ndarray
    direction: np.ndarray = field(repr=False)
    quantile: float = np.nan
    threshold: float = np.nan
    median_lib: float = np.nan
    draw: int = -1


def hyperplane_pseudo_boundaries(
    Z: np.ndarray,
    population: np.ndarray,
    n_obs: int,
    n_draws: int,
    lib_size: np.ndarray | None = None,
    target_median_lib: float | None = None,
    tol: float = 0.2,
    q_range: tuple = (0.3, 0.7),
    seed: int = 0,
    max_tries_factor: int = 50,
    max_flank: int | None = None,
) -> tuple[list, dict]:
    """Return (list of PseudoBoundary, info) with ``n_draws`` accepted draws (fewer if the
    depth constraint cannot be met within ``max_tries_factor * n_draws`` attempts).

    ``population``: indices (into Z) of the homogeneous population. ``max_flank`` optionally
    subsamples each flank (same rng).
    """
    rng = np.random.default_rng(seed)
    pop = np.asarray(population, dtype=np.int64)
    if n_obs >= pop.size:
        raise ValueError(f"n_obs={n_obs} must be smaller than the population ({pop.size})")
    Zp = np.asarray(Z, dtype=np.float64)[pop]
    Zc = Zp - Zp.mean(axis=0)
    match = lib_size is not None and target_median_lib is not None
    lib = None if lib_size is None else np.asarray(lib_size, dtype=np.float64)[pop]
    out, tries = [], 0
    while len(out) < n_draws and tries < max_tries_factor * n_draws:
        tries += 1
        u = rng.normal(size=Z.shape[1])
        u /= np.linalg.norm(u)
        proj = Zc @ u
        q = rng.uniform(*q_range)
        thr = np.quantile(proj, q)
        order = np.argsort(np.abs(proj - thr), kind="stable")
        c_loc = np.sort(order[:n_obs])
        med = float(np.median(lib[c_loc])) if lib is not None else np.nan
        if match and abs(med / target_median_lib - 1.0) > tol:
            continue
        rest = np.ones(pop.size, dtype=bool)
        rest[c_loc] = False
        fa = np.flatnonzero(rest & (proj < thr))
        fb = np.flatnonzero(rest & (proj >= thr))
        if max_flank is not None:
            if fa.size > max_flank:
                fa = np.sort(rng.choice(fa, max_flank, replace=False))
            if fb.size > max_flank:
                fb = np.sort(rng.choice(fb, max_flank, replace=False))
        out.append(PseudoBoundary(pop[c_loc], pop[fa], pop[fb], u, q, float(thr), med, tries))
    info = {"n_requested": n_draws, "n_accepted": len(out), "n_tries": tries, "acceptance": len(out) / max(tries, 1), "depth_matched": match, "tol": tol}
    return out, info


def remote_sets(
    Z: np.ndarray,
    s0: np.ndarray,
    population: np.ndarray,
    size: int,
    n_sets: int,
    seed: int = 0,
) -> list:
    """kNN balls of ``size`` cells within ``population`` whose cells all have s0 == 0."""
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    pop = np.asarray(population, dtype=np.int64)
    pop = pop[np.asarray(s0)[pop] == 0]
    if pop.size < size:
        return []
    nn = NearestNeighbors(n_neighbors=size).fit(np.asarray(Z)[pop])
    centres = rng.permutation(pop.size)
    out = []
    for c in centres:
        _, idx = nn.kneighbors(np.asarray(Z)[pop[c]][None, :])
        out.append(np.sort(pop[idx[0]]))
        if len(out) >= n_sets:
            break
    return out


def permute_labels_within(labels: np.ndarray, strata: np.ndarray | None = None, among: tuple | None = None, seed: int = 0) -> np.ndarray:
    """Permute labels within each stratum; if ``among`` is given only cells carrying one of those
    labels are permuted (others unchanged)."""
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels).astype(object).copy()
    st = np.zeros(lab.size, dtype=int) if strata is None else np.asarray(strata)
    sel = np.ones(lab.size, dtype=bool) if among is None else np.isin(lab, list(among))
    for s in np.unique(st[sel]):
        idx = np.flatnonzero(sel & (st == s))
        lab[idx] = lab[rng.permutation(idx)]
    return lab.astype(str)
