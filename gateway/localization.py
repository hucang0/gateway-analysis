"""Localization test: is the contact zone between A and B a thin interface or a broad overlap zone?

Statistic: the contact ratio |C| / min(n_A, n_B), with C = {i : min(c_A(i), c_B(i)) >= m} over all
cells (same kNN graph as the interface test).

Null: Leiden subclusters of A u B (undirected, unweighted kNN edges among A u B cells; resolution
1.0, doubled until at least 10 subclusters) are relabelled as whole units: in each of 999
permutations the subclusters are put in random order and the first ones are labelled A, cutting at
the cumulative size closest to n_A; the contact set is recomputed. Lower-tail permutation p;
Benjamini-Hochberg across the boundaries that pass the interface test (:func:`adjust`); localized if q <= 0.05.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import section
from .stats import bh


def leiden_subclusters(idx: np.ndarray, cells: np.ndarray, resolution: float, seed: int = 0) -> np.ndarray:
    """Leiden (RBConfiguration) membership of ``cells`` on the undirected kNN edges among them."""
    import igraph as ig
    import leidenalg

    pos = -np.ones(idx.shape[0], dtype=np.int64)
    pos[cells] = np.arange(cells.size)
    nb = pos[idx[cells]]
    r = np.repeat(np.arange(cells.size), idx.shape[1])
    c = nb.ravel()
    keep = c >= 0
    e = np.stack([r[keep], c[keep]], 1)
    e = np.unique(np.sort(e, 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    G = ig.Graph(n=cells.size, edges=e.tolist(), directed=False)
    part = leidenalg.find_partition(G, leidenalg.RBConfigurationVertexPartition, resolution_parameter=resolution,
                                    seed=seed, n_iterations=-1)
    return np.asarray(part.membership)


def choose_resolution(idx, cells, base: float = 1.0, min_sub: int = 10, max_doublings: int = 3):
    res = base
    for k in range(max_doublings + 1):
        memb = leiden_subclusters(idx, cells, res)
        if memb.max() + 1 >= min_sub or k == max_doublings:
            return res, memb
        res *= 2


def contact_size(is_a: np.ndarray, is_b: np.ndarray, idx: np.ndarray, m: int = 3) -> int:
    ca = is_a[idx].sum(1)
    cb = is_b[idx].sum(1)
    return int((np.minimum(ca, cb) >= m).sum())


def null_ratios(idx, labels, a, memb, ab, n_perm, seed, m=3):
    rng = np.random.default_rng(seed)
    n = labels.size
    n_a = int((labels == a).sum())
    n_sub = memb.max() + 1
    sizes = np.bincount(memb, minlength=n_sub)
    out = np.empty(n_perm)
    for p in range(n_perm):
        order = rng.permutation(n_sub)
        cs = np.cumsum(sizes[order])[:-1]
        j = int(np.argmin(np.abs(cs - n_a))) + 1
        sel_a = np.zeros(n_sub, dtype=bool)
        sel_a[order[:j]] = True
        is_a = np.zeros(n, dtype=bool)
        is_b = np.zeros(n, dtype=bool)
        is_a[ab[sel_a[memb]]] = True
        is_b[ab[~sel_a[memb]]] = True
        out[p] = contact_size(is_a, is_b, idx, m) / max(min(int(is_a.sum()), int(is_b.sum())), 1)
    return out


def localization_test(idx: np.ndarray, labels, a: str, b: str, n_perm: int | None = None, resolution: float | None = None,
                      seed: int = 0, m: int | None = None, fixed_resolution: bool = False) -> dict:
    """Contact ratio and its subcluster-relabelling null for one boundary (lower-tail p, unadjusted).

    ``fixed_resolution=True`` uses ``resolution`` as given (sensitivity runs); otherwise it is
    doubled until at least ``min_subclusters`` subclusters exist.
    """
    cfg = section("localization")
    n_perm = cfg["n_perm"] if n_perm is None else n_perm
    resolution = cfg["resolution"] if resolution is None else resolution
    m = section("gate1")["m"] if m is None else m
    labels = np.asarray(labels).astype(str)
    is_a, is_b = labels == a, labels == b
    n_a, n_b = int(is_a.sum()), int(is_b.sum())
    n_c = contact_size(is_a, is_b, idx, m)
    ratio = n_c / min(n_a, n_b)
    ab = np.flatnonzero(is_a | is_b)
    if fixed_resolution:
        res, memb = resolution, leiden_subclusters(idx, ab, resolution)
    else:
        res, memb = choose_resolution(idx, ab, resolution, cfg["min_subclusters"])
    nul = null_ratios(idx, labels, a, memb, ab, n_perm, seed, m)
    p = float((1 + np.sum(nul <= ratio)) / (1 + n_perm))
    return {"a": a, "b": b, "contact_ratio": float(ratio), "n_contact": n_c, "n_A": n_a, "n_B": n_b, "resolution": res,
            "n_subclusters": int(memb.max() + 1), "null_q05": float(np.quantile(nul, 0.05)),
            "null_q50": float(np.quantile(nul, 0.5)), "null_mean": float(nul.mean()), "p": p, "null": nul}


def adjust(results: list[dict], q_max: float | None = None) -> pd.DataFrame:
    """BH across boundaries (pass only those that pass the interface test) -> table with q and the term used."""
    q_max = section("localization")["q_max"] if q_max is None else q_max
    R = pd.DataFrame([{k: v for k, v in r.items() if k != "null"} for r in results])
    if R.empty:
        return R
    R["q"] = bh(R["p"].to_numpy())
    R["localized"] = R["q"] <= q_max
    R["term"] = np.where(R["localized"], "interface", "broad overlap zone")
    return R
