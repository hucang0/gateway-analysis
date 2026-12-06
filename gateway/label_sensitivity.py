"""Label sensitivity of the interface test, for any representation and annotation.

The same perturbations as the label-sensitivity analysis of the paper (Methods, "Label and parameter
sensitivity"; Extended Data Fig. 16; driver for the four focal boundaries in
``analysis/robustness/labels/``), packaged for a new dataset: give a representation ``Z`` (cells x
dimensions), one label per cell and the pair of states ``a``, ``b``.

Perturbations, each followed by the locked interface test on the unchanged representation:

* ``flip``: a share x of the boundary zone (A or B cells with at least one A and one B neighbour among
  k = 30) is chosen at random and A and B labels are swapped;
* ``majority``: the same cells take the majority A/B label of their neighbours (ties keep the label);
* ``ranked_flip``: the share x with the highest gateway score is swapped (ties broken at random);
* ``leiden_r<res>``: A u B is reclustered with Leiden at resolution ``res`` and each cluster takes its
  majority original label, which redraws the A-B border.

Each run is compared with the unperturbed gateway set by the Jaccard index. Random draws use the seed
scheme of the paper's driver, so ``boundary_index`` reproduces the draws of a focal boundary there.

Example::

    from gateway import label_sensitivity as ls
    runs = ls.label_sensitivity(Z, labels, "Pre-endocrine", "Alpha", leiden=None)
    print(ls.summarize(runs))
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from . import gate1 as g1

LEVELS = (0.05, 0.10, 0.20)
SEEDS = tuple(range(10))
#: (resolution, seeds) of the Leiden relabelings: ten seeds at resolution 1, one at 0.5 and at 2
LEIDEN = ((1.0, tuple(range(10))), (0.5, (0,)), (2.0, (0,)))


def boundary_zone(idx: np.ndarray, labels: Sequence, a: str, b: str, k: int | None = None):
    """Boundary zone Omega: A or B cells with at least one A and one B neighbour.

    Returns ``(omega, c_a, c_b, s0)`` with the neighbour counts and the gateway score of every cell."""
    lab = np.asarray(labels).astype(str)
    c_a, c_b = g1.neighbor_label_counts(idx, lab, a, b)
    s0 = g1.gateway_score(c_a, c_b, k or idx.shape[1])
    omega = np.flatnonzero(((lab == a) | (lab == b)) & (s0 > 0))
    return omega, c_a, c_b, s0


def _rng(boundary_index: int, level_index: int, seed: int, offset: int = 0):
    """Random stream of one draw; the entropy [2300 + offset, boundary, level, seed] is the seed scheme
    of the paper's driver (offset 0: uniform selection, 1: tie-breaking of the ranked selection)."""
    return np.random.default_rng([2300 + offset, boundary_index, level_index, seed])


def select_uniform(omega: np.ndarray, frac: float, rng) -> np.ndarray:
    """A uniform random share ``frac`` of the boundary zone (rounded to whole cells), sorted."""
    n = int(round(frac * omega.size))
    return np.sort(rng.choice(omega, size=n, replace=False)) if n > 0 else np.zeros(0, dtype=np.int64)


def select_ranked(omega: np.ndarray, s0: np.ndarray, frac: float, rng) -> np.ndarray:
    """The share ``frac`` of Omega with the highest gateway score; ties broken by seeded uniform keys."""
    n = int(round(frac * omega.size))
    keys = rng.random(omega.size)
    order = np.lexsort((keys, -s0[omega]))
    return np.sort(omega[order[:n]])


def flip(labels: np.ndarray, cells: np.ndarray, a: str, b: str) -> np.ndarray:
    """Swap A and B labels of ``cells`` (other labels unchanged); returns a copy."""
    out = labels.copy()
    lab = labels[cells]
    out[cells[lab == a]] = b
    out[cells[lab == b]] = a
    return out


def majority(labels: np.ndarray, cells: np.ndarray, c_a: np.ndarray, c_b: np.ndarray, a: str, b: str) -> np.ndarray:
    """Each selected cell takes the majority of its A/B neighbours (query cell excluded); ties keep."""
    out = labels.copy()
    ca, cb = c_a[cells], c_b[cells]
    out[cells[ca > cb]] = a
    out[cells[cb > ca]] = b
    return out


def leiden_relabel(Z: np.ndarray, labels: np.ndarray, a: str, b: str, resolution: float = 1.0, seed: int = 0,
                   n_neighbors: int = 30):
    """Leiden on A u B (scanpy neighbours on ``Z``, igraph Leiden); each cluster takes its majority original
    label. Returns the new labels and a summary dict."""
    import anndata as ad
    import scanpy as sc

    ab = np.flatnonzero((labels == a) | (labels == b))
    A = ad.AnnData(X=np.zeros((ab.size, 1), dtype=np.float32))
    A.obsm["Z"] = np.asarray(Z[ab], dtype=np.float32)
    sc.pp.neighbors(A, n_neighbors=n_neighbors, use_rep="Z", random_state=0)
    sc.tl.leiden(A, resolution=resolution, flavor="igraph", n_iterations=2, directed=False, random_state=seed)
    cl = A.obs["leiden"].to_numpy().astype(str)
    sub = labels[ab].copy()
    new = sub.copy()
    for c in np.unique(cl):
        m = cl == c
        na, nb = int((sub[m] == a).sum()), int((sub[m] == b).sum())
        if na > nb:
            new[m] = a
        elif nb > na:
            new[m] = b
    out = labels.copy()
    out[ab] = new
    return out, {"n_clusters": int(np.unique(cl).size), "n_changed": int((new != sub).sum()),
                 "frac_changed": float((new != sub).mean()) if sub.size else 0.0}


def jaccard(x: Iterable, y: Iterable) -> float:
    """Jaccard index of two cell-index sets; NaN when both are empty."""
    x, y = set(map(int, x)), set(map(int, y))
    u = x | y
    return float(len(x & y) / len(u)) if u else np.nan


def label_sensitivity(Z: np.ndarray, labels: Sequence, a: str, b: str, levels: Sequence[float] = LEVELS,
                      seeds: Sequence[int] = SEEDS, leiden=LEIDEN, params: g1.Gate1Params | None = None,
                      boundary_index: int = 0, n_jobs: int = 4) -> pd.DataFrame:
    """Rerun the interface test for the pair (a, b) under label perturbations.

    ``leiden=None`` skips the Leiden relabelings (no scanpy needed). Returns one row per run
    (``perturbation`` "none" is the unperturbed reference) with the interface-test outcome, the number of
    gateway cells and the Jaccard index with the unperturbed gateway set."""
    params = params or g1.Gate1Params.locked()
    lab0 = np.asarray(labels).astype(str)
    idx, dist = g1.knn_graph(Z, k=params.k, n_jobs=n_jobs)

    # one kNN graph for all runs: perturbations change labels only, never the representation
    def run(lab):
        return g1.gate1(lab, a, b, Z=Z, params=params, idx=idx, dist=dist, seed=0, with_ranking=False)

    base = run(lab0)
    G0 = base.gateway_cells
    omega, c_a, c_b, s0 = boundary_zone(idx, lab0, a, b, params.k)
    rows = []

    def add(kind, level, seed, lab, res, **extra):
        rows.append({"a": a, "b": b, "perturbation": kind, "level": level, "seed": seed,
                     "n_changed": int((lab != lab0).sum()), "passed": res.passed,
                     "coherence_J": res.coherence.get("J"), "n_gateway": res.n_gateway,
                     "jaccard": jaccard(res.gateway_cells, G0), **extra})

    add("none", 0.0, 0, lab0, base, n_omega=int(omega.size))
    for li, x in enumerate(levels):
        for s in seeds:
            sel = select_uniform(omega, x, _rng(boundary_index, li, s))
            for kind in ("flip", "majority"):
                lab = flip(lab0, sel, a, b) if kind == "flip" else majority(lab0, sel, c_a, c_b, a, b)
                add(kind, x, s, lab, run(lab))
            sel_r = select_ranked(omega, s0, x, _rng(boundary_index, li, s, offset=1))
            lab = flip(lab0, sel_r, a, b)
            add("ranked_flip", x, s, lab, run(lab))
    for resolution, lseeds in (leiden or ()):
        for s in lseeds:
            lab, info = leiden_relabel(Z, lab0, a, b, resolution=resolution, seed=s)
            add(f"leiden_r{resolution:g}", resolution, s, lab, run(lab), leiden_n_clusters=info["n_clusters"])
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Per perturbation and level: share of runs passing, median gateway cells and Jaccard (with IQR)."""
    g = runs.groupby(["perturbation", "level"], sort=False)
    return pd.DataFrame({
        "runs": g.size(),
        "pass_rate": g["passed"].mean(),
        "median_gateway_cells": g["n_gateway"].median(),
        "median_jaccard": g["jaccard"].median(),
        "jaccard_q25": g["jaccard"].quantile(0.25),
        "jaccard_q75": g["jaccard"].quantile(0.75),
    }).reset_index()
