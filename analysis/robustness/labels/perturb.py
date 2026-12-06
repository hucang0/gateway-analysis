"""Label perturbations of the label-sensitivity analysis (Methods, "Label and parameter sensitivity"; run order in
common.py).

All perturbations act on the boundary zone Omega of a pair A|B (``boundary_zone``) and change labels of A and B
cells only. Cells are drawn with ``_rng(boundary_index, level_index, seed)``, so a run is reproducible from the
focal-boundary index, the level and the seed. Library module, not run on its own.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from _lib.core import score  # noqa: E402


def boundary_zone(idx: np.ndarray, labels: np.ndarray, a: str, b: str):
    """Omega = A u B cells with s0 > 0 (>= 1 A and >= 1 B neighbour), with c_A, c_B, s0."""
    c_a, c_b = score.neighbor_label_counts(idx, labels, a, b)
    s0 = score.s0_score(c_a, c_b, idx.shape[1])
    ab = (labels == a) | (labels == b)
    omega = np.flatnonzero(ab & (s0 > 0))
    return omega, c_a, c_b, s0


def _rng(boundary_index: int, level_index: int, seed: int, offset: int = 0):
    # seed scheme: base 2300 for uniform draws, 2301 (offset 1) for the random tie-breaks of ranked flips
    return np.random.default_rng([2300 + offset, boundary_index, level_index, seed])


def select_uniform(omega: np.ndarray, frac: float, rng) -> np.ndarray:
    """round(frac |Omega|) cells of Omega drawn without replacement (sorted indices)."""
    n = int(round(frac * omega.size))
    return np.sort(rng.choice(omega, size=n, replace=False)) if n > 0 else np.zeros(0, dtype=np.int64)


def select_ranked(omega: np.ndarray, s0: np.ndarray, frac: float, rng) -> np.ndarray:
    """Top-n_x cells of Omega by s0, ties broken by seeded uniform keys."""
    n = int(round(frac * omega.size))
    keys = rng.random(omega.size)
    order = np.lexsort((keys, -s0[omega]))  # primary: s0 descending; secondary: random
    return np.sort(omega[order[:n]])


def flip(labels: np.ndarray, cells: np.ndarray, a: str, b: str) -> np.ndarray:
    """Copy of ``labels`` with A and B swapped on ``cells``."""
    out = labels.copy()
    lab = labels[cells]
    out[cells[lab == a]] = b
    out[cells[lab == b]] = a
    return out


def majority(labels: np.ndarray, cells: np.ndarray, c_a: np.ndarray, c_b: np.ndarray, a: str, b: str) -> np.ndarray:
    """Each selected cell takes the majority of its A/B neighbours (self excluded); ties keep.
    ``c_a``, ``c_b`` are the neighbour counts under the unperturbed labels."""
    out = labels.copy()
    ca, cb = c_a[cells], c_b[cells]
    out[cells[ca > cb]] = a
    out[cells[cb > ca]] = b
    return out


def leiden_relabel(Z: np.ndarray, labels: np.ndarray, a: str, b: str, resolution: float = 1.0, seed: int = 0, n_neighbors: int = 30):
    """Leiden on A u B (scanpy neighbors on Z, igraph Leiden); each cluster -> majority original label.

    Only A and B cells are clustered and relabelled; a cluster with equal A and B counts keeps its labels.
    Returns (new labels, info with the number of clusters and of changed labels)."""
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
    info = {"n_clusters": int(np.unique(cl).size), "n_AB": int(ab.size), "n_changed": int((new != sub).sum()), "frac_changed": float((new != sub).mean())}
    return out, info
