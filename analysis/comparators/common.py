"""Shared helpers for the comparator analysis (CellRank, Slingshot + tradeSeq; Methods, "Reference methods";
Extended Data Fig. 14) and the WOT CellRank/Palantir rebuild (Supplementary Note 4).

Paths, dataset metadata, thread caps (environment variable GW_THREADS, default 2), loading of the gateway
and contact sets of the interface test, terminal cores, restricted fate entropy and overlap metrics.
Uses ``_lib.core`` for the interface test. In output column names, "v2" denotes the gateway cells and gene
lists of the two-stage workflow.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("comparators")

N_THREADS = int(os.environ.get("GW_THREADS", "2"))


def cap_threads(n: int = N_THREADS) -> None:
    from _lib.core import limit_threads

    limit_threads(n)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(STEP / "logs/numba_cache"))


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CFG = {d["name"]: d for d in json.load(open(P.CONFIG / "datasets.json"))}
B27 = P.out("gate1_calibration") / "boundaries27.csv"
GATE1 = P.CONFIG / "gate1_locked.yaml"
CONTACT_DIR = STEP / "contact_sets"

WOT_MAPS = {
    "wot_serum": P.original("original/binary_mi_2025/wot/data/wot_tmap_serum"),
    "wot_2i": P.out("transport_maps") / "tmaps",
}
WOT_HVG = {
    "wot_serum": P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/prepared/traj_hvg_serum.h5ad"),
    "wot_2i": P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/prepared/traj_hvg_2i.h5ad"),
}
KERNEL = {
    "pancreas": "velocity",
    "pancreas_e14": "velocity",
    "gastrulation": "velocity",
    "kidney": "pseudotime",
    "wot_serum": "realtime",
    "wot_2i": "realtime",
}


def emb_path(ds: str) -> Path:
    return P.original(CFG[ds]["embedding"])


def label_key(ds: str) -> str:
    return CFG[ds]["label_key"]


def safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def boundary_tag(ds: str, a: str, b: str) -> str:
    return f"{ds}__{safe(a)}__{safe(b)}"


def passing_boundaries() -> pd.DataFrame:
    B = pd.read_csv(B27)
    B = B[B["passed"].astype(bool)].reset_index(drop=True)
    B["tag"] = [boundary_tag(d, a, b) for d, a, b in zip(B.dataset, B.a, B.b)]
    return B


def load_contact(ds: str, a: str, b: str) -> dict:
    """Interface-test cell sets saved by s1_contact_sets.py: gateway (G) and contact (C) row indices."""
    tag = boundary_tag(ds, a, b)
    z = np.load(CONTACT_DIR / f"{tag}.npz", allow_pickle=False)
    return {"gateway": z["gateway_idx"], "contact": z["contact_idx"]}


# ------------------------------------------------------------------ comparator helpers
def terminal_core(labels: np.ndarray, knn_idx: np.ndarray, own: str, other: str, min_size: int = 30) -> np.ndarray:
    """Cells labelled ``own`` with no ``other``-labelled neighbour in the comparator kNN graph.

    ``knn_idx``: (n, k) neighbour indices (query excluded). Falls back to the ``min_size`` cells of
    ``own`` with the fewest ``other`` neighbours (ties by obs order) if the pure core is smaller.
    """
    lab = np.asarray(labels).astype(str)
    own_idx = np.flatnonzero(lab == own)
    if own_idx.size == 0:
        return own_idx
    c_other = (lab[knn_idx[own_idx]] == other).sum(1)
    core = own_idx[c_other == 0]
    if core.size < min(min_size, own_idx.size):
        order = np.lexsort((own_idx, c_other))  # fewest other-neighbours, then obs order
        core = np.sort(own_idx[order[: min(min_size, own_idx.size)]])
    return core


def knn_from_connectivity(dist_csr, k: int) -> np.ndarray:
    """(n, k) neighbour index array from scanpy's ``distances`` (k-1 non-self entries per row).

    Rows with fewer entries are padded with the row's own index (never counts as other label).
    """
    D = dist_csr.tocsr()
    n = D.shape[0]
    out = np.repeat(np.arange(n)[:, None], k, axis=1)
    for i in range(n):
        s, e = D.indptr[i], D.indptr[i + 1]
        cols = D.indices[s:e][np.argsort(D.data[s:e])][:k]
        out[i, : cols.size] = cols
    return out


def reachable_to(T, targets: np.ndarray) -> np.ndarray:
    """Boolean mask of cells from which some ``targets`` cell is reachable under transition matrix T."""
    from scipy import sparse
    from scipy.sparse.csgraph import breadth_first_order

    T = sparse.csr_matrix(T)
    n = T.shape[0]
    G = (T != 0).astype(np.int8).T.tocsr()  # reverse edges
    # super-source n -> all targets
    rows = np.full(targets.size, n)
    S = sparse.csr_matrix((np.ones(targets.size, dtype=np.int8), (rows, targets)), shape=(n + 1, n + 1))
    G2 = sparse.bmat([[G, None], [None, sparse.csr_matrix((1, 1), dtype=np.int8)]], format="csr") + S
    order = breadth_first_order(G2, i_start=n, directed=True, return_predecessors=False)
    mask = np.zeros(n + 1, dtype=bool)
    mask[order] = True
    return mask[:n]


def restricted_entropy(PA: np.ndarray, PB: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # two-state fate entropy (bits) of p = P_A / (P_A + P_B); NaN where P_A + P_B = 0. Returns (p, H).
    s = PA + PB
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(s > 0, PA / s, np.nan)
        q = np.clip(p, 1e-12, 1 - 1e-12)
        H = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
    H = np.where(np.isfinite(p), H, np.nan)
    return p, H


def top_k(score: np.ndarray, pool: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest ``score`` within ``pool`` (ties by obs order)."""
    pool = np.asarray(pool)
    if pool.size == 0 or k == 0:
        return np.zeros(0, dtype=np.int64)
    sc = score[pool]
    order = np.lexsort((pool, -sc))
    return np.sort(pool[order[: min(k, pool.size)]])


def overlap_metrics(sel: np.ndarray, G: np.ndarray, pool: np.ndarray) -> dict:
    """Overlap of a comparator selection with the gateway cells G: intersection, Jaccard, recall of G, and
    the intersection and Jaccard expected for a random selection of the same size from ``pool``."""
    sel, G, pool = (np.asarray(x, dtype=np.int64) for x in (sel, G, pool))
    inter = np.intersect1d(sel, G).size
    union = np.union1d(sel, G).size
    G_in_pool = np.intersect1d(G, pool).size
    exp_inter = G_in_pool * sel.size / pool.size if pool.size else np.nan
    return {
        "n_selected": int(sel.size),
        "n_G": int(G.size),
        "n_pool": int(pool.size),
        "G_in_pool": int(G_in_pool),
        "intersection": int(inter),
        "jaccard": inter / union if union else np.nan,
        "recall_of_G": inter / G.size if G.size else np.nan,
        "expected_intersection_random": exp_inter,
        "jaccard_expected_random": exp_inter / (sel.size + G.size - exp_inter) if pool.size else np.nan,
    }


def average_precision(score: np.ndarray, pool: np.ndarray, positives: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    y = np.isin(pool, positives)
    if y.sum() == 0:
        return np.nan
    s = np.nan_to_num(score[pool], nan=-1.0)
    return float(average_precision_score(y, s))


def label_composition(labels: np.ndarray, sel: np.ndarray, top: int = 6) -> str:
    vc = pd.Series(np.asarray(labels)[sel]).replace("", "(unlabelled)").value_counts()
    return "; ".join(f"{k} {v}" for k, v in vc.head(top).items())


# ------------------------------------------------------------------ bookkeeping
def sha256(path: Path, block: int = 1 << 24) -> str:
    """SHA-256 hex digest of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def versions() -> dict:
    """Versions of Python and the analysis packages, and the thread settings (for the run records)."""
    out = {"python": platform.python_version()}
    for m in ("numpy", "scipy", "pandas", "anndata", "scanpy", "scvelo", "cellrank", "palantir", "sklearn", "pygpcca", "petsc4py"):
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception:  # pragma: no cover
            out[m] = "not importable"
    out["threads"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}
    return out


class Timer:
    """Context-manager stopwatch: ``with tm("step"): ...`` stores the seconds in ``tm.t["step"]``."""

    def __init__(self):
        self.t = {}

    def __call__(self, key):
        tm = self

        class _C:
            def __enter__(self_):
                self_.t0 = time.time()

            def __exit__(self_, *a):
                tm.t[key] = round(time.time() - self_.t0, 2)

        return _C()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_memory(min_gb: float = 30.0, poll: int = 120, max_wait_h: float = 6.0) -> float:
    """Block until MemAvailable >= min_gb. Returns GB available."""
    t0 = time.time()
    while True:
        with open("/proc/meminfo") as f:
            kv = {l.split(":")[0]: int(l.split()[1]) for l in f}
        gb = kv["MemAvailable"] / 1e6
        if gb >= min_gb or time.time() - t0 > max_wait_h * 3600:
            return gb
        log(f"waiting for memory: {gb:.0f} GB available < {min_gb} GB")
        time.sleep(poll)
