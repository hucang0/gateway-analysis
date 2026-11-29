"""Helpers of the summed-doublet model: paths, thread caps, data access, KDE mixture fit (Methods, "Summed-doublet
model and depth diagnostics").

Imports _lib.core and other analyses' code read-only (no bytecode written into other folders).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

N_THREADS = int(os.environ.get("GW_THREADS", "6"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)
os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache_doublets")))

STEP = P.out("doublets")
OUT = STEP / "out"
CACHE = OUT / "d1_cache"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

CFG = {d["name"]: d for d in json.load(open(P.CONFIG / "datasets.json"))}
B27 = P.out("gate1_calibration") / "boundaries27.csv"
LOC = P.out("nulls/atlases") / "localization/localization.csv"
CONTACT_DIR = P.out("comparators") / "contact_sets"
E4B = P.out("depth") / "e4b"
HELDOUT_WOT = P.out("heldout/wot")
SAMEDAY = P.out("wot_sameday")
CELLCYCLE = P.out("wot_cellcycle")

GRID = np.round(np.arange(101) * 0.01, 2)
CHI2_1_95_ONESIDED = 2.71
FLOOR = 1e-300
N_DOUBLETS = 5000
SEED_DBL, SEED_SPLIT, SEED_DBL_REF, SEED_DBL_HO, SEED_REP = 7300, 7301, 7302, 7303, 7304
SPIKE_F = (0.0, 0.05, 0.10, 0.20)
N_REP = 200
MIN_LIB_SIDE = 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def cap_threads() -> None:
    from _lib.core import limit_threads

    limit_threads(N_THREADS)


def safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def tag(ds: str, a: str, b: str) -> str:
    return f"{ds}__{safe(a)}__{safe(b)}"


def emb_path(ds: str) -> Path:
    return P.original(CFG[ds]["embedding"])


def boundaries23() -> pd.DataFrame:
    """23 boundaries that pass the interface test; 8 localized first, then boundaries27 order."""
    B = pd.read_csv(B27)
    B["row"] = np.arange(len(B))
    B = B[B.passed.astype(bool)].copy()
    L = pd.read_csv(LOC)[["dataset", "pair", "localized", "p_BH"]]
    B = B.merge(L, on=["dataset", "pair"], how="left", validate="one_to_one")
    assert B.localized.notna().all()
    B["localized"] = B.localized.astype(bool)
    B["tag"] = [tag(d, a, b) for d, a, b in zip(B.dataset, B.a, B.b)]
    B = pd.concat([B[B.localized], B[~B.localized]]).reset_index(drop=True)
    B["order"] = np.arange(len(B))
    assert len(B) == 23 and B.localized.sum() == 8
    return B


def load_contact(ds: str, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(CONTACT_DIR / f"{tag(ds, a, b)}.npz", allow_pickle=False)
    return z["gateway_idx"].astype(np.int64), z["contact_idx"].astype(np.int64)


def features(tot: np.ndarray, det: np.ndarray) -> np.ndarray:
    tot, det = np.asarray(tot, float), np.asarray(det, float)
    assert (tot > 0).all() and (det > 0).all()
    return np.column_stack([np.log10(tot), np.log10(det)])


def row_metrics(M: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    M = sparse.csr_matrix(M, copy=True)
    M.data = M.data.astype(np.float64)
    M.eliminate_zeros()
    return np.asarray(M.sum(axis=1)).ravel(), np.diff(M.indptr).astype(np.int64)


def doublet_features(X: sparse.csr_matrix, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Summed A+B doublets (no downsampling): features of X[ia] + X[ib], in chunks."""
    tot, det = [], []
    for s in range(0, ia.size, 1000):
        D = (X[ia[s:s + 1000]].astype(np.float64) + X[ib[s:s + 1000]].astype(np.float64)).tocsr()
        t, d = row_metrics(D)
        tot.append(t)
        det.append(d)
    return features(np.concatenate(tot), np.concatenate(det))


# ------------------------------------------------------------------ KDE and fit
def kde(x: np.ndarray, w: np.ndarray | None = None) -> gaussian_kde:
    return gaussian_kde(np.asarray(x, float).T, bw_method="scott", weights=w)


def densities(xe: np.ndarray, A, B, D) -> np.ndarray:
    """(J, 3) densities K_A, K_B, K_D at points xe. A/B/D are (x, w) tuples (w may be None)."""
    out = np.empty((xe.shape[0], 3))
    for j, (x, w) in enumerate((A, B, D)):
        out[:, j] = kde(x, w).evaluate(np.asarray(xe, float).T)
    return out


def fit_grid(P: np.ndarray, C: np.ndarray | None = None) -> dict:
    """Grid MLE and profile-likelihood one-sided 95% upper bound.

    P: (J, 3) densities; C: (J, R) multiplicities (None = each point once, R = 1).
    Returns arrays over replicates: f_hat, w_hat, f_U, f_U_interp, Lambda0 and the profile (101, R)."""
    pA, pB, pD = P[:, 0], P[:, 1], P[:, 2]
    J = P.shape[0]
    C = np.ones((J, 1)) if C is None else np.asarray(C, float)
    R = C.shape[1]
    S = GRID[:, None] * pA[None, :] + (1.0 - GRID[:, None]) * pB[None, :]  # (W, J)
    ll = np.empty((GRID.size, GRID.size, R))
    for fi, f in enumerate(GRID):
        M = np.log(np.maximum((1.0 - f) * S + f * pD[None, :], FLOOR))
        ll[fi] = M @ C
    prof = ll.max(axis=1)  # (F, R)
    fi_hat = np.argmax(prof, axis=0)  # first max -> smallest f on ties
    w_hat = GRID[np.argmax(ll[fi_hat, :, np.arange(R)], axis=1)]
    pmax = prof[fi_hat, np.arange(R)]
    Lam = 2.0 * (pmax[None, :] - prof)  # (F, R)
    f_U = np.empty(R)
    f_Ui = np.empty(R)
    for r in range(R):
        above = np.flatnonzero((np.arange(GRID.size) > fi_hat[r]) & (Lam[:, r] > CHI2_1_95_ONESIDED))
        if above.size == 0:
            f_U[r] = 1.0
            f_Ui[r] = 1.0
        else:
            k = above[0]
            f_U[r] = GRID[k - 1]
            l0, l1 = Lam[k - 1, r], Lam[k, r]
            f_Ui[r] = GRID[k - 1] + 0.01 * (CHI2_1_95_ONESIDED - l0) / (l1 - l0) if l1 > l0 else GRID[k - 1]
    return {"f_hat": GRID[fi_hat], "w_hat": w_hat, "f_U": f_U, "f_U_interp": f_Ui, "Lambda0": Lam[0], "profile": prof,
            "Lambda": Lam}


# ------------------------------------------------------------------ misc
def sha256(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def versions() -> dict:
    out = {"python": platform.python_version()}
    for m in ("numpy", "scipy", "pandas", "anndata", "scanpy", "h5py", "matplotlib"):
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception:  # pragma: no cover
            out[m] = "not importable"
    return out


def save_json(path: Path, obj) -> None:
    def conv(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        return str(o)

    Path(path).write_text(json.dumps(obj, indent=2, default=conv))
