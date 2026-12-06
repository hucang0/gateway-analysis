"""Held-out analyses of the WOT reprogramming atlas (serum and 2i/LIF, MET|iPSC): overview, run order and shared helpers
(Methods, "Count splitting and held-out designs"; Figs. 4 and 5, Extended Data Fig. 11, result table R2).

Two designs:
  split (i)  count split within each condition: a negative-binomial split of the raw UMIs into a training part (cell
             selection) and a test part (program test); the gateway cells form the count-split set.
  split (ii) serum as discovery unit and 2i as replication unit at full depth: the serum split-(i) bell and valley
             genes (discovery genes) are excluded from the representation that selects the 2i cells
             (gene-excluded replication set), then tested on the 2i counts; plus the coherence test.

Run order (outputs in work_dir/heldout/wot; about 1 h training, 4 h program test, 6 h replication and coherence):
  1. ``python prep.py``                         raw UMIs and cell tables (needs wot_cellcycle)
  2. ``python split_train.py serum`` and ``2i``  count split, training-part HVGs, S/G2M, BMI graph, BMI-scVI (GPU)
  3. ``python run_v2_real.py serum`` and ``2i``  split (i): interface test on the training part, program test on the test part
  4. ``python run_ii.py``                       split (ii): serum discovery genes replicated in 2i, coherence
The specificity nulls of nulls_and_fate/wot_nulls, the classifier of heldout/wot_classifier and several other analyses
reuse these helpers and outputs.

This module: paths (the original WOT inputs, embeddings and transport-map demo outputs in the archive), the on-disk
CSR store, cell tables, the null populations and depth matching by thinning. Storage: CSR matrices on disk as separate
.npy files (uint16 data/indices, int64 indptr) that are read through memory maps, so that 445M-nnz WOT matrices never
have to be held in RAM. Threads: environment variable ``WOT_THREADS`` (default 4).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

_NT = os.environ.get("WOT_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _NT)
os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache_wot")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

STEP4 = P.out("heldout/wot")  # this analysis
STEP3 = P.out("nulls/wot")  # specificity nulls (nulls_and_fate/wot_nulls)
SCR = STEP4 / "scratch"
DEMO = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
RAW = DEMO / "data/raw/wot_tutorial_input/data/ExprMatrix.h5ad"
EMB = {c: DEMO / f"outputs/wot_{c}/trained/embeddings.h5ad" for c in ("serum", "2i")}
HVG_H5 = {c: DEMO / f"data/prepared/traj_hvg_{c}.h5ad" for c in ("serum", "2i")}
FULL_H5 = {c: DEMO / f"data/prepared/traj_full_{c}.h5ad" for c in ("serum", "2i")}
HIST_SUMMARY = {c: DEMO / f"outputs/wot_{c}/trained/training_summary.json" for c in ("serum", "2i")}
# gateway cells of the top-percentile procedure of the original analysis, used for overlap counts only
HIST_REF = {c: DEMO / f"outputs/results/wot_{c}/MET_IPS" for c in ("serum", "2i")}
GATE1_YAML = P.CONFIG / "gate1_locked.yaml"
SPLIT_YAML = P.CONFIG / "split_choice.yaml"
CC_CELLS = {c: P.out("wot_cellcycle") / f"out/cells_{c}.csv.gz" for c in ("serum", "2i")}
CC_LISTS = P.out("wot_cellcycle") / "out/genelist_summary.json"
PY = P.PYTHON
A, B = "MET", "IPS"


def set_threads(n: int) -> None:
    """Set the thread environment variables to ``n`` (effective only before numerical libraries are imported)."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache_wot")))


def log(tag: str, msg: str) -> None:
    print(f"[{tag} {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ CSR store
class CSRStore:
    """CSR on disk: <dir>/{data,indices,indptr}.npy + meta.json (shape)."""

    def __init__(self, d: Path):
        self.d = Path(d)
        meta = json.loads((self.d / "meta.json").read_text())
        self.shape = tuple(meta["shape"])
        self.data = np.load(self.d / "data.npy", mmap_mode="r")
        self.indices = np.load(self.d / "indices.npy", mmap_mode="r")
        self.indptr = np.load(self.d / "indptr.npy")

    @staticmethod
    def create(d: Path, shape, nnz: int, data_dtype=np.uint16, index_dtype=np.uint16):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        data = np.lib.format.open_memmap(d / "data.npy", mode="w+", dtype=data_dtype, shape=(nnz,))
        ind = np.lib.format.open_memmap(d / "indices.npy", mode="w+", dtype=index_dtype, shape=(nnz,))
        (d / "meta.json").write_text(json.dumps({"shape": list(shape), "nnz": int(nnz)}))
        return data, ind

    @staticmethod
    def write(d: Path, X: "sparse.csr_matrix") -> None:
        X = sparse.csr_matrix(X)
        if X.nnz and X.data.max() > np.iinfo(np.uint16).max:
            raise ValueError("value exceeds uint16")
        data, ind = CSRStore.create(d, X.shape, X.nnz)
        data[:] = X.data.astype(np.uint16)
        ind[:] = X.indices.astype(np.uint16)
        data.flush(); ind.flush()
        np.save(Path(d) / "indptr.npy", X.indptr.astype(np.int64))

    def rows(self, rows=None, cols=None, dtype=np.float32) -> "sparse.csr_matrix":
        """Rows (any order) as CSR with int32 indices; optional column subset (array of indices)."""
        if rows is None:
            rows = np.arange(self.shape[0])
        rows = np.asarray(rows, dtype=np.int64)
        st, en = self.indptr[rows], self.indptr[rows + 1]
        lens = en - st
        ip = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        if rows.size and np.all(np.diff(rows) == 1):  # contiguous block
            a, b = st[0], en[-1]
            data = np.asarray(self.data[a:b]).astype(dtype)
            ind = np.asarray(self.indices[a:b]).astype(np.int32)
        else:
            gather = np.repeat(st - ip[:-1], lens) + np.arange(ip[-1], dtype=np.int64)
            data = np.asarray(self.data[gather]).astype(dtype)
            ind = np.asarray(self.indices[gather]).astype(np.int32)
        X = sparse.csr_matrix((data, ind, ip), shape=(rows.size, self.shape[1]))
        if cols is not None:
            X = X[:, np.asarray(cols)]
        return X

    def iter_chunks(self, chunk: int = 20000, dtype=np.float32):
        for a in range(0, self.shape[0], chunk):
            b = min(a + chunk, self.shape[0])
            yield a, b, self.rows(np.arange(a, b), dtype=dtype)


class RowMappedStore:
    """A CSRStore whose rows are addressed through a row map (condition cell order -> store row)."""

    def __init__(self, store: CSRStore, rowmap: np.ndarray):
        self.store, self.rowmap = store, np.asarray(rowmap, dtype=np.int64)
        self.shape = (self.rowmap.size, store.shape[1])

    def rows(self, rows=None, cols=None, dtype=np.float32):
        rows = np.arange(self.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
        return self.store.rows(self.rowmap[rows], cols=cols, dtype=dtype)

    def iter_chunks(self, chunk: int = 20000, dtype=np.float32):
        for a in range(0, self.shape[0], chunk):
            b = min(a + chunk, self.shape[0])
            yield a, b, self.rows(np.arange(a, b), dtype=dtype)


def umi_full(cond: str) -> RowMappedStore:
    """Full-depth raw UMIs of a condition in the embedding's cell order."""
    st = CSRStore(SCR / "umi_all")
    rowmap = np.load(SCR / f"rowmap_{cond}.npy")
    return RowMappedStore(st, rowmap)


def fold_store(cond: str, fold: str) -> CSRStore:
    return CSRStore(SCR / f"split_{cond}_{fold}")


def genes() -> np.ndarray:
    return np.load(SCR / "genes.npy", allow_pickle=False).astype(str)


def cells(cond: str) -> "pd.DataFrame":
    return pd.read_parquet(SCR / f"cells_{cond}.parquet")


def sha256(path: Path, block: int = 1 << 24) -> str:
    """SHA-256 with a cache keyed by (path, size, mtime) in scratch/sha_cache.json."""
    import hashlib

    path = Path(path)
    st = path.stat()
    ck = SCR / "sha_cache.json"
    cache = json.loads(ck.read_text()) if ck.exists() else {}
    key = f"{path}|{st.st_size}|{st.st_mtime}"
    if key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    cache = json.loads(ck.read_text()) if ck.exists() else {}
    cache[key] = h.hexdigest()
    ck.write_text(json.dumps(cache, indent=1))
    return cache[key]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson 95% interval of the proportion k / n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))



# ------------------------------------------------- populations and non-adjacent pairs of the specificity nulls
# (label, days) of the stable populations from which pseudo-boundaries are drawn; "" = cells without a wot_fine label
POPULATIONS = {
    "serum": [("P1", "MET", [5.0]), ("P2", "MET", [7.0]), ("P3", "Stromal", [15.5]),
              ("P4", "IPS", [15.5, 16.0, 16.5, 17.0, 17.5, 18.0]), ("P5", "Epithelial", [16.5, 17.0, 17.5, 18.0]),
              ("P6", "", [3.0])],
    "2i": [("P1", "MET", [5.0]), ("P2", "MET", [7.0]), ("P3", "Stromal", [9.5, 10.0, 10.5]),
           ("P4", "IPS", [15.5]), ("P5", "IPS", [17.0]), ("P6", "", [3.0])],
}
NONADJ_PAIRS = [("Neural", "IPS"), ("Stromal", "IPS"), ("D0", "IPS")]


def population_index(tab: pd.DataFrame, cond: str) -> dict:
    """Row indices of each null population of ``cond`` (label and day match)."""
    out = {}
    for name, lab, days in POPULATIONS[cond]:
        m = (tab["wot_fine"].to_numpy() == lab) & np.isin(tab["day"].to_numpy(), days)
        out[name] = np.flatnonzero(m)
    return out


def pair_labels(tab: pd.DataFrame, pair) -> np.ndarray:
    """Labels for a pair; 'D0' = all day-0 cells (unlabelled in wot_fine)."""
    lab = tab["wot_fine"].to_numpy().astype(object).copy()
    if "D0" in pair:
        lab[tab["day"].to_numpy() == 0.0] = "D0"
    return lab.astype(str)


# ------------------------------------------------- depth matching by thinning (WOT; used instead of a +-20% median-depth filter)
def thin_targets(L_null: np.ndarray, L_obs: np.ndarray) -> np.ndarray:
    """Quantile-matched target library sizes: the null cell with rank r gets the observed quantile (r+0.5)/n."""
    L_null = np.asarray(L_null, dtype=np.float64)
    r = np.argsort(np.argsort(L_null, kind="stable"), kind="stable")
    q = (r + 0.5) / L_null.size
    return np.quantile(np.asarray(L_obs, dtype=np.float64), q)


def thin_rows(U: sparse.csr_matrix, L: np.ndarray, target: np.ndarray, seed: int):
    """Binomial thinning of each row by min(1, target/L). Returns (thinned CSR float32, factors).
    ``L`` must be the full-gene library size of the rows and U all genes (so that the new L = row sums)."""
    U = sparse.csr_matrix(U)
    f = np.minimum(1.0, np.asarray(target, dtype=np.float64) / np.maximum(np.asarray(L, dtype=np.float64), 1))
    rng = np.random.default_rng(seed)
    x = np.rint(U.data).astype(np.int64)
    y = rng.binomial(x, np.repeat(f, np.diff(U.indptr)))
    V = sparse.csr_matrix((y.astype(np.float32), U.indices.copy(), U.indptr.copy()), shape=U.shape)
    V.eliminate_zeros()
    return V, f
