"""WOT same-day comparisons helpers: paths, read-only CSR store reader, matching, effect-size statistics.

The choices follow Methods, "WOT same-day comparisons". Also imported by nulls_and_fate/fate_vs_daynull.
Environment: STEP_THREADS (default 6) caps the BLAS/numba threads.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

N_THREADS = int(os.environ.get("STEP_THREADS", "6"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)
os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache_wot_sameday")))
sys.dont_write_bytecode = True  # no __pycache__ for the modules imported after this point

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

STEP = P.out("wot_sameday")
OUT = STEP / "out"
SCR = STEP / "scratch"
CELLCYCLE = P.out("wot_cellcycle")
HELDOUT = P.out("heldout/wot")
CONTACT_SETS = P.out("comparators") / "contact_sets"
TMAPS = P.out("transport_maps") / "results"
GATE1_YAML = P.CONFIG / "gate1_locked.yaml"
# archive folder of the original WOT gateway analysis (embeddings, original gateway scores, WOT tutorial input);
# the folder name is kept as stored in the archive
DEMO = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
GMX = DEMO / "data/raw/wot_tutorial_input/data/gene_sets.gmx"
EMB = {c: DEMO / f"outputs/wot_{c}/trained/embeddings.h5ad" for c in ("serum", "2i")}
HIST_REF = {c: DEMO / f"outputs/results/wot_{c}/MET_IPS" for c in ("serum", "2i")}
CONDS = ("serum", "2i")
SEED_MATCH = 12011
SEED_BOOT_A1, SEED_REMATCH_A1, SEED_BOOT_A2, SEED_BOOT_A3 = 12021, 12022, 12031, 12041
B_BOOT, B_REMATCH = 2000, 1000   # stratified bootstrap replicates; re-matching bootstrap replicates (A1 primary)
N_CTRL, MAX_DDEC = 5, 2          # up to 5 controls per gateway cell, depth deciles at most 2 apart


def log(tag: str, msg: str) -> None:
    print(f"[{tag} {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def save_json(path: Path, obj) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=2, default=conv))


# ----------------------------------------------------------------------------- CSR store (read-only)
class CSRStore:
    """Read-only view of a CSR store of the held-out WOT analysis (<dir>/{data,indices,indptr}.npy + meta.json)."""

    def __init__(self, d: Path, rowmap: np.ndarray | None = None):
        self.d = Path(d)
        meta = json.loads((self.d / "meta.json").read_text())
        self.ncol = int(meta["shape"][1])
        self.data = np.load(self.d / "data.npy", mmap_mode="r")
        self.indices = np.load(self.d / "indices.npy", mmap_mode="r")
        self.indptr = np.load(self.d / "indptr.npy")
        self.rowmap = None if rowmap is None else np.asarray(rowmap, dtype=np.int64)
        self.nrow = int(meta["shape"][0]) if rowmap is None else self.rowmap.size

    def rows(self, rows: np.ndarray) -> sparse.csr_matrix:
        """CSR matrix (float32) of the given rows, in the given order (rows index the rowmap if one is set)."""
        rows = np.asarray(rows, dtype=np.int64)
        if self.rowmap is not None:
            rows = self.rowmap[rows]
        st, en = self.indptr[rows], self.indptr[rows + 1]
        lens = en - st
        ip = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        if rows.size and np.all(np.diff(rows) == 1):
            data = np.asarray(self.data[st[0]:en[-1]]).astype(np.float32)
            ind = np.asarray(self.indices[st[0]:en[-1]]).astype(np.int32)
        else:
            gather = np.repeat(st - ip[:-1], lens) + np.arange(ip[-1], dtype=np.int64)
            data = np.asarray(self.data[gather]).astype(np.float32)
            ind = np.asarray(self.indices[gather]).astype(np.int32)
        return sparse.csr_matrix((data, ind, ip), shape=(rows.size, self.ncol))

    def all_rows(self, chunk: int = 20000) -> sparse.csr_matrix:
        blocks = [self.rows(np.arange(a, min(a + chunk, self.nrow))) for a in range(0, self.nrow, chunk)]
        return sparse.vstack(blocks, format="csr")


def test_fold(cond: str) -> CSRStore:
    """Test (held-out) fold of the count split of one condition, rows in the cell order of cells_<cond>."""
    return CSRStore(HELDOUT / "scratch" / f"split_{cond}_test")


def full_depth(cond: str) -> CSRStore:
    """Full-depth raw UMI counts of one condition (store of all WOT cells; this condition's rows via rowmap_<cond>)."""
    return CSRStore(HELDOUT / "scratch" / "umi_all", rowmap=np.load(HELDOUT / "scratch" / f"rowmap_{cond}.npy"))


def genes() -> np.ndarray:
    return np.load(HELDOUT / "scratch" / "genes.npy", allow_pickle=False).astype(str)


def cells(cond: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"cells_{cond}.parquet")


# ----------------------------------------------------------------------------- matching
def within_library_decile(library: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Decile of L within each library over all its cells: floor(10 (rank-1)/n), rank method 'first'."""
    s = pd.DataFrame({"lib": library, "L": L})
    r = s.groupby("lib")["L"].rank(method="first").to_numpy()
    n = s.groupby("lib")["L"].transform("size").to_numpy()
    return np.floor(10.0 * (r - 1) / n).astype(np.int16)


def match_controls(gw: np.ndarray, pool_mask: np.ndarray, library: np.ndarray, phase: np.ndarray,
                   decile: np.ndarray, rng: np.random.Generator, n_ctrl: int = N_CTRL, max_ddec: int = MAX_DDEC):
    """Per gateway cell (index order): up to n_ctrl distinct pool cells of the same library and phase with
    |Δdecile| <= max_ddec, nearest decile first, ties at random. With replacement across gateway cells.
    Returns list of (controls array, |Δdecile| array)."""
    pool = np.flatnonzero(pool_mask)
    key = pd.Series(pool).groupby([library[pool], phase[pool]]).apply(lambda s: s.to_numpy())
    groups = {k: v for k, v in key.items()}
    out = []
    for g in gw:
        cand = groups.get((library[g], phase[g]))
        if cand is None:
            out.append((np.empty(0, np.int64), np.empty(0, np.int16)))
            continue
        dd = np.abs(decile[cand].astype(np.int32) - int(decile[g]))
        ok = dd <= max_ddec
        cand, dd = cand[ok], dd[ok]
        if cand.size == 0:
            out.append((np.empty(0, np.int64), np.empty(0, np.int16)))
            continue
        tie = rng.random(cand.size)
        o = np.lexsort((tie, dd))[:n_ctrl]
        out.append((cand[o].astype(np.int64), dd[o].astype(np.int16)))
    return out


def matched_long(gw: np.ndarray, matches, role: str) -> pd.DataFrame:
    """Long table of matched sets: one row per (gateway cell, control) with the decile distance."""
    rows = []
    for i, (g, (c, dd)) in enumerate(zip(gw, matches)):
        for cc, d in zip(c, dd):
            rows.append((i, int(g), int(cc), int(d), role))
    return pd.DataFrame(rows, columns=["set_id", "gateway", "control", "ddecile", "pool"])


def smd(x_t: np.ndarray, x_c: np.ndarray) -> float:
    """Standardised mean difference with the pooled SD sqrt((var_t + var_c) / 2); NaN if undefined."""
    x_t, x_c = np.asarray(x_t, float), np.asarray(x_c, float)
    s = np.sqrt((np.var(x_t, ddof=1) + np.var(x_c, ddof=1)) / 2) if x_t.size > 1 and x_c.size > 1 else np.nan
    return float((x_t.mean() - x_c.mean()) / s) if s and np.isfinite(s) and s > 0 else float("nan")


# ----------------------------------------------------------------------------- statistics
def order_ci(v: np.ndarray, lo: float = 0.025, hi: float = 0.975) -> tuple[float, float]:
    """Percentile CI by order statistics (well defined with +-inf)."""
    v = np.sort(np.asarray(v, dtype=float))
    v = v[~np.isnan(v)]
    B = v.size
    if B == 0:
        return (float("nan"), float("nan"))
    i_lo = int(np.floor(lo * B))
    i_hi = int(np.ceil(hi * B)) - 1
    return float(v[min(max(i_lo, 0), B - 1)]), float(v[min(max(i_hi, 0), B - 1)])


def mh_log_or(y_gw: np.ndarray, c_top: np.ndarray, m: np.ndarray) -> float:
    """Mantel-Haenszel log-OR over 1:m_i matched sets. y_gw in {0,1}; c_top = #controls with Y=1.

    Each set is a 2 x 2 table with n = m + 1 cells: OR_MH = sum y_gw (m - c_top) / n / sum (1 - y_gw) c_top / n.
    Returns +inf or -inf when only one of the two sums is 0, NaN when both are.
    """
    y_gw, c_top, m = (np.asarray(a, float) for a in (y_gw, c_top, m))
    n = m + 1.0
    num = np.sum(y_gw * (m - c_top) / n)
    den = np.sum((1.0 - y_gw) * c_top / n)
    if den == 0 and num == 0:
        return float("nan")
    if den == 0:
        return float("inf")
    if num == 0:
        return float("-inf")
    return float(np.log(num / den))


def strata_boot_index(strata: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """B x n index matrix: resample with replacement within each stratum (sizes fixed)."""
    strata = np.asarray(strata)
    n = strata.size
    idx = np.empty((B, n), dtype=np.int64)
    for s in pd.unique(strata):
        pos = np.flatnonzero(strata == s)
        idx[:, pos] = pos[rng.integers(0, pos.size, size=(B, pos.size))]
    return idx


def fisher_pool(rhos: np.ndarray, ns: np.ndarray) -> tuple[float, float, float]:
    """IVW pooled Spearman on Fisher z: weights (n-3)/1.06. Returns (rho_pooled, z_stat, p_two_sided)."""
    from scipy import stats
    rhos, ns = np.asarray(rhos, float), np.asarray(ns, float)
    ok = np.isfinite(rhos) & (ns > 3)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    z = np.arctanh(np.clip(rhos[ok], -0.999999, 0.999999))
    w = (ns[ok] - 3.0) / 1.06
    zbar = np.sum(w * z) / np.sum(w)
    zs = zbar * np.sqrt(np.sum(w))
    return float(np.tanh(zbar)), float(zs), float(2 * stats.norm.sf(abs(zs)))


def rank_avg(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(x, method="average")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation (average ranks for ties); NaN if either variable is constant."""
    rx, ry = rank_avg(x), rank_avg(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
