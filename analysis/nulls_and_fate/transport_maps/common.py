"""Shared paths and helpers for the WOT transport maps (2i/LIF maps on expression; Methods, "Data provenance and
transport maps").

Imported by the scripts of this folder (run from this folder, see run.py). All archive paths are read-only;
every output goes under OUT = <work_dir>/transport_maps. Some constants below (HVG_ANALYSIS, GROWTH_ORIG,
SCRIPTS, FIGS, FIGWOT1_SCRIPT) record archive locations of the original analysis and are not read by any script.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

OUT = P.out("transport_maps")
LOGS = OUT / "logs"
RES = OUT / "results"
FIGS = OUT / "figures"
TMAP_DIR_NEW = OUT / "tmaps"
TMAP_PREFIX_NEW = "wot_tmap_expr_traj_2i"   # new 2i maps, expression (tutorial) recipe
for _d in (LOGS, RES):
    _d.mkdir(parents=True, exist_ok=True)

# Inputs (read-only): the WOT project of the original analysis (tutorial expression input, growth prior)
WOT_PROJECT = P.original("wot_project")
HVG = {
    "serum": WOT_PROJECT / "data/adata/traj_hvg_serum.h5ad",
    "2i": WOT_PROJECT / "data/adata/traj_hvg_2i.h5ad",
}
# The copies the original analysis tree links to (results/inputs/wot_*_hvg.h5ad); archive folder names as stored
HVG_ANALYSIS = {
    "serum": P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/prepared/traj_hvg_serum.h5ad"),
    "2i": P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/prepared/traj_hvg_2i.h5ad"),
}
GROWTH = WOT_PROJECT / "data/growth_gs_init.txt"
GROWTH_ORIG = P.original("original/binary_mi_2025/wot/data/growth_gs_init.txt")

STORED_DIR = {
    "serum": P.original("original/binary_mi_2025/wot/data/wot_tmap_serum"),
    "2i": P.original("original/binary_mi_2025/wot/data/wot_tmap_2i"),
}
STORED_PREFIX = {"serum": "wot_tmap_serum_traj", "2i": "wot_tmap_bmi_traj_2i"}

# Original analysis tree (read-only): embeddings, gateway calls, historical F_iPSC
WOT_EXP = P.original("analysis/exp/wot")
EMB = {c: WOT_EXP / f"results/wot_{c}/trained/embeddings.h5ad" for c in ("serum", "2i")}
GW_DIR = {c: WOT_EXP / f"results/gateway/wot_{c}/MET_IPS" for c in ("serum", "2i")}
HIST_DIR = WOT_EXP / "results/derived/local_validation"
HIST_LOOKUP = {c: HIST_DIR / f"{c}_pipsc_lookup.csv.gz" for c in ("serum", "2i")}
HIST_JOINED = {c: HIST_DIR / f"{c}_joined_validation.csv.gz" for c in ("serum", "2i")}
SCRIPTS = WOT_EXP / "scripts"

# Inputs of the original 2i figure script fig_wot_1.py, whose step 3 computes F_iPSC; used by s3_fipsc.py to
# reproduce the values in that script's run log and by s1_sanity.py (d)
FIGWOT1_SCRIPT = P.original("original/binary_mi_2025/wot/figs/wot_2i/fig_wot_1.py")
FIGWOT1_EMB = WOT_PROJECT / "experiments/bmi_scvi_2i_20260203_220434/train/embeddings.h5ad"

# Recipe that reproduced the stored serum maps (WOT tutorial recipe; re-solve check in s1_sanity.py)
OT_PARAMS = dict(local_pca=30, growth_iters=3, epsilon=0.05, lambda1=1.0, lambda2=50.0)
OT_FIELDS = dict(day_field="day", growth_rate_field="cell_growth_rate")


def log(*a, file=None):
    msg = time.strftime("[%Y-%m-%d %H:%M:%S] ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    if file is not None:
        with open(file, "a") as fh:
            fh.write(msg + "\n")


def sha256(path: Path, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_index(h5: h5py.File, group: str) -> np.ndarray:
    """Index (cell ids) of an AnnData obs or var group in an open h5ad file, as str."""
    g = h5[group]
    key = g.attrs.get("_index", "_index")
    if key not in g:
        key = "index" if "index" in g else "_index"
    return np.asarray(g[key][:]).astype(str)


def read_obs_df(path: Path, cols=None) -> pd.DataFrame:
    import anndata as ad
    with h5py.File(path, "r") as h:
        obs = ad.io.read_elem(h["obs"])
    if cols is not None:
        obs = obs[cols]
    return obs


def parse_tmap_windows(tmap_dir: Path, prefix: str) -> list[dict]:
    """Sorted list of {path,t1,t2} for files named <prefix>_<t1>_<t2>.h5ad."""
    pat = re.compile(re.escape(prefix) + r"_([0-9.]+)_([0-9.]+)\.h5ad$")
    out = []
    for p in sorted(tmap_dir.glob(prefix + "_*.h5ad")):
        m = pat.search(p.name)
        if m:
            out.append({"path": p, "t1": float(m.group(1)), "t2": float(m.group(2))})
    out.sort(key=lambda r: r["t1"])
    return out


def read_tmap_ids(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h:
        return read_index(h, "obs"), read_index(h, "var")


def read_tmap_dense(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import anndata as ad
    a = ad.read_h5ad(path)
    X = a.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=np.float64), np.asarray(a.obs_names).astype(str), np.asarray(a.var_names).astype(str)


def row_normalise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of a transport map scaled to sum 1 (rows with sum 0 stay 0); returns (R, row sums)."""
    s = X.sum(axis=1)
    R = np.divide(X, s[:, None], out=np.zeros_like(X, dtype=np.float64), where=s[:, None] > 0)
    return R, s


def compare_maps(R_new: np.ndarray, R_old: np.ndarray, s_new=None, s_old=None, spearman=False) -> dict:
    """Agreement of two row-normalised maps of the same shape and cell order.

    Total variation per row is 0.5 * sum |R_new - R_old| (0 = identical rows, 1 = disjoint); the mean over rows is
    the re-solve criterion of s1_sanity.py. With s_new, s_old (row sums before normalisation) the relative
    difference of the row masses (growth) is reported too.
    """
    from scipy.stats import pearsonr, spearmanr
    tv = 0.5 * np.abs(R_new - R_old).sum(axis=1)
    out = {
        "pearson_flat_rownorm": float(pearsonr(R_new.ravel(), R_old.ravel()).statistic),
        "mean_total_variation_rows": float(tv.mean()),
        "median_total_variation_rows": float(np.median(tv)),
        "max_total_variation_rows": float(tv.max()),
    }
    if spearman:
        out["spearman_flat_rownorm"] = float(spearmanr(R_new.ravel(), R_old.ravel()).statistic)
    if s_new is not None and s_old is not None:
        rel = np.abs(s_new - s_old) / np.maximum(np.abs(s_old), 1e-300)
        out["median_rel_diff_row_sums"] = float(np.median(rel))
        out["max_rel_diff_row_sums"] = float(rel.max())
    return out


def load_growth(path: Path = GROWTH) -> pd.Series:
    """Growth prior per cell id (column cell_growth_rate of growth_gs_init.txt)."""
    g = pd.read_csv(path, sep=None, engine="python")
    return g.set_index(g.columns[0])["cell_growth_rate"].astype(float)


def build_expression_adata(cond: str, cell_ids=None, days=None):
    """AnnData of raw integer UMI counts on the 1,479 HVGs (float64), with obs day and
    cell_growth_rate, as in the probe that re-solved the stored serum maps. If cell_ids is
    given, rows are taken in that order and `days` (same length) is used for obs['day'];
    otherwise all cells with the file's obs['day']."""
    import anndata as ad
    import scipy.sparse as sp
    a = ad.read_h5ad(HVG[cond])
    M = a.X
    if not sp.issparse(M):
        M = sp.csr_matrix(M)
    obs_names = np.asarray(a.obs_names).astype(str)
    if cell_ids is not None:
        pos = pd.Series(np.arange(len(obs_names)), index=obs_names).reindex(cell_ids)
        if pos.isna().any():
            raise RuntimeError(f"{int(pos.isna().sum())} cells missing from {HVG[cond]}")
        take = pos.to_numpy(int)
        M = M[take]
        ids = np.asarray(cell_ids).astype(str)
        day = np.asarray(days, dtype=float)
    else:
        ids = obs_names
        day = pd.to_numeric(a.obs["day"]).to_numpy(float)
    obs = pd.DataFrame(index=pd.Index(ids))
    obs["day"] = day
    g = load_growth().reindex(ids)
    if g.isna().any():
        raise RuntimeError(f"{int(g.isna().sum())} cells lack a growth prior")
    obs["cell_growth_rate"] = g.to_numpy(float)
    var = pd.DataFrame(index=pd.Index(np.asarray(a.var_names).astype(str)))
    return ad.AnnData(X=sp.csr_matrix(M).astype(np.float64), obs=obs, var=var)


def versions() -> dict:
    import importlib.metadata as md
    out = {"python": sys.version.split()[0], "executable": sys.executable}
    for p in ("wot", "anndata", "numpy", "scipy", "pandas", "scikit-learn", "cellrank", "scanpy", "h5py", "matplotlib"):
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    out["threads"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "NUMBA_NUM_THREADS")}
    return out


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=1, default=default))
