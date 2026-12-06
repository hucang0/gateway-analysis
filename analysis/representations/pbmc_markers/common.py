"""Shared helpers of the PBMC marker task, all-cell HVG version (its split, thinning draws, truth markers and
functions are reused unchanged by the fold-HVG analysis; see run.py): paths, config, split, thinning, data builders,
matched-cluster rule.

Settings come from config_allcell.yaml; the input is the full PBMC matrix of the archive (FULL), whose layers['counts']
hold the stored 2,000 all-cell HVGs and whose .raw holds log-normalized expression of all 3,346 genes. Outputs of the
all-cell HVG analysis (split_AB.csv, thinning_draws.csv, truth_markers_halfB.csv) are under
P.out("pbmc_markers_allcell_hvg").
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = P.out("pbmc_markers_allcell_hvg")             # outputs of the all-cell HVG analysis
CFG = yaml.safe_load((Path(__file__).resolve().parent / "config_allcell.yaml").read_text())
FULL = P.original(CFG["inputs"]["full_data"])
RARE = CFG["design"]["rare_label"]
LABEL_KEY = CFG["design"]["label_key"]
LEVELS = CFG["design"]["levels"]
LAT, MOD, LOG = HERE / "latents", HERE / "models", HERE / "logs"


def set_threads(n: int) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(n)


def replicate_ids():
    """Replicate ids '<level>_d<draw>_s<seed>' (2 levels x 5 thinning draws x 5 training seeds = 50)."""
    out = []
    for tag in LEVELS:
        for d in range(len(CFG["design"]["thin_seeds"][tag])):
            for s in CFG["design"]["train_seeds"]:
                out.append(f"{tag}_d{d}_s{s}")
    return out


def parse_rid(rid: str):
    tag, d, s = rid.split("_")
    return tag, int(d[1:]), int(s[1:])


# ----------------------------------------------------------------------------- split and thinning (labels only)
def read_labels():
    """Cell names and cell-type labels of the full matrix, read from obs only (no counts)."""
    import h5py
    import anndata as ad
    with h5py.File(FULL, "r") as f:
        obs = ad.io.read_elem(f["obs"])
    return obs.index.to_numpy(), obs[LABEL_KEY].astype(str).to_numpy()


def make_split(labels: np.ndarray) -> np.ndarray:
    """Half A/B split, stratified by label. Returns a boolean mask: True = half A."""
    rng = np.random.default_rng(CFG["design"]["split_seed"])
    in_a = np.zeros(len(labels), dtype=bool)
    for ct in sorted(np.unique(labels)):
        idx = np.where(labels == ct)[0]
        perm = rng.permutation(idx)
        in_a[perm[: len(idx) // 2]] = True
    return in_a


def load_split():
    df = pd.read_csv(HERE / "split_AB.csv")
    return df


def thinned_rows(tag: str, d: int, split_df: pd.DataFrame) -> np.ndarray:
    """CD8 thinning. Rows (file order, sorted) of the thinned half A for draw d of level tag."""
    lab = split_df[LABEL_KEY].to_numpy()
    in_a = (split_df["half"] == "A").to_numpy()
    cd8_a = np.where(in_a & (lab == RARE))[0]
    other_a = np.where(in_a & (lab != RARE))[0]
    n_keep = int(round(LEVELS[tag] * len(cd8_a)))
    rng = np.random.default_rng(CFG["design"]["thin_seeds"][tag][d])
    kept = rng.choice(cd8_a, size=n_keep, replace=False)
    return np.sort(np.concatenate([other_a, kept]))


# ----------------------------------------------------------------------------- data builders
def load_full():
    import anndata as ad
    return ad.read_h5ad(FULL)


def training_adata(full, rows):
    """Counts-only AnnData for the trainers of dense_train.py (layer 'counts', stored 2,000 HVGs).

    obs['_scvi_index'] is the row position, which BMI-scVI uses to look up the minibatch block of the cell x cell
    matrix."""
    import anndata as ad
    X = full.layers["counts"][rows].copy()
    a = ad.AnnData(X=X.copy(), obs=full.obs.iloc[rows][[LABEL_KEY]].copy(), var=pd.DataFrame(index=full.var_names.copy()))
    a.layers["counts"] = X
    a.obs["_scvi_index"] = np.arange(a.n_obs, dtype=int)
    return a


def refit_pca(full, rows, n=10):
    """PCA (n components) refit on the given rows: counts -> CP10k -> log1p -> scale (clip 10) -> arpack PCA."""
    import scanpy as sc
    import anndata as ad
    a = ad.AnnData(X=full.layers["counts"][rows].astype(np.float32).copy(),
                   var=pd.DataFrame(index=full.var_names.copy()))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=n, svd_solver="arpack", random_state=0)
    return np.asarray(a.obsm["X_pca"], dtype=np.float32)


def raw_expression(full, rows):
    """Log-normalized expression over all 3,346 genes (.raw), as a CSR float32 matrix, plus gene names."""
    import scipy.sparse as sp
    X = full.raw.X[rows]
    X = sp.csr_matrix(X, dtype=np.float32)
    return X, np.asarray(full.raw.var_names)


# ----------------------------------------------------------------------------- matched cluster
def matched_cluster(clusters: np.ndarray, rare: np.ndarray) -> dict:
    """Matched cluster: argmax F1; ties -> larger overlap, smaller size, lower label (integer if possible)."""
    nR = int(rare.sum())
    best = None
    labs = pd.unique(clusters)
    def lab_key(c):
        try:
            return (0, int(c), "")
        except (TypeError, ValueError):
            return (1, 0, str(c))
    for c in labs:
        m = clusters == c
        size = int(m.sum())
        tp = int((m & rare).sum())
        f1 = 2 * tp / (size + nR) if (size + nR) > 0 else 0.0
        key = (-f1, -tp, size, lab_key(c))
        if best is None or key < best[0]:
            best = (key, c, f1, tp, size)
    _, c, f1, tp, size = best
    return {"cluster": c, "f1": f1, "precision": tp / size if size else 0.0, "recall": tp / nR if nR else 0.0,
            "size": size, "tp": tp, "n_clusters": int(len(labs))}
