"""Shared helpers of the PBMC marker task with fold-internal HVGs (Extended Data Fig. 7b; Extended Data Fig. 8;
result table R1; Methods "PBMC benchmark"). Imports the code of the all-cell HVG analysis (common.py,
graph_common.py, cluster_markers.py, scoring.py, build_graphs.py, paired_stats.py, train_worker.py; all in this
folder) unchanged and adds only the fold-HVG pieces (see run.py for the two HVG versions).

Added here: per-draw HVG selection on the thinned half A (the same scanpy call as for the stored all-cell set),
per-cell recovery of integer counts for any gene of .raw, and fold-HVG versions of common.py's `training_adata` and
`refit_pca` (same code, other genes). Settings: config.yaml. Outputs go to P.out("pbmc_markers").
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

CODE = Path(__file__).resolve().parent                # this folder (code of both HVG versions, configuration)
HERE = P.out("pbmc_markers")                          # outputs of this analysis
ALLCELL = P.out("pbmc_markers_allcell_hvg")           # outputs of the all-cell HVG analysis (split, thinning, truth)
ALLCELL_GR = P.out("pbmc_graphs_allcell_hvg")         # outputs of the all-cell HVG graph arms
sys.path.insert(0, str(CODE))
import common as CA  # noqa: E402  (split, thinning, training_adata, refit_pca, raw_expression, matched_cluster)

CFG = yaml.safe_load((CODE / "config.yaml").read_text())
LEVELS = CA.LEVELS
LAT, MOD, LOG, GR, CL, PARTS, HVG, CHK = (HERE / x for x in ("latents", "models", "logs", "graphs", "clusters", "parts",
                                                            "hvg", "check"))
# Arm -> tier (1: PCA, scVI, BMI-scVI; 2: degree-matched graph arms; 3: optional 32-NN graph arms). Kept for
# reference; analyze.py defines its own arm lists per tier.
TIER = {"pca10": 1, "scvi": 1, "bmi": 1, "mse_dm": 2, "pearson_dm": 2, "mse_k32": 3, "pearson_k32": 3}


def set_threads(n: int) -> None:
    CA.set_threads(n)


def draws():
    """(level, draw) pairs: 2 levels x 5 thinning draws."""
    return [(t, d) for t in LEVELS for d in range(len(CA.CFG["design"]["thin_seeds"][t]))]


def replicate_ids():
    return CA.replicate_ids()


def load_module(name: str, path: Path, argv=None):
    """Import a script of the all-cell HVG analysis as a module under a unique name (some parse argv at import time)."""
    saved = sys.argv
    try:
        sys.argv = [str(path)] + list(argv or [])
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    return mod


# ----------------------------------------------------------------------------- counts and HVGs
def recover_counts(full):
    """Integer counts for all .raw genes, per cell: expm1(x) * L_i / 1e4 with L_i from the stored HVG counts.

    .raw.X is log1p(CP10k) with the library L_i taken over all 3,346 genes, so on the stored HVGs
    expm1(x) = count * 1e4 / L_i, and L_i = sum(stored HVG counts) / sum(expm1(x) over the HVGs) * 1e4. Each cell is
    rescaled on its own (no information from other cells). Returns (CSR float32 counts, cells x .raw genes; .raw gene
    names; report). Exactness is asserted on the stored HVGs and on the row sums."""
    import scipy.sparse as sp
    R = sp.csr_matrix(full.raw.X, dtype=np.float64)
    genes = np.asarray(full.raw.var_names).astype(str)
    E = R.copy()
    E.data = np.expm1(E.data)
    gidx = pd.Index(genes).get_indexer(np.asarray(full.var_names).astype(str))
    assert (gidx >= 0).all() and np.all(np.diff(gidx) > 0)
    S = sp.csr_matrix(full.layers["counts"], dtype=np.float64)
    L = np.asarray(S.sum(1)).ravel() / np.asarray(E[:, gidx].sum(1)).ravel() * 1e4
    rep = {"library_max_dev_from_integer": float(np.abs(L - np.round(L)).max())}
    L = np.round(L)
    Cn = (sp.diags(L / 1e4) @ E).tocsr()
    rep["counts_max_dev_from_integer"] = float(np.abs(Cn.data - np.round(Cn.data)).max())
    Cn.data = np.round(Cn.data)
    Cn.eliminate_zeros()
    rep["equal_on_stored_hvgs"] = bool(abs(Cn[:, gidx] - S).max() == 0)
    rep["rowsum_equals_library"] = bool(np.array_equal(np.asarray(Cn.sum(1)).ravel(), L))
    assert rep["equal_on_stored_hvgs"] and rep["rowsum_equals_library"] and rep["counts_max_dev_from_integer"] < 1e-2
    Cn = Cn.astype(np.float32)
    Cn.sort_indices()
    return Cn, genes, rep


def select_hvg(full, rows):
    """2,000 HVGs of the given rows (scanpy highly_variable_genes, flavor 'seurat', on the log-normalized .raw).

    This is the call that selected the stored all-cell HVG set, here applied to the thinned half A of one draw only.
    Returns (HVG names in .raw order, per-gene table of means and dispersions)."""
    import anndata as ad
    import scanpy as sc
    import scipy.sparse as sp
    genes = np.asarray(full.raw.var_names).astype(str)
    a = ad.AnnData(X=sp.csr_matrix(full.raw.X[rows], dtype=np.float32), var=pd.DataFrame(index=genes))
    sc.pp.highly_variable_genes(a, n_top_genes=CFG["hvg"]["n_top_genes"])
    hv = a.var["highly_variable"].to_numpy()
    return genes[hv], a.var[["means", "dispersions", "dispersions_norm", "highly_variable"]].copy()


def hvg_path(tag, d):
    return HVG / f"{tag}_d{d}.txt"


def fold_hvgs(tag, d):
    return np.asarray(hvg_path(tag, d).read_text().split(), dtype=object).astype(str)


def gene_counts(counts_all, all_genes, rows, genes):
    """Counts of `genes` (in .raw order) for `rows`, as CSR float32 (layout of common.training_adata's layers['counts'])."""
    import scipy.sparse as sp
    gidx = pd.Index(all_genes).get_indexer(genes)
    assert (gidx >= 0).all() and np.all(np.diff(gidx) > 0), "genes must be in .raw order"
    X = sp.csr_matrix(counts_all[rows][:, gidx], dtype=np.float32)
    X.sort_indices()
    return X


def training_adata_genes(full, counts_all, all_genes, rows, genes):
    """common.training_adata with another gene set (same layout: X = layers['counts'], obs, _scvi_index)."""
    import anndata as ad
    X = gene_counts(counts_all, all_genes, rows, genes)
    a = ad.AnnData(X=X.copy(), obs=full.obs.iloc[rows][[CA.LABEL_KEY]].copy(), var=pd.DataFrame(index=pd.Index(genes)))
    a.layers["counts"] = X
    a.obs["_scvi_index"] = np.arange(a.n_obs, dtype=int)
    return a


def refit_pca_genes(counts_rows, genes, n=10):
    """common.refit_pca on a given counts matrix (same pipeline)."""
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(X=counts_rows.astype(np.float32).copy(), var=pd.DataFrame(index=pd.Index(genes)))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=n, svd_solver="arpack", random_state=0)
    return np.asarray(a.obsm["X_pca"], dtype=np.float32)


def graph_path(tag, d, arm, root=None):
    return (root or GR) / f"{tag}_d{d}_{arm}.npz"
