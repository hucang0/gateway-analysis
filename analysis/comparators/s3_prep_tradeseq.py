"""Python part of the Slingshot + tradeSeq comparison (Extended Data Fig. 14): per boundary that passes the
interface test, export the inputs for s3_tradeseq.R.

Cells = A- or B-labelled cells (labels only). Representation = PCA(10) of log1p(CP10k) on 2,000
HVGs (seurat flavour) computed on those cells. If |A∪B| > MAX_FIT (1,000), a simple random subsample of
MAX_FIT cells (seed 42) is flagged for fitGAM. Counts of the fitGAM cells (genes detected in
>= max(3, 1%) of them) are written as raw CSR arrays for R.

Writes tradeseq/<tag>/{cells.csv, genes.txt, counts_{data,indices,indptr}.bin, prep.json}.
Usage: python s3_prep_tradeseq.py [dataset ...]   (PREP_SKIP = comma-separated boundary tags to skip)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from common import STEP, cap_threads, emb_path, label_key, log, passing_boundaries

cap_threads(1)

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

from _lib.core import data  # noqa: E402

MAX_FIT = 1000  # cells per fitGAM, for runtime (fitGAM ~1.8 s per 1,000 cells per gene-worker; 23 boundaries at 2,000 cells ~ 18 h at 2 workers).
SEED_SUB = 42
import os  # noqa: E402
SKIP = set(filter(None, os.environ.get("PREP_SKIP", "").split(",")))


WOT_RAW = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/raw/wot_tutorial_input/data/ExprMatrix.h5ad")


def wot_raw_counts(names_needed, var_expected, chunk=20000):
    """Raw UMIs for WOT cells, recovered from the tutorial log1p(CP10k) matrix:
    v = expm1(x), s = min nonzero v, k = v/s, counts = rint(k); a cell is usable if max|k - rint(k)| < 0.01.
    The embedding `counts` layer is rint(expm1(log1p CP10k)) (cells sum to ~10,000) and is NOT used."""
    import h5py
    from scipy import sparse

    with h5py.File(WOT_RAW, "r") as f:
        obs = f["obs"][:]
        rnames = np.array([r[0].decode() if isinstance(r[0], bytes) else str(r[0]) for r in obs])
        genes = np.array([r[0].decode() if isinstance(r[0], bytes) else str(r[0]) for r in f["var"][:]])
        assert list(genes) == list(var_expected), "ExprMatrix genes differ from the embedding var"
        pos = pd.Index(rnames).get_indexer(names_needed)
        assert (pos >= 0).all(), "cells missing from ExprMatrix"
        ip = f["X/indptr"][:].astype(np.int64)
        want = np.zeros(rnames.size, bool)
        want[pos] = True
        mats = {}
        for a0 in range(0, rnames.size, chunk):
            b0 = min(rnames.size, a0 + chunk)
            sel = np.flatnonzero(want[a0:b0])
            if sel.size == 0:
                continue
            d = f["X/data"][ip[a0]:ip[b0]]
            ind = f["X/indices"][ip[a0]:ip[b0]]
            sub = sparse.csr_matrix((d, ind, ip[a0:b0 + 1] - ip[a0]), shape=(b0 - a0, genes.size))[sel]
            for i, r in zip(sel + a0, range(sel.size)):
                mats[i] = sub[r]
    Xl = sparse.vstack([mats[i] for i in pos], format="csr")
    v = np.expm1(Xl.data.astype(np.float64))
    nnz = np.diff(Xl.indptr)
    s = np.minimum.reduceat(v, Xl.indptr[:-1])
    k = v / np.repeat(s, nnz)
    r = np.rint(k)
    dev = np.maximum.reduceat(np.abs(k - r), Xl.indptr[:-1])
    U = sparse.csr_matrix((r.astype(np.float32), Xl.indices.copy(), Xl.indptr.copy()), shape=Xl.shape)
    return U, dev


def prep_boundary(ds, a, b, tag, names, labels, var):
    """Write the tradeSeq inputs of one boundary to tradeseq/<tag>/: cells (with PCA coordinates and the
    fitGAM subsample flag), tested genes and raw counts of the fitGAM cells."""
    out = STEP / "tradeseq" / tag
    out.mkdir(parents=True, exist_ok=True)
    rows = np.flatnonzero(np.isin(labels, [a, b]))
    raw_note = "embedding counts layer (raw UMIs)"
    n_excluded = 0
    if ds.startswith("wot_"):
        X, dev = wot_raw_counts(names[rows], var)
        ok = dev < 0.01
        n_excluded = int((~ok).sum())
        rows, X = rows[ok], X[ok]
        raw_note = "raw UMIs recovered from ExprMatrix.h5ad; the embedding counts layer is rounded CP10k"
    else:
        X = data.read_counts_rows(str(emb_path(ds)), rows)  # cells x all genes
    X.sort_indices()
    lib = np.asarray(X.sum(1)).ravel()
    A = ad.AnnData(X=X.astype(np.float32), obs=pd.DataFrame(index=names[rows]), var=pd.DataFrame(index=var))
    A.var_names_make_unique()
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    sc.pp.highly_variable_genes(A, n_top_genes=2000, flavor="seurat")
    sc.pp.pca(A, n_comps=10, random_state=0, mask_var="highly_variable")
    n = rows.size
    if n > MAX_FIT:
        fit = np.sort(np.random.default_rng(SEED_SUB).choice(n, MAX_FIT, replace=False))
    else:
        fit = np.arange(n)
    in_fit = np.zeros(n, bool)
    in_fit[fit] = True
    cells = pd.DataFrame({"obs_name": names[rows], "row": rows, "label": labels[rows], "logL": np.log(lib), "in_fit": in_fit})
    for j in range(10):
        cells[f"PC{j + 1}"] = A.obsm["X_pca"][:, j]
    cells.to_csv(out / "cells.csv", index=False)
    Xf = X[fit]
    det = np.asarray((Xf > 0).sum(0)).ravel()
    min_det = max(3, int(np.ceil(0.01 * fit.size)))
    keep = np.flatnonzero(det >= min_det)
    Xg = Xf[:, keep].tocsr()
    Xg.sort_indices()
    Xg.data.astype(np.float64).tofile(out / "counts_data.bin")
    Xg.indices.astype(np.int32).tofile(out / "counts_indices.bin")
    Xg.indptr.astype(np.int64).tofile(out / "counts_indptr.bin")
    pd.Series(np.asarray(var)[keep]).to_csv(out / "genes.txt", index=False, header=False)
    info = {"dataset": ds, "a": a, "b": b, "n_AB": int(n), "n_A": int((labels[rows] == a).sum()), "n_B": int((labels[rows] == b).sum()),
            "n_fit": int(fit.size), "subsampled": bool(n > MAX_FIT), "subsample_seed": SEED_SUB if n > MAX_FIT else None,
            "n_fit_A": int((labels[rows][fit] == a).sum()), "n_fit_B": int((labels[rows][fit] == b).sum()),
            "min_detected_cells": min_det, "n_genes_tested": int(keep.size), "n_genes_total": int(len(var)), "nnz": int(Xg.nnz),
            "pca": "PCA(10) of log1p(CP10k), 2,000 seurat HVGs on A∪B cells, random_state 0",
            "counts_source": raw_note, "n_cells_excluded_nonintegral": n_excluded, "median_library_size": float(np.median(lib))}
    json.dump(info, open(out / "prep.json", "w"), indent=1)
    return info


def main(only=None):
    B = passing_boundaries()
    if only:
        B = B[B.dataset.isin(only)]
    for ds, sub in B.groupby("dataset", sort=False):
        p = str(emb_path(ds))
        names = data.read_obs_names(p)
        labels = data.read_obs_column(p, label_key(ds))
        var = data.read_var_names(p)
        for _, r in sub.iterrows():
            if r["tag"] in SKIP:
                continue
            info = prep_boundary(ds, r["a"], r["b"], r["tag"], names, labels, var)
            log(f"{r['tag']}: n_AB={info['n_AB']} fit={info['n_fit']} genes={info['n_genes_tested']}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
