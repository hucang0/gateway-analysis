#!/usr/bin/env python
"""WOT held-out analyses, step 2, split (i), training side: theta -> NB count split -> HVGs, S/G2M, BMI graph and
BMI-scVI on the training part only (run order in wotlib.py; Methods, "Count splitting and held-out designs").

    python split_train.py serum|2i [--stages theta split hvg cc train]

theta (per-gene NB size) is estimated on the full-depth raw UMIs, as count splitting requires; epsilon and tau_UMI come
from config/split_choice.yaml. Nothing downstream of the split reads the test part except the program test. The
BMI-scVI settings are those of the original WOT model (its training_summary.json); the HVG number (1,479) is that of
the original model's input. The "train" stage needs a CUDA GPU in practice.

Inputs: prep.py outputs, wot_cellcycle gene lists, archive training summary and HVG file.
Outputs (work_dir/heldout/wot): scratch/split_<cond>_{train,test}/ (uint16 CSR), out/train_<cond>/ (theta, fold
library sizes, HVGs, S/G2M, latent.npy, training summary), scratch/bmi_train_<cond>_{idx,wt}.npy, scratch/model_train_<cond>.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wotlib as W  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import split as V2split  # noqa: E402  (V2split = the analysis library's count-split module)

ap = argparse.ArgumentParser()
ap.add_argument("cond", choices=["serum", "2i"])
ap.add_argument("--stages", nargs="*", default=["theta", "split", "hvg", "cc", "train"])
args = ap.parse_args()
C = args.cond
TAG = f"split-{C}"
OUTD = W.STEP4 / "out" / f"train_{C}"
OUTD.mkdir(parents=True, exist_ok=True)
SPL = yaml.safe_load(W.SPLIT_YAML.read_text())["split"]
EPS, TAU_UMI, TAU_ABS = float(SPL["epsilon_train"]), int(SPL["tau_umi"]), float(SPL["bmi_tau_absolute"])
assert TAU_ABS == TAU_UMI - 1
SEED0 = {"serum": 1000, "2i": 2000}[C]  # split seed of chunk i is SEED0 + i
CHUNK = 20000
tab = W.cells(C)
G = W.genes()
n = len(tab)


def theta_chunked(store, L):
    """split.estimate_theta formulas (theta_mom + LOWESS) from row-chunked sufficient statistics."""
    colsum = np.zeros(store.shape[1]); sum_x2 = np.zeros(store.shape[1]); sum_xL = np.zeros(store.shape[1])
    for a, b, X in store.iter_chunks(CHUNK, dtype=np.float64):
        colsum += np.asarray(X.sum(axis=0)).ravel()
        sum_x2 += np.asarray(X.multiply(X).sum(axis=0)).ravel()
        sum_xL += np.asarray(X.T @ L[a:b]).ravel()
    p = colsum / L.sum()
    sum_mu2 = (L ** 2).sum() * p ** 2
    ss = sum_x2 - 2 * sum_xL * p + sum_mu2
    excess = ss - L.sum() * p
    theta_max, theta_min = 1e4, 0.01
    with np.errstate(divide="ignore", invalid="ignore"):
        th = np.where(excess > 0, sum_mu2 / excess, theta_max)
    th = np.clip(np.nan_to_num(th, nan=theta_max, posinf=theta_max), 1e-3, theta_max)
    gmean = colsum / store.shape[0]
    from statsmodels.nonparametric.smoothers_lowess import lowess

    ok = (gmean >= 1e-3) & (th < theta_max)
    out = np.full_like(th, theta_max)
    fit = lowess(np.log(th[ok]), np.log(gmean[ok]), frac=0.3, return_sorted=True)
    xs, uniq = np.unique(fit[:, 0], return_index=True)
    ys = fit[uniq, 1]
    has = gmean > 0
    out[has] = np.exp(np.interp(np.log(gmean[has]), xs, ys))
    return np.clip(out, theta_min, theta_max), th, gmean


store = W.umi_full(C)
L = tab["L"].to_numpy().astype(np.float64)

if "theta" in args.stages:
    t0 = time.time()
    theta, th_raw, gmean = theta_chunked(store, L)
    # check against the library function on a 20,000-cell subset
    sub = np.arange(0, n, max(1, n // 20000))[:20000]
    Xs = store.rows(sub, dtype=np.float64)
    th_lib = V2split.theta_mom(Xs)[0]
    sub_mine = theta_chunked(W.RowMappedStore(store.store, store.rowmap[sub]), np.asarray(Xs.sum(1)).ravel())[1]
    rel = np.nanmax(np.abs(th_lib - sub_mine) / th_lib)
    pd.DataFrame({"gene": G, "theta": theta, "theta_mom": th_raw, "mean": gmean}).to_csv(OUTD / "theta.csv.gz", index=False)
    W.log(TAG, f"theta: median {np.median(theta):.3f} (genes with mean>0.1: {np.median(theta[gmean > 0.1]):.3f}); "
               f"chunked vs library theta_mom max rel diff on 20k-cell subset {rel:.2e}; {time.time() - t0:.0f}s")
    (OUTD / "theta_check.json").write_text(json.dumps({"max_rel_diff_theta_mom_vs_library_subset": float(rel)}))

if "split" in args.stages:
    theta = pd.read_csv(OUTD / "theta.csv.gz")["theta"].to_numpy()
    parts = {"train": [], "test": []}
    t0 = time.time()
    tot_ok = True
    for ci, (a, b, X) in enumerate(store.iter_chunks(CHUNK, dtype=np.float64)):
        Xtr, Xte = V2split.nb_countsplit(X, eps=EPS, theta=theta, seed=SEED0 + ci)
        tot_ok &= bool(abs((Xtr + Xte) - X.astype(np.int64)).max() == 0)
        for k, M in (("train", Xtr), ("test", Xte)):
            M = sparse.csr_matrix(M)
            parts[k].append((M.data.astype(np.uint16), M.indices.astype(np.uint16), np.diff(M.indptr)))
        W.log(TAG, f"split chunk {ci}: rows {b}/{n}")
    for k in ("train", "test"):
        nnz = sum(p[0].size for p in parts[k])
        d = W.SCR / f"split_{C}_{k}"
        dd, ii = W.CSRStore.create(d, (n, len(G)), nnz)
        pos = 0
        lens = []
        for dat, ind, ln in parts[k]:
            dd[pos:pos + dat.size] = dat; ii[pos:pos + dat.size] = ind; pos += dat.size; lens.append(ln)
        dd.flush(); ii.flush()
        np.save(d / "indptr.npy", np.concatenate([[0], np.cumsum(np.concatenate(lens))]).astype(np.int64))
        parts[k] = None
    st_tr, st_te = W.fold_store(C, "train"), W.fold_store(C, "test")
    Ltr = np.zeros(n); Lte = np.zeros(n)
    for a, b, X in st_tr.iter_chunks(CHUNK):
        Ltr[a:b] = np.asarray(X.sum(1)).ravel()
    for a, b, X in st_te.iter_chunks(CHUNK):
        Lte[a:b] = np.asarray(X.sum(1)).ravel()
    assert np.allclose(Ltr + Lte, L)
    pd.DataFrame({"L_train": Ltr, "L_test": Lte}).to_parquet(OUTD / "fold_libsizes.parquet")
    W.log(TAG, f"split done in {time.time() - t0:.0f}s; folds sum to X: {tot_ok}; median L train {np.median(Ltr):.0f}, "
               f"test {np.median(Lte):.0f}; min L train {Ltr.min():.0f}, test {Lte.min():.0f}")
    (OUTD / "split_check.json").write_text(json.dumps({"folds_sum_to_X": tot_ok, "eps": EPS, "seed0": SEED0, "chunk": CHUNK,
                                                       "median_L_train": float(np.median(Ltr)), "median_L_test": float(np.median(Lte))}))


def train_fold_matrix(cols=None):
    st = W.fold_store(C, "train")
    return st.rows(None, cols=cols, dtype=np.float32)


if "hvg" in args.stages:
    import anndata as ad
    import scanpy as sc

    t0 = time.time()
    X = train_fold_matrix()
    A = ad.AnnData(X=X, obs=pd.DataFrame(index=tab["barcode"].to_numpy()), var=pd.DataFrame(index=G))
    sc.pp.highly_variable_genes(A, flavor="seurat_v3", n_top_genes=1479)
    hv = A.var["highly_variable"].to_numpy()
    pd.DataFrame({"gene": G[hv]}).to_csv(OUTD / "hvg.csv", index=False)
    import h5py

    with h5py.File(W.HVG_H5[C], "r") as f:
        hist = np.array([x.decode() for x in f["var"][f["var"].attrs["_index"]][:]])
    ov = len(set(G[hv]) & set(hist))
    W.log(TAG, f"HVGs: {hv.sum()} (overlap with historical {len(hist)}: {ov}); {time.time() - t0:.0f}s")
    del A, X

if "cc" in args.stages:
    import anndata as ad
    import scanpy as sc

    t0 = time.time()
    gl = json.loads(W.CC_LISTS.read_text())
    X = train_fold_matrix()
    Lt = np.asarray(X.sum(1)).ravel()
    X = sparse.diags(1e4 / np.maximum(Lt, 1)) @ X
    X = sparse.csr_matrix(X, dtype=np.float32)
    X.data = np.log1p(X.data)
    A = ad.AnnData(X=X, obs=pd.DataFrame(index=tab["barcode"].to_numpy()), var=pd.DataFrame(index=G))
    sc.tl.score_genes_cell_cycle(A, s_genes=gl["S_genes"], g2m_genes=gl["G2M_genes"], random_state=0)
    cc = pd.DataFrame({"S": A.obs["S_score"].to_numpy(), "G2M": A.obs["G2M_score"].to_numpy(), "phase": A.obs["phase"].astype(str).to_numpy()})
    cc.to_parquet(OUTD / "cellcycle_train.parquet")
    r_s = np.corrcoef(cc["S"], tab["S_full"])[0, 1]; r_g = np.corrcoef(cc["G2M"], tab["G2M_full"])[0, 1]
    W.log(TAG, f"S/G2M on training fold: corr with full-depth scores S {r_s:.3f}, G2M {r_g:.3f}; {time.time() - t0:.0f}s")
    del A, X

if "train" in args.stages:
    import anndata as ad
    import torch

    torch.set_num_threads(int(W._NT))
    from _lib.train import TrainConfig, set_deterministic_seed
    from _lib.bmi_model import bmi_cuda
    from _lib.bmi_model.bmi_sparse import compute_sparse_bmi_knn
    from _lib.bmi_model.model import BmiSCVI

    cfg_hist = json.loads(W.HIST_SUMMARY[C].read_text())["config"]
    cfg = {k: v for k, v in cfg_hist.items() if k not in ("input_h5ad", "bmi_input_h5ad", "output_dir")}
    cfg["bmi_tau_absolute"] = TAU_ABS  # = value of the original model, 1 (tau_UMI = 2)
    tc = TrainConfig(input_h5ad=Path("training_fold"), bmi_input_h5ad=Path("training_fold"), output_dir=OUTD, **cfg)
    hvg = pd.read_csv(OUTD / "hvg.csv")["gene"].to_numpy()
    gpos = {g: j for j, g in enumerate(G)}
    hcols = np.array([gpos[g] for g in hvg])
    set_deterministic_seed(tc.random_seed)
    bmi_cuda.compute_bmi_knn_blockwise = functools.partial(bmi_cuda.compute_bmi_knn_blockwise, max_gpu_gb=12.0, target_gpu_frac=0.2)
    t0 = time.time()
    Xf = train_fold_matrix()
    nidx, nwt, rep = compute_sparse_bmi_knn(Xf, n_neighbors=tc.n_neighbors, tau_absolute=tc.bmi_tau_absolute,
                                            det_lo=tc.gene_det_lo, det_hi=tc.gene_det_hi, null_percentile=tc.bmi_null_percentile,
                                            n_permutations=tc.bmi_null_n_permutations, verbose=True)
    rep = {k: v for k, v in rep.items() if not isinstance(v, np.ndarray)}
    rep["seconds"] = time.time() - t0
    np.save(W.SCR / f"bmi_train_{C}_idx.npy", nidx); np.save(W.SCR / f"bmi_train_{C}_wt.npy", nwt)
    W.log(TAG, f"BMI graph (training fold) {json.dumps(rep)}")
    Xh = Xf[:, hcols].tocsr()
    del Xf
    A = ad.AnnData(X=Xh, obs=pd.DataFrame(index=tab["barcode"].to_numpy()), var=pd.DataFrame(index=hvg))
    A.layers["counts"] = Xh
    BmiSCVI.setup_anndata(A, layer="counts", batch_key=tc.batch_key)
    model = BmiSCVI(A, neighbors_idx=nidx, neighbors_weight=nwt, n_latent=tc.n_latent, lambda_bmi=tc.lambda_bmi,
                    softmax_temp=tc.softmax_temp, softmax_alpha=tc.softmax_alpha, n_hidden=tc.n_hidden, n_layers=tc.n_layers)
    t0 = time.time()
    model.train(max_epochs=tc.epochs, accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1,
                batch_size=tc.batch_size, plan_kwargs={"lr": tc.learning_rate}, early_stopping=tc.early_stopping,
                early_stopping_patience=tc.early_stopping_patience, check_val_every_n_epoch=5)
    train_s = time.time() - t0
    model.module.eval()
    Z = model.get_latent_representation()
    np.save(OUTD / "latent.npy", Z.astype(np.float32))
    model.save(str(W.SCR / f"model_train_{C}"), overwrite=True)
    hist = {k: v.squeeze().tolist() for k, v in model.history.items() if hasattr(v, "squeeze")}
    pd.DataFrame({k: pd.Series(v) for k, v in hist.items() if isinstance(v, list)}).to_csv(OUTD / "training_history.csv", index=False)
    (OUTD / "training_summary.json").write_text(json.dumps({
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(tc).items()},
        "input": "training-fold raw UMIs (eps=%.2f); HVGs = training-fold seurat_v3 top 1479; BMI graph on all genes of the training fold" % EPS,
        "n_cells": int(n), "n_hvg": int(len(hvg)), "bmi_report": rep, "train_seconds": train_s,
        "epochs_run": int(len(model.history["elbo_train"])), "gpu_cap_gb_bmi": 12.0, "torch": torch.__version__,
        "latent_sd_per_dim": Z.std(axis=0).tolist()}, indent=2))
    W.log(TAG, f"trained in {train_s:.0f}s, epochs {len(model.history['elbo_train'])}")
W.log(TAG, "done")
