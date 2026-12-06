"""Label sensitivity, step 2 of 4 (new split): negative-binomial count split and training-part BMI-scVI for one atlas.

    python train_fold.py <dataset>        # pancreas | gastrulation | wot_serum

In the paper's run this script was used for gastrulation only; pancreas and wot_serum reuse existing count splits
through adopt_fold.py (run order in common.py). Everything upstream of the gene test uses the training part only:
HVGs, BMI graph, BMI-scVI and S/G2M scores. The split share epsilon and the BMI threshold tau_UMI come from
config/split_choice.yaml; the BMI-scVI settings are those of the atlas's original model (its training_summary.json in
the archive). A CUDA GPU is used when available.

Inputs: archive embeddings (layers/counts), config/split_choice.yaml, the S/G2M gene lists of wot_cellcycle.
Outputs (work_dir/labels/fold/<dataset>/): Z_train.npy, test_fold.npz (CSR, all genes), lib_test.npy,
lib_train.npy, cc_train.csv (S, G2M), hvg.txt, hvg_skipped_batches.json, theta.npy, model/, train_info.json.
"""
from __future__ import annotations

import functools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import data, split  # noqa: E402

SPLIT_SEED = {"wot_serum": 233001, "pancreas": 233002, "gastrulation": 233003}
# number of HVGs as in the original models (WOT: size of the tutorial feature set)
N_TOP = {"pancreas": 2000, "gastrulation": 4000, "wot_serum": 1479}
GPU_CAP_GB = 12.0  # GPU memory cap of the BMI graph kernels (the GPU was shared with other jobs)


def log(m):
    print(f"[train_fold {time.strftime('%H:%M:%S')}] {m}", flush=True)


def read_all_counts(path: str):
    """layers/counts of an h5ad as int32 CSR (cells x all genes), rounded to integers."""
    import h5py

    with h5py.File(path, "r") as f:
        g = f["layers/counts"]
        shape = tuple(g.attrs["shape"])
        X = sparse.csr_matrix((np.rint(g["data"][:]).astype(np.int32), g["indices"][:], g["indptr"][:]), shape=shape)
    X.sum_duplicates()
    return X


def chunked_split(X, eps, theta, seed, chunk=20000):
    """NB count split in row chunks (seed [seed, chunk index]); returns (training part, test part) as CSR."""
    tr, te = [], []
    for c, s in enumerate(range(0, X.shape[0], chunk)):
        a, b = split.nb_countsplit(X[s:s + chunk], eps=eps, theta=theta, seed=[seed, c])
        a.data = a.data.astype(np.int32)
        b.data = b.data.astype(np.int32)
        tr.append(a)
        te.append(b)
    return sparse.vstack(tr).tocsr(), sparse.vstack(te).tocsr()


def cc_scores(Xtr, var_names, seed=0):
    """scanpy S and G2M scores on log1p(CP10k) of the training part. Returns (frame S, G2M; n S genes; n G2M genes)."""
    import anndata as ad
    import scanpy as sc

    gl = json.load(open(P.out("wot_cellcycle") / "out" / "genelist_summary.json"))
    A = ad.AnnData(X=Xtr.astype(np.float32))
    A.var_names = var_names
    A.var_names_make_unique()
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    s_genes = [g for g in gl["S_genes"] if g in A.var_names]
    g2m = [g for g in gl["G2M_genes"] if g in A.var_names]
    sc.tl.score_genes_cell_cycle(A, s_genes=s_genes, g2m_genes=g2m, random_state=seed)
    return pd.DataFrame({"S": A.obs["S_score"].to_numpy(), "G2M": A.obs["G2M_score"].to_numpy()}), len(s_genes), len(g2m)


def train(dataset: str):
    """Split the counts of ``dataset``, then HVGs, S/G2M, BMI graph and BMI-scVI on the training part; write fold/<dataset>/."""
    import anndata as ad
    import scanpy as sc
    import scvi
    import torch

    from _lib.bmi_model import bmi_cuda
    from _lib.bmi_model.bmi_sparse import compute_sparse_bmi_knn
    from _lib.bmi_model.model import BmiSCVI

    bmi_cuda.compute_bmi_knn_blockwise = functools.partial(bmi_cuda.compute_bmi_knn_blockwise, max_gpu_gb=GPU_CAP_GB, target_gpu_frac=0.2)
    torch.set_num_threads(C.N_THREADS)
    out = C.STEP_LABELS / "fold" / dataset
    out.mkdir(parents=True, exist_ok=True)
    sc_path = P.CONFIG / "split_choice.yaml"
    SC = yaml.safe_load(open(sc_path))["split"]
    eps, tau = float(SC["epsilon_train"]), int(SC["tau_umi"])
    ts_path = C.emb_path(dataset).parent / "training_summary.json"
    hist = json.load(open(ts_path))["config"]
    p = str(C.emb_path(dataset))
    var = data.read_var_names(p)
    log(f"{dataset}: eps={eps} tau_umi={tau}; reading counts")
    X = read_all_counts(p)
    log(f"counts {X.shape} nnz={X.nnz}")
    theta = split.estimate_theta(X)  # per-gene NB size from the full counts, as count splitting requires
    np.save(out / "theta.npy", theta.astype(np.float32))
    Xtr, Xte = chunked_split(X, eps, theta, SPLIT_SEED[dataset])
    del X
    lib_tr = np.asarray(Xtr.sum(1)).ravel()
    lib_te = np.asarray(Xte.sum(1)).ravel()
    np.save(out / "lib_train.npy", lib_tr)
    np.save(out / "lib_test.npy", lib_te)
    sparse.save_npz(out / "test_fold.npz", Xte, compressed=False)
    # correlation between the two parts on about 2,000 cells (diagnostic only)
    fc = split.fold_correlation(Xtr[:: max(1, Xtr.shape[0] // 2000)], Xte[:: max(1, Xte.shape[0] // 2000)])
    del Xte
    log(f"split done; train lib median {np.median(lib_tr):.0f}, test lib median {np.median(lib_te):.0f}; zero-lib train {int((lib_tr == 0).sum())} test {int((lib_te == 0).sum())}")
    # S/G2M on the training fold
    cc, nS, nG = cc_scores(Xtr, var)
    cc.to_csv(out / "cc_train.csv", index=False)
    # HVGs on the training fold
    batch_key = hist.get("batch_key")
    obs = pd.DataFrame(index=[f"c{i}" for i in range(Xtr.shape[0])])
    if batch_key:
        obs[batch_key] = data.read_obs_column(p, batch_key).astype(str)
    A = ad.AnnData(X=Xtr, obs=obs)
    A.var_names = var
    A.var_names_make_unique()
    kw = dict(n_top_genes=N_TOP[dataset], flavor="seurat_v3", span=0.3)
    if batch_key:
        kw["batch_key"] = batch_key
    skipped = []
    try:
        sc.pp.highly_variable_genes(A, **kw)
        hv_mask = A.var["highly_variable"].to_numpy()
    except ValueError as e:
        # Departure from the original recipe: seurat_v3 loess fails on some small batches at half depth.
        # Identify batches whose own loess fit fails and rank genes over the remaining batches.
        log(f"seurat_v3 with batch_key failed ({e}); checking batches one by one")
        for bv in pd.unique(obs[batch_key]):
            Ab = A[(obs[batch_key] == bv).to_numpy()].copy()
            try:
                sc.pp.highly_variable_genes(Ab, n_top_genes=N_TOP[dataset], flavor="seurat_v3", span=0.3)
            except ValueError:
                skipped.append(str(bv))
        keep = ~obs[batch_key].isin(skipped).to_numpy()
        log(f"batches skipped for HVG ranking: {skipped} ({int((~keep).sum())} cells)")
        Ak = A[keep].copy()
        sc.pp.highly_variable_genes(Ak, **kw)
        hv_mask = Ak.var["highly_variable"].to_numpy()
        del Ak
    hvg = np.flatnonzero(hv_mask)
    (out / "hvg_skipped_batches.json").write_text(json.dumps(skipped))
    (out / "hvg.txt").write_text("\n".join(var[hvg]) + "\n")
    del A
    log(f"HVG {hvg.size}; BMI graph on training fold ({Xtr.shape[1]} genes)")
    scvi.settings.seed = 42
    np.random.seed(42)
    torch.manual_seed(42)
    t0 = time.time()
    # BMI graph on all genes of the training part; a gene is ON in a cell if its count >= tau_UMI (tau_absolute = tau_UMI - 1)
    idx, wt, rep = compute_sparse_bmi_knn(Xtr.astype(np.float32), n_neighbors=hist["n_neighbors"], tau_absolute=float(tau - 1), det_lo=hist["gene_det_lo"], det_hi=hist["gene_det_hi"],
                                          null_percentile=hist["bmi_null_percentile"], n_permutations=hist["bmi_null_n_permutations"], verbose=True)
    rep = {k: v for k, v in rep.items() if not isinstance(v, np.ndarray)}
    rep["seconds"] = time.time() - t0
    log(f"BMI graph {json.dumps(rep)}")
    Xh = Xtr[:, hvg].astype(np.float32).tocsr()
    del Xtr
    B = ad.AnnData(X=Xh, obs=obs.copy())
    B.layers["counts"] = Xh
    BmiSCVI.setup_anndata(B, layer="counts", batch_key=batch_key)
    m = BmiSCVI(B, neighbors_idx=idx, neighbors_weight=wt, n_latent=hist["n_latent"], lambda_bmi=hist["lambda_bmi"], softmax_temp=hist["softmax_temp"],
                softmax_alpha=hist["softmax_alpha"], n_hidden=hist["n_hidden"], n_layers=hist["n_layers"])
    t0 = time.time()
    m.train(max_epochs=hist["epochs"], accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1, batch_size=hist["batch_size"],
            plan_kwargs={"lr": hist["learning_rate"]}, early_stopping=hist["early_stopping"], early_stopping_patience=hist["early_stopping_patience"],
            check_val_every_n_epoch=5, enable_progress_bar=False)
    m.module.eval()
    Z = m.get_latent_representation().astype(np.float32)
    np.save(out / "Z_train.npy", Z)
    m.save(str(out / "model"), overwrite=True)
    info = {"dataset": dataset, "split_choice": str(sc_path), "split_choice_sha256": C.sha256(sc_path), "epsilon_train": eps, "tau_umi": tau, "bmi_tau_absolute": tau - 1,
            "split_seed": SPLIT_SEED[dataset], "split_chunk_rows": 20000, "theta": "split.estimate_theta on full counts (all genes)",
            "fold_corr_median": float(np.nanmedian(fc)), "n_hvg": int(hvg.size), "hvg_flavor": "seurat_v3 on training fold", "hvg_batch_key": batch_key,
            "cc_genes": {"S": nS, "G2M": nG}, "bmi_graph": rep, "historical_config": str(ts_path),
            "bmi_scvi": {k: hist[k] for k in ("n_latent", "n_hidden", "n_layers", "epochs", "batch_size", "learning_rate", "early_stopping_patience", "lambda_bmi", "softmax_temp", "softmax_alpha", "n_neighbors", "gene_det_lo", "gene_det_hi", "bmi_null_percentile", "bmi_null_n_permutations")},
            "batch_key": batch_key, "seed": 42, "epochs_run": int(len(m.history["elbo_train"])), "train_seconds": time.time() - t0, "n_cells": int(Z.shape[0])}
    json.dump(info, open(out / "train_info.json", "w"), indent=2)
    log(f"done: epochs {info['epochs_run']}, {info['train_seconds']:.0f}s")


if __name__ == "__main__":
    train(sys.argv[1])
