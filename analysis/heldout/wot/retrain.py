"""BMI-scVI retraining with the configuration of the original WOT model, without a given gene set (library module).

Used by run_ii.py to build the gene-excluded representations of split (ii): the serum discovery genes are removed from
both the HVG input of the VAE and the input of the BMI graph. The inputs are the original model's inputs
(traj_hvg_<cond>.h5ad and traj_full_<cond>.h5ad, counts layer = rounded CP10k values). A CUDA GPU is used when available.
"""
from __future__ import annotations

import functools
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401

import wotlib as W  # noqa: E402


def read_counts_layer(path: Path):
    """layers/counts of an h5ad as CSR, with gene and cell names."""
    with h5py.File(path, "r") as f:
        g = f["layers/counts"]
        shape = tuple(g.attrs["shape"])
        X = sparse.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        vk, ok = f["var"].attrs["_index"], f["obs"].attrs["_index"]
        genes = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["var"][vk][:]])
        cells = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["obs"][ok][:]])
    return X, genes, cells


def train_without(cond: str, remove: set, outdir: Path, model_dir: Path, tag: str, log_tag: str):
    """Retrain on condition ``cond`` (inputs of the original model: traj_hvg/traj_full counts layers) with ``remove`` genes
    dropped from both the HVG matrix and the BMI-graph input. Returns (latent, hvg genes kept)."""
    import anndata as ad
    import torch

    from _lib.train import TrainConfig, set_deterministic_seed
    from _lib.bmi_model import bmi_cuda
    from _lib.bmi_model.bmi_sparse import compute_sparse_bmi_knn
    from _lib.bmi_model.model import BmiSCVI

    outdir.mkdir(parents=True, exist_ok=True)
    cfg_hist = json.loads(W.HIST_SUMMARY[cond].read_text())["config"]
    cfg = {k: v for k, v in cfg_hist.items() if k not in ("input_h5ad", "bmi_input_h5ad", "output_dir")}
    tc = TrainConfig(input_h5ad=W.HVG_H5[cond], bmi_input_h5ad=W.FULL_H5[cond], output_dir=outdir, **cfg)
    W.log(log_tag, f"reading {W.FULL_H5[cond].name}")
    Xf, full_genes, full_cells = read_counts_layer(W.FULL_H5[cond])
    Xh, hvg_genes, hvg_cells = read_counts_layer(W.HVG_H5[cond])
    emb_cells = W.cells(cond)["barcode"].to_numpy()
    assert np.array_equal(full_cells, hvg_cells) and np.array_equal(full_cells, emb_cells)
    keep_f = ~np.isin(full_genes, list(remove))
    keep_h = ~np.isin(hvg_genes, list(remove))
    det = np.asarray((Xf > 0).sum(axis=0)).ravel() / Xf.shape[0]
    elig = (det >= tc.gene_det_lo) & (det <= tc.gene_det_hi)
    stats = {"tag": tag, "n_remove_list": len(remove), "hvg_total": int(hvg_genes.size), "hvg_removed": int((~keep_h).sum()),
             "bmi_eligible_total": int(elig.sum()), "bmi_eligible_removed": int((elig & ~keep_f).sum())}
    W.log(log_tag, json.dumps(stats))
    (outdir / "removed_genes.txt").write_text("\n".join(sorted(set(full_genes[~keep_f]) | set(hvg_genes[~keep_h]))) + "\n")
    Xf = Xf[:, keep_f].tocsr()
    Xh = Xh[:, keep_h].tocsr()
    set_deterministic_seed(tc.random_seed)
    bmi_cuda.compute_bmi_knn_blockwise = functools.partial(bmi_cuda.compute_bmi_knn_blockwise, max_gpu_gb=12.0, target_gpu_frac=0.2)
    t0 = time.time()
    nidx, nwt, rep = compute_sparse_bmi_knn(Xf, n_neighbors=tc.n_neighbors, tau_absolute=tc.bmi_tau_absolute, det_lo=tc.gene_det_lo,
                                            det_hi=tc.gene_det_hi, null_percentile=tc.bmi_null_percentile,
                                            n_permutations=tc.bmi_null_n_permutations, verbose=True)
    rep = {k: v for k, v in rep.items() if not isinstance(v, np.ndarray)}
    rep["seconds"] = time.time() - t0
    del Xf
    hk = hvg_genes[keep_h]
    A = ad.AnnData(X=Xh, obs=pd.DataFrame(index=hvg_cells), var=pd.DataFrame(index=hk))
    A.layers["counts"] = Xh
    BmiSCVI.setup_anndata(A, layer="counts", batch_key=tc.batch_key)
    model = BmiSCVI(A, neighbors_idx=nidx, neighbors_weight=nwt, n_latent=tc.n_latent, lambda_bmi=tc.lambda_bmi,
                    softmax_temp=tc.softmax_temp, softmax_alpha=tc.softmax_alpha, n_hidden=tc.n_hidden, n_layers=tc.n_layers)
    t0 = time.time()
    model.train(max_epochs=tc.epochs, accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1, batch_size=tc.batch_size,
                plan_kwargs={"lr": tc.learning_rate}, early_stopping=tc.early_stopping,
                early_stopping_patience=tc.early_stopping_patience, check_val_every_n_epoch=5)
    train_s = time.time() - t0
    model.module.eval()
    Z = model.get_latent_representation().astype(np.float32)
    np.save(outdir / "latent.npy", Z)
    model.save(str(model_dir), overwrite=True)
    (outdir / "training_summary.json").write_text(json.dumps({
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(tc).items()}, "removal": stats, "bmi_report": rep,
        "train_seconds": train_s, "epochs_run": int(len(model.history["elbo_train"])), "torch": torch.__version__}, indent=2))
    W.log(log_tag, f"trained in {train_s:.0f}s ({len(model.history['elbo_train'])} epochs)")
    return Z, hk
