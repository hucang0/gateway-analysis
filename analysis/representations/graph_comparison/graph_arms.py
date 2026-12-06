"""Shared helpers for the controlled graph comparison (Extended Data Fig. 5): arm training, lambda-search metrics,
s0 scoring, diagnostics.

The model is the BmiSCVI class of _lib/bmi_model, unmodified; arms differ only in (neighbors_idx, neighbors_weight,
lambda). lambda = 0 gives scVI.

Lambda rule (select_lambda): among the lambdas of LAMBDA_GRID whose validation reconstruction NLL is at most
BUDGET (1%) above that of scVI, take the one with the highest neighbour preservation P of the arm's own graph.
SIM_PROFILE is used for the 5,000-cell simulations, ATLAS_PROFILE for WOT serum and gastrulation (the settings of
the original atlas BMI-scVI models; compared in fate_by_representation/comparability.py).
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("graph_comparison")
LAMBDA_GRID = [100.0, 300.0, 1000.0, 3000.0, 8000.0]
BUDGET = 0.01
SIM_PROFILE = dict(n_latent=10, n_hidden=128, n_layers=2, epochs=400, batch_size=512, lr=1e-3, patience=45)
ATLAS_PROFILE = dict(n_latent=10, n_hidden=256, n_layers=4, epochs=400, batch_size=4096, lr=1e-3, patience=30)


def set_threads(n: int):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))
    import torch

    torch.set_num_threads(n)


def set_seed(seed: int):
    import scvi
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scvi.settings.seed = seed


def make_adata(counts: sparse.csr_matrix, obs: pd.DataFrame, var_names):
    import anndata as ad

    X = counts.astype(np.float32)
    a = ad.AnnData(X=X, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(var_names).astype(str)))
    a.layers["counts"] = a.X
    return a


def recon_nll_posterior_mean(model, indices, batch_size: int = 4096) -> float:
    """Mean per-cell negative log-likelihood of the observed counts at z = posterior mean (deterministic)."""
    import torch
    from scvi import REGISTRY_KEYS

    m = model.module
    m.eval()
    dl = model._make_data_loader(adata=model.adata, indices=np.asarray(indices), batch_size=batch_size)
    tot, n = 0.0, 0
    dev = next(m.parameters()).device
    with torch.no_grad():
        for tensors in dl:
            inf = dict(m.inference(**m._get_inference_input(tensors)))
            inf["z"] = inf["qz"].loc
            gen = m.generative(**m._get_generative_input(tensors, inf))
            x = tensors[REGISTRY_KEYS.X_KEY].to(dev)
            ll = gen["px"].log_prob(x).sum(-1)
            tot += float(-ll.sum().item())
            n += int(x.shape[0])
    return tot / n


def train_arm(adata, idx, w, lam: float, seed: int, prof: dict, batch_key=None, verbose=False):
    """Train BmiSCVI (lam = 0 -> scVI) on adata.layers['counts'] with the graph (idx, w) and profile ``prof``.

    Returns dict with Z (cells x n_latent posterior mean), val_idx (scvi-tools validation cells), R (mean
    reconstruction NLL on the validation cells), epochs, fit_s (seconds), elbo_val_last and, when logged,
    bmi_penalty_train_last. ``verbose`` is unused.
    """
    import scvi
    import torch

    from _lib.bmi_model.model import BmiSCVI

    scvi.settings.dl_num_workers = 0
    set_seed(seed)
    BmiSCVI.setup_anndata(adata, layer="counts", batch_key=batch_key)
    model = BmiSCVI(adata, neighbors_idx=idx, neighbors_weight=w, n_latent=prof["n_latent"], lambda_bmi=float(lam),
                    softmax_temp=0.25, softmax_alpha=1.0, n_hidden=prof["n_hidden"], n_layers=prof["n_layers"])
    t0 = time.time()
    model.train(max_epochs=prof["epochs"], accelerator="gpu", devices=1, batch_size=prof["batch_size"],
                plan_kwargs={"lr": prof["lr"]}, early_stopping=True, early_stopping_patience=prof["patience"],
                check_val_every_n_epoch=5, enable_progress_bar=False, enable_model_summary=False)
    fit_s = time.time() - t0
    model.module.eval()
    Z = model.get_latent_representation().astype(np.float32)
    val = np.asarray(model.validation_indices)
    R = recon_nll_posterior_mean(model, val)
    hist = model.history
    epochs = int(len(hist["elbo_train"])) if "elbo_train" in hist else None
    out = dict(Z=Z, val_idx=val, R=R, epochs=epochs, fit_s=fit_s,
               elbo_val_last=float(hist["elbo_validation"].iloc[-1, 0]) if "elbo_validation" in hist else None)
    pen = hist.get("bmi_penalty_train") if hasattr(hist, "get") else None
    if pen is not None and len(pen):
        out["bmi_penalty_train_last"] = float(pen.iloc[-1, 0])
    del model
    torch.cuda.empty_cache()
    return out


def pca_rep(counts: sparse.csr_matrix, n_comps: int = 10) -> np.ndarray:
    """PCA arm: CP10k, log1p, scale (clip 10), arpack PCA with n_comps components (same dimension as the latents)."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(counts.astype(np.float32))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=n_comps, svd_solver="arpack", random_state=0)
    return np.asarray(a.obsm["X_pca"], dtype=np.float32)


def minibatch_coverage(n: int, batch_size: int, idx: np.ndarray, w: np.ndarray, n_batches: int = 50, seed: int = 0):
    """Realised fraction of active neighbour slots whose neighbour is in the same random minibatch."""
    rng = np.random.default_rng(seed)
    n_train = int(np.ceil(0.9 * n))  # scvi-tools default train_size 0.9
    fr = []
    for _ in range(n_batches):
        b = rng.choice(n, size=min(batch_size, n_train), replace=False)
        inb = np.zeros(n, bool)
        inb[b] = True
        act = w[b] > 1e-9
        fr.append(float((inb[idx[b]] & act).sum() / act.sum()))
    return float(np.mean(fr))


# ----------------------------------------------------------------------------- scoring


def counts_AB(knn: np.ndarray, labels: np.ndarray, A: str, B: str):
    nl = labels[knn]
    return (nl == A).sum(1), (nl == B).sum(1)


def s0_from_knn(knn, labels, A, B):
    """Unsmoothed interface score s0 = min(n_A, n_B) / k per cell; also returns the counts n_A, n_B."""
    k = knn.shape[1]
    cA, cB = counts_AB(knn, labels, A, B)
    return np.minimum(cA, cB) / k, cA, cB


def auprc(score, truth):
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(truth.astype(int), score))


def boundary_diagnostics(knn, labels, A, B, batches=None):
    """Neighbour-mixing diagnostics of one latent kNN graph (knn: cells x k) at the boundary A|B (real data).

    J_AB = rho_A + rho_B - 1, with rho_A the mean share of A among the A/B neighbours of A cells (balanced
    coherence); C3/C5 = cells with at least 3/5 neighbours from each of A and B (C3 is the contact set at m = 3);
    share of third labels in C5; number of cells with s0 >= 0.2; kNN label purity; with ``batches``, the mean
    normalized entropy of the batch composition of each neighbourhood. Returns (dict, C5 mask).
    """
    k = knn.shape[1]
    cA, cB = counts_AB(knn, labels, A, B)
    isA, isB = labels == A, labels == B
    tot = cA + cB
    rhoA = float(np.mean(cA[isA & (tot > 0)] / tot[isA & (tot > 0)]))
    rhoB = float(np.mean(cB[isB & (tot > 0)] / tot[isB & (tot > 0)]))
    mn = np.minimum(cA, cB)
    C3, C5 = mn >= 3, mn >= 5
    third5 = float(np.mean(~(isA | isB)[C5])) if C5.any() else float("nan")
    lab_ok = labels != "unlabeled"
    same = (labels[knn] == labels[:, None]).mean(1)
    d = dict(J_AB=rhoA + rhoB - 1.0, rho_A=rhoA, rho_B=rhoB, C3_size=int(C3.sum()), C5_size=int(C5.sum()),
             C5_third_label_share=third5, C5_frac_A=float(np.mean(isA[C5])) if C5.any() else float("nan"),
             C5_frac_B=float(np.mean(isB[C5])) if C5.any() else float("nan"),
             n_s0_ge_0p2=int(np.sum(mn / k >= 0.2)), knn_label_purity=float(np.mean(same[lab_ok])))
    if batches is not None:
        cats, codes = np.unique(batches, return_inverse=True)
        nb = codes[knn]
        H = np.zeros(knn.shape[0])
        for c in range(len(cats)):
            p = (nb == c).mean(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                H -= np.where(p > 0, p * np.log(p), 0.0)
        d["sample_mixing_entropy_norm"] = float(np.mean(H) / np.log(len(cats)))
    return d, C5


def tci(d):
    """Mean, 95% t interval, sign count of paired differences."""
    from scipy import stats

    d = np.asarray(d, float)
    n = d.size
    m = float(d.mean())
    if n < 2:
        return m, float("nan"), float("nan"), int((d > 0).sum()), n
    se = float(d.std(ddof=1) / np.sqrt(n))
    h = float(stats.t.ppf(0.975, n - 1) * se)
    return m, m - h, m + h, int((d > 0).sum()), n


def select_lambda(rows: list[dict], budget: float = BUDGET):
    """rows: dicts with lam, dR (relative NLL increase over scVI) and P (neighbour preservation). Returns (lam*, flagged).

    lam* = the lambda with the highest P among those with dR <= budget (smallest lambda on ties). If no lambda is
    within the budget, the smallest lambda of the grid is returned and flagged = True.
    """
    ok = [r for r in rows if r["dR"] <= budget]
    if not ok:
        return min(r["lam"] for r in rows), True
    best = max(r["P"] for r in ok)
    return min(r["lam"] for r in ok if r["P"] == best), False


def save_latent(path: Path, Z: np.ndarray, obs_names, meta: dict):
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256("\n".join(map(str, obs_names)).encode()).hexdigest()
    np.savez_compressed(path, Z=Z.astype(np.float32), obs_names_sha256=h, meta=json.dumps(meta))


def gpu_knn(Z: np.ndarray, k: int = 30, block: int = 2048):
    """Exact Euclidean kNN (self excluded) by brute force on the GPU in float64.
    Same neighbours as sklearn's exact search up to tie order; used only to speed up the real-data readouts."""
    import torch

    Zt = torch.as_tensor(np.asarray(Z, dtype=np.float64), device="cuda")
    n = Zt.shape[0]
    sq = (Zt * Zt).sum(1)
    idx = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float32)
    ar = torch.arange(n, device="cuda")
    for s in range(0, n, block):
        e = min(s + block, n)
        D = (sq[s:e, None] + sq[None, :] - 2.0 * (Zt[s:e] @ Zt.T)).clamp_min_(0.0)
        D[torch.arange(e - s, device="cuda"), ar[s:e]] = float("inf")
        v, j = torch.topk(D, k, dim=1, largest=False, sorted=True)
        idx[s:e] = j.cpu().numpy()
        dist[s:e] = v.sqrt().cpu().numpy().astype(np.float32)
    del Zt, sq
    torch.cuda.empty_cache()
    return idx, dist
