"""Shared helpers for the matched comparison of scVI with the original BMI-scVI embeddings (X_bmi_joint) on all
atlases (Supplementary Note 3; Extended Data Fig. 10, supplement/figures/figS7_scvi_vs_bmiscvi.py, panels g-l).

scVI = the BmiSCVI class of _lib/bmi_model, unmodified, with lambda_bmi = 0 (plain scVI ELBO; the neighbour graph
is never used). train_scvi repeats the model and train() arguments of _lib.train.run_training, the training of
the original BMI-scVI models, with lambda 0 and the settings recorded in each model's training_summary.json; it
does not call run_training itself.

Order of the scripts of this folder (outputs in work_dir/scvi_vs_bmiscvi/):
  interface and localization tests on all atlases
    train_full.py <atlas>            scVI seeds 0-2 on the full atlas          -> latents/<atlas>/
    gate1_loc.py <atlas> <rep>       interface + localization tests            -> gate1/, localization/, sets/
    summarize_gate1.py               agreement BMI-scVI vs scVI                -> per_boundary.csv, agreement_summary.csv, ...
  held-out gene lists (after heldout/wot, heldout/gastrulation and nulls_and_fate/atlas_nulls)
    train_split.py <unit>            scVI on the selection unit                -> latents/split/<unit>/
    gate2_select.py <unit>           interface test on those latents           -> gate2/select/
    gate2_test.py <unit>             program test, BMI- and scVI-selected cells -> gate2/test/<unit>/
    gate2_compare.py                 list comparison                           -> gate2/list_comparison.csv
    gastr_confirm.py train|test      gastrulation replication with scVI cells  -> gate2/test/gastrulation_conf/

set_seed, recon_nll_posterior_mean, save_latent and gpu_knn have near-identical copies in
graph_comparison/graph_arms.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("scvi_vs_bmiscvi")

ATLASES = ["pancreas", "pancreas_e14", "gastrulation", "kidney", "wot_serum", "wot_2i"]
WOT_DEMO = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
LOCK = P.CONFIG / "gate1_locked.yaml"
B27 = P.out("gate1_calibration") / "boundaries27.csv"


def set_threads(n: int):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def datasets_cfg() -> dict:
    return {d["name"]: d for d in json.load(open(P.CONFIG / "datasets.json"))}


def hist_summary_path(ds: str) -> Path:
    """training_summary.json of the original BMI-scVI model of an atlas (archive)."""
    if ds.startswith("wot"):
        return WOT_DEMO / f"outputs/{ds}/trained/training_summary.json"
    sub = "pancreas" if ds.startswith("pancreas") else ds
    return P.original(f"original/bmi_paper/exp/{sub}/results/{ds}/trained/training_summary.json")


def hist_config(ds: str) -> dict:
    return json.loads(hist_summary_path(ds).read_text())["config"]


def vae_input(ds: str) -> Path:
    """HVG count matrix the original BMI-scVI model of an atlas was trained on (archive)."""
    if ds.startswith("wot"):
        c = "serum" if ds == "wot_serum" else "2i"
        return WOT_DEMO / f"data/prepared/traj_hvg_{c}.h5ad"
    # input_h5ad recorded in the original model's training_summary.json, as a path relative to the archive
    # (key historical_training of config/datasets.json)
    return P.original(datasets_cfg()[ds]["historical_training"]["input_h5ad"])


def embedding(ds: str) -> Path:
    return P.original(datasets_cfg()[ds]["embedding"])


def profile(ds: str) -> dict:
    """Training settings of the original BMI-scVI model of an atlas, in the keys train_scvi expects."""
    c = hist_config(ds)
    return dict(n_latent=c["n_latent"], n_hidden=c["n_hidden"], n_layers=c["n_layers"], epochs=c["epochs"],
                batch_size=c["batch_size"], lr=c["learning_rate"], early_stopping=c["early_stopping"],
                patience=c["early_stopping_patience"], batch_key=c.get("batch_key"))


def set_seed(seed: int):
    import numpy as np
    import scvi
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scvi.settings.seed = seed


def recon_nll_posterior_mean(model, indices, batch_size: int = 4096) -> float:
    """Mean per-cell NB negative log-likelihood at z = posterior mean on the given cells (as in graph_comparison/graph_arms.py)."""
    import numpy as np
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
            tot += float(-gen["px"].log_prob(x).sum(-1).sum().item())
            n += int(x.shape[0])
    return tot / n


def train_scvi(counts, var_names, batch, prof: dict, seed: int, save_model: Path | None = None):
    """BmiSCVI at lambda 0 (scVI) with the training call of the original models. counts: CSR (cells x genes,
    integer-valued); batch: per-cell batch labels or None; prof: output of ``profile``; save_model: optional folder.

    Returns dict(Z (cells x n_latent posterior mean), epochs, fit_s, R (mean NB NLL on the validation cells),
    val_idx, history)."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scvi
    import torch

    from _lib.bmi_model.model import BmiSCVI

    scvi.settings.dl_num_workers = 0
    n = counts.shape[0]
    obs = pd.DataFrame(index=pd.Index([f"c{i}" for i in range(n)]))
    bk = None
    if batch is not None:
        obs["batch"] = pd.Categorical(np.asarray(batch).astype(str))
        bk = "batch"
    A = ad.AnnData(X=counts.astype(np.float32), obs=obs, var=pd.DataFrame(index=pd.Index(var_names).astype(str)))
    A.layers["counts"] = A.X
    set_seed(seed)
    BmiSCVI.setup_anndata(A, layer="counts", batch_key=bk)
    # lambda = 0: BmiVAE.loss returns the plain scVI loss and never touches the graph -> placeholder graph
    idx0 = np.zeros((n, 1), dtype=np.int32)
    w0 = np.zeros((n, 1), dtype=np.float32)
    model = BmiSCVI(A, neighbors_idx=idx0, neighbors_weight=w0, n_latent=prof["n_latent"], lambda_bmi=0.0,
                    softmax_temp=0.25, softmax_alpha=1.0, n_hidden=prof["n_hidden"], n_layers=prof["n_layers"])
    t0 = time.time()
    model.train(max_epochs=prof["epochs"], accelerator="gpu", devices=1, batch_size=prof["batch_size"],
                plan_kwargs={"lr": prof["lr"]}, early_stopping=prof["early_stopping"],
                early_stopping_patience=prof["patience"], check_val_every_n_epoch=5,
                enable_progress_bar=False, enable_model_summary=False)
    fit_s = time.time() - t0
    model.module.eval()
    Z = model.get_latent_representation().astype(np.float32)
    val = np.asarray(model.validation_indices)
    R = recon_nll_posterior_mean(model, val)
    hist = {k: v.iloc[:, 0].astype(float).tolist() for k, v in model.history.items() if hasattr(v, "iloc")}
    epochs = int(len(model.history["elbo_train"]))
    if save_model is not None:
        model.save(str(save_model), overwrite=True)
    del model
    torch.cuda.empty_cache()
    return dict(Z=Z, epochs=epochs, fit_s=fit_s, R=R, val_idx=val, history=hist)


def save_latent(path: Path, Z, obs_names, meta: dict):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256("\n".join(map(str, obs_names)).encode()).hexdigest()
    np.savez_compressed(path, Z=np.asarray(Z, dtype=np.float32), obs_names_sha256=h, meta=json.dumps(meta, default=str))


def load_latent(path: Path):
    import numpy as np

    z = np.load(path, allow_pickle=True)
    return z["Z"], json.loads(str(z["meta"])), str(z["obs_names_sha256"])


def wilson(k: int, n: int, z: float = 1.959964):
    """Wilson 95% interval for k successes out of n (NaN, NaN for n = 0)."""
    import math

    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def bh(p):
    """Benjamini-Hochberg adjusted p-values. All p must be finite: a NaN makes every output NaN (unlike _lib.core.de.bh,
    which skips NaN); the callers in this folder pass permutation p-values, which are never NaN."""
    import numpy as np

    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    r = np.empty(n)
    r[o] = np.arange(1, n + 1)
    q = p * n / r
    qs = np.minimum.accumulate(q[o][::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(qs, 1.0)
    return out


def jaccard(a, b):
    import numpy as np

    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    u = len(a | b)
    return float(len(a & b) / u) if u else float("nan")


def gpu_knn(Z, k: int = 30, block: int = 2048):
    """Exact Euclidean kNN (query excluded) by brute force on the GPU in float64 on the float32-cast coordinates
    (the same input score.knn_graph uses). Same neighbour sets as sklearn's exact search except for exact ties.
    Returns (idx int32, dist float32) sorted by distance, like score.knn_graph."""
    import numpy as np
    import torch

    Z32 = np.ascontiguousarray(np.asarray(Z, dtype=np.float32))
    Zt = torch.as_tensor(Z32.astype(np.float64), device="cuda")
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
        del D
    del Zt, sq
    torch.cuda.empty_cache()
    return idx.astype(np.int32), dist
