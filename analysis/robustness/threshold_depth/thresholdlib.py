"""Threshold and depth sensitivity helpers (Methods, "BMI computation"; Supplementary Fig. S12): inputs, binomial
thinning, BMI graph per arm, BmiSCVI training (historical profile), interface test on a latent, graph metrics."""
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

STEP = P.out("threshold_depth")
ARMS = STEP / "arms"

OB = P.original("original/bmi_paper/exp")
WD = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
PANC_SPLIT = P.out("nulls/atlases") / "pancreas/pancreas"
WOT_SCR = P.out("heldout/wot") / "scratch"

PROFILES = {
    "pancreas": dict(n_latent=10, n_hidden=128, n_layers=2, lambda_bmi=1000.0, batch_size=512, lr=1e-3, epochs=400, patience=45),
    "gastrulation": dict(n_latent=10, n_hidden=256, n_layers=4, lambda_bmi=1000.0, batch_size=4096, lr=1e-3, epochs=400, patience=30),
    "wot_serum": dict(n_latent=10, n_hidden=256, n_layers=4, lambda_bmi=8000.0, batch_size=4096, lr=1e-3, epochs=400, patience=30),
}
GRAPH = dict(n_neighbors=32, det_lo=0.01, det_hi=0.75, null_percentile=25.0, n_permutations=50)
GPU_GB = 6.0

DESIGNS = {
    "pancreas_full": dict(dataset="pancreas", full=OB / "pancreas/results/inputs/pancreas_full.h5ad",
                          hvg=OB / "pancreas/results/inputs/pancreas_hvg_2000.h5ad",
                          emb=OB / "pancreas/results/pancreas/trained/embeddings.h5ad", label_key="clusters", batch_key=None,
                          pairs=[("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta")],
                          thin_code=1000),
    "pancreas_split": dict(dataset="pancreas", full=PANC_SPLIT / "fold_train.npz", hvg=PANC_SPLIT / "train_latent.npz",
                           emb=OB / "pancreas/results/pancreas/trained/embeddings.h5ad", label_key="clusters", batch_key=None,
                           pairs=[("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta")],
                           thin_code=2000),
    "gastrulation": dict(dataset="gastrulation", full=OB / "gastrulation/results/inputs/gastrulation_full.h5ad",
                         hvg=OB / "gastrulation/results/inputs/gastrulation_hvg_4000.h5ad",
                         emb=OB / "gastrulation/results/gastrulation/trained/embeddings.h5ad", label_key="celltype_gateway",
                         batch_key="sample", pairs=[("Haematoendothelial progenitors", "Mixed mesoderm")], thin_code=3000),
    "wot_serum": dict(dataset="wot_serum", full=WD / "data/prepared/traj_full_serum.h5ad", hvg=WD / "data/prepared/traj_hvg_serum.h5ad",
                      emb=WD / "outputs/wot_serum/trained/embeddings.h5ad", label_key="wot_fine", batch_key=None,
                      pairs=[("MET", "IPS")], thin_code=4000),
}

# arm -> (tau_UMI, depth p, training seed)
ARM_SPEC = {
    "tau1": (1, 1.0, 1), "tau2": (2, 1.0, 1), "tau3": (3, 1.0, 1),
    "ds75": (2, 0.75, 1), "ds50": (2, 0.50, 1), "ds25": (2, 0.25, 1),
    "base_s2": (2, 1.0, 2), "base_s3": (2, 1.0, 3),
    "tau2_s42": (2, 1.0, 42), "rawumi_tau2": (2, 1.0, 1),
}
ARMS_BY_DESIGN = {
    "pancreas_full": ["tau2", "tau1", "tau3", "ds75", "ds50", "ds25", "base_s2", "base_s3", "tau2_s42"],
    "pancreas_split": ["tau2", "tau1", "tau3", "ds75", "ds50", "ds25", "base_s2", "base_s3"],
    "gastrulation": ["tau2", "tau1", "tau3", "ds75", "ds50", "ds25", "base_s2", "base_s3"],
    "wot_serum": ["tau2", "tau1", "tau3", "base_s2", "base_s3", "ds75", "ds50", "ds25", "rawumi_tau2"],
}


def limit(n: int):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))
    from _lib.core import limit_threads

    limit_threads(n)


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def thin_seed(design: str, p: float) -> int:
    return 260000 + DESIGNS[design]["thin_code"] + int(round(100 * p))


def binom_thin(X: sparse.csr_matrix, p: float, rng) -> sparse.csr_matrix:
    X = sparse.csr_matrix(X, copy=True)
    X.data = rng.binomial(np.asarray(X.data).astype(np.int64), p).astype(np.float32)
    X.eliminate_zeros()
    return X


def rint_cp10k(K: sparse.csr_matrix, cols=None) -> sparse.csr_matrix:
    """rint(counts * 1e4 / row sum) over the given columns (WOT historical preprocessing)."""
    if cols is not None:
        K = K[:, cols]
    K = sparse.csr_matrix(K, dtype=np.float64)
    L = np.asarray(K.sum(1)).ravel()
    s = np.where(L > 0, 1e4 / np.maximum(L, 1), 0.0)
    X = sparse.diags(s) @ K
    X = sparse.csr_matrix(X)
    X.data = np.rint(X.data)
    X.eliminate_zeros()
    return X.astype(np.float32)


# ------------------------------------------------------------------ WOT raw UMIs (store built by the held-out WOT analysis, read-only)
class WotRaw:
    def __init__(self):
        meta = json.loads((WOT_SCR / "umi_all/meta.json").read_text())
        self.ncol = int(meta["shape"][1])
        self.data = np.load(WOT_SCR / "umi_all/data.npy", mmap_mode="r")
        self.ind = np.load(WOT_SCR / "umi_all/indices.npy", mmap_mode="r")
        self.ip = np.load(WOT_SCR / "umi_all/indptr.npy")
        self.rowmap = np.load(WOT_SCR / "rowmap_serum.npy")
        self.genes = np.load(WOT_SCR / "genes.npy", allow_pickle=True).astype(str)

    def chunk(self, a: int, b: int) -> sparse.csr_matrix:
        rows = self.rowmap[a:b]
        st, en = self.ip[rows], self.ip[rows + 1]
        lens = en - st
        ipn = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        gather = np.repeat(st - ipn[:-1], lens) + np.arange(ipn[-1], dtype=np.int64)
        d = np.asarray(self.data[gather]).astype(np.float32)
        i = np.asarray(self.ind[gather]).astype(np.int32)
        return sparse.csr_matrix((d, i, ipn), shape=(b - a, self.ncol))

    def n(self):
        return self.rowmap.size


def wot_inputs_from_raw(p: float, seed: int | None, hvg_cols: np.ndarray, chunk: int = 10000, raw_graph: bool = False):
    """Thinned (p < 1) raw UMIs of WOT serum -> (graph input, training input, raw library sizes).
    graph input = rint(CP10k all genes) [or raw thinned UMIs if raw_graph]; training input = rint(CP10k over HVGs)."""
    W = WotRaw()
    rng = np.random.default_rng(seed) if p < 1.0 else None
    G, H, L = [], [], []
    for a in range(0, W.n(), chunk):
        b = min(a + chunk, W.n())
        K = W.chunk(a, b)
        if p < 1.0:
            K = binom_thin(K, p, rng)
        L.append(np.asarray(K.sum(1)).ravel())
        G.append(K.astype(np.float32) if raw_graph else rint_cp10k(K))
        H.append(rint_cp10k(K, hvg_cols))
    return sparse.vstack(G).tocsr(), sparse.vstack(H).tocsr(), np.concatenate(L)


# ------------------------------------------------------------------ inputs
def labels(design: str) -> np.ndarray:
    from _lib.core import data

    d = DESIGNS[design]
    return data.read_obs_column(str(d["emb"]), d["label_key"]).astype(str)


def frozen_latent(design: str) -> np.ndarray:
    from _lib.core import data

    if design == "pancreas_split":
        return np.load(PANC_SPLIT / "train_latent.npz", allow_pickle=True)["Z"].astype(np.float32)
    return data.read_obsm(str(DESIGNS[design]["emb"]), "X_bmi_joint").astype(np.float32)


def load_inputs(design: str, arm: str):
    """Returns dict(Xg = graph input CSR, Xt = training CSR, hvg names, obs DataFrame, extra info)."""
    from _lib.core import data
    from _lib.core import graphs as gr

    d = DESIGNS[design]
    tau, p, seed = ARM_SPEC[arm]
    info = {"tau_umi": tau, "depth": p, "train_seed": seed}
    if design == "wot_serum":
        hvg = gr.read_var_names(str(d["hvg"])).astype(str)
        W = WotRaw()
        pos = {g: j for j, g in enumerate(W.genes)}
        hcols = np.array([pos[g] for g in hvg])
        assert np.array_equal(gr.read_var_names(str(d["full"])).astype(str), W.genes)
        if p < 1.0 or arm == "rawumi_tau2":
            s = thin_seed(design, p) if p < 1.0 else None
            info["thin_seed"] = s
            Xg, Xt_ds, Lraw = wot_inputs_from_raw(p, s, hcols, raw_graph=(arm == "rawumi_tau2"))
            info["raw_lib_median"] = float(np.median(Lraw))
            info["graph_input"] = "raw UMIs (thinned)" if arm == "rawumi_tau2" else "rint(CP10k all genes) of thinned raw UMIs"
            if arm == "rawumi_tau2":  # training input unchanged (historical)
                Xt = gr.read_counts_rows(str(d["hvg"]))
                info["train_input"] = "traj_hvg_serum counts (historical)"
            else:
                Xt = Xt_ds
                info["train_input"] = "rint(CP10k over HVGs) of thinned raw UMIs"
        else:
            Xg = gr.read_counts_rows(str(d["full"]))
            Xt = gr.read_counts_rows(str(d["hvg"]))
            info["graph_input"] = "traj_full_serum counts (historical, rint CP10k)"
            info["train_input"] = "traj_hvg_serum counts (historical)"
        obs = pd.DataFrame(index=gr.read_obs_names(str(d["hvg"])).astype(str))
        return dict(Xg=Xg, Xt=Xt, hvg=hvg, obs=obs, info=info)

    if design == "pancreas_split":
        Xf = sparse.load_npz(d["full"]).tocsr().astype(np.float32)
        var = data.read_var_names(str(d["emb"])).astype(str)
        hvg = np.load(d["hvg"], allow_pickle=True)["hvg"].astype(str)
        obs = pd.DataFrame(index=np.arange(Xf.shape[0]).astype(str))
        info["graph_input"] = "NB training fold of the count split (all genes)"
    else:
        Xf = gr.read_counts_rows(str(d["full"]))
        var = gr.read_var_names(str(d["full"])).astype(str)
        hvg = gr.read_var_names(str(d["hvg"])).astype(str)
        obs = pd.DataFrame(index=gr.read_obs_names(str(d["hvg"])).astype(str))
        if d["batch_key"]:
            obs[d["batch_key"]] = data.read_obs_column(str(d["hvg"]), d["batch_key"]).astype(str)
        info["graph_input"] = f"{Path(d['full']).name} counts (all genes)"
    if p < 1.0:
        s = thin_seed(design, p)
        info["thin_seed"] = s
        Xf = binom_thin(Xf, p, np.random.default_rng(s))
        info["graph_input"] += f", binomial thinning p={p}"
    pos = {g: j for j, g in enumerate(var)}
    Xt = Xf[:, np.array([pos[g] for g in hvg])].tocsr()
    info["train_input"] = "HVG columns of the graph input"
    return dict(Xg=Xf, Xt=Xt, hvg=hvg, obs=obs, info=info)


# ------------------------------------------------------------------ graph
def build_graph(Xg: sparse.csr_matrix, tau_umi: int):
    from _lib.core import graphs as gr

    idx, w, rep, gm = gr.bmi_graph(Xg, tau_absolute=float(tau_umi - 1), max_gpu_gb=GPU_GB, verbose=True, **GRAPH)
    rep = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in rep.items() if not isinstance(v, np.ndarray)}
    return idx.astype(np.int32), w.astype(np.float32), rep, gm


def on_stats(Xg: sparse.csr_matrix, gene_mask: np.ndarray, tau_umi: int, row_sets: dict):
    Xk = Xg[:, np.flatnonzero(gene_mask)].tocsr()
    B = (Xk > (tau_umi - 1)).astype(np.int8).tocsr()
    per_cell = np.diff(B.indptr)
    G = Xk.shape[1]
    out = {"on_frac_all": float(per_cell.sum() / (Xk.shape[0] * G)), "on_genes_per_cell_median": float(np.median(per_cell)),
           "on_genes_per_cell_mean": float(per_cell.mean()), "detected_frac_all": float(Xk.nnz / (Xk.shape[0] * G))}
    for k, rows in row_sets.items():
        out[f"on_frac_{k}"] = float(per_cell[rows].sum() / (rows.size * G))
        out[f"on_genes_median_{k}"] = float(np.median(per_cell[rows]))
    return out


def neighbor_jaccard(idx1, w1, idx2, w2, rows=None, chunk=20000):
    """Per-cell Jaccard of active-neighbour sets (w > 0)."""
    n = idx1.shape[0]
    rows = np.arange(n) if rows is None else np.asarray(rows)
    out = np.empty(rows.size)
    for s in range(0, rows.size, chunk):
        r = rows[s:s + chunk]
        a = np.where(w1[r] > 0, idx1[r], -1).astype(np.int64)
        b = np.where(w2[r] > 0, idx2[r], -2).astype(np.int64)
        inter = (a[:, :, None] == b[:, None, :]).any(2).sum(1)
        na = (a >= 0).sum(1)
        nb = (b >= 0).sum(1)
        uni = na + nb - inter
        out[s:s + chunk] = np.where(uni > 0, inter / np.maximum(uni, 1), np.nan)
    return out


# ------------------------------------------------------------------ training (historical recipe, vendor BmiSCVI)
def set_seed(seed: int):
    import scvi
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scvi.settings.seed = seed


def train(Xt: sparse.csr_matrix, hvg, obs: pd.DataFrame, idx, w, prof: dict, seed: int, batch_key=None):
    import anndata as ad
    import scvi
    import torch

    from _lib.bmi_model.model import BmiSCVI

    X = sparse.csr_matrix(Xt, dtype=np.float32)
    A = ad.AnnData(X=X, obs=obs.copy(), var=pd.DataFrame(index=pd.Index(np.asarray(hvg).astype(str))))
    A.layers["counts"] = A.X
    scvi.settings.dl_num_workers = 0
    set_seed(seed)
    BmiSCVI.setup_anndata(A, layer="counts", batch_key=batch_key)
    model = BmiSCVI(A, neighbors_idx=idx, neighbors_weight=w, n_latent=prof["n_latent"], lambda_bmi=prof["lambda_bmi"],
                    softmax_temp=0.25, softmax_alpha=1.0, n_hidden=prof["n_hidden"], n_layers=prof["n_layers"])
    t0 = time.time()
    model.train(max_epochs=prof["epochs"], accelerator="gpu", devices=1, batch_size=prof["batch_size"], plan_kwargs={"lr": prof["lr"]},
                early_stopping=True, early_stopping_patience=prof["patience"], check_val_every_n_epoch=5,
                enable_progress_bar=False, enable_model_summary=False)
    fit_s = time.time() - t0
    model.module.eval()
    Z = model.get_latent_representation().astype(np.float32)
    h = model.history
    out = dict(Z=Z, epochs=int(len(h["elbo_train"])), fit_seconds=fit_s,
               elbo_validation_last=float(h["elbo_validation"].iloc[-1, 0]) if "elbo_validation" in h else None)
    del model
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ Interface test
def locked_params():
    from _lib.core import score

    return score.Gate1Params.from_yaml(P.CONFIG / "gate1_locked.yaml")


def gate1_all(Z, lab, pairs, threads):
    from _lib.core import score

    P = locked_params()
    idx, _ = score.knn_graph(Z, k=30, n_jobs=threads)
    res = {}
    for a, b in pairs:
        r = score.Gate1Precomputed(idx, lab, a, b, Z=Z, n_perm=P.n_perm, seed=0).evaluate(P)
        res[(a, b)] = r
    return res


def jacc(x, y):
    x, y = set(np.asarray(x).tolist()), set(np.asarray(y).tolist())
    if not x and not y:
        return float("nan")
    return len(x & y) / len(x | y)


def sha256(path, chunk=1 << 24):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def data_names(design: str) -> np.ndarray:
    """Cell barcodes in the design's row order (count-split folds use the embedding's row order)."""
    from _lib.core import data

    return data.read_obs_names(str(DESIGNS[design]["emb"])).astype(str)
