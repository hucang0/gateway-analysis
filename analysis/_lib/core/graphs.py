"""Cell-cell graphs for the controlled graph comparison and the BMI-graph audits.

Contents
--------
read_counts_rows       read ``layers['counts']`` (CSR) of an h5ad, optionally a row subset, without X/other layers
bmi_graph              BMI kNN graph used to train BMI-scVI, built from the primitives of
                       ``bmi_model.bmi_sparse`` / ``bmi_model.bmi_cuda``; identical output to
                       ``compute_sparse_bmi_knn`` but never falls back to an n x n dense MI matrix
continuous_graph       MSE or Pearson kNN graph on log1p(CP10k) features of the same genes, exact, GPU
edge_phi               phi coefficient of the binary patterns of every graph edge (complement-edge audit)
softmax_weights        the BmiVAE weight transform (row-max normalised -> softmax at temperature T)
neighbor_preservation  fraction of a cell's graph neighbours among its k nearest latent neighbours
graph_summary          active neighbours, effective neighbours after softmax

Conventions
-----------
* ``tau_absolute`` follows ``bmi_model.bmi_sparse``: ON = count > tau_absolute.  tau_UMI = tau_absolute + 1.
* Graphs are (idx, w): int32 (n, k) neighbour indices and float32 (n, k) raw weights in [0, 1]
  (row maximum = 1; weight 0 = inactive slot, masked to -inf before the softmax in BmiVAE).
"""
from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
from scipy import sparse

# ----------------------------------------------------------------------------- I/O


def read_obs_names(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        g = f["obs"]
        key = g.attrs.get("_index", "_index")
        return np.asarray([x.decode() if isinstance(x, bytes) else x for x in g[key][:]])


def read_var_names(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        g = f["var"]
        key = g.attrs.get("_index", "_index")
        return np.asarray([x.decode() if isinstance(x, bytes) else x for x in g[key][:]])


def read_counts_rows(path: str, rows: Optional[np.ndarray] = None, layer: str = "counts",
                     dtype=np.float32, round_counts: bool = True) -> sparse.csr_matrix:
    """Read a CSR count layer; ``rows`` (sorted int array or bool mask) selects cells.

    Rows are read in contiguous chunks so that only the selected cells are materialised.
    Non-integer values are rounded (as ``train.ensure_integer_counts`` does) and reported.
    """
    with h5py.File(path, "r") as f:
        g = f["layers"][layer]
        enc = g.attrs.get("encoding-type", "")
        if enc not in ("csr_matrix",):
            raise ValueError(f"{path}: layers/{layer} is {enc}, expected csr_matrix")
        shape = tuple(int(x) for x in g.attrs["shape"])
        indptr = g["indptr"][:].astype(np.int64)
        if rows is None:
            data = g["data"][:]
            indices = g["indices"][:]
            X = sparse.csr_matrix((data.astype(dtype, copy=False), indices, indptr), shape=shape)
        else:
            rows = np.asarray(rows)
            if rows.dtype == bool:
                rows = np.flatnonzero(rows)
            rows = np.sort(rows)
            # group consecutive rows into runs to limit h5 reads
            breaks = np.flatnonzero(np.diff(rows) != 1) + 1
            runs = np.split(rows, breaks)
            datas, inds, lens = [], [], []
            for run in runs:
                a, b = int(run[0]), int(run[-1]) + 1
                s, e = indptr[a], indptr[b]
                datas.append(g["data"][s:e].astype(dtype, copy=False))
                inds.append(g["indices"][s:e])
                lens.append(np.diff(indptr[a:b + 1]))
            data = np.concatenate(datas) if datas else np.zeros(0, dtype)
            indices = np.concatenate(inds) if inds else np.zeros(0, np.int32)
            new_indptr = np.concatenate([[0], np.cumsum(np.concatenate(lens))]).astype(np.int64)
            X = sparse.csr_matrix((data, indices, new_indptr), shape=(len(rows), shape[1]))
    if round_counts and X.nnz:
        sample = X.data[: min(X.nnz, 2_000_000)]
        if not np.allclose(sample, np.round(sample)):
            print(f"[graphs] WARNING: rounding non-integer counts from {path}")
            X.data = np.round(X.data).astype(dtype)
    X.sort_indices()
    return X


# ----------------------------------------------------------------------------- BMI


def detection_mask(X: sparse.csr_matrix, det_lo: float = 0.01, det_hi: float = 0.75) -> np.ndarray:
    # genes detected (count > 0) in a fraction of cells within [det_lo, det_hi] enter the BMI graph
    det = np.asarray((X > 0).sum(axis=0)).ravel() / X.shape[0]
    return (det >= det_lo) & (det <= det_hi)


def bmi_graph(X: sparse.csr_matrix, *, tau_absolute: float = 1.0, n_neighbors: int = 32,
              det_lo: float = 0.01, det_hi: float = 0.75, null_percentile: float = 25.0,
              n_permutations: int = 50, max_gpu_gb: float = 20.0, verbose: bool = True
              ) -> Tuple[np.ndarray, np.ndarray, Dict, np.ndarray]:
    """BMI graph of ``compute_sparse_bmi_knn``, step by step with the ``bmi_model`` primitives.

    Binarisation ON = count > tau_absolute on genes detected in [det_lo, det_hi] of the cells;
    BMI values below the ``null_percentile``-th percentile of a null (each gene permuted across
    1,000 subsampled cells, ``n_permutations`` times) are set to 0; ``n_neighbors`` neighbours per cell.
    For n <= 5000 ``compute_sparse_bmi_knn`` itself is called (its full-matrix path is small).
    For n > 5000 the same steps are run but the blockwise GPU kNN is called directly with a GPU cap,
    so a GPU failure raises instead of falling back to an n x n matrix.
    Returns idx, w, report, gene_mask.
    """
    from ..bmi_model import bmi_sparse as vs

    gene_mask = detection_mask(X, det_lo, det_hi)
    n = X.shape[0]
    if n <= 5000:
        idx, w, rep = vs.compute_sparse_bmi_knn(
            X, n_neighbors=n_neighbors, tau_absolute=tau_absolute, det_lo=det_lo, det_hi=det_hi,
            null_percentile=null_percentile, n_permutations=n_permutations, verbose=verbose)
        return idx, w, rep, gene_mask

    from ..bmi_model.bmi_cuda import compute_bmi_knn_blockwise

    report: Dict[str, object] = {}
    X_sparse, mask2 = vs.filter_genes_by_sparsity(X, det_lo, det_hi, verbose)
    assert np.array_equal(mask2, gene_mask)
    report.update(n_genes_total=int(X.shape[1]), n_genes_kept=int(gene_mask.sum()), det_lo=det_lo, det_hi=det_hi)
    tau = float(tau_absolute)
    report["tau"] = tau
    report["binary_density"] = float((X_sparse > tau).nnz / (X_sparse.shape[0] * X_sparse.shape[1]))
    t0 = time.time()
    null_th = vs._estimate_null_threshold(X_sparse, tau, n_permutations, null_percentile, verbose)
    report["null_threshold"] = null_th
    if verbose:
        print(f"[graphs] null threshold {null_th:.6f} ({time.time() - t0:.0f}s)", flush=True)
    t0 = time.time()
    idx, wt = compute_bmi_knn_blockwise(X_sparse, tau=tau, n_neighbors=n_neighbors, bmi_th=null_th,
                                        normalize=True, max_gpu_gb=max_gpu_gb, max_ram_gb=24.0)
    report["compute_method"] = "gpu_blockwise"
    report["mean_neighbors_with_signal"] = float((wt > 0).sum(1).mean())
    if verbose:
        print(f"[graphs] blockwise kNN done ({time.time() - t0:.0f}s); active "
              f"{report['mean_neighbors_with_signal']:.2f}", flush=True)
    return idx.astype(np.int32), wt.astype(np.float32), report, gene_mask


# ----------------------------------------------------------------------------- continuous graphs


def lognorm_dense(X: sparse.csr_matrix, gene_mask: np.ndarray, target_sum: float = 1e4,
                  chunk: int = 20000) -> np.ndarray:
    """log1p(counts per 1e4) for the genes in ``gene_mask`` (library size over all genes), dense float32."""
    lib = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    lib[lib == 0] = 1.0
    Xs = X[:, gene_mask]
    out = np.empty((X.shape[0], int(gene_mask.sum())), dtype=np.float32)
    for s in range(0, X.shape[0], chunk):
        e = min(s + chunk, X.shape[0])
        blk = Xs[s:e].toarray().astype(np.float64)
        blk *= (target_sum / lib[s:e])[:, None]
        out[s:e] = np.log1p(blk).astype(np.float32)
    return out


def continuous_graph(F: np.ndarray, metric: str, k: int = 32, block: int = 2048,
                     device: str = "cuda") -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Exact kNN graph under MSE or Pearson on dense features F (cells x genes).

    MSE:     d_ij = mean_g (F_ig - F_jg)^2; 32 smallest; raw weight d_i(1) / d_ij.
    Pearson: r_ij across genes; 32 largest; raw weight max(r_ij, 0) / max_j r_ij.
    Self is excluded. TF32 is disabled so that neighbour order is computed in full fp32.
    With ``device='cpu'`` and float32 input, ``F`` shares memory with the tensor and is modified in
    place for Pearson (row standardisation); on CUDA the standardisation acts on a device copy.
    """
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n, g = F.shape
    Ft = torch.from_numpy(F).to(device)
    if metric == "pearson":
        Ft -= Ft.mean(dim=1, keepdim=True)
        sd = Ft.pow(2).mean(dim=1, keepdim=True).sqrt()
        sd[sd == 0] = 1.0
        Ft /= sd
        sq = None
    elif metric == "mse":
        sq = Ft.pow(2).sum(dim=1)
    else:
        raise ValueError(metric)
    idx = np.empty((n, k), dtype=np.int32)
    val = np.empty((n, k), dtype=np.float32)
    ar = torch.arange(n, device=device)
    for s in range(0, n, block):
        e = min(s + block, n)
        G = Ft[s:e] @ Ft.T  # (b, n)
        if metric == "pearson":
            S = G / g  # correlation
            S[torch.arange(e - s, device=device), ar[s:e]] = -float("inf")
            v, j = torch.topk(S, k, dim=1, largest=True, sorted=True)
        else:
            D = (sq[s:e, None] + sq[None, :] - 2.0 * G).clamp_min_(0.0) / g
            D[torch.arange(e - s, device=device), ar[s:e]] = float("inf")
            v, j = torch.topk(D, k, dim=1, largest=False, sorted=True)
        idx[s:e] = j.cpu().numpy().astype(np.int32)
        val[s:e] = v.cpu().numpy()
        del G
    del Ft
    torch.cuda.empty_cache()
    if metric == "pearson":
        r = np.maximum(val, 0.0)
        mx = r.max(axis=1, keepdims=True)
        mx[mx < 1e-12] = 1.0
        w = r / mx
        rep = {"metric": "pearson", "median_r_nn1": float(np.median(val[:, 0])),
               "median_r_nn32": float(np.median(val[:, -1]))}
    else:
        eps = 1e-12
        w = (val[:, :1] + eps) / (val + eps)
        rep = {"metric": "mse", "median_d_nn1": float(np.median(val[:, 0])),
               "median_d_nn32": float(np.median(val[:, -1]))}
    w = w.astype(np.float32)
    rep["mean_neighbors_with_signal"] = float((w > 1e-9).sum(1).mean())
    return idx, w, rep


# ----------------------------------------------------------------------------- audit


def edge_phi(X: sparse.csr_matrix, gene_mask: np.ndarray, tau_absolute: float, idx: np.ndarray,
             chunk_edges: int = 20000, device: str = "cuda") -> Dict[str, np.ndarray]:
    """phi coefficient (and 2x2 counts) of the binary patterns for every slot (i, idx[i, s]).

    Binary pattern: count > tau_absolute on the genes in ``gene_mask`` (the BMI gene set).
    Returns arrays of shape idx.shape: phi, n11, plus per-cell n_on.
    """
    import torch

    Bsp = (X[:, gene_mask] > tau_absolute).astype(np.uint8).tocsr()
    n, G = Bsp.shape
    n_on = np.asarray(Bsp.sum(axis=1)).ravel().astype(np.int64)
    # dense bool on GPU, built in row chunks
    B = torch.zeros((n, G), dtype=torch.bool, device=device)
    for s in range(0, n, 20000):
        e = min(s + 20000, n)
        B[s:e] = torch.from_numpy(Bsp[s:e].toarray().astype(bool)).to(device)
    I = np.repeat(np.arange(n, dtype=np.int64), idx.shape[1])
    J = idx.reshape(-1).astype(np.int64)
    n11 = np.empty(I.shape[0], dtype=np.int64)
    for s in range(0, I.shape[0], chunk_edges):
        e = min(s + chunk_edges, I.shape[0])
        ii = torch.from_numpy(I[s:e]).to(device)
        jj = torch.from_numpy(J[s:e]).to(device)
        n11[s:e] = (B[ii] & B[jj]).sum(dim=1).cpu().numpy()
    del B
    torch.cuda.empty_cache()
    a = n_on[I].astype(np.float64)
    b = n_on[J].astype(np.float64)
    c11 = n11.astype(np.float64)
    c10 = a - c11
    c01 = b - c11
    c00 = G - c11 - c10 - c01
    den = np.sqrt(a * (G - a) * b * (G - b))
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.where(den > 0, (c11 * c00 - c10 * c01) / den, 0.0)
    return {"phi": phi.reshape(idx.shape), "n11": n11.reshape(idx.shape), "n_on": n_on, "G": G}


# ----------------------------------------------------------------------------- weights & diagnostics


def softmax_weights(w: np.ndarray, temp: float = 0.25, alpha: float = 1.0) -> np.ndarray:
    """Exactly the BmiVAE transform (numpy version)."""
    w = np.asarray(w, dtype=np.float64)
    if temp <= 0:
        return (w / (w.sum(1, keepdims=True) + 1e-8)).astype(np.float32)
    logits = alpha * w / temp
    logits[w <= 1e-9] = -np.inf
    m = np.max(logits, axis=1, keepdims=True)
    m[~np.isfinite(m)] = 0.0
    ex = np.exp(logits - m)
    s = ex.sum(1, keepdims=True)
    out = np.where(s > 0, ex / np.where(s > 0, s, 1.0), 0.0)
    return out.astype(np.float32)


def graph_summary(idx: np.ndarray, w: np.ndarray, temp: float = 0.25) -> Dict[str, float]:
    """Graph descriptors: mean active neighbours (w > 0), effective neighbours exp(entropy) of the
    softmax weights at temperature ``temp``, median weight of the last slot, symmetric-edge fraction."""
    sw = softmax_weights(w, temp)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(sw > 0, sw * np.log(sw), 0.0).sum(1)
    return {
        "mean_active_neighbors": float((w > 1e-9).sum(1).mean()),
        "median_effective_neighbors_softmax": float(np.median(np.exp(ent))),
        "mean_effective_neighbors_softmax": float(np.mean(np.exp(ent))),
        "median_raw_w_last_slot": float(np.median(w[:, -1])),
        "symmetric_fraction": float(_symmetric_fraction(idx)),
    }


def _symmetric_fraction(idx: np.ndarray) -> float:
    n, k = idx.shape
    A = sparse.csr_matrix((np.ones(n * k, dtype=np.int8), (np.repeat(np.arange(n), k), idx.reshape(-1))), shape=(n, n))
    return float(A.multiply(A.T).nnz / A.nnz)


def edge_overlap(idx1: np.ndarray, idx2: np.ndarray) -> float:
    """Mean per-cell Jaccard of two neighbour sets."""
    n, k = idx1.shape
    A = sparse.csr_matrix((np.ones(n * k, dtype=np.int8), (np.repeat(np.arange(n), k), idx1.reshape(-1))), shape=(n, n))
    B = sparse.csr_matrix((np.ones(n * idx2.shape[1], dtype=np.int8), (np.repeat(np.arange(n), idx2.shape[1]), idx2.reshape(-1))), shape=(n, n))
    inter = np.asarray(A.multiply(B).sum(1)).ravel()
    union = k + idx2.shape[1] - inter
    return float(np.mean(inter / union))


def latent_knn(Z: np.ndarray, k: int, n_jobs: int = 6) -> np.ndarray:
    """k nearest neighbours (Euclidean), self excluded even with duplicates."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=n_jobs).fit(Z)
    _, ind = nn.kneighbors(Z)
    n = Z.shape[0]
    out = np.empty((n, k), dtype=np.int64)
    self_pos = ind == np.arange(n)[:, None]
    has_self = self_pos.any(1)
    # rows containing self: drop it; others: drop the last neighbour
    for_rows = np.flatnonzero(has_self)
    keep = ~self_pos
    out[for_rows] = ind[for_rows][keep[for_rows]].reshape(-1, k)
    other = np.flatnonzero(~has_self)
    out[other] = ind[other, :k]
    return out


def neighbor_preservation(Z: np.ndarray, idx: np.ndarray, w: np.ndarray, k: int = 32,
                          n_jobs: int = 6, knn: Optional[np.ndarray] = None) -> float:
    """Mean over cells of |N_k(i) ∩ G+(i)| / |G+(i)|, G+ = graph neighbours with raw weight > 0."""
    n = Z.shape[0]
    if knn is None:
        knn = latent_knn(Z, k, n_jobs)
    act = w > 0
    rows_g = np.repeat(np.arange(n), idx.shape[1])[act.reshape(-1)]
    cols_g = idx.reshape(-1)[act.reshape(-1)]
    Gm = sparse.csr_matrix((np.ones(rows_g.size, dtype=np.int8), (rows_g, cols_g)), shape=(n, n))
    Gm.data[:] = 1  # duplicates collapse
    L = sparse.csr_matrix((np.ones(n * k, dtype=np.int8), (np.repeat(np.arange(n), k), knn.reshape(-1))), shape=(n, n))
    inter = np.asarray(Gm.multiply(L).sum(1)).ravel()
    deg = np.asarray(Gm.sum(1)).ravel()
    ok = deg > 0
    return float(np.mean(inter[ok] / deg[ok]))
