"""Cell-cell graphs: the binary co-detection (BMI) graph and comparison graphs.

BMI graph (Methods, "BMI computation")
---------------------------------------
1. Gene filter: genes detected (>= 1 UMI) in 1-75% of cells, inclusive (the set G of G' genes).
2. A retained gene is ON in a cell if its UMI count is >= tau_UMI = 2 (implemented as count > 1).
3. For cells i, j: p_i(a), p_j(b), p_ij(a, b) are ON/OFF frequencies over the G' genes and
   BMI(i, j) = sum_{a,b} p_ij(a,b) log2(p_ij(a,b) / (p_i(a) p_j(b))), 0 log 0 = 0.
4. Null: 50 column permutations of the binarised matrix (1,000 random cells); BMI values below the
   25th percentile of the null are zeroed.
5. Each cell keeps its top 32 BMI neighbours. Above 5,000 cells the computation is blockwise and
   each cell's 32 neighbours are the highest-BMI cells among up to 160 candidates; neighbours at or
   below the null threshold get zero weight.
6. Raw weights are the retained BMI values divided by the row maximum. BMI-scVI turns them into
   fixed attraction weights with a softmax at temperature T = 0.25 (:func:`softmax_weights`).

The GPU path (CuPy kernels in ``_bmi_cuda``) is used when available; a NumPy path gives the same
quantities on CPU (slower).

Comparison graphs: 32-nearest-neighbour graphs from mean squared error or Pearson correlation of
log1p(counts per 10,000) on the same genes (:func:`continuous_graph`), weighted identically.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse

from .config import section


# ----------------------------------------------------------------------------- helpers
def detection_mask(X, det_lo: float = 0.01, det_hi: float = 0.75) -> np.ndarray:
    """Genes (columns of ``X``, cells x genes) detected in a fraction of cells within [det_lo, det_hi]."""
    X = sparse.csr_matrix(X)
    det = np.asarray((X > 0).sum(axis=0)).ravel() / X.shape[0]
    return (det >= det_lo) & (det <= det_hi)


def _gpu_available() -> bool:
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def bmi_dense_cpu(binary: np.ndarray) -> np.ndarray:
    """BMI between all rows of a 0/1 matrix (cells x genes), base-2 logarithm, diagonal 0."""
    n, G = binary.shape
    N = float(G)
    b = binary.astype(np.float32)
    n_on = b.sum(axis=1)
    n_off = N - n_on
    # 2 x 2 contingency counts of every cell pair over the genes (ON/ON, ON/OFF, OFF/ON, OFF/OFF)
    c11 = b @ b.T
    c10 = n_on[:, None] - c11
    c01 = n_on[None, :] - c11
    c00 = N - c11 - c10 - c01

    def plogp(c, pa, pb):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = c / N
            return np.where((c > 0) & (pa > 0) & (pb > 0), p * np.log2(p / (pa * pb / N / N)), 0.0)

    mi = (plogp(c11, n_on[:, None], n_on[None, :]) + plogp(c10, n_on[:, None], n_off[None, :])
          + plogp(c01, n_off[:, None], n_on[None, :]) + plogp(c00, n_off[:, None], n_off[None, :]))
    np.fill_diagonal(mi, 0.0)
    return mi.astype(np.float32)


def _bmi_rows_cpu(B_rows: np.ndarray, B_all: np.ndarray, n_on_all: np.ndarray) -> np.ndarray:
    """BMI of a block of rows against all rows (float32, same formula as the GPU kernel)."""
    G = float(B_all.shape[1])
    n_on_r = B_rows.sum(axis=1).astype(np.float32)
    c11 = (B_rows.astype(np.float32) @ B_all.T.astype(np.float32))
    a_on = n_on_r[:, None]
    b_on = n_on_all[None, :].astype(np.float32)
    c10 = a_on - c11
    c01 = b_on - c11
    c00 = G - c11 - c10 - c01
    a_off, b_off = G - a_on, G - b_on

    def plogp(c, ma, mb):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = c / G
            v = p * np.log2(p / ((ma / G) * (mb / G)))
        return np.where(c > 0, v, 0.0)

    return (plogp(c11, a_on, b_on) + plogp(c10, a_on, b_off) + plogp(c01, a_off, b_on) + plogp(c00, a_off, b_off)).astype(np.float32)


def null_threshold(X_filtered, tau: float, n_permutations: int = 50, percentile: float = 25.0, use_gpu: bool | None = None) -> float:
    """Percentile of BMI under column permutations of the binarised matrix (1,000 random cells; rng seed 42)."""
    use_gpu = _gpu_available() if use_gpu is None else use_gpu
    rng = np.random.default_rng(42)
    n_cells, n_genes = X_filtered.shape
    n_sub = min(1000, n_cells)
    sub = X_filtered[rng.choice(n_cells, n_sub, replace=False)]
    sub = sub.toarray() if sparse.issparse(sub) else np.asarray(sub)
    binary = (sub > tau).astype(np.uint8)
    vals = []
    for _ in range(n_permutations):
        # shuffling each gene across cells keeps every gene's ON rate and removes co-detection
        sh = binary.copy()
        for g in range(n_genes):
            rng.shuffle(sh[:, g])
        mi = None
        if use_gpu:
            try:
                from ._bmi_cuda import compute_binary_mi_full

                mi = compute_binary_mi_full(sh)
            except Exception:
                mi = None
        if mi is None:
            mi = bmi_dense_cpu(sh)
        vals.append(mi[np.triu_indices(n_sub, k=1)])  # distinct cell pairs only
    return float(np.percentile(np.concatenate(vals), percentile))


def _select_rows(mi_block, row_offset, n_neighbors, bmi_th, k_candidates):
    """Top-k selection of the blockwise path (identical rule on GPU and CPU outputs).

    ``mi_block``: BMI of cells ``row_offset ..`` against all cells (modified in place: self set to
    -inf). Because ``order`` is sorted by decreasing BMI, ``strong`` is a prefix of it and the
    selection equals the ``n_neighbors`` highest-BMI cells; neighbours at or below ``bmi_th`` keep
    their slot with weight 0. Weights are divided by the row maximum.
    """
    rows, n_cells = mi_block.shape
    idx = np.zeros((rows, n_neighbors), dtype=np.int32)
    wt = np.zeros((rows, n_neighbors), dtype=np.float32)
    k_eff = min(k_candidates, n_cells - 1)
    for i_local in range(rows):
        i_global = row_offset + i_local
        row = mi_block[i_local]
        row[i_global] = -np.inf
        cand = np.argpartition(-row, kth=k_eff - 1)[:k_eff]
        order = cand[np.argsort(-row[cand])]
        strong = order[row[order] > bmi_th] if (row[order] > bmi_th).any() else order
        n_keep = min(n_neighbors, max(1, int(np.ceil(0.9 * strong.size))))
        sel = list(strong[:n_keep])
        if len(sel) < n_neighbors:
            seen = set(sel) | {i_global}
            for c in order:
                if c not in seen:
                    sel.append(c)
                    seen.add(c)
                    if len(sel) == n_neighbors:
                        break
        ia = np.array(sel[:n_neighbors], dtype=np.int32)
        w = row[ia].copy()
        w[w <= bmi_th] = 0.0
        w = np.maximum(w, 0.0)
        mx = w.max()
        idx[i_local] = ia
        wt[i_local] = w / mx if mx > 1e-9 else w * 0.0
    return idx, wt


def _blockwise_cpu(X_filtered, tau, n_neighbors, bmi_th, k_candidates, block_rows: int = 2048):
    """CPU version of the blockwise BMI graph (dense 0/1 matrix in memory; ``block_rows`` rows at a time)."""
    B = (sparse.csr_matrix(X_filtered) > tau).astype(np.float32).toarray()
    n_on = B.sum(axis=1)
    n = B.shape[0]
    idx = np.zeros((n, n_neighbors), dtype=np.int32)
    wt = np.zeros((n, n_neighbors), dtype=np.float32)
    for s in range(0, n, block_rows):
        e = min(n, s + block_rows)
        mi = _bmi_rows_cpu(B[s:e], B, n_on)
        idx[s:e], wt[s:e] = _select_rows(mi, s, n_neighbors, bmi_th, k_candidates)
    return idx, wt


def bmi_graph(X, tau_umi: int | None = None, n_neighbors: int | None = None, det_lo: float | None = None, det_hi: float | None = None,
              null_percentile: float | None = None, n_permutations: int | None = None, device: str = "auto",
              max_gpu_gb: float = 20.0, verbose: bool = False):
    """Binary co-detection graph of the cells of ``X`` (cells x genes counts, all genes).

    Returns ``(idx, w, report, gene_mask)``: (n, 32) neighbour indices, raw weights in [0, 1] (row
    maximum 1; 0 = inactive), a report dict and the retained-gene mask. ``device``: "auto", "gpu" or "cpu".
    """
    cfg = section("bmi")
    tau_umi = cfg["tau_umi"] if tau_umi is None else tau_umi
    n_neighbors = cfg["n_neighbors"] if n_neighbors is None else n_neighbors
    det_lo = cfg["det_lo"] if det_lo is None else det_lo
    det_hi = cfg["det_hi"] if det_hi is None else det_hi
    null_percentile = cfg["null_percentile"] if null_percentile is None else null_percentile
    n_permutations = cfg["null_permutations"] if n_permutations is None else n_permutations
    use_gpu = _gpu_available() if device == "auto" else device == "gpu"
    tau = float(tau_umi) - 1.0  # ON = count >= tau_UMI  <=>  count > tau_UMI - 1
    X = sparse.csr_matrix(X)
    gene_mask = detection_mask(X, det_lo, det_hi)
    if not gene_mask.any():
        raise ValueError("no gene passes the detection filter")
    Xf = X[:, gene_mask]
    n = X.shape[0]
    rep = {"n_cells": int(n), "n_genes_total": int(X.shape[1]), "n_genes_kept": int(gene_mask.sum()), "tau_umi": tau_umi,
           "on_fraction": float((Xf > tau).nnz / (Xf.shape[0] * Xf.shape[1]))}
    t0 = time.time()
    th = null_threshold(Xf, tau, n_permutations, null_percentile, use_gpu=use_gpu)
    rep["null_threshold"] = th
    if verbose:
        print(f"[bmi] null threshold {th:.6f} ({time.time() - t0:.0f} s)", flush=True)
    k_cand = max(n_neighbors * cfg["gpu_candidates_factor"], n_neighbors + 32)
    if n <= 5000:
        binary = (Xf > tau).toarray().astype(np.uint8)
        mi = None
        if use_gpu:
            try:
                from ._bmi_cuda import compute_binary_mi_full

                mi = compute_binary_mi_full(binary).astype(np.float32)
                rep["compute_method"] = "gpu_full"
            except Exception:
                mi = None
        if mi is None:
            mi = bmi_dense_cpu(binary)
            rep["compute_method"] = "cpu_full"
        np.fill_diagonal(mi, 0.0)
        mi[mi < th] = 0.0  # below the null percentile: no signal
        idx = np.zeros((n, n_neighbors), dtype=np.int32)
        w = np.zeros((n, n_neighbors), dtype=np.float32)
        for i in range(n):
            row = mi[i].copy()
            row[i] = -np.inf
            top = np.argpartition(-row, n_neighbors)[:n_neighbors] if n_neighbors < n else np.argsort(-row)[:n_neighbors]
            top = top[np.argsort(-row[top])]
            idx[i] = top
            w[i] = np.maximum(row[top], 0.0)
        mx = w.max(axis=1, keepdims=True)
        mx[mx < 1e-9] = 1.0
        w /= mx
    else:
        if use_gpu:
            from ._bmi_cuda import compute_bmi_knn_blockwise

            idx, w = compute_bmi_knn_blockwise(Xf, tau=tau, n_neighbors=n_neighbors, bmi_th=th, normalize=True,
                                               max_gpu_gb=max_gpu_gb, max_ram_gb=24.0)
            rep["compute_method"] = "gpu_blockwise"
        else:
            idx, w = _blockwise_cpu(Xf, tau, n_neighbors, th, k_cand)
            rep["compute_method"] = "cpu_blockwise"
    rep["mean_neighbors_with_signal"] = float((w > 0).sum(1).mean())
    rep["seconds"] = round(time.time() - t0, 1)
    return idx.astype(np.int32), w.astype(np.float32), rep, gene_mask


def softmax_weights(w: np.ndarray, temp: float | None = None, alpha: float | None = None) -> np.ndarray:
    """Fixed attraction weights: softmax over a cell's neighbours of alpha * w / T (inactive slots excluded).

    ``w``: raw weights from :func:`bmi_graph` (cells x neighbours). Rows without an active neighbour
    get all-zero weights. ``temp <= 0`` gives plain row normalisation instead of the softmax.
    """
    cfg = section("bmi")
    temp = cfg["softmax_temp"] if temp is None else temp
    alpha = cfg["softmax_alpha"] if alpha is None else alpha
    w = np.asarray(w, dtype=np.float64)
    if temp <= 0:
        return (w / (w.sum(1, keepdims=True) + 1e-8)).astype(np.float32)
    logits = alpha * w / temp
    logits[w <= 1e-9] = -np.inf
    m = np.max(logits, axis=1, keepdims=True)
    m[~np.isfinite(m)] = 0.0
    ex = np.exp(logits - m)
    s = ex.sum(1, keepdims=True)
    return np.where(s > 0, ex / np.where(s > 0, s, 1.0), 0.0).astype(np.float32)


# ----------------------------------------------------------------------------- comparison graphs
def lognorm(X, gene_mask=None, target_sum: float = 1e4) -> np.ndarray:
    """log1p(counts per 10,000) (library size over all genes) for the genes in ``gene_mask``, dense float32."""
    X = sparse.csr_matrix(X, dtype=np.float64)
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    Xs = X if gene_mask is None else X[:, gene_mask]
    Xn = sparse.diags(target_sum / lib) @ Xs
    Xn.data = np.log1p(Xn.data)
    return Xn.toarray().astype(np.float32)


def continuous_graph(F: np.ndarray, metric: str, k: int = 32, block: int = 2048) -> tuple[np.ndarray, np.ndarray, dict]:
    """Exact kNN graph under mean squared error ("mse") or Pearson correlation ("pearson") of the rows of F.

    MSE: k smallest d_ij = mean_g (F_ig - F_jg)^2, raw weight d_i(1) / d_ij. Pearson: k largest r_ij,
    raw weight max(r_ij, 0) / max_j r_ij. Self excluded.
    """
    F = np.asarray(F, dtype=np.float32)
    n, g = F.shape
    if metric == "pearson":
        # standardise each cell's profile so that a dot product / g is the Pearson correlation
        F = F - F.mean(axis=1, keepdims=True)
        sd = np.sqrt((F**2).mean(axis=1, keepdims=True))
        sd[sd == 0] = 1.0
        F = F / sd
    elif metric == "mse":
        sq = (F.astype(np.float64) ** 2).sum(axis=1)
    else:
        raise ValueError(metric)
    idx = np.empty((n, k), dtype=np.int32)
    val = np.empty((n, k), dtype=np.float32)
    for s in range(0, n, block):
        e = min(s + block, n)
        Gm = F[s:e].astype(np.float64) @ F.T.astype(np.float64)
        ar = np.arange(e - s)
        if metric == "pearson":
            S = Gm / g
            S[ar, ar + s] = -np.inf
            j = np.argpartition(-S, k, axis=1)[:, :k]
            v = np.take_along_axis(S, j, 1)
            o = np.argsort(-v, axis=1)
        else:
            D = np.maximum(sq[s:e, None] + sq[None, :] - 2.0 * Gm, 0.0) / g
            D[ar, ar + s] = np.inf
            j = np.argpartition(D, k, axis=1)[:, :k]
            v = np.take_along_axis(D, j, 1)
            o = np.argsort(v, axis=1)
        idx[s:e] = np.take_along_axis(j, o, 1)
        val[s:e] = np.take_along_axis(v, o, 1)
    if metric == "pearson":
        r = np.maximum(val, 0.0)
        mx = r.max(axis=1, keepdims=True)
        mx[mx < 1e-12] = 1.0
        w = r / mx
    else:
        w = (val[:, :1] + 1e-12) / (val + 1e-12)
    return idx, w.astype(np.float32), {"metric": metric, "mean_neighbors_with_signal": float((w > 1e-9).sum(1).mean())}


def neighbor_preservation(Z: np.ndarray, idx: np.ndarray, w: np.ndarray, k: int = 32, n_jobs: int = 4) -> float:
    """Mean over cells of |N_k(i) ∩ G+(i)| / |G+(i)|, with G+ the graph neighbours of positive weight.

    N_k(i): the ``k`` nearest neighbours of cell i in the representation ``Z``; ``idx`` / ``w``: the
    graph (cells x neighbours). Cells without positive-weight neighbours are skipped.
    """
    from .gate1 import knn_graph

    n = Z.shape[0]
    knn, _ = knn_graph(Z, k=k, n_jobs=n_jobs)
    act = (w > 0).reshape(-1)
    Gm = sparse.csr_matrix((np.ones(act.sum(), np.int8), (np.repeat(np.arange(n), idx.shape[1])[act], idx.reshape(-1)[act])),
                           shape=(n, n))
    Gm.data[:] = 1
    L = sparse.csr_matrix((np.ones(n * k, np.int8), (np.repeat(np.arange(n), k), knn.reshape(-1))), shape=(n, n))
    inter = np.asarray(Gm.multiply(L).sum(1)).ravel()
    deg = np.asarray(Gm.sum(1)).ravel()
    ok = deg > 0
    return float(np.mean(inter[ok] / deg[ok]))
