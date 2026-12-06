"""Sparse BMI kNN graph: gene detection filter, binarisation, permutation null and top-k BMI neighbours (CPU, or CuPy kernels on the GPU)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import sparse

from .utils import cleanup_gpu


def compute_detection_rate(X) -> np.ndarray:
    if sparse.issparse(X):
        return np.asarray((X > 0).sum(axis=0)).ravel() / X.shape[0]
    return (X > 0).mean(axis=0)


def filter_genes_by_sparsity(
    X,
    det_lo: float = 0.01,
    det_hi: float = 0.50,
    verbose: bool = True,
) -> Tuple[object, np.ndarray]:
    """Keep genes detected (count > 0) in a fraction of cells within [det_lo, det_hi].
    Returns (X restricted to the kept genes, boolean gene mask)."""
    det = compute_detection_rate(X)
    mask = (det >= det_lo) & (det <= det_hi)
    if verbose:
        print(
            f"[SparseBMI] Gene filter: {mask.sum()}/{X.shape[1]} kept "
            f"(det {det_lo*100:.0f}-{det_hi*100:.0f}%)"
        )
    if not mask.any():
        raise ValueError(f"No genes pass sparsity filter [{det_lo}, {det_hi}].")
    return X[:, mask], mask


def _positive_values(X) -> np.ndarray:
    if sparse.issparse(X):
        return X.data
    return np.asarray(X[X > 0]).ravel()


def _compute_binary_mi_cpu(binary: np.ndarray) -> np.ndarray:
    n, G = binary.shape
    N = float(G)
    b = binary.astype(np.float32)
    n_on = b.sum(axis=1)
    n_off = N - n_on

    c11 = b @ b.T
    c10 = n_on[:, None] - c11
    c01 = n_on[None, :] - c11
    c00 = N - c11 - c10 - c01

    def _plogp(c, pa, pb):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = c / N
            return np.where(
                (c > 0) & (pa > 0) & (pb > 0),
                p * np.log2(p / (pa * pb / N / N)),
                0.0,
            )

    mi = (
        _plogp(c11, n_on[:, None], n_on[None, :])
        + _plogp(c10, n_on[:, None], n_off[None, :])
        + _plogp(c01, n_off[:, None], n_on[None, :])
        + _plogp(c00, n_off[:, None], n_off[None, :])
    )
    np.fill_diagonal(mi, 0.0)
    return mi.astype(np.float32)


def _estimate_null_threshold(
    X_filtered,
    tau: float,
    n_permutations: int,
    percentile: float,
    verbose: bool = True,
) -> float:
    rng = np.random.default_rng(42)
    n_cells, n_genes = X_filtered.shape
    n_sub = min(1000, n_cells)
    sub = X_filtered[rng.choice(n_cells, n_sub, replace=False)]
    if sparse.issparse(sub):
        sub = sub.toarray()
    binary = (np.asarray(sub) > tau).astype(np.uint8)

    null_mis = []
    for perm in range(n_permutations):
        shuffled = binary.copy()
        for gene_idx in range(n_genes):
            rng.shuffle(shuffled[:, gene_idx])
        try:
            from .bmi_cuda import compute_binary_mi_full

            mi = compute_binary_mi_full(shuffled)
        except Exception:
            mi = _compute_binary_mi_cpu(shuffled)
        null_mis.append(mi[np.triu_indices(n_sub, k=1)])
        if verbose and (perm + 1) % 5 == 0:
            print(f"[SparseBMI] Null permutation {perm + 1}/{n_permutations}")
    return float(np.percentile(np.concatenate(null_mis), percentile))


def compute_sparse_bmi_knn(
    X,
    n_neighbors: int = 32,
    tau_percentile: float | None = 30.0,
    tau_absolute: float | None = None,
    det_lo: float = 0.01,
    det_hi: float = 0.50,
    null_percentile: float = 99.0,
    n_permutations: int = 20,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Top-``n_neighbors`` BMI graph of the cells of X (cells x genes counts).

    Genes are filtered by detection (``det_lo``, ``det_hi``); a count is ON if it exceeds
    ``tau_absolute`` (or, if None, the ``tau_percentile`` of the positive values). The binary mutual
    information between cells is set to 0 below the ``null_percentile`` of a gene-permutation null
    (``n_permutations`` shuffles of a 1,000-cell subsample). For more than 5,000 cells the blockwise
    GPU kernel is used; otherwise (or if it fails) the full n x n matrix is computed.
    The defaults are generic; the BMI-scVI training recipe passes det_hi = 0.75, tau_absolute = 1,
    null_percentile = 25 and n_permutations = 50 (``constants.DEFAULT_TRAINING``).

    Returns (idx, w, report): int32 (n, k) neighbour indices, float32 (n, k) weights scaled to a
    row maximum of 1 (0 = inactive slot), and a dict of graph diagnostics.
    """
    n_cells = X.shape[0]
    report: Dict[str, object] = {}

    X_sparse, gene_mask = filter_genes_by_sparsity(X, det_lo, det_hi, verbose)
    report["n_genes_total"] = int(X.shape[1])
    report["n_genes_kept"] = int(gene_mask.sum())
    report["det_lo"] = det_lo
    report["det_hi"] = det_hi

    if tau_absolute is not None:
        tau = float(tau_absolute)
    else:
        nz = _positive_values(X_sparse)
        if nz.size == 0:
            raise RuntimeError("No non-zero values after sparsity filtering.")
        tau = float(np.percentile(nz, tau_percentile))
    report["tau"] = tau

    if sparse.issparse(X_sparse):
        report["binary_density"] = float((X_sparse > tau).nnz / (X_sparse.shape[0] * X_sparse.shape[1]))
    else:
        report["binary_density"] = float((X_sparse > tau).mean())
    if verbose:
        print(f"[SparseBMI] tau={tau:.4f}, density={report['binary_density']:.3f}")

    print(
        f"[SparseBMI] Estimating null threshold with {n_permutations} permutations "
        f"at percentile {null_percentile}"
    )
    null_th = _estimate_null_threshold(X_sparse, tau, n_permutations, null_percentile, verbose)
    report["null_threshold"] = null_th
    if verbose:
        print(f"[SparseBMI] Null threshold: {null_th:.6f}")

    if n_cells > 5000:
        try:
            from .bmi_cuda import compute_bmi_knn_blockwise

            if verbose:
                print(f"[SparseBMI] Blockwise GPU kNN ({n_cells} cells)...")
            idx, wt = compute_bmi_knn_blockwise(
                X_sparse,
                tau=tau,
                n_neighbors=n_neighbors,
                bmi_th=null_th,
                normalize=True,
            )
            report["compute_method"] = "gpu_blockwise"
            report["mean_neighbors_with_signal"] = float((wt > 0).sum(1).mean())
            if verbose:
                print(
                    f"[SparseBMI] Mean active neighbors: "
                    f"{report['mean_neighbors_with_signal']:.1f}"
                )
            cleanup_gpu()
            return idx.astype(np.int32), wt.astype(np.float32), report
        except Exception as exc:
            if verbose:
                print(f"[SparseBMI] GPU blockwise path failed ({exc}); falling back.")

    if sparse.issparse(X_sparse):
        binary = (X_sparse > tau).toarray().astype(np.uint8)
    else:
        binary = (np.asarray(X_sparse) > tau).astype(np.uint8)

    try:
        from .bmi_cuda import compute_binary_mi_full

        if verbose:
            print("[SparseBMI] Full MI on GPU...")
        mi = compute_binary_mi_full(binary).astype(np.float32)
        report["compute_method"] = "gpu_full"
    except Exception:
        if verbose:
            print("[SparseBMI] CPU fallback...")
        mi = _compute_binary_mi_cpu(binary)
        report["compute_method"] = "cpu"
    np.fill_diagonal(mi, 0.0)
    mi[mi < null_th] = 0.0

    neighbors_idx = np.zeros((n_cells, n_neighbors), dtype=np.int32)
    neighbors_weight = np.zeros((n_cells, n_neighbors), dtype=np.float32)
    for i in range(n_cells):
        row = mi[i].copy()
        row[i] = -np.inf
        if n_neighbors < n_cells:
            top = np.argpartition(-row, n_neighbors)[:n_neighbors]
            top = top[np.argsort(-row[top])]
        else:
            top = np.argsort(-row)[:n_neighbors]
        neighbors_idx[i] = top
        neighbors_weight[i] = np.maximum(row[top], 0.0)

    row_max = neighbors_weight.max(axis=1, keepdims=True)
    row_max[row_max < 1e-9] = 1.0
    neighbors_weight /= row_max

    report["mean_neighbors_with_signal"] = float((neighbors_weight > 0).sum(1).mean())
    if verbose:
        print(
            f"[SparseBMI] kNN built: {n_cells} x {n_neighbors}, "
            f"active neighbors={report['mean_neighbors_with_signal']:.1f}"
        )
    return neighbors_idx, neighbors_weight, report
