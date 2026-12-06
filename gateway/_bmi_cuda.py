"""CUDA kernels for binary mutual information (BMI) between all cell pairs (CuPy).

Used by :mod:`gateway.graphs` when a CUDA device and CuPy are available. ``tau`` is the
binarisation threshold on counts (ON = count > tau); ``tau = tau_UMI - 1``.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def cleanup_gpu() -> None:
    """Release cached GPU memory of torch and CuPy (both optional)."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover
        pass
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:  # pragma: no cover
        pass


# One term p log2(p / (p_a p_b)) of the BMI sum from counts over N genes; 0 log 0 = 0.
_PLOGP = r"""
__device__ inline float plogp(int c, float ma, float mb, float N){
    if(c == 0) return 0.0f;
    float p  = c / N;
    float pa = ma / N;
    float pb = mb / N;
    return p * log2f(p / (pa * pb));
}
"""

_FULL_KERNEL_SRC = (
    'extern "C" {'
    + _PLOGP
    + r"""
__global__ void binary_mi_kernel(
    const unsigned int* __restrict__ data, float* __restrict__ out,
    int n_cells, int n_ints, int total_genes, int valid_bits_last
){
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n_cells || j >= n_cells) return;
    const unsigned int* A = data + (size_t)i*n_ints;
    const unsigned int* B = data + (size_t)j*n_ints;
    unsigned int mask = 0xFFFFFFFFu;
    if(valid_bits_last < 32) mask = (1u << valid_bits_last) - 1u;
    int c11=0, c10=0, c01=0;
    for(int k=0;k<n_ints;++k){
        unsigned int a = A[k]; unsigned int b = B[k];
        if(k==n_ints-1 && valid_bits_last<32){ a &= mask; b &= mask; }
        c11 += __popc(a & b); c10 += __popc(a & (~b)); c01 += __popc((~a) & b);
    }
    int c00 = total_genes - (c11+c10+c01);
    float Nf = (float)total_genes;
    float a_on=(float)(c11+c10), a_off=Nf-a_on;
    float b_on=(float)(c11+c01), b_off=Nf-b_on;
    float mi=0.0f;
    mi += plogp(c11,a_on,b_on,Nf); mi += plogp(c10,a_on,b_off,Nf);
    mi += plogp(c01,a_off,b_on,Nf); mi += plogp(c00,a_off,b_off,Nf);
    out[(size_t)i*n_cells + j] = mi;
}
}"""
)

_BLOCK_KERNEL_SRC = (
    'extern "C" {'
    + _PLOGP
    + r"""
__global__ void binary_mi_block_kernel(
    const unsigned int* __restrict__ data, float* __restrict__ out,
    int n_cells, int n_ints, int total_genes, int valid_bits_last,
    int row_offset, int n_rows_block
){
    int i_local = blockIdx.y * blockDim.y + threadIdx.y;
    int j       = blockIdx.x * blockDim.x + threadIdx.x;
    if (i_local >= n_rows_block || j >= n_cells) return;
    int i = row_offset + i_local;
    const unsigned int* A = data + (size_t)i*n_ints;
    const unsigned int* B = data + (size_t)j*n_ints;
    unsigned int mask = 0xFFFFFFFFu;
    if(valid_bits_last < 32) mask = (1u << valid_bits_last) - 1u;
    int c11=0, c10=0, c01=0;
    for(int k=0;k<n_ints;++k){
        unsigned int a = A[k]; unsigned int b = B[k];
        if(k==n_ints-1 && valid_bits_last<32){ a &= mask; b &= mask; }
        c11 += __popc(a & b); c10 += __popc(a & (~b)); c01 += __popc((~a) & b);
    }
    int c00 = total_genes-(c11+c10+c01);
    float Nf = (float)total_genes;
    float a_on=(float)(c11+c10), a_off=Nf-a_on;
    float b_on=(float)(c11+c01), b_off=Nf-b_on;
    float mi=0.0f;
    mi += plogp(c11,a_on,b_on,Nf); mi += plogp(c10,a_on,b_off,Nf);
    mi += plogp(c01,a_off,b_on,Nf); mi += plogp(c00,a_off,b_off,Nf);
    out[(size_t)i_local*n_cells + j] = mi;
}
}"""
)

# compiled on first use (CuPy compiles RawKernel sources at the first launch)
_kernel_full = None
_kernel_block = None


def _get_kernels():
    global _kernel_full, _kernel_block
    if _kernel_full is None:
        import cupy as cp

        _kernel_full = cp.RawKernel(_FULL_KERNEL_SRC, "binary_mi_kernel")
        _kernel_block = cp.RawKernel(_BLOCK_KERNEL_SRC, "binary_mi_block_kernel")
    return _kernel_full, _kernel_block


def pack_binary_matrix(X, tau: float):
    """Binarise ``X`` (cells x genes; ON = value > ``tau``) and pack 32 genes per uint32, bit j = gene j.

    Returns ``(packed (cells x n_ints), n_genes, n_ints, valid_bits_last)``; the unused high bits of
    the last word are zero and masked again in the kernels.
    """
    if sparse.issparse(X) and not sparse.isspmatrix_csc(X):
        X = X.tocsc()

    n_cells, n_genes = X.shape
    n_ints = (n_genes + 31) // 32
    packed = np.zeros((n_cells, n_ints), dtype=np.uint32)

    for k in range(n_ints):
        start, end = k * 32, min((k + 1) * 32, n_genes)
        chunk = X[:, start:end]
        if sparse.issparse(chunk):
            chunk = chunk.toarray()
        chunk_bin = (chunk > tau).astype(np.uint8)
        cols = chunk_bin.shape[1]
        if cols < 32:
            chunk_bin = np.pad(chunk_bin, ((0, 0), (0, 32 - cols)))
        packed[:, k] = (
            np.ascontiguousarray(np.packbits(chunk_bin, axis=1, bitorder="little"))
            .view(np.uint32)
            .ravel()
        )

    valid_bits_last = n_genes % 32 or 32
    return packed, n_genes, n_ints, valid_bits_last


def compute_binary_mi_full(binary_matrix: np.ndarray, block_x: int = 16, block_y: int = 16) -> np.ndarray:
    """All-pairs BMI (cells x cells, float32, base 2) of a 0/1 matrix on the GPU; one thread per pair."""
    import cupy as cp

    cleanup_gpu()
    kernel, _ = _get_kernels()
    packed, total_genes, n_ints, valid_bits_last = pack_binary_matrix(binary_matrix, 0.5)
    n_cells = packed.shape[0]
    packed_gpu = cp.asarray(packed, dtype=cp.uint32)
    mi_gpu = cp.zeros((n_cells, n_cells), dtype=cp.float32)
    grid = ((n_cells + block_x - 1) // block_x, (n_cells + block_y - 1) // block_y, 1)
    kernel(
        grid,
        (block_x, block_y, 1),
        (packed_gpu, mi_gpu, n_cells, n_ints, total_genes, valid_bits_last),
    )
    return mi_gpu.get()


def compute_bmi_knn_blockwise(
    X,
    tau: float,
    n_neighbors: int,
    *,
    block_x: int = 16,
    block_y: int = 16,
    target_gpu_frac: float = 0.6,
    max_gpu_gb: float = 64.0,
    max_ram_gb: float = 64.0,
    bmi_th: float | None = None,
    keep_top_fraction: float = 0.9,
    normalize: bool = True,
):
    """BMI kNN graph of the cells of ``X`` (cells x genes counts) without the full cells x cells matrix.

    Rows of the BMI matrix are computed on the GPU in blocks sized to the free GPU memory and
    ``max_ram_gb``; each row keeps its ``n_neighbors`` highest-BMI cells (same rule as
    :func:`gateway.graphs._select_rows`), weights at or below ``bmi_th`` set to 0 and, with
    ``normalize``, divided by the row maximum. Returns ``(idx, weights)``, each cells x n_neighbors.
    """
    import cupy as cp

    cleanup_gpu()
    _, kernel_block = _get_kernels()

    n_cells = X.shape[0]
    if n_neighbors >= n_cells:
        raise ValueError("n_neighbors must be < n_cells")

    packed, total_genes, n_ints, valid_bits_last = pack_binary_matrix(X, tau)
    packed_gpu = cp.asarray(packed, dtype=cp.uint32)
    packed_bytes = packed_gpu.nbytes

    neighbors_idx = np.zeros((n_cells, n_neighbors), dtype=np.int32)
    neighbors_weight = np.zeros((n_cells, n_neighbors), dtype=np.float32)

    free_gpu = float(cp.cuda.runtime.memGetInfo()[0])
    avail_gpu = min(free_gpu * target_gpu_frac, max_gpu_gb * 1024**3 - packed_bytes)
    if avail_gpu <= 0:
        raise MemoryError("Insufficient GPU memory for blockwise BMI computation")
    bytes_per_row = 4 * n_cells
    block_rows = min(
        16384,
        max(1, int(avail_gpu // bytes_per_row)),
        max(1, int(max_ram_gb * 1024**3 // bytes_per_row)),
    )
    n_blocks = (n_cells + block_rows - 1) // block_rows
    k_partition = max(n_neighbors * 5, n_neighbors + 32)  # candidate pool before sorting (160 for 32 neighbours)

    for block_idx in range(n_blocks):
        row_offset = block_idx * block_rows
        rows = min(block_rows, n_cells - row_offset)

        mi_gpu = cp.zeros((rows, n_cells), dtype=cp.float32)
        grid = ((n_cells + block_x - 1) // block_x, (rows + block_y - 1) // block_y, 1)
        kernel_block(
            grid,
            (block_x, block_y, 1),
            (packed_gpu, mi_gpu, n_cells, n_ints, total_genes, valid_bits_last, row_offset, rows),
        )
        mi_block = mi_gpu.get()

        for i_local in range(rows):
            i_global = row_offset + i_local
            row = mi_block[i_local]
            row[i_global] = -np.inf

            k_eff = min(k_partition, n_cells - 1)
            if k_eff > 0:
                cand = np.argpartition(-row, kth=k_eff - 1)[:k_eff]
                order = cand[np.argsort(-row[cand])]
            else:
                order = np.array([], dtype=int)

            if bmi_th is not None:
                strong_mask = row[order] > bmi_th
                strong = order[strong_mask] if strong_mask.any() else order
            else:
                strong = order

            n_keep = min(n_neighbors, max(1, int(np.ceil(keep_top_fraction * strong.size))))
            selected = list(strong[:n_keep])
            if len(selected) < n_neighbors:
                selected_set = set(selected) | {i_global}
                for cand in order:
                    if cand not in selected_set:
                        selected.append(cand)
                        selected_set.add(cand)
                        if len(selected) == n_neighbors:
                            break

            idx_arr = np.array(selected[:n_neighbors], dtype=np.int32)
            weights = row[idx_arr].copy()
            if bmi_th is not None:
                weights[weights <= bmi_th] = 0.0
            weights = np.maximum(weights, 0.0)
            if normalize:
                max_w = weights.max()
                weights = weights / max_w if max_w > 1e-9 else weights * 0.0
            neighbors_idx[i_global] = idx_arr
            neighbors_weight[i_global] = weights

        del mi_gpu, mi_block
        cp.get_default_memory_pool().free_all_blocks()

    cleanup_gpu()
    return neighbors_idx, neighbors_weight
