"""Binary mutual information (BMI) between all pairs of cells on a CUDA GPU (CuPy RawKernel), and the null threshold
from column-permuted data; used by dense_train.compute_global_mi (dense PBMC variant).

BMI of cells i and j is the mutual information (bits) of their binary ON/OFF vectors over the genes, from the 2 x 2
table of gene counts (c11, c10, c01, c00); genes are bit-packed into uint32 words. The kernel of
`compute_binary_mi_gpu` is the same computation as `binary_mi_kernel` in gateway/_bmi_cuda.py.
Only `compute_binary_mi_gpu` and `compute_bmi_null_threshold` are used by the analyses; the blockwise variant, the kNN
helpers (`mi_to_knn`, `mi_to_knn_graph`) and the self-test under __main__ are not used.
"""

from __future__ import annotations

import numpy as np
import cupy as cp
from scipy import sparse
from typing import Tuple


# ---------------------------------------------------------------------
# Bit-packing
# ---------------------------------------------------------------------
def pack_binary_matrix(binary_matrix: np.ndarray):
    """
    Bit-pack a binary (0/1) matrix into uint32 blocks for GPU MI.
    """
    if not isinstance(binary_matrix, np.ndarray):
        raise TypeError("binary_matrix must be a NumPy array.")
    if binary_matrix.ndim != 2:
        raise ValueError("binary_matrix must be 2D (cells × genes).")

    N, G = binary_matrix.shape
    G_pad = ((G + 31) // 32) * 32
    pad = G_pad - G

    if pad > 0:
        bin_pad = np.pad(
            binary_matrix,
            ((0, 0), (0, pad)),
            mode="constant",
            constant_values=0,
        )
    else:
        bin_pad = binary_matrix

    n_ints = G_pad // 32
    packed = np.zeros((N, n_ints), dtype=np.uint32)

    for k in range(n_ints):
        chunk = bin_pad[:, k * 32:(k + 1) * 32]  # (N, 32)
        val = np.zeros(N, dtype=np.uint32)
        for bit in range(32):
            val |= (chunk[:, bit].astype(np.uint32) << bit)
        packed[:, k] = val

    valid_bits_last = G % 32
    if valid_bits_last == 0:
        valid_bits_last = 32

    return packed, G, n_ints, valid_bits_last


# ---------------------------------------------------------------------
# CUDA kernels
# ---------------------------------------------------------------------
_binary_mi_kernel_src = r'''
extern "C" {

__device__ inline float plogp(int c, float ma, float mb, float N){
    if(c == 0) return 0.0f;
    float p  = c / N;
    float pa = ma / N;
    float pb = mb / N;
    return p * log2f(p / (pa * pb));
}

__global__ void binary_mi_kernel(
    const unsigned int* __restrict__ data,
    float* __restrict__ out,
    int n_cells,
    int n_ints,
    int total_genes,
    int valid_bits_last
){
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n_cells || j >= n_cells) return;

    const unsigned int* A = data + (size_t)i*n_ints;
    const unsigned int* B = data + (size_t)j*n_ints;

    unsigned int mask = 0xFFFFFFFFu;
    if(valid_bits_last < 32)
        mask = (1u << valid_bits_last) - 1u;

    int c11 = 0, c10 = 0, c01 = 0;

    for(int k=0; k<n_ints; ++k){
        unsigned int a = A[k];
        unsigned int b = B[k];
        if(k == n_ints-1 && valid_bits_last < 32){
            a &= mask;
            b &= mask;
        }
        c11 += __popc(a & b);
        c10 += __popc(a & (~b));
        c01 += __popc((~a) & b);
    }

    int c00 = total_genes - (c11 + c10 + c01);
    float Nf = (float)total_genes;

    float a_on  = (float)(c11 + c10);
    float a_off = Nf - a_on;
    float b_on  = (float)(c11 + c01);
    float b_off = Nf - b_on;

    float mi = 0.0f;
    mi += plogp(c11, a_on,  b_on,  Nf);
    mi += plogp(c10, a_on,  b_off, Nf);
    mi += plogp(c01, a_off, b_on,  Nf);
    mi += plogp(c00, a_off, b_off, Nf);

    out[(size_t)i*n_cells + j] = mi;
}

} // extern "C"
'''
_binary_mi_kernel = cp.RawKernel(_binary_mi_kernel_src, "binary_mi_kernel")


_binary_mi_cross_kernel_src = r'''
extern "C" {

__device__ inline float plogp(int c, float ma, float mb, float N){
    if(c == 0) return 0.0f;
    float p  = c / N;
    float pa = ma / N;
    float pb = mb / N;
    return p * log2f(p / (pa * pb));
}

__global__ void binary_mi_cross_kernel(
    const unsigned int* __restrict__ data_rows,
    const unsigned int* __restrict__ data_cols,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int n_ints,
    int total_genes,
    int valid_bits_last
){
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows || j >= n_cols) return;

    const unsigned int* A = data_rows + (size_t)i * n_ints;
    const unsigned int* B = data_cols + (size_t)j * n_ints;

    unsigned int mask = 0xFFFFFFFFu;
    if (valid_bits_last < 32)
        mask = (1u << valid_bits_last) - 1u;

    int c11 = 0, c10 = 0, c01 = 0;

    for (int k = 0; k < n_ints; ++k) {
        unsigned int a = A[k];
        unsigned int b = B[k];
        if (k == n_ints-1 && valid_bits_last < 32) {
            a &= mask;
            b &= mask;
        }
        c11 += __popc(a & b);
        c10 += __popc(a & (~b));
        c01 += __popc((~a) & b);
    }

    int c00 = total_genes - (c11 + c10 + c01);
    float Nf = (float)total_genes;

    float a_on  = (float)(c11 + c10);
    float a_off = Nf - a_on;
    float b_on  = (float)(c11 + c01);
    float b_off = Nf - b_on;

    float mi = 0.0f;
    mi += plogp(c11, a_on,  b_on,  Nf);
    mi += plogp(c10, a_on,  b_off, Nf);
    mi += plogp(c01, a_off, b_on,  Nf);
    mi += plogp(c00, a_off, b_off, Nf);

    out[(size_t)i * n_cols + j] = mi;
}

} // extern "C"
'''
_binary_mi_cross_kernel = cp.RawKernel(_binary_mi_cross_kernel_src, "binary_mi_cross_kernel")


# ---------------------------------------------------------------------
# GPU Binary MI wrapper (single-shot)
# ---------------------------------------------------------------------
def compute_binary_mi_gpu(
    binary_matrix: np.ndarray,
    block_x: int = 16,
    block_y: int = 16,
) -> np.ndarray:
    """
    Compute full N×N Binary Mutual Information matrix on GPU.
    """
    packed, total_genes, n_ints, valid_bits_last = pack_binary_matrix(binary_matrix)
    n_cells = packed.shape[0]

    print(
        f"[binary_mi_cuda] GPU MI: n_cells={n_cells}, total_genes={total_genes}, "
        f"n_ints={n_ints}, valid_bits_last={valid_bits_last}"
    )

    packed_gpu = cp.asarray(packed, dtype=cp.uint32)
    mi_gpu = cp.zeros((n_cells, n_cells), dtype=cp.float32)

    block = (block_x, block_y, 1)
    grid = (
        (n_cells + block_x - 1) // block_x,
        (n_cells + block_y - 1) // block_y,
        1,
    )

    start = cp.cuda.Event()
    end = cp.cuda.Event()
    start.record()

    _binary_mi_kernel(
        grid,
        block,
        (
            packed_gpu,
            mi_gpu,
            cp.int32(n_cells),
            cp.int32(n_ints),
            cp.int32(total_genes),
            cp.int32(valid_bits_last),
        ),
    )

    end.record()
    end.synchronize()
    elapsed = cp.cuda.get_elapsed_time(start, end) / 1000.0
    print(f"[binary_mi_cuda] MI kernel time: {elapsed:.4f} s")

    mi_gpu = cp.nan_to_num(mi_gpu, nan=0.0, posinf=0.0, neginf=0.0)
    mi = mi_gpu.get()
    np.fill_diagonal(mi, 0.0)
    return mi


# ---------------------------------------------------------------------
# Blockwise full MI (N x N), stored on CPU
# ---------------------------------------------------------------------
def compute_mi_full_blockwise(
    binary_matrix: np.ndarray,
    tile: int = 2048,
    block_x: int = 16,
    block_y: int = 16,
) -> np.ndarray:
    """
    Compute the full N x N Binary MI matrix in row/column tiles.

    - GPU only ever sees (tile x tile) pieces.
    - The final MI is stored on CPU as float32.
    - Diagonal is set to 0.
    """
    packed, total_genes, n_ints, valid_bits_last = pack_binary_matrix(binary_matrix)
    N = packed.shape[0]

    print(
        f"[binary_mi_cuda] compute_mi_full_blockwise: N={N}, G={total_genes}, "
        f"n_ints={n_ints}, valid_bits_last={valid_bits_last}, tile={tile}"
    )

    packed_gpu = cp.asarray(packed, dtype=cp.uint32)
    mi_full = np.zeros((N, N), dtype=np.float32)

    mem_pool = cp.get_default_memory_pool()

    for rs in range(0, N, tile):
        re = min(rs + tile, N)
        rows_gpu = packed_gpu[rs:re, :]
        nr = re - rs

        for cs in range(0, N, tile):
            ce = min(cs + tile, N)
            cols_gpu = packed_gpu[cs:ce, :]
            nc = ce - cs

            mi_tile_gpu = cp.zeros((nr, nc), dtype=cp.float32)

            block = (block_x, block_y, 1)
            grid = (
                (nc + block_x - 1) // block_x,
                (nr + block_y - 1) // block_y,
                1,
            )

            _binary_mi_cross_kernel(
                grid,
                block,
                (
                    rows_gpu,
                    cols_gpu,
                    mi_tile_gpu,
                    cp.int32(nr),
                    cp.int32(nc),
                    cp.int32(n_ints),
                    cp.int32(total_genes),
                    cp.int32(valid_bits_last),
                ),
            )

            mi_tile_gpu = cp.nan_to_num(mi_tile_gpu, nan=0.0, posinf=0.0, neginf=0.0)
            cp.cuda.Stream.null.synchronize()

            mi_full[rs:re, cs:ce] = mi_tile_gpu.get()

            del mi_tile_gpu
            mem_pool.free_all_blocks()

        del rows_gpu
        mem_pool.free_all_blocks()

    np.fill_diagonal(mi_full, 0.0)
    return mi_full


# ---------------------------------------------------------------------
# Null threshold (used) and kNN helpers (not used by the analyses)
# ---------------------------------------------------------------------
def compute_bmi_null_threshold(
    binary_matrix: np.ndarray,
    n_permutations: int = 20,
    percentile: float = 95.0,
) -> float:
    """
    BMI null threshold: the `percentile` of BMI over all n x n entries (diagonal zeros included) of `n_permutations`
    copies of the binary matrix in which each gene column is shuffled independently (rng seed 0).
    """
    rng = np.random.default_rng(0)
    N, G = binary_matrix.shape
    random_vals = []

    for r in range(n_permutations):
        shuffled = binary_matrix.copy()
        for g in range(G):
            rng.shuffle(shuffled[:, g])

        mi_shuf = compute_binary_mi_gpu(shuffled)
        random_vals.append(mi_shuf.ravel())

    all_random = np.concatenate(random_vals)
    bmi_th = float(np.percentile(all_random, percentile))
    print(
        f"[binary_mi_cuda] Null BMI threshold: "
        f"percentile={percentile}, value={bmi_th:.4f}"
    )
    return bmi_th


def mi_to_knn(
    mi: np.ndarray,
    n_neighbors: int,
    normalize_weights: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert MI similarity matrix into neighbors_idx / neighbors_weight arrays.
    """
    if mi.ndim != 2 or mi.shape[0] != mi.shape[1]:
        raise ValueError("mi must be a square (N, N) matrix.")

    N = mi.shape[0]
    neighbors_idx = np.zeros((N, n_neighbors), dtype=np.int64)
    neighbors_weight = np.zeros((N, n_neighbors), dtype=np.float32)

    for i in range(N):
        row = mi[i].copy()
        row[i] = -np.inf

        idx = np.argpartition(-row, n_neighbors)[:n_neighbors]
        idx = idx[np.argsort(-row[idx])]

        neighbors_idx[i] = idx
        w = row[idx]

        if normalize_weights:
            max_w = np.max(w)
            if max_w > 0:
                w = w / max_w
            else:
                w = np.zeros_like(w)

        neighbors_weight[i] = w.astype(np.float32)

    return neighbors_idx, neighbors_weight


def mi_to_knn_graph(
    mi: np.ndarray,
    n_neighbors: int,
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """
    Convert MI similarity matrix into Scanpy-style kNN graph.
    """
    if mi.ndim != 2 or mi.shape[0] != mi.shape[1]:
        raise ValueError("mi must be a square (N, N) matrix.")

    N = mi.shape[0]
    max_mi = mi.max()
    if max_mi <= 0:
        dist = np.ones_like(mi, dtype=np.float32) - mi.astype(np.float32)
    else:
        dist = 1.0 - (mi.astype(np.float32) / float(max_mi))

    np.fill_diagonal(dist, 0.0)

    indptr = [0]
    indices = []
    data = []

    for i in range(N):
        row = dist[i]
        idx = np.argpartition(row, n_neighbors + 1)[: n_neighbors + 1]
        idx = idx[idx != i]
        if idx.size > n_neighbors:
            idx = idx[:n_neighbors]

        indices.extend(idx.tolist())
        data.extend(row[idx].tolist())
        indptr.append(len(indices))

    distances_csr = sparse.csr_matrix(
        (data, indices, indptr),
        shape=(N, N),
    )
    distances_csr = distances_csr.minimum(distances_csr.T)

    conn_data = np.exp(-distances_csr.data)
    connectivities_csr = sparse.csr_matrix(
        (conn_data, distances_csr.indices, distances_csr.indptr),
        shape=distances_csr.shape,
    )

    return distances_csr, connectivities_csr


if __name__ == "__main__":
    print("[binary_mi_cuda] Running simple self-test on random binary data...")
    N_demo = 64
    G_demo = 500
    rng = np.random.default_rng(0)
    binary_demo = (rng.random((N_demo, G_demo)) > 0.8).astype(np.uint8)

    mi_demo = compute_binary_mi_gpu(binary_demo, block_x=16, block_y=16)
    print("[binary_mi_cuda] MI demo shape (single-shot):", mi_demo.shape)

    mi_demo_block = compute_mi_full_blockwise(binary_demo, tile=32)
    print("[binary_mi_cuda] MI demo shape (blockwise):", mi_demo_block.shape)

    neighbors_idx_demo, neighbors_weight_demo = mi_to_knn(mi_demo, n_neighbors=5)
    print("[binary_mi_cuda] neighbors_idx_demo shape:", neighbors_idx_demo.shape)
    print("[binary_mi_cuda] neighbors_weight_demo shape:", neighbors_weight_demo.shape)
    print("[binary_mi_cuda] Self-test done.")
