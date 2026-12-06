"""Memory-conscious readers for the atlas h5ad files (trained embeddings with counts; h5py, no full AnnData load).

* :func:`read_obs_column`, :func:`read_obsm`, :func:`read_var_names`: small arrays.
* :func:`read_counts_rows`: rows of a CSR layer (default ``layers/counts``) for selected cells,
  optionally restricted to selected genes. Reads ``indptr`` and then the needed slices; for
  many scattered rows it reads the data/indices arrays in contiguous blocks.
* :func:`library_sizes_from_h5`: total counts per cell without materialising the matrix.
"""

from __future__ import annotations

import h5py
import numpy as np
from scipy import sparse


def _decode(a):
    if a.dtype.kind in ("S", "O"):
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)
    return a


def read_obs_column(path: str, key: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        g = f["obs"][key]
        if isinstance(g, h5py.Group):  # categorical
            cats = _decode(g["categories"][:])
            codes = g["codes"][:]
            out = np.empty(codes.size, dtype=object)
            out[codes >= 0] = cats[codes[codes >= 0]]
            out[codes < 0] = ""
            return out.astype(str)
        return _decode(g[:])


def read_obs_names(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        idx = f["obs"].attrs.get("_index", "_index")
        return _decode(f["obs"][idx][:]).astype(str)


def read_var_names(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        idx = f["var"].attrs.get("_index", "_index")
        return _decode(f["var"][idx][:]).astype(str)


def read_obsm(path: str, key: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.asarray(f["obsm"][key][:])


def library_sizes_from_h5(path: str, layer: str = "counts", chunk: int = 50_000_000) -> np.ndarray:
    """Total counts per cell, streaming the data array in chunks."""
    with h5py.File(path, "r") as f:
        g = f["layers"][layer] if layer != "X" else f["X"]
        indptr = g["indptr"][:].astype(np.int64)
        data = g["data"]
        nnz = int(indptr[-1])
        cum_at = np.zeros(indptr.size)
        running = 0.0
        for s in range(0, nnz, chunk):
            e = min(nnz, s + chunk)
            c = np.cumsum(data[s:e], dtype=np.float64) + running
            sel = (indptr > s) & (indptr <= e)
            cum_at[sel] = c[indptr[sel] - s - 1]
            running = c[-1]
        return np.diff(cum_at)


def read_counts_rows(path: str, rows: np.ndarray, layer: str = "counts", genes: np.ndarray | None = None, block: int = 20_000_000, max_gap: int = 2_000_000) -> sparse.csr_matrix:
    """CSR rows ``rows`` (in the given order) of a CSR layer; ``genes`` optional column indices."""
    rows = np.asarray(rows, dtype=np.int64)
    with h5py.File(path, "r") as f:
        g = f["layers"][layer] if layer != "X" else f["X"]
        shape = tuple(g.attrs["shape"])
        indptr = g["indptr"][:]
        order = np.argsort(rows)
        srt = rows[order]
        starts, ends = indptr[srt], indptr[srt + 1]
        nnz = ends - starts
        data_out = np.empty(int(nnz.sum()), dtype=g["data"].dtype)
        ind_out = np.empty(int(nnz.sum()), dtype=g["indices"].dtype)
        pos = 0
        i = 0
        while i < srt.size:
            # group consecutive rows into one contiguous read (bounded by ``block`` entries)
            j = i
            while (
                j + 1 < srt.size
                and starts[j + 1] >= ends[j]
                and starts[j + 1] - ends[j] <= max_gap
                and ends[j + 1] - starts[i] <= block
            ):
                j += 1
            s, e = starts[i], ends[j]
            dat = g["data"][s:e]
            ind = g["indices"][s:e]
            for r in range(i, j + 1):
                a, b = starts[r] - s, ends[r] - s
                n = b - a
                data_out[pos : pos + n] = dat[a:b]
                ind_out[pos : pos + n] = ind[a:b]
                pos += n
            i = j + 1
        ip = np.concatenate([[0], np.cumsum(nnz)])
        M = sparse.csr_matrix((data_out, ind_out, ip), shape=(srt.size, shape[1]))
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    M = M[inv]
    if genes is not None:
        M = M[:, np.asarray(genes)]
    return M.tocsr()
