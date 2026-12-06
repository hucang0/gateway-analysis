"""Input/output helpers.

* h5py readers for h5ad files that avoid loading a full AnnData object (the WOT matrices are
  several GB): :func:`read_obs_column`, :func:`read_obsm`, :func:`read_var_names`,
  :func:`read_obs_names`, :func:`read_counts`, :func:`library_sizes`.
* :func:`sha256` and :func:`write_json` (NumPy-aware) for run records.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse


def _decode(a):
    """Byte strings from h5py decoded to str (other dtypes unchanged)."""
    if a.dtype.kind in ("S", "O"):
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)
    return a


def read_obs_column(path, key: str) -> np.ndarray:
    """One obs column as strings (categoricals decoded; missing codes -> "")."""
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        g = obs[key]
        if isinstance(g, h5py.Group):  # categorical (anndata >= 0.8: codes + categories)
            return _decode_codes(g["codes"][:], _decode(g["categories"][:]))
        legacy = obs.get("__categories")
        if legacy is not None and key in legacy:  # categorical (anndata < 0.8: codes + obs/__categories)
            return _decode_codes(g[:], _decode(legacy[key][:]))
        return _decode(g[:])


def _decode_codes(codes, cats) -> np.ndarray:
    codes = np.asarray(codes).astype(np.int64)
    out = np.empty(codes.size, dtype=object)
    out[codes >= 0] = np.asarray(cats)[codes[codes >= 0]]
    out[codes < 0] = ""
    return out.astype(str)


def obs_keys(path) -> list[str]:
    with h5py.File(path, "r") as f:
        return list(f["obs"].keys())


def read_obs_names(path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        idx = f["obs"].attrs.get("_index", "_index")
        return _decode(f["obs"][idx][:]).astype(str)


def read_var_names(path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        idx = f["var"].attrs.get("_index", "_index")
        return _decode(f["var"][idx][:]).astype(str)


def read_obsm(path, key: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.asarray(f["obsm"][key][:])


def has_obsm(path, key: str) -> bool:
    with h5py.File(path, "r") as f:
        return "obsm" in f and key in f["obsm"]


def _matrix_group(f, layer: str):
    return f["X"] if layer == "X" else f["layers"][layer]


def library_sizes(path, layer: str = "counts", chunk: int = 50_000_000) -> np.ndarray:
    """Total counts per cell of a CSR layer, streaming the data array in chunks."""
    with h5py.File(path, "r") as f:
        g = _matrix_group(f, layer)
        indptr = g["indptr"][:].astype(np.int64)
        data = g["data"]
        nnz = int(indptr[-1])
        # running cumulative sum of the data array, read at each row end; differences give row totals
        cum_at = np.zeros(indptr.size)
        running = 0.0
        for s in range(0, nnz, chunk):
            e = min(nnz, s + chunk)
            c = np.cumsum(data[s:e], dtype=np.float64) + running
            sel = (indptr > s) & (indptr <= e)
            cum_at[sel] = c[indptr[sel] - s - 1]
            running = c[-1]
        return np.diff(cum_at)


def read_counts(path, rows=None, layer: str = "counts", genes=None, block: int = 20_000_000, max_gap: int = 2_000_000,
                round_counts: bool = True) -> sparse.csr_matrix:
    """CSR rows ``rows`` (in the given order; all rows if None) of a CSR layer of an h5ad file.

    ``genes``: optional column indices. Consecutive rows are read in contiguous blocks. Non-integer
    values are rounded when ``round_counts`` (count layers stored as floats).
    """
    with h5py.File(path, "r") as f:
        g = _matrix_group(f, layer)
        enc = g.attrs.get("encoding-type", "csr_matrix")
        if isinstance(enc, bytes):
            enc = enc.decode()
        if enc != "csr_matrix":
            raise ValueError(f"{path}: {layer} is stored as {enc}; expected csr_matrix")
        shape = tuple(int(x) for x in g.attrs["shape"])
        indptr = g["indptr"][:].astype(np.int64)
        if rows is None:
            M = sparse.csr_matrix((g["data"][:], g["indices"][:], indptr), shape=shape)
        else:
            rows = np.asarray(rows, dtype=np.int64)
            order = np.argsort(rows, kind="stable")
            srt = rows[order]
            starts, ends = indptr[srt], indptr[srt + 1]
            nnz = ends - starts
            data_out = np.empty(int(nnz.sum()), dtype=g["data"].dtype)
            ind_out = np.empty(int(nnz.sum()), dtype=g["indices"].dtype)
            pos = 0
            i = 0
            # rows are read in increasing order; neighbouring rows are merged into one h5py read when the
            # gap between them is at most max_gap entries and the read stays within block entries
            while i < srt.size:
                j = i
                while (j + 1 < srt.size and starts[j + 1] >= ends[j] and starts[j + 1] - ends[j] <= max_gap
                       and ends[j + 1] - starts[i] <= block):
                    j += 1
                s, e = starts[i], ends[j]
                dat = g["data"][s:e]
                ind = g["indices"][s:e]
                for r in range(i, j + 1):
                    a, b = starts[r] - s, ends[r] - s
                    n = b - a
                    data_out[pos:pos + n] = dat[a:b]
                    ind_out[pos:pos + n] = ind[a:b]
                    pos += n
                i = j + 1
            ip = np.concatenate([[0], np.cumsum(nnz)])
            M = sparse.csr_matrix((data_out, ind_out, ip), shape=(srt.size, shape[1]))
            inv = np.empty_like(order)
            inv[order] = np.arange(order.size)
            M = M[inv]  # back to the requested row order
    if genes is not None:
        M = M[:, np.asarray(genes)]
    M = sparse.csr_matrix(M, dtype=np.float32)
    if round_counts and M.nnz:
        sample = M.data[: min(M.nnz, 2_000_000)]
        if not np.allclose(sample, np.round(sample)):
            M.data = np.round(M.data)
    M.sort_indices()
    return M


def sha256(path, chunk: int = 1 << 24) -> str:
    """SHA-256 hex digest of a file, read in 16 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.name  # file name only: run records carry no machine-specific directories
    return str(o)


def write_json(path, obj, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=indent, default=_json_default) + "\n")


def make_anndata(counts, var_names, obs=None):
    """Counts-only AnnData (``layers['counts']`` = ``X``), used for model training."""
    import anndata as ad
    import pandas as pd

    X = sparse.csr_matrix(counts, dtype=np.float32)
    obs = pd.DataFrame(index=pd.Index([f"c{i}" for i in range(X.shape[0])])) if obs is None else obs.copy()
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(np.asarray(var_names).astype(str))))
    a.layers["counts"] = a.X
    return a
