#!/usr/bin/env python
"""WOT held-out analyses, step 1: raw UMIs of all cells of the WOT tutorial expression matrix and per-condition cell
tables (run order in wotlib.py).

    python prep.py

Raw UMI recovery as in Methods, "Data provenance and transport maps": the tutorial matrix holds log1p(CP10k), so per
cell v = expm1(x) is proportional to the UMI counts and k = v / (smallest nonzero v) recovers them if the cell has a
gene with exactly one UMI; every cell must round to integers within 0.01 and its total must equal the library size of
the cell-cycle table (wot_cellcycle).

Inputs: archive ExprMatrix.h5ad and the serum and 2i embeddings; wot_cellcycle/out/cells_<cond>.csv.gz.
Outputs (work_dir/heldout/wot/scratch/): umi_all/ (uint16 CSR store), umi_all_L.npy (library sizes), genes.npy,
rowmap_<cond>.npy (embedding row -> store row), cells_<cond>.parquet (barcode, day, condition, wot_fine label,
library, L, full-depth S/G2M).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wotlib as W  # noqa: E402


import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data  # noqa: E402

TAG = "prep"


def dec(a):
    """h5py strings (bytes or str) as a str array."""
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])


def main():
    """Recover the UMI store once (skipped if present), then write the row maps and cell tables of serum and 2i."""
    W.SCR.mkdir(parents=True, exist_ok=True)
    with h5py.File(W.RAW, "r") as f:
        names = dec(f["obs"]["index"][:])
        genes = dec(f["var"]["index"][:])
        indptr = f["X/indptr"][:].astype(np.int64)
        nnz = int(indptr[-1])
        n = names.size
        W.log(TAG, f"ExprMatrix {n} x {genes.size}, nnz {nnz}")
        np.save(W.SCR / "genes.npy", genes)
        out = W.SCR / "umi_all"
        if not (out / "indptr.npy").exists():
            dd, ii = W.CSRStore.create(out, (n, genes.size), nnz)
            L = np.zeros(n)
            dev = np.zeros(n)
            chunk = 10000
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                s, e = indptr[a], indptr[b]
                v = np.expm1(f["X/data"][s:e].astype(np.float64))
                ind = f["X/indices"][s:e]
                ip = indptr[a:b + 1] - s
                nz = np.diff(ip)
                assert (nz > 0).all()
                # per-cell scale: the smallest nonzero value corresponds to one UMI
                mn = np.minimum.reduceat(v, ip[:-1])
                k = v / np.repeat(mn, nz)
                r = np.rint(k)
                dev[a:b] = np.maximum.reduceat(np.abs(k - r), ip[:-1])
                L[a:b] = np.add.reduceat(r, ip[:-1])
                assert r.max() < 65535
                dd[s:e] = r.astype(np.uint16)
                ii[s:e] = ind.astype(np.uint16)
                if (a // chunk) % 5 == 0:
                    W.log(TAG, f"rows {b}/{n}")
            dd.flush(); ii.flush()
            np.save(out / "indptr.npy", indptr)
            np.save(W.SCR / "umi_all_L.npy", L)
            np.save(W.SCR / "umi_all_dev.npy", dev)
            np.save(W.SCR / "umi_all_names.npy", names)
    L = np.load(W.SCR / "umi_all_L.npy")
    dev = np.load(W.SCR / "umi_all_dev.npy")
    pos = pd.Index(names)
    for cond in ("serum", "2i"):
        p = str(W.EMB[cond])
        bc = data.read_obs_names(p)
        rows = pos.get_indexer(bc)
        assert (rows >= 0).all()
        assert list(data.read_var_names(p)) == list(genes)
        np.save(W.SCR / f"rowmap_{cond}.npy", rows.astype(np.int64))
        lib = np.array([b.rsplit("_", 1)[0] for b in bc])  # barcode = <library>_<cell barcode>
        cc = pd.read_csv(W.CC_CELLS[cond], usecols=["barcode", "L", "S", "G2M", "phase"])
        assert np.array_equal(cc["barcode"].to_numpy(), bc)
        tab = pd.DataFrame({
            "barcode": bc,
            "day": data.read_obs_column(p, "day").astype(float),
            "condition": data.read_obs_column(p, "condition"),
            "wot_fine": data.read_obs_column(p, "wot_fine"),
            "library": lib,
            "L": L[rows], "umi_maxdev": dev[rows],
            "S_full": cc["S"].to_numpy(), "G2M_full": cc["G2M"].to_numpy(),
        })
        assert np.allclose(tab["L"].to_numpy(), cc["L"].to_numpy())
        assert (tab["umi_maxdev"] < 0.01).all()
        tab.to_parquet(W.SCR / f"cells_{cond}.parquet")
        W.log(TAG, f"{cond}: {len(tab)} cells; L median {np.median(tab.L):.0f}; max dev {tab.umi_maxdev.max():.2e}; "
                   f"L equals the cell-cycle table: yes")
    # spot check: CP10k rounding of recovered UMIs vs the embedding counts layer
    st = W.umi_full("serum")
    rr = np.arange(0, 165892, 8291)[:20]  # 20 cells spread over the serum cells
    U = st.rows(rr, dtype=np.float64)
    C = data.read_counts_rows(str(W.EMB["serum"]), rr)
    Lr = np.asarray(U.sum(1)).ravel()
    approx = U.multiply(1e4 / Lr[:, None]).tocsr()
    approx.data = np.rint(approx.data)
    diff = abs(approx - C).max()
    W.log(TAG, f"spot check: max |rint(CP10k(UMI)) - counts layer| over 20 serum cells = {diff}")


if __name__ == "__main__":
    main()
