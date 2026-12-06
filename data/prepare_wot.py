#!/usr/bin/env python
"""Build the WOT reprogramming inputs of ``demos/02_wot_reprogramming.py`` from the WOT tutorial bundle.

    python data/download.py wot                       # tutorial bundle -> <data-dir>/raw/wot/
    python data/prepare_wot.py --data-dir data        # -> <data-dir>/prepared/wot_{serum,2i}.h5ad

For each condition (serum: 165,892 cells; 2i/LIF: 168,631 cells) the output keeps the cells with a
sampling day that belong to the condition's cell list or to the shared early days (cells without a day,
the iPSC spike-in anchors, are excluded), in the order of the tutorial matrix, and holds

* ``layers['counts']``: raw UMI counts recovered from the tutorial's log-normalised matrix
  (log1p of counts per 10,000): for each cell the values are back-transformed (expm1), divided by the
  cell's smallest nonzero value and rounded; the largest deviation from an integer is stored per cell
  (``obs['umi_maxdev']``; below 0.01 for every cell);
* ``obs``: ``day``, ``condition`` (serum / 2i / both), ``library`` (day, medium and channel, parsed from
  the cell id), ``wot_fine`` (fine cell sets of Schiebinger et al., multiple memberships joined with
  ';'), ``wot_major``, ``wot_major_simple`` (first major set), ``L`` (total UMIs over all genes),
  ``S_full``, ``G2M_full``, ``phase_full`` (scanpy ``score_genes_cell_cycle`` on the tutorial
  log1p(counts per 10,000) of the condition's cells; mouse Tirosh genes named as in the release);
* ``var['wot_hvg']``: the 1,479 highly variable genes distributed with the tutorial.

Runtime: about 20-30 min and up to ~15 GB of memory per condition (one condition at a time).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

CONDITIONS = ("serum", "2i")


def log(msg: str) -> None:
    print(f"[prepare_wot {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _names(ds) -> np.ndarray:
    """Index column of an old-style (structured-array) or current h5ad obs/var group."""
    if isinstance(ds, h5py.Group):
        key = ds.attrs.get("_index", "_index")
        arr = ds[key][:]
    else:
        arr = ds["index"][:]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr])


def load_gmt(path: Path) -> dict:
    """Cell id -> names of the cell sets of a GMT file that contain it (in file order)."""
    cell_to_sets = defaultdict(list)
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            for cid in parts[2:]:
                if cid:
                    cell_to_sets[cid].append(parts[0])
    return cell_to_sets


def read_rows(f, rows: np.ndarray, chunk: int = 10000):
    """Yield (row block, CSR of the stored log1p(CP10k) values) for sorted rows of the tutorial matrix."""
    indptr = f["X/indptr"][:].astype(np.int64)
    G = int(f["X"].attrs["h5sparse_shape"][1]) if "h5sparse_shape" in f["X"].attrs else int(f["X"].attrs["shape"][1])
    for s in range(0, rows.size, chunk):
        rr = rows[s:s + chunk]
        # rows are sorted; read the contiguous span once and pick the rows
        a, b = indptr[rr[0]], indptr[rr[-1] + 1]
        data = f["X/data"][a:b]
        ind = f["X/indices"][a:b]
        starts, ends = indptr[rr] - a, indptr[rr + 1] - a
        lens = ends - starts
        gather = np.repeat(starts, lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        ip = np.concatenate([[0], np.cumsum(lens)])
        yield rr, sparse.csr_matrix((data[gather], ind[gather], ip), shape=(rr.size, G))


def recover_umis(Xl: sparse.csr_matrix):
    """log1p(CP10k) -> integer UMIs: expm1, divide by the row's smallest nonzero value, round."""
    v = np.expm1(Xl.data.astype(np.float64))
    ip = Xl.indptr
    nz = np.diff(ip)
    if (nz == 0).any():
        raise ValueError("cells without counts")
    mn = np.minimum.reduceat(v, ip[:-1])
    k = v / np.repeat(mn, nz)
    r = np.rint(k)
    dev = np.maximum.reduceat(np.abs(k - r), ip[:-1])
    U = sparse.csr_matrix((r.astype(np.int32), Xl.indices.copy(), ip.copy()), shape=Xl.shape)
    return U, np.add.reduceat(r, ip[:-1]), dev


def main() -> int:
    """Build ``prepared/wot_<cond>.h5ad`` for each condition (skipped if present, unless ``--force``)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from gateway import limit_threads

    limit_threads(a.threads)
    import anndata as ad
    import scanpy as sc

    from gateway.config import cellcycle_genes

    raw = Path(a.data_dir) / "raw" / "wot"
    out_dir = Path(a.data_dir) / "prepared"
    out_dir.mkdir(parents=True, exist_ok=True)
    need = ["ExprMatrix.h5ad", "ExprMatrix.var.genes.h5ad", "cell_days.txt", "cell_sets.gmt", "major_cell_sets.gmt",
            "serum_cell_ids.txt", "2i_cell_ids.txt"]
    missing = [n for n in need if not (raw / n).exists()]
    if missing:
        log(f"missing in {raw}: {missing}; run python data/download.py wot first")
        return 1

    # tutorial HVGs, sampling days, condition cell lists and cell sets
    with h5py.File(raw / "ExprMatrix.var.genes.h5ad", "r") as f:
        hvg = set(_names(f["var"]))
    days = pd.read_csv(raw / "cell_days.txt", sep=r"\s+", header=None, names=["cell", "day"], dtype=str)
    day_map = dict(zip(days["cell"], pd.to_numeric(days["day"], errors="coerce")))
    ids = {c: {x.strip() for x in (raw / f"{c}_cell_ids.txt").read_text().splitlines() if x.strip()} for c in CONDITIONS}
    fine = load_gmt(raw / "cell_sets.gmt")
    major = load_gmt(raw / "major_cell_sets.gmt")

    with h5py.File(raw / "ExprMatrix.h5ad", "r") as f:
        names = _names(f["obs"])
        genes = _names(f["var"])
        log(f"tutorial matrix: {names.size} cells x {genes.size} genes; {len(hvg)} tutorial HVGs")
        day = np.array([day_map.get(x, np.nan) for x in names], dtype=float)
        in2i = np.array([x in ids["2i"] for x in names])
        inser = np.array([x in ids["serum"] for x in names])
        condition = np.where(in2i & inser, "both", np.where(in2i, "2i", np.where(inser, "serum", "none")))
        for cond in a.conditions:
            path = out_dir / f"wot_{cond}.h5ad"
            if path.exists() and not a.force:
                log(f"{path.name} exists (use --force to rebuild)")
                continue
            t0 = time.time()
            # cells with a sampling day in this condition or in the shared early days ("both")
            rows = np.flatnonzero(np.isfinite(day) & np.isin(condition, [cond, "both"]))
            log(f"{cond}: {rows.size} cells")
            # raw UMIs recovered block by block from the stored log1p(CP10k) values
            U_blocks, Xl_blocks, L, dev = [], [], [], []
            for rr, Xl in read_rows(f, rows):
                U, l, d = recover_umis(Xl)
                U_blocks.append(U)
                Xl_blocks.append(Xl)
                L.append(l)
                dev.append(d)
            U = sparse.vstack(U_blocks, format="csr")
            del U_blocks
            L, dev = np.concatenate(L), np.concatenate(dev)
            log(f"{cond}: UMIs recovered; median total {np.median(L):.0f}; max deviation from an integer {dev.max():.2e}")
            if dev.max() >= 0.01:
                raise ValueError("UMI recovery is not integer to within 0.01")
            # full-depth S / G2M / phase on the tutorial log1p(CP10k) values
            Xl = sparse.vstack(Xl_blocks, format="csr")
            del Xl_blocks
            A = ad.AnnData(X=Xl, obs=pd.DataFrame(index=names[rows]), var=pd.DataFrame(index=genes))
            s_genes, g_genes = cellcycle_genes(genes, column="mouse_wot_release")
            sc.settings.verbosity = 0
            sc.tl.score_genes_cell_cycle(A, s_genes=s_genes, g2m_genes=g_genes)
            S, G2M, phase = A.obs["S_score"].to_numpy(), A.obs["G2M_score"].to_numpy(), A.obs["phase"].astype(str).to_numpy()
            del A, Xl
            bc = names[rows]
            obs = pd.DataFrame({
                "day": day[rows], "condition": condition[rows],
                "library": [x.rsplit("_", 1)[0] for x in bc],
                "wot_fine": [";".join(fine.get(x, [])) for x in bc],
                "wot_major": [";".join(major.get(x, [])) for x in bc],
                "wot_major_simple": [major[x][0] if major.get(x) else "" for x in bc],
                "L": L, "umi_maxdev": dev, "S_full": S, "G2M_full": G2M, "phase_full": phase,
            }, index=pd.Index(bc, name="cell"))
            var = pd.DataFrame({"wot_hvg": np.isin(genes, list(hvg))}, index=pd.Index(genes, name="gene"))
            adata = ad.AnnData(obs=obs, var=var, layers={"counts": U})
            adata.uns["counts_note"] = "raw UMIs recovered from the WOT tutorial log1p(CP10k) matrix"
            adata.write_h5ad(path)
            del adata, U
            log(f"{cond}: wrote {path} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
