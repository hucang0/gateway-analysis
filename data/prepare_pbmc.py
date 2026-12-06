#!/usr/bin/env python
"""Build the PBMC input of demo 01 from the public files.

    python data/download.py pbmc
    python data/prepare_pbmc.py [--data-dir data]

Reads ``<data-dir>/raw/pbmc/`` (10x Genomics PBMC 8k and PBMC 4k filtered matrices, and the scVI
annotation files ``gene_info_pbmc.csv`` and ``pbmc_metadata.pickle``; checksums in
``data/sources.json``) and writes ``<data-dir>/prepared/pbmc.h5ad``:

* 11,990 cells x 3,346 genes (the genes with differential-expression annotation), the same cells,
  genes and labels as ``scvi.data.pbmc_dataset()``: PBMC 8k then PBMC 4k, each filtered to cells and
  genes with at least one count, genes intersected, cells taken in the order of the annotation table
  (cells whose barcode ends in "11" have no counts and are dropped);
* ``layers['counts']`` (and ``X``): integer UMI counts (CSR);
* ``obs['cell_type']``: the published annotation (B cells, CD14+ Monocytes, CD4 T cells, CD8 T cells,
  Dendritic Cells, FCGR3A+ Monocytes, Megakaryocytes, NK cells, Other); ``obs['batch']``: 0 = 8k, 1 = 4k;
* ``var_names``: gene symbols made unique; ``var['gene_ids']``: Ensembl ids.

The annotation pickle is read with pandas only after its SHA-256 has been verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
FILES = ("pbmc8k_filtered_gene_bc_matrices.tar.gz", "pbmc4k_filtered_gene_bc_matrices.tar.gz", "gene_info_pbmc.csv",
         "pbmc_metadata.pickle")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_files(raw: Path) -> None:
    """Exit unless every input file exists and matches its SHA-256 in sources.json (before the pickle is read)."""
    reg = {e["name"]: e for e in json.loads((HERE / "sources.json").read_text())["datasets"]["pbmc"]["files"]}
    for name in FILES:
        p = raw / name
        if not p.exists():
            sys.exit(f"missing {p}; run: python data/download.py pbmc")
        if sha256(p) != reg[name]["sha256"]:
            sys.exit(f"SHA-256 mismatch for {p}")


def read_10x(tar_path: Path, workdir: Path):
    """Filtered 10x matrix from the tarball -> AnnData (var_names = Ensembl ids), cells and genes with >= 1 count."""
    import scanpy as sc

    dest = workdir / tar_path.name.split("_")[0]
    dest.mkdir()
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(dest, filter="data")
    mtx = next(dest.rglob("matrix.mtx*"))
    a = sc.read_10x_mtx(str(mtx.parent), var_names="gene_ids")
    a.var_names_make_unique()
    sc.pp.filter_cells(a, min_counts=1)
    sc.pp.filter_genes(a, min_counts=1)
    return a


def build(raw: Path):
    """Rebuild the scVI PBMC dataset: both 10x matrices on their shared genes, cells in the order of the
    annotation table, genes restricted to those of ``gene_info_pbmc.csv``, labels from the annotation."""
    import anndata as ad

    meta = pd.read_pickle(raw / "pbmc_metadata.pickle")
    de = pd.read_csv(raw / "gene_info_pbmc.csv")
    with tempfile.TemporaryDirectory(prefix="pbmc_") as td:
        a8 = read_10x(raw / FILES[0], Path(td))
        a4 = read_10x(raw / FILES[1], Path(td))
    symbols = dict(zip(a8.var_names, a8.var["gene_symbols"].astype(str)))
    symbols.update({k: v for k, v in zip(a4.var_names, a4.var["gene_symbols"].astype(str)) if k not in symbols})
    common = [g for g in a8.var_names if g in set(a4.var_names)]
    X = sparse.vstack([a8[:, common].X, a4[:, common].X], format="csr")
    barcodes = np.concatenate([np.asarray(a8.obs_names), np.asarray(a4.obs_names)])
    batch = np.concatenate([np.zeros(a8.n_obs, int), np.ones(a4.n_obs, int)])
    pos = dict(zip(barcodes, np.arange(barcodes.size)))  # a barcode present in both libraries maps to the later one
    meta_bc = meta["barcodes"].index.values.ravel().astype(str)
    rows = np.array([pos[b] for b in meta_bc if b in pos], dtype=np.int64)
    # annotation rows of cells without counts (barcode suffix "11") have no matrix row; drop their labels
    keep_meta = np.array([not b.endswith("11") for b in meta_bc])
    gpos = {g: j for j, g in enumerate(common)}
    genes = [g for g in de["ENSG"].astype(str) if g in gpos]
    X = X[rows][:, [gpos[g] for g in genes]].tocsr()
    X.data = np.rint(X.data)
    labels_int = np.asarray(meta["clusters"])[keep_meta]
    cell_types = list(meta["list_clusters"])
    if labels_int.size != X.shape[0]:
        sys.exit(f"annotation ({labels_int.size}) and cells ({X.shape[0]}) differ")
    obs = pd.DataFrame({"cell_type": pd.Categorical([str(cell_types[i]) for i in labels_int]), "batch": batch[rows]},
                       index=pd.Index(barcodes[rows]))
    var = pd.DataFrame({"gene_ids": genes}, index=pd.Index([symbols[g] for g in genes]))
    out = ad.AnnData(X=X.astype(np.int32), obs=obs, var=var)
    out.var_names_make_unique()
    out.obs_names_make_unique()
    out.layers["counts"] = out.X.copy()
    return out


def main() -> int:
    """Command line: verify the inputs, build and write ``prepared/pbmc.h5ad``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE))
    a = ap.parse_args()
    raw = Path(a.data_dir) / "raw" / "pbmc"
    check_files(raw)
    adata = build(raw)
    out = Path(a.data_dir) / "prepared" / "pbmc.h5ad"
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out, compression="gzip")
    print(f"wrote {out}: {adata.n_obs} cells x {adata.n_vars} genes")
    print(adata.obs["cell_type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
