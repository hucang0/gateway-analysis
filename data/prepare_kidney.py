#!/usr/bin/env python
"""Build the kidney analysis input from the GEO GSE139107 files (Kirita et al. 2020).

    python data/download.py kidney
    python data/prepare_kidney.py --data-dir data            # -> data/prepared/kidney.h5ad

Input (``<data-dir>/raw/kidney/``): the six digital expression matrices (genes x nuclei, UMI counts)
and the metadata table (Group, Replicates, celltype) of GSE139107.

Output (``<data-dir>/prepared/kidney.h5ad``), cells in the order control, 4 h, 12 h, 2 d, 14 d, 6 w
(126,578 nuclei x 27,133 genes):
* ``layers['counts']`` and ``X``: integer UMI counts (CSR);
* ``obs['cell_type']``: the published annotation (metadata column ``celltype``);
* ``obs['sample']`` (library, the barcode prefix), ``obs['animal']`` (library without the b1/b2 suffix of
  animals sequenced in two libraries), ``obs['Replicates']`` (published replicate code, e.g. 1_1, 2, 3),
  ``obs['replicate']`` (animal replicate number 1, 2 or 3), ``obs['Group']``, ``obs['timepoint']``
  (sham, 4h, 12h, 2d, 14d, 6w), ``obs['condition']`` (sham / IRI).

No cell or gene is filtered. ``--check FILE`` compares counts, cell order and labels with an existing
h5ad that has the same layout.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

FILES = [
    "GSE139107_MouseIRI_control.dge.txt.gz",
    "GSE139107_MouseIRI_4hours.dge.txt.gz",
    "GSE139107_MouseIRI_12hours.dge.txt.gz",
    "GSE139107_MouseIRI_2days.dge.txt.gz",
    "GSE139107_MouseIRI_14days.dge.txt.gz",
    "GSE139107_MouseIRI_6weeks.dge.txt.gz",
]
METADATA = "GSE139107_MouseIRI.metadata.txt.gz"
TIMEPOINT = {"Control": "sham", "4hours": "4h", "12hours": "12h", "2days": "2d", "14days": "14d", "6weeks": "6w"}


def read_dge(path: Path, chunk_genes: int = 2000):
    """Genes x cells tab-separated matrix -> (cells x genes CSR int32, gene names, cell ids), read in gene chunks.

    The header line holds the cell ids only (no label for the gene column)."""
    with gzip.open(path, "rt") as fh:
        cells = np.asarray(fh.readline().rstrip("\n").split("\t")).astype(str)
    genes, blocks = [], []
    reader = pd.read_csv(path, sep="\t", header=None, skiprows=1, index_col=0, chunksize=chunk_genes)
    for df in reader:
        if df.shape[1] != cells.size:
            raise ValueError(f"{path.name}: {df.shape[1]} columns for {cells.size} cell ids")
        genes.append(df.index.astype(str).to_numpy())
        blocks.append(sparse.csr_matrix(df.to_numpy(dtype=np.int32)))
    G = sparse.vstack(blocks, format="csr")  # genes x cells
    return G.T.tocsr(), np.concatenate(genes), cells


def build(raw: Path) -> "anndata.AnnData":  # noqa: F821
    """Concatenate the six matrices (same gene order required), join the published metadata by cell id
    and derive library, animal, replicate, time point and condition."""
    import anndata as ad

    meta = pd.read_csv(raw / METADATA, sep="\t", index_col=0)
    meta.index = meta.index.astype(str)
    mats, cells_all, src, gene_ref = [], [], [], None
    for f in FILES:
        X, genes, cells = read_dge(raw / f)
        if gene_ref is None:
            gene_ref = genes
        elif not np.array_equal(gene_ref, genes):
            raise ValueError(f"gene order differs in {f}")
        mats.append(X)
        cells_all.append(cells)
        src += [f] * cells.size
        print(f"[kidney] {f}: {cells.size} nuclei", flush=True)
    X = sparse.vstack(mats, format="csr").astype(np.int32)
    cells = np.concatenate(cells_all)
    obs = pd.DataFrame(index=pd.Index(cells, name="cell_id"))
    obs = obs.join(meta, how="left")
    if obs["Group"].isna().any():
        raise ValueError(f"{int(obs['Group'].isna().sum())} nuclei without metadata")
    obs["cell_type"] = obs["celltype"].astype(str)
    obs["sample"] = [c.split("_", 1)[0] for c in cells]
    obs["animal"] = obs["sample"].str.replace(r"b[12]$", "", regex=True)
    obs["Replicates"] = obs["Replicates"].astype(str)
    obs["replicate"] = obs["Replicates"].str[0]
    obs["timepoint"] = obs["Group"].astype(str).map(TIMEPOINT).fillna(obs["Group"].astype(str))
    obs["condition"] = np.where(obs["timepoint"].eq("sham"), "sham", "IRI")
    obs["source_file"] = src
    for c in ("cell_type", "celltype", "sample", "animal", "Replicates", "replicate", "Group", "timepoint", "condition", "source_file"):
        obs[c] = pd.Categorical(obs[c].astype(str))
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(gene_ref, name="gene_symbol")))
    a.layers["counts"] = a.X.copy()
    a.uns["source"] = {"accession": "GEO GSE139107", "files": FILES + [METADATA]}
    return a


def check(path_new: Path, path_ref: Path) -> bool:
    """Compare cell order, gene order, ``cell_type`` and counts (in row blocks) with a reference h5ad."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gateway import io

    ok = True
    n1, n2 = io.read_obs_names(path_new), io.read_obs_names(path_ref)
    same_order = n1.size == n2.size and np.array_equal(n1, n2)
    print(f"cells: {n1.size} vs {n2.size}; same order {same_order}")
    if not same_order:
        common = np.intersect1d(n1, n2)
        print(f"  common cells {common.size}")
        ok = False
    g1, g2 = io.read_var_names(path_new), io.read_var_names(path_ref)
    print(f"genes: {g1.size} vs {g2.size}; same order {np.array_equal(g1, g2)}")
    ok &= np.array_equal(g1, g2)
    if ok:
        l1, l2 = io.read_obs_column(path_new, "cell_type"), io.read_obs_column(path_ref, "cell_type")
        print(f"cell_type identical: {np.array_equal(l1, l2)}")
        ok &= np.array_equal(l1, l2)
        for s in range(0, n1.size, 20000):
            rows = np.arange(s, min(s + 20000, n1.size))
            d = io.read_counts(path_new, rows) - io.read_counts(path_ref, rows)
            if d.nnz and np.abs(d.data).max() > 0:
                print(f"  counts differ in rows {s}-{rows[-1]}")
                ok = False
                break
        print(f"counts identical: {ok}")
    return bool(ok)


def main() -> int:
    """Command line; exit code 1 if ``--check`` finds a difference."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out", default=None, help="output file (default <data-dir>/prepared/kidney.h5ad)")
    ap.add_argument("--check", default=None, help="compare the result with this h5ad")
    a = ap.parse_args()
    raw = Path(a.data_dir) / "raw" / "kidney"
    out = Path(a.out) if a.out else Path(a.data_dir) / "prepared" / "kidney.h5ad"
    out.parent.mkdir(parents=True, exist_ok=True)
    adata = build(raw)
    print(f"[kidney] {adata.n_obs} nuclei x {adata.n_vars} genes; writing {out}", flush=True)
    adata.write_h5ad(out)
    if a.check:
        return 0 if check(out, Path(a.check)) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
