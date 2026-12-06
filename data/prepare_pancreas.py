#!/usr/bin/env python
"""Build the pancreas inputs of demo 04 from the downloaded files.

    python data/download.py pancreas_e15 pancreas_e14
    python data/prepare_pancreas.py --data-dir data

Reads ``<data-dir>/raw/pancreas_e15/endocrinogenesis_day15.h5ad`` and
``<data-dir>/raw/pancreas_e14/pancreas_1415.h5ad`` (see ``data/sources.json``) and writes

* ``<data-dir>/prepared/pancreas_e15.h5ad``: 3,696 E15.5 cells x 27,998 genes; ``layers['counts']``
  = spliced counts (integers), ``obs['clusters']`` = published labels.
* ``<data-dir>/prepared/pancreas_e14.h5ad``: the 5,385 E14.5 endocrine-lineage cells (labels Ductal,
  Ngn3 low EP, Ngn3 high EP, Fev+ -> Pre-endocrine, Alpha, Beta, Delta, Epsilon from
  ``clusters_fig6_broad_final``); ``layers['counts']`` = spliced + unspliced counts.

Demo 04 reads the trained E15.5 latent from ``data/frozen/pancreas_e15.npz``. ``--frozen-latent
latent.npz`` instead stores a latent in ``obsm['X_bmi_joint']`` of the E15.5 file; the npz must hold an
array ``Z`` with rows in cell order (the ``data/frozen`` files, which store ``X_bmi_joint``, are not
accepted here).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

E14_LABELS = {"Ductal": "Ductal", "Ngn3 low EP": "Ngn3 low EP", "Ngn3 high EP": "Ngn3 high EP", "Fev+": "Pre-endocrine",
              "Alpha": "Alpha", "Beta": "Beta", "Delta": "Delta", "Epsilon": "Epsilon"}


def _int_csr(M) -> sparse.csr_matrix:
    M = sparse.csr_matrix(M)
    M.data = np.rint(M.data)
    return M.astype(np.int32)


def prepare_e15(src: Path, dst: Path, frozen_latent: Path | None = None) -> None:
    """E15.5 file: spliced counts rounded to integers, published labels; optionally a latent in obsm."""
    import anndata as ad

    a = ad.read_h5ad(src)
    counts = _int_csr(a.layers["spliced"])
    out = ad.AnnData(X=counts.astype(np.float32), obs=a.obs[["clusters", "clusters_coarse"]].copy(), var=a.var[[]].copy())
    out.layers["counts"] = counts
    if frozen_latent is not None:
        Z = np.load(frozen_latent)["Z"]
        if Z.shape[0] != out.n_obs:
            raise ValueError("frozen latent has the wrong number of rows")
        out.obsm["X_bmi_joint"] = Z.astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(dst)
    print(f"[pancreas_e15] {out.n_obs} cells x {out.n_vars} genes -> {dst}")


def prepare_e14(src: Path, dst: Path) -> None:
    """E14.5 file: endocrine-lineage cells of day 14.5, spliced + unspliced counts, labels mapped to the
    E15.5 names (Fev+ -> Pre-endocrine)."""
    import anndata as ad

    a = ad.read_h5ad(src, backed="r")
    day = a.obs["day"].astype(str).to_numpy()
    lab = a.obs["clusters_fig6_broad_final"].astype(str).to_numpy()
    keep = np.flatnonzero((day == "14.5") & np.isin(lab, list(E14_LABELS)))
    sub = a[keep].to_memory()
    counts = _int_csr(sub.layers["spliced"] + sub.layers["unspliced"])
    obs = sub.obs[["day"]].copy()
    obs["clusters"] = [E14_LABELS[x] for x in lab[keep]]
    out = ad.AnnData(X=counts.astype(np.float32), obs=obs, var=sub.var[[]].copy())
    out.layers["counts"] = counts
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(dst)
    print(f"[pancreas_e14] {out.n_obs} cells x {out.n_vars} genes -> {dst}")


def main():
    """Command line: build both prepared files."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--frozen-latent", default=None)
    a = ap.parse_args()
    root = Path(a.data_dir)
    prepare_e15(root / "raw/pancreas_e15/endocrinogenesis_day15.h5ad", root / "prepared/pancreas_e15.h5ad",
                Path(a.frozen_latent) if a.frozen_latent else None)
    prepare_e14(root / "raw/pancreas_e14/pancreas_1415.h5ad", root / "prepared/pancreas_e14.h5ad")


if __name__ == "__main__":
    main()
