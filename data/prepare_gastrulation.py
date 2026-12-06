#!/usr/bin/env python
"""Build the gastrulation analysis input (Pijuan-Sala et al. 2019, E6.5-E8.5; 89,267 cells).

Source: the scVelo distribution of the atlas with spliced/unspliced layers (``gastrulation.h5ad``,
figshare 10.6084/m9.figshare.14627496, file 28095525, 4,690,839,537 bytes), fetched by
``data/download.py gastrulation``. Figshare refuses scripted downloads at times; then fetch it in a browser and
place it in ``<data-dir>/raw/gastrulation/``; the checksum is verified by
``data/download.py --verify-only gastrulation``.

    python data/prepare_gastrulation.py --data-dir data     # -> data/prepared/gastrulation.h5ad

Output (``<data-dir>/prepared/gastrulation.h5ad``), cells and genes in the source order:
* ``layers['counts']`` and ``X``: spliced UMI counts (integer CSR; model input and gene tests);
* ``obs['celltype_gateway']``: the published cell-type annotation (``celltype``, with "/" written as "-");
* ``obs['sample']`` (10x sample), ``obs['stage']``, ``obs['sequencing.batch']`` and ``obs['pool']``:
  the independent embryo pool of each sample (MouseGastrulationData ``AtlasSampleMetadata``
  ``pool_index``; lanes of one pool are technical splits of one cell suspension). The 34 samples come
  from 24 pools.

The h5ad is read with h5py (only the spliced layer and a few obs columns), so the conversion needs a
few GB of RAM. ``--check FILE`` compares counts, cell order and labels with an existing h5ad.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: 10x sample -> embryo pool (MouseGastrulationData AtlasSampleMetadata, pool_index)
SAMPLE_TO_POOL = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 8, 10: 9, 12: 11, 13: 11, 14: 12, 15: 12, 16: 13,
                  17: 14, 18: 15, 19: 16, 20: 16, 23: 18, 24: 19, 25: 19, 26: 20, 27: 20, 28: 21, 29: 22, 30: 23, 31: 23,
                  32: 23, 33: 24, 34: 24, 35: 24, 36: 25, 37: 26}


def _norm_sample(s) -> int:
    return int(float(str(s)))


def build(src: Path, out: Path) -> None:
    """Write the analysis input: spliced counts as integers, labels with "/" replaced, sample, stage and embryo pool."""
    import anndata as ad
    from anndata.utils import make_index_unique

    from gateway import io

    names = io.read_obs_names(src)
    var = make_index_unique(pd.Index(io.read_var_names(src)))
    celltype = io.read_obs_column(src, "celltype").astype(str)
    sample = np.array([_norm_sample(s) for s in io.read_obs_column(src, "sample")])
    stage = io.read_obs_column(src, "stage").astype(str)
    keys = io.obs_keys(src)
    seqb = io.read_obs_column(src, "sequencing.batch").astype(str) if "sequencing.batch" in keys else np.repeat("", names.size)
    missing = sorted(set(sample) - set(SAMPLE_TO_POOL))
    if missing:
        raise ValueError(f"samples without a pool: {missing}")
    print(f"[gastrulation] {names.size} cells, {var.size} genes; reading the spliced layer", flush=True)
    X = io.read_counts(src, layer="spliced").astype(np.int32)
    obs = pd.DataFrame({"celltype_gateway": pd.Categorical(np.char.replace(celltype, "/", "-")),
                        "celltype": pd.Categorical(celltype), "sample": pd.Categorical(sample.astype(str)),
                        "stage": pd.Categorical(stage), "sequencing.batch": pd.Categorical(seqb),
                        "pool": pd.Categorical(np.array([SAMPLE_TO_POOL[s] for s in sample]).astype(str))},
                       index=pd.Index(names, name="cell"))
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=var))
    a.layers["counts"] = a.X
    a.uns["source"] = {"figshare": "10.6084/m9.figshare.14627496", "layer": "spliced", "study": "Pijuan-Sala et al. 2019"}
    out.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(out)
    print(f"[gastrulation] wrote {out}", flush=True)


def check(path_new: Path, path_ref: Path) -> bool:
    """Compare cell order, gene order, ``celltype_gateway`` and counts (in row blocks) with a reference h5ad."""
    from gateway import io

    n1, n2 = io.read_obs_names(path_new), io.read_obs_names(path_ref)
    ok = n1.size == n2.size and np.array_equal(n1, n2)
    print(f"cells: {n1.size} vs {n2.size}; same order {ok}")
    g1, g2 = io.read_var_names(path_new), io.read_var_names(path_ref)
    ok_g = np.array_equal(g1, g2)
    print(f"genes: {g1.size} vs {g2.size}; same order {ok_g}")
    ok &= ok_g
    if ok:
        l1, l2 = io.read_obs_column(path_new, "celltype_gateway"), io.read_obs_column(path_ref, "celltype_gateway")
        print(f"celltype_gateway identical: {np.array_equal(l1, l2)}")
        ok &= bool(np.array_equal(l1, l2))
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
    ap.add_argument("--source", default=None, help="source h5ad (default <data-dir>/raw/gastrulation/gastrulation.h5ad)")
    ap.add_argument("--out", default=None, help="output file (default <data-dir>/prepared/gastrulation.h5ad)")
    ap.add_argument("--check", default=None, help="compare the result with this h5ad")
    a = ap.parse_args()
    src = Path(a.source) if a.source else Path(a.data_dir) / "raw" / "gastrulation" / "gastrulation.h5ad"
    out = Path(a.out) if a.out else Path(a.data_dir) / "prepared" / "gastrulation.h5ad"
    build(src, out)
    if a.check:
        return 0 if check(out, Path(a.check)) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
