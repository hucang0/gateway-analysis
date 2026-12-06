"""First step of the PBMC marker task (run before run.py's stages): half A/B split, thinning draws, PCA refit per draw
(all-cell HVGs) and the half-B truth markers (Extended Data Fig. 7b; Extended Data Fig. 8; result table R1).

Input: the full PBMC matrix of the archive (common.FULL). Outputs, in P.out("pbmc_markers_allcell_hvg") (the outputs of
the all-cell HVG analysis): split_AB.csv, thinning_draws.csv, latents/<level>_d<draw>_pca10.npz, truth_markers_halfB.csv,
logs/prepare.json. The split, thinning draws and truth markers are read by the fold-HVG analysis (prep.py, scoring.py);
the PCA latents written here (stored all-cell HVGs) are not used by it (prep.py refits PCA on the fold HVGs).
The split and the thinning read labels only; the truth markers read half B only.

Usage: python split_truth.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

C.set_threads(2)

import json
import numpy as np
import pandas as pd


def rank_top(adata, group_mask, top_n):
    """Wilcoxon top-n of group vs rest on adata.X."""
    import scanpy as sc
    adata.obs["_g"] = pd.Categorical(np.where(group_mask, "matched", "rest"), categories=["matched", "rest"])
    sc.tl.rank_genes_groups(adata, groupby="_g", groups=["matched"], reference="rest", method="wilcoxon",
                            use_raw=False, n_genes=None, tie_correct=False, corr_method="benjamini-hochberg")
    rg = adata.uns["rank_genes_groups"]
    names = [str(x) for x in rg["names"]["matched"]]
    scores = np.asarray(rg["scores"]["matched"], dtype=float)
    return names[:top_n], scores[:top_n], rg


def main():
    """Write the split, the thinning draws, the all-cell HVG PCA latents and the half-B truth markers."""
    import anndata as ad
    obs_names, labels = C.read_labels()
    (C.HERE / "logs").mkdir(parents=True, exist_ok=True)
    in_a = C.make_split(labels)
    split = pd.DataFrame({"obs_name": obs_names, C.LABEL_KEY: labels, "half": np.where(in_a, "A", "B")})
    split.to_csv(C.HERE / "split_AB.csv", index=False)
    print(split.groupby([C.LABEL_KEY, "half"]).size().unstack(), flush=True)

    # thinning draws
    rows_tbl = []
    for tag in C.LEVELS:
        for d, seed in enumerate(C.CFG["design"]["thin_seeds"][tag]):
            rows = C.thinned_rows(tag, d, split)
            lab = labels[rows]
            kept_cd8 = obs_names[rows][lab == C.RARE]
            rows_tbl.append({"tag": tag, "draw": d, "thin_seed": seed, "n_cells": len(rows),
                             "n_cd8": int((lab == C.RARE).sum()), "kept_cd8": ";".join(kept_cd8)})
    pd.DataFrame(rows_tbl).to_csv(C.HERE / "thinning_draws.csv", index=False)
    print(pd.DataFrame(rows_tbl).drop(columns="kept_cd8"), flush=True)

    full = C.load_full()
    assert np.array_equal(np.asarray(full.obs_names), obs_names)

    # PCA refit per draw (deterministic; shared by the 5 replicates of the draw)
    C.LAT.mkdir(exist_ok=True)
    for tag in C.LEVELS:
        for d in range(len(C.CFG["design"]["thin_seeds"][tag])):
            rows = C.thinned_rows(tag, d, split)
            Z = C.refit_pca(full, rows, C.CFG["pca"]["n_comps"])
            np.savez_compressed(C.LAT / f"{tag}_d{d}_pca10.npz", Z=Z, obs_names=obs_names[rows],
                                labels=labels[rows])
            print("pca", tag, d, Z.shape, flush=True)
    # determinism check of the PCA refit on one draw
    Z2 = C.refit_pca(full, C.thinned_rows("keep010", 0, split), C.CFG["pca"]["n_comps"])
    Z1 = np.load(C.LAT / "keep010_d0_pca10.npz")["Z"]
    print("PCA refit deterministic:", bool(np.array_equal(Z1, Z2)), flush=True)

    # truth markers on half B (computed before any half-A marker list): top 50 Wilcoxon markers of the CD8 cells of
    # half B against the other half-B cells, on all 3,346 genes of .raw
    rows_b = np.where(~in_a)[0]
    Xb, genes = C.raw_expression(full, rows_b)
    bd = ad.AnnData(X=Xb, obs=pd.DataFrame(index=obs_names[rows_b]), var=pd.DataFrame(index=genes))
    rare_b = labels[rows_b] == C.RARE
    top, sc_, rg = rank_top(bd, rare_b, C.CFG["markers"]["top_n"])
    pd.DataFrame({"rank": np.arange(1, len(top) + 1), "gene": top, "wilcoxon_score": sc_,
                  "logfc": np.asarray(rg["logfoldchanges"]["matched"][:len(top)], dtype=float),
                  "pval_adj": np.asarray(rg["pvals_adj"]["matched"][:len(top)], dtype=float)}).to_csv(
        C.HERE / "truth_markers_halfB.csv", index=False)
    (C.HERE / "logs" / "prepare.json").write_text(json.dumps({
        "n_half_A": int(in_a.sum()), "n_half_B": int((~in_a).sum()),
        "n_cd8_A": int((in_a & (labels == C.RARE)).sum()), "n_cd8_B": int(rare_b.sum()),
        "n_genes_raw": int(len(genes)), "pca_deterministic": bool(np.array_equal(Z1, Z2))}, indent=1) + "\n")
    print("truth markers written:", len(top), flush=True)


if __name__ == "__main__":
    main()
