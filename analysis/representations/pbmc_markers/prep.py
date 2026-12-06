"""Stage 'prepare' of the PBMC marker task (run.py): per-draw fold HVG sets (thinned half A only), HVG report, PCA10
per draw on the fold HVGs.

Inputs: the full PBMC matrix (archive) and split_AB.csv, thinning_draws.csv, truth_markers_halfB.csv of
P.out("pbmc_markers_allcell_hvg") (split_truth.py). Outputs in P.out("pbmc_markers"): hvg/<level>_d<draw>.txt (HVG
names) and _stats.csv.gz, latents/<level>_d<draw>_pca10.npz, hvg_report.csv (overlap of each fold set with the stored
all-cell set and with the truth markers; descriptive), logs/prepare.json (count-recovery and determinism checks).

Usage: python prep.py [--threads 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=2)
ARGS = ap.parse_args()
import lib as C  # noqa: E402

C.set_threads(ARGS.threads)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Canonical CD8 T-cell and cytotoxic genes; only reported (whether each is in the fold and all-cell HVG sets).
CANON = ["CD8A", "CD8B", "CD3D", "CD3E", "CD3G", "NKG7", "GZMA", "GZMK", "GZMH", "PRF1", "CST7", "CCL4"]


def main():
    """Select the fold HVGs of each draw, write the HVG report and the fold-HVG PCA10 latents."""
    t0 = time.time()
    split = C.CA.load_split()
    thin = pd.read_csv(C.ALLCELL / "thinning_draws.csv")
    full = C.CA.load_full()
    labels = full.obs[C.CA.LABEL_KEY].astype(str).to_numpy()
    obs_names = np.asarray(full.obs_names)
    assert np.array_equal(obs_names, split["obs_name"].to_numpy())
    counts_all, all_genes, rep = C.recover_counts(full)
    old = np.asarray(full.var_names).astype(str)
    old_set = set(old)
    truth = pd.read_csv(C.ALLCELL / "truth_markers_halfB.csv")["gene"].astype(str).tolist()
    canon = [g for g in CANON if g in set(all_genes)]
    rep["canonical_in_universe"] = canon
    rep["canonical_not_in_universe"] = [g for g in CANON if g not in set(all_genes)]
    rep["truth_in_old_hvgs"] = int(sum(g in old_set for g in truth))
    C.HVG.mkdir(exist_ok=True)
    C.LAT.mkdir(exist_ok=True)
    recs, stats_rows = [], []
    for tag, d in C.draws():
        rows = C.CA.thinned_rows(tag, d, split)
        kept = set(obs_names[rows][labels[rows] == C.CA.RARE])
        # the thinning draw must reproduce the kept CD8 cells recorded by split_truth.py
        assert kept == set(thin[(thin.tag == tag) & (thin.draw == d)].kept_cd8.iloc[0].split(";")), (tag, d)
        hv, var = C.select_hvg(full, rows)
        C.hvg_path(tag, d).write_text("\n".join(hv) + "\n")
        var.insert(0, "gene", var.index)
        var.assign(tag=tag, draw=d).to_csv(C.HVG / f"{tag}_d{d}_stats.csv.gz", index=False)
        new = set(hv)
        r = {"tag": tag, "retention": C.LEVELS[tag], "draw": d, "n_cells": len(rows),
             "n_cd8": int((labels[rows] == C.CA.RARE).sum()), "n_hvg": len(hv),
             "n_new_not_in_allcell": len(new - old_set), "n_allcell_not_in_new": len(old_set - new),
             "jaccard_with_allcell": len(new & old_set) / len(new | old_set),
             "truth_in_fold_hvgs": int(sum(g in new for g in truth)), "truth_in_allcell_hvgs": rep["truth_in_old_hvgs"],
             "truth_lost": ";".join(g for g in truth if g in old_set and g not in new),
             "truth_gained": ";".join(g for g in truth if g in new and g not in old_set),
             "truth_in_neither": ";".join(g for g in truth if g not in new and g not in old_set)}
        for g in canon:
            r[f"in_fold_{g}"] = g in new
            r[f"in_allcell_{g}"] = g in old_set
        recs.append(r)
        # PCA10 on the fold HVGs (common.refit_pca pipeline), once per draw
        X = C.gene_counts(counts_all, all_genes, rows, hv)
        Z = C.refit_pca_genes(X, hv, C.CA.CFG["pca"]["n_comps"])
        np.savez_compressed(C.LAT / f"{tag}_d{d}_pca10.npz", Z=Z, obs_names=obs_names[rows], labels=labels[rows])
        print(tag, d, "n_hvg", len(hv), "changed", len(new - old_set), f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(C.HERE / "hvg_report.csv", index=False)
    # determinism of the PCA refit (one draw)
    rows = C.CA.thinned_rows("keep010", 0, split)
    hv = C.fold_hvgs("keep010", 0)
    Z2 = C.refit_pca_genes(C.gene_counts(counts_all, all_genes, rows, hv), hv, 10)
    rep["pca_refit_deterministic"] = bool(np.array_equal(Z2, np.load(C.LAT / "keep010_d0_pca10.npz")["Z"]))
    hv_again, _ = C.select_hvg(full, rows)
    rep["hvg_selection_deterministic"] = bool(np.array_equal(hv_again, hv))
    rep["runtime_s"] = round(time.time() - t0, 1)
    (C.LOG / "prepare.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps(rep, default=float))
    print(df[["tag", "draw", "n_hvg", "n_new_not_in_allcell", "jaccard_with_allcell", "truth_in_fold_hvgs",
              "truth_in_allcell_hvgs", "truth_lost", "truth_gained"]].to_string())


if __name__ == "__main__":
    main()
