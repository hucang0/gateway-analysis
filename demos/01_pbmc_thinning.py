#!/usr/bin/env python
"""PBMC thinning benchmark: neighbourhoods of a thinned population and a held-out marker task.

CD8 T cells (1,448 of 11,990 PBMCs) are thinned while every other population is kept, and three
10-dimensional representations are compared, each in its own space: PCA (10 components, refit at
each level), scVI and BMI-scVI (the dense PBMC variant of :mod:`gateway.bmi_dense`, lambda_BMI = 4,000).

Part 1, neighbourhoods (all cells; 2,000 HVGs selected once on all cells, scanpy ``seurat`` flavour
on log-normalised counts). CD8 cells are thinned to 100/50/20/10/5% (one draw per level, rng seed
42 + 1000 x fraction). Metrics per method and training seed (0-4): kNN recall (fraction of a CD8
cell's k = 30 exact Euclidean nearest neighbours that are CD8, self excluded; k = 15 also reported),
contamination, the log2 ratio of mean distances to the 15 nearest CD8 and 15 nearest non-CD8 cells,
the composition of the 30 nearest neighbours and a held-out logistic-regression PR-AUC (5-fold).

Part 2, held-out marker task. Cells are split in half, stratified by cell type, before thinning
(rng seed 20261111). The CD8 cells of half A are thinned to 10% or 5% (five thinning draws per level);
for each draw the 2,000 HVGs are selected on the thinned half A only, and PCA, scVI and BMI-scVI
(five training seeds) are fitted on these genes of the thinned half A. Each representation is
clustered (15-neighbour graph, Leiden resolution 1.0; 0.5 and 1.5 as sensitivity), the cluster with
maximal F1 against the CD8 labels is the CD8-matched cluster, and its top 50 Wilcoxon markers
(against all other cells, log-normalised counts of all 3,346 genes) are compared with the top 50 CD8
markers of the untouched half B: marker F1 = overlap / 50. Half B never enters gene selection,
training or clustering. Paired differences (BMI-scVI minus scVI, BMI-scVI minus PCA) get percentile
bootstrap 95% CIs over replicates (20,000 resamples).

Expected key outputs (full mode; values reported in the manuscript): kNN recall (k = 30) at 10%
retention 0.74 for BMI-scVI, 0.48 for scVI, 0.66 for PCA; marker F1 BMI-scVI minus scVI +0.11
[0.06, 0.16] at 10% and +0.16 [0.10, 0.23] at 5% (25 replicates each); BMI-scVI minus PCA not
resolved (-0.02 [-0.05, 0.01] and -0.01 [-0.05, 0.02]). Exact values vary slightly with GPU and
library versions.

Runtime (one GPU, 2 CPU threads; < 2 GB GPU memory, < 12 GB RAM): full mode trains 2 x 25 models
for part 1 and 2 x 50 models for part 2 (400 epochs each, 20-50 s per model), about 2 hours
(measured 1 h 52 min). ``--quick`` runs one level (10%), one thinning draw and one seed per part
(4 neural models), about 5 minutes; with seed 0 it gives kNN recall (k = 30, 10%) PCA 0.660,
scVI 0.512, BMI-scVI 0.755 and marker F1 (resolution 1.0, 10%, draw 0) PCA 0.78, scVI 0.70,
BMI-scVI 0.74. CPU-only runs are possible but slow. Requires torch and scvi-tools (``environment.yml``
or ``pip install -e .[model]``).

Input: ``<data-dir>/prepared/pbmc.h5ad`` from ``data/download.py pbmc`` and ``data/prepare_pbmc.py``.

Outputs (``--out-dir``): ``summary.json`` with ``knn_recall_k30`` (mean over seeds per retention level
and method; methods ``pca10``, ``scvi``, ``bmi``), ``knn_recall_k30_paired`` (paired differences with
bootstrap CIs), ``marker_f1_res1`` (mean marker F1 at Leiden resolution 1.0) and
``marker_f1_paired_res1`` (``mean_diff``, ``ci_lo``, ``ci_hi`` for BMI-scVI minus scVI and minus PCA:
the paper's numbers), and ``paper_reference`` (the values above); per-replicate tables
``neighborhood_metrics.csv``, ``marker_task_per_replicate.csv`` and the paired-difference CSVs.
``--part neighborhood`` or ``--part markers`` runs one part only.

Usage:
    python demos/01_pbmc_thinning.py --data-dir data --out-dir outputs/01_pbmc --quick
    python demos/01_pbmc_thinning.py --data-dir data --out-dir outputs/01_pbmc            # full
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data-dir", default="data")
ap.add_argument("--out-dir", default="outputs/01_pbmc")
ap.add_argument("--quick", action="store_true", help="one level, one draw, one seed per part")
ap.add_argument("--part", choices=["all", "neighborhood", "markers"], default="all")
ap.add_argument("--max-epochs", type=int, default=None, help="override the 400 training epochs (not for reproduction)")
ap.add_argument("--seed", type=int, default=0, help="first training seed (full mode uses seed .. seed+4)")
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()

from gateway import limit_threads  # noqa: E402

limit_threads(args.threads)

import json  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

from gateway import bmi_dense  # noqa: E402
from gateway.io import write_json  # noqa: E402

warnings.filterwarnings("ignore")
RARE = "CD8 T cells"
LABEL = "cell_type"
N_HVG = 2000
SPLIT_SEED = 20261111
THIN_SEED_BASE = 42
MARKER_THIN_SEEDS = {0.10: [1100, 1101, 1102, 1103, 1104], 0.05: [1050, 1051, 1052, 1053, 1054]}
RESOLUTIONS = (1.0, 0.5, 1.5)
TOP = 50
B_BOOT = 20000
PAPER = {"knn_recall_k30_10pct": {"bmi": 0.74, "scvi": 0.48, "pca10": 0.66},
         "marker_f1_bmi_minus_scvi": {"0.1": [0.11, 0.06, 0.16], "0.05": [0.16, 0.10, 0.23]},
         "marker_f1_bmi_minus_pca10": {"0.1": [-0.02, -0.05, 0.01], "0.05": [-0.01, -0.05, 0.02]}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def load(data_dir):
    """Counts (CSR, float32), log-normalised counts (log1p of counts per 10,000), gene names and cell-type labels."""
    import anndata as ad
    import scanpy as sc

    path = Path(data_dir) / "prepared" / "pbmc.h5ad"
    if not path.exists():
        sys.exit(f"missing {path}; run data/download.py pbmc and data/prepare_pbmc.py first")
    a = ad.read_h5ad(path)
    counts = sparse.csr_matrix(a.layers["counts"], dtype=np.float32)
    genes = np.asarray(a.var_names).astype(str)
    labels = a.obs[LABEL].astype(str).to_numpy()
    ln = ad.AnnData(X=counts.copy(), var=pd.DataFrame(index=pd.Index(genes)))
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    return counts, sparse.csr_matrix(ln.X, dtype=np.float32), genes, labels


def select_hvg(lognorm_rows, genes):
    """2,000 HVGs, scanpy ``seurat`` flavour on log-normalised counts; returned in the original gene order."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(X=lognorm_rows.copy(), var=pd.DataFrame(index=pd.Index(genes)))
    sc.pp.highly_variable_genes(a, n_top_genes=N_HVG)
    return np.flatnonzero(a.var["highly_variable"].to_numpy())


def pca10(counts_rows, genes):
    """PCA baseline: log1p(counts per 10,000), scaled (clipped at 10), 10 components (ARPACK, seed 0)."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(X=counts_rows.astype(np.float32).copy(), var=pd.DataFrame(index=pd.Index(genes)))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=10, svd_solver="arpack", random_state=0)
    return np.asarray(a.obsm["X_pca"], dtype=np.float64)


def representations(X, genes, seeds, max_epochs):
    """PCA (once) and, per seed, scVI and dense BMI-scVI (BMI matrix computed once; it does not depend on the seed)."""
    out = {"pca10": {s: pca10(X, genes) for s in seeds[:1]}}
    out["pca10"] = {s: out["pca10"][seeds[0]] for s in seeds}
    t0 = time.time()
    mi, rep = bmi_dense.dense_bmi_matrix(X, **{k: bmi_dense.PBMC_BMI[k] for k in ("bin_pct", "null_n_perm", "null_percentile")})
    log(f"  dense BMI: {rep['n_cells']} cells, tau {rep['tau']}, null threshold {rep['null_threshold']:.5f}, "
        f"median partners {rep['median_partners']:.0f} ({time.time() - t0:.0f} s)")
    out["scvi"], out["bmi"] = {}, {}
    for s in seeds:
        t0 = time.time()
        out["scvi"][s] = bmi_dense.train_scvi(X, genes, s, max_epochs=max_epochs).astype(np.float64)
        t1 = time.time()
        out["bmi"][s] = bmi_dense.train_dense_bmi_scvi(X, genes, s, mi_full=mi, max_epochs=max_epochs)[0].astype(np.float64)
        log(f"  seed {s}: scVI {t1 - t0:.0f} s, BMI-scVI {time.time() - t1:.0f} s")
    del mi
    return out, rep


# ----------------------------------------------------------------------------- part 1 metrics
def knn_exact(Z, k):
    """Exact Euclidean k nearest neighbours of every cell, the cell itself excluded."""
    from sklearn.neighbors import NearestNeighbors

    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    out = np.empty((Z.shape[0], k), dtype=np.int64)
    for i in range(Z.shape[0]):
        r = idx[i][idx[i] != i]
        out[i] = r[:k]
    return out


def neighborhood_metrics(Z, rare, groups):
    """Part 1 metrics of one representation: kNN recall and contamination (k = 15, 30), 5-fold logistic
    PR-AUC for CD8 membership, median log2 ratio of the mean distance of a CD8 cell to its 15 nearest CD8
    and 15 nearest non-CD8 cells, and the label composition of the 30 nearest neighbours of CD8 cells."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.neighbors import NearestNeighbors
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    nR = int(rare.sum())
    nb = knn_exact(Z, 30)
    res = {"n_cells": int(rare.size), "n_cd8": nR}
    for k in (15, 30):
        is_r = rare[nb[:, :k]]
        res[f"recall_k{k}"] = float((is_r.sum(1) / k)[rare].mean())
        res[f"contamination_k{k}"] = float(is_r[~rare].sum() / (k * nR))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000))
    p = cross_val_predict(clf, Z, rare.astype(int), cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    res["prauc_logistic"] = float(average_precision_score(rare, p))
    dr, _ = NearestNeighbors(n_neighbors=16).fit(Z[rare]).kneighbors(Z[rare])
    do, _ = NearestNeighbors(n_neighbors=15).fit(Z[~rare]).kneighbors(Z[rare])
    res["log2_distance_ratio_median"] = float(np.median(np.log2(dr[:, 1:].mean(1) / do.mean(1))))
    g = groups[nb[rare, :30]]
    for c in ("CD8 T", "CD4 T", "NK", "Other types"):
        res[f"composition_{c.replace(' ', '_')}"] = float((g == c).mean())
    return res


def group_labels(labels):
    m = {"CD8 T cells": "CD8 T", "CD4 T cells": "CD4 T", "NK cells": "NK"}
    return np.array([m.get(x, "Other types") for x in labels])


def thin_all_cells(labels, frac):
    """Part 1: keep every non-CD8 cell and a random ``frac`` of the CD8 cells (one draw per level)."""
    is_r = labels == RARE
    target = np.flatnonzero(is_r)
    n_keep = max(min(int(round(frac * target.size)), target.size), 0)
    rng = np.random.default_rng(THIN_SEED_BASE + int(frac * 1000))
    keep = ~is_r
    if n_keep > 0:
        keep[rng.choice(target, size=n_keep, replace=False)] = True
    return np.flatnonzero(keep)


def part_neighborhood(counts, lognorm, genes, labels, levels, seeds, max_epochs):
    """Part 1: for each retention level, thin, train PCA / scVI / BMI-scVI and compute the neighbourhood metrics."""
    # HVGs are selected once on all cells, before thinning, so every level uses the same genes
    hv = select_hvg(lognorm, genes)
    X_all = counts[:, hv].tocsr()
    g_hv = genes[hv]
    rows_out = []
    for f in levels:
        rows = thin_all_cells(labels, f)
        lab = labels[rows]
        rare, groups = lab == RARE, group_labels(lab)
        log(f"part 1, {int(f * 100)}% retention: {rows.size} cells, {int(rare.sum())} CD8")
        reps, _ = representations(X_all[rows], g_hv, seeds, max_epochs)
        for arm, by_seed in reps.items():
            cache = {}  # the PCA latent is shared by all seeds: compute its metrics once
            for s, Z in by_seed.items():
                key = id(Z)
                if key not in cache:
                    cache[key] = neighborhood_metrics(Z, rare, groups)
                rows_out.append({"retention": f, "seed": s, "method": arm, **cache[key]})
        df = pd.DataFrame(rows_out)
        log("  recall k=30: " + ", ".join(f"{m} {df[(df.retention == f) & (df.method == m)].recall_k30.mean():.3f}"
                                          for m in ("pca10", "scvi", "bmi")))
    return pd.DataFrame(rows_out)


# ----------------------------------------------------------------------------- part 2 marker task
def make_split(labels):
    """Half A / half B split stratified by cell type (True = half A)."""
    rng = np.random.default_rng(SPLIT_SEED)
    in_a = np.zeros(labels.size, dtype=bool)
    for ct in sorted(np.unique(labels)):
        idx = np.where(labels == ct)[0]
        in_a[rng.permutation(idx)[: idx.size // 2]] = True
    return in_a


def thin_half(labels, in_a, frac, seed):
    """Rows of half A with its CD8 cells thinned to ``frac`` (one thinning draw per seed)."""
    cd8_a = np.where(in_a & (labels == RARE))[0]
    other_a = np.where(in_a & (labels != RARE))[0]
    kept = np.random.default_rng(seed).choice(cd8_a, size=int(round(frac * cd8_a.size)), replace=False)
    return np.sort(np.concatenate([other_a, kept]))


def top_markers(expr, genes, mask):
    """Top ``TOP`` Wilcoxon markers of the cells in ``mask`` against all other cells."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(X=expr, var=pd.DataFrame(index=pd.Index(genes)))
    a.obs["_g"] = pd.Categorical(np.where(mask, "matched", "rest"), categories=["matched", "rest"])
    sc.tl.rank_genes_groups(a, groupby="_g", groups=["matched"], reference="rest", method="wilcoxon", use_raw=False,
                            n_genes=None, tie_correct=False, corr_method="benjamini-hochberg")
    return [str(x) for x in a.uns["rank_genes_groups"]["names"]["matched"][:TOP]]


def leiden_clusters(Z):
    """Leiden clusters of a representation (15-neighbour graph) at each resolution of ``RESOLUTIONS``."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(obs=pd.DataFrame(index=[f"c{i}" for i in range(Z.shape[0])]))
    a.obsm["Z"] = np.asarray(Z, dtype=np.float32)
    sc.pp.neighbors(a, n_neighbors=15, use_rep="Z", metric="euclidean", transformer="sklearn", method="umap", random_state=0)
    out = {}
    for r in RESOLUTIONS:
        sc.tl.leiden(a, resolution=r, flavor="leidenalg", random_state=0, n_iterations=-1, use_weights=True, key_added="leiden")
        out[r] = a.obs["leiden"].astype(str).to_numpy()
    return out


def matched_cluster(clusters, rare):
    """Cluster with maximal F1 against the CD8 labels (ties: larger overlap, smaller size, lower label)."""
    nR = int(rare.sum())
    best = None
    for c in pd.unique(clusters):
        m = clusters == c
        size, tp = int(m.sum()), int((m & rare).sum())
        f1 = 2 * tp / (size + nR) if size + nR else 0.0
        try:
            lk = (0, int(c), "")
        except ValueError:
            lk = (1, 0, str(c))
        key = (-f1, -tp, size, lk)
        if best is None or key < best[0]:
            best = (key, c, f1, tp, size)
    _, c, f1, tp, size = best
    return {"cluster": c, "f1": f1, "precision": tp / size if size else 0.0, "recall": tp / nR if nR else 0.0, "size": size}


def part_markers(counts, lognorm, genes, labels, levels, n_draws, seeds, max_epochs):
    """Part 2: marker F1 of the CD8-matched cluster of thinned half A against the CD8 markers of half B."""
    in_a = make_split(labels)
    rows_b = np.flatnonzero(~in_a)
    # reference markers from the untouched half B; half B is not used again
    truth = top_markers(lognorm[rows_b], genes, labels[rows_b] == RARE)
    log(f"part 2: half A {int(in_a.sum())} cells, half B {rows_b.size} cells; truth = top {TOP} CD8 markers of half B")
    out = []
    for f in levels:
        for d, tseed in enumerate(MARKER_THIN_SEEDS[f][:n_draws]):
            rows = thin_half(labels, in_a, f, tseed)
            rare = labels[rows] == RARE
            # HVGs of the thinned half A only, so the representation never sees half B or the full CD8 population
            hv = select_hvg(lognorm[rows], genes)
            log(f"part 2, {int(f * 100)}% draw {d}: {rows.size} cells, {int(rare.sum())} CD8; "
                f"{int(np.isin(genes[hv], truth).sum())} of the {TOP} truth markers among the fold HVGs")
            reps, _ = representations(counts[rows][:, hv].tocsr(), genes[hv], seeds, max_epochs)
            expr = lognorm[rows]
            for arm, by_seed in reps.items():
                cache = {}
                for s, Z in by_seed.items():
                    if id(Z) not in cache:
                        cl = leiden_clusters(Z)
                        cache[id(Z)] = {}
                        for r in RESOLUTIONS:
                            m = matched_cluster(cl[r], rare)
                            mk = top_markers(expr, genes, cl[r] == m["cluster"])
                            ov = len(set(truth) & set(mk))
                            cache[id(Z)][r] = {"matched_f1": m["f1"], "matched_size": m["size"], "n_clusters": int(len(np.unique(cl[r]))),
                                               "marker_overlap": ov, "marker_f1": ov / TOP}
                    for r, v in cache[id(Z)].items():
                        out.append({"retention": f, "draw": d, "seed": s, "rid": f"{f}_d{d}_s{s}", "method": arm, "resolution": r, **v})
            df = pd.DataFrame(out)
            sub = df[(df.retention == f) & (df.draw == d) & (df.resolution == 1.0)]
            log("  marker F1 (res 1.0): " + ", ".join(f"{m} {sub[sub.method == m].marker_f1.mean():.3f}" for m in ("pca10", "scvi", "bmi")))
    return pd.DataFrame(out), truth


# ----------------------------------------------------------------------------- statistics
def paired(df, metric, keys, rid_col, comparisons=(("bmi", "scvi"), ("bmi", "pca10"))):
    """Mean paired difference of ``metric`` between methods over replicates (``rid_col``) within each
    ``keys`` group, with a percentile bootstrap 95% CI (``B_BOOT`` resamples of replicates)."""
    rows = []
    for kv, sub in df.groupby(keys):
        kv = kv if isinstance(kv, tuple) else (kv,)
        for a, b in comparisons:
            A = sub[sub.method == a].set_index(rid_col)[metric]
            Bm = sub[sub.method == b].set_index(rid_col)[metric]
            common = A.index.intersection(Bm.index)
            d = (A.loc[common] - Bm.loc[common]).to_numpy(float)
            rec = dict(zip(keys, kv), comparison=f"{a}-{b}", metric=metric, n=int(d.size), mean_diff=float(d.mean()))
            if d.size >= 2:
                idx = np.random.default_rng(0).integers(0, d.size, size=(B_BOOT, d.size))
                m = d[idx].mean(1)
                rec.update(ci_lo=float(np.percentile(m, 2.5)), ci_hi=float(np.percentile(m, 97.5)))
            rows.append(rec)
    return pd.DataFrame(rows)


def main():
    """Run the selected parts and write the per-replicate tables and the summary."""
    t_start = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts, lognorm, genes, labels = load(args.data_dir)
    log(f"PBMC: {counts.shape[0]} cells x {counts.shape[1]} genes, {int((labels == RARE).sum())} CD8 T cells")
    if args.quick:
        nb_levels, mk_levels, n_draws, seeds = [0.10], [0.10], 1, [args.seed]
    else:
        nb_levels, mk_levels, n_draws, seeds = [1.0, 0.5, 0.2, 0.1, 0.05], [0.10, 0.05], 5, list(range(args.seed, args.seed + 5))
    summary = {"mode": "quick" if args.quick else "full", "seeds": seeds, "max_epochs": args.max_epochs or 400,
               "paper_reference": PAPER}
    # Part 1: neighbourhoods of the thinned CD8 population
    if args.part in ("all", "neighborhood"):
        nb = part_neighborhood(counts, lognorm, genes, labels, nb_levels, seeds, args.max_epochs)
        nb.to_csv(out / "neighborhood_metrics.csv", index=False)
        pdn = paired(nb, "recall_k30", ["retention"], "seed")
        pdn.to_csv(out / "neighborhood_paired_differences.csv", index=False)
        summary["knn_recall_k30"] = {str(f): {m: float(nb[(nb.retention == f) & (nb.method == m)].recall_k30.mean())
                                              for m in ("pca10", "scvi", "bmi")} for f in nb_levels}
        summary["knn_recall_k30_paired"] = pdn.to_dict(orient="records")
    # Part 2: held-out marker task
    if args.part in ("all", "markers"):
        mk, truth = part_markers(counts, lognorm, genes, labels, mk_levels, n_draws, seeds, args.max_epochs)
        mk.to_csv(out / "marker_task_per_replicate.csv", index=False)
        pdm = paired(mk, "marker_f1", ["retention", "resolution"], "rid")
        pdm.to_csv(out / "marker_task_paired_differences.csv", index=False)
        r1 = mk[mk.resolution == 1.0]
        summary["marker_f1_res1"] = {str(f): {m: float(r1[(r1.retention == f) & (r1.method == m)].marker_f1.mean())
                                              for m in ("pca10", "scvi", "bmi")} for f in mk_levels}
        summary["marker_f1_paired_res1"] = pdm[pdm.resolution == 1.0].to_dict(orient="records")
        summary["truth_markers_half_B"] = truth
    summary["runtime_s"] = round(time.time() - t_start, 1)
    write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("truth_markers_half_B", "paper_reference")}, indent=1, default=str))
    log(f"done in {summary['runtime_s']} s; outputs in {out}")


if __name__ == "__main__":
    main()
