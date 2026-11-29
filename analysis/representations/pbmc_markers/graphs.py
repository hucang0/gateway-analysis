"""Stage 'graphs': per draw, the fold BMI matrix (degrees) and the MSE/Pearson graphs (dm and k32) on the fold HVGs.

`build_graphs.main` of the all-cell HVG graph arms with the training genes given explicitly; its functions (features,
degree_matched, to_dense_knn, save_graph, diagnostics) and `graphs.continuous_graph` are imported unchanged.
Usage: python graphs.py [--threads 2] [--only keep010:0] [--old-hvg --out check/graphs]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as C  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

BG = None


def init(threads: int):
    global BG
    if BG is None:
        C.set_threads(threads)
        BG = C.load_module("build_graphs_mod", C.CODE / "build_graphs.py", ["--threads", str(threads)])
    return BG


def build_draw(tag, d, genes, full, counts_all, all_genes, split, cfg, out_dir, arms=("mse_dm", "pearson_dm", "mse_k32", "pearson_k32")):
    import time

    import numpy as np
    import torch
    t0 = time.time()
    rows = C.CA.thinned_rows(tag, d, split)
    a = C.training_adata_genes(full, counts_all, all_genes, rows, genes)
    rare = a.obs[C.CA.LABEL_KEY].astype(str).to_numpy() == C.CA.RARE
    mi, rep = BG.legacy.compute_global_mi(a, cfg)
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    deg = (mi > 0).sum(1).astype(np.int64)
    n = mi.shape[0]
    F = BG.features(a.layers["counts"])
    out = {"tag": tag, "draw": d, "n_cells": n, "n_genes": int(a.n_vars), "n_cd8": int(rare.sum()),
           "bmi_tau": rep["tau"], "bmi_null_threshold": rep["null_threshold"], "bmi_nnz": rep["nnz_offdiag"]}
    diag = {"bmi": BG.diagnostics(mi, mi, rare)}
    for metric in ("mse", "pearson"):
        if f"{metric}_dm" in arms:
            S, extra = BG.degree_matched(F.copy(), metric, deg)
            assert np.array_equal((S > 0).sum(1), deg) or metric == "pearson"
            sha = BG.save_graph(C.graph_path(tag, d, f"{metric}_dm", out_dir), S)
            diag[f"{metric}_dm"] = {**BG.diagnostics(S, mi, rare), **extra, "sha256": sha}
            del S
        if f"{metric}_k32" in arms:
            idx, w, crep = BG.G.continuous_graph(F.copy(), metric, k=32)
            S = BG.to_dense_knn(idx, w, n)
            sha = BG.save_graph(C.graph_path(tag, d, f"{metric}_k32", out_dir), S)
            diag[f"{metric}_k32"] = {**BG.diagnostics(S, mi, rare), **crep, "sha256": sha}
            del S
    torch.cuda.empty_cache()
    del mi
    print(tag, d, f"{time.time() - t0:.0f}s", {g: (v["active_median"], round(v["jaccard_with_bmi_mean"], 3)) for g, v in diag.items()},
          flush=True)
    return [{**out, "graph": g, **v} for g, v in diag.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only", default=None, help="tag:d")
    ap.add_argument("--old-hvg", action="store_true", help="code check: stored all-cell HVG set")
    ap.add_argument("--out", default=None)
    ap.add_argument("--arms", default="mse_dm,pearson_dm,mse_k32,pearson_k32")
    a = ap.parse_args()
    init(a.threads)
    import numpy as np
    import pandas as pd
    import yaml
    cfg = yaml.safe_load((P.CONFIG / C.CFG["inputs"]["pbmc_config"]).read_text())
    split = C.CA.load_split()
    full = C.CA.load_full()
    counts_all, all_genes, _ = C.recover_counts(full)
    out_dir = Path(a.out) if a.out else C.GR
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for tag, d in C.draws():
        if a.only and a.only != f"{tag}:{d}":
            continue
        genes = np.asarray(full.var_names).astype(str) if a.old_hvg else C.fold_hvgs(tag, d)
        recs += build_draw(tag, d, genes, full, counts_all, all_genes, split, cfg, out_dir, tuple(a.arms.split(",")))
    df = pd.DataFrame(recs)
    if a.old_hvg or a.only:
        df.to_csv(out_dir / "graph_diagnostics.csv", index=False)
    else:
        df.to_csv(C.HERE / "graph_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
