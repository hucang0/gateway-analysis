#!/usr/bin/env python
"""Complement-edge audit and level measurement for one atlas (Methods, "BMI computation"; Extended Data Figs. 5
and 17, figS4_graph_comparison.py and figS12_threshold_depth.py).

1. Rebuild the BMI graph of the original atlas model (_lib/core/graphs.bmi_graph on the unmodified
   _lib/bmi_model primitives, original settings HIST), check it against the stored bmi_report.json, cache it, and run the complement-edge audit:
   the binary phi correlation of the two cells' ON patterns on every retained edge; phi < 0 marks a complement
   edge (two cells joined although their detected genes are anti-correlated).
2. Level measurement: at every boundary of the original analysis, mean UMIs per cell in the original
   (top-percentile) gateway set and in the flanks for (a) TF/receptor genes among the top-50 bell genes of that
   set (and all top-50 bell genes as context) and (b) the top-20-per-direction Wilcoxon flank markers; plus
   background gene levels and the SD of log library size in the flanks. freeze_levels.py pools these into
   sim_levels.yaml.

Inputs: archive (full count matrices, embeddings, bmi_report.json, reference_root of config/datasets.json with
is_gateway.npy, gateway_cells.csv and bell_genes.csv per pair); TF and receptor lists in
work_dir/graph_comparison/refs/ (AnimalTFDB v4 or QuickGO GO:0003700, and QuickGO GO:0038023, fetched by hand).
Outputs (work_dir/graph_comparison/): graphs/<atlas>_bmi_tau2.npz, audit/<atlas>_audit.json,
audit/<atlas>_edge_phi.npz, measure/<atlas>_{levels,boundaries}.csv, <atlas>_background_means.npy, <atlas>_meta.json.

Usage: python audit_measure.py <atlas>   (atlas in wot_serum, wot_2i, gastrulation, pancreas, pancreas_e14, kidney)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "6"
os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

STEP = P.out("graph_comparison")
import torch  # noqa: E402

torch.set_num_threads(6)
from _lib.core import graphs as gr  # noqa: E402

# Full count matrices and stored BMI reports, relative to original_root; the folder names are those of the archive.
ATLAS = {
    "wot_serum": dict(full="original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/prepared/traj_full_serum.h5ad",
                      report="original/binary_mi_2026_gone/github/wot_gateway_demo copy/outputs/wot_serum/trained/bmi_report.json"),
    "wot_2i": dict(full="original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/prepared/traj_full_2i.h5ad",
                   report="original/binary_mi_2026_gone/github/wot_gateway_demo copy/outputs/wot_2i/trained/bmi_report.json"),
    "gastrulation": dict(full="original/bmi_paper/exp/gastrulation/results/inputs/gastrulation_full.h5ad",
                         report="original/bmi_paper/exp/gastrulation/results/gastrulation/trained/bmi_report.json"),
    "pancreas": dict(full="original/bmi_paper/exp/pancreas/results/inputs/pancreas_full.h5ad",
                     report="original/bmi_paper/exp/pancreas/results/pancreas/trained/bmi_report.json"),
    "pancreas_e14": dict(full="original/bmi_paper/exp/pancreas/results/inputs/pancreas_e14_full.h5ad",
                         report="original/bmi_paper/exp/pancreas/results/pancreas_e14/trained/bmi_report.json"),
    "kidney": dict(full="original/bmi_paper/exp/kidney/results/inputs/kidney_full.h5ad",
                   report="original/bmi_paper/exp/kidney/results/kidney/trained/bmi_report.json"),
}
# BMI graph settings of the original atlas models; tau_absolute 1.0 means ON = count > 1 (tau_UMI 2)
HIST = dict(n_neighbors=32, det_lo=0.01, det_hi=0.75, tau_absolute=1.0, null_percentile=25.0, n_permutations=50)


def load_gene_sets():
    """TF set (AnimalTFDB v4 if present, else GO:0003700), receptor set (GO:0038023) and the TF source label."""
    ref = STEP / "refs"
    tf_path = ref / "AnimalTFDB4_Mus_musculus_TF.tsv"
    if tf_path.exists():
        tfs = set(pd.read_csv(tf_path, sep="\t")["Symbol"].astype(str))
        tf_src = "AnimalTFDB v4.0"
    else:
        tfs = set(pd.read_csv(ref / "GO0003700_mouse_quickgo.tsv", sep="\t")["SYMBOL"].astype(str))
        tf_src = "GO:0003700 (QuickGO 2026-11-10)"
    rec = set(pd.read_csv(ref / "GO0038023_mouse_quickgo.tsv", sep="\t")["SYMBOL"].astype(str))
    return tfs, rec, tf_src


def read_obs_df(path: str) -> pd.DataFrame:
    from anndata.io import read_elem

    with h5py.File(path, "r") as f:
        return read_elem(f["obs"])


def main(atlas: str):
    """Audit and level measurement for one atlas; writes the outputs listed in the module docstring."""
    t_start = time.time()
    spec = ATLAS[atlas]
    full_path = str(P.original(spec["full"]))
    ds = {d["name"]: d for d in json.loads((P.CONFIG / "datasets.json").read_text())}[atlas]
    emb_path = str(P.original(ds["embedding"]))
    label_key = ds["label_key"]
    out_g = STEP / "graphs"
    out_a = STEP / "audit"
    out_m = STEP / "measure"
    for p in (out_g, out_a, out_m):
        p.mkdir(exist_ok=True)

    print(f"[{atlas}] reading counts {full_path}", flush=True)
    X = gr.read_counts_rows(full_path)
    obs_full = gr.read_obs_names(full_path)
    obs_emb = gr.read_obs_names(emb_path)
    var = gr.read_var_names(full_path)
    assert np.array_equal(obs_full, obs_emb), "row order of full input and embedding differ"
    labels = read_obs_df(emb_path)[label_key].astype(str).to_numpy()
    print(f"[{atlas}] counts {X.shape} nnz={X.nnz} ({time.time()-t_start:.0f}s)", flush=True)

    # ------------------------------------------------------------------ 1. graph + audit
    gpath = out_g / f"{atlas}_bmi_tau2.npz"
    if gpath.exists():
        z = np.load(gpath, allow_pickle=False)
        idx, w, gene_mask = z["idx"], z["w"], z["gene_mask"]
        rep = json.loads(str(z["report"]))
    else:
        idx, w, rep, gene_mask = gr.bmi_graph(X, **HIST, max_gpu_gb=20.0)
        rep = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in rep.items()}
        np.savez_compressed(gpath, idx=idx, w=w, gene_mask=gene_mask, report=json.dumps(rep))
    stored = json.loads(P.original(spec["report"]).read_text())
    repro = {
        "null_threshold_rebuilt": rep["null_threshold"], "null_threshold_stored": stored["null_threshold"],
        "n_genes_kept_rebuilt": rep["n_genes_kept"], "n_genes_kept_stored": stored["n_genes_kept"],
        "mean_active_rebuilt": rep["mean_neighbors_with_signal"], "mean_active_stored": stored["mean_neighbors_with_signal"],
        "compute_method_rebuilt": rep.get("compute_method"), "compute_method_stored": stored.get("compute_method"),
    }
    # the rebuilt graph counts as identical when null threshold, gene count and mean active neighbours match
    repro["matches_stored"] = bool(np.isclose(repro["null_threshold_rebuilt"], repro["null_threshold_stored"], rtol=1e-5)
                                   and repro["n_genes_kept_rebuilt"] == repro["n_genes_kept_stored"]
                                   and np.isclose(repro["mean_active_rebuilt"], repro["mean_active_stored"], atol=1e-4))
    print(f"[{atlas}] reproduction {repro}", flush=True)

    ph = gr.edge_phi(X, gene_mask, HIST["tau_absolute"], idx)
    phi = ph["phi"]
    active = w > 0
    sw = gr.softmax_weights(w, 0.25)  # the edge weights BMI-scVI uses (softmax temperature 0.25)
    n = X.shape[0]
    a_phi = phi[active]
    summ = {
        "atlas": atlas, "n_cells": int(n), "n_genes_graph": int(gene_mask.sum()),
        "B_over_N": None,
        "n_edges_active": int(active.sum()), "n_edges_all": int(phi.size),
        "frac_phi_neg_active": float(np.mean(a_phi < 0)),
        "frac_phi_neg_active_softmax_weighted": float(sw[active][a_phi < 0].sum() / sw[active].sum()),
        "frac_phi_lt_-0.05_active": float(np.mean(a_phi < -0.05)),
        "frac_phi_neg_all_slots": float(np.mean(phi < 0)),
        "n_edges_phi_neg_active": int(np.sum(a_phi < 0)),
        "median_phi_active": float(np.median(a_phi)),
        "p01_phi_active": float(np.percentile(a_phi, 1)),
        "min_phi_active": float(a_phi.min()),
        "median_rawweight_neg_edges": float(np.median(w[active][a_phi < 0])) if np.any(a_phi < 0) else None,
        "median_on_genes_per_cell": float(np.median(ph["n_on"])),
        "binary_density": float(rep["binary_density"]),
        "cells_with_any_neg_edge": int(np.sum(((phi < 0) & active).any(1))),
    }
    summ.update(repro)
    (out_a / f"{atlas}_audit.json").write_text(json.dumps(summ, indent=2))
    np.savez_compressed(out_a / f"{atlas}_edge_phi.npz", phi=phi.astype(np.float32))
    print(f"[{atlas}] audit {json.dumps(summ)}", flush=True)
    del ph, phi, sw
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ 2. level measurement
    tfs, rec, tf_src = load_gene_sets()
    var_index = pd.Index(var)
    lib = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    det = np.asarray((X > 0).sum(axis=0)).ravel() / n
    bg_mask = (det >= 0.01) & (det <= 0.75)  # same detection window as the BMI gene set
    gene_means_all = np.asarray(X.mean(axis=0)).ravel()
    np.save(out_m / f"{atlas}_background_means.npy", gene_means_all[bg_mask].astype(np.float32))

    import scanpy as sc
    import anndata as ad

    rows = []
    bmeta = []
    ref_root = P.original(ds["reference_root"])
    for pair in ds["pairs"]:
        A, B = pair["fate_a"], pair["fate_b"]
        pdir = ref_root / f"{A}_{B}"
        is_gw = np.load(pdir / "is_gateway.npy")
        gwc = pd.read_csv(pdir / "gateway_cells.csv")
        assert is_gw.shape[0] == n and np.array_equal(np.flatnonzero(is_gw), np.sort(gwc["cell_idx"].to_numpy()))
        # flanks: cells of A or B outside the original gateway set
        fa = (labels == A) & ~is_gw
        fb = (labels == B) & ~is_gw
        G = is_gw
        bell = pd.read_csv(pdir / "bell_genes.csv")
        top = bell.head(50)["gene"].astype(str).tolist()

        def means(gidx, mask):
            return np.asarray(X[mask][:, gidx].mean(axis=0)).ravel()

        if top:
            gi = var_index.get_indexer(top)
            assert (gi >= 0).all()
            mG, mA, mB = means(gi, G), means(gi, fa), means(gi, fb)
            for r, (g, ii) in enumerate(zip(top, gi)):
                is_tf, is_rec = g in tfs, g in rec
                base = dict(atlas=atlas, boundary=f"{A}|{B}", gene=g, rank=r + 1, is_tf=is_tf, is_receptor=is_rec,
                            mean_gateway=mG[r], mean_A=mA[r], mean_B=mB[r])
                rows.append({**base, "group": "bell_top50"})
                if is_tf or is_rec:
                    rows.append({**base, "group": "bridge_tf_receptor"})

        # flank markers: Wilcoxon on log1p CP10k, flanks subsampled to <= 5000 (rng 42)
        rng = np.random.default_rng(42)
        ia, ib = np.flatnonzero(fa), np.flatnonzero(fb)
        if ia.size > 5000:
            ia = np.sort(rng.choice(ia, 5000, replace=False))
        if ib.size > 5000:
            ib = np.sort(rng.choice(ib, 5000, replace=False))
        sel = np.concatenate([ia, ib])
        Xs = X[sel].astype(np.float32)
        sub = ad.AnnData(Xs, obs=pd.DataFrame({"grp": pd.Categorical(["A"] * ia.size + ["B"] * ib.size)},
                                                index=obs_full[sel]), var=pd.DataFrame(index=var))
        sc.pp.normalize_total(sub, target_sum=1e4)
        sc.pp.log1p(sub)
        sc.tl.rank_genes_groups(sub, "grp", method="wilcoxon", n_genes=sub.n_vars, use_raw=False)
        for grp, own, other in (("A", fa, fb), ("B", fb, fa)):
            df = sc.get.rank_genes_groups_df(sub, group=grp)
            df = df[df["logfoldchanges"] >= 1.0].sort_values("scores", ascending=False).head(20)
            gl = df["names"].astype(str).tolist()
            gi = var_index.get_indexer(gl)
            mo, mt, mg = means(gi, own), means(gi, other), means(gi, G)
            for r, g in enumerate(gl):
                rows.append(dict(atlas=atlas, boundary=f"{A}|{B}", gene=g, rank=r + 1, group=f"flank_marker",
                                 marker_side=grp, is_tf=g in tfs, is_receptor=g in rec,
                                 mean_gateway=mg[r], mean_own=mo[r], mean_other=mt[r],
                                 mean_A=mo[r] if grp == "A" else mt[r], mean_B=mt[r] if grp == "A" else mo[r]))
        # sd_loglib_within (pooled within-flank SD of log library size) sets the size-factor spread of the simulations
        loglib = np.log(np.maximum(lib[fa | fb], 1))
        bmeta.append(dict(atlas=atlas, boundary=f"{A}|{B}", n_gateway=int(G.sum()), n_A_flank=int(fa.sum()),
                          n_B_flank=int(fb.sum()), n_bell=int(len(bell)), n_top=len(top),
                          sd_loglib_flanks=float(np.std(loglib)),
                          sd_loglib_within=float(np.sqrt(0.5 * (np.var(np.log(np.maximum(lib[fa], 1))) +
                                                               np.var(np.log(np.maximum(lib[fb], 1)))))),
                          median_lib_gateway=float(np.median(lib[G])), median_lib_flanks=float(np.median(lib[fa | fb]))))
        print(f"[{atlas}] {A}|{B}: G={G.sum()} A={fa.sum()} B={fb.sum()} top={len(top)}", flush=True)

    pd.DataFrame(rows).to_csv(out_m / f"{atlas}_levels.csv", index=False)
    pd.DataFrame(bmeta).to_csv(out_m / f"{atlas}_boundaries.csv", index=False)
    (out_m / f"{atlas}_meta.json").write_text(json.dumps({"tf_source": tf_src, "n_tf": len(tfs), "n_receptor": len(rec),
                                                          "n_background_genes": int(bg_mask.sum()),
                                                          "runtime_s": time.time() - t_start}, indent=2))
    print(f"[{atlas}] done in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
