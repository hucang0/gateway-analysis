#!/usr/bin/env python
"""Threshold and depth sensitivity, step 1: build the BMI graph and train BMI-scVI for each arm of one design
(Extended Data Fig. 17; designs, arms and run order in thresholdlib.py). Needs a CUDA GPU.

  python run_arms.py <design> [--arms a b ...] [--threads 2]      # design: pancreas_full | pancreas_split | gastrulation | wot_serum

Arms that share a graph (same tau_UMI and depth, e.g. tau2, base_s2, base_s3) reuse the stored graph file.
Finished arms (latent present) are skipped.
Outputs (work_dir/threshold_depth/arms/<design>/): graph_<key>.npz (idx, w, gene_mask, report, ON statistics),
<arm>_latent.npz (Z) and <arm>_info.json (inputs, graph report, training record).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thresholdlib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("design", choices=list(L.DESIGNS))
ap.add_argument("--arms", nargs="*", default=None)
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()
L.limit(args.threads)

import numpy as np  # noqa: E402

DS = args.design
D = L.DESIGNS[DS]
OUT = L.ARMS / DS
OUT.mkdir(parents=True, exist_ok=True)
arms = args.arms or L.ARMS_BY_DESIGN[DS]
lab = L.labels(DS)
row_sets = {f"{a}|{b}": np.flatnonzero(np.isin(lab, [a, b])) for a, b in D["pairs"]}
prof = L.PROFILES[D["dataset"]]


def graph_key(arm):
    """File key of the arm's graph: tau<tau_UMI>_p<100 x depth>, suffix _raw for the raw-UMI WOT graph."""
    tau, p, _ = L.ARM_SPEC[arm]
    return f"tau{tau}_p{int(round(100 * p))}" + ("_raw" if arm == "rawumi_tau2" else "")


for arm in arms:
    lat = OUT / f"{arm}_latent.npz"
    if lat.exists():
        L.log(f"[{DS}] {arm}: latent exists, skip")
        continue
    t0 = time.time()
    tau, p, seed = L.ARM_SPEC[arm]
    inp = L.load_inputs(DS, arm)
    info = {"design": DS, "arm": arm, **inp["info"], "profile": prof, "batch_key": D["batch_key"],
            "n_cells": int(inp["Xg"].shape[0]), "n_genes_graph_input": int(inp["Xg"].shape[1]), "n_hvg": int(len(inp["hvg"])),
            "graph_input_total_counts": float(inp["Xg"].sum()), "train_input_total_counts": float(inp["Xt"].sum()),
            "train_lib_min": float(np.asarray(inp["Xt"].sum(1)).min()),
            "train_zero_rows": int((np.asarray(inp["Xt"].sum(1)).ravel() == 0).sum())}
    L.log(f"[{DS}] {arm}: inputs {inp['Xg'].shape} nnz {inp['Xg'].nnz}; train {inp['Xt'].shape} zero rows {info['train_zero_rows']} ({time.time()-t0:.0f}s)")
    gk = graph_key(arm)
    gp = OUT / f"graph_{gk}.npz"
    if gp.exists():
        z = np.load(gp, allow_pickle=False)
        idx, w, gm = z["idx"], z["w"], z["gene_mask"]
        rep = json.loads(str(z["report"]))
        ons = json.loads(str(z["on_stats"]))
    else:
        t1 = time.time()
        idx, w, rep, gm = L.build_graph(inp["Xg"], tau)
        rep["graph_seconds"] = time.time() - t1
        ons = L.on_stats(inp["Xg"], gm, tau, row_sets)
        np.savez_compressed(gp, idx=idx, w=w, gene_mask=gm, report=json.dumps(rep), on_stats=json.dumps(ons))
        L.log(f"[{DS}] graph {gk}: {json.dumps(rep)} on {json.dumps(ons)}")
    info.update(graph_key=gk, graph_report=rep, on_stats=ons)
    del inp["Xg"]
    gc.collect()
    if info["train_zero_rows"]:
        L.log(f"[{DS}] {arm}: WARNING {info['train_zero_rows']} cells with zero training counts")
    tr = L.train(inp["Xt"], inp["hvg"], inp["obs"], idx, w, prof, seed, batch_key=D["batch_key"])
    Z = tr.pop("Z")
    info.update(tr)
    info["wall_seconds"] = time.time() - t0
    np.savez_compressed(lat, Z=Z)
    (OUT / f"{arm}_info.json").write_text(json.dumps(info, indent=2, default=float))
    L.log(f"[{DS}] {arm}: trained epochs {tr['epochs']} fit {tr['fit_seconds']:.0f}s total {info['wall_seconds']:.0f}s")
    del inp, idx, w
    gc.collect()
L.log(f"[{DS}] done")
