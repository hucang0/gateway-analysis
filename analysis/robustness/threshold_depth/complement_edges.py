#!/usr/bin/env python
"""Threshold and depth sensitivity, step 2: complement edges (retained edges whose binary phi correlation is < 0) of
every distinct arm graph, computed as in the edge audit of the graph comparison (Methods, "Comparison of neighbor
graphs"; ``_lib.core.graphs.edge_phi`` on the graph input, gene mask and tau of that graph; Extended Data Fig. 17).

  python complement_edges.py <design> [<design> ...] [--threads 2]

Reads the graphs of run_arms.py. Writes/merges work_dir/threshold_depth/complement_edges.csv (one row per design and
graph; read by evaluate.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thresholdlib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("designs", nargs="+")
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()
L.limit(args.threads)

import gc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import graphs as gr  # noqa: E402

rows = []
for DS in args.designs:
    OUT = L.ARMS / DS
    done = set()
    for arm in L.ARMS_BY_DESIGN[DS]:
        ip = OUT / f"{arm}_info.json"
        if not ip.exists():
            continue
        gk = json.loads(ip.read_text())["graph_key"]
        if gk in done:
            continue
        done.add(gk)
        z = np.load(OUT / f"graph_{gk}.npz", allow_pickle=False)
        idx, w, gm = z["idx"], z["w"], z["gene_mask"]
        rep = json.loads(str(z["report"]))
        tau, p, _ = L.ARM_SPEC[arm]
        inp = L.load_inputs(DS, arm)
        X = inp["Xg"]
        del inp["Xt"]
        gm_re = gr.detection_mask(X, L.GRAPH["det_lo"], L.GRAPH["det_hi"])
        same_input = bool(np.array_equal(gm_re, gm))
        ph = gr.edge_phi(X, gm, float(tau - 1), idx)
        phi = ph["phi"]
        active = w > 0
        sw = gr.softmax_weights(w, 0.25)  # edge weights as BMI-scVI uses them (softmax temperature 0.25)
        a_phi = phi[active]
        rows.append({"design": DS, "graph": gk, "arms_sharing": ";".join(a for a in L.ARMS_BY_DESIGN[DS]
                                                                         if (OUT / f"{a}_info.json").exists()
                                                                         and json.loads((OUT / f"{a}_info.json").read_text())["graph_key"] == gk),
                     "tau_umi": tau, "depth": p, "graph_input_rebuilt_identical_gene_mask": same_input,
                     "n_cells": int(X.shape[0]), "n_genes_graph": int(gm.sum()), "binary_density": rep["binary_density"],
                     "n_edges_active": int(active.sum()), "n_edges_phi_neg_active": int(np.sum(a_phi < 0)),
                     "frac_phi_neg_active": float(np.mean(a_phi < 0)),
                     "frac_phi_neg_active_softmax_weighted": float(sw[active][a_phi < 0].sum() / sw[active].sum()),
                     "frac_phi_lt_-0.05_active": float(np.mean(a_phi < -0.05)), "median_phi_active": float(np.median(a_phi)),
                     "p01_phi_active": float(np.percentile(a_phi, 1)), "min_phi_active": float(a_phi.min()),
                     "cells_with_any_neg_edge": int(np.sum(((phi < 0) & active).any(1))),
                     "median_on_genes_per_cell": float(np.median(ph["n_on"]))})
        L.log(f"[{DS}] {gk}: {json.dumps(rows[-1])}")
        del X, inp, ph, phi, sw
        gc.collect()
R = pd.DataFrame(rows)
p = L.STEP / "complement_edges.csv"
if p.exists():
    old = pd.read_csv(p)
    R = pd.concat([old[~old.design.isin(args.designs)], R], ignore_index=True)
R.to_csv(p, index=False)
L.log("complement edges done", args.designs)
