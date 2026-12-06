#!/usr/bin/env python
"""Pancreas E15.5 -> E14.5 replication of the three pairs present at both stages (Fig. 8e-h, Fig. 9i; result
table R2; evidence table; Methods, "Count splitting and held-out designs").

  disc15   discovery unit E15.5 (full depth): locked interface test on the trained X_bmi_joint of the original
           analysis, program test (glmGamPoi) -> discovery genes (frozen_<pair>.csv), expression bins
  conf14   replication unit E14.5: BMI-scVI retrained on E14.5 without the union of the discovery genes
           (gene-excluded representation; HVGs, BMI graph and training on the other genes), interface test on it
           (and on the original E14.5 X_bmi_joint for comparison), program test, replication rate of the
           discovery genes with the expression-matched null (common.replication_rows)

Outputs: work_dir/heldout/atlases/pancreas_e15_to_e14/gate2_<offset>/ (e15_genetest_<pair>.csv.gz,
replication_e15_to_e14.csv, replication_<pair>_genes.csv, e14_gate1_retrained.csv, ...).

Run: python pancreas_rep.py disc15, then python pancreas_rep.py conf14 (BMI-scVI training needs a CUDA GPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("phase", choices=["disc15", "conf14"])
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--workers", type=int, default=3)
args = ap.parse_args()
C.limit(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data, de, score  # noqa: E402

PAIRS = [("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta")]
CFG = C.datasets_cfg()
P15 = str(P.original(CFG["pancreas"]["embedding"]))
P14 = str(P.original(CFG["pancreas_e14"]["embedding"]))
W14 = C.OUT14 / "pancreas_e15_to_e14"
W14.mkdir(parents=True, exist_ok=True)
OFFSET = C.offset_method()
G = W14 / f"gate2_{OFFSET}"
G.mkdir(exist_ok=True)


def tag(a, b):
    return f"{a}__{b}".replace(" ", "_")


def gate1(Z, labels, pairs):
    """Locked interface test (k = 30) of every pair on ``Z``; returns {(a, b): Gate1Result}."""
    P = C.locked_params()
    idx, _ = score.knn_graph(Z, k=30, n_jobs=C.THREADS)
    return {(a, b): score.Gate1Precomputed(idx, labels, a, b, Z=Z, n_perm=P.n_perm, seed=0).evaluate(P) for a, b in pairs}


def gene_tests(X, var, labels, gw: dict, workers):
    """Program test of every pair with gateway cells: S/G2M covariates on ``X``, groups (flanks = A / B cells
    outside the gateway set, <= 5,000 each), glmGamPoi with the configured offset.
    Returns ({(a, b): (called, fit)}, {(a, b): job}, covariates, cell-cycle gene counts)."""
    S, G2M, cc = C.cell_cycle_scores(X, var, seed=0)
    cov = de.covariates_frame(X, S=S, G2M=G2M)
    jobs, keys = [], []
    for (a, b), g in gw.items():
        if g.size == 0:
            continue
        grp = de.make_groups(X.shape[0], g, labels, a, b, max_flank=5000, seed=42)
        cells = np.flatnonzero(grp != "")
        jobs.append({"cells": cells, "group": grp[cells]})
        keys.append((a, b))
    res = C.gate2_defit(X, var, cov, jobs, method=OFFSET, workers=workers)
    return {k: (c, f) for k, (c, f, o) in zip(keys, res)}, dict(zip(keys, jobs)), cov, cc


def phase_disc15():
    """Discovery unit E15.5: interface test, program test, discovery genes and expression bins."""
    lab = data.read_obs_column(P15, "clusters").astype(str)
    var = data.read_var_names(P15).astype(str)
    Z = data.read_obsm(P15, "X_bmi_joint").astype(np.float32)
    g1 = gate1(Z, lab, PAIRS)
    rows = []
    for (a, b), r in g1.items():
        rows.append({"pair": f"{a}|{b}", **r.summary()})
        C.log(f"E15.5 {a}|{b}: pass={r.passed} G={r.n_gateway}")
    pd.DataFrame(rows).to_csv(W14 / "e15_gate1.csv", index=False)
    X = data.read_counts_rows(P15, np.arange(lab.size))
    res, jobs, cov, cc = gene_tests(X, var, lab, {k: r.gateway_cells for k, r in g1.items()}, args.workers)
    summ = []
    for (a, b), (called, fit) in res.items():
        t = tag(a, b)
        called.to_csv(G / f"e15_genetest_{t}.csv.gz", index=False)
        fz = pd.concat([called.loc[called["bell"], ["gene", "lfc_A", "lfc_B", "q_bell"]].assign(direction="bell").rename(columns={"q_bell": "q"}),
                        called.loc[called["valley"], ["gene", "lfc_A", "lfc_B", "q_valley"]].assign(direction="valley").rename(columns={"q_valley": "q"})])
        fz.to_csv(G / f"frozen_{t}.csv", index=False)
        C.expression_bins(X[jobs[(a, b)]["cells"]], var, called["gene"].to_numpy()).to_csv(G / f"e15_bins_{t}.csv.gz", index=False)
        summ.append({"pair": f"{a}|{b}", "n_gateway": g1[(a, b)].n_gateway, "n_tested": len(called), "n_bell": int(called["bell"].sum()),
                     "n_valley": int(called["valley"].sum()), "covariates": called.attrs["covariates_used"]})
        C.log(summ[-1])
    pd.DataFrame(summ).to_csv(G / "e15_genetest_summary.csv", index=False)
    json.dump({"cell_cycle": cc}, open(G / "e15_meta.json", "w"), indent=2)


def phase_conf14():
    """Replication unit E14.5: gene-excluded BMI-scVI, interface test, program test and replication rows."""
    lab = data.read_obs_column(P14, "clusters").astype(str)
    var = data.read_var_names(P14).astype(str)
    U = set()
    for a, b in PAIRS:
        U |= set(pd.read_csv(G / f"frozen_{tag(a, b)}.csv")["gene"].astype(str))
    X = data.read_counts_rows(P14, np.arange(lab.size))
    C.log(f"E14.5 {X.shape}; U = {len(U)} frozen genes ({len(U & set(var))} present in E14.5)")
    tr = C.train_bmi_scvi(X, var, n_hvg=2000, tau_absolute=1.0, prof=C.PANCREAS_PROFILE, seed=42, batch=None, exclude_genes=U)
    tr.pop("model")
    Z = tr["Z"]
    np.savez_compressed(G / "e14_retrained_latent.npz", Z=Z, hvg=tr["hvg"], U=np.array(sorted(U)))
    info = {k: v for k, v in tr.items() if k not in ("Z", "hvg")}
    info.update({"n_U": len(U), "n_U_in_e14": len(U & set(var)), "n_hvg": int(len(tr["hvg"]))})
    C.log(f"retrained: {info}")
    g1 = gate1(Z, lab, PAIRS)
    g1f = gate1(data.read_obsm(P14, "X_bmi_joint").astype(np.float32), lab, PAIRS)
    rows = []
    for (a, b), r in g1.items():
        rf = g1f[(a, b)]
        inter = np.intersect1d(r.gateway_cells, rf.gateway_cells).size
        uni = np.union1d(r.gateway_cells, rf.gateway_cells).size
        rows.append({"pair": f"{a}|{b}", **r.summary(), "frozen_rep_n_gateway": rf.n_gateway, "jaccard_retrained_vs_frozen": inter / uni if uni else np.nan})
        C.log(f"E14.5 {a}|{b}: pass={r.passed} G={r.n_gateway} (frozen rep {rf.n_gateway}, Jaccard {rows[-1]['jaccard_retrained_vs_frozen']:.3f})")
    pd.DataFrame(rows).to_csv(G / "e14_gate1_retrained.csv", index=False)
    res, jobs, cov, cc = gene_tests(X, var, lab, {k: r.gateway_cells for k, r in g1.items()}, args.workers)
    out = []
    for i, (a, b) in enumerate(PAIRS):
        t = tag(a, b)
        fz = pd.read_csv(G / f"frozen_{t}.csv")
        if (a, b) not in res:
            out.append({"pair": f"{a}|{b}", "note": "E14.5 Gate 1 failed on the retrained representation"})
            continue
        called, _ = res[(a, b)]
        called.to_csv(G / f"e14_genetest_{t}.csv.gz", index=False)
        out.extend(C.replication_rows(f"{a}|{b}", fz, called, pd.read_csv(G / f"e15_bins_{t}.csv.gz"), seed=11100 + i, out_prefix=G / f"replication_{t}"))
    R = pd.DataFrame(out)
    R["offset"] = OFFSET
    R.to_csv(G / "replication_e15_to_e14.csv", index=False)
    info["cell_cycle"] = cc
    json.dump(info, open(G / "e14_retrain_info.json", "w"), indent=2, default=str)
    print(R.to_string())


if __name__ == "__main__":
    {"disc15": phase_disc15, "conf14": phase_conf14}[args.phase]()
