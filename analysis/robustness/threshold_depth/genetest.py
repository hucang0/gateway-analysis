#!/usr/bin/env python
"""Threshold and depth sensitivity, step 4: program test of the pancreas_split arms (Extended Data Fig. 17).

For every arm of the pancreas count-split design, the gateway cells selected on the arm's training-part latent
(evaluate.py) are tested with glmGamPoi on the held-out test part of the pancreas count split (nulls/atlases; offset
tmm_groups, S/G2M from the training part as stored there). The reference (the stored training-part latent of that
split, arm "ref_rerun") is rerun as a reproduction check. Calls are compared with the stored reference calls
(gene_calls_testfold_tmm_groups.csv): recall and Jaccard index of bell genes, direction-matched agreement, sign
agreement of the fold changes and direction reversals.

  python genetest.py [--workers 2]

Writes work_dir/threshold_depth/arms/pancreas_split/genetest/*.csv.gz and gene_metrics.csv.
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
ap.add_argument("--workers", type=int, default=2)
args = ap.parse_args()
L.limit(args.workers)
sys.path.insert(0, str(P.ANALYSIS / "nulls_and_fate" / "atlas_nulls"))
import common as CN  # noqa: E402  (read-only use of the program-test path of the atlas null analysis)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import data, de  # noqa: E402

DS = "pancreas_split"
D = L.DESIGNS[DS]
OUT = L.ARMS / DS
GT = OUT / "genetest"
GT.mkdir(exist_ok=True)
METHOD = "tmm_groups"
assert CN.offset_method() == METHOD, CN.offset_method()
lab = L.labels(DS)
var = data.read_var_names(str(D["emb"])).astype(str)
Xte = sparse.load_npz(L.PANC_SPLIT / "fold_test.npz").tocsr()
cov = pd.read_csv(L.PANC_SPLIT / "covariates_test.csv.gz").drop(columns=["lib_train"])
REF = pd.read_csv(P.out("nulls/atlases") / "pancreas/gene_calls_testfold_tmm_groups.csv")
REF = REF[REF.dataset == "pancreas"]


def tag(a, b):
    return f"{a}__{b}".replace(" ", "_")


def gw_sets(arm):
    """Gateway cells per focal pair: stored count-split sets for "ref_rerun", else the arm's interface-test sets."""
    if arm == "ref_rerun":
        return {(a, b): np.load(L.PANC_SPLIT / f"gateway_{tag(a, b)}.npy") for a, b in D["pairs"]}
    z = np.load(OUT / f"gate1_{arm}.npz")
    return {(a, b): z[f"gw_{tag(a, b)}"] for a, b in D["pairs"]}


arms = ["ref_rerun"] + [a for a in L.ARMS_BY_DESIGN[DS] if (OUT / f"gate1_{a}.npz").exists()]
jobs, keys = [], []
for arm in arms:
    for (a, b), g in gw_sets(arm).items():
        f = GT / f"{arm}_{tag(a, b)}.csv.gz"
        if f.exists() or g.size == 0:
            continue
        grp = de.make_groups(lab.size, g, lab, a, b, max_flank=5000, seed=42)
        cells = np.flatnonzero(grp != "")
        jobs.append({"cells": cells, "group": grp[cells]})
        keys.append((arm, a, b))
L.log(f"{len(jobs)} glmGamPoi jobs")
if jobs:
    res = CN.gate2_defit(Xte, var, cov, jobs, method=METHOD, workers=args.workers, tmp_root=str(P.SCRATCH))
    for (arm, a, b), (called, fit, off) in zip(keys, res):
        called["n_gateway"] = int(np.sum(jobs[keys.index((arm, a, b))]["group"] == "gateway"))
        called.to_csv(GT / f"{arm}_{tag(a, b)}.csv.gz", index=False)

rows = []
for arm in arms:
    tau, p, seed = L.ARM_SPEC.get(arm, (2, 1.0, 42))
    for (a, b), g in gw_sets(arm).items():
        pair = f"{a}|{b}"
        ref = REF[REF.pair == pair]
        rb = set(ref.gene[ref.direction == "bell"])
        rv = set(ref.gene[ref.direction == "valley"])
        base = {"design": DS, "boundary": pair, "arm": arm, "tau_umi": tau, "depth": p, "seed": seed, "n_gateway": int(g.size),
                "ref_n_bell": len(rb), "ref_n_valley": len(rv)}
        f = GT / f"{arm}_{tag(a, b)}.csv.gz"
        if g.size == 0 or not f.exists():
            rows.append({**base, "note": "Gate 1 failed in this arm: no gateway cells, no test"})
            continue
        t = pd.read_csv(f)
        ab, av = set(t.gene[t.bell]), set(t.gene[t.valley])
        refc = ref.set_index("gene")
        tt = t.set_index("gene")
        common = [x for x in refc.index if x in tt.index]
        sign_ok = [bool(np.sign(tt.loc[x, "lfc_A"]) == np.sign(refc.loc[x, "lfc_A"]) and np.sign(tt.loc[x, "lfc_B"]) == np.sign(refc.loc[x, "lfc_B"]))
                   for x in common]
        both = (rb | rv) | (ab | av)
        matched = len(rb & ab) + len(rv & av)
        rows.append({**base, "n_tested": len(t), "n_bell": len(ab), "n_valley": len(av), "bell_overlap": len(rb & ab),
                     "bell_recall": len(rb & ab) / len(rb) if rb else np.nan, "bell_jaccard": L.jacc(sorted(rb), sorted(ab)),
                     "valley_overlap": len(rv & av), "calls_jaccard_direction_matched": matched / len(both) if both else np.nan,
                     "ref_calls_tested": len(common), "sign_agreement": float(np.mean(sign_ok)) if sign_ok else np.nan,
                     "direction_reversals": len(rb & av) + len(rv & ab),
                     "new_bell_genes": ";".join(sorted(ab - rb)), "lost_bell_genes": ";".join(sorted(rb - ab))})
GM = pd.DataFrame(rows)
GM.to_csv(L.STEP / "gene_metrics.csv", index=False)
L.log("genetest done")
print(GM.drop(columns=["new_bell_genes", "lost_bell_genes"], errors="ignore").to_string())
