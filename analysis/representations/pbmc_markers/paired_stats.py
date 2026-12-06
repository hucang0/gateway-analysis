"""Paired bootstrap CIs over the 25 replicates and reading rules; loaded as a module by stats.py.

For each comparison a - b, level and resolution: the mean paired difference over the 25 replicates (5 thinning draws
x 5 training seeds), its 95% percentile bootstrap CI (B = 20,000 resamples of replicates, rng seed 0) and, as a
sensitivity check, a cluster bootstrap that resamples the 5 thinning draws (rng seed 1). Calls: favors_a (CI above 0),
favors_b (CI below 0), equivalent (CI within +-MARGIN = 0.05), otherwise not_resolved.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_common as C

C.set_threads(1)

import json

import numpy as np
import pandas as pd

B = C.CFG["stats"]["bootstrap"]["B"]
MARGIN = C.CFG["stats"]["equivalence_margin"]
METRICS = ["T1_f1", "T2_marker_f1", "T1_precision", "T1_recall", "T2_overlap", "n_clusters", "matched_size"]
DESCRIPTIVE = {"n_clusters", "matched_size"}


def boot_mean_ci(d, rng):   # identical to the all-cell HVG analysis
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cluster_boot_ci(d, draws, rng):   # identical to the all-cell HVG analysis
    """95% percentile CI of the mean difference when whole thinning draws are resampled (ratio of resampled sums)."""
    ud = np.unique(draws)
    groups = [d[draws == u] for u in ud]
    pick = rng.integers(0, len(ud), size=(B, len(ud)))
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    m = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def call(lo, hi):
    """Reading of a CI of a - b: favors_a, favors_b, equivalent (within +-MARGIN) or not_resolved."""
    if lo > 0:
        return "favors_a"
    if hi < 0:
        return "favors_b"
    if lo >= -MARGIN and hi <= MARGIN:
        return "equivalent"
    return "not_resolved"


def paired_table(df, comparisons):
    """Paired differences a - b per level, resolution and metric, matched on replicate id; one row per cell of the
    table with both CIs, sign counts and calls (no call for the descriptive metrics n_clusters and matched_size)."""
    out = []
    for a, b in comparisons:
        for (tag, res), sub in df.groupby(["tag", "resolution"]):
            A = sub[sub.arm == a].set_index("rid").sort_index()
            Bm = sub[sub.arm == b].set_index("rid").sort_index()
            common = A.index.intersection(Bm.index)
            if len(common) == 0:
                continue
            A, Bm = A.loc[common], Bm.loc[common]
            for m in METRICS:
                va, vb = A[m].to_numpy(float), Bm[m].to_numpy(float)
                d = va - vb
                draws = A["draw"].to_numpy()
                lo, hi = boot_mean_ci(d, np.random.default_rng(0))
                clo, chi = cluster_boot_ci(d, draws, np.random.default_rng(1))
                desc = m in DESCRIPTIVE
                out.append({"tag": tag, "retention": C.LEVELS[tag], "resolution": res, "comparison": f"{a}-{b}",
                            "arm_a": a, "arm_b": b, "metric": m, "n": len(d), "mean_a": va.mean(), "mean_b": vb.mean(),
                            "mean_diff": d.mean(), "boot_lo": lo, "boot_hi": hi, "cluster_boot_lo": clo,
                            "cluster_boot_hi": chi, "n_pos": int((d > 0).sum()), "n_zero": int((d == 0).sum()),
                            "n_neg": int((d < 0).sum()),
                            "call": None if desc else call(lo, hi),
                            "call_cluster": None if desc else call(clo, chi),
                            "diffs": ";".join(f"{x:.4f}" for x in d)})
    return pd.DataFrame(out)


def reading(pt, a, b, metric):
    """Verdict of comparison a - b for one metric at resolution 1.0 across both levels; the field
    robust_to_draw_level_resampling records per level whether the cluster-bootstrap call agrees with the
    replicate-bootstrap call."""
    cells = pt[(pt.arm_a == a) & (pt.arm_b == b) & (pt.metric == metric) & (pt.resolution == 1.0)].set_index("tag")
    lv = ["keep010", "keep005"]
    calls = [cells.loc[t, "call"] for t in lv]
    robust = {t: bool((cells.loc[t, "call"] in ("favors_a", "favors_b")) == (cells.loc[t, "call_cluster"] in ("favors_a", "favors_b"))
                      and (cells.loc[t, "call"] not in ("favors_a", "favors_b") or cells.loc[t, "call"] == cells.loc[t, "call_cluster"]))
              for t in lv}
    if all(c == "favors_a" for c in calls):
        verdict = f"{a} better than {b}"
    elif all(c == "favors_b" for c in calls):
        verdict = f"{b} better than {a}"
    elif all(c == "equivalent" for c in calls):
        verdict = f"equivalent within ±{MARGIN}"
    else:
        verdict = "not resolved (" + ", ".join(f"{t}: {c}" for t, c in zip(lv, calls)) + ")"
    return {"comparison": f"{a}-{b}", "metric": metric, "verdict": verdict, "robust_to_draw_level_resampling": robust,
            "cells": cells.loc[lv, ["mean_a", "mean_b", "mean_diff", "boot_lo", "boot_hi", "cluster_boot_lo",
                                    "cluster_boot_hi", "n_pos", "n_zero", "n_neg", "call", "call_cluster"]].reset_index().to_dict("records")}
