"""Stage 'stats' of the PBMC marker task (run.py): paired bootstrap CIs (`paired_stats.paired_table` / `reading`,
imported unchanged), the readings, and the descriptive comparison with the all-cell HVG runs (Extended Data Fig. 7b;
Extended Data Fig. 8c-g; result table R1).

Inputs: per_replicate_T1T2.csv and logs/train_*.json (P.out("pbmc_markers")); for the descriptive comparison,
per_replicate_T1T2_all_arms.csv of the all-cell HVG graph arms (P.out("pbmc_graphs_allcell_hvg"), produced by the
earlier all-cell HVG run; its driver is not part of this folder). Outputs in P.out("pbmc_markers"):
paired_differences_T1T2.csv, verdict.json, summary_by_arm.csv, training_log.csv, fold_vs_allcell_hvg_differences.csv,
contrasts_fold_vs_allcell.csv, posthoc_granularity.csv.

Usage: python stats.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as C  # noqa: E402

C.set_threads(1)

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ST = C.load_module("paired_stats_mod", C.CODE / "paired_stats.py")   # B = 20,000; margin 0.05 (same as this analysis)
assert ST.B == C.CFG["stats"]["bootstrap"]["B"] and ST.MARGIN == C.CFG["stats"]["equivalence_margin"]
LV = ["keep010", "keep005"]


def primary_reading(pt, metric="T2_marker_f1"):
    """Primary reading of BMI-scVI minus scVI at resolution 1.0: holds if the 95% CI excludes 0 with BMI-scVI higher
    at both levels (keep010, keep005); narrows if at one level only; reversed if scVI is higher at any level."""
    cells = pt[(pt.arm_a == "bmi") & (pt.arm_b == "scvi") & (pt.metric == metric) & (pt.resolution == 1.0)].set_index("tag")
    lo = {t: float(cells.loc[t, "boot_lo"]) for t in LV}
    hi = {t: float(cells.loc[t, "boot_hi"]) for t in LV}
    pos = [t for t in LV if lo[t] > 0]
    neg = [t for t in LV if hi[t] < 0]
    if neg:
        verdict = "REVERSED (scVI higher at " + ", ".join(neg) + ")"
    elif len(pos) == 2:
        verdict = "HOLDS (CI excludes 0, BMI-scVI higher, at both levels)"
    elif len(pos) == 1:
        verdict = f"NARROWS (holds at {pos[0]} only)"
    else:
        verdict = "DOES NOT HOLD (CI includes 0 at both levels)"
    robust = {t: bool((lo[t] > 0) == (float(cells.loc[t, "cluster_boot_lo"]) > 0)) for t in LV}
    return {"comparison": "bmi-scvi", "metric": metric, "resolution": 1.0, "verdict": verdict,
            "robust_to_draw_level_resampling": robust,
            "cells": cells.loc[LV, ["mean_a", "mean_b", "mean_diff", "boot_lo", "boot_hi", "cluster_boot_lo", "cluster_boot_hi",
                                    "n_pos", "n_zero", "n_neg"]].reset_index().to_dict("records")}


def pca_label(lo, hi):
    if lo > 0:
        return "BMI higher"
    if hi < 0:
        return "PCA higher"
    return "equivalent (within ±0.05)" if (lo >= -ST.MARGIN and hi <= ST.MARGIN) else "CI includes 0"


def training_log():
    """Collect the per-job training records (logs/train_*.json) into training_log.csv; None if there are none."""
    recs = [json.loads(p.read_text()) for p in sorted(C.LOG.glob("train_*.json"))]
    if not recs:
        return None
    tl = pd.DataFrame(recs)
    tl["arm"] = tl.get("arm", pd.Series(index=tl.index, dtype=object)).fillna("scvi+bmi")
    tl = tl.sort_values(["arm", "tag", "draw", "seed"], ascending=[True, False, True, True])
    tl.to_csv(C.HERE / "training_log.csv", index=False)
    return tl


def main():
    """Write the paired tables, the readings (verdict.json) and the descriptive comparisons."""
    tl = training_log()
    df = pd.read_csv(C.HERE / "per_replicate_T1T2.csv")
    present = set(df.arm)
    comps = [tuple(x) for x in C.CFG["stats"]["comparisons"] if x[0] in present and x[1] in present]
    pt = ST.paired_table(df, comps)
    pt.to_csv(C.HERE / "paired_differences_T1T2.csv", index=False)
    out = {"primary_T2_bmi_minus_scvi": primary_reading(pt, "T2_marker_f1"),
           "secondary_T1_bmi_minus_scvi": primary_reading(pt, "T1_f1"),
           "bmi_minus_pca10": {}, "graph_arms_T2": [], "graph_arms_T1": []}
    for m in ("T2_marker_f1", "T1_f1"):
        c = pt[(pt.arm_a == "bmi") & (pt.arm_b == "pca10") & (pt.metric == m) & (pt.resolution == 1.0)].set_index("tag")
        out["bmi_minus_pca10"][m] = {t: {"mean_diff": float(c.loc[t, "mean_diff"]), "ci": [float(c.loc[t, "boot_lo"]), float(c.loc[t, "boot_hi"])],
                                         "label": pca_label(c.loc[t, "boot_lo"], c.loc[t, "boot_hi"])} for t in LV}
    for a, b in comps:
        if a == "bmi" and b in ("scvi", "pca10"):
            continue
        out["graph_arms_T2"].append(ST.reading(pt, a, b, "T2_marker_f1"))
        out["graph_arms_T1"].append(ST.reading(pt, a, b, "T1_f1"))
    (C.HERE / "verdict.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print("PRIMARY T2 bmi-scvi:", out["primary_T2_bmi_minus_scvi"]["verdict"])
    print("T1 bmi-scvi:", out["secondary_T1_bmi_minus_scvi"]["verdict"])
    for r in out["graph_arms_T2"]:
        print("T2", r["comparison"], r["verdict"])
    g = df.groupby(["tag", "resolution", "arm"])[["T1_f1", "T1_precision", "T1_recall", "matched_size", "n_clusters",
                                                   "T2_marker_f1", "T2_overlap"]]
    s = g.mean().join(g.std().add_suffix("_sd")).join(g.size().rename("n")).reset_index()
    s["retention"] = s.tag.map(C.LEVELS)
    s.to_csv(C.HERE / "summary_by_arm.csv", index=False)

    # descriptive: fold HVGs minus all-cell HVGs, same replicate, per arm
    old = pd.read_csv(C.ALLCELL_GR / "per_replicate_T1T2_all_arms.csv")
    old = old[old.arm.isin(present)].copy()
    old["arm"] = old["arm"] + "_allcellhvg"
    both = pd.concat([df, old], ignore_index=True)
    vs = ST.paired_table(both, [(a, f"{a}_allcellhvg") for a in sorted(present)])
    vs = vs[vs.metric.isin(["T1_f1", "T2_marker_f1", "T1_precision", "T1_recall", "n_clusters"])]
    vs.to_csv(C.HERE / "fold_vs_allcell_hvg_differences.csv", index=False)
    # side-by-side: the same contrasts under the all-cell HVGs (all-cell tables, recomputed with the same code)
    po = ST.paired_table(pd.read_csv(C.ALLCELL_GR / "per_replicate_T1T2_all_arms.csv"), comps)
    keys = ["tag", "resolution", "comparison", "metric"]
    side = pt[keys + ["mean_diff", "boot_lo", "boot_hi", "call"]].merge(
        po[keys + ["mean_diff", "boot_lo", "boot_hi", "call"]], on=keys, suffixes=("_fold", "_allcell"))
    side.to_csv(C.HERE / "contrasts_fold_vs_allcell.csv", index=False)
    # Post hoc, descriptive (the granularity reading of the all-cell HVG analysis, recomputed on these numbers; no CIs;
    # no verdict; Extended Data Fig. 8f):
    # means at resolutions that give similar cluster numbers for BMI-scVI and scVI (BMI-scVI at 0.5 vs scVI at 1.0,
    # BMI-scVI at 1.0 vs scVI at 1.5)
    m = df.groupby(["tag", "arm", "resolution"])[["n_clusters", "T1_f1", "T2_marker_f1"]].mean()
    rows = []
    for tag in LV:
        for (rb, rs) in ((0.5, 1.0), (1.0, 1.5)):
            b, s_ = m.loc[(tag, "bmi", rb)], m.loc[(tag, "scvi", rs)]
            rows.append({"tag": tag, "bmi_resolution": rb, "scvi_resolution": rs, "bmi_n_clusters": b.n_clusters,
                         "scvi_n_clusters": s_.n_clusters, "bmi_T1": b.T1_f1, "scvi_T1": s_.T1_f1,
                         "bmi_T2": b.T2_marker_f1, "scvi_T2": s_.T2_marker_f1})
    pd.DataFrame(rows).to_csv(C.HERE / "posthoc_granularity.csv", index=False)
    if tl is not None:
        print("fits:", len(tl), tl.groupby("arm").size().to_dict())


if __name__ == "__main__":
    main()
