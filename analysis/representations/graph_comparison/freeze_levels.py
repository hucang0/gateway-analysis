#!/usr/bin/env python
"""Pool the level measurements of audit_measure.py over the six atlases and write sim_levels.yaml, the simulation
levels of the controlled graph comparison (Extended Data Fig. 5; figS4_graph_comparison.py).

The levels are fixed before any arm is trained and before any simulated dataset is drawn: the yaml is written once,
made read-only (chmod 444), carries the flag ``frozen: true`` that run_sims.py and run_real.py require, and is never
overwritten (the script exits if it exists).

Inputs: graph_comparison/measure/<atlas>_{levels,boundaries}.csv, <atlas>_background_means.npy, wot_serum_meta.json.
Outputs (work_dir/graph_comparison/): measured_levels.csv, measured_levels_summary.csv (read by the figure),
measured_boundaries.csv, sim_levels.yaml.

    python freeze_levels.py
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("graph_comparison")
ATLASES = ["wot_serum", "wot_2i", "gastrulation", "pancreas", "pancreas_e14", "kidney"]
out_yaml = STEP / "sim_levels.yaml"
if out_yaml.exists():
    sys.exit("sim_levels.yaml already exists (frozen); not overwriting")

lv = pd.concat([pd.read_csv(STEP / "measure" / f"{a}_levels.csv") for a in ATLASES], ignore_index=True)
bd = pd.concat([pd.read_csv(STEP / "measure" / f"{a}_boundaries.csv") for a in ATLASES], ignore_index=True)
assert len(bd) == 27, len(bd)  # the 27 boundaries of the original analysis
lv["mean_flank"] = 0.5 * (lv["mean_A"] + lv["mean_B"])
lv["ratio_gateway_over_flank"] = lv["mean_gateway"] / lv["mean_flank"]
lv["ratio_own_over_other"] = lv["mean_own"] / lv["mean_other"]
lv.to_csv(STEP / "measured_levels.csv", index=False)
bd.to_csv(STEP / "measured_boundaries.csv", index=False)


def q(x):
    """Quartiles, median and count of the finite values of x (the log-normal parameters used by simgen._ln)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"q1": float(np.percentile(x, 25)), "median": float(np.median(x)), "q3": float(np.percentile(x, 75)), "n": int(x.size)}


# bridge_tf_receptor: TF or receptor genes among the top-50 bell genes of each original gateway set (peak genes in ED);
# flank_marker: top-20 Wilcoxon markers of each flank (increasing/decreasing genes in ED); bell_top50: context only.
bridge = lv[lv.group == "bridge_tf_receptor"]
bell = lv[lv.group == "bell_top50"]
mk = lv[lv.group == "flank_marker"]
rows = []
spec = [
    ("bridge_tf_receptor", "gateway level (mean UMI/cell in gateway set)", bridge["mean_gateway"]),
    ("bridge_tf_receptor", "flank level ((A+B)/2)", bridge["mean_flank"]),
    ("bridge_tf_receptor", "ratio gateway/flank", bridge["ratio_gateway_over_flank"]),
    ("bell_top50 (all)", "gateway level", bell["mean_gateway"]),
    ("bell_top50 (all)", "flank level", bell["mean_flank"]),
    ("bell_top50 (all)", "ratio gateway/flank", bell["ratio_gateway_over_flank"]),
    ("flank_marker", "own-flank level", mk["mean_own"]),
    ("flank_marker", "other-flank level", mk["mean_other"]),
    ("flank_marker", "gateway level", mk["mean_gateway"]),
    ("flank_marker", "ratio own/other", mk["ratio_own_over_other"]),
]
for grp, what, x in spec:
    d = q(x)
    n_inf = int(np.sum(~np.isfinite(np.asarray(x, float))))
    rows.append({"atlas": "pooled", "group": grp, "quantity": what, **d, "n_nonfinite_excluded": n_inf})
    for a in ATLASES:
        xa = x[lv.loc[x.index, "atlas"] == a]
        if len(xa):
            rows.append({"atlas": a, "group": grp, "quantity": what, **q(xa), "n_nonfinite_excluded": int(np.sum(~np.isfinite(np.asarray(xa, float))))})
bg_all = np.concatenate([np.load(STEP / "measure" / f"{a}_background_means.npy") for a in ATLASES])
rows.append({"atlas": "pooled", "group": "background", "quantity": "mean UMI/cell, genes detected in 1-75%", **q(bg_all), "n_nonfinite_excluded": 0})
for a in ATLASES:
    rows.append({"atlas": a, "group": "background", "quantity": "mean UMI/cell, genes detected in 1-75%",
                 **q(np.load(STEP / "measure" / f"{a}_background_means.npy")), "n_nonfinite_excluded": 0})
sdl = q(bd["sd_loglib_within"])
rows.append({"atlas": "pooled", "group": "library", "quantity": "within-flank SD of log library size (per boundary)", **sdl, "n_nonfinite_excluded": 0})
summ = pd.DataFrame(rows)
summ.to_csv(STEP / "measured_levels_summary.csv", index=False)

now = dt.datetime.now().astimezone().isoformat(timespec="minutes")
levels = {
    "frozen": True,
    "frozen_at": now,
    "note": "Frozen before any arm was trained and before any simulated dataset was drawn. "
            "Each quantity: log-normal with this median and sigma=(ln q3 - ln q1)/1.349; ratios clipped >= 1.",
    "source": "measured_levels.csv (27 historical boundaries, pooled unweighted over gene x boundary entries)",
    "tf_list": json.loads((STEP / "measure" / "wot_serum_meta.json").read_text())["tf_source"],
    "bridge_gateway_level": {k: v for k, v in q(bridge["mean_gateway"]).items()},
    "bridge_ratio_gateway_over_flank": q(bridge["ratio_gateway_over_flank"]),
    "flank_marker_own_level": q(mk["mean_own"]),
    "flank_marker_ratio_own_over_other": q(mk["ratio_own_over_other"]),
    "background_mean_umi": q(bg_all),
    "sd_log_library": float(sdl["median"]),
    "dev_seed": 6999,
    "eval_seeds": list(range(7000, 7010)),
    "N": 5000,
    "n_T": 30,
}
out_yaml.write_text(yaml.safe_dump(levels, sort_keys=False))
os.chmod(out_yaml, 0o444)
print(yaml.safe_dump(levels, sort_keys=False))
print(summ[summ.atlas == "pooled"].to_string())
