#!/usr/bin/env python
"""Kidney summary tables of the strict design (Fig. 10e, f; result table R2; evidence table).

Collects, for the seven pairs, from the kidney.py outputs (--design strict, configured offset): the discovery
genes with their results in the held-out animals, the replication-rate rows, and the boundary-level T with its
p-values against the depth-matched pseudo-boundaries and against the draws without depth matching
(sensitivity only).
Outputs: heldout/atlases/kidney/kidney_frozen_genes_confirmation_strict.csv (per gene; Fig. 10f, result
tables), heldout/atlases/kidney/replication_kidney_strict.csv (Fig. 10e, evidence table),
nulls/atlases/kidney/kidney_T_strict.csv.

Run: python kidney_tables.py (after kidney.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OFF = C.offset_method()
G13 = C.OUT13 / "kidney/strict" / f"gate2_{OFF}"
G14 = C.OUT14 / "kidney/strict" / f"gate2_{OFF}"
PAIRS = [("PTS3", "NewPT1"), ("PTS2", "PTS1"), ("PTS2", "NewPT1"), ("PTS1", "NewPT1"), ("PTS2", "NewPT2"), ("PC1", "PC2"), ("DCT", "DCT-CNT")]

genes, rep, trows = [], [], []
for a, b in PAIRS:
    t = f"{a}__{b}"
    pair = f"{a}|{b}"
    gf = G14 / f"replication_{t}_genes.csv"
    if gf.exists():
        g = pd.read_csv(gf)
        g.insert(0, "pair", pair)
        genes.append(g)
    rf = G14 / f"replication_rows_{t}.csv"
    if rf.exists():
        rep.append(pd.read_csv(rf))
    tj = G13 / f"Tobs_{t}.json"
    if tj.exists():
        To = json.load(open(tj))
        row = {"pair": pair, **{k: To.get(k) for k in ("T_obs", "K_score_list", "n_d_gateway", "n_c_gateway", "n_d_tested", "n_c_tested", "note")}}
        for pre in ("", "nodepth_"):
            try:
                N = pd.read_csv(G13 / f"nullT_{pre}{t}.csv")
                T = N["T"].to_numpy() if "T" in N else np.zeros(0)
            except Exception:
                T = np.zeros(0)
            key = "depth_matched" if pre == "" else "no_depth_sensitivity"
            row[f"{key}_n"] = int(T.size)
            # p = (1 + #{T_null >= T_obs}) / (1 + n_null)
            row[f"{key}_p"] = float((1 + np.sum(T >= To["T_obs"])) / (1 + T.size)) if T.size else np.nan
            row[f"{key}_q95"] = float(np.quantile(T, 0.95)) if T.size else np.nan
            row[f"{key}_frac_T_gt0"] = float(np.mean(T > 0)) if T.size else np.nan
        trows.append(row)
    else:
        trows.append({"pair": pair, "note": "pending or Gate 1 failed in discovery (no T)"})
G = pd.concat(genes, ignore_index=True) if genes else pd.DataFrame()
G["third_state_flag"] = [("kidney", p) in C.FLAGGED for p in G["pair"]] if len(G) else []
G["offset"] = OFF
G.to_csv(C.OUT14 / "kidney" / "kidney_frozen_genes_confirmation_strict.csv", index=False)
R = pd.concat(rep, ignore_index=True) if rep else pd.DataFrame()
R["third_state_flag"] = [("kidney", p) in C.FLAGGED for p in R["pair"]]
R.to_csv(C.OUT14 / "kidney" / "replication_kidney_strict.csv", index=False)
T = pd.DataFrame(trows)
T["third_state_flag"] = [("kidney", p) in C.FLAGGED for p in T["pair"]]
T.to_csv(C.OUT13 / "kidney" / "kidney_T_strict.csv", index=False)
pd.set_option("display.width", 250)
print(R.drop(columns=[c for c in R.columns if c in ("null_short_bins",)]).round(3).to_string())
print(T.round(4).to_string())
