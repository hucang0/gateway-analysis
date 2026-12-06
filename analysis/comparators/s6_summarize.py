"""Collect per-boundary outputs into the summary tables of the comparator analysis (no computation).

Writes: cellrank_summary.csv, tradeseq_summary.csv, runtime_failures.csv, wot_rebuild_vs_historical.csv
(read by supplement/figures/figS10_comparators.py, Extended Data Fig. 14). The last table also reads two
summaries of the original analysis from the archive. Usage: python s6_summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from common import STEP, passing_boundaries  # noqa: E402


def cellrank():
    """Concatenate the per-dataset CellRank summary.csv files."""
    rows = []
    for d in sorted((STEP / "cellrank").glob("*__*")):
        if d.name.startswith("_"):
            continue
        f = d / "summary.csv"
        if not f.exists():
            continue
        S = pd.read_csv(f)
        meta = json.load(open(d / "run_meta.json")) if (d / "run_meta.json").exists() else {}
        S["run"] = d.name
        S["velocity_mode"] = meta.get("velocity_mode", "")
        S["dataset_build_seconds"] = sum(v for k, v in meta.items() if k.startswith("t_") and isinstance(v, (int, float)) and k != "t_boundaries_from_cache")
        rows.append(S)
    if not rows:
        return pd.DataFrame()
    S = pd.concat(rows, ignore_index=True)
    for t in ("primary", "AB_only"):
        if f"intersection_{t}" in S:
            S[f"fold_over_random_{t}"] = S[f"intersection_{t}"] / S[f"expected_intersection_random_{t}"]
            S[f"G_prevalence_in_pool_{t}"] = S[f"G_in_pool_{t}"] / S[f"n_pool_{t}"]
    keep = ["run", "dataset", "pair", "kernel", "velocity_mode", "status", "error", "n_A", "n_B", "n_core_A", "n_core_B", "n_other",
            "n_G_primary", "G_frac_in_core", "n_pool_primary", "G_in_pool_primary", "jaccard_primary", "recall_of_G_primary", "jaccard_expected_random_primary", "fold_over_random_primary",
            "n_pool_AB_only", "G_in_pool_AB_only", "jaccard_AB_only", "recall_of_G_AB_only", "jaccard_expected_random_AB_only", "fold_over_random_AB_only",
            "G_prevalence_in_pool_primary", "AP_primary", "G_prevalence_in_pool_AB_only", "AP_AB_only",
            "median_H_G", "median_H_pool", "G_H_percentile_in_pool", "composition_primary", "composition_AB_only",
            "primary_gmres_converged", "solver_log", "fate_seconds", "kernel_seconds", "boundary_seconds", "dataset_build_seconds"]
    S = S[[c for c in keep if c in S.columns]]
    S.to_csv(STEP / "cellrank_summary.csv", index=False)
    return S


def tradeseq():
    """One row per passing boundary from prep.json and tradeseq_meta.json (status "not run" if the R part is missing)."""
    rows = []
    for _, r in passing_boundaries().iterrows():
        d = STEP / "tradeseq" / r["tag"]
        row = {"dataset": r["dataset"], "pair": r["pair"], "tag": r["tag"]}
        if (d / "prep.json").exists():
            p = json.load(open(d / "prep.json"))
            row.update({k: p.get(k) for k in ("n_AB", "n_fit", "subsampled", "n_fit_A", "n_fit_B", "n_genes_tested", "counts_source")})
        if (d / "tradeseq_meta.json").exists():
            m = json.load(open(d / "tradeseq_meta.json"))
            row.update({k: m.get(k) for k in ("status", "error", "n_no_pseudotime", "mean_pt_A", "mean_pt_B", "n_not_converged", "n_assoc_q05", "n_sve_q05",
                                               "n_peak_interior_location", "n_interior_peak", "n_interior_trough", "slingshot_seconds", "fitGAM_seconds", "total_seconds")})
        else:
            row["status"] = "not run"
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(STEP / "tradeseq_summary.csv", index=False)
    return T


def wot_vs_hist():
    """Rebuilt WOT CellRank/Palantir selections (s5_wot_rebuild.py) next to the counts of the original analysis."""
    H = json.load(open(P.original("analysis/exp/wot/results/cellrank_palantir_local/summary.json")))["conditions"]
    R = json.load(open(P.original("reports/comparison_replay.json")))["cellrank_palantir_counts"]
    pub = {(x["condition"], x["method"]): x["published_n_bell"] for x in R}
    rows = []
    for cond in ("serum", "2i"):
        f = STEP / "wot_rebuild" / cond / "comparison.csv"
        new = pd.read_csv(f).set_index("set") if f.exists() else None
        for m in ("gateway", "cellrank", "palantir"):
            h = H[cond][m]
            row = {"condition": cond, "method": m, "hist_n_selected": h["n_boundary"], "hist_median_F": h["median_p_ipsc"],
                   "hist_jaccard_with_hist_gateway": h.get("jaccard_with_gateway", 1.0 if m == "gateway" else np.nan),
                   "hist_n_bell_replay_same_data": h["n_bell"], "hist_n_bell_published_same_data": pub.get((cond, m))}
            key = {"gateway": "gateway_historical", "cellrank": "cellrank_H_N_hist", "palantir": "palantir_H_N_hist"}[m]
            if new is not None and key in new.index:
                row.update({"replay_pinned_n": new.loc[key, "n"], "replay_pinned_jaccard_with_hist_gateway": new.loc[key, "jaccard_vs_hist_gateway"],
                            "replay_pinned_median_F_new": new.loc[key, "median_F_new"], "replay_pinned_median_F_hist_maps": new.loc[key, "median_F_hist_maps"]})
            if m == "cellrank" and new is not None:
                for key2, lab in (("cellrank_RT_IPS_Stromal_N_hist", "rt_ips_stromal"), ("cellrank_RT_MET_IPS_N_hist", "rt_met_ips")):
                    if key2 in new.index:
                        row.update({f"{lab}_jaccard_with_hist_gateway": new.loc[key2, "jaccard_vs_hist_gateway"],
                                    f"{lab}_jaccard_with_v2_gateway": new.loc[key2, "jaccard_vs_v2_gateway"],
                                    f"{lab}_median_F_new": new.loc[key2, "median_F_new"]})
            rows.append(row)
    W = pd.DataFrame(rows)
    W.to_csv(STEP / "wot_rebuild_vs_historical.csv", index=False)
    return W


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    S = cellrank()
    T = tradeseq()
    W = wot_vs_hist()
    print(S.drop(columns=[c for c in ("solver_log", "error", "composition_AB_only") if c in S.columns]).to_string() if len(S) else "no cellrank yet")
    print(T.drop(columns=["counts_source"], errors="ignore").to_string())
    print(W.to_string())
