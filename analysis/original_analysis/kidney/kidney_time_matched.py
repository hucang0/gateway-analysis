#!/usr/bin/env python3
"""Kidney time-matched controls of the original analysis (Extended Data Fig. 15; Methods "Matched-control comparisons
in WOT and kidney", paragraph "Kidney time-matched controls", and "Curated stress and apoptosis/senescence gene sets").

Gateway nuclei of the top-percentile PTS3-NewPT1 gateway set from IRI animals (63 of 64; the sham nucleus is
excluded), each matched 1:5 to non-gateway IRI PTS3 nuclei of the same sample and time point (filled up from the same
time point when the sample has fewer than five); gateway value and control mean of library size, detected genes and
mito fraction; paired gateway-minus-control deltas of the two curated module scores (mean log1p CP10k over the
module genes) and of selected genes (log1p CP10k), with bootstrap 95% CIs (2,000 resamples of gateway nuclei) and
one-sided Wilcoxon signed-rank p (gateway greater).

Writes to <work_dir>/original_analysis/kidney/results/derived/: kidney_time_matched_pairs.csv,
kidney_time_matched_per_gateway.csv, kidney_time_matched_gene_long.csv, kidney_time_matched_module_summary.csv,
kidney_time_matched_gene_summary.csv (all but gene_long are drawn by figures/ed9_kidney_timematched.py).
Inputs (archive of the original analysis, read-only): analysis/exp/kidney/results/kidney/trained/embeddings.h5ad
(obs and counts layer) and gateway/kidney/PTS3_NewPT1/.

The table part of the original script is kept unchanged; its figure rendering (replaced by
figures/ed9_kidney_timematched.py) is left out.

Usage: python analysis/original_analysis/kidney/kidney_time_matched.py   (archive under original_root required)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _shared import (
    APOPTOSIS_GENES,
    DERIVED_DIR,
    SELECTED_MATCHED_GENES,
    STRESS_GENES,
    dense_counts,
    ensure_dirs,
    gene_index_lookup,
    get_embedding,
    get_obs_frame,
    load_pair_results,
    log1p_normalize,
)


SEED = 42
MATCH_RATIO = 5


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean."""
    rng = np.random.RandomState(seed)
    values = np.asarray(values, dtype=float)
    boot = np.zeros(n_boot, dtype=float)
    for idx in range(n_boot):
        boot[idx] = rng.choice(values, size=len(values), replace=True).mean()
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def build_matches(obs: pd.DataFrame, gw_ids: list[str]) -> pd.DataFrame:
    """Draw MATCH_RATIO control nuclei per gateway nucleus from the non-gateway IRI PTS3 nuclei.

    Controls come from the same sample and time point when at least MATCH_RATIO are available (drawn without
    replacement). Otherwise all same-sample controls are taken and the rest is drawn from the same time point
    (with replacement when the pool is too small); such controls are marked "timepoint_fallback". One row per
    gateway-control pair.
    """
    rng = np.random.RandomState(SEED)
    is_iri_pts3 = (
        (obs["condition"].astype(str) == "IRI")
        & (obs["cell_type"].astype(str) == "PTS3")
        & (~obs.index.isin(gw_ids))
    )
    control_pool = obs.loc[is_iri_pts3].copy()
    rows = []
    for gw_id in gw_ids:
        sample = str(obs.at[gw_id, "sample"])
        timepoint = str(obs.at[gw_id, "timepoint"])
        exact_pool = control_pool[(control_pool["sample"].astype(str) == sample) & (control_pool["timepoint"].astype(str) == timepoint)].index.tolist()
        fallback_pool = control_pool[control_pool["timepoint"].astype(str) == timepoint].index.tolist()

        picked: list[tuple[str, str]] = []
        if len(exact_pool) >= MATCH_RATIO:
            selected = rng.choice(np.array(exact_pool), size=MATCH_RATIO, replace=False).tolist()
            picked.extend([(ctrl_id, "sample_timepoint") for ctrl_id in selected])
        else:
            if exact_pool:
                picked.extend([(ctrl_id, "sample_timepoint") for ctrl_id in exact_pool])
            remaining = MATCH_RATIO - len(picked)
            fallback_only = [ctrl_id for ctrl_id in fallback_pool if ctrl_id not in {ctrl for ctrl, _ in picked}]
            if not fallback_only:
                fallback_only = fallback_pool
            if not fallback_only:
                continue
            replace = len(fallback_only) < remaining
            selected = rng.choice(np.array(fallback_only), size=remaining, replace=replace).tolist()
            picked.extend([(ctrl_id, "timepoint_fallback") for ctrl_id in selected])

        for ctrl_id, match_level in picked:
            rows.append(
                {
                    "gateway_id": gw_id,
                    "control_id": ctrl_id,
                    "sample": sample,
                    "timepoint": timepoint,
                    "match_level": match_level,
                }
            )
    return pd.DataFrame(rows)


def extract_expression(adata, obs: pd.DataFrame, cell_ids: list[str], genes: list[str]) -> pd.DataFrame:
    """log1p CP10k of ``genes`` for ``cell_ids`` (library size from obs['n_counts']); genes absent from the matrix
    are dropped."""
    lookup = gene_index_lookup(adata.var_names)
    present = [gene for gene in genes if gene in lookup]
    idx = [lookup[gene] for gene in present]
    row_idx = obs.index.get_indexer(cell_ids)
    if np.any(row_idx < 0):
        missing = [cell_ids[i] for i, val in enumerate(row_idx) if val < 0]
        raise KeyError(f"Missing cells in AnnData index: {missing[:5]}")
    counts = dense_counts(adata, row_idx, idx)
    expr = log1p_normalize(counts, obs.loc[cell_ids, "n_counts"].to_numpy())
    return pd.DataFrame(expr, index=cell_ids, columns=present)


def build_summary_tables(adata, obs: pd.DataFrame, matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-gateway QC and module scores against the mean of its controls, per-gene deltas, and their summaries.

    Returns (per_gateway, gene_long, module_summary, gene_summary). Module scores are the mean log1p CP10k over the
    module genes present (STRESS_GENES, APOPTOSIS_GENES); summaries give the mean paired delta, its bootstrap 95% CI
    and the one-sided Wilcoxon signed-rank p (delta > 0).
    """
    gw_ids = list(pd.Index(matches["gateway_id"]).unique())
    ctrl_ids = list(pd.Index(matches["control_id"]).unique())
    all_ids = list(pd.Index(gw_ids + ctrl_ids).unique())

    expr_genes = list(dict.fromkeys(STRESS_GENES + APOPTOSIS_GENES + SELECTED_MATCHED_GENES))
    expr = extract_expression(adata, obs, all_ids, expr_genes)
    stress_present = [gene for gene in STRESS_GENES if gene in expr.columns]
    apoptosis_present = [gene for gene in APOPTOSIS_GENES if gene in expr.columns]

    per_gateway_rows = []
    gene_rows = []
    module_rows = []

    for gw_id in gw_ids:
        ctrl_ids_for_gw = matches.loc[matches["gateway_id"] == gw_id, "control_id"].tolist()
        ctrl_obs = obs.loc[ctrl_ids_for_gw]
        row = {
            "gateway_id": gw_id,
            "timepoint": str(obs.at[gw_id, "timepoint"]),
            "sample": str(obs.at[gw_id, "sample"]),
            "match_level": "sample_timepoint" if (matches.loc[matches["gateway_id"] == gw_id, "match_level"] == "sample_timepoint").all() else "mixed_or_fallback",
            "gateway_n_counts": float(obs.at[gw_id, "n_counts"]),
            "control_n_counts": float(ctrl_obs["n_counts"].mean()),
            "gateway_n_genes": float(obs.at[gw_id, "n_genes"]),
            "control_n_genes": float(ctrl_obs["n_genes"].mean()),
            "gateway_pct_mito": float(obs.at[gw_id, "pct_mito"]),
            "control_pct_mito": float(ctrl_obs["pct_mito"].mean()),
        }
        if "pct_ribo" in obs.columns:
            row["gateway_pct_ribo"] = float(obs.at[gw_id, "pct_ribo"])
            row["control_pct_ribo"] = float(ctrl_obs["pct_ribo"].mean())

        stress_gw = float(expr.loc[gw_id, stress_present].mean()) if stress_present else float("nan")
        stress_ctrl = float(expr.loc[ctrl_ids_for_gw, stress_present].to_numpy().mean()) if stress_present else float("nan")
        apo_gw = float(expr.loc[gw_id, apoptosis_present].mean()) if apoptosis_present else float("nan")
        apo_ctrl = float(expr.loc[ctrl_ids_for_gw, apoptosis_present].to_numpy().mean()) if apoptosis_present else float("nan")
        row["gateway_stress_score"] = stress_gw
        row["control_stress_score"] = stress_ctrl
        row["delta_stress_score"] = stress_gw - stress_ctrl
        row["gateway_apoptosis_score"] = apo_gw
        row["control_apoptosis_score"] = apo_ctrl
        row["delta_apoptosis_score"] = apo_gw - apo_ctrl
        per_gateway_rows.append(row)

        for gene in SELECTED_MATCHED_GENES:
            if gene not in expr.columns:
                continue
            gw_val = float(expr.at[gw_id, gene])
            ctrl_val = float(expr.loc[ctrl_ids_for_gw, gene].mean())
            gene_rows.append(
                {
                    "gateway_id": gw_id,
                    "timepoint": str(obs.at[gw_id, "timepoint"]),
                    "gene": gene,
                    "gateway_expr": gw_val,
                    "control_expr": ctrl_val,
                    "delta": gw_val - ctrl_val,
                }
            )

    per_gateway = pd.DataFrame(per_gateway_rows)
    gene_df = pd.DataFrame(gene_rows)

    for module_name, col in [
        ("stress/proteostasis", "delta_stress_score"),
        ("apoptosis/senescence", "delta_apoptosis_score"),
    ]:
        delta = per_gateway[col].to_numpy(dtype=float)
        ci_lo, ci_hi = bootstrap_ci(delta)
        try:
            p_value = float(wilcoxon(delta, alternative="greater").pvalue)
        except ValueError:
            p_value = float("nan")
        module_rows.append(
            {
                "module": module_name,
                "mean_delta": float(delta.mean()),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "p_value": p_value,
            }
        )
    module_df = pd.DataFrame(module_rows)

    gene_summary_rows = []
    for gene, sub in gene_df.groupby("gene", sort=False):
        delta = sub["delta"].to_numpy(dtype=float)
        ci_lo, ci_hi = bootstrap_ci(delta)
        try:
            p_value = float(wilcoxon(delta, alternative="greater").pvalue)
        except ValueError:
            p_value = float("nan")
        gene_summary_rows.append(
            {
                "gene": gene,
                "mean_delta": float(delta.mean()),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "p_value": p_value,
            }
        )
    gene_summary = pd.DataFrame(gene_summary_rows)

    return per_gateway, gene_df, module_df, gene_summary


def build_tables() -> dict[str, Path]:
    """Match the IRI gateway nuclei of PTS3-NewPT1 and write the five tables; returns their paths."""
    # table part of the original render function (figure drawing left out)
    ensure_dirs()

    adata = get_embedding()
    obs = get_obs_frame(adata)
    pair_data = load_pair_results("PTS3", "NewPT1")
    # IRI gateway nuclei only (the one sham nucleus of the set is dropped)
    gw_ids = [
        cell_id
        for cell_id in pair_data["gateway_cells"].index.intersection(obs.index)
        if str(obs.at[cell_id, "condition"]) == "IRI"
    ]
    matches = build_matches(obs, gw_ids)
    per_gateway, gene_long, module_df, gene_summary = build_summary_tables(adata, obs, matches)

    matches_path = DERIVED_DIR / "kidney_time_matched_pairs.csv"
    per_gateway_path = DERIVED_DIR / "kidney_time_matched_per_gateway.csv"
    gene_long_path = DERIVED_DIR / "kidney_time_matched_gene_long.csv"
    module_path = DERIVED_DIR / "kidney_time_matched_module_summary.csv"
    gene_summary_path = DERIVED_DIR / "kidney_time_matched_gene_summary.csv"
    matches.to_csv(matches_path, index=False)
    per_gateway.to_csv(per_gateway_path, index=False)
    gene_long.to_csv(gene_long_path, index=False)
    module_df.to_csv(module_path, index=False)
    gene_summary.to_csv(gene_summary_path, index=False)
    return {
        "pairs": matches_path,
        "per_gateway": per_gateway_path,
        "gene_long": gene_long_path,
        "module_summary": module_path,
        "gene_summary": gene_summary_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Kidney time-matched control tables (Extended Data Fig. 11) from the original kidney outputs.")
    parser.parse_args()
    outputs = build_tables()
    for path in outputs.values():
        print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
