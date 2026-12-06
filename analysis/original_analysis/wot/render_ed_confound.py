#!/usr/bin/env python3
"""Technical covariates of the top-percentile WOT gateway sets (Extended Data Fig. 12; Methods, "Technical confound
analysis").

Per condition (serum, 2i/LIF): count-matrix total, mitochondrial and ribosomal fractions and a cell-cycle score
(two-sided Mann-Whitney U, rank-biserial r), S/G2M phase calls (mean log-normalized expression of the S and G2/M
lists, larger score above 0.5; chi-square test) and Scrublet doublet scores of the top-percentile gateway cells
(83 serum, 85 2i/LIF) versus all other cells. The 'counts' layer of inputs/wot_{cond}_full.h5ad is counts per 10,000
rounded to integers, so the "lib_size" metric is a count-matrix total (CP10k-scaled), not a UMI total, and Scrublet
runs on that layer. Inputs from the archive of the original analysis under original_root (analysis/exp/wot/results/:
embeddings, gateway/wot_{cond}/MET_IPS, inputs/wot_{cond}_full.h5ad). Writes to
work_dir/original_analysis/wot/results/derived/: ed_confound_stats.csv, ed_confound_phase_fractions.csv,
ed_confound_doublet_stats.json, ed_confound_stats.json and the per-cell Scrublet scores
ed_confound_doublet_scores_{serum,2i}.csv.gz (reused as a cache when present and aligned). The rendering of the
original figure is left out; Extended Data Fig. 12 is drawn by figures/ed3_wot_covariates.py.

Usage: python render_ed_confound.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import chi2_contingency, mannwhitneyu

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _shared import DERIVED_DIR, RAW_PATHS, ensure_dirs, load_condition


S_GENES = [
    "Mcm5", "Pcna", "Tyms", "Fen1", "Mcm2", "Mcm4", "Rrm1", "Ung", "Gins2",
    "Mcm6", "Cdca7", "Dtl", "Prim1", "Uhrf1", "Mlf1ip", "Hells", "Rfc2", "Rpa2",
    "Nasp", "Rad51ap1", "Gmnn", "Wdr76", "Slbp", "Ccne2", "Ubr7", "Pold3", "Msh2",
    "Atad2", "Rad51", "Rrm2", "Cdc45", "Cdc6", "Exo1", "Tipin", "Dscc1", "Blm",
    "Casp8ap2", "Usp1", "Clspn", "Pola1", "Chaf1b", "Brip1", "E2f8",
]
G2M_GENES = [
    "Hmgb2", "Cdk1", "Nusap1", "Ube2c", "Birc5", "Tpx2", "Top2a", "Ndc80", "Cks2",
    "Nuf2", "Cks1b", "Mki67", "Tmpo", "Cenpf", "Tacc3", "Fam64a", "Smc4", "Ccnb2",
    "Ckap2l", "Ckap2", "Aurkb", "Bub1", "Kif11", "Anp32e", "Tubb4b", "Gtse1", "Kif20b",
    "Hjurp", "Cdca3", "Hn1", "Cdc20", "Ttk", "Cdc25c", "Kif2c", "Rangap1", "Ncapd2",
    "Dlgap5", "Cdca2", "Cdca8", "Ect2", "Kif23", "Hmmr", "Aurka", "Psrc1", "Anln",
    "Lbr", "Ckap5", "Cenpe", "Ctcf", "Nek2", "G2e3", "Gas2l3", "Cbx5", "Cenpa",
]
CELL_CYCLE_THRESHOLD = 0.5
DOUBLET_SCORE_PATHS = {
    "serum": DERIVED_DIR / "ed_confound_doublet_scores_serum.csv.gz",
    "2i": DERIVED_DIR / "ed_confound_doublet_scores_2i.csv.gz",
}
DOUBLET_SUMMARY_PATH = DERIVED_DIR / "ed_confound_doublet_stats.json"


def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    # positive when the first group (gateway cells) tends to have larger values
    return float((2.0 * u_stat) / (n1 * n2) - 1.0)


def log_normalized_means(matrix, lib_size: np.ndarray, gene_idx: np.ndarray) -> np.ndarray:
    """Per-cell mean of log1p(CP10k) over the genes in ``gene_idx`` (the phase score of this script)."""
    if gene_idx.size == 0:
        return np.zeros(lib_size.shape[0], dtype=np.float32)
    subset = matrix[:, gene_idx].astype(np.float32)
    scale = np.divide(1e4, lib_size, out=np.zeros_like(lib_size, dtype=np.float32), where=lib_size > 0)
    subset = subset.multiply(scale[:, None])
    subset.data = np.log1p(subset.data)
    return np.asarray(subset.mean(axis=1)).ravel()


def align_counts(condition: str, cell_ids: np.ndarray):
    raw = ad.read_h5ad(RAW_PATHS[condition], backed="r")
    raw_index = pd.Index(np.array(raw.obs_names).astype(str))
    aligned_rows = raw_index.get_indexer(cell_ids)
    if np.any(aligned_rows < 0):
        raise ValueError(f"Missing raw-count rows for {condition}")
    return raw, aligned_rows


def compute_qc(condition: str) -> tuple[dict, list[dict], list[dict]]:
    """Covariates of one condition, gateway versus all other cells.

    Returns the per-cell values, one summary row per metric (medians, means, Mann-Whitney p, rank-biserial r) and
    the phase-fraction rows with the chi-square test of the 2 x 3 phase table.
    """
    meta = load_condition(condition)
    raw, aligned_rows = align_counts(condition, meta["cell_ids"])

    counts = raw.layers["counts"]
    aligned_counts = counts[aligned_rows]
    lib_size = np.asarray(aligned_counts.sum(axis=1)).ravel()

    gene_index = pd.Index(np.array(raw.var_names).astype(str))
    mito_idx = np.flatnonzero(gene_index.str.startswith(("mt-", "Mt-")))
    ribo_idx = np.flatnonzero(gene_index.str.startswith(("Rpl", "Rps")))
    s_idx = gene_index.get_indexer(S_GENES)
    g2m_idx = gene_index.get_indexer(G2M_GENES)
    s_idx = s_idx[s_idx >= 0]
    g2m_idx = g2m_idx[g2m_idx >= 0]

    mito_sum = np.asarray(aligned_counts[:, mito_idx].sum(axis=1)).ravel() if mito_idx.size else np.zeros_like(lib_size)
    ribo_sum = np.asarray(aligned_counts[:, ribo_idx].sum(axis=1)).ravel() if ribo_idx.size else np.zeros_like(lib_size)
    mito_frac = np.divide(mito_sum * 100.0, lib_size, out=np.zeros_like(lib_size, dtype=np.float32), where=lib_size > 0)
    ribo_frac = np.divide(ribo_sum * 100.0, lib_size, out=np.zeros_like(lib_size, dtype=np.float32), where=lib_size > 0)

    s_score = log_normalized_means(aligned_counts, lib_size, s_idx)
    g2m_score = log_normalized_means(aligned_counts, lib_size, g2m_idx)
    phase = np.full(lib_size.shape[0], "G1", dtype=object)
    phase[(s_score > g2m_score) & (s_score > CELL_CYCLE_THRESHOLD)] = "S"
    phase[(g2m_score > s_score) & (g2m_score > CELL_CYCLE_THRESHOLD)] = "G2M"

    raw.file.close()

    gw_mask = meta["is_gateway"]
    # lib_size: row sum of the CP10k-rounded counts layer (see the module docstring)
    metrics = {
        "lib_size": ("Total UMI counts", lib_size),
        "mito_frac": ("Mito %", mito_frac),
        "cell_cycle": ("Cell-cycle score", np.maximum(s_score, g2m_score)),
        "ribo_frac": ("Ribo %", ribo_frac),
    }

    summary_rows = []
    phase_rows = []
    for metric, (label, values) in metrics.items():
        gw_values = values[gw_mask]
        non_values = values[~gw_mask]
        stat, p_value = mannwhitneyu(gw_values, non_values, alternative="two-sided")
        summary_rows.append(
            {
                "condition": condition,
                "metric": metric,
                "label": label,
                "n_gateway": int(gw_mask.sum()),
                "n_non_gateway": int((~gw_mask).sum()),
                "gateway_median": float(np.median(gw_values)),
                "non_gateway_median": float(np.median(non_values)),
                "gateway_mean": float(np.mean(gw_values)),
                "non_gateway_mean": float(np.mean(non_values)),
                "p_value": float(p_value),
                "rank_biserial": rank_biserial(float(stat), len(gw_values), len(non_values)),
            }
        )

    contingency = np.array(
        [[np.sum(phase[gw_mask] == label) for label in ("G1", "S", "G2M")],
         [np.sum(phase[~gw_mask] == label) for label in ("G1", "S", "G2M")]]
    )
    chi2, phase_p, _, _ = chi2_contingency(contingency)
    for group_name, group_mask in (("gateway", gw_mask), ("non_gateway", ~gw_mask)):
        group_total = int(group_mask.sum())
        for cell_phase in ("G1", "S", "G2M"):
            phase_rows.append(
                {
                    "condition": condition,
                    "group": group_name,
                    "phase": cell_phase,
                    "n_cells": int(np.sum(phase[group_mask] == cell_phase)),
                    "fraction": float(np.mean(phase[group_mask] == cell_phase)),
                    "chi2_p_value": float(phase_p),
                    "chi2_statistic": float(chi2),
                    "group_total": group_total,
                    "phase_threshold": CELL_CYCLE_THRESHOLD,
                }
            )

    return {
        "condition": condition,
        "cell_ids": meta["cell_ids"],
        "metrics": metrics,
        "phase": phase,
        "is_gateway": gw_mask,
        "n_gateway": int(gw_mask.sum()),
        "n_total": int(gw_mask.size),
        "phase_p_value": float(phase_p),
    }, summary_rows, phase_rows


def load_or_compute_doublets(condition: str, cell_ids: np.ndarray, gw_mask: np.ndarray) -> tuple[dict, dict]:
    """Scrublet doublet scores of all cells (expected doublet rate 0.06, 30 principal components), read from the
    stored per-cell table when its cells and gateway flags match, otherwise computed and stored; returns the summary
    (gateway versus other cells) and the per-cell vectors."""
    cache_path = DOUBLET_SCORE_PATHS[condition]
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        cached_ids = cached["barcode"].astype(str).to_numpy()
        if cached_ids.shape[0] == cell_ids.shape[0] and np.array_equal(cached_ids, cell_ids):
            scores = cached["doublet_score"].to_numpy(dtype=float)
            predicted = cached["predicted_doublet"].astype(bool).to_numpy()
            cached_gw = cached["is_gateway"].astype(bool).to_numpy()
            if np.array_equal(cached_gw, gw_mask):
                return _summarize_doublets(condition, scores, predicted, gw_mask), {
                    "barcode": cached_ids,
                    "doublet_score": scores,
                    "predicted_doublet": predicted,
                }

    raw, aligned_rows = align_counts(condition, cell_ids)
    counts = raw.layers["counts"][aligned_rows]
    raw.file.close()
    if not sparse.issparse(counts):
        counts = sparse.csc_matrix(counts)
    else:
        counts = counts.tocsc()

    import scrublet as scr

    scrub = scr.Scrublet(counts, expected_doublet_rate=0.06)
    doublet_scores, predicted_doublets = scrub.scrub_doublets(
        min_counts=2,
        min_cells=3,
        min_gene_variability_pctl=85,
        n_prin_comps=30,
    )
    doublet_scores = np.asarray(doublet_scores, dtype=float)
    predicted_doublets = np.asarray(predicted_doublets, dtype=bool)

    cache_frame = pd.DataFrame(
        {
            "barcode": cell_ids,
            "doublet_score": doublet_scores,
            "predicted_doublet": predicted_doublets.astype(int),
            "is_gateway": gw_mask.astype(int),
        }
    )
    cache_frame.to_csv(cache_path, index=False, compression="gzip")

    return _summarize_doublets(condition, doublet_scores, predicted_doublets, gw_mask), {
        "barcode": cell_ids,
        "doublet_score": doublet_scores,
        "predicted_doublet": predicted_doublets,
    }


def _summarize_doublets(condition: str, scores: np.ndarray, predicted: np.ndarray, gw_mask: np.ndarray) -> dict:
    scores_gw = scores[gw_mask]
    scores_non = scores[~gw_mask]
    stat, p_value = mannwhitneyu(scores_gw, scores_non, alternative="two-sided")
    predicted_gw = int(predicted[gw_mask].sum())
    predicted_non = int(predicted[~gw_mask].sum())
    return {
        "condition": condition,
        "n_gateway": int(gw_mask.sum()),
        "n_non_gateway": int((~gw_mask).sum()),
        "median_gateway": float(np.median(scores_gw)),
        "median_non_gateway": float(np.median(scores_non)),
        "mean_gateway": float(np.mean(scores_gw)),
        "mean_non_gateway": float(np.mean(scores_non)),
        "p_value": float(p_value),
        "rank_biserial": rank_biserial(float(stat), len(scores_gw), len(scores_non)),
        "predicted_doublet_gateway": predicted_gw,
        "predicted_doublet_non_gateway": predicted_non,
        "predicted_doublet_gateway_fraction": float(predicted_gw / max(1, gw_mask.sum())),
        "predicted_doublet_non_gateway_fraction": float(predicted_non / max(1, (~gw_mask).sum())),
        "scrublet_expected_doublet_rate": 0.06,
        "scrublet_min_gene_variability_pctl": 85,
        "scrublet_n_prin_comps": 30,
    }


def main() -> None:
    """Compute the covariates of both conditions and write the tables."""
    ensure_dirs()

    cond_results = {}
    doublet_results = {}
    summary_rows: list[dict] = []
    phase_rows: list[dict] = []
    for condition in ("serum", "2i"):
        result, rows, phase = compute_qc(condition)
        cond_results[condition] = result
        summary_rows.extend(rows)
        phase_rows.extend(phase)
        doublet_summary, doublet_vectors = load_or_compute_doublets(condition, result["cell_ids"], result["is_gateway"])
        doublet_results[condition] = {"summary": doublet_summary, "vectors": doublet_vectors}

    summary_df = pd.DataFrame(summary_rows)
    phase_df = pd.DataFrame(phase_rows)
    summary_df.to_csv(DERIVED_DIR / "ed_confound_stats.csv", index=False)
    phase_df.to_csv(DERIVED_DIR / "ed_confound_phase_fractions.csv", index=False)
    with DOUBLET_SUMMARY_PATH.open("w") as handle:
        json.dump(
            {condition: result["summary"] for condition, result in doublet_results.items()},
            handle,
            indent=2,
        )
    with (DERIVED_DIR / "ed_confound_stats.json").open("w") as handle:
        json.dump(
            {
                "summary_metrics": summary_df.to_dict(orient="records"),
                "phase_fractions": phase_df.to_dict(orient="records"),
                "doublet_summary": {condition: result["summary"] for condition, result in doublet_results.items()},
                "cell_cycle_threshold": CELL_CYCLE_THRESHOLD,
            },
            handle,
            indent=2,
        )

    print("Saved:", DERIVED_DIR / "ed_confound_stats.csv")
    print("Saved:", DERIVED_DIR / "ed_confound_phase_fractions.csv")
    print("Saved:", DOUBLET_SUMMARY_PATH)
    for condition, path in DOUBLET_SCORE_PATHS.items():
        print(f"Saved: {path} ({condition})")


if __name__ == "__main__":
    main()
