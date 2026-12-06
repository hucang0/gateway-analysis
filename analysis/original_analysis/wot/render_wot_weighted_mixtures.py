#!/usr/bin/env python3
"""Matched-control stress tests of the top-percentile WOT gateway sets (Results: no enrichment of apoptosis or
senescence signatures over matched controls; Methods "Matched-control comparisons in WOT and kidney" and "Curated
stress and apoptosis/senescence gene sets"). The tables are drawn by figures/ed5_wot_controls.py, a figure not shown
in the paper.

Per condition (serum, 2i/LIF), each gateway cell of the original percentile-selected set is matched to 5 controls of
the same day and source-lineage stratum, nearest in the BMI-scVI latent space (functions of
nulls_and_fate/transport_maps/original_wot/render_wot_matched_control_local.py; per-cell F_iPSC read from the archived
analysis/exp/wot/results/derived/local_validation/{cond}_pipsc_lookup.csv.gz), and gateway-minus-control signature rank
scores (MET-gate, generic stress, apoptosis/senescence) are compared over the same pairs (two-sided Wilcoxon
signed-rank test). Writes to work_dir/original_analysis/wot/results/derived/:
ed16_matched_control_neighborhood_{serum,2i}.csv (per pair; the serum table is panel a of
figures/ed5_wot_controls.py), ed16_signature_matched_control_summary.csv and ed16_signature_matched_control_pairs.csv
(panel c of that script). Inputs: the archive of the original analysis under original_root (analysis/exp/wot/results/).

Matching (render_wot_matched_control_local.match_all with use_neighborhood=True): the control pool is all
non-gateway cells not labelled IPS; controls are the 5 nearest pool cells in the latent space within the same day
and source-lineage stratum (same day only when that stratum is empty; padded with random draws from the stratum when
it holds fewer than 5 cells). Gateway and control indices refer to the cell order of the BMI-scVI embedding, the
same order in which load_normalized_expression returns expression.

Left out of the as-run script (not reported in the paper): the weighted MET:iPSC and MET:alternative-fate mixture
controls (run_condition, benjamini_hochberg; ed16_weighted_mixture_*.csv), the serum/2i bell-gene overlap permutation
(compute_overlap_permutation; ed16_bell_overlap_permutations.csv), the summary json of these analyses and the rendering
of the original figure. They used their own random generators, so the kept tables do not depend on them.

Usage: python render_wot_weighted_mixtures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(P.ANALYSIS / "nulls_and_fate" / "transport_maps" / "original_wot"))
sys.path.insert(0, str(SCRIPT_DIR))

import render_wot_matched_control_local as matched_local
from _shared import (
    DERIVED_DIR,
    RAW_PATHS,
    ensure_dirs,
    load_condition,
)


MATCH_RATIO = 5

SIGNATURES = {
    "MET-gate": ["Cldn6", "Cldn7", "Sfn", "Krt8", "Krt18", "Epcam"],
    "generic stress": ["Mt1", "Mt2", "Hspa8", "Hsp90aa1", "Hsp90ab1", "Dnaja1"],
    "apoptosis/senescence": ["Peg3", "Cdkn1a", "Bax", "Bbc3", "Trp53inp1", "Gadd45a", "Igfbp7"],
}
SIGNATURE_ORDER = ["MET-gate", "generic stress", "apoptosis/senescence"]


def load_normalized_expression(
    condition: str,
    genes: list[str],
    *,
    case_insensitive: bool = False,
) -> tuple[np.ndarray, dict, list[str]]:
    """log1p CP10k of the genes present (dense, cells in the embedding's order), the condition metadata and the
    genes found. The counts layer is the CP10k-rounded WOT tutorial matrix, normalized again here."""
    meta = load_condition(condition)
    raw = ad.read_h5ad(RAW_PATHS[condition], backed="r")
    raw_rows = pd.Index(np.array(raw.obs_names).astype(str)).get_indexer(meta["cell_ids"])
    if np.any(raw_rows < 0):
        raise ValueError(f"Missing raw rows for {condition}")

    gene_names = np.array(raw.var_names).astype(str)
    if case_insensitive:
        gene_lookup = {gene.lower(): idx for idx, gene in enumerate(gene_names)}
        pairs = [(gene, gene_lookup[gene.lower()]) for gene in genes if gene.lower() in gene_lookup]
        valid_genes = [gene for gene, _ in pairs]
        gene_rows = [idx for _, idx in pairs]
    else:
        gene_index = pd.Index(gene_names)
        gene_hits = gene_index.get_indexer(genes)
        keep = gene_hits >= 0
        valid_genes = [gene for gene, keep_gene in zip(genes, keep) if keep_gene]
        gene_rows = gene_hits[keep].tolist()

    counts = raw.layers["counts"][raw_rows][:, gene_rows].astype(np.float32)
    lib_size = np.asarray(raw.layers["counts"][raw_rows].sum(axis=1)).ravel()
    scale = np.divide(1e4, lib_size, out=np.zeros_like(lib_size, dtype=np.float32), where=lib_size > 0)
    counts = counts.multiply(scale[:, None])
    counts.data = np.log1p(counts.data)
    expr = counts.toarray()
    raw.file.close()
    return expr, meta, valid_genes


def compute_neighborhood_match(condition: str) -> pd.DataFrame:
    data = matched_local.load_data(condition)
    return matched_local.match_all(data, ratio=MATCH_RATIO, use_neighborhood=True)


def compute_signature_summary(condition: str, match_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gateway-minus-control signature scores over the matched pairs.

    Signature score of a cell: mean over the signature genes present of its rank (divided by the number of cells)
    among all cells of the condition. The control score of a pair is the mean over its controls. Returns the
    summary per signature (mean and median difference, two-sided Wilcoxon signed-rank p) and the per-pair rows.
    """
    rows = []
    pair_rows = []
    for signature in SIGNATURE_ORDER:
        genes = SIGNATURES[signature]
        expr, _, valid_genes = load_normalized_expression(condition, genes, case_insensitive=True)
        if expr.shape[1] == 0:
            continue
        ranks = np.apply_along_axis(lambda x: rankdata(x, method="average") / len(x), 0, expr)
        scores = ranks.mean(axis=1)
        gw_scores = np.array([scores[int(idx)] for idx in match_df["gw_idx"]], dtype=float)
        ctrl_scores = np.array([scores[np.array(ctrl_idx, dtype=int)].mean() for ctrl_idx in match_df["ctrl_indices"]], dtype=float)
        p_value = float(wilcoxon(gw_scores, ctrl_scores, alternative="two-sided").pvalue) if len(gw_scores) >= 5 else np.nan
        diff = gw_scores - ctrl_scores
        rows.append(
            {
                "condition": condition,
                "signature": signature,
                "n_genes_used": int(len(valid_genes)),
                "genes_used": ";".join(valid_genes),
                "delta_gateway_minus_control": float(np.mean(diff)),
                "median_delta": float(np.median(diff)),
                "p_value": p_value,
            }
        )
        for pair_id, gw_score, ctrl_score, pair_delta in zip(match_df["pair_id"], gw_scores, ctrl_scores, diff):
            pair_rows.append(
                {
                    "condition": condition,
                    "signature": signature,
                    "pair_id": int(pair_id),
                    "gateway_score": float(gw_score),
                    "control_score": float(ctrl_score),
                    "delta_gateway_minus_control": float(pair_delta),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def main() -> None:
    """Match both conditions, score the three signatures and write the four tables."""
    ensure_dirs()

    match_serum = compute_neighborhood_match("serum")
    match_2i = compute_neighborhood_match("2i")
    sig_serum, pair_serum = compute_signature_summary("serum", match_serum)
    sig_2i, pair_2i = compute_signature_summary("2i", match_2i)
    signature_df = pd.concat([sig_serum, sig_2i], ignore_index=True)
    signature_pairs_df = pd.concat([pair_serum, pair_2i], ignore_index=True)

    match_serum.to_csv(DERIVED_DIR / "ed16_matched_control_neighborhood_serum.csv", index=False)
    match_2i.to_csv(DERIVED_DIR / "ed16_matched_control_neighborhood_2i.csv", index=False)
    signature_df.to_csv(DERIVED_DIR / "ed16_signature_matched_control_summary.csv", index=False)
    signature_pairs_df.to_csv(DERIVED_DIR / "ed16_signature_matched_control_pairs.csv", index=False)

    print("Saved:", DERIVED_DIR / "ed16_signature_matched_control_summary.csv")


if __name__ == "__main__":
    main()
