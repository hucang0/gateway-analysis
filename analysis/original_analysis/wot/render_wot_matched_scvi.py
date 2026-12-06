#!/usr/bin/env python3
"""WOT transition region with scVI and BMI-scVI (analysis described in the text; its figure,
figures/ed2_wot_scvi.py, is not shown in the paper).

Per condition (serum, 2i/LIF) and model (BMI-scVI, scVI): number of cells in the positive-score zone
(bridge_diffused > 0), number of cells in the original percentile-selected gateway set, hard-threshold bell genes
(from the stored summary.json) and bell/valley genes of the full positive-score zone, weighted by the diffused
gateway score (Welch tests against up to 5,000 sampled MET and iPSC cells; functions of
render_ed15_soft_threshold.py). Inputs from the archive of the original analysis (analysis/exp/wot/results/:
wot_{cond} and wot_scvi_{cond} embeddings, gateway/wot_{cond}/MET_IPS, gateway_scvi/wot_scvi_{cond}/MET_IPS,
inputs/wot_{cond}_full.h5ad). Writes to work_dir/original_analysis/wot/results/derived/:
ed17_scvi_vs_bmiscvi_metrics.csv (read by figures/ed2_wot_scvi.py) and ed17_scvi_vs_bmiscvi_manifest.json (the
same metrics as json). The rendering of the original figure is left out.

The MET and iPSC references are non-gateway cells of each major label and may themselves lie in the positive-score
zone; cells without a major WOT cell set are counted as MET. Gene tests are the Welch tests on log1p counts of
render_ed15_soft_threshold.py, not the program test of the paper.

Usage: python render_wot_matched_scvi.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _shared import RAW_PATHS, RESULTS_DIR
from render_ed15_soft_threshold import (
    classify_soft,
    filter_genes,
    log1p_sparse,
    sample_reference,
    sparse_mean_var,
    weighted_mean_var,
)


MODEL_META = {
    "bmi_scvi": {
        "label": "BMI-scVI",
        "embedding": lambda cond: RESULTS_DIR / f"wot_{cond}" / "trained" / "embeddings.h5ad",
        "gateway": lambda cond: RESULTS_DIR / "gateway" / f"wot_{cond}" / "MET_IPS",
        "bar_color": "#C62828",
    },
    "scvi": {
        "label": "scVI",
        "embedding": lambda cond: RESULTS_DIR / f"wot_scvi_{cond}" / "trained" / "embeddings.h5ad",
        "gateway": lambda cond: RESULTS_DIR / "gateway_scvi" / f"wot_scvi_{cond}" / "MET_IPS",
        "bar_color": "#546E7A",
    },
}
CONDS = ("serum", "2i")


def load_model_condition(cond: str, model_name: str) -> dict[str, object]:
    """Labels, smoothed gateway score, top-percentile gateway set and counts (aligned to the embedding's cell order)
    of one condition and model."""
    meta = MODEL_META[model_name]
    emb_path = meta["embedding"](cond)
    gw_dir = meta["gateway"](cond)

    adata = ad.read_h5ad(emb_path, backed="r")
    try:
        cell_ids = np.asarray(adata.obs_names).astype(str)
        day = np.asarray(adata.obs["day"]).astype(float)
        major = np.asarray(adata.obs["wot_major_simple"]).astype(str)
        major = np.where((major == "") | (major == "nan"), "MET", major)  # unassigned cells count as MET
        umap = np.asarray(adata.obsm["X_umap"])
    finally:
        if adata.file is not None:
            adata.file.close()

    raw = ad.read_h5ad(RAW_PATHS[cond])
    counts = raw.layers["counts"] if "counts" in raw.layers else raw.X
    if sparse.issparse(counts):
        counts = counts.tocsr()
    else:
        counts = sparse.csr_matrix(counts)

    raw_ids = np.asarray(raw.obs_names).astype(str)
    gene_names = np.asarray(raw.var_names).astype(str)
    if not np.array_equal(raw_ids, cell_ids):
        lookup = {cell_id: i for i, cell_id in enumerate(raw_ids)}
        take = np.array([lookup[cell_id] for cell_id in cell_ids], dtype=int)
        counts = counts[take]

    summary = json.loads((gw_dir / "summary.json").read_text())
    return {
        "condition": cond,
        "model": model_name,
        "model_label": meta["label"],
        "cell_ids": cell_ids,
        "day": day,
        "major": major,
        "umap": umap,
        "counts": counts,
        "gene_names": gene_names,
        "scores": np.load(gw_dir / "bridge_diffused.npy").astype(float),
        "is_gateway": np.load(gw_dir / "is_gateway.npy").astype(bool),
        "summary": summary,
        "threshold": float(summary["threshold"]),
    }


def compute_positive_zone_metrics(payload: dict[str, object]) -> dict[str, object]:
    """Size of the positive-score zone and of the top-percentile gateway set, and the bell/valley genes of the zone
    weighted by the smoothed gateway score against up to 5,000 sampled non-gateway MET and iPSC cells."""
    counts, gene_names = filter_genes(payload["counts"], payload["gene_names"])
    log_counts = log1p_sparse(counts)

    positive_mask = np.asarray(payload["scores"]) > 0
    zone_idx = np.flatnonzero(positive_mask)
    weights = np.asarray(payload["scores"])[zone_idx]

    met_idx = sample_reference((np.asarray(payload["major"]) == "MET") & (~np.asarray(payload["is_gateway"])))
    ips_idx = sample_reference((np.asarray(payload["major"]) == "IPS") & (~np.asarray(payload["is_gateway"])))

    zone_mean, zone_var, eff_n = weighted_mean_var(log_counts[zone_idx], weights)
    mean_met, var_met = sparse_mean_var(log_counts[met_idx])
    mean_ips, var_ips = sparse_mean_var(log_counts[ips_idx])

    bell_df, valley_df, _ = classify_soft(
        gene_names,
        zone_mean,
        zone_var,
        eff_n,
        mean_met,
        var_met,
        len(met_idx),
        mean_ips,
        var_ips,
        len(ips_idx),
    )
    return {
        "n_positive_score": int(positive_mask.sum()),
        "n_hard_gateway": int(np.asarray(payload["is_gateway"]).sum()),
        "n_hard_bell": int(payload["summary"]["n_bell"]),
        "n_soft_bell": int(len(bell_df)),
        "n_soft_valley": int(len(valley_df)),
        "effective_n": float(eff_n),
        "top_hard_bell": list(payload["summary"].get("top_bell", [])),
        "top_soft_bell": bell_df["gene"].head(12).tolist(),
    }


def build_payloads() -> dict[str, dict[str, dict[str, object]]]:
    out: dict[str, dict[str, dict[str, object]]] = {}
    for cond in CONDS:
        out[cond] = {}
        for model_name in ("bmi_scvi", "scvi"):
            payload = load_model_condition(cond, model_name)
            payload["metrics"] = compute_positive_zone_metrics(payload)
            out[cond][model_name] = payload
    return out


def write_outputs(payloads: dict[str, dict[str, dict[str, object]]]) -> None:
    """Write the metrics table (one row per condition and model) and the same values as json."""
    derived_dir = P.out("original_analysis/wot") / "results" / "derived"
    derived_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    manifest = {
        "uses_archived_scvi_scores": False,
        "comparison": "BMI-scVI WOT run versus scVI WOT run (original analysis).",
        "soft_definition": "Full positive-score transition zone (bridge_diffused > 0) weighted by diffused gateway score. This differs from the soft-core analysis, which uses the top 5% of the positive-score zone.",
        "conditions": {},
    }
    for cond in CONDS:
        manifest["conditions"][cond] = {}
        for model_name in ("bmi_scvi", "scvi"):
            metrics = payloads[cond][model_name]["metrics"]
            manifest["conditions"][cond][model_name] = metrics
            rows.append(
                {
                    "condition": cond,
                    "model": model_name,
                    "model_label": MODEL_META[model_name]["label"],
                    **metrics,
                }
            )

    pd.DataFrame(rows).to_csv(derived_dir / "ed17_scvi_vs_bmiscvi_metrics.csv", index=False)
    with (derived_dir / "ed17_scvi_vs_bmiscvi_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    print("Saved:", derived_dir / "ed17_scvi_vs_bmiscvi_metrics.csv")


def main() -> None:
    payloads = build_payloads()
    write_outputs(payloads)


if __name__ == "__main__":
    main()
