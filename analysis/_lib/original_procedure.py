"""The top-percentile gateway procedure of the original analysis, used as a comparison arm.

Smoothed score (personalised PageRank of the neighbour pulls), cells above a percentile, and a
same-data Mann-Whitney test of gateway cells against the flanks. The two-stage
workflow is in ``core``; this module is used only where an analysis compares against the top-percentile procedure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests


@dataclass
class GatewayRunConfig:
    """Settings of the original procedure (one boundary fate_a | fate_b of one embedding). ``percentile``:
    cells above this percentile of the smoothed score are gateway cells; ``lfc_threshold`` is a
    difference of mean log1p counts (natural log); ``max_ref_for_de``: flank cells subsampled for the test."""

    dataset_name: str
    embedding_path: Path
    result_root: Path
    celltype_column: str = "wot_fine"
    latent_key: str = "X_bmi_joint"
    fate_a: str = "MET"
    fate_b: str = "IPS"
    knn_k_fate_pulls: int = 30
    diffusion_k: int = 30
    diffusion_alpha: float = 0.5
    diffusion_steps: int = 3
    percentile: float = 99.95
    lfc_threshold: float = 0.25
    fdr_alpha: float = 0.05
    min_pct_expressed: float = 0.05
    min_variance: float = 0.01
    max_ref_for_de: int = 5000
    n_jobs: int = -1


def load_embeddings(cfg: GatewayRunConfig):
    adata = ad.read_h5ad(cfg.embedding_path)
    X_latent = np.asarray(adata.obsm[cfg.latent_key])
    cell_types = adata.obs[cfg.celltype_column].astype(str).to_numpy()
    return adata, X_latent, cell_types


def compute_knn_fate_pulls(X_latent: np.ndarray, cell_types: np.ndarray, fates: list[str], k: int, n_jobs: int = -1) -> pd.DataFrame:
    """Fraction of each cell's k nearest neighbours carrying each fate label (column ``pull_<fate>``).
    The first returned neighbour is taken to be the cell itself and dropped."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=n_jobs)
    nn.fit(X_latent)
    _, indices = nn.kneighbors(X_latent)
    indices = indices[:, 1:]

    pulls = {}
    for fate in fates:
        fate_bool = (cell_types == fate).astype(np.float32)
        pulls[f"pull_{fate}"] = fate_bool[indices].mean(axis=1)
    out = pd.DataFrame(pulls)
    out["cell_type"] = cell_types
    return out


def build_diffusion_matrix(X_latent: np.ndarray, k: int = 30, n_jobs: int = -1) -> sparse.csr_matrix:
    """Row-stochastic kNN transition matrix (n x n) with weights 1 / (d + 1e-6), self excluded."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=n_jobs)
    nn.fit(X_latent)
    distances, indices = nn.kneighbors(X_latent)
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    weights = 1.0 / (distances + 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(X_latent.shape[0]), k)
    cols = indices.ravel()
    data = weights.ravel()
    return sparse.csr_matrix((data, (rows, cols)), shape=(X_latent.shape[0], X_latent.shape[0]))


def ppr_diffuse(s0: np.ndarray, P: sparse.csr_matrix, alpha: float = 0.5, steps: int = 3) -> np.ndarray:
    s = s0.copy()
    for _ in range(steps):
        s = (1.0 - alpha) * s0 + alpha * P.dot(s)
    return s


def compute_gateway_cells(
    pull_df: pd.DataFrame,
    P: sparse.csr_matrix,
    cfg: GatewayRunConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Gateway cells: PPR-smoothed min(pull_A, pull_B) above its ``cfg.percentile`` percentile.
    Returns (boolean gateway mask, smoothed score, threshold)."""
    bridge_raw = np.minimum(
        pull_df[f"pull_{cfg.fate_a}"].to_numpy(),
        pull_df[f"pull_{cfg.fate_b}"].to_numpy(),
    )
    bridge_diffused = ppr_diffuse(bridge_raw, P, cfg.diffusion_alpha, cfg.diffusion_steps)
    threshold = np.percentile(bridge_diffused, cfg.percentile)
    is_gateway = bridge_diffused > threshold
    return is_gateway, bridge_diffused, float(threshold)


def get_reference_masks(
    cell_types: np.ndarray,
    is_gateway: np.ndarray,
    cfg: GatewayRunConfig,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Flank reference masks: non-gateway cells labelled fate_a / fate_b, each subsampled to at most
    ``cfg.max_ref_for_de`` cells (seed 42)."""
    rng = np.random.default_rng(seed)
    ref_a = (cell_types == cfg.fate_a) & (~is_gateway)
    ref_b = (cell_types == cfg.fate_b) & (~is_gateway)
    for ref in [ref_a, ref_b]:
        if int(ref.sum()) > cfg.max_ref_for_de:
            idx = np.where(ref)[0]
            keep = rng.choice(idx, cfg.max_ref_for_de, replace=False)
            ref[:] = False
            ref[keep] = True
    return ref_a, ref_b


def filter_genes(adata: ad.AnnData, combined_mask: np.ndarray, min_pct: float, min_var: float):
    X = adata.layers.get("counts", adata.X)[combined_mask]
    if sparse.issparse(X):
        X = X.toarray()
    pct = (X > 0).mean(axis=0)
    var = np.log1p(X).var(axis=0)
    gene_mask = (pct >= min_pct) & (var >= min_var)
    return gene_mask, adata.var_names[gene_mask].to_numpy()


def run_de(
    adata: ad.AnnData,
    gene_mask: np.ndarray,
    gene_names: np.ndarray,
    is_gateway: np.ndarray,
    ref_a: np.ndarray,
    ref_b: np.ndarray,
) -> pd.DataFrame:
    """Same-data test of gateway cells against each flank: two-sided Mann-Whitney on counts per gene,
    BH per contrast; lfc = difference of mean log1p counts. One row per gene."""
    combined = is_gateway | ref_a | ref_b
    X = adata.layers.get("counts", adata.X)[combined][:, gene_mask]
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)

    gw_sub = is_gateway[combined]
    a_sub = ref_a[combined]
    b_sub = ref_b[combined]

    X_gw = X[gw_sub]
    X_a = X[a_sub]
    X_b = X[b_sub]

    rows = []
    for gi, gene in enumerate(gene_names):
        gw = X_gw[:, gi].astype(float)
        a = X_a[:, gi].astype(float)
        b = X_b[:, gi].astype(float)

        mg = np.log1p(gw).mean()
        ma = np.log1p(a).mean()
        mb = np.log1p(b).mean()

        try:
            _, pa = mannwhitneyu(gw, a, alternative="two-sided")
        except Exception:
            pa = 1.0
        try:
            _, pb = mannwhitneyu(gw, b, alternative="two-sided")
        except Exception:
            pb = 1.0

        rows.append(
            {
                "gene": gene,
                "lfc_vs_A": mg - ma,
                "lfc_vs_B": mg - mb,
                "pval_vs_A": pa,
                "pval_vs_B": pb,
                "mean_gateway": mg,
                "mean_A": ma,
                "mean_B": mb,
            }
        )
    de = pd.DataFrame(rows)
    de["qval_vs_A"] = multipletests(de["pval_vs_A"], method="fdr_bh")[1]
    de["qval_vs_B"] = multipletests(de["pval_vs_B"], method="fdr_bh")[1]
    return de


def classify_bell_valley(de_df: pd.DataFrame, lfc: float, fdr: float):
    """Bell genes (above both flanks by > lfc, q < fdr in both contrasts) and valley genes (below both),
    each sorted by mean absolute lfc. Returns (bell DataFrame, valley DataFrame)."""
    bell_mask = (
        (de_df["lfc_vs_A"] > lfc)
        & (de_df["lfc_vs_B"] > lfc)
        & (de_df["qval_vs_A"] < fdr)
        & (de_df["qval_vs_B"] < fdr)
    )
    valley_mask = (
        (de_df["lfc_vs_A"] < -lfc)
        & (de_df["lfc_vs_B"] < -lfc)
        & (de_df["qval_vs_A"] < fdr)
        & (de_df["qval_vs_B"] < fdr)
    )
    bell = de_df.loc[bell_mask].copy()
    bell["amplitude"] = (bell["lfc_vs_A"].abs() + bell["lfc_vs_B"].abs()) / 2
    bell = bell.sort_values("amplitude", ascending=False)

    valley = de_df.loc[valley_mask].copy()
    valley["amplitude"] = (valley["lfc_vs_A"].abs() + valley["lfc_vs_B"].abs()) / 2
    valley = valley.sort_values("amplitude", ascending=False)
    return bell, valley


def run_gateway_analysis(cfg: GatewayRunConfig, force: bool = False) -> dict[str, object]:
    """Run the full original procedure for one boundary and write its tables under
    <result_root>/<dataset>/<A>_<B>/ (reused unless ``force``). Returns the summary dict."""
    pair_root = cfg.result_root / cfg.dataset_name / f"{cfg.fate_a}_{cfg.fate_b}"
    pair_root.mkdir(parents=True, exist_ok=True)
    summary_path = pair_root / "summary.json"

    if summary_path.exists() and not force:
        print(f"[gateway] Reusing existing results: {summary_path}")
        return json.loads(summary_path.read_text())

    print(f"[gateway] Running {cfg.dataset_name}: {cfg.fate_a} -> {cfg.fate_b}")
    adata, X_latent, cell_types = load_embeddings(cfg)
    pull_df = compute_knn_fate_pulls(X_latent, cell_types, [cfg.fate_a, cfg.fate_b], cfg.knn_k_fate_pulls)
    P = build_diffusion_matrix(X_latent, cfg.diffusion_k)
    is_gateway, bridge_diffused, threshold = compute_gateway_cells(pull_df, P, cfg)
    ref_a, ref_b = get_reference_masks(cell_types, is_gateway, cfg)
    gene_mask, gene_names = filter_genes(adata, is_gateway | ref_a | ref_b, cfg.min_pct_expressed, cfg.min_variance)
    de_df = run_de(adata, gene_mask, gene_names, is_gateway, ref_a, ref_b)
    bell_df, valley_df = classify_bell_valley(de_df, cfg.lfc_threshold, cfg.fdr_alpha)

    pull_df.to_csv(pair_root / "pull_data.csv", index=False)
    de_df.to_csv(pair_root / "all_genes_de.csv", index=False)
    bell_df.to_csv(pair_root / "bell_genes.csv", index=False)
    valley_df.to_csv(pair_root / "valley_genes.csv", index=False)
    np.save(pair_root / "is_gateway.npy", is_gateway)
    np.save(pair_root / "bridge_diffused.npy", bridge_diffused)

    gateway_cells = pd.DataFrame(
        {
            "barcode": adata.obs_names[is_gateway].to_numpy(),
            "cell_idx": np.where(is_gateway)[0],
            "bridge_score": bridge_diffused[is_gateway],
        }
    )
    gateway_cells.to_csv(pair_root / "gateway_cells.csv", index=False)

    summary = {
        "dataset_name": cfg.dataset_name,
        "pair": f"{cfg.fate_a}_{cfg.fate_b}",
        "n_cells": int(adata.n_obs),
        "n_gateway": int(is_gateway.sum()),
        "n_bell": int(len(bell_df)),
        "n_valley": int(len(valley_df)),
        "threshold": threshold,
        "top_bell": bell_df["gene"].head(12).tolist(),
        "top_valley": valley_df["gene"].head(12).tolist(),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary
