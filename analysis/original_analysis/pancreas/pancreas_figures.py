#!/usr/bin/env python3
"""Pancreas hilltop tables of the original analysis (Fig. 9a-h; Methods "Hilltop analyses" and the pancreas hilltop
classifier in "Classifiers"). Run through build_pancreas_derived_tables.py.

Writes to <work_dir>/original_analysis/pancreas/results/derived/pancreas/:
  hilltop_threshold_sweep.csv, hilltop_cells_95.csv, hilltop_null_95.npy   compute_hilltop_analysis (Fig. 9a,b,d-f)
  hilltop_classifier_projection.csv, hilltop_classifier_metrics.json       compute_classifier_projection (Fig. 9a,g,h)
  hilltop_fate_bias_table.csv                                              compute_fate_bias_table (Fig. 9d-f)
  hilltop_tf_correlations.csv                                              compute_tf_correlations (Fig. 9c-f)
  hilltop_threshold_robustness.csv                                         compute_threshold_robustness
The figure scripts read them through figures/pancreas_common.py (V1_DER): figures/fig10_pancreas_hilltop.py (Fig. 9a-h)
and the scripts of the hilltop permutation support and threshold robustness that the pancreas Results report
(figures/ed7_pancreas_hilltop_permutation.py, figures/ed8_pancreas_hilltop.py; figures not shown in the paper).
Inputs (archive of the original analysis under original_root, read-only): analysis/exp/pancreas/results/ (stage
manifest, inputs/pancreas_full.h5ad, pancreas/trained/embeddings.h5ad, gateway/pancreas/<pair>/ with the smoothed
gateway score bridge_diffused.npy and the top-percentile gateway set is_gateway.npy of each pair).

Two percentile levels are used. The hilltop is the overlap of the cells above the 95th percentile of the smoothed
gateway score of the Pre-endocrine-Alpha and Pre-endocrine-Beta pairs, within the endocrine corridor. The classifier
is trained on the stored top-percentile gateway sets (is_gateway.npy, the 99th percentile; 18 Alpha-labelled and
21 Beta-labelled exit cells).

Only the functions that compute these tables are kept from the original module, in their original order;
compute_classifier_projection also records training membership (in_training) and the hilltop P(Alpha) means outside
the 39-cell training set. The other tables of that module (mixture controls, cell-cycle tables,
hilltop-vs-Pre-endocrine DE, E14.5 comparison) and the figure rendering are not part of the paper and are left out.
The loaders also accept an E14.5 stage (kind="e14"); only E15.5 is used.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# inputs: archive of the original analysis (analysis/exp/pancreas/results); outputs: P.out("original_analysis/pancreas").
# BMI_PANCREAS_RESULTS_ROOT and BMI_PANCREAS_FIGURES_ROOT are optional overrides kept from the original module;
# FIGURES_ROOT is not written by the kept functions.
EXP_ROOT = P.original("analysis/exp/pancreas")
OUT_ROOT = P.out("original_analysis/pancreas")
BMI_PAPER_ROOT = EXP_ROOT.parents[1]
RESULTS_ROOT = Path(os.environ.get("BMI_PANCREAS_RESULTS_ROOT", EXP_ROOT / "results"))
FIGURES_ROOT = Path(os.environ.get("BMI_PANCREAS_FIGURES_ROOT", OUT_ROOT / "figures"))

FATE_PULL_K = 30  # neighbours of the fate pull q_A(i) (k = 30, Methods "Hilltop analyses")
THRESHOLD_SWEEP = [93, 94, 95, 96, 97]  # percentiles of the smoothed gateway score; 95 defines the hilltop
DEFAULT_N_PERM = 100000  # size-matched null overlaps drawn per percentile
SEED = 42

ALPHA_PAIR_CANDIDATES = ["Pre-endocrine_Alpha"]
BETA_PAIR_CANDIDATES = ["Pre-endocrine_Beta"]

# regulators correlated with the fate bias (Fig. 9c): alpha-lineage, beta-lineage and lineage-neutral genes
HILLTOP_TF_GROUPS = {
    "alpha": ["Arx", "Irx2", "Irx1"],
    "beta": ["Pdx1", "Mafb", "Nkx6-1"],
    "neutral": ["Gch1", "Id2", "Pax6", "Fev"],
}


@dataclass
class PairResult:
    """Stored outputs of one gateway pair of the original analysis (gateway/pancreas/<A>_<B>/).

    gateway_mask is the stored top-percentile gateway set (is_gateway.npy); bridge_diffused is the smoothed gateway
    score of every cell, in the cell order of the embedding.
    """

    name: str
    fate_a: str
    fate_b: str
    root: Path
    summary: dict[str, object]
    de: pd.DataFrame
    bell: pd.DataFrame
    valley: pd.DataFrame
    gateway_mask: np.ndarray
    bridge_diffused: np.ndarray


@dataclass
class PancreasBundle:
    """One pancreas stage: counts (adata_full), embedding (adata_embed, latent X_bmi_joint), labels, cell-cycle
    scores and the gateway pairs, all aligned to the cell order of the embedding."""

    kind: str
    stage_name: str
    manifest_path: Path
    manifest: dict[str, object]
    source_path: Path
    embedding_path: Path
    figures_root: Path
    derived_root: Path
    gateway_root: Path
    adata_full: ad.AnnData
    adata_embed: ad.AnnData
    cell_ids: np.ndarray
    cell_types: np.ndarray
    umap: np.ndarray
    latent: np.ndarray
    s_score: np.ndarray
    g2m_score: np.ndarray
    phase: np.ndarray
    pairs: dict[str, PairResult]


def is_local_path(path: Path | None) -> bool:
    """True when ``path`` lies inside the archive's analysis/ folder (paths recorded in the manifests on the original
    machine are ignored otherwise)."""
    if path is None:
        return False
    try:
        path = path.resolve()
    except FileNotFoundError:
        path = path.expanduser()
    return BMI_PAPER_ROOT.resolve() == path or BMI_PAPER_ROOT.resolve() in path.parents


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def _candidate_manifests(kind: str) -> list[Path]:
    if kind == "e15":
        return [RESULTS_ROOT / "pancreas_stage_manifest.json"]
    matches = [
        path
        for path in RESULTS_ROOT.rglob("*.json")
        if "manifest" in path.name.lower() and "e14" in path.name.lower()
    ]
    preferred = sorted([path for path in matches if "stage_manifest" in path.name.lower()])
    if preferred:
        return preferred
    return sorted(matches)


def resolve_manifest(kind: str) -> Path:
    """Stage manifest of the original run (E15.5: results/pancreas_stage_manifest.json)."""
    candidates = _candidate_manifests(kind)
    for path in candidates:
        if path.exists():
            return path
    if kind == "e15":
        raise FileNotFoundError(f"Missing local pancreas manifest: {RESULTS_ROOT / 'pancreas_stage_manifest.json'}")
    raise FileNotFoundError(
        "Missing local E14 pancreas manifest under "
        f"{RESULTS_ROOT}. Expected a filename containing both 'e14' and 'manifest'."
    )


def resolve_local_source_path(manifest: dict[str, object], kind: str) -> Path:
    """Count matrix of the stage (E15.5: results/inputs/pancreas_full.h5ad)."""
    inputs_root = RESULTS_ROOT / "inputs"
    stage_name = str(manifest.get("stage", "pancreas"))
    local_candidates: list[Path] = []
    if kind == "e15":
        local_candidates.append(inputs_root / "pancreas_full.h5ad")
    else:
        local_candidates.extend(sorted(inputs_root.glob("*e14*.h5ad")))
        local_candidates.extend(sorted(RESULTS_ROOT.glob("*e14*.h5ad")))
    source_info = manifest.get("source_info", {})
    source_path = source_info.get("source_path")
    if source_path:
        candidate = Path(str(source_path))
        if is_local_path(candidate):
            local_candidates.append(candidate)
    for path in local_candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing local source h5ad for {stage_name} under {inputs_root}")


def resolve_local_embedding_path(manifest: dict[str, object]) -> Path:
    """Trained BMI-scVI embedding of the stage (results/<stage>/trained/embeddings.h5ad)."""
    stage_name = str(manifest.get("stage", "pancreas"))
    training = manifest.get("training", {})
    local_candidates: list[Path] = []
    emb_from_manifest = training.get("embedding_path")
    if emb_from_manifest:
        candidate = Path(str(emb_from_manifest))
        if is_local_path(candidate):
            local_candidates.append(candidate)
    local_candidates.append(RESULTS_ROOT / stage_name / "trained" / "embeddings.h5ad")
    for path in local_candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Missing local embeddings. Expected a trained rerun under "
        f"{RESULTS_ROOT / stage_name / 'trained' / 'embeddings.h5ad'}"
    )


def resolve_umap_key(adata: ad.AnnData) -> str:
    for key in ("X_umap_bmi", "X_umap", "X_umap_scvi"):
        if key in adata.obsm:
            return key
    for key in adata.obsm_keys():
        if "umap" in key.lower():
            return key
    raise KeyError("No UMAP coordinates found in local embeddings.")


def resolve_celltype_column(adata: ad.AnnData) -> str:
    for column in ("clusters", "clusters_coarse", "cell_type"):
        if column in adata.obs.columns:
            return column
    raise KeyError("No usable cell-type column found in local pancreas inputs.")


def infer_phase(s_score: np.ndarray, g2m_score: np.ndarray) -> np.ndarray:
    phase = np.full(s_score.shape[0], "G1", dtype=object)
    phase[(s_score > 0) & (s_score >= g2m_score)] = "S"
    phase[(g2m_score > 0) & (g2m_score > s_score)] = "G2M"
    return phase.astype(str)


def _gateway_barcodes(gateway_csv: Path) -> list[str]:
    df = pd.read_csv(gateway_csv)
    for column in ("barcode", "cell_id", "index", "Unnamed: 0"):
        if column in df.columns:
            return df[column].astype(str).tolist()
    if df.index.name is not None:
        return df.index.astype(str).tolist()
    if df.shape[1] > 0:
        return df.iloc[:, 0].astype(str).tolist()
    return []


def load_pair_result(name: str, root: Path, manifest_pairs: dict[str, dict[str, object]], cell_ids: np.ndarray) -> PairResult:
    """Read the stored outputs of one pair folder; missing files fall back to the manifest summary, the gateway-cell
    list or zeros."""
    summary = {}
    if (root / "summary.json").exists():
        summary = _load_json(root / "summary.json")
    elif name in manifest_pairs:
        summary = manifest_pairs[name].copy()
    de = pd.read_csv(root / "all_genes_de.csv") if (root / "all_genes_de.csv").exists() else pd.DataFrame()
    bell = pd.read_csv(root / "bell_genes.csv") if (root / "bell_genes.csv").exists() else pd.DataFrame()
    valley = pd.read_csv(root / "valley_genes.csv") if (root / "valley_genes.csv").exists() else pd.DataFrame()

    if (root / "is_gateway.npy").exists():
        gateway_mask = np.load(root / "is_gateway.npy").astype(bool)
    else:
        gateway_mask = np.isin(cell_ids, _gateway_barcodes(root / "gateway_cells.csv")) if (root / "gateway_cells.csv").exists() else np.zeros(cell_ids.shape[0], dtype=bool)
    if (root / "bridge_diffused.npy").exists():
        bridge_diffused = np.load(root / "bridge_diffused.npy").astype(float)
    elif (root / "gateway_cells.csv").exists() and "bridge_score" in pd.read_csv(root / "gateway_cells.csv", nrows=1).columns:
        bridge_diffused = np.zeros(cell_ids.shape[0], dtype=float)
        df = pd.read_csv(root / "gateway_cells.csv")
        if "cell_idx" in df.columns and "bridge_score" in df.columns:
            bridge_diffused[df["cell_idx"].to_numpy(dtype=int)] = df["bridge_score"].to_numpy(dtype=float)
    else:
        bridge_diffused = np.zeros(cell_ids.shape[0], dtype=float)

    fate_a = str(summary.get("pair", name)).split("_", 1)[0]
    fate_b = str(summary.get("pair", name)).split("_", 1)[1] if "_" in str(summary.get("pair", name)) else ""
    return PairResult(
        name=name,
        fate_a=str(summary.get("fate_a", fate_a)),
        fate_b=str(summary.get("fate_b", fate_b)),
        root=root,
        summary=summary,
        de=de,
        bell=bell,
        valley=valley,
        gateway_mask=gateway_mask,
        bridge_diffused=bridge_diffused,
    )


def load_pancreas_bundle(kind: str = "e15") -> PancreasBundle:
    """Load counts, embedding, labels and every gateway pair of one stage; creates the derived-table folder."""
    manifest_path = resolve_manifest(kind)
    manifest = _load_json(manifest_path)
    stage_name = str(manifest.get("stage", "pancreas"))
    source_path = resolve_local_source_path(manifest, kind)
    embedding_path = resolve_local_embedding_path(manifest)
    gateway_root = RESULTS_ROOT / "gateway" / stage_name
    derived_root = OUT_ROOT / "results" / "derived" / stage_name
    derived_root.mkdir(parents=True, exist_ok=True)

    adata_full = ad.read_h5ad(source_path)
    adata_embed = ad.read_h5ad(embedding_path)
    common = adata_embed.obs_names.intersection(adata_full.obs_names)
    if len(common) != adata_embed.n_obs:
        adata_embed = adata_embed[common].copy()
    # counts are reordered to the embedding; the stored per-pair arrays (is_gateway.npy, bridge_diffused.npy) follow
    # the embedding's cell order
    adata_full = adata_full[adata_embed.obs_names].copy()

    celltype_column = resolve_celltype_column(adata_full)
    umap_key = resolve_umap_key(adata_embed)
    if "X_bmi_joint" not in adata_embed.obsm:
        raise KeyError("Local pancreas embeddings are missing X_bmi_joint.")

    manifest_pairs: dict[str, dict[str, object]] = {}
    gateway_manifest = manifest.get("gateway", {})
    for pair in gateway_manifest.get("pairs", []):
        summary = pair.get("summary", {})
        if isinstance(summary, dict) and "pair" in summary:
            manifest_pairs[str(summary["pair"])] = summary

    pairs: dict[str, PairResult] = {}
    if gateway_root.exists():
        for path in sorted(p for p in gateway_root.iterdir() if p.is_dir()):
            pair_name = path.name
            pairs[pair_name] = load_pair_result(pair_name, path, manifest_pairs, adata_embed.obs_names.to_numpy(dtype=str))

    s_score = adata_full.obs["S_score"].to_numpy(dtype=float) if "S_score" in adata_full.obs.columns else np.zeros(adata_full.n_obs, dtype=float)
    g2m_score = adata_full.obs["G2M_score"].to_numpy(dtype=float) if "G2M_score" in adata_full.obs.columns else np.zeros(adata_full.n_obs, dtype=float)

    return PancreasBundle(
        kind=kind,
        stage_name=stage_name,
        manifest_path=manifest_path,
        manifest=manifest,
        source_path=source_path,
        embedding_path=embedding_path,
        figures_root=FIGURES_ROOT,
        derived_root=derived_root,
        gateway_root=gateway_root,
        adata_full=adata_full,
        adata_embed=adata_embed,
        cell_ids=adata_embed.obs_names.to_numpy(dtype=str),
        cell_types=adata_full.obs[celltype_column].astype(str).to_numpy(),
        umap=np.asarray(adata_embed.obsm[umap_key]),
        latent=np.asarray(adata_embed.obsm["X_bmi_joint"]),
        s_score=s_score,
        g2m_score=g2m_score,
        phase=infer_phase(s_score, g2m_score),
        pairs=pairs,
    )


def resolve_pair(bundle: PancreasBundle, candidates: Sequence[str]) -> PairResult:
    for candidate in candidates:
        if candidate in bundle.pairs:
            return bundle.pairs[candidate]
    available = ", ".join(sorted(bundle.pairs))
    raise KeyError(f"Missing local pair result. Tried {list(candidates)}. Available local pairs: {available}")


def counts_matrix(adata: ad.AnnData):
    return adata.layers["counts"] if "counts" in adata.layers else adata.X


def expression_matrix(adata: ad.AnnData, genes: Sequence[str], mask: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """log1p of the raw counts (no library-size normalization) of the genes present, for the cells in ``mask``."""
    var_names = pd.Index(adata.var_names.astype(str))
    keep = [gene for gene in genes if gene in var_names]
    if not keep:
        return np.zeros((adata.n_obs if mask is None else int(mask.sum()), 0), dtype=float), []
    idx = var_names.get_indexer(keep)
    X = counts_matrix(adata)
    if mask is not None:
        X = X[mask]
    X = X[:, idx]
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    return np.log1p(X), keep



def compute_fate_pulls(bundle: PancreasBundle, fates: Sequence[str]) -> pd.DataFrame:
    """Fate pull of every cell: share of each fate label among its k = 30 nearest neighbours (self excluded) in the
    BMI-scVI latent space."""
    nbrs = NearestNeighbors(n_neighbors=FATE_PULL_K + 1, metric="euclidean")
    nbrs.fit(bundle.latent)
    _, indices = nbrs.kneighbors(bundle.latent)
    indices = indices[:, 1:]
    rows: dict[str, np.ndarray] = {}
    for fate in fates:
        rows[f"pull_{fate}"] = (bundle.cell_types[indices] == fate).mean(axis=1)
    out = pd.DataFrame(rows, index=bundle.cell_ids)
    out["cell_type"] = bundle.cell_types
    return out


def compute_hilltop_analysis(bundle: PancreasBundle, force: bool = False) -> dict[str, object]:
    """Overlap of the alpha-exit and beta-exit sets at the 93rd-97th percentiles and its size-matched null.

    At each percentile, the alpha-exit (beta-exit) set is the cells above that percentile of the smoothed gateway
    score of the Pre-endocrine-Alpha (Pre-endocrine-Beta) pair, restricted to the endocrine corridor (Pre-endocrine,
    Alpha and Beta cells; the percentile itself is taken over all cells). The overlap is compared with hypergeometric
    draws of a beta-sized set from the corridor (100,000 draws) and with the exact hypergeometric tail. The overlap
    at the 95th percentile defines the hilltop cells.
    """
    sweep_path = bundle.derived_root / "hilltop_threshold_sweep.csv"
    cells_path = bundle.derived_root / "hilltop_cells_95.csv"
    null_path = bundle.derived_root / "hilltop_null_95.npy"
    if sweep_path.exists() and cells_path.exists() and null_path.exists() and not force:
        sweep = pd.read_csv(sweep_path)
        hilltop_cells = pd.read_csv(cells_path)
        null_counts = np.load(null_path)
        return {"sweep": sweep, "hilltop_cells": hilltop_cells, "null_counts": null_counts}

    alpha_pair = resolve_pair(bundle, ALPHA_PAIR_CANDIDATES)
    beta_pair = resolve_pair(bundle, BETA_PAIR_CANDIDATES)
    corridor_mask = np.isin(bundle.cell_types, ["Pre-endocrine", "Alpha", "Beta"])
    corridor_n = int(corridor_mask.sum())

    rng = np.random.default_rng(SEED)
    rows = []
    hilltop_mask = np.zeros(bundle.adata_full.n_obs, dtype=bool)
    hilltop_null = np.array([], dtype=int)
    for percentile in THRESHOLD_SWEEP:
        thr_alpha = float(np.percentile(alpha_pair.bridge_diffused, percentile))
        thr_beta = float(np.percentile(beta_pair.bridge_diffused, percentile))
        alpha_core = (alpha_pair.bridge_diffused > thr_alpha) & corridor_mask
        beta_core = (beta_pair.bridge_diffused > thr_beta) & corridor_mask
        observed_overlap = int(np.sum(alpha_core & beta_core))
        n_alpha = int(alpha_core.sum())
        n_beta = int(beta_core.sum())
        union = int(np.sum(alpha_core | beta_core))
        observed_jaccard = observed_overlap / union if union else 0.0
        null_counts = rng.hypergeometric(ngood=n_alpha, nbad=max(corridor_n - n_alpha, 0), nsample=n_beta, size=DEFAULT_N_PERM)
        expected_overlap = float(null_counts.mean())
        expected_jaccard = float((null_counts / np.maximum(n_alpha + n_beta - null_counts, 1)).mean())
        enrichment = observed_overlap / expected_overlap if expected_overlap > 0 else float("nan")
        p_perm = float((null_counts >= observed_overlap).mean())
        p_hyper = float(hypergeom.sf(observed_overlap - 1, corridor_n, n_alpha, n_beta))
        rows.append(
            {
                "percentile": percentile,
                "threshold_alpha": thr_alpha,
                "threshold_beta": thr_beta,
                "n_alpha_core": n_alpha,
                "n_beta_core": n_beta,
                "observed_overlap": observed_overlap,
                "observed_jaccard": observed_jaccard,
                "null_mean_overlap": expected_overlap,
                "null_sd_overlap": float(null_counts.std(ddof=1)),
                "null_mean_jaccard": expected_jaccard,
                "enrichment_over_null": enrichment,
                "permutation_p": p_perm,
                "hypergeom_p": p_hyper,
            }
        )
        if percentile == 95:
            hilltop_mask = alpha_core & beta_core
            hilltop_null = null_counts.astype(int)

    sweep = pd.DataFrame(rows)
    hilltop_cells = pd.DataFrame({"barcode": bundle.cell_ids[hilltop_mask], "cell_type": bundle.cell_types[hilltop_mask]})
    sweep.to_csv(sweep_path, index=False)
    hilltop_cells.to_csv(cells_path, index=False)
    np.save(null_path, hilltop_null)
    return {"sweep": sweep, "hilltop_cells": hilltop_cells, "null_counts": hilltop_null}


def default_hilltop_mask(bundle: PancreasBundle, force: bool = False) -> np.ndarray:
    """Boolean mask of the hilltop cells (95th-percentile overlap) in the cell order of the bundle."""
    hilltop = compute_hilltop_analysis(bundle, force=force)["hilltop_cells"]
    return np.isin(bundle.cell_ids, hilltop["barcode"].astype(str).to_numpy())


def compute_classifier_projection(bundle: PancreasBundle, force: bool = False) -> dict[str, object]:
    """Alpha-versus-Beta classifier trained on exit cells only and applied to every cell (Fig. 9g,h).

    Training cells: the Alpha-labelled cells of the stored Pre-endocrine-Alpha gateway set and the Beta-labelled
    cells of the stored Pre-endocrine-Beta gateway set (top-percentile sets, is_gateway.npy). Features: log1p counts
    of the genes detected in at least 5% of the training cells (no fate-bias input). Accuracy from stratified
    5-fold cross-validation; P(Alpha) for all cells from the model refitted on all training cells.
    """
    proj_path = bundle.derived_root / "hilltop_classifier_projection.csv"
    metrics_path = bundle.derived_root / "hilltop_classifier_metrics.json"
    if proj_path.exists() and metrics_path.exists() and not force:
        return {"projection": pd.read_csv(proj_path), "metrics": _load_json(metrics_path)}

    hilltop_mask = default_hilltop_mask(bundle)
    alpha_pair = resolve_pair(bundle, ALPHA_PAIR_CANDIDATES)
    beta_pair = resolve_pair(bundle, BETA_PAIR_CANDIDATES)
    # stored top-percentile gateway sets (99th percentile), not the 95th-percentile sets of the hilltop
    alpha_exit = alpha_pair.gateway_mask & (bundle.cell_types == "Alpha")
    beta_exit = beta_pair.gateway_mask & (bundle.cell_types == "Beta")
    train_mask = alpha_exit | beta_exit
    y = alpha_exit[train_mask].astype(int)

    X_counts = counts_matrix(bundle.adata_full)[train_mask]
    if sparse.issparse(X_counts):
        X_counts = X_counts.toarray()
    X_counts = np.asarray(X_counts, dtype=float)
    # gene filter on the training cells only: detected in >= 5% of them and not constant
    expressed = (X_counts > 0).mean(axis=0) >= 0.05
    variable = X_counts.var(axis=0) > 1e-8
    keep = expressed & variable
    X_train = np.log1p(X_counts[:, keep])

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_probs = cross_val_predict(model, X_train, y, cv=cv, method="predict_proba")[:, 1]
    cv_accuracy = cross_val_score(model, X_train, y, cv=cv, scoring="accuracy")
    model.fit(X_train, y)

    X_all = counts_matrix(bundle.adata_full)
    X_all = X_all[:, keep]
    if sparse.issparse(X_all):
        X_all = X_all.toarray()
    X_all = np.log1p(np.asarray(X_all, dtype=float))
    p_alpha = model.predict_proba(X_all)[:, 1]

    projection = pd.DataFrame(
        {
            "barcode": bundle.cell_ids,
            "cell_type": bundle.cell_types,
            "is_hilltop": hilltop_mask.astype(int),
            "in_training": train_mask.astype(int),
            "p_alpha": p_alpha,
        }
    )
    # Hilltop means by label over cells outside the 39-cell training set (pancreas Results; Fig. 9h; Methods
    # "Classifiers"). Fig. 9h itself plots all hilltop cells.
    out_of_training = projection[(projection["is_hilltop"] == 1) & (projection["in_training"] == 0)]
    hilltop_oot = {
        str(label): {"n": int(len(grp)), "mean_p_alpha": float(grp["p_alpha"].mean())}
        for label, grp in out_of_training.groupby("cell_type")
    }
    metrics = {
        "n_alpha_exit": int(alpha_exit.sum()),
        "n_beta_exit": int(beta_exit.sum()),
        "n_genes_used": int(keep.sum()),
        "cv_accuracy_mean": float(cv_accuracy.mean()),
        "cv_accuracy_sd": float(cv_accuracy.std(ddof=1)) if len(cv_accuracy) > 1 else 0.0,
        "n_hilltop_in_training": int(((projection["is_hilltop"] == 1) & (projection["in_training"] == 1)).sum()),
        "hilltop_out_of_training": hilltop_oot,
    }
    projection.to_csv(proj_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return {"projection": projection, "metrics": metrics}


def compute_fate_bias_table(bundle: PancreasBundle, force: bool = False) -> pd.DataFrame:
    """Fate bias (pull Alpha minus pull Beta) of the cells in either 95th-percentile exit set (not restricted to the
    corridor), with the hilltop flag (Fig. 9d-f)."""
    path = bundle.derived_root / "hilltop_fate_bias_table.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    hilltop = compute_hilltop_analysis(bundle, force=force)["sweep"]
    row95 = hilltop[hilltop["percentile"] == 95].iloc[0]
    alpha_pair = resolve_pair(bundle, ALPHA_PAIR_CANDIDATES)
    beta_pair = resolve_pair(bundle, BETA_PAIR_CANDIDATES)
    alpha_mask = alpha_pair.bridge_diffused > row95["threshold_alpha"]
    beta_mask = beta_pair.bridge_diffused > row95["threshold_beta"]
    focus_mask = alpha_mask | beta_mask
    pulls = compute_fate_pulls(bundle, ["Alpha", "Beta"])
    out = pd.DataFrame(
        {
            "barcode": bundle.cell_ids[focus_mask],
            "cell_type": bundle.cell_types[focus_mask],
            "fate_bias": pulls.loc[focus_mask, "pull_Alpha"].to_numpy() - pulls.loc[focus_mask, "pull_Beta"].to_numpy(),
            "is_hilltop": default_hilltop_mask(bundle, force=force)[focus_mask].astype(int),
        }
    )
    out.to_csv(path, index=False)
    return out


def compute_tf_correlations(bundle: PancreasBundle, force: bool = False) -> pd.DataFrame:
    """Spearman correlation of log1p counts of the HILLTOP_TF_GROUPS genes with the fate bias, over the cells of the
    fate-bias table (Fig. 9c-f)."""
    path = bundle.derived_root / "hilltop_tf_correlations.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    bias_df = compute_fate_bias_table(bundle, force=force)
    # bias_df rows are in the bundle's cell order, so the masked expression rows line up with them
    mask = np.isin(bundle.cell_ids, bias_df["barcode"].astype(str).to_numpy())
    rows = []
    for category, genes in HILLTOP_TF_GROUPS.items():
        expr, keep = expression_matrix(bundle.adata_full, genes, mask=mask)
        for col, gene in enumerate(keep):
            rho, pval = spearmanr(bias_df["fate_bias"].to_numpy(), expr[:, col])
            rows.append({"gene": gene, "category": category, "rho": float(rho), "p_value": float(pval)})
    out = pd.DataFrame(rows).sort_values("rho", ascending=False)
    out.to_csv(path, index=False)
    return out


def compute_threshold_robustness(bundle: PancreasBundle, force: bool = False) -> pd.DataFrame:
    """Spearman correlation of Arx, Pdx1 and Gch1 with the fate bias over the cells of either exit set, at each
    percentile of THRESHOLD_SWEEP (hilltop threshold robustness, figures/ed8_pancreas_hilltop.py)."""
    path = bundle.derived_root / "hilltop_threshold_robustness.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    alpha_pair = resolve_pair(bundle, ALPHA_PAIR_CANDIDATES)
    beta_pair = resolve_pair(bundle, BETA_PAIR_CANDIDATES)
    pulls = compute_fate_pulls(bundle, ["Alpha", "Beta"])
    bias = pulls["pull_Alpha"].to_numpy() - pulls["pull_Beta"].to_numpy()
    rows = []
    for percentile in THRESHOLD_SWEEP:
        thr_alpha = np.percentile(alpha_pair.bridge_diffused, percentile)
        thr_beta = np.percentile(beta_pair.bridge_diffused, percentile)
        mask = (alpha_pair.bridge_diffused > thr_alpha) | (beta_pair.bridge_diffused > thr_beta)
        expr, keep = expression_matrix(bundle.adata_full, ["Arx", "Pdx1", "Gch1"], mask=mask)
        for col, gene in enumerate(keep):
            rho, pval = spearmanr(bias[mask], expr[:, col])
            rows.append({"percentile": percentile, "gene": gene, "rho": float(rho), "p_value": float(pval)})
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def build_pancreas_derived_tables(force: bool = False) -> None:
    """Compute the E15.5 hilltop tables (entry point of build_pancreas_derived_tables.py)."""
    # as run, minus the calls of the left-out tables (hilltop mixture, cell cycle, hilltop-vs-Pre-endocrine DE after
    # compute_tf_correlations; boundary mixtures and the E14.5 comparison at the end); each kept function seeds its
    # own RNG, so the kept tables do not depend on the left-out calls
    e15 = load_pancreas_bundle("e15")
    compute_hilltop_analysis(e15, force=force)
    compute_classifier_projection(e15, force=force)
    compute_fate_bias_table(e15, force=force)
    compute_tf_correlations(e15, force=force)
    compute_threshold_robustness(e15, force=force)
