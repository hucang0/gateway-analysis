"""Shared paths, curated gene sets and loaders of the original kidney analysis; only the parts used by
kidney_time_matched.py are kept.

STRESS_GENES and APOPTOSIS_GENES are the kidney stress-response and apoptosis/senescence modules of Methods "Curated
stress and apoptosis/senescence gene sets"; SELECTED_MATCHED_GENES are the genes compared one by one (Extended Data
Fig. 15d shows Jun and Havcr1). Inputs come from the archive under original_root (analysis/exp/kidney/results/:
kidney/trained/embeddings.h5ad with obs and the counts layer; gateway/kidney/<A>_<B>/ with the top-percentile
gateway set); outputs go to <work_dir>/original_analysis/kidney/results/derived/. ensure_dirs also creates the
figures/ and manifests/ folders of the original layout, which the kept script does not fill.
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
# inputs: archive of the original analysis (analysis/exp/kidney/results); outputs: P.out("original_analysis/kidney")
EXP_DIR=P.original("analysis/exp/kidney")
OUT_DIR=P.out("original_analysis/kidney")
RESULTS_DIR=EXP_DIR/'results'
DERIVED_DIR=OUT_DIR/'results'/'derived'
FIGURES_DIR=OUT_DIR/'figures'
MANIFESTS_DIR=OUT_DIR/'manifests'
EMBEDDING_PATH=RESULTS_DIR/'kidney/trained/embeddings.h5ad'
GATEWAY_ROOT = RESULTS_DIR / "gateway" / "kidney"

STRESS_GENES = [
    "Ubc",
    "Ubb",
    "Hsp90aa1",
    "Hsp90ab1",
    "Dnaja1",
    "Hspa8",
    "Jun",
    "Gclm",
    "Gclc",
]
APOPTOSIS_GENES = [
    "Casp3",
    "Bax",
    "Bcl2",
    "Bbc3",
    "Cdkn1a",
    "Trp53inp1",
    "Gadd45a",
]
SELECTED_MATCHED_GENES = [
    "Ubc",
    "Hsp90aa1",
    "Hsp90ab1",
    "Dnaja1",
    "Hspa8",
    "Jun",
    "Gclm",
    "Gclc",
    "Havcr1",
    "Casp3",
    "Bax",
    "Bcl2",
]


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)


def pair_dir(fate_a: str, fate_b: str) -> Path:
    return GATEWAY_ROOT / f"{fate_a}_{fate_b}"


def pair_label(fate_a: str, fate_b: str) -> str:
    return f"{fate_a}-{fate_b}"


def require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def get_embedding() -> ad.AnnData:
    require_file(EMBEDDING_PATH, "kidney embedding output")
    return ad.read_h5ad(EMBEDDING_PATH)


def read_gateway_cells(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "barcode" not in df.columns:
        first_col = df.columns[0]
        df = df.rename(columns={first_col: "barcode"})
    return df.set_index("barcode", drop=False)


def load_pair_results(fate_a: str, fate_b: str) -> dict[str, object]:
    """Stored outputs of one gateway pair of the original analysis (summary, gene tables, gateway cells, smoothed
    score); only ``gateway_cells`` is used by kidney_time_matched.py."""
    root = pair_dir(fate_a, fate_b)
    require_file(root / "summary.json", f"gateway summary for {pair_label(fate_a, fate_b)}")
    summary = json.loads((root / "summary.json").read_text())
    bell = pd.read_csv(root / "bell_genes.csv")
    valley = pd.read_csv(root / "valley_genes.csv")
    all_de = pd.read_csv(root / "all_genes_de.csv")
    gateway_cells = read_gateway_cells(root / "gateway_cells.csv")
    bridge = np.load(root / "bridge_diffused.npy") if (root / "bridge_diffused.npy").exists() else None
    is_gateway = np.load(root / "is_gateway.npy") if (root / "is_gateway.npy").exists() else None
    return {
        "root": root,
        "summary": summary,
        "bell": bell,
        "valley": valley,
        "all_de": all_de,
        "gateway_cells": gateway_cells,
        "bridge_diffused": bridge,
        "is_gateway": is_gateway,
    }


def get_obs_frame(adata: ad.AnnData) -> pd.DataFrame:
    obs = adata.obs.copy()
    if "cell_type" not in obs.columns and "celltype" in obs.columns:
        obs["cell_type"] = obs["celltype"].astype(str)
    return obs


def dense_counts(adata: ad.AnnData, row_idx: np.ndarray, col_idx) -> np.ndarray:
    """Dense float32 block of layers['counts'] for the given rows and columns (index arrays or slices)."""
    rows = row_idx
    cols = col_idx
    use_ix = (
        not isinstance(rows, slice)
        and not np.isscalar(rows)
        and not isinstance(cols, slice)
        and not np.isscalar(cols)
    )
    if use_ix:
        block = adata.layers["counts"][np.ix_(np.asarray(rows, dtype=int), np.asarray(cols, dtype=int))]
    else:
        block = adata.layers["counts"][rows, cols]
    if sparse.issparse(block):
        return block.toarray().astype(np.float32)
    return np.asarray(block, dtype=np.float32)


def log1p_normalize(counts: np.ndarray, library_size: np.ndarray) -> np.ndarray:
    lib = np.asarray(library_size, dtype=np.float32).reshape(-1, 1)
    lib = np.maximum(lib, 1.0)
    return np.log1p(counts / lib * 1.0e4)


def gene_index_lookup(var_names: pd.Index) -> dict[str, int]:
    return {str(gene): idx for idx, gene in enumerate(var_names)}


