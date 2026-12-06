"""S and G2/M scores used as program-test covariates.

``scanpy.tl.score_genes_cell_cycle`` (random_state 0) on log1p(counts per 10,000) with the mouse
orthologues of the Tirosh et al. signatures (43 S and 54 G2/M genes; genes absent from the data are
dropped).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .config import cellcycle_genes


def cell_cycle_scores(counts, var_names, seed: int = 0, column: str = "mouse") -> tuple[np.ndarray, np.ndarray, dict]:
    """Returns (S, G2M, info). ``column="mouse_wot_release"`` uses the gene symbols of the WOT release."""
    import anndata as ad
    import scanpy as sc

    A = ad.AnnData(X=sparse.csr_matrix(counts, dtype=np.float32))
    A.var_names = pd.Index(np.asarray(var_names).astype(str))
    A.var_names_make_unique()
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    s, g = cellcycle_genes(A.var_names, column=column)
    sc.settings.verbosity = 0
    sc.tl.score_genes_cell_cycle(A, s_genes=s, g2m_genes=g, random_state=seed)
    return A.obs["S_score"].to_numpy(), A.obs["G2M_score"].to_numpy(), {"n_S_genes": len(s), "n_G2M_genes": len(g)}


def phase(S: np.ndarray, G2M: np.ndarray) -> np.ndarray:
    """Phase call: the larger of the two scores if positive, otherwise 'G1' (outside S and G2/M)."""
    S, G2M = np.asarray(S), np.asarray(G2M)
    out = np.full(S.size, "G1", dtype=object)
    s_win = (S > 0) & (S >= G2M)
    g_win = (G2M > 0) & (G2M > S)
    out[s_win] = "S"
    out[g_win] = "G2M"
    return out.astype(str)
