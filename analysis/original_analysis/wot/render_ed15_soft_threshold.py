"""Functions of the original WOT soft-threshold analysis (archive: analysis/exp/wot/scripts/
render_ed15_soft_threshold.py) used by render_wot_matched_scvi.py: gene filter, log1p, reference sampling,
(weighted) means and variances, Welch tests and the bell/valley classification of a score-weighted zone. Copied
unchanged with the constants and imports they use; the soft-core analysis of the source script (top 5% of the
positive-score zone), its loaders and its figure are not used here and are left out.

Effect sizes here are differences of mean log1p counts (natural log, no library-size normalization), thresholded at
LFC_THRESH = 0.25; tests are Welch t tests with Benjamini-Hochberg adjustment per flank. This is the
descriptive comparison of the original analysis, not the program test of the paper (glmGamPoi, intersection-union test).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr, t as student_t
from statsmodels.stats.multitest import multipletests


LFC_THRESH = 0.25  # minimum difference of mean log1p counts against each flank
ALPHA = 0.05  # BH q threshold against each flank
MIN_EXPR_FRAC = 0.01  # genes detected in at least 1% of all cells
MAX_REF = 5000  # reference (flank) cells sampled per state
SEED = 42


def filter_genes(counts: sparse.csr_matrix, gene_names: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    frac_expr = np.asarray((counts > 0).mean(axis=0)).ravel()
    keep = frac_expr >= MIN_EXPR_FRAC
    return counts[:, keep].tocsr(), gene_names[keep]


def log1p_sparse(X: sparse.csr_matrix) -> sparse.csr_matrix:
    Y = X.copy().tocsr()
    Y.data = np.log1p(Y.data)
    return Y


def sample_reference(mask: np.ndarray, max_n: int = MAX_REF, seed: int = SEED) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        raise ValueError("Reference set is empty")
    if len(idx) <= max_n:
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=max_n, replace=False))


def sparse_mean_var(X: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene mean and unbiased variance over the rows of a sparse matrix."""
    n = X.shape[0]
    mean = np.asarray(X.mean(axis=0)).ravel()
    X_sq = X.copy()
    X_sq.data = np.square(X_sq.data)
    mean_sq = np.asarray(X_sq.mean(axis=0)).ravel()
    if n > 1:
        var = np.maximum((mean_sq - np.square(mean)) * (n / (n - 1)), 0.0)
    else:
        var = np.zeros_like(mean)
    return mean, var


def weighted_mean_var(X: sparse.csr_matrix, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted per-gene mean and variance (reliability-weight correction) and the Kish effective sample size
    1 / sum(w^2) of the normalized weights."""
    w = weights.astype(float)
    w = w / w.sum()
    eff_n = float(1.0 / np.sum(np.square(w)))
    mean = np.asarray(w @ X).ravel()
    X_sq = X.copy()
    X_sq.data = np.square(X_sq.data)
    second = np.asarray(w @ X_sq).ravel()
    denom = max(1.0 - float(np.sum(np.square(w))), 1e-8)
    var = np.maximum((second - np.square(mean)) / denom, 0.0)
    return mean, var, eff_n


def welch_pvals(
    mean_a: np.ndarray,
    var_a: np.ndarray,
    n_a: float,
    mean_b: np.ndarray,
    var_b: np.ndarray,
    n_b: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene Welch t statistic and two-sided p from summary statistics (Welch-Satterthwaite degrees of freedom)."""
    se2 = np.maximum(var_a / max(n_a, 1.0) + var_b / max(n_b, 1), 1e-12)
    t_stat = (mean_a - mean_b) / np.sqrt(se2)
    df_num = np.square(se2)
    df_den = np.square(var_a / max(n_a, 1.0)) / max(n_a - 1.0, 1.0) + np.square(var_b / max(n_b, 1)) / max(n_b - 1, 1)
    df = np.maximum(df_num / np.maximum(df_den, 1e-12), 1.0)
    pvals = 2.0 * student_t.sf(np.abs(t_stat), df)
    return t_stat, pvals


def classify_soft(
    gene_names: np.ndarray,
    zone_mean: np.ndarray,
    zone_var: np.ndarray,
    n_zone: float,
    ref_mean_a: np.ndarray,
    ref_var_a: np.ndarray,
    n_a: int,
    ref_mean_b: np.ndarray,
    ref_var_b: np.ndarray,
    n_b: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Bell and valley genes of a (weighted) zone against two reference states.

    Bell: difference above LFC_THRESH and BH q below ALPHA against both references; valley: the same in the other
    direction. Each list is sorted by amplitude (the smaller absolute difference of the two). Returns (bell, valley,
    summary with the counts and the effective zone size).
    """
    _, p_a = welch_pvals(zone_mean, zone_var, n_zone, ref_mean_a, ref_var_a, n_a)
    _, p_b = welch_pvals(zone_mean, zone_var, n_zone, ref_mean_b, ref_var_b, n_b)
    q_a = multipletests(p_a, method="fdr_bh")[1]
    q_b = multipletests(p_b, method="fdr_bh")[1]
    lfc_a = zone_mean - ref_mean_a
    lfc_b = zone_mean - ref_mean_b
    amplitude = np.minimum(np.abs(lfc_a), np.abs(lfc_b))

    df = pd.DataFrame(
        {
            "gene": gene_names,
            "lfc_vs_A": lfc_a,
            "lfc_vs_B": lfc_b,
            "qval_vs_A": q_a,
            "qval_vs_B": q_b,
            "mean_zone": zone_mean,
            "mean_A": ref_mean_a,
            "mean_B": ref_mean_b,
            "amplitude": amplitude,
        }
    )
    bell = df.loc[
        (df["lfc_vs_A"] > LFC_THRESH)
        & (df["lfc_vs_B"] > LFC_THRESH)
        & (df["qval_vs_A"] < ALPHA)
        & (df["qval_vs_B"] < ALPHA)
    ].sort_values("amplitude", ascending=False).reset_index(drop=True)
    valley = df.loc[
        (df["lfc_vs_A"] < -LFC_THRESH)
        & (df["lfc_vs_B"] < -LFC_THRESH)
        & (df["qval_vs_A"] < ALPHA)
        & (df["qval_vs_B"] < ALPHA)
    ].sort_values("amplitude", ascending=False).reset_index(drop=True)
    summary = {
        "n_bell": int(len(bell)),
        "n_valley": int(len(valley)),
        "effective_n": float(n_zone),
    }
    return bell, valley, summary

