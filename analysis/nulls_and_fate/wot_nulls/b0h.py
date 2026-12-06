"""Fixed-percentile baseline on WOT (code name B0h): the top-percentile procedure of the original analysis, applied to the real
boundary and to every specificity null (run_b0h.py; Methods, "Boundary-level test and specificity nulls";
Extended Data Fig. 3). The baseline has no boundary-level test: a set "has a program" if it gets at least one bell or
valley gene.

Selection and test exactly as `_lib.original_procedure` (kNN fate pulls k=30, inverse-distance PPR
alpha 0.5 x 3 steps, 99.95th percentile; flanks by get_reference_masks (<= 5000, seed 42); gene filter
>= 5% expressed and log1p variance >= 0.01 on the rounded-CP10k `counts` layer of the combined cells;
two-sided Mann-Whitney; BH per contrast; |log1p mean difference| > 0.25 and q < 0.05 against both flanks).
kNN is computed once per representation (label-independent) with the same sklearn call; the MW test is
vectorised over genes (checked against the historical loop on the real boundary).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

PCT = 99.95


class HistGraph:
    """Historical kNN (k+1 with the first column dropped) and PPR diffusion matrix.

    P is the row-normalized inverse-distance kNN matrix (n x n). ``select`` scores each cell by
    s0 = min(fraction of A, fraction of B) among its k neighbours, smooths it by three steps of
    s = 0.5 * s0 + 0.5 * P s, and returns (cells with s above the given percentile, s, threshold)."""

    def __init__(self, Z: np.ndarray, k: int = 30, n_jobs: int = 4):
        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=n_jobs).fit(Z)
        d, idx = nn.kneighbors(Z)
        self.idx = idx[:, 1:]
        d = d[:, 1:]
        w = 1.0 / (d + 1e-6)
        w /= w.sum(axis=1, keepdims=True)
        n = Z.shape[0]
        self.P = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), self.idx.ravel())), shape=(n, n))

    def select(self, labels: np.ndarray, a: str, b: str, percentile: float = PCT):
        pa = (labels == a).astype(np.float32)[self.idx].mean(axis=1)
        pb = (labels == b).astype(np.float32)[self.idx].mean(axis=1)
        s0 = np.minimum(pa, pb)
        s = s0.copy()
        for _ in range(3):
            s = 0.5 * s0 + 0.5 * self.P.dot(s)
        thr = np.percentile(s, percentile)
        return s > thr, s, float(thr)


def reference_masks(labels: np.ndarray, is_gw: np.ndarray, a: str, b: str, max_ref: int = 5000, seed: int = 42):
    """= _lib.original_procedure.get_reference_masks."""
    rng = np.random.default_rng(seed)
    ref_a = (labels == a) & (~is_gw)
    ref_b = (labels == b) & (~is_gw)
    for ref in (ref_a, ref_b):
        if int(ref.sum()) > max_ref:
            idx = np.where(ref)[0]
            keep = rng.choice(idx, max_ref, replace=False)
            ref[:] = False
            ref[keep] = True
    return ref_a, ref_b


def cp10k_rounded(U: sparse.csr_matrix, L: np.ndarray) -> sparse.csr_matrix:
    """Historical `counts` layer = rint(CP10k) of raw UMIs (verified exact on sampled cells)."""
    C = sparse.csr_matrix(U, dtype=np.float64)
    C = sparse.diags(1e4 / np.asarray(L, dtype=np.float64)) @ C
    C.data = np.rint(C.data)
    C.eliminate_zeros()
    return C.tocsr()


def mw_test(Xc: sparse.csr_matrix, gene_names: np.ndarray, gw: np.ndarray, ra: np.ndarray, rb: np.ndarray,
            lfc: float = 0.25, fdr: float = 0.05, vectorised: bool = True) -> pd.DataFrame:
    """Gene test of the baseline. Xc: rounded-CP10k counts of the combined cells (rows), boolean masks over those rows.

    Genes expressed in >= 5% of the combined cells with log1p variance >= 0.01 are tested by two-sided Mann-Whitney
    (gateway vs each flank), BH within each contrast. Bell: log1p mean difference > lfc and q < fdr against both
    flanks; valley: the same with differences < -lfc. Returns one row per tested gene."""
    X = sparse.csr_matrix(Xc)
    pct = np.asarray((X > 0).mean(axis=0)).ravel()
    L1 = X.copy(); L1.data = np.log1p(L1.data)
    m1 = np.asarray(L1.mean(axis=0)).ravel()
    m2 = np.asarray(L1.multiply(L1).mean(axis=0)).ravel()
    var = m2 - m1 ** 2
    keep = (pct >= 0.05) & (var >= 0.01)
    D = X[:, np.flatnonzero(keep)].toarray().astype(np.float64)
    G, Aa, Bb = D[gw], D[ra], D[rb]
    lg = np.log1p(G).mean(axis=0); la = np.log1p(Aa).mean(axis=0); lb = np.log1p(Bb).mean(axis=0)
    if vectorised:
        pa = mannwhitneyu(G, Aa, alternative="two-sided", axis=0).pvalue
        pb = mannwhitneyu(G, Bb, alternative="two-sided", axis=0).pvalue
    else:
        pa = np.array([_mw1(G[:, j], Aa[:, j]) for j in range(D.shape[1])])
        pb = np.array([_mw1(G[:, j], Bb[:, j]) for j in range(D.shape[1])])
    pa = np.where(np.isfinite(pa), pa, 1.0)
    pb = np.where(np.isfinite(pb), pb, 1.0)
    de = pd.DataFrame({"gene": np.asarray(gene_names)[keep], "lfc_vs_A": lg - la, "lfc_vs_B": lg - lb,
                       "pval_vs_A": pa, "pval_vs_B": pb, "mean_gateway": lg, "mean_A": la, "mean_B": lb})
    de["qval_vs_A"] = multipletests(de["pval_vs_A"], method="fdr_bh")[1] if len(de) else []
    de["qval_vs_B"] = multipletests(de["pval_vs_B"], method="fdr_bh")[1] if len(de) else []
    de["bell"] = (de.lfc_vs_A > lfc) & (de.lfc_vs_B > lfc) & (de.qval_vs_A < fdr) & (de.qval_vs_B < fdr)
    de["valley"] = (de.lfc_vs_A < -lfc) & (de.lfc_vs_B < -lfc) & (de.qval_vs_A < fdr) & (de.qval_vs_B < fdr)
    return de


def _mw1(x, y):
    try:
        return mannwhitneyu(x, y, alternative="two-sided").pvalue
    except Exception:
        return 1.0


def run_sets(store, L: np.ndarray, gene_names: np.ndarray, gw_idx: np.ndarray, fa_idx: np.ndarray, fb_idx: np.ndarray,
             vectorised: bool = True, thin=None) -> pd.DataFrame:
    """B0h gene test for given gateway / flank cell indices (condition cell order).
    ``thin``: optional (target_L, seed) -> the contact rows are binomially thinned to target_L first
    (depth matching; the CP10k normalisation then uses the thinned library sizes)."""
    rows = np.concatenate([gw_idx, fa_idx, fb_idx]).astype(np.int64)
    U = store.rows(rows)
    Lr = L[rows].astype(np.float64).copy()
    n1, n2 = gw_idx.size, fa_idx.size
    if thin is not None and n1:
        import wotlib as W

        V, _ = W.thin_rows(U[:n1], Lr[:n1], thin[0], thin[1])
        U = sparse.vstack([V, U[n1:]], format="csr")
        Lr[:n1] = np.asarray(V.sum(axis=1)).ravel()
    Xc = cp10k_rounded(U, Lr)
    gw = np.zeros(rows.size, bool); gw[:n1] = True
    ra = np.zeros(rows.size, bool); ra[n1:n1 + n2] = True
    rb = np.zeros(rows.size, bool); rb[n1 + n2:] = True
    return mw_test(Xc, gene_names, gw, ra, rb, vectorised=vectorised)


def summarize(de: pd.DataFrame) -> dict:
    """Counts of tested genes, bell and valley calls; T = bell + valley, program = T > 0."""
    nb, nv = int(de["bell"].sum()), int(de["valley"].sum())
    return {"n_genes_tested": int(len(de)), "n_bell": nb, "n_valley": nv, "T": nb + nv, "program": bool(nb + nv > 0)}
