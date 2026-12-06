"""B0h: the top-percentile procedure (``_lib/original_procedure.py``), vectorised, used as the comparison
arm of the gastrulation specificity nulls (ED Fig. 3).

Selection (labellings): X_bmi_joint kNN pulls (k_fate neighbours, query cell dropped as in the original
procedure), PPR diffusion (k 30, inverse-distance weights, alpha 0.5, 3 steps), top 0.1% (99.9th percentile,
the gastrulation setting of config/datasets.json), flanks = A / B cells outside the gateway set, <= 5,000 each
(rng seed 42, same call order as the original procedure).
Gene test (same data, no held-out counts): genes with >= 5% detection and var(log1p) >= 0.01 over
gateway+flank cells; two-sided Mann-Whitney (asymptotic with tie correction and continuity, = scipy default
for these sizes) of raw counts, gateway vs each flank; BH per flank; bell: mean log1p difference > 0.25 and
q < 0.05 against both flanks; valley symmetric. "Program" = >= 1 bell or valley gene.
The original procedure sets p = 1 when mannwhitneyu raises; here non-finite p (all values tied) are set to 1
likewise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

LFC = 0.25
FDR = 0.05
MIN_PCT = 0.05
MIN_VAR = 0.01
MAX_REF = 5000


class B0hSelector:
    """Precomputes the X_bmi_joint kNN (pulls) and diffusion matrix once for many labelings."""

    def __init__(self, Z: np.ndarray, k_fate_max: int = 50, diffusion_k: int = 30, n_jobs: int = 6):
        from sklearn.neighbors import NearestNeighbors

        Z = np.asarray(Z, dtype=np.float64)
        nn = NearestNeighbors(n_neighbors=k_fate_max + 1, metric="euclidean", n_jobs=n_jobs).fit(Z)
        _, ind = nn.kneighbors(Z)
        self.ind = ind[:, 1:]  # column 0 (the query cell) dropped, as in the original procedure
        nn2 = NearestNeighbors(n_neighbors=diffusion_k + 1, metric="euclidean", n_jobs=n_jobs).fit(Z)
        dist2, i2 = nn2.kneighbors(Z)
        dist2, i2 = dist2[:, 1:], i2[:, 1:]
        w = 1.0 / (dist2 + 1e-6)
        w /= w.sum(axis=1, keepdims=True)
        n = Z.shape[0]
        self.P = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), diffusion_k), i2.ravel())), shape=(n, n))
        self.n = n

    def select(self, labels: np.ndarray, a: str, b: str, k_fate: int, percentile: float = 99.9):
        """Top-percentile gateway cells of (a, b) for one labelling.

        Score s0 = min(fraction of A, fraction of B) among the ``k_fate`` nearest neighbours, smoothed by three
        PPR steps s <- 0.5 s0 + 0.5 P s; gateway = s above its ``percentile``; flanks = A / B cells outside
        the gateway set (<= 5,000 each). Returns (gateway, flank_a, flank_b, threshold, s)."""
        lab = np.asarray(labels).astype(str)
        ind = self.ind[:, :k_fate]
        pa = (lab == a).astype(np.float32)[ind].mean(axis=1)
        pb = (lab == b).astype(np.float32)[ind].mean(axis=1)
        s0 = np.minimum(pa, pb).astype(np.float64)
        s = s0.copy()
        for _ in range(3):
            s = 0.5 * s0 + 0.5 * self.P.dot(s)
        thr = float(np.percentile(s, percentile))
        gw = s > thr
        rng = np.random.default_rng(42)
        ref_a = (lab == a) & ~gw
        ref_b = (lab == b) & ~gw
        for ref in (ref_a, ref_b):
            if int(ref.sum()) > MAX_REF:
                idx = np.where(ref)[0]
                keep = rng.choice(idx, MAX_REF, replace=False)
                ref[:] = False
                ref[keep] = True
        return np.flatnonzero(gw), np.flatnonzero(ref_a), np.flatnonzero(ref_b), thr, s


def gene_test(X: sparse.csr_matrix, gene_names: np.ndarray, gw: np.ndarray, fa: np.ndarray, fb: np.ndarray, chunk: int = 2000) -> dict:
    """Same-data test of the original procedure on rows gw / fa / fb of X (cells x genes counts).
    Returns a summary dict (group sizes, n_bell, n_valley, n_tested, program, bell/valley gene lists) and the
    per-gene table ('table')."""
    gw, fa, fb = (np.asarray(v, dtype=np.int64) for v in (gw, fa, fb))
    if gw.size == 0 or fa.size == 0 or fb.size == 0:
        return {"n_gateway": int(gw.size), "n_A": int(fa.size), "n_B": int(fb.size), "n_bell": 0, "n_valley": 0,
                "n_tested": 0, "program": False, "note": "empty group", "bell": [], "valley": []}
    cells = np.concatenate([gw, fa, fb])
    Xs = sparse.csr_matrix(X)[cells].astype(np.float64)
    n = Xs.shape[0]
    pct = np.asarray((Xs > 0).sum(axis=0)).ravel() / n
    L = Xs.copy()
    L.data = np.log1p(L.data)
    m1 = np.asarray(L.mean(axis=0)).ravel()
    L2 = L.copy()
    L2.data = L2.data ** 2
    m2 = np.asarray(L2.mean(axis=0)).ravel()
    var = m2 - m1 ** 2
    keep = np.flatnonzero((pct >= MIN_PCT) & (var >= MIN_VAR))
    ng, na = gw.size, fa.size
    rows = []
    Xc = Xs.tocsc()
    for s in range(0, keep.size, chunk):
        cols = keep[s:s + chunk]
        D = Xc[:, cols].toarray()
        g, A, B = D[:ng], D[ng:ng + na], D[ng + na:]
        lg = np.log1p(g).mean(axis=0)
        la = np.log1p(A).mean(axis=0)
        lb = np.log1p(B).mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pa = mannwhitneyu(g, A, alternative="two-sided", axis=0, method="asymptotic").pvalue
            pb = mannwhitneyu(g, B, alternative="two-sided", axis=0, method="asymptotic").pvalue
        pa = np.where(np.isfinite(pa), pa, 1.0)
        pb = np.where(np.isfinite(pb), pb, 1.0)
        rows.append(pd.DataFrame({"gene": np.asarray(gene_names)[cols], "lfc_vs_A": lg - la, "lfc_vs_B": lg - lb,
                                  "pval_vs_A": pa, "pval_vs_B": pb}))
    de = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["gene", "lfc_vs_A", "lfc_vs_B", "pval_vs_A", "pval_vs_B"])
    if len(de):
        de["qval_vs_A"] = multipletests(de["pval_vs_A"], method="fdr_bh")[1]
        de["qval_vs_B"] = multipletests(de["pval_vs_B"], method="fdr_bh")[1]
    else:
        de["qval_vs_A"] = de["qval_vs_B"] = []
    bell = (de.lfc_vs_A > LFC) & (de.lfc_vs_B > LFC) & (de.qval_vs_A < FDR) & (de.qval_vs_B < FDR)
    valley = (de.lfc_vs_A < -LFC) & (de.lfc_vs_B < -LFC) & (de.qval_vs_A < FDR) & (de.qval_vs_B < FDR)
    return {"n_gateway": int(ng), "n_A": int(na), "n_B": int(fb.size), "n_bell": int(bell.sum()), "n_valley": int(valley.sum()),
            "n_tested": int(len(de)), "program": bool(bell.sum() + valley.sum() > 0), "note": "",
            "bell": de.loc[bell, "gene"].tolist(), "valley": de.loc[valley, "gene"].tolist(), "table": de}
