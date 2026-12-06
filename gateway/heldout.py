"""Replication of discovery genes in a held-out unit.

The bell and valley genes called in a discovery unit (the discovery genes) are fixed before the
held-out unit is analysed and tested in a replication unit whose gateway cells (the gene-excluded
replication set) were reselected on a representation trained without the discovery genes
(:func:`gateway.split.select_without_genes`).

* :func:`confirm_frozen`: each discovery gene is tested in its discovery direction (one-sided
  intersection-union p from the replication unit's fit), BH over the K discovery genes of a family;
  a gene replicates if q < 0.1; genes that cannot be tested count as not replicated (p = 1). The
  replication rate is compared with 1,000 sets of genes matched on discovery mean expression
  (counts per 10,000) and detection (10 x 10 bins over the genes tested in discovery), tested
  identically.
* :func:`coherence_test`: mean pairwise Pearson correlation of NB Pearson residuals of the
  discovery genes within held-out gateway cells against gene sets matched gene by gene on mean and
  detection deciles (one-sided p).

Function, argument and column names keep the code names (``frozen`` = discovery genes,
``conf`` = replication unit, ``confirmed`` = replicated).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .config import section
from .stats import bh, wilson


def expression_bins(counts_fitted, var_names, tested_genes, n_bins: int | None = None) -> pd.DataFrame:
    """Mean counts per 10,000 and detection fraction over the fitted discovery cells; 2-D decile bins
    over the genes tested in discovery.

    ``counts_fitted``: cells x genes (columns named by ``var_names``). Returns one row per gene of
    ``tested_genes`` with ``bin`` = mean decile x ``n_bins`` + detection decile.
    """
    n_bins = section("confirmation")["n_bins"] if n_bins is None else n_bins
    X = sparse.csr_matrix(counts_fitted, dtype=np.float64)
    L = np.asarray(X.sum(1)).ravel()
    L[L == 0] = 1
    Xn = sparse.diags(1e4 / L) @ X
    mean = np.asarray(Xn.mean(0)).ravel()
    det = np.asarray((X > 0).mean(0)).ravel()
    pos = {g: j for j, g in enumerate(np.asarray(var_names).astype(str))}
    cols = np.array([pos[g] for g in tested_genes])
    m, d = mean[cols], det[cols]
    # decile edges over the tested genes only; searchsorted maps each gene to 0 .. n_bins - 1
    qm = np.quantile(m, np.linspace(0, 1, n_bins + 1)[1:-1])
    qd = np.quantile(d, np.linspace(0, 1, n_bins + 1)[1:-1])
    bm = np.searchsorted(qm, m, side="right")
    bd = np.searchsorted(qd, d, side="right")
    return pd.DataFrame({"gene": np.asarray(tested_genes).astype(str), "mean_cp10k": m, "det": d, "bin": bm * n_bins + bd})


def _confirm(p_dir, q_thr):
    """BH q-values of directional p-values (untestable genes enter with p = 1) and the q < q_thr calls."""
    p = np.where(np.isfinite(p_dir), p_dir, 1.0)
    q = bh(p)
    return q, q < q_thr


def matched_gene_null(bins: pd.DataFrame, frozen: pd.DataFrame, p_lookup: dict, n_sets: int = 1000, seed: int = 0,
                      q_thr: float = 0.1) -> tuple[np.ndarray, dict]:
    """Replication rates of expression-matched gene sets: each discovery gene in ``frozen`` (columns
    gene, direction) is replaced by a gene from its bin that is not in ``frozen``, tested in the
    discovery gene's direction; BH over K. ``p_lookup``: {'bell': {gene: p}, 'valley': {gene: p}}
    from the replication unit's fit (missing -> p = 1). Bins with fewer candidates than discovery
    genes are sampled with replacement (counted in ``short_bins``). Returns (rates per set, info)."""
    rng = np.random.default_rng(seed)
    fz = set(frozen["gene"])
    b = bins.set_index("gene")["bin"]
    cand = {k: np.array([g for g in v if g not in fz]) for k, v in bins.groupby("bin")["gene"].apply(list).items()}
    fb = frozen.assign(bin=frozen["gene"].map(b)).reset_index(drop=True)
    K = len(fb)
    if K == 0:
        return np.full(n_sets, np.nan), {"short_bins": 0}
    by_bin = {bn: np.flatnonzero(fb["bin"].to_numpy() == bn) for bn in fb["bin"].dropna().unique()}
    dirs = fb["direction"].to_numpy()
    short = sum(1 for bn, ii in by_bin.items() if len(cand.get(bn, [])) < ii.size)
    rates = np.empty(n_sets)
    for s in range(n_sets):
        p = np.ones(K)
        for bn, ii in by_bin.items():
            pool = cand.get(bn, np.array([]))
            if pool.size == 0:
                continue
            pick = rng.choice(pool, size=ii.size, replace=pool.size < ii.size)
            for i, h in zip(ii, pick):
                p[i] = p_lookup[dirs[i]].get(h, 1.0)
        rates[s] = float(np.mean(bh(p) < q_thr))
    return rates, {"short_bins": int(short)}


def confirm_frozen(frozen: pd.DataFrame, called_conf: pd.DataFrame, bins: pd.DataFrame, seed: int = 0, n_sets: int | None = None,
                   q_thr: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replication of the discovery genes in a held-out unit.

    ``frozen``: discovery calls (columns gene, direction in {bell, valley}); ``called_conf``: the
    replication unit's program-test table (:func:`gateway.gate2.gene_test`); ``bins``: discovery
    :func:`expression_bins`. Families: bell (primary), valley, all. Returns (summary rows, per-gene
    table); ``confirmed`` counts the genes that replicate (q < ``q_thr``), ``p_vs_null`` compares the
    rate with the matched-gene null.
    """
    cfg = section("confirmation")
    n_sets = cfg["n_matched_sets"] if n_sets is None else n_sets
    q_thr = cfg["q_max"] if q_thr is None else q_thr
    lookup = {"bell": dict(zip(called_conf["gene"], called_conf["p_bell"])),
              "valley": dict(zip(called_conf["gene"], called_conf["p_valley"]))}
    lfcA = dict(zip(called_conf["gene"], called_conf["lfc_A"]))
    lfcB = dict(zip(called_conf["gene"], called_conf["lfc_B"]))
    rows, genes_tab = [], None
    # ``off`` gives each family its own random stream for the matched-gene null
    for fam, dirs, off in (("bell", ["bell"], 0), ("valley", ["valley"], 100), ("all", ["bell", "valley"], 200)):
        f = frozen[frozen["direction"].isin(dirs)].reset_index(drop=True)
        K = len(f)
        if K == 0:
            rows.append({"family": fam, "K": 0})
            continue
        p = np.array([lookup[d].get(g, np.nan) for g, d in zip(f["gene"], f["direction"])])
        q, ok = _confirm(p, q_thr)
        k = int(ok.sum())
        lo, hi = wilson(k, K)
        rates, ninfo = matched_gene_null(bins, f[["gene", "direction"]], lookup, n_sets=n_sets, seed=seed + off, q_thr=q_thr)
        q99 = float(np.nanquantile(rates, 0.99))
        rows.append({"family": fam, "K": K, "K_testable": int(np.isfinite(p).sum()), "confirmed": k, "rate": k / K,
                     "ci_lo": lo, "ci_hi": hi, "null_mean": float(np.nanmean(rates)), "null_q99": q99,
                     "p_vs_null": float((1 + np.sum(rates >= k / K)) / (1 + rates.size)), "above_null_q99": bool(k / K > q99),
                     "null_short_bins": ninfo["short_bins"]})
        if fam != "all":
            t = f.assign(p_conf=p, q_conf=q, confirmed=ok, lfc_A_conf=[lfcA.get(g, np.nan) for g in f["gene"]],
                         lfc_B_conf=[lfcB.get(g, np.nan) for g in f["gene"]])
            genes_tab = t if genes_tab is None else pd.concat([genes_tab, t], ignore_index=True)
    return pd.DataFrame(rows), (genes_tab if genes_tab is not None else pd.DataFrame())


# ----------------------------------------------------------------------------- coherence
def mean_pairwise_corr(R: np.ndarray) -> float:
    """Mean Pearson correlation over all gene pairs of ``R`` (cells x genes); constant genes dropped."""
    R = np.asarray(R, dtype=np.float64)
    R = R[:, R.std(axis=0) > 0]
    if R.shape[1] < 2:
        return np.nan
    C = np.corrcoef(R, rowvar=False)
    return float(np.nanmean(C[np.triu_indices_from(C, k=1)]))


def _matched_sets(stats: pd.DataFrame, frozen_idx, n_sets: int, n_bins: int = 10, seed: int = 0) -> list:
    """``n_sets`` gene sets matched gene by gene to ``frozen_idx`` on mean and detection deciles.

    Each discovery gene draws a non-discovery gene from its (mean, detection) bin; an empty bin
    falls back to the same mean decile, then to all non-discovery genes. Ranks with ties broken by
    order make the deciles equal-sized.
    """
    rng = np.random.default_rng(seed)
    st = stats.copy()
    st["mbin"] = pd.qcut(st["mean"].rank(method="first"), n_bins, labels=False)
    st["dbin"] = pd.qcut(st["detect"].rank(method="first"), n_bins, labels=False)
    frozen_idx = np.asarray(frozen_idx)
    pool = np.setdiff1d(np.arange(len(st)), frozen_idx)
    bins = {}
    for i in pool:
        bins.setdefault((st["mbin"].iat[i], st["dbin"].iat[i]), []).append(i)
    bins = {k: np.array(v) for k, v in bins.items()}
    choices = []
    for g in frozen_idx:
        key = (st["mbin"].iat[g], st["dbin"].iat[g])
        cand = bins.get(key)
        if cand is None or cand.size == 0:
            same_m = [v for k, v in bins.items() if k[0] == key[0]]
            cand = np.concatenate(same_m) if same_m else pool
        choices.append(cand)
    return [np.array([rng.choice(c) for c in choices]) for _ in range(n_sets)]


def coherence_test(counts, gene_names, cells, frozen_genes, covars: pd.DataFrame, with_covariates: bool = True,
                   n_null: int = 1000, seed: int = 0, offset: str = "deconvolution") -> dict:
    """Coherence of the discovery genes within held-out gateway cells (NB Pearson residuals from
    glmGamPoi with an intercept and optional covariates; size factors by pooling and deconvolution).

    ``cells``: row indices of the gateway cells in ``counts`` (cells x all genes); ``frozen_genes``:
    the discovery genes (those failing the detection filter are skipped). Returns the observed mean
    pairwise correlation, its one-sided p against ``n_null`` matched gene sets and diagnostics. With fewer
    than two discovery genes with non-constant residuals the observed value is undefined, and so is p (NaN).
    """
    from .gate2 import DEConfig, run_glmgampoi

    cfg = DEConfig.locked()
    if not with_covariates:
        cfg = DEConfig.locked(covariates=())
    gene_names = np.asarray(gene_names).astype(str)
    res = run_glmgampoi(counts, gene_names, covars, [{"cells": np.asarray(cells)}], cfg, mode="residuals", offset=offset)[0]
    tested = np.asarray(res.columns).astype(str)
    R = res.to_numpy()
    X = sparse.csr_matrix(counts)[np.asarray(cells)]
    L = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    L[L == 0] = 1
    # gene statistics for matching: mean of median-depth-normalised counts and detection, in these cells
    Xn = sparse.diags(np.median(L) / L) @ X
    st = pd.DataFrame({"mean": np.asarray(Xn.mean(axis=0)).ravel(), "detect": np.asarray((X > 0).mean(axis=0)).ravel()},
                      index=gene_names).loc[tested].reset_index(drop=True)
    pos = {g: j for j, g in enumerate(tested)}
    f_idx = np.array([pos[g] for g in frozen_genes if g in pos], dtype=int)
    obs = mean_pairwise_corr(R[:, f_idx])
    null = np.array([mean_pairwise_corr(R[:, s]) for s in _matched_sets(st, f_idx, n_null, seed=seed)])
    # one-sided permutation p over the null sets with a defined statistic; undefined when the observed value is
    p = float((1 + np.sum(null >= obs)) / (1 + np.isfinite(null).sum())) if np.isfinite(obs) else float("nan")
    return {"observed": obs, "p": p, "n_frozen_tested": int(f_idx.size),
            "n_cells": int(np.asarray(cells).size), "null_q95": float(np.nanquantile(null, 0.95)),
            "covariates_used": res.attrs.get("covariates_used", "")}
