"""Fully nested cross-validated gateway classifier (Methods, "Classifiers").

Gateway cells (selected on the training part of a count split) are positives and their A- and B-flank
cells (up to 5,000 each) negatives; all features come from the test part of the counts. With
stratified 5-fold cross-validation, every data-dependent quantity is estimated from the training
cells of each fold only:

1. S and G2/M scores (scored on the training cells only);
2. the offset (log library size plus a TMM factor per group);
3. the gene filter (detected in >= max(3, 1%) of training cells);
4. a negative-binomial GLM with group, S, G2/M and batch terms (:mod:`gateway.nbglm`) giving each
   gene's dispersion and covariate effects;
5. the score test against each flank; the 10 bell and 10 valley genes with the smallest
   intersection-union p-values are taken;
6. standardisation of log-normalised counts (log1p counts per 10,000) of these 20 genes and a
   class-balanced logistic regression (C = 1).

The fitted transformation and model are applied unchanged to the held-out cells; AUROC and AUPRC
are computed on the pooled out-of-fold scores. The null distribution comes from the identical
procedure applied to depth-matched pseudo-boundary sets.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import sparse

from . import nbglm
from .gate2 import DEConfig, job_offsets, score_test


def _top20(r: pd.DataFrame):
    """The 10 genes with the smallest bell p and the 10 with the smallest valley p (no gene twice)."""
    top_b = r.sort_values("p_bell", kind="stable")["gene"].head(10).tolist()
    top_v = [g for g in r.sort_values("p_valley", kind="stable")["gene"] if g not in top_b][:10]
    return top_b, top_v


def _fold_genes(X, L, grp, batch, gene_names, tr, S_tr, G_tr, cfg):
    """Gene selection on the training rows ``tr`` of one fold.

    Offset, gene filter, NB GLM (dispersion and covariate effects) and score test use the training
    rows only. Returns the column indices of the 20 selected genes in ``X`` and a fold record.
    """
    Xtr = X[tr]
    off = job_offsets(Xtr, [np.arange(tr.size)], [grp[tr]], "tmm_groups")[0] if L is None else \
        _tmm_offset_given_L(Xtr, L[tr], grp[tr])
    det = np.asarray((Xtr > 0).sum(0)).ravel()
    gidx = np.flatnonzero(det >= max(cfg.min_cells, int(np.ceil(cfg.min_detect_frac * tr.size))))
    Yg = Xtr[:, gidx]
    b_tr = np.asarray(batch)[tr] if batch is not None else np.repeat("b0", tr.size)
    fit = nbglm.fit(Yg, off, grp[tr], {"S": S_tr, "G2M": G_tr}, b_tr)
    gamma = pd.DataFrame(fit["gamma"], columns=fit["gamma_names"])
    cov = pd.DataFrame({"log_L": off, "S": S_tr, "G2M": G_tr, "batch": b_tr})
    r = score_test(Yg, np.asarray(gene_names)[gidx], grp[tr], fit["phi"], off, gamma=gamma, covars=cov, cfg=cfg)
    top_b, top_v = _top20(r)
    pos = {g: j for j, g in enumerate(np.asarray(gene_names).astype(str))}
    return np.array([pos[g] for g in top_b + top_v]), {"genes_bell": top_b, "genes_valley": top_v, "n_universe": int(gidx.size)}


def _tmm_offset_given_L(Xtr, Ltr, g):
    """log L + log TMM factor of the group, with L the library size over all genes of the test part."""
    from .gate2 import GROUPS, tmm_factors

    g = np.asarray(g).astype(str)
    levels = [k for k in GROUPS if np.any(g == k)]
    P = np.column_stack([np.asarray(Xtr[np.flatnonzero(g == k)].sum(axis=0)).ravel() for k in levels])
    fac = dict(zip(levels, tmm_factors(P)))
    return np.log(np.maximum(np.asarray(Ltr, float), 1.0)) + np.log(np.array([fac[x] for x in g]))


def nested_cv(counts_test, groups, gene_names, cc_fn: Callable, batch=None, lib_test=None, seed: int = 0, n_folds: int = 5,
              record: bool = False) -> dict:
    """Nested CV AUROC / AUPRC of gateway versus flank cells.

    ``counts_test``: test-part counts of the set's cells (rows: gateway, A-flank, B-flank cells; all
    genes or the analysis genes); ``groups``: 'gateway' / 'A_flank' / 'B_flank' per row;
    ``cc_fn(rows) -> (S, G2M)`` scores the given rows using training-fold information only (e.g.
    the training part of the count split of those cells); ``lib_test``: library sizes of the test
    part over all genes (default: row sums of ``counts_test``).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    cfg = DEConfig.locked()
    X = sparse.csr_matrix(counts_test, dtype=np.float64)
    grp = np.asarray(groups).astype(str)
    y = (grp == "gateway").astype(int)
    L = np.asarray(X.sum(axis=1)).ravel() if lib_test is None else np.asarray(lib_test, float)
    oof = np.zeros(y.size)
    folds = []
    for k, (tr, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(y.size), y)):
        S_tr, G_tr = cc_fn(tr)
        cols, info = _fold_genes(X, L, grp, batch, gene_names, tr, np.asarray(S_tr, float), np.asarray(G_tr, float), cfg)
        # features: log1p(counts per 10,000) of the selected genes, standardised with training-fold statistics
        F = np.log1p(X[:, cols].toarray() / L[:, None] * 1e4)
        mu, sd = F[tr].mean(0), F[tr].std(0)
        sd[sd == 0] = 1
        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit((F[tr] - mu) / sd, y[tr])
        oof[te] = clf.decision_function((F[te] - mu) / sd)
        info.update(fold=k, auroc_fold=float(roc_auc_score(y[te], oof[te])))
        if not record:
            info.pop("genes_bell")
            info.pop("genes_valley")
        folds.append(info)
    return {"auroc": float(roc_auc_score(y, oof)), "auprc": float(average_precision_score(y, oof)), "prevalence": float(y.mean()),
            "n_pos": int(y.sum()), "n": int(y.size), "folds": folds}
