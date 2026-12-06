"""Workflow pieces on the WOT count split (library module): cell selection on the training part, program test and
score-statistic path on the test part. Used by run_v2_real.py, run_ii.py, heldout/wot_classifier and
nulls_and_fate/wot_nulls.

"v2" in this module's name and in the output prefix ``v2_`` marks the two-stage workflow of the paper (interface
test, then program test), as opposed to the original top-percentile procedure. Importing this module replaces
``_lib.core.de._covariate_offset`` with a faster equivalent (end of file).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import wotlib as W  # noqa: E402
from _lib.core import de, score  # noqa: E402

DE_CFG = de.DEConfig()  # lfc 0.5 (log2), FDR 0.05, detect >= max(3, 1%), covariates S, G2M, batch

# ----------------------------------------------------------------------------- offset (parameter)
# Program-test offset from config/offset_choice.yaml (composition-robust offset; Methods, "Program test: bell and valley
# genes"). Without that file the offset is log L ("logL", not used in the paper).
OFFSET_YAML = P.CONFIG / "offset_choice.yaml"


def offset_spec() -> dict:
    import yaml

    if OFFSET_YAML.exists():
        d = yaml.safe_load(OFFSET_YAML.read_text())
        return {"method": d.get("offset", d.get("method", "unknown")), "source": str(OFFSET_YAML), "raw": d}
    return {"method": "logL", "source": "default (offset_choice.yaml absent; superseded)", "raw": None}


OFFSET = offset_spec()
OFFTAG = "logL" if OFFSET["method"] == "logL" else str(OFFSET["method"])


def log_offset(X_all, L_full, groups=None):
    """Per-cell natural-log offset for the fitted cells (one job). X_all: their counts over ALL genes (after any
    thinning); L_full: their total UMIs; groups: gateway/A_flank/B_flank (needed by group-aware methods).
    Uses _lib.core.de.job_offsets for every method other than logL."""
    if OFFSET["method"] == "logL":
        return np.log(np.maximum(np.asarray(L_full, dtype=np.float64), 1.0))
    X_all = sparse.csr_matrix(X_all)
    g = None if groups is None else np.asarray(groups).astype(str)
    return de.job_offsets(X_all, [np.arange(X_all.shape[0])], [g], OFFSET["method"])[0]


class Cond:
    """Everything about one condition's split needed for selection and testing: cell table, training-part latent
    (``latent="train"``; any other value skips it), S/G2M scored on the training part, fold library sizes, batch
    (sequencing library), labels and the test-part store. Rows follow the embedding's cell order."""

    def __init__(self, cond: str, latent: str = "train"):
        self.cond = cond
        self.tab = W.cells(cond)
        self.genes = W.genes()
        self.n = len(self.tab)
        d = W.STEP4 / "out" / f"train_{cond}"
        self.Z = np.load(d / "latent.npy") if latent == "train" else None
        cc = pd.read_parquet(d / "cellcycle_train.parquet")
        self.S, self.G2M = cc["S"].to_numpy(), cc["G2M"].to_numpy()
        ls = pd.read_parquet(d / "fold_libsizes.parquet")
        self.L_train, self.L_test = ls["L_train"].to_numpy(), ls["L_test"].to_numpy()
        self.batch = self.tab["library"].to_numpy().astype(str)
        self.labels = self.tab["wot_fine"].to_numpy().astype(str)
        self.test = W.fold_store(cond, "test")
        self._knn = None

    def knn(self, n_jobs: int = 3):
        if self._knn is None:
            self._knn = score.knn_graph(self.Z, k=30, n_jobs=n_jobs)
        return self._knn

    def gate1(self, labels, a, b, seed: int = 0):
        """Locked interface test on the training-part latent (k = 30)."""
        P = score.Gate1Params.from_yaml(W.GATE1_YAML)
        idx, dist = self.knn()
        return score.gate1(labels, a, b, P, Z=self.Z, idx=idx, dist=dist, seed=seed)

    def covars(self, rows, X_all=None, L_override=None, groups=None):
        """Covariates for the fitted rows; ``log_L`` holds the offset (log L or the chosen robust offset)."""
        L = self.L_test[rows] if L_override is None else L_override
        off = np.log(L) if X_all is None else log_offset(X_all, L, groups)
        return pd.DataFrame({"log_L": off, "S": self.S[rows], "G2M": self.G2M[rows], "batch": self.batch[rows]})


def groups_for(n, gw, labels, a, b):
    """gateway / A_flank / B_flank per cell (flanks: A and B cells outside the gateway set, at most 5,000 each, seed 42)."""
    return de.make_groups(n, gw, labels, a, b, max_flank=5000, seed=42)


def fitted_rows(groups):
    """Row indices of the gateway, A-flank and B-flank cells."""
    g = np.asarray(groups).astype(str)
    gw, fa, fb = (np.flatnonzero(g == k) for k in ("gateway", "A_flank", "B_flank"))
    return gw, fa, fb


R_LOCAL = Path(__file__).resolve().parent / "wot_glmgampoi.R"


def glm_chunked(X, gene_names, cov, grp, cfg=DE_CFG, n_chunks: int = 6, mode: str = "defit", seed: int = 0):
    """glmGamPoi gene test (model and tests of _lib.core.de; local 'defit' backend wot_glmgampoi.R) on random gene
    chunks in parallel R sessions. The group-blind detection filter of the library backend is applied first (identical
    rule), so chunking only changes the gene set over which glmGamPoi's QL dispersion shrinkage is fitted. The offset
    is ``cov['log_L']``, computed beforehand on all genes. Returns (raw de table, fit table)."""
    import shutil
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    X = sparse.csr_matrix(X)
    n = X.shape[0]
    det = np.asarray((X > 0).sum(axis=0)).ravel()
    keep = np.flatnonzero(det >= max(cfg.min_cells, int(np.ceil(cfg.min_detect_frac * n))))
    keep = np.random.default_rng(seed).permutation(keep)
    chunks = [np.sort(c) for c in np.array_split(keep, n_chunks)]
    job = [{"cells": np.arange(n), "group": np.asarray(grp).astype(str)}]

    def _one(cols):
        td = Path(tempfile.mkdtemp(prefix="wot_de_"))
        try:
            de._write_inputs(td, X[:, cols], np.asarray(gene_names)[cols], cov, job, cfg)
            cp = subprocess.run([de.RSCRIPT, str(R_LOCAL), str(td), str(td / "out"), mode], capture_output=True, text=True,
                                env=de._r_env(1), timeout=48 * 3600)
            if cp.returncode != 0:
                raise RuntimeError(cp.stderr[-3000:])
            meta = (td / "out" / "meta_0.txt").read_text().splitlines()
            r = pd.read_csv(td / "out" / "job_0.csv") if mode in ("de", "defit") else None
            f = pd.read_csv(td / "out" / "fit_0.csv") if mode in ("fit", "defit") else None
            return r, f, meta
        finally:
            shutil.rmtree(td, ignore_errors=True)

    with ThreadPoolExecutor(len(chunks)) as ex:
        outs = list(ex.map(_one, chunks))
    res = pd.concat([o[0] for o in outs], ignore_index=True) if mode in ("de", "defit") else None
    fit = pd.concat([o[1] for o in outs], ignore_index=True) if mode in ("fit", "defit") else None
    meta = outs[0][2]
    attrs = {"covariates_used": meta[0], "fit_seconds_max_chunk": max(float(o[2][1]) for o in outs), "n_cells": n,
             "n_genes_tested": int(keep.size), "n_chunks": len(chunks), "offset": OFFTAG}
    if res is not None:
        res.attrs.update(attrs)
    if fit is not None:
        fit = fit.fillna(0.0)  # batch columns absent in a chunk cannot occur (same cells); defensive
        fit.attrs.update(attrs)
    return res, fit


def glm_gene_test(C: Cond, gw, fa, fb, cfg=DE_CFG, n_chunks: int = 6):
    """glmGamPoi gene test + coefficient table on the test fold. Returns (called table, fit table, rows, groups_rows)."""
    rows = np.concatenate([gw, fa, fb]).astype(np.int64)
    grp = np.repeat(["gateway", "A_flank", "B_flank"], [gw.size, fa.size, fb.size])
    X = C.test.rows(rows)
    cov = C.covars(rows, X_all=X, groups=grp)
    t0 = time.time()
    res, fit = glm_chunked(X, C.genes, cov, grp, cfg, n_chunks=n_chunks)
    called = de.call_genes(res, cfg)
    called.attrs.update(res.attrs)
    called.attrs["T"] = de.boundary_T(called)
    called.attrs["seconds"] = time.time() - t0
    return called, fit, rows, grp


class ScoreT:
    """T by the score fallback with phi/gamma fixed from an observed fit (Methods, "Boundary-level test and specificity nulls")."""

    def __init__(self, C: Cond, fit: pd.DataFrame, cfg=DE_CFG, levels=None):
        """``levels``: batch levels present among the observed fit's cells (to identify the reference level). Batch effects are
        re-centred per gene: glmGamPoi puts +-1e8 coefficients on genes whose reference library is all-zero
        (intercept -> -1e8), which overflow exp() when used as fixed offsets without the intercept. The score test
        is invariant to a per-gene constant added to every batch level (group means are re-estimated), so each gene's
        batch effects (reference level = 0, given an explicit column) are shifted by their median over levels."""
        self.C, self.cfg = C, cfg
        g, self.phi, gamma = de.fixed_parameters_from_fit(fit)
        gamma = gamma.fillna(0.0)
        bcols = [c for c in gamma.columns if c.startswith("batch")]
        if bcols:
            lv_fit = {c[len("batch"):] for c in bcols}
            if levels is None:
                raise ValueError("ScoreT needs the batch levels of the fitted cells (use load_scoreT)")
            ref = sorted(set(levels) - lv_fit)
            assert len(ref) == 1, f"expected one reference batch level, got {ref}"
            B = gamma[bcols].to_numpy(dtype=np.float64)
            allB = np.column_stack([B] + [np.zeros(B.shape[0])] * len(ref))
            shift = np.median(allB, axis=1)
            gamma[bcols] = B - shift[:, None]
            for r in ref:
                gamma[f"batch{r}"] = -shift
            self.batch_ref_levels = ref
            self.max_abs_batch_after = float(np.abs(gamma[[c for c in gamma.columns if c.startswith("batch")]].to_numpy()).max())
        self.gamma = gamma
        pos = {x: j for j, x in enumerate(C.genes)}
        self.gcols = np.array([pos[x] for x in g])
        self.gnames = g

    def table(self, gw, fa, fb, thin=None, X=None, L_full=None):
        """Score-test table for contact gw and flanks fa, fb (indices into the condition).
        ``thin``: (L_obs_test, seed) -> contact rows thinned to the observed test-fold library quantiles."""
        C = self.C
        rows = np.concatenate([gw, fa, fb]).astype(np.int64)
        if X is None:
            X = C.test.rows(rows)  # all genes (for library sizes after thinning)
        L = C.L_test[rows].astype(np.float64).copy() if L_full is None else L_full.copy()
        if thin is not None and gw.size:
            tgt = W.thin_targets(L[:gw.size], thin[0])
            V, _ = W.thin_rows(X[:gw.size], L[:gw.size], tgt, thin[1])
            X = sparse.vstack([V, X[gw.size:]], format="csr")
            L[:gw.size] = np.asarray(V.sum(axis=1)).ravel()
        grp = np.repeat(["gateway", "A_flank", "B_flank"], [gw.size, fa.size, fb.size])
        cov = C.covars(rows, X_all=X, L_override=L, groups=grp)
        res = de.score_test(X[:, self.gcols], self.gnames, grp, self.phi, cov["log_L"].to_numpy(), gamma=self.gamma, covars=cov, cfg=self.cfg)
        res.attrs["offset"] = OFFTAG
        return res

    def T(self, gw, fa, fb, thin=None):
        r = self.table(gw, fa, fb, thin=thin)
        return int(r.attrs["T"]), int(len(r)), int(r["bell"].sum()), int(r["valley"].sum())


def save_fit(path, fit: pd.DataFrame, C: Cond, rows) -> None:
    """Fit table plus a sidecar with the batch levels of the fitted cells (needed to re-centre batch effects)."""
    fit.to_csv(path, index=False)
    Path(str(path) + ".levels.json").write_text(json.dumps(sorted(set(C.batch[np.asarray(rows)]))))


def load_scoreT(C: Cond, path) -> "ScoreT":
    """ScoreT from a fit table written by save_fit (with its batch-level sidecar)."""
    lv = json.loads(Path(str(path) + ".levels.json").read_text())
    return ScoreT(C, pd.read_csv(path), levels=lv)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ----------------------------------------------------------------------------- local speed-up (_lib/core/de.py itself is not changed)
_orig_cov_offset = de._covariate_offset


def _fast_covariate_offset(gamma_rows, cov):
    """Same result as _lib.core.de._covariate_offset (numeric covariates x coefficients + batch-level lookup), but the
    batch part is one gather instead of a loop over ~60 level columns."""
    G = gamma_rows
    if not isinstance(G, pd.DataFrame):
        raise TypeError("gamma must be a DataFrame")
    total = np.zeros((len(cov), len(G)))
    bcols = []
    for col in G.columns:
        if col in cov.columns and np.issubdtype(cov[col].dtype, np.number):
            total += cov[col].to_numpy()[:, None] * G[col].to_numpy()[None, :]
        elif col.startswith("batch") and "batch" in cov.columns:
            bcols.append(col)
    if bcols:
        levels = pd.Index([c[len("batch"):] for c in bcols])
        Gb = np.vstack([G[bcols].to_numpy(dtype=np.float64).T, np.zeros((1, len(G)))])  # (levels + 1) x genes
        ix = levels.get_indexer(cov["batch"].astype(str).to_numpy())
        ix[ix < 0] = len(bcols)  # unknown level -> 0 (as in _lib.core.de)
        total += Gb[ix]
    return total


de._covariate_offset = _fast_covariate_offset
