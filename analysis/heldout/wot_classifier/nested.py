#!/usr/bin/env python
"""Fully nested 20-gene WOT classifier (Methods, "Classifiers"; Fig. 5c). One driver, four commands:

    python nested.py glm_check serum|2i             # fidelity of the NumPy NB GLM vs the stored glmGamPoi fit (all fitted cells;
                                                    #   estimator check of result table R2)
    python nested.py allcell serum|2i               # non-nested procedure (nuisance fits on all cells) re-run on the real boundary,
                                                    #   with the glmGamPoi and with the NumPy all-cell fit (comparison only)
    python nested.py nested serum|2i --workers 6    # real boundary + 100 null sets, every fitted quantity inside the folds
    python nested.py summary serum|2i

Question: can 10 bell and 10 valley genes, chosen without seeing the held-out cells of a cross-validation fold,
separate the count-split gateway cells of MET|iPSC from their flanks better than they separate the contact cells of
depth-matched pseudo-boundaries (100 null sets of nulls_and_fate/wot_nulls, type a)? Features are log1p(CP10k) of
the 20 genes on the test-part counts; logistic regression (balanced class weights) in 5-fold stratified CV; the
real AUROC is compared with the null AUROCs (p = (1 + #null >= real) / (1 + n_null)).

Inputs: heldout/wot outputs (training/test parts, v2_<cond>_gateway_cells.npy, the stored glmGamPoi fit and the
non-nested classifier summary classifier_<cond>_tmm_groups.json), nulls/wot/null_sets, wot_cellcycle gene lists.
Outputs (work_dir/heldout/wot_classifier/out/): d1_<cond>.json (glm_check), r0_d2_<cond>.json (allcell),
nested_<cond>.jsonl (one line per set, checkpoint), nested_<cond>_real_folds.json, nested_<cond>.json (summary).

Modes of ``cv_auc``:
  fixed  = non-nested: phi/gamma from an all-cell fit (the stored glmGamPoi fit, or the NumPy NB GLM fitted on all fitted
           cells), S/G2M scored on all cells, gene universe of that fit.
  nested = per CV fold, S/G2M (scanpy on the CV-training cells' CS-train counts), tmm_groups offset, gene universe,
           phi and gamma (NumPy NB GLM) all fitted on the CV-training cells only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "heldout" / "wot"))
sys.path.insert(0, str(HERE))
os.environ.setdefault("WOT_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(P.out("heldout/wot_classifier") / "logs" / "numba_cache"))
import wotlib as W  # noqa: E402  (heldout/wot/wotlib.py; the copy used for this run was identical)
import v2core as V  # noqa: E402  (heldout/wot/v2core.py; identical copy; patches de._covariate_offset)
import nbglm  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import de  # noqa: E402

STEP = P.out("heldout/wot_classifier")
OUT = STEP / "out"
S4 = W.STEP4 / "out"
NS = W.STEP3 / "null_sets"
OT = V.OFFTAG
assert OT == "tmm_groups", OT
CC_LISTS = json.loads(W.CC_LISTS.read_text())


def log(tag, msg):
    W.log(tag, msg)


# ----------------------------------------------------------------------------- per-process state
_C = _ST = _TRAIN = _COND = None


def _init(cond, need_st=True):
    global _C, _ST, _TRAIN, _COND
    _COND = cond
    _C = V.Cond(cond, latent="none")
    _TRAIN = W.fold_store(cond, "train")
    _ST = V.load_scoreT(_C, S4 / f"v2_{cond}_fit_{OT}.csv.gz") if need_st else None


class FixedST:
    """phi/gamma/gene universe container with the attributes cv_auc reads from v2core.ScoreT."""

    def __init__(self, gnames, phi, gamma: pd.DataFrame, genes_all):
        pos = {g: j for j, g in enumerate(genes_all)}
        self.gnames = np.asarray(gnames).astype(str)
        self.gcols = np.array([pos[g] for g in self.gnames])
        self.phi = np.asarray(phi, dtype=np.float64)
        self.gamma = gamma.reset_index(drop=True)


# ----------------------------------------------------------------------------- nested S/G2M
def cc_scores(rows):
    """scanpy score_genes_cell_cycle on CS-train log1p(CP10k) (all genes) of ``rows`` only; same call as split_train.py."""
    import anndata as ad
    import scanpy as sc

    X = _TRAIN.rows(np.asarray(rows, dtype=np.int64), dtype=np.float32)
    Lt = np.asarray(X.sum(1)).ravel()
    X = sparse.diags(1e4 / np.maximum(Lt, 1)) @ X
    X = sparse.csr_matrix(X, dtype=np.float32)
    X.data = np.log1p(X.data)
    obs = pd.DataFrame(index=pd.Index([f"c{r}" for r in rows]))
    A = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=_C.genes))
    sc.settings.verbosity = 0
    sc.tl.score_genes_cell_cycle(A, s_genes=CC_LISTS["S_genes"], g2m_genes=CC_LISTS["G2M_genes"], random_state=0)
    return A.obs["S_score"].to_numpy(dtype=np.float64), A.obs["G2M_score"].to_numpy(dtype=np.float64)


# ----------------------------------------------------------------------------- data of one set
def set_data(gw, fa, fb, thin=None):
    """Test-part counts (all genes), library sizes, groups and labels (gateway = 1) of one set. ``thin`` = (reference
    library sizes, seed): the contact cells of a null set are thinned to the library-size quantiles of the real gateway cells."""
    C = _C
    rows = np.concatenate([gw, fa, fb]).astype(np.int64)
    X = C.test.rows(rows)
    L = C.L_test[rows].astype(np.float64).copy()
    if thin is not None:
        tgt = W.thin_targets(L[:gw.size], thin[0])
        Vt, _ = W.thin_rows(X[:gw.size], L[:gw.size], tgt, thin[1])
        X = sparse.vstack([Vt, X[gw.size:]], format="csr")
        L[:gw.size] = np.asarray(Vt.sum(axis=1)).ravel()
    grp = np.repeat(["gateway", "A_flank", "B_flank"], [gw.size, fa.size, fb.size])
    y = (grp == "gateway").astype(int)
    return rows, sparse.csr_matrix(X), L, grp, y


def top20(r):
    """10 genes with the smallest bell p and 10 further genes with the smallest valley p."""
    top_b = r.sort_values("p_bell", kind="stable")["gene"].head(10).tolist()
    top_v = [g for g in r.sort_values("p_valley", kind="stable")["gene"] if g not in top_b][:10]
    return top_b, top_v


def classify(F, y, tr, te):
    """Logistic regression on features standardised with training-fold mean and SD; decision values of ``te``."""
    from sklearn.linear_model import LogisticRegression

    mu, sd = F[tr].mean(0), F[tr].std(0)
    sd[sd == 0] = 1
    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit((F[tr] - mu) / sd, y[tr])
    return clf.decision_function((F[te] - mu) / sd)


def nested_fold(rows, X, L, grp, tr, record=False):
    """Every fitted quantity from the CV-training cells ``tr``. Returns (gene column indices, info)."""
    C = _C
    t0 = time.time()
    rtr = rows[tr]
    S_tr, G_tr = cc_scores(rtr)
    Xtr = X[tr]
    off = V.log_offset(Xtr, L[tr], grp[tr])  # tmm_groups on CV-training cells
    n_tr = tr.size
    det = np.asarray((Xtr > 0).sum(0)).ravel()
    gidx = np.flatnonzero(det >= max(V.DE_CFG.min_cells, int(np.ceil(V.DE_CFG.min_detect_frac * n_tr))))  # gene universe
    Yg = Xtr[:, gidx]
    b_tr = C.batch[rtr]
    fit = nbglm.fit(Yg, off, grp[tr], {"S": S_tr, "G2M": G_tr}, b_tr)  # phi, gamma
    gamma = pd.DataFrame(fit["gamma"], columns=fit["gamma_names"])
    cov = pd.DataFrame({"log_L": off, "S": S_tr, "G2M": G_tr, "batch": b_tr})
    r = de.score_test(Yg, C.genes[gidx], grp[tr], fit["phi"], off, gamma=gamma, covars=cov, cfg=V.DE_CFG)  # score test
    top_b, top_v = top20(r)  # 10 bell + 10 valley genes
    pos = {g: j for j, g in enumerate(C.genes)}
    cols = np.array([pos[g] for g in top_b + top_v])
    info = {"n_train": int(n_tr), "n_universe": int(gidx.size), "n_tested": int(len(r)), "n_batch_levels": len(fit["design"]["batch_levels"]),
            "cont_used": fit["design"]["cont"], "converged_share": float(fit["converged"].mean()),
            "median_phi": float(np.median(fit["phi"])), "fit_seconds": round(time.time() - t0, 1)}
    if record:
        info.update({"genes_bell": top_b, "genes_valley": top_v,
                     "r_S_vs_allcell": float(np.corrcoef(S_tr, C.S[rtr])[0, 1]), "r_G2M_vs_allcell": float(np.corrcoef(G_tr, C.G2M[rtr])[0, 1])})
        if _ST is not None:
            from scipy.stats import spearmanr

            ref = pd.Series(_ST.phi, index=_ST.gnames)
            mine = pd.Series(fit["phi"], index=C.genes[gidx])
            com = ref.index.intersection(mine.index)
            info["phi_spearman_vs_allcell_glmGamPoi"] = float(spearmanr(ref[com], mine[com])[0])
            info["n_genes_common_with_allcell_fit"] = int(com.size)
    return cols, info


def fixed_fold(ST, rows, X, L, grp, tr):
    """Non-nested ranking (mode "fixed"): phi/gamma fixed from an all-cell fit, all-cell S/G2M, universe of that fit."""
    C = _C
    Xg = X[:, ST.gcols].tocsc()
    cov = C.covars(rows[tr], X_all=X[tr], L_override=L[tr], groups=grp[tr])
    r = de.score_test(Xg[tr], ST.gnames, grp[tr], ST.phi, cov["log_L"].to_numpy(), gamma=ST.gamma, covars=cov, cfg=V.DE_CFG)
    top_b, top_v = top20(r)
    pos = {g: j for j, g in enumerate(C.genes)}
    return np.array([pos[g] for g in top_b + top_v]), {"genes_bell": top_b, "genes_valley": top_v, "n_tested": int(len(r))}


def cv_auc(gw, fa, fb, thin=None, mode="nested", ST=None, seed=0, record=False):
    """5-fold stratified CV of the 20-gene classifier on one set (gateway vs flank cells). Genes are chosen on the
    training cells of each fold (``mode``, see the module docstring). Returns (AUROC/AUPRC of the out-of-fold scores, fold records)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    rows, X, L, grp, y = set_data(gw, fa, fb, thin)
    oof = np.zeros(rows.size)
    fold_auc, folds = [], []
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(np.zeros(rows.size), y)):
        if mode == "nested":
            cols, info = nested_fold(rows, X, L, grp, tr, record=record)
        else:
            cols, info = fixed_fold(ST, rows, X, L, grp, tr)
        F = np.log1p(X[:, cols].toarray() / L[:, None] * 1e4)
        oof[te] = classify(F, y, tr, te)
        fold_auc.append(float(roc_auc_score(y[te], oof[te])))
        info["fold"] = k
        info["auroc_fold"] = fold_auc[-1]
        folds.append(info)
    out = {"auroc": float(roc_auc_score(y, oof)), "auprc": float(average_precision_score(y, oof)),
           "auroc_fold_mean": float(np.mean(fold_auc)), "prevalence": float(y.mean()), "n_pos": int(y.sum()), "n": int(y.size)}
    return out, folds


# ----------------------------------------------------------------------------- sets
def real_groups(C):
    """Gateway, A-flank and B-flank rows of the observed count-split set (run_v2_real.py)."""
    gw_obs = np.load(S4 / f"v2_{C.cond}_gateway_cells.npy")
    return V.fitted_rows(V.groups_for(C.n, gw_obs, C.labels, W.A, W.B))


def jobs_for(cond, C, n_null=100):
    """The real set plus the first ``n_null`` null sets (by set id), each with its thinning seed."""
    g, fa, fb = real_groups(C)
    jobs = [{"key": "real", "gw": g, "fa": fa, "fb": fb, "ref_L": None, "thin_seed": None}]
    idx = pd.read_csv(NS / f"v2_{cond}_a_index.csv").sort_values("set_id").head(n_null)
    cells = pd.read_parquet(NS / f"v2_{cond}_a_cells.parquet")
    cells = cells[cells.set_id.isin(idx.set_id)]
    ref_L = C.L_test[g]
    for _, r in idx.iterrows():
        cs = cells[cells.set_id == r.set_id]
        jobs.append({"key": f"null{r.set_id}", "gw": cs.cell[cs.role == "contact"].to_numpy(), "fa": cs.cell[cs.role == "flank_a"].to_numpy(),
                     "fb": cs.cell[cs.role == "flank_b"].to_numpy(), "ref_L": ref_L, "thin_seed": int(r.thin_seed)})
    return jobs


def _nested_job(j):
    """Nested CV of one set in a worker process (state from _init)."""
    t0 = time.time()
    thin = None if j["ref_L"] is None else (np.asarray(j["ref_L"]), j["thin_seed"])
    rec = j["key"] == "real"
    r, folds = cv_auc(np.asarray(j["gw"]), np.asarray(j["fa"]), np.asarray(j["fb"]), thin=thin, mode="nested", record=rec)
    slim = [{k: f[k] for k in ("fold", "auroc_fold", "n_train", "n_universe", "n_batch_levels", "converged_share", "median_phi", "fit_seconds")} for f in folds]
    res = {"key": j["key"], **r, "folds": slim, "seconds": round(time.time() - t0, 1)}
    if rec:
        V.save_json(OUT / f"nested_{_COND}_real_folds.json", {"key": "real", **r, "folds": folds})
    return res


# ----------------------------------------------------------------------------- commands
def numpy_fullfit(cond):
    """NumPy NB GLM on all fitted cells of the real boundary with the non-nested inputs (glm_check / allcell). Cached in out/."""
    path = OUT / f"numpy_fullfit_{cond}.npz"
    C, ST = _C, _ST
    if path.exists():
        z = np.load(path, allow_pickle=False)
        gamma = pd.DataFrame(z["gamma"], columns=[str(x) for x in z["gamma_names"]])
        return FixedST(z["genes"], z["phi"], gamma, C.genes), json.loads(str(z["meta"]))
    g, fa, fb = real_groups(C)
    rows, X, L, grp, y = set_data(g, fa, fb)
    cov = C.covars(rows, X_all=X, groups=grp)  # tmm_groups on all fitted cells, all-cell S/G2M
    t0 = time.time()
    fit = nbglm.fit(X[:, ST.gcols], cov["log_L"].to_numpy(), grp, {"S": cov["S"].to_numpy(), "G2M": cov["G2M"].to_numpy()}, cov["batch"].to_numpy())
    meta = {"seconds": round(time.time() - t0, 1), "converged_share": float(fit["converged"].mean()), "design": fit["design"],
            "median_iter": float(np.median(fit["n_iter"]))}
    np.savez(path, genes=ST.gnames, phi=fit["phi"], gamma=fit["gamma"], gamma_names=np.array(fit["gamma_names"]), meta=json.dumps(meta))
    gamma = pd.DataFrame(fit["gamma"], columns=fit["gamma_names"])
    return FixedST(ST.gnames, fit["phi"], gamma, C.genes), meta


def cmd_glm_check(cond):
    """Compare phi, covariate effects and score-test p values of the NumPy fit with the stored glmGamPoi fit;
    acceptance thresholds are written with the result."""
    from scipy.stats import pearsonr, spearmanr

    _init(cond)
    C, ST = _C, _ST
    tag = f"glm-check-{cond}"
    NP, meta = numpy_fullfit(cond)
    log(tag, f"NumPy all-cell fit: {meta}")
    g, fa, fb = real_groups(C)
    rows, X, L, grp, y = set_data(g, fa, fb)
    mean = np.asarray(X[:, ST.gcols].mean(0)).ravel()
    sel = mean >= 0.1
    out = {"cond": cond, "n_genes": int(ST.gnames.size), "n_genes_mean_ge_0.1": int(sel.sum()), "numpy_fit": meta,
           "phi_spearman_mean_ge_0.1": float(spearmanr(ST.phi[sel], NP.phi[sel])[0]),
           "phi_spearman_all": float(spearmanr(ST.phi, NP.phi)[0])}
    ok = sel & (ST.phi > 1e-6) & (NP.phi > 1e-6)
    out["phi_median_abs_log_ratio_mean_ge_0.1"] = float(np.median(np.abs(np.log(NP.phi[ok] / ST.phi[ok]))))
    for c in ("S", "G2M"):
        out[f"gamma_{c}_pearson_mean_ge_0.1"] = float(pearsonr(ST.gamma[c].to_numpy()[sel], NP.gamma[c].to_numpy()[sel])[0])
    bc = [c for c in ST.gamma.columns if c.startswith("batch") and c in NP.gamma.columns]
    a, b = ST.gamma.loc[sel, bc].to_numpy().ravel(), NP.gamma.loc[sel, bc].to_numpy().ravel()
    fin = (np.abs(a) < 10) & (np.abs(b) < 10)
    out["gamma_batch_pearson_mean_ge_0.1_finite"] = float(pearsonr(a[fin], b[fin])[0])
    cov = C.covars(rows, X_all=X, groups=grp)
    tabs = {}
    for nm, P in (("glmGamPoi", ST), ("numpy", NP)):
        tabs[nm] = de.score_test(X[:, P.gcols], P.gnames, grp, P.phi, cov["log_L"].to_numpy(), gamma=P.gamma, covars=cov, cfg=V.DE_CFG)
    m = tabs["glmGamPoi"].merge(tabs["numpy"], on="gene", suffixes=("_g", "_n"))
    mm = pd.Series(mean, index=ST.gnames)[m.gene].to_numpy()
    for c in ("p_A", "p_B"):
        a_, b_ = -np.log10(m[c + "_g"].clip(1e-300)).to_numpy(), -np.log10(m[c + "_n"].clip(1e-300)).to_numpy()
        out[f"score_{c}_spearman_neglog10"] = float(spearmanr(a_, b_)[0])
        out[f"score_{c}_spearman_neglog10_mean_ge_0.1"] = float(spearmanr(a_[mm >= 0.1], b_[mm >= 0.1])[0])
        out[f"score_{c}_spearman_neglog10_mean_lt_0.1"] = float(spearmanr(a_[mm < 0.1], b_[mm < 0.1])[0])
    for c in ("p_bell", "p_valley"):
        for k in (10, 50):
            sg = set(m.sort_values(c + "_g", kind="stable").gene.head(k))
            sn = set(m.sort_values(c + "_n", kind="stable").gene.head(k))
            out[f"top{k}_{c}_overlap"] = len(sg & sn)
    for c in ("bell", "valley"):
        out[f"n_{c}_glmGamPoi"], out[f"n_{c}_numpy"] = int(m[c + "_g"].sum()), int(m[c + "_n"].sum())
    out["acceptance"] = {"phi_spearman>=0.95": out["phi_spearman_mean_ge_0.1"] >= 0.95,
                         "gamma_S_r>=0.9": out["gamma_S_pearson_mean_ge_0.1"] >= 0.9, "gamma_G2M_r>=0.9": out["gamma_G2M_pearson_mean_ge_0.1"] >= 0.9,
                         "score_pA>=0.98": out["score_p_A_spearman_neglog10"] >= 0.98, "score_pB>=0.98": out["score_p_B_spearman_neglog10"] >= 0.98}
    out["accepted"] = bool(all(out["acceptance"].values()))
    V.save_json(OUT / f"d1_{cond}.json", out)
    log(tag, json.dumps(out))


def cmd_allcell(cond):
    """Rerun the non-nested classifier (glmGamPoi and NumPy all-cell fits) and check the stored AUROC to 6 decimals."""
    _init(cond)
    C, ST = _C, _ST
    tag = f"allcell-{cond}"
    NP, _ = numpy_fullfit(cond)
    g, fa, fb = real_groups(C)
    res = {"cond": cond}
    for nm, P in (("nonnested_glmGamPoi_allcell", ST), ("nonnested_numpy_allcell", NP)):
        t0 = time.time()
        r, folds = cv_auc(g, fa, fb, mode="fixed", ST=P)
        res[nm] = {**r, "folds": folds, "seconds": round(time.time() - t0, 1)}
        log(tag, f"{nm}: AUROC {r['auroc']:.6f} AUPRC {r['auprc']:.6f}")
    ref = json.loads((S4 / f"classifier_{cond}_{OT}.json").read_text())["real"]
    res["matches_nonnested_6dp"] = bool(abs(res["nonnested_glmGamPoi_allcell"]["auroc"] - ref["auroc"]) < 5e-7)
    res["nonnested_reported"] = ref
    V.save_json(OUT / f"r0_d2_{cond}.json", res)
    log(tag, f"re-run matches the stored non-nested classifier: {res['matches_nonnested_6dp']}")


def cmd_nested(cond, workers, n_null):
    """Nested CV of the real set and the null sets in parallel, checkpointed to nested_<cond>.jsonl; then the summary."""
    tag = f"nested-{cond}"
    C = V.Cond(cond, latent="none")
    jobs = jobs_for(cond, C, n_null)
    ck = OUT / f"nested_{cond}.jsonl"
    done = {}
    if ck.exists():
        for line in ck.read_text().splitlines():
            d = json.loads(line)
            done[d["key"]] = d
    todo = [j for j in jobs if j["key"] not in done]
    log(tag, f"{len(jobs)} sets ({len(todo)} to run), {workers} workers")
    from concurrent.futures import as_completed

    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(cond,)) as ex, open(ck, "a") as fh:
        futs = [ex.submit(_nested_job, j) for j in todo]  # checkpoint each set as soon as it finishes
        for k, fu in enumerate(as_completed(futs)):
            res = fu.result()
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            done[res["key"]] = res
            log(tag, f"{k + 1}/{len(todo)} {res['key']}: AUROC {res['auroc']:.4f} AUPRC {res['auprc']:.4f} ({res['seconds']} s)")
    cmd_summary(cond, n_null)


def cmd_summary(cond, n_null=100):
    """Real AUROC/AUPRC against the null distribution, with the non-nested result for comparison."""
    ck = OUT / f"nested_{cond}.jsonl"
    done = {}
    for line in ck.read_text().splitlines():
        d = json.loads(line)
        done[d["key"]] = d
    real = done["real"]
    nk = [k for k in done if k.startswith("null")]
    null = np.array([done[k]["auroc"] for k in nk])
    nullp = np.array([done[k]["auprc"] for k in nk])
    nonnested = json.loads((S4 / f"classifier_{cond}_{OT}.json").read_text())
    summ = {"cond": cond, "offset": OT, "real": {k: v for k, v in real.items() if k != "folds"}, "n_null": int(null.size),
            "null_auroc_median": float(np.median(null)), "null_auroc_q95": float(np.quantile(null, 0.95)),
            "null_auroc_mean": float(null.mean()), "null_auroc_max": float(null.max()), "null_auroc_q05": float(np.quantile(null, 0.05)),
            "null_auprc_median": float(np.median(nullp)), "null_auprc_q95": float(np.quantile(nullp, 0.95)),
            "p_auroc": float((1 + np.sum(null >= real["auroc"])) / (1 + null.size)),
            "p_auprc": float((1 + np.sum(nullp >= real["auprc"])) / (1 + nullp.size)),
            # pre-specified reporting rule: real AUROC above the 95th percentile of the null AUROCs
            "report_rule_met": bool(real["auroc"] > np.quantile(null, 0.95)),
            "comparison_nonnested": {"real_auroc": nonnested["real"]["auroc"], "real_auprc": nonnested["real"]["auprc"],
                                     "null_auroc_q95": nonnested["null_auroc_q95"], "null_auroc_median": nonnested["null_auroc_median"],
                                     "null_auprc_q95": nonnested["null_auprc_q95"], "p_auroc": nonnested["p_auroc"]},
            "complete": bool(null.size == n_null)}
    V.save_json(OUT / f"nested_{cond}.json", summ)
    log(f"summary-{cond}", json.dumps({k: v for k, v in summ.items() if k != "real"}) + f" real {summ['real']}")
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["glm_check", "allcell", "nested", "summary"])
    ap.add_argument("cond", choices=["serum", "2i"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n_null", type=int, default=100)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "glm_check":
        cmd_glm_check(a.cond)
    elif a.cmd == "allcell":
        cmd_allcell(a.cond)
    elif a.cmd == "nested":
        cmd_nested(a.cond, a.workers, a.n_null)
    else:
        cmd_summary(a.cond, a.n_null)
