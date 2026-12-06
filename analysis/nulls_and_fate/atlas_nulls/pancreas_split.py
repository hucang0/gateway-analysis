#!/usr/bin/env python
"""Pancreas E15.5 and E14.5: negative-binomial count split within each dataset and the boundary-level test
(boundary-level p-values in Fig. 11 and result table R3 via assemble.py; count-split gene lists in result
table R2; Methods, "Count splitting and held-out designs" and "Boundary-level test and specificity nulls").

The training part of the split (eps = 0.5, config/split_choice.yaml) builds the BMI graph (a gene is on in a
cell if its training-part count is >= tau_UMI = 2, i.e. tau_absolute = 1), trains BMI-scVI and selects the
gateway cells; the test part carries the program test. Stages:
  split   NB count split (theta from split.estimate_theta on the full counts) and the per-population check of
          the train/test fold correlation against NB data simulated with the fitted parameters
  train   BMI-scVI on the training part (recipe of the original pancreas models)
  gate1   interface test on the training-part latent; S/G2M from the training part; 999 depth-matched
          hyperplane pseudo-boundaries in populations other than A and B (no program test)
  test    program test (glmGamPoi) on the test part with the configured offset
  nulls   T_obs = bell + valley calls of the score test on the test part (overdispersion and covariate effects
          fixed from the real boundary's test-part glmGamPoi fit) and the same statistic for every
          pseudo-boundary; p = (1 + #{T_null >= T_obs}) / (1 + n_null)

Outputs: work_dir/nulls/atlases/pancreas/<dataset>/ (folds, latent, trainfold_gate1.csv, covariates, null draws)
and its gate2_<offset>/ subfolder (testfold_genetest_<pair>.csv.gz, testfold_fit_<pair>.csv.gz, boundary_T.csv,
nullT_<pair>.csv). The table of the test-part bell and valley calls of both datasets that evidence_table/,
supplement/tables/ and robustness/threshold_depth/ read, nulls/atlases/pancreas/gene_calls_testfold_<offset>.csv
(dataset, pair, gene, direction, lfc_A, lfc_B, q, ...), is written from these tables by pancreas_calls.py once
both datasets are done.

Run (CUDA GPU for training):
  python pancreas_split.py pancreas      (7 pairs)
  python pancreas_split.py pancreas_e14  (3 pairs)
  [--stages split train gate1 test nulls] [--n-null 999]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["pancreas", "pancreas_e14"])
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--n-null", type=int, default=999)
ap.add_argument("--stages", nargs="*", default=["split", "train", "gate1", "test", "nulls"])
args = ap.parse_args()
C.limit(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import data, de, score  # noqa: E402
from _lib.core import split as sp  # noqa: E402

DS = args.dataset
CFG = C.datasets_cfg()[DS]
PATH = str(P.original(CFG["embedding"]))
if DS == "pancreas":
    PAIRS = [("Ngn3 low EP", "Ngn3 high EP"), ("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta"),
             ("Pre-endocrine", "Epsilon"), ("Alpha", "Epsilon"), ("Alpha", "Beta")]
    POPS = ["Ductal", "Ngn3 high EP", "Pre-endocrine", "Beta", "Alpha"]
    SPLIT_SEED, NULL_SEED0 = 1515, 9100  # count-split seed; seed of the pseudo-boundary draws (+ pair index)
else:
    PAIRS = [("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta")]
    POPS = ["Pre-endocrine", "Ngn3 high EP", "Ductal", "Ngn3 low EP", "Alpha"]
    SPLIT_SEED, NULL_SEED0 = 1414, 9200
W = C.OUT13 / "pancreas" / DS
W.mkdir(parents=True, exist_ok=True)
SPLIT_YAML = P.CONFIG / "split_choice.yaml"


def tag(a, b):
    return f"{a}__{b}".replace(" ", "_")


def split_params():
    """(eps, tau_UMI, yaml) of the count split; asserts that the BMI threshold on the training part is tau_UMI - 1."""
    y = yaml.safe_load(open(SPLIT_YAML))
    sp_ = y["split"]
    eps, tau = float(sp_["epsilon_train"]), int(sp_["tau_umi"])
    assert int(sp_["bmi_tau_absolute"]) == tau - 1, sp_
    return eps, tau, y


lab = data.read_obs_column(PATH, "clusters").astype(str)
var = data.read_var_names(PATH).astype(str)


def stage_split():
    """NB count split of the full counts into training and test parts, and the fold-correlation check."""
    eps, tau, y = split_params()
    X = data.read_counts_rows(PATH, np.arange(lab.size)).astype(np.int64)
    theta = sp.estimate_theta(X)
    Xtr, Xte = sp.nb_countsplit(X, eps, theta, seed=SPLIT_SEED)
    sparse.save_npz(W / "fold_train.npz", Xtr)
    sparse.save_npz(W / "fold_test.npz", Xte)
    np.save(W / "theta.npy", theta)
    pops = {p: np.flatnonzero(lab == p) for p in POPS}
    fc = C.fold_corr_check(Xtr, Xte, pops, eps, theta, seed=SPLIT_SEED)
    fc.to_csv(W / "fold_correlation_check.csv", index=False)
    json.dump({"eps": eps, "tau_UMI": tau, "split_choice_yaml": y, "split_seed": SPLIT_SEED, "split_choice_sha256": C.sha256(SPLIT_YAML)},
              open(W / "split_info.json", "w"), indent=2, default=str)
    C.log(f"split eps={eps} tau_UMI={tau}; train/test totals {Xtr.sum()}/{Xte.sum()}")
    print(fc.to_string())


def stage_train():
    """BMI-scVI on the training part (2,000 HVGs, BMI tau_absolute = tau_UMI - 1)."""
    eps, tau, _ = split_params()
    Xtr = sparse.load_npz(W / "fold_train.npz").tocsr()
    tr = C.train_bmi_scvi(Xtr, var, n_hvg=2000, tau_absolute=tau - 1, prof=C.PANCREAS_PROFILE, seed=42, batch=None)
    tr.pop("model")
    np.savez_compressed(W / "train_latent.npz", Z=tr["Z"], hvg=tr["hvg"])
    json.dump({k: v for k, v in tr.items() if k not in ("Z", "hvg")} | {"tau_absolute": tau - 1}, open(W / "train_info.json", "w"), indent=2, default=str)
    C.log(f"trained: epochs {tr['epochs']}, {tr['fit_seconds']:.0f}s; graph {tr['graph_report']}")


def stage_gate1():
    """Interface test on the training-fold latent, S/G2M from the training fold, null draws (no program test)."""
    Z = np.load(W / "train_latent.npz", allow_pickle=True)["Z"]
    Xtr = sparse.load_npz(W / "fold_train.npz").tocsr()
    Xte = sparse.load_npz(W / "fold_test.npz").tocsr()
    P = C.locked_params()
    idx, _ = score.knn_graph(Z, k=30, n_jobs=C.THREADS)
    rows, comps = [], []
    for a, b in PAIRS:
        r = score.Gate1Precomputed(idx, lab, a, b, Z=Z, n_perm=P.n_perm, seed=0).evaluate(P)
        rows.append({"pair": f"{a}|{b}", **r.summary(), "third_state_flag_full_data": (DS, f"{a}|{b}") in C.FLAGGED})
        ct = r.components_table()
        if len(ct):
            comps.append(ct)
        np.save(W / f"gateway_{tag(a, b)}.npy", r.gateway_cells)
        C.log(f"train-fold interface test {a}|{b}: pass={r.passed} J={r.coherence['J']:.3f} C={r.n_contact} G={r.n_gateway} flag={r.flagged}")
    pd.DataFrame(rows).to_csv(W / "trainfold_gate1.csv", index=False)
    if comps:
        pd.concat(comps).to_csv(W / "trainfold_gate1_components.csv", index=False)
    S, G2M, cc = C.cell_cycle_scores(Xtr, var, seed=0)
    cov = de.covariates_frame(Xte, S=S, G2M=G2M)  # log_L of the test fold (logL offset); S, G2M from the training fold
    cov["lib_train"] = np.asarray(Xtr.sum(1)).ravel()
    cov.to_csv(W / "covariates_test.csv.gz", index=False)
    json.dump({"cell_cycle": cc}, open(W / "gate1_meta.json", "w"), indent=2)
    lib_tr = cov["lib_train"].to_numpy()
    info_all = {}
    for i, (a, b) in enumerate(PAIRS):
        g = np.load(W / f"gateway_{tag(a, b)}.npy")
        if g.size == 0:
            continue
        n = int(g.size)
        med = float(np.median(lib_tr[g]))
        # null populations: other cell types with at least 3x the gateway size
        elig = [p for p in POPS if p not in (a, b) and (lab == p).sum() >= 3 * n]
        draws, info = C.split_null_draws(Z, {p: np.flatnonzero(lab == p) for p in elig}, n, args.n_null, lib_tr, med, seed=NULL_SEED0 + i)
        info["eligible"] = elig
        info_all[f"{a}|{b}"] = info
        with open(W / f"nulldraws_{tag(a, b)}.pkl", "wb") as fh:
            import pickle
            pickle.dump(draws, fh)
        C.log(f"[{a}|{b}] n={n} eligible {elig}; null draws accepted {info['n_accepted']}/{info['n_tries']}")
    json.dump(info_all, open(W / "nulldraw_info.json", "w"), indent=2)


def G2():
    """Output folder of the program-test stages for the configured offset (gate2_<offset>)."""
    d = W / f"gate2_{C.offset_method()}"
    d.mkdir(exist_ok=True)
    return d


def stage_test():
    """Program test (glmGamPoi) on the test fold with the chosen offset."""
    method = C.offset_method()
    Xte = sparse.load_npz(W / "fold_test.npz").tocsr()
    cov = pd.read_csv(W / "covariates_test.csv.gz").drop(columns=["lib_train"])
    jobs, keys = [], []
    for a, b in PAIRS:
        g = np.load(W / f"gateway_{tag(a, b)}.npy")
        if g.size == 0:
            continue
        grp = de.make_groups(lab.size, g, lab, a, b, max_flank=5000, seed=42)
        cells = np.flatnonzero(grp != "")
        jobs.append({"cells": cells, "group": grp[cells]})
        keys.append((a, b))
    res = C.gate2_defit(Xte, var, cov, jobs, method=method, workers=args.workers)
    summ = []
    for (a, b), (called, fit, off) in zip(keys, res):
        t = tag(a, b)
        called.to_csv(G2() / f"testfold_genetest_{t}.csv.gz", index=False)
        fit.to_csv(G2() / f"testfold_fit_{t}.csv.gz", index=False)
        summ.append({"pair": f"{a}|{b}", "offset": method, "n_gateway": int(np.sum(jobs[keys.index((a, b))]["group"] == "gateway")), "n_tested": len(called),
                     "n_bell": int(called["bell"].sum()), "n_valley": int(called["valley"].sum()), "T_glmGamPoi": called.attrs["T"],
                     "covariates": called.attrs["covariates_used"]})
        C.log(summ[-1])
    pd.DataFrame(summ).to_csv(G2() / "testfold_genetest_summary.csv", index=False)


def stage_nulls():
    """Boundary-level T of the real boundary and of the pseudo-boundaries (score test on the test part) and
    the boundary-level p; writes nullT_<pair>.csv and boundary_T.csv."""
    import pickle

    method = C.offset_method()
    Xte = sparse.load_npz(W / "fold_test.npz").tocsr()
    cov = pd.read_csv(W / "covariates_test.csv.gz")
    cov.pop("lib_train")
    base = cov["log_L"].to_numpy()
    gsum = pd.read_csv(G2() / "testfold_genetest_summary.csv").set_index("pair")
    out = []
    for i, (a, b) in enumerate(PAIRS):
        t = tag(a, b)
        g = np.load(W / f"gateway_{t}.npy")
        if g.size == 0:
            out.append({"pair": f"{a}|{b}", "n_gateway": 0, "T_obs": 0, "n_null": 0, "p_boundary": 1.0, "note": "training-fold Gate 1 failed"})
            continue
        fit = pd.read_csv(G2() / f"testfold_fit_{t}.csv.gz")
        gf, phi, gam = C.fixed_from_fit(fit)
        Xf = C.restrict_counts_to(Xte, var, gf)
        grp = de.make_groups(lab.size, g, lab, a, b, max_flank=5000, seed=42)
        off = C.score_offset(Xte, grp, method=method, var=var, base_logL=base)
        r_obs = C.score_test_gpu(Xf, gf, grp, phi, off, gamma=gam, covars=cov)
        T_obs = r_obs.attrs["T"]
        r_obs.to_csv(G2() / f"testfold_scoretest_{t}.csv.gz", index=False)
        draws = pickle.load(open(W / f"nulldraws_{t}.pkl", "rb"))
        info = json.load(open(W / "nulldraw_info.json"))[f"{a}|{b}"]
        rows = []
        t1 = time.time()
        ggs = [C.groups_from_sets(lab.size, dr["contact"], dr["flank_a"], dr["flank_b"]) for dr in draws]
        offs = C.batched_offsets(Xte, ggs, method, base_logL=base, workers=args.workers)
        for j, (dr, gg, offn) in enumerate(zip(draws, ggs, offs)):
            rn = C.score_test_gpu(Xf, gf, gg, phi, offn, gamma=gam, covars=cov)
            rows.append({"draw": j, "pop": dr["pop"], "q": dr["q"], "med_lib_train": dr["med_lib"], "n_flank_a": dr["flank_a"].size,
                         "n_flank_b": dr["flank_b"].size, "n_bell": int(rn["bell"].sum()), "n_valley": int(rn["valley"].sum()), "T": rn.attrs["T"]})
        N = pd.DataFrame(rows)
        N.to_csv(G2() / f"nullT_{t}.csv", index=False)
        Tn = N["T"].to_numpy() if len(N) else np.zeros(0)
        p = de.boundary_pvalue(T_obs, Tn) if Tn.size else np.nan
        out.append({"pair": f"{a}|{b}", "offset": method, "n_gateway": int(g.size), "K_tested": int(len(r_obs)), "T_obs": int(T_obs), "n_null": int(Tn.size),
                    "p_boundary": p, "null_T_q95": float(np.quantile(Tn, 0.95)) if Tn.size else np.nan, "null_T_max": int(Tn.max()) if Tn.size else np.nan,
                    "null_frac_T_gt0": float(np.mean(Tn > 0)) if Tn.size else np.nan, "eligible_pops": ";".join(info["eligible"]),
                    "null_acceptance": info["n_accepted"] / max(info["n_tries"], 1), "seconds": time.time() - t1,
                    "T_obs_glmGamPoi": int(gsum.loc[f"{a}|{b}", "T_glmGamPoi"])})
        C.log(out[-1])
    pd.DataFrame(out).to_csv(G2() / "boundary_T.csv", index=False)


if __name__ == "__main__":
    for st in args.stages:
        C.log(f"== {DS}: {st}")
        {"split": stage_split, "train": stage_train, "gate1": stage_gate1, "test": stage_test, "nulls": stage_nulls}[st]()
