#!/usr/bin/env python
"""Gastrulation held-out design, step 6 (run order in gastlib.py): the replication unit ("confirmation" in file and
folder names), gene-excluded replication set (Methods, "Count splitting and held-out designs"; Figs. 6 and 7).

    python confirmation.py

Interface test on Z_R (replication cells projected through the model trained without the discovery genes);
glmGamPoi program test on the replication counts; a discovery gene replicates if its one-sided p in the discovery
direction has BH q < 0.1 over the K discovery genes of the boundary (gastlib.confirm_frozen). Replication rate with
Wilson interval; expression-matched null of 1,000 sets of non-discovery genes, matched on mean and detection deciles
of the discovery unit; ``pass_P`` = bell rate >= 0.3 and above the null's 99th percentile. Also the score-path T_obs
for the boundary-level test (nulls_and_fate/gastrulation_nulls) and the coherence of the discovery genes in the
replication gateway cells.

Outputs (work_dir/heldout/gastrulation/out/run_<offset>/): replication.csv, coherence.csv and confirmation/
(gate1_confirmation*.csv, sets_<boundary>.npz, de_/fit_<boundary>.csv.gz, confirmed_<boundary>.csv,
matched_null_<boundary>.npy, T_obs_score_path.csv).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thread_caps import set_threads  # noqa: E402

set_threads(6)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gastlib as G  # noqa: E402
from _lib.core import coherence, de, score  # noqa: E402

OUT = None
DISC = None
N_NULL = 1000


def matched_null(stats: pd.DataFrame, frozen: pd.DataFrame, conf_table: pd.DataFrame, seed: int = 1, n_sets: int = N_NULL):
    """Null replication rates: ``n_sets`` draws of K non-discovery genes, each matched to one discovery gene on its
    (mean, detection) decile bin in the discovery unit (same mean decile if the bin is empty), tested exactly as the
    discovery genes (same directions, BH over K, q < 0.1). Returns (n_sets x 3): bell, valley and overall rates."""
    st = stats.reset_index(drop=True).copy()
    st["mbin"] = pd.qcut(st["mean"].rank(method="first"), 10, labels=False)
    st["dbin"] = pd.qcut(st["detect"].rank(method="first"), 10, labels=False)
    gi = {g: i for i, g in enumerate(st["gene"])}
    fz_set = set(frozen["gene"])
    pool = st[~st["gene"].isin(fz_set)]
    bins = {k: v["gene"].to_numpy() for k, v in pool.groupby(["mbin", "dbin"])}
    cand = []
    for g in frozen["gene"]:
        r = st.iloc[gi[g]]
        c = bins.get((r.mbin, r.dbin))
        if c is None or c.size == 0:
            c = pool.loc[pool.mbin == r.mbin, "gene"].to_numpy()
        cand.append(c)
    t = conf_table.set_index("gene")
    pb = t["p_bell"].to_dict()
    pv = t["p_valley"].to_dict()
    dirs = frozen["direction"].to_numpy()
    is_bell = dirs == "bell"
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sets):
        genes = [rng.choice(c) for c in cand]
        p = np.array([(pb if d == "bell" else pv).get(g, 1.0) for g, d in zip(genes, dirs)])
        q = de.bh(p)
        conf = q < 0.1
        out.append((conf[is_bell].sum() / max(1, is_bell.sum()), conf[~is_bell].sum() / max(1, (~is_bell).sum()), conf.mean()))
    return np.array(out)


def main():
    """Interface test, program test, replication, score-path T_obs and coherence of every boundary."""
    global OUT, DISC
    OUT = G.run14() / "confirmation"
    OUT.mkdir(parents=True, exist_ok=True)
    DISC = G.run14() / "discovery"
    G.log(f"offset = {G.offset_method()}; run folder {G.run14()}")
    m = G.meta()
    vn = G.var_names()
    rows = np.load(G.models_run() / "Z_R" / "rows_conf.npy")
    assert np.array_equal(rows, G.half_rows(m, "confirmation"))
    cov = G.load_covariates("confirmation")
    assert np.array_equal(cov["row"].to_numpy(), rows)
    lab = cov["label"].to_numpy()
    Zc = np.load(G.models_run() / "Z_R" / "Z_conf.npy")
    X = G.read_counts(rows)
    covars = G.covars_frame(cov)
    frozen_all = pd.read_csv(G.run14() / "frozen_genes.csv")
    frozen_score_all = pd.read_csv(DISC / "frozen_genes_score_path.csv")
    P = G.gate1_params()
    idx, dist = score.knn_graph(Zc, k=P.k, n_jobs=6)
    np.savez_compressed(OUT / "knn_ZR_conf.npz", idx=idx, dist=dist)
    summ, comps, sets = [], [], {}
    for key, a, b, k in G.BOUNDARIES:
        r, _, _ = G.run_gate1(Zc, lab, a, b, idx=idx, dist=dist, seed=0)
        s = r.summary()
        s.update({"boundary": key, "representation": "Z_R (projected)", "n_A_half": int((lab == a).sum()), "n_B_half": int((lab == b).sum()),
                  "contact_ratio": r.n_contact / max(1, min((lab == a).sum(), (lab == b).sum()))})
        summ.append(s)
        ct = r.components_table()
        ct["boundary"] = key
        comps.append(ct)
        sets[key] = r
        np.savez_compressed(OUT / f"sets_{key}.npz", gateway_local=r.gateway_cells, contact_local=r.contact_cells,
                            gateway_rows=rows[r.gateway_cells], contact_rows=rows[r.contact_cells], s0=r.s0)
        G.log(f"{key}: passed={r.passed} J={r.coherence['J']:.3f} contact={r.n_contact} gateway={r.n_gateway} flagged={r.flagged}")
    pd.DataFrame(summ).to_csv(OUT / "gate1_confirmation.csv", index=False)
    pd.concat(comps).to_csv(OUT / "gate1_confirmation_components.csv", index=False)

    jobs, groups_all = [], {}
    for key, a, b, k in G.BOUNDARIES:
        r = sets[key]
        if not r.passed:
            continue
        grp = G.make_groups(len(rows), r.gateway_cells, r.contact_cells, lab, a, b)
        groups_all[key] = grp
        cells = np.flatnonzero(grp != "")
        for mode in ("de", "fit"):
            jobs.append((key, mode, cells, grp[cells]))

    def run(job):
        key, mode, cells, grp = job
        return key, mode, G.glm_jobs(X, vn, covars, cells, grp, modes=(mode,))[mode]

    results = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for key, mode, res in ex.map(run, jobs):
            results[(key, mode)] = res
            G.log(f"{key} {mode}: {res.attrs}")

    rep_rows, tobs_rows, coh_rows = [], [], []
    for key, a, b, k in G.BOUNDARIES:
        fz = frozen_all[frozen_all.boundary == key][["gene", "direction"]].reset_index(drop=True)
        fzs = frozen_score_all[frozen_score_all.boundary == key][["gene", "direction"]].reset_index(drop=True) if len(frozen_score_all) else pd.DataFrame(columns=["gene", "direction"])
        K, Kb, Kv = len(fz), int((fz.direction == "bell").sum()), int((fz.direction == "valley").sum())
        base = {"boundary": key, "A": a, "B": b, "K": K, "K_bell": Kb, "K_valley": Kv,
                "conf_gate1_passed": bool(sets[key].passed), "n_contact_conf": sets[key].n_contact, "n_gateway_conf": sets[key].n_gateway}
        if key not in groups_all or K == 0:
            rep_rows.append({**base, "T_glm": 0, "note": "confirmation Gate 1 failed" if key not in groups_all else "K = 0"})
            tobs_rows.append({**base, "K_score": len(fzs), "T_obs_score": 0})
            continue
        called = de.call_genes(results[(key, "de")])
        called.to_csv(OUT / f"de_{key}.csv.gz", index=False)
        fit = results[(key, "fit")]
        fit.to_csv(OUT / f"fit_{key}.csv.gz", index=False)
        conf = G.confirm_frozen(called, fz)
        conf.to_csv(OUT / f"confirmed_{key}.csv", index=False)
        cb = int(conf.loc[conf.direction == "bell", "confirmed"].sum())
        cv = int(conf.loc[conf.direction == "valley", "confirmed"].sum())
        stats = pd.read_csv(DISC / f"genestats_{key}.csv.gz")
        nul = matched_null(stats, fz, called)
        np.save(OUT / f"matched_null_{key}.npy", nul)
        rate_b = cb / Kb if Kb else np.nan
        rate_all = (cb + cv) / K
        q99_b = float(np.quantile(nul[:, 0], 0.99)) if Kb else np.nan
        q99_all = float(np.quantile(nul[:, 2], 0.99))
        lo, hi = G.wilson(cb, Kb)
        lo2, hi2 = G.wilson(cb + cv, K)
        rep_rows.append({**base, "T_glm": cb + cv, "confirmed_bell": cb, "confirmed_valley": cv,
                         "rate_bell": rate_b, "rate_bell_lo": lo, "rate_bell_hi": hi,
                         "rate_valley": cv / Kv if Kv else np.nan,
                         "rate_all": rate_all, "rate_all_lo": lo2, "rate_all_hi": hi2,
                         "null_bell_mean": float(nul[:, 0].mean()) if Kb else np.nan, "null_bell_q99": q99_b,
                         "null_bell_p": float((1 + (nul[:, 0] >= rate_b).sum()) / (1 + len(nul))) if Kb else np.nan,
                         "null_all_mean": float(nul[:, 2].mean()), "null_all_q99": q99_all,
                         "null_all_p": float((1 + (nul[:, 2] >= rate_all).sum()) / (1 + len(nul))),
                         "pass_P": bool(Kb and rate_b >= 0.3 and rate_b > q99_b),
                         "frozen_tested_in_conf": int(conf.tested_conf.sum()),
                         "median_lfc_A_conf_bell": float(conf.loc[conf.direction == "bell", "lfc_A_conf"].median()) if Kb else np.nan,
                         "median_lfc_B_conf_bell": float(conf.loc[conf.direction == "bell", "lfc_B_conf"].median()) if Kb else np.nan})
        # score path T_obs (phi/gamma from the replication-unit fit), discovery genes from the discovery score path
        gn, phi, gamma = de.fixed_parameters_from_fit(fit)
        grp = groups_all[key]
        cells = np.flatnonzero(grp != "")
        if len(fzs):
            sel = np.flatnonzero(np.isin(gn, fzs["gene"]))
            colmap = pd.Series(np.arange(len(vn)), index=vn)
            cols = colmap.loc[gn[sel]].to_numpy()
            sc = de.score_test(X[cells][:, cols], gn[sel], grp[cells], phi[sel], G.job_offset(X, cells, grp[cells]),
                               gamma=gamma.iloc[sel].reset_index(drop=True), covars=covars.iloc[cells].reset_index(drop=True))
            cs = G.confirm_frozen(sc, fzs)
            cs.to_csv(OUT / f"confirmed_score_path_{key}.csv", index=False)
            T_s = int(cs.confirmed.sum())
        else:
            T_s = 0
        tobs_rows.append({**base, "K_score": len(fzs), "T_obs_score": T_s,
                          "frozen_score_not_in_glm_frozen": int((~fzs["gene"].isin(fz["gene"])).sum()) if len(fzs) else 0})
        G.log(f"{key}: K={K} (bell {Kb}) confirmed bell {cb} valley {cv}; rate_bell {rate_b:.3f} null q99 {q99_b:.3f}; T_obs_score {T_s}")
        # coherence of the discovery genes in the replication gateway cells
        gwc = sets[key].gateway_cells
        # residual model on gateway cells only: TMM between groups is undefined there, so the coherence offset is
        # scran deconvolution on the gateway cells (all genes); logL only if deconvolution fails
        for lst in ("bell", "valley"):
            genes = fz.loc[fz.direction == lst, "gene"].tolist()
            if len(genes) < 2:
                continue
            for wc in (True, False):
                try:
                    r = coherence.coherence_test(X, vn, gwc, genes, covars, with_covariates=wc, n_null=1000, seed=0, offset="deconvolution")
                except Exception as e:  # noqa: BLE001
                    G.log(f"coherence {key}: deconvolution failed ({str(e)[-200:]}); using logL")
                    r = coherence.coherence_test(X, vn, gwc, genes, covars, with_covariates=wc, n_null=1000, seed=0, offset="logL")
                coh_rows.append({"boundary": key, "list": lst, "with_covariates": wc, "n_genes": r["n_frozen"],
                                 "n_genes_tested": r["n_frozen_tested"], "n_cells": r["n_cells"], "observed": r["observed"],
                                 "null_mean": float(np.nanmean(r["null"])), "null_q95": r["null_q95"], "p": r["p"],
                                 "covariates_used": r["covariates_used"], "offset": r.get("offset")})
                G.log(f"coherence {key} {lst} cov={wc}: obs {r['observed']:.4f} null mean {np.nanmean(r['null']):.4f} p {r['p']:.4f}")
    pd.DataFrame(rep_rows).to_csv(G.run14() / "replication.csv", index=False)
    pd.DataFrame(tobs_rows).to_csv(OUT / "T_obs_score_path.csv", index=False)
    pd.DataFrame(coh_rows).to_csv(G.run14() / "coherence.csv", index=False)
    print(pd.DataFrame(rep_rows).to_string(index=False))
    print(pd.DataFrame(tobs_rows).to_string(index=False))
    print(pd.DataFrame(coh_rows).to_string(index=False))


if __name__ == "__main__":
    main()
