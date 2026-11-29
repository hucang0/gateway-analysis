#!/usr/bin/env python
"""v2 nulls (a)-(d) on the WOT count split (training-fold selection, test-fold score-statistic T;
Methods, "Boundary-level test and specificity nulls"; Supplementary Fig. S2).

    WOT_THREADS=1 python run_v2_nulls.py serum --types a --workers 6
    WOT_THREADS=1 python run_v2_nulls.py serum --types b c d --workers 6

Null sets are generated first (deterministic seeds) and stored in null_sets/; T is computed by
worker processes with phi/gamma fixed from the observed fit; results are checkpointed (jsonl) and resumable.
Depth matching: binomial thinning of each null contact set's test-fold counts to the reference set's test-fold
library-size quantiles (instead of the +-20% acceptance rule; Methods).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P.ANALYSIS / "heldout/wot"))
import wotlib as W  # noqa: E402
import v2core as V  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import de, nulls, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cond", choices=["serum", "2i"])
ap.add_argument("--types", nargs="*", default=["a"])
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--n_a", type=int, default=999)
ap.add_argument("--generate_only", action="store_true", help="store null sets only (program test on hold)")
args = ap.parse_args()
cond = args.cond
TAG = f"v2null-{cond}"
NS = W.STEP3 / "null_sets"
OUT = W.STEP3 / "out"
O4 = W.STEP4 / "out"
BASE = {"a": {"serum": 10000, "2i": 20000}, "b": {"serum": 50000, "2i": 51000}, "c": {"serum": 60000, "2i": 61000},
        "d": {"serum": 70000, "2i": 71000}, "dnull": {"serum": 80000, "2i": 81000}}

# ----------------------------------------------------------------------------- workers
_C = None
_ST = {}


def _init():
    global _C
    _C = V.Cond(cond)


def _scoreT(fit_key):
    if fit_key not in _ST:
        _ST[fit_key] = V.load_scoreT(_C, fit_key)
    return _ST[fit_key]


def _job(j):
    t0 = time.time()
    st = _scoreT(j["fit"])
    thin = None if j.get("ref_L") is None else (np.asarray(j["ref_L"]), j["seed"] + 7)
    r = st.table(np.asarray(j["gw"]), np.asarray(j["fa"]), np.asarray(j["fb"]), thin=thin)
    return {"key": j["key"], "T": int(r.attrs["T"]), "K_tested": int(len(r)), "n_bell": int(r.bell.sum()),
            "n_valley": int(r.valley.sum()), "seconds": round(time.time() - t0, 1)}


def run_jobs(jobs, ckpt: Path):
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            d = json.loads(line)
            done[d["key"]] = d
    todo = [j for j in jobs if j["key"] not in done]
    W.log(TAG, f"{len(jobs)} jobs, {len(todo)} to run, {args.workers} workers")
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init) as ex, open(ckpt, "a") as fh:
            for k, res in enumerate(ex.map(_job, todo, chunksize=1)):
                fh.write(json.dumps(res) + "\n"); fh.flush()
                done[res["key"]] = res
                if (k + 1) % 25 == 0:
                    W.log(TAG, f"  {k + 1}/{len(todo)} done; {time.time() - t0:.0f}s; last {res}")
    return done


def save_sets(kind, index_rows, cell_rows):
    pd.DataFrame(index_rows).to_csv(NS / f"v2_{cond}_{kind}_index.csv", index=False)
    pd.concat(cell_rows, ignore_index=True).to_parquet(NS / f"v2_{cond}_{kind}_cells.parquet")


def cell_frame(set_id, gw, fa, fb):
    return pd.DataFrame({"set_id": set_id, "cell": np.concatenate([gw, fa, fb]).astype(np.int32),
                         "role": np.repeat(["contact", "flank_a", "flank_b"], [len(gw), len(fa), len(fb)])})


def pseudo_jobs(C, n_obs, ref_L, n_draws, base_seed, fit_key, kind, key_prefix):
    """Hyperplane pseudo-boundaries round-robin over P1-P6 (seed = base + 1000*pop + j)."""
    pops = W.population_index(C.tab, cond)
    names = list(pops)
    # populations too small for the requested size hand their draws to the next one (reassignment rule);
    # a draw with a flank of < 10 cells is redrawn with seed + 100000*t (t = 1..5)
    elig = [n for n in names if pops[n].size >= n_obs + 200]
    if not elig:
        raise RuntimeError(f"no population can host a pseudo-boundary of {n_obs} cells")
    jobs, idx_rows, cells_ = [], [], []
    for j in range(n_draws):
        pname = names[j % len(names)]
        k = names.index(pname)
        while names[k % len(names)] not in elig:
            k += 1
        pname = names[k % len(names)]
        seed = base_seed + 1000 * int(pname[1:]) + j
        for t in range(6):
            pb = nulls.hyperplane_pseudo_boundaries(C.Z, pops[pname], n_obs, 1, seed=seed + 100000 * t, max_flank=5000)[0][0]
            if min(pb.flank_a.size, pb.flank_b.size) >= 10:
                break
        seed = seed + 100000 * t
        key = f"{key_prefix}{j}"
        jobs.append({"key": key, "gw": pb.contact, "fa": pb.flank_a, "fb": pb.flank_b, "ref_L": ref_L, "seed": seed, "fit": fit_key})
        idx_rows.append({"set_id": j, "key": key, "type": kind, "population": pname, "seed": seed, "thin_seed": seed + 7,
                         "quantile": pb.quantile, "n_contact": pb.contact.size, "n_flank_a": pb.flank_a.size,
                         "n_flank_b": pb.flank_b.size, "median_L_train_contact": float(np.median(C.L_train[pb.contact])),
                         "median_L_test_contact_unthinned": float(np.median(C.L_test[pb.contact])),
                         "median_L_test_target": float(np.median(W.thin_targets(C.L_test[pb.contact], ref_L)))})
        cells_.append(cell_frame(j, pb.contact, pb.flank_a, pb.flank_b))
    return jobs, idx_rows, cells_


def seq_pvalue(To, jobs, ckpt, h=10, batch=20):
    """p for one observed T against its matched nulls. T_obs = 0 -> p = 1 exactly (every null T >= 0), no nulls run.
    Otherwise Besag-Clifford sequential sampling: nulls in batches until h exceedances (p = h / n_drawn) or all
    len(jobs) drawn (p = (1 + #exceed) / (1 + n)). Returns (p, n_drawn, n_exceed, T_null)."""
    if To == 0:
        return 1.0, 0, 0, np.array([])
    Tn = []
    for b in range(0, len(jobs), batch):
        done = run_jobs(jobs[: b + batch], ckpt)
        Tn = np.array([done[j["key"]]["T"] for j in jobs[: b + batch]])
        k = int(np.sum(Tn >= To))
        if k >= h:
            return h / Tn.size, int(Tn.size), k, Tn
    k = int(np.sum(Tn >= To))
    return (1 + k) / (1 + Tn.size), int(Tn.size), k, Tn


def pval(T_obs, T_null):
    T_null = np.asarray(T_null)
    return float((1 + np.sum(T_null >= T_obs)) / (1 + T_null.size))


def main():
    C = V.Cond(cond)
    OT = V.OFFTAG
    g1 = json.loads((O4 / f"v2_{cond}_gate1.json").read_text())
    if not g1.get("passed"):
        W.log(TAG, "observed boundary failed the interface test on the training fold; nulls for the boundary p are not run")
        return
    gw_obs = np.load(O4 / f"v2_{cond}_gateway_cells.npy")
    groups = V.groups_for(C.n, gw_obs, C.labels, W.A, W.B)
    gw, fa, fb = V.fitted_rows(groups)
    ref_L = C.L_test[gw]
    n_obs = int(gw.size)
    fit_key = str(O4 / f"v2_{cond}_fit_{OT}.csv.gz")
    if not args.generate_only:
        real = json.loads((O4 / f"v2_{cond}_real_{OT}.json").read_text())
        T_obs = int(real["T_obs_score"])

    # ------------------------------------------------------------------- (a)
    if "a" in args.types:
        jobs, idx_rows, cells_ = pseudo_jobs(C, n_obs, ref_L, args.n_a, BASE["a"][cond], fit_key, "a", "a")
        save_sets("a", idx_rows, cells_)
    if "a" in args.types and args.generate_only:
        W.log(TAG, f"(a) {len(jobs)} null sets stored (generate only)")
    elif "a" in args.types:
        done = run_jobs(jobs, OUT / f"v2_{cond}_a_{OT}.jsonl")
        df = pd.DataFrame(idx_rows).merge(pd.DataFrame(done.values()), on="key")
        Tn = df["T"].to_numpy()
        n = Tn.size
        loo = np.array([(1 + np.sum(np.delete(Tn, i) >= Tn[i])) / n for i in range(n)])
        df["p_loo"] = loo
        df.to_csv(NS / f"v2_{cond}_a_index_T_{OT}.csv", index=False)
        p = pval(T_obs, Tn)
        k = int((loo <= 0.05).sum())
        summ = {"cond": cond, "T_obs": T_obs, "n_null": int(n), "p_boundary": p, "null_T_q95": float(np.quantile(Tn, 0.95)),
                "null_T_max": int(Tn.max()), "null_frac_T_gt0": float(np.mean(Tn > 0)),
                "loo_false_program": k, "loo_rate": k / n, "loo_rate_ci": W.wilson(k, n),
                "by_population": df.groupby("population")["T"].describe().to_dict(orient="index"),
                "median_seconds": float(df.seconds.median())}
        summ["offset"] = OT
        V.save_json(OUT / f"v2_{cond}_a_summary_{OT}.json", summ)
        W.log(TAG, f"(a) T_obs {T_obs}; p = {p:.4g} (n_null {n}); null q95 {summ['null_T_q95']}; LOO false-program rate {k}/{n}")

    # ------------------------------------------------------------------- (b) non-adjacent pairs
    if "b" in args.types:
        rows = []
        for pi, pair in enumerate(W.NONADJ_PAIRS):
            lab = W.pair_labels(C.tab, pair)
            res = C.gate1(lab, *pair, seed=0)
            r = {"pair": f"{pair[0]}|{pair[1]}", "n_A": int((lab == pair[0]).sum()), "n_B": int((lab == pair[1]).sum()), **res.summary()}
            W.log(TAG, f"(b) {r['pair']}: interface test passed={res.passed} n_contact={res.n_contact} n_gateway={res.n_gateway} "
                       f"J={r.get('coh_J')}")
            r["program"] = False
            if res.passed:
                pd.DataFrame({"cell": np.asarray(res.gateway_cells)}).to_csv(NS / f"v2_{cond}_b_{pair[0]}_{pair[1]}_gateway.csv", index=False)
            if res.passed and not args.generate_only:
                g2 = V.groups_for(C.n, np.asarray(res.gateway_cells), lab, *pair)
                pg, pa_, pb_ = V.fitted_rows(g2)
                called, fit, _, _ = V.glm_gene_test(C, pg, pa_, pb_, n_chunks=2)  # thread budget
                tag = f"{pair[0]}_{pair[1]}"
                called.to_csv(OUT / f"v2_{cond}_pair_{tag}_genes_glmgampoi_{OT}.csv.gz", index=False)
                fk = str(OUT / f"v2_{cond}_pair_{tag}_fit_{OT}.csv.gz")
                V.save_fit(fk, fit, C, np.concatenate([pg, pa_, pb_]))
                st = V.load_scoreT(C, fk)
                To = int(st.table(pg, pa_, pb_).attrs["T"])
                jobs, idx_rows, cells_ = pseudo_jobs(C, int(pg.size), C.L_test[pg], 199, BASE["b"][cond] + 300 * pi, fk, f"b_{tag}", f"b{pi}_")
                save_sets(f"b_{tag}", idx_rows, cells_)
                pv, nd, ke, Tn = seq_pvalue(To, jobs, OUT / f"v2_{cond}_b_{tag}_{OT}.jsonl")
                r.update({"T_glm": int(called.attrs["T"]), "n_bell_glm": int(called.bell.sum()), "n_valley_glm": int(called.valley.sum()),
                          "T_obs_score": To, "n_null": nd, "n_exceed": ke, "p": pv,
                          "null_T_q95": float(np.quantile(Tn, 0.95)) if Tn.size else None})
                r["program"] = bool(r["p"] <= 0.05)
                pd.DataFrame({"cell": np.asarray(res.gateway_cells)}).to_csv(NS / f"v2_{cond}_b_{tag}_gateway.csv", index=False)
            rows.append(r)
        pd.DataFrame(rows).to_csv(OUT / (f"v2_{cond}_b_gate1.csv" if args.generate_only else f"v2_{cond}_b_{OT}.csv"), index=False)

    # ------------------------------------------------------------------- (c) remote sets
    if "c" in args.types:
        idx, _ = C.knn()
        ca, cb = score.neighbor_label_counts(idx, C.labels, W.A, W.B)
        s0 = score.s0_score(ca, cb, 30)
        popc = np.flatnonzero(np.isin(C.labels, [W.A, W.B]))
        sets = nulls.remote_sets(C.Z, s0, popc, n_obs, n_sets=100, seed=BASE["c"][cond])
        jobs, idx_rows, cells_ = [], [], []
        for j, rs in enumerate(sets):
            g3 = V.groups_for(C.n, rs, C.labels, W.A, W.B)
            rg, ra, rb = V.fitted_rows(g3)
            key = f"c{j}"
            jobs.append({"key": key, "gw": rg, "fa": ra, "fb": rb, "ref_L": ref_L, "seed": BASE["c"][cond] + j, "fit": fit_key})
            comp = pd.Series(C.labels[rs]).value_counts().to_dict()
            idx_rows.append({"set_id": j, "key": key, "type": "c", "n_contact": rs.size, "n_MET": comp.get("MET", 0),
                             "n_IPS": comp.get("IPS", 0), "thin_seed": BASE["c"][cond] + j + 7,
                             "median_L_train_contact": float(np.median(C.L_train[rs])),
                             "median_L_test_contact_unthinned": float(np.median(C.L_test[rs]))})
            cells_.append(cell_frame(j, rg, ra, rb))
        save_sets("c", idx_rows, cells_)
        W.log(TAG, f"(c) {len(jobs)} remote sets stored (pool {int((s0[popc] == 0).sum())} cells)")
    if "c" in args.types and not args.generate_only:
        done = run_jobs(jobs, OUT / f"v2_{cond}_c_{OT}.jsonl")
        Ta = pd.read_csv(NS / f"v2_{cond}_a_index_T_{OT}.csv")["T"].to_numpy()
        df = pd.DataFrame(idx_rows).merge(pd.DataFrame(done.values()), on="key")
        df["p"] = [pval(t, Ta) for t in df["T"]]
        df["program"] = df["p"] <= 0.05
        df.to_csv(NS / f"v2_{cond}_c_index_T_{OT}.csv", index=False)
        W.log(TAG, f"(c) {len(df)} remote sets (pool {int((s0[popc] == 0).sum())}); programs {int(df.program.sum())}; "
                   f"T median {df['T'].median()}, max {df['T'].max()}")

    # ------------------------------------------------------------------- (d) label permutation within day
    if "d" in args.types:
        rows = []
        day = C.tab["day"].to_numpy()
        for r_ in range(20):
            seed = BASE["d"][cond] + r_
            lab = nulls.permute_labels_within(C.labels, strata=day, among=None, seed=seed)
            res = C.gate1(lab, W.A, W.B, seed=0)
            row = {"perm": r_, "seed": seed, **res.summary(), "program": False}
            if res.passed:
                pd.DataFrame({"cell": np.asarray(res.gateway_cells)}).to_csv(NS / f"v2_{cond}_d{r_}_gateway.csv", index=False)
            if res.passed and not args.generate_only:
                g4 = V.groups_for(C.n, np.asarray(res.gateway_cells), lab, W.A, W.B)
                pg, pa_, pb_ = V.fitted_rows(g4)
                st = V.load_scoreT(C, fit_key)
                To = int(st.table(pg, pa_, pb_).attrs["T"])
                jobs, idx_rows, cells_ = pseudo_jobs(C, int(pg.size), C.L_test[pg], 99, BASE["dnull"][cond] + 200 * r_, fit_key, f"d{r_}", f"d{r_}_")
                save_sets(f"d{r_}", idx_rows, cells_)
                # changed for compute time from up to 99 sequential nulls: fixed 19 matched nulls (exact level-0.05 Monte Carlo test; program iff no null >= T_obs)
                if To == 0:
                    pv, nd, ke = 1.0, 0, 0
                else:
                    done = run_jobs(jobs[:19], OUT / f"v2_{cond}_d{r_}_{OT}.jsonl")
                    Tn = np.array([done[j["key"]]["T"] for j in jobs[:19]])
                    ke = int(np.sum(Tn >= To)); nd = 19; pv = (1 + ke) / 20
                row.update({"T_obs_score": To, "n_null": nd, "n_exceed": ke, "p": pv})
                row["program"] = bool(row["p"] <= 0.05)
                pd.DataFrame({"cell": np.asarray(res.gateway_cells)}).to_csv(NS / f"v2_{cond}_d{r_}_gateway.csv", index=False)
            rows.append(row)
            W.log(TAG, f"(d) perm {r_}: passed={res.passed} J={row.get('coh_J')} n_contact={res.n_contact} program={row['program']}")
        pd.DataFrame(rows).to_csv(OUT / (f"v2_{cond}_d_gate1.csv" if args.generate_only else f"v2_{cond}_d_{OT}.csv"), index=False)


if __name__ == "__main__":
    main()
