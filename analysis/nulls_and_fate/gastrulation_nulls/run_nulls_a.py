#!/usr/bin/env python
"""Gastrulation null (a) and the boundary-level test (Methods, "Boundary-level test and specificity nulls";
false-program rates in ED Fig. 3; boundary-level p-values in Fig. 11 and result table R3).

For each of the four boundaries: the real T_obs through the score path of the split design
(``nulllib.split_T``), up to 999 depth-matched hyperplane pseudo-boundaries in Z_R through the identical path
(``nulllib.draw_pseudo``, seed 1000 + boundary index), and the same-data test of the original procedure (B0h)
on the first ``--n_b0h`` draws. summarize.py turns these into the boundary-level p = (1 + #{T_null >= T_obs}) /
(1 + n_null) and the false-program rates of null (a), among them the leave-one-out rate of the two-stage
workflow (arm "v2").

Draws of the four boundaries are interleaved (draw j of every boundary before draw j+1), so a wall-time
stop (--max_hours) leaves balanced, resolution-limited budgets. Resumable (per-draw results appended to
<run>/phi_<source>/nullA_<key>.csv).

--phi_source real        phi/gamma from the real boundary's glmGamPoi group fit (used for the reported results)
--phi_source population  phi/gamma from a no-group glmGamPoi fit (y ~ 1 + S + G2M + sample) on each set's own
                         population in that half (real boundary: its gateway + flank cells; null: the
                         population's cells); sensitivity analysis, not used for the reported results

Inputs: heldout/gastrulation outputs of the same offset run (sets_<key>.npz and fit_<key>.csv.gz of both halves,
Z_R, covariates). Outputs: work_dir/nulls/gastrulation/out/run_<offset tag>/phi_<source>/ (nullA_<key>.csv,
nullA_<key>_meta.json, real_frozen_score_<key>.csv) and nulls/gastrulation/null_sets/run_<offset tag>/
(pseudo_<key>.npz).

Run: python run_nulls_a.py --phi_source real [--workers 6] [--max_hours 12]   (~8.5 h for all nulls, 6 workers)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "heldout/gastrulation"))
from thread_caps import set_threads  # noqa: E402

set_threads(1)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gastlib as G  # noqa: E402
import nulllib as NL  # noqa: E402

# CTX holds the halves and fit parameters; it is filled before the fork-based pool starts, so the workers
# inherit it without pickling the count matrices.
CTX = {}
HEADER = "kind,draw,population,K,K_bell,K_valley,T,T_bell,note,confirmed,sec,b0h_n_bell,b0h_n_valley,b0h_program,b0h_n_gateway,b0h_n_tested,b0h_sec\n"


def _work(task):
    """One task in a worker: kind 'T' (split_T of a draw) or 'B0h' (same-data test on the draw's sets)."""
    kind, key, j, draw = task
    D, C, vn = CTX["D"], CTX["C"], CTX["vn"]
    t0 = time.time()
    if kind == "T":
        fpD, fpC, XuD = CTX["fp"][(key, draw["population"])]
        with np.errstate(all="ignore"):
            r = NL.split_T(D, C, XuD, fpD, fpC, draw["disc"], draw["conf"])
        return kind, key, j, {"K": r["K"], "K_bell": r["K_bell"], "K_valley": r["K_valley"], "T": r["T"], "T_bell": r["T_bell"],
                              "note": r["note"], "confirmed": ";".join(r.get("confirmed_genes", [])), "sec": time.time() - t0}
    r = NL.b0h_given(D, C, vn, draw["disc"], draw["conf"])
    return kind, key, j, {"b0h_n_bell": r["n_bell"], "b0h_n_valley": r["n_valley"], "b0h_program": r["program"],
                          "b0h_n_gateway": r["n_gateway"], "b0h_n_tested": r["n_tested"], "b0h_sec": time.time() - t0}


def fit_population_params(D, C, vn, pops, out_dir: Path, workers: int):
    """No-group glmGamPoi fits per population and half (cached as fit0_<half>_<population>.csv.gz), used as
    phi/gamma of the pseudo-boundaries under --phi_source population. Offset: gastlib.nogroup_offset_method()
    (log total UMI when the configured offset needs groups)."""
    jobs = []
    for p in pops:
        for hname, H in (("discovery", D), ("confirmation", C)):
            f = out_dir / f"fit0_{hname}_{p.replace(' ', '_')}.csv.gz"
            if not f.exists():
                jobs.append((p, hname, H, f))

    def run(job):
        p, hname, H, f = job
        cells = np.flatnonzero(H.labels == p)
        off = G.job_offset(H.X, cells, None, G.nogroup_offset_method())
        res = G.fit0(H.X, vn, H.covars, cells, off)
        res.to_csv(f, index=False)
        return p, hname, res.attrs

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for p, hname, attrs in ex.map(run, jobs):
            G.log(f"fit0 {p} {hname}: {attrs}")
    return {(p, h): NL.fit_params(pd.read_csv(out_dir / f"fit0_{h}_{p.replace(' ', '_')}.csv.gz"), vn)
            for p in pops for h in ("discovery", "confirmation")}


def main():
    """Real T_obs and null draws of every selected boundary, then the interleaved, resumable task pool."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundaries", nargs="*", default=[b[0] for b in G.BOUNDARIES])
    ap.add_argument("--n_null", type=int, default=999)
    ap.add_argument("--n_b0h", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_hours", type=float, default=12.0)
    ap.add_argument("--phi_source", choices=["real", "population"], required=True)
    args = ap.parse_args()
    t_start = time.time()
    H = NL.load_halves()
    D, C = H["discovery"], H["confirmation"]
    vn = G.var_names()
    out = G.run13() / f"phi_{args.phi_source}"
    out.mkdir(parents=True, exist_ok=True)
    nsdir = G.STEP13 / "null_sets" / f"run_{G.run_tag()}"
    nsdir.mkdir(parents=True, exist_ok=True)
    G.log(f"offset = {G.offset_method()}; phi_source = {args.phi_source}; run folders {out}, {nsdir}")
    pop_fp = fit_population_params(D, C, vn, G.POPULATIONS, G.run13(), args.workers) if args.phi_source == "population" else None
    fp_map, draws_all, metas = {}, {}, {}
    for bi, (key, a, b, k) in enumerate(G.BOUNDARIES):
        if key not in args.boundaries:
            continue
        sd = np.load(G.run14() / "discovery" / f"sets_{key}.npz")
        sc = np.load(G.run14() / "confirmation" / f"sets_{key}.npz")
        gd, gc = sd["gateway_local"], sc["gateway_local"]
        if len(gd) == 0 or len(gc) == 0:
            G.log(f"{key}: the interface test failed in a half (disc {len(gd)}, conf {len(gc)}); no null needed")
            metas[key] = {"skipped": True, "n_d": int(len(gd)), "n_c": int(len(gc))}
            continue
        grpd = G.make_groups(len(D.rows), gd, sd["contact_local"], D.labels, a, b)
        grpc = G.make_groups(len(C.rows), gc, sc["contact_local"], C.labels, a, b)
        real_d = tuple(np.flatnonzero(grpd == g) for g in NL.GROUPS)
        real_c = tuple(np.flatnonzero(grpc == g) for g in NL.GROUPS)
        if args.phi_source == "real":
            fpD = NL.fit_params(pd.read_csv(G.run14() / "discovery" / f"fit_{key}.csv.gz"), vn)
            fpC = NL.fit_params(pd.read_csv(G.run14() / "confirmation" / f"fit_{key}.csv.gz"), vn)
        else:
            fps = []
            for hname, Hh, grp in (("discovery", D, grpd), ("confirmation", C, grpc)):
                f = G.run13() / f"fit0_{hname}_real_{key}.csv.gz"
                cells = np.flatnonzero(grp != "")
                if not f.exists():
                    G.fit0(Hh.X, vn, Hh.covars, cells, G.job_offset(Hh.X, cells, grp[cells], G.nogroup_offset_method())).to_csv(f, index=False)
                fps.append(NL.fit_params(pd.read_csv(f), vn))
            fpD, fpC = fps
        XuD = None  # score_stage slices rows then genes per call
        with np.errstate(all="ignore"):
            rr = NL.split_T(D, C, XuD, fpD, fpC, real_d, real_c)
        if "frozen" in rr:
            rr["frozen"].to_csv(out / f"real_frozen_score_{key}.csv", index=False)
        n_d, n_c = len(gd), len(gc)
        med_d, med_c = float(np.median(D.L[gd])), float(np.median(C.L[gc]))
        G.log(f"{key}: T_obs={rr['T']} (K={rr['K']}, bell {rr['K_bell']}); n_d={n_d} n_c={n_c} med_d={med_d:.0f} med_c={med_c:.0f}")
        draws, info = NL.draw_pseudo(D, C, G.POPULATIONS, n_d, n_c, med_d, med_c, args.n_null, seed=1000 + bi)
        NL.save_null_sets(nsdir / f"pseudo_{key}.npz", draws, D, C, extra={"n_d": n_d, "n_c": n_c, "med_d": med_d, "med_c": med_c, "seed": 1000 + bi})
        G.log(f"{key}: {info}")
        metas[key] = {"T_obs": rr["T"], "K_obs": rr["K"], "K_bell_obs": rr["K_bell"], "T_bell_obs": rr["T_bell"], "n_d": n_d, "n_c": n_c,
                      "med_d": med_d, "med_c": med_c, "phi_source": args.phi_source, "offset": G.offset_method(),
                      "confirmed_obs": rr.get("confirmed_genes", []), "draw_info": info}
        (out / f"nullA_{key}_meta.json").write_text(json.dumps(metas[key], indent=2, default=str))
        draws_all[key] = draws
        for p in set(d["population"] for d in draws):
            if args.phi_source == "real":
                fp_map[(key, p)] = (fpD, fpC, XuD)
            else:
                pD, pC = pop_fp[(p, "discovery")], pop_fp[(p, "confirmation")]
                fp_map[(key, p)] = (pD, pC, None)
    # resumable, interleaved task list
    done = {}
    for key in draws_all:
        f = out / f"nullA_{key}.csv"
        if f.exists():
            d = pd.read_csv(f)
            done[key] = (set(d.loc[d.kind == "T", "draw"]), set(d.loc[d.kind == "B0h", "draw"]))
        else:
            f.write_text(HEADER)
            done[key] = (set(), set())
    tasks = []
    n_max = max((len(v) for v in draws_all.values()), default=0)
    for j in range(n_max):
        for key, draws in draws_all.items():
            if j < len(draws):
                if j not in done[key][0]:
                    tasks.append(("T", key, j, draws[j]))
                if j < args.n_b0h and j not in done[key][1]:
                    tasks.append(("B0h", key, j, draws[j]))
    G.log(f"{len(tasks)} tasks")
    CTX.update(D=D, C=C, vn=vn, fp=fp_map)
    fhs = {key: open(out / f"nullA_{key}.csv", "a") for key in draws_all}
    n_done = 0
    with mp.get_context("fork").Pool(args.workers) as pool:
        for kind, key, j, r in pool.imap_unordered(_work, tasks, chunksize=1):
            pop = draws_all[key][j]["population"]
            if kind == "T":
                line = [kind, j, pop, r["K"], r["K_bell"], r["K_valley"], r["T"], r["T_bell"], r["note"], r["confirmed"], f"{r['sec']:.1f}", "", "", "", "", "", ""]
            else:
                line = [kind, j, pop, "", "", "", "", "", "", "", "", r["b0h_n_bell"], r["b0h_n_valley"], r["b0h_program"], r["b0h_n_gateway"], r["b0h_n_tested"], f"{r['b0h_sec']:.1f}"]
            fhs[key].write(",".join(f'"{x}"' if isinstance(x, str) and ("," in x or ";" in x) else str(x) for x in line) + "\n")
            fhs[key].flush()
            n_done += 1
            if n_done % 50 == 0:
                G.log(f"{n_done}/{len(tasks)} tasks; elapsed {(time.time() - t_start) / 3600:.2f} h")
            if (time.time() - t_start) / 3600 > args.max_hours:
                G.log("wall-time budget reached; stopping (resolution-limited)")
                pool.terminate()
                break
    for fh in fhs.values():
        fh.close()
    G.log("done")


if __name__ == "__main__":
    main()
