#!/usr/bin/env python
"""Gastrulation nulls (b) non-adjacent pairs, (c) remote sets and (d) within-stage label permutations
(Methods, "Boundary-level test and specificity nulls"; false-program rates in ED Fig. 3).

Every null is scored by two arms. "v2" (names and output columns) is the two-stage gateway workflow of the
paper (interface test, then program test with held-out counts; ``v2_full``); "B0h" is the top-percentile
procedure (b0h.py).

(b) the three non-adjacent pairs of gastlib.NONADJ and (d) N_D = 25 permutations of the A/B labels within stage
    per boundary are labellings run through the whole two-stage workflow: interface test in the discovery half
    (Z_D), interface test in the replication half (Z_R of the real analysis, not retrained per labelling),
    split_T, and when T > 0 the p-value against 199 depth-matched pseudo-boundaries of that labelling; a
    program is called at p <= 0.05. Their B0h results come from run_b0h_labelings.py (same permutation seeds).
(c) N_C = 25 remote sets per boundary (nulllib.remote_sets: A or B cells with s0 = 0 in Z_R, sizes of the real
    gateway sets). The two-stage workflow tests only the cells its interface test selects (contact cells), so
    v2_full_program is False by construction; the program test alone on the remote sets is a diagnostic, with
    p against the boundary's null (a) T values (depth not matched). B0h runs on the same sets.

Requires run_nulls_a.py (nullA_<key>.csv, for (c); fit0 files for --phi_source population) and
run_b0h_labelings.py (out/b0h_labelings.csv), same offset and --phi_source.
Outputs (work_dir/nulls/gastrulation/out/run_<offset tag>/phi_<source>/): null_b_nonadjacent.csv,
null_c_remote.csv, null_d_permutation.csv; remote sets in nulls/gastrulation/null_sets/.

  python run_nulls_bcd.py --parts b c d --phi_source real --workers 6
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "heldout/gastrulation"))
from thread_caps import set_threads  # noqa: E402

set_threads(1)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b0h  # noqa: E402
import gastlib as G  # noqa: E402
import nulllib as NL  # noqa: E402
from _lib.core import nulls as v2nulls  # noqa: E402
from _lib.core import score  # noqa: E402

CTX = {}
import os
N_C, N_D = int(os.environ.get("GW_NC", 25)), int(os.environ.get("GW_ND", 25))  # env overrides for pipeline tests only
N_NULL_SMALL = 199


def rows_counts(global_rows: np.ndarray) -> sparse.csr_matrix:
    """Counts of global rows assembled from the in-memory halves (same order as given)."""
    D, C, where, local = CTX["D"], CTX["C"], CTX["where"], CTX["local"]
    parts, order = [], []
    for h, H in ((0, D), (1, C)):
        sel = np.flatnonzero(where[global_rows] == h)
        if sel.size:
            parts.append(H.X[local[global_rows[sel]]])
            order.append(sel)
    X = sparse.vstack(parts).tocsr()
    pos = np.concatenate(order)
    inv = np.empty_like(pos)
    inv[pos] = np.arange(pos.size)
    return X[inv]


def b0h_labelled(labels_full: np.ndarray, a: str, b: str, k: int) -> dict:
    """B0h selection and test for a labelling (task kind 'b0h_label'). main() does not create such tasks: the
    labellings' B0h results are read from run_b0h_labelings.py."""
    sel = CTX["sel"]
    gw, fa, fb, thr, s = sel.select(labels_full, a, b, k)
    cells = np.concatenate([gw, fa, fb])
    X = rows_counts(cells)
    o = np.cumsum([0, len(gw), len(fa), len(fb)])
    r = b0h.gene_test(X, CTX["vn"], np.arange(o[0], o[1]), np.arange(o[1], o[2]), np.arange(o[2], o[3]))
    r.pop("table", None)
    r["threshold"] = thr
    r["n_bridge_pos"] = int((s > 0).sum())
    return r


def _work(task):
    """One pool task: 'T' (split_T on given sets), 'b0h_given' (B0h on given sets) or 'b0h_label'."""
    kind = task[0]
    t0 = time.time()
    if kind == "b0h_label":
        _, tag, labels_full, a, b, k = task
        r = b0h_labelled(labels_full, a, b, k)
        return kind, tag, {"b0h_n_gateway": r["n_gateway"], "b0h_n_bell": r["n_bell"], "b0h_n_valley": r["n_valley"],
                           "b0h_program": r["program"], "b0h_threshold": r.get("threshold"), "b0h_n_bridge_pos": r.get("n_bridge_pos"),
                           "b0h_note": r["note"], "b0h_sec": time.time() - t0, "b0h_top_bell": ";".join(r["bell"][:10])}
    if kind == "b0h_given":
        _, tag, disc, conf = task
        r = NL.b0h_given(CTX["D"], CTX["C"], CTX["vn"], disc, conf)
        return kind, tag, {"b0h_n_gateway": r["n_gateway"], "b0h_n_bell": r["n_bell"], "b0h_n_valley": r["n_valley"],
                           "b0h_program": r["program"], "b0h_sec": time.time() - t0}
    if kind == "T":
        _, tag, disc, conf, key = task[:5]
        pop = task[5] if len(task) > 5 else None
        fpD, fpC, XuD = CTX["fp"].get((key, pop)) or CTX["fp"][key]
        r = NL.split_T(CTX["D"], CTX["C"], XuD, fpD, fpC, disc, conf)
        return kind, tag, {"K": r["K"], "K_bell": r["K_bell"], "T": r["T"], "T_bell": r["T_bell"], "sec": time.time() - t0}
    raise ValueError(kind)


def run_pool(tasks):
    """Fresh fork per batch, so workers see the current CTX (fit parameters are added per boundary)."""
    if not tasks:
        return []
    with mp.get_context("fork").Pool(CTX["workers"]) as p:
        return p.map(_work, tasks, chunksize=1)


def gate1_half(H, Z, idx, dist, labels, a, b):
    """Locked interface test of (a, b) in one half with a precomputed kNN (``H`` is not used)."""
    r, _, _ = G.run_gate1(Z, labels, a, b, idx=idx, dist=dist, seed=0)
    return r


def v2_full(tag, labels_full, a, b, seed, out_rows):
    """Two-stage workflow for a labelling: interface test in the discovery half (Z_D) and in the replication half
    (Z_R) -> glmGamPoi fits on this labelling's cells in both halves -> T (split_T: discovery genes, then their
    replication) -> p against N_NULL_SMALL = 199 depth-matched pseudo-boundaries if T > 0 (p = 1 otherwise);
    program if p <= 0.05. Appends the result row to ``out_rows`` and returns it."""
    D, C = CTX["D"], CTX["C"]
    ld, lc = labels_full[D.rows], labels_full[C.rows]
    rd = gate1_half(D, CTX["ZD"], CTX["idxD"], CTX["distD"], ld, a, b)
    row = {"tag": tag, "a": a, "b": b, "gate1_disc_passed": rd.passed, "disc_J": rd.coherence["J"], "disc_coherence_pass": rd.coherence_pass,
           "disc_n_contact": rd.n_contact, "disc_n_gateway": rd.n_gateway, "gate1_conf_passed": None, "T": 0, "p": 1.0, "program": False}
    if not rd.passed:
        out_rows.append(row)
        return row
    rc = gate1_half(C, C.Z_R, CTX["idxC"], CTX["distC"], lc, a, b)
    row.update({"gate1_conf_passed": rc.passed, "conf_J": rc.coherence["J"], "conf_n_contact": rc.n_contact, "conf_n_gateway": rc.n_gateway})
    if not rc.passed:
        out_rows.append(row)
        return row
    vn = CTX["vn"]
    gdp = G.make_groups(len(D.rows), rd.gateway_cells, rd.contact_cells, ld, a, b)
    gcp = G.make_groups(len(C.rows), rc.gateway_cells, rc.contact_cells, lc, a, b)
    if min((gdp == g).sum() for g in NL.GROUPS) == 0 or min((gcp == g).sum() for g in NL.GROUPS) == 0:
        row["note"] = "empty group"
        out_rows.append(row)
        return row
    cd = np.flatnonzero(gdp != "")
    cc = np.flatnonzero(gcp != "")
    if CTX["phi_source"] == "real":  # this labelling's own group fits (as the real boundary)
        fitD = G.glm_jobs(D.X, vn, D.covars, cd, gdp[cd], modes=("fit",))["fit"]
        fitC = G.glm_jobs(C.X, vn, C.covars, cc, gcp[cc], modes=("fit",))["fit"]
    else:  # no-group fits on the set's own cells (as the real boundary under phi_source=population)
        fitD = G.fit0(D.X, vn, D.covars, cd, G.job_offset(D.X, cd, gdp[cd], G.nogroup_offset_method()))
        fitC = G.fit0(C.X, vn, C.covars, cc, G.job_offset(C.X, cc, gcp[cc], G.nogroup_offset_method()))
    fpD, fpC = NL.fit_params(fitD, vn), NL.fit_params(fitC, vn)
    XuD = None
    sets_d = tuple(np.flatnonzero(gdp == g) for g in NL.GROUPS)
    sets_c = tuple(np.flatnonzero(gcp == g) for g in NL.GROUPS)
    r = NL.split_T(D, C, XuD, fpD, fpC, sets_d, sets_c)
    row.update({"K": r["K"], "T": r["T"]})
    if r["T"] > 0:
        n_d, n_c = len(rd.gateway_cells), len(rc.gateway_cells)
        draws, info = NL.draw_pseudo(D, C, G.POPULATIONS, n_d, n_c, float(np.median(D.L[rd.gateway_cells])),
                                     float(np.median(C.L[rc.gateway_cells])), N_NULL_SMALL, seed=seed)
        CTX["fp"][tag] = (fpD, fpC, XuD)
        if CTX["phi_source"] == "population":
            for p_ in set(d["population"] for d in draws):
                CTX["fp"][(tag, p_)] = (CTX["pop_fp"][(p_, "discovery")], CTX["pop_fp"][(p_, "confirmation")], None)
        res = run_pool([("T", j, d["disc"], d["conf"], tag, d["population"]) for j, d in enumerate(draws)])
        Tn = np.array([x[2]["T"] for x in res])
        row.update({"n_null": len(Tn), "p": float((1 + (Tn >= r["T"]).sum()) / (1 + len(Tn))) if len(Tn) else np.nan,
                    "null_eligible": ";".join(info.get("eligible", []))})
        row["program"] = bool(len(Tn) and row["p"] <= 0.05)
    out_rows.append(row)
    return row


def main():
    """Runs the selected parts (b, c, d) and writes one table per part."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["b", "c", "d"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--phi_source", choices=["real", "population"], required=True)
    args = ap.parse_args()
    H = NL.load_halves()
    D, C = H["discovery"], H["confirmation"]
    m = G.meta()
    vn = G.var_names()
    lab_full = m["label"].to_numpy()
    stage_full = m["stage"].to_numpy()
    where = np.full(len(m), -1)
    local = np.full(len(m), -1)
    where[D.rows], local[D.rows] = 0, np.arange(len(D.rows))
    where[C.rows], local[C.rows] = 1, np.arange(len(C.rows))
    ZD = np.load(G.MODELS / "Z_D" / "Z_train.npy")
    kz = np.load(G.run14() / "discovery" / "knn_ZD.npz")
    kc = np.load(G.run14() / "confirmation" / "knn_ZR_conf.npz")
    # B0hSelector is only used by the 'b0h_label' tasks, which main() does not create
    sel = b0h.B0hSelector(G.x_bmi_joint(), k_fate_max=50)
    CTX.update(D=D, C=C, vn=vn, where=where, local=local, sel=sel, ZD=ZD, idxD=kz["idx"], distD=kz["dist"],
               idxC=kc["idx"], distC=kc["dist"], fp={})
    out = G.run13()
    nsdir = G.STEP13 / "null_sets" / f"run_{G.run_tag()}"
    nsdir.mkdir(parents=True, exist_ok=True)
    G.log(f"offset = {G.offset_method()}; run folder {out}")
    CTX["workers"] = args.workers
    CTX["phi_source"] = args.phi_source
    if args.phi_source == "population":
        CTX["pop_fp"] = {(p, h): NL.fit_params(pd.read_csv(G.run13() / f"fit0_{h}_{p.replace(' ', '_')}.csv.gz"), vn)
                         for p in G.POPULATIONS for h in ("discovery", "confirmation")}
    # B0h on labellings (b, d) is offset- and Z_R-independent: precomputed by run_b0h_labelings.py
    pre = pd.read_csv(G.OUT13 / "b0h_labelings.csv")
    B0H_PRE = {r["tag"]: {k: r[k] for k in pre.columns if k.startswith("b0h_")} for _, r in pre.iterrows()}

    if "b" in args.parts:
        rows_v2, rows_b0h = [], []
        b0h_res = B0H_PRE
        for i, (key, a, b, k) in enumerate(G.NONADJ):
            r = v2_full(key, lab_full, a, b, 4000 + i, rows_v2)
            rows_b0h.append({"tag": key, **b0h_res[key]})
            G.log(f"(b) {key}: v2 {r} | B0h {b0h_res[key]}")
        pd.DataFrame(rows_v2).merge(pd.DataFrame(rows_b0h), on="tag").to_csv(out / f"phi_{args.phi_source}" / "null_b_nonadjacent.csv", index=False)

    if "c" in args.parts:
        Z = D.Z_R
        idxDR, _ = score.knn_graph(Z, k=30, n_jobs=6)
        rows_all = []
        for bi, (key, a, b, k) in enumerate(G.BOUNDARIES):
            sd = np.load(G.run14() / "discovery" / f"sets_{key}.npz")
            sc = np.load(G.run14() / "confirmation" / f"sets_{key}.npz")
            n_d, n_c = len(sd["gateway_local"]), len(sc["gateway_local"])
            if n_d == 0 or n_c == 0:
                continue
            s0d = NL.s0_half(idxDR, D.labels, a, b)
            s0c = NL.s0_half(kc["idx"], C.labels, a, b)
            sets, info = NL.remote_sets(D, C, s0d, s0c, a, b, n_d, n_c, N_C, seed=2000 + bi)
            NL.save_null_sets(nsdir / f"remote_{key}.npz", sets, D, C)
            G.log(f"(c) {key}: {len(sets)} remote sets; {info}")
            if CTX["phi_source"] == "real":
                fpD = NL.fit_params(pd.read_csv(G.run14() / "discovery" / f"fit_{key}.csv.gz"), vn)
                fpC = NL.fit_params(pd.read_csv(G.run14() / "confirmation" / f"fit_{key}.csv.gz"), vn)
            else:  # remote sets lie in A u B: phi/gamma from the boundary's own no-group fits (as its real T_obs)
                fpD = NL.fit_params(pd.read_csv(G.run13() / f"fit0_discovery_real_{key}.csv.gz"), vn)
                fpC = NL.fit_params(pd.read_csv(G.run13() / f"fit0_confirmation_real_{key}.csv.gz"), vn)
            CTX["fp"][key] = (fpD, fpC, None)
            tasks = [("T", j, s["disc"], s["conf"], key) for j, s in enumerate(sets)] + [("b0h_given", j, s["disc"], s["conf"]) for j, s in enumerate(sets)]
            res = run_pool(tasks)
            nullA = pd.read_csv(out / f"phi_{CTX['phi_source']}" / f"nullA_{key}.csv")
            Tn = nullA.loc[nullA.kind == "T", "T"].astype(float).to_numpy()
            cd_real, cc_real = set(sd["contact_local"]), set(sc["contact_local"])
            for j, s in enumerate(sets):
                rT = [x[2] for x in res if x[0] == "T" and x[1] == j][0]
                rB = [x[2] for x in res if x[0] == "b0h_given" and x[1] == j][0]
                p = float((1 + (Tn >= rT["T"]).sum()) / (1 + len(Tn))) if len(Tn) else np.nan
                rows_all.append({"boundary": key, "draw": j, "frac_A_d": s["frac_A_d"], "frac_A_c": s["frac_A_c"],
                                 "med_lib_d": s["med_lib_d"], "med_lib_c": s["med_lib_c"],
                                 "overlap_real_contact_disc_ZD": len(set(s["disc"][0]) & cd_real),
                                 "overlap_real_contact_conf": len(set(s["conf"][0]) & cc_real),
                                 # the two-stage workflow never tests a predefined set (see module docstring)
                                 "v2_full_program": False, "gate2_alone_K": rT["K"], "gate2_alone_T": rT["T"],
                                 "gate2_alone_p": p, "gate2_alone_program": bool(p <= 0.05), "n_nullA": len(Tn), **rB})
            G.log(f"(c) {key} done")
        pd.DataFrame(rows_all).to_csv(out / f"phi_{args.phi_source}" / "null_c_remote.csv", index=False)

    if "d" in args.parts:
        rows_v2, b0h_tasks, perms = [], [], {}
        for bi, (key, a, b, k) in enumerate(G.BOUNDARIES):
            for r in range(N_D):
                # same seeds as run_b0h_labelings.py, so the B0h results refer to the same permutations
                seed = 3000 + 100 * bi + r
                lp = v2nulls.permute_labels_within(lab_full, strata=stage_full, among=(a, b), seed=seed)
                perms[(key, r)] = lp
        b0h_res = {(t.split("#")[0], int(t.split("#")[1])): v for t, v in B0H_PRE.items() if "#" in t}
        for bi, (key, a, b, k) in enumerate(G.BOUNDARIES):
            for r in range(N_D):
                row = v2_full(f"{key}#{r}", perms[(key, r)], a, b, 5000 + 100 * bi + r, rows_v2)
                row.update({"boundary": key, "perm": r, **b0h_res[(key, r)]})
            G.log(f"(d) {key}: v2 programs {sum(x['program'] for x in rows_v2 if x.get('boundary') == key)}/{N_D}; "
                  f"B0h programs {sum(bool(b0h_res[(key, r)]['b0h_program']) for r in range(N_D))}/{N_D}")
        pd.DataFrame(rows_v2).to_csv(out / f"phi_{args.phi_source}" / "null_d_permutation.csv", index=False)
    G.log("done")


if __name__ == "__main__":
    main()
