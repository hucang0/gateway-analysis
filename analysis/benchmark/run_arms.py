#!/usr/bin/env python
"""Benchmark against reference methods, process B: all arms and per-replicate metrics for each simulated dataset (CPU).

Waits for sims/reps/<id>.npz from process A, then runs B0h, B0p, B1-B3 (interface test + held-out program
test), T1 (CellRank conn/pt; train fold and full counts), G1 (native and held-out), the S2
boundary-level tests, and writes sims/results/<id>.json plus per-arm gene tables.

Usage: python run_arms.py cells   (stage 1: everything except the held-out program test)
       python run_arms.py genes   (stage 2: held-out program test of the B1-B3 and T1 cell sets in
                                   sims/sets/<id>.npz with the offset of config/offset_choice.yaml)
Environment: BENCH_THREADS (threads), BENCH_ONLY (comma-separated dataset ids). Genes-stage workers
share the queue through claim files in sims/claims/.
"""
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from _lib.core import limit_threads  # noqa: E402

NT = int(os.environ.get("BENCH_THREADS", "3"))
limit_threads(NT)
os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchlib as K  # noqa: E402

warnings.filterwarnings("ignore")


def nt_now():
    """Worker count for R jobs, re-read before each dataset (logs/threads_<stage>.txt overrides BENCH_THREADS)."""
    f = K.STEP / "logs" / f"threads_{STAGE}.txt"
    try:
        return max(1, int(f.read_text().strip()))
    except Exception:  # noqa: BLE001
        return NT


STAGE = sys.argv[1] if len(sys.argv) > 1 else "cells"


def gene_tab_save(tab, ds, arm):
    p = K.STEP / "sims/genes" / f"{ds}__{arm}.csv.gz"
    tab.to_csv(p, index=False)


def process(ci, r):
    """Cells stage for dataset (config ci, replicate r): all arms except the held-out program test; writes
    sims/results/<id>.json and the B1-B3/T1 cell sets in sims/sets/<id>.npz."""
    ds = K.ds_id(ci, r)
    out = K.STEP / "sims/results" / f"{ds}.json"
    if out.exists():
        return
    t_all = time.time()
    tim = {}
    d, seed = K.make_dataset(ci, r)
    R = np.load(K.reps_path(ci, r), allow_pickle=False)
    Xtr, Xte = K.load_split(ci, r)
    assert ((Xtr + Xte) != d.counts).nnz == 0, "split does not add up to the counts"
    labels = d.labels.astype(str)
    genes = d.genes["gene"].to_numpy().astype(str)
    gtype = d.genes.set_index("gene")["type"]
    peaks = set(gtype.index[gtype == "peak"])
    troughs = set(gtype.index[gtype == "trough"])
    scen = K.CONFIGS[ci][0]
    truth = d.cells["role"].to_numpy() == "transition"
    is_p1 = scen == "P1"
    res = {"dataset": ds, "ci": ci, "r": r, "seed": seed, "scenario": scen, "n_T": K.CONFIGS[ci][1], "eps": float(R["eps"]), "tau_umi": int(R["tau"]),
           "rep_info": str(R["info"]), "arms": {}}
    A = res["arms"]
    tabs = {}

    # ---------------- B1-B3: interface test on training-fold representations
    t = time.time()
    g1 = {}
    for arm, key in (("B1", "pca_tr"), ("B2", "scvi_tr"), ("B3", "bmi_tr")):
        g = K.run_gate1(labels, R[key], seed, NT)
        g1[arm] = g
        a = {"rep": key, "gate1_pass": bool(g.passed), "coherence_pass": bool(g.coherence_pass), "n_contact": int(g.n_contact),
             "n_gateway": int(g.n_gateway), "J": float(g.coherence["J"]), "n_components": len(g.components)}
        if is_p1:
            a["auprc_s"] = K.auprc(g.s, truth)
            a["auprc_s0"] = K.auprc(g.s0, truth)
            a["set"] = K.set_metrics(g.gateway_cells, truth)
        A[arm] = a
    tim["gate1"] = time.time() - t

    # full-depth interface-test scores (secondary C1 table) on the B0p / B0h representations
    t = time.time()
    for arm, key in (("V2full_pca", "pca_full"), ("V2full_bmi", "bmi_full")):
        s0, s = K.s0_s(labels, R[key], NT)
        if is_p1:
            A[arm] = {"rep": key, "auprc_s": K.auprc(s, truth), "auprc_s0": K.auprc(s0, truth)}

    # ---------------- B0h / B0p: original procedure on full counts
    for arm, key in (("B0p", "pca_full"), ("B0h", "bmi_full")):
        h = K.historical(d.counts, labels, R[key], NT)
        tab = h["genes"]
        tabs[arm] = tab
        a = {"rep": key, "n_gateway": h["n_gateway"], "n_bell": int(tab["bell"].sum()), "n_valley": int(tab["valley"].sum())}
        a["program"] = bool(a["n_bell"] + a["n_valley"] > 0)
        if is_p1:
            a["auprc_s"] = K.auprc(h["score"], truth)
            a["set"] = K.set_metrics(np.flatnonzero(h["is_gateway"]), truth)
        A[arm] = a
    tim["historical"] = time.time() - t

    # ---------------- T1: CellRank (train fold: C1 primary + gene tests; full: C1 secondary)
    t = time.time()
    t1sets = {}
    b3n = int(g1["B3"].n_gateway) if g1["B3"].passed else 0
    for fold, key in (("tr", "pca_tr"), ("full", "pca_full")):
        for kern in ("conn", "pt"):
            nm = f"T1{kern}_{fold}"
            H, pB, info = K.cellrank_T1(R[key], labels, kern, seed=0)
            a = {"rep": key, **info, "pB_mean": float(np.nanmean(pB))}
            if is_p1:
                a["auprc"] = K.auprc(H, truth)
            if fold == "tr":
                for rule, n in (("fixed", K.T1_FIXED_N), ("matched", b3n if b3n > 0 else K.T1_FIXED_N)):
                    t1sets[f"T1{kern}_{rule}"] = K.top_cells(H, n)
                    if is_p1:
                        a[f"set_{rule}"] = K.set_metrics(t1sets[f"T1{kern}_{rule}"], truth)
            A[nm] = a
    tim["cellrank"] = time.time() - t

    # ---------------- G1: Slingshot + tradeSeq (native: full counts; heldout: train PCA + test counts)
    t = time.time()
    for nm, cnt, key in (("G1native", d.counts, "pca_full"), ("G1heldout", Xte, "pca_tr")):
        try:
            tab, cells, pts, meta = K.run_g1(cnt, R[key], labels, genes, n_workers=nt_now())
            tabs[nm] = tab
            a = {"rep": key, "points": pts, "meta": meta, "n_bell": int(tab["bell"].sum()), "n_valley": int(tab["valley"].sum()), "n_tested": int(len(tab))}
            a["program"] = bool(a["n_bell"] + a["n_valley"] > 0)
            if is_p1:
                sc = -np.abs(cells["pseudotime"].to_numpy() - pts["t_star"])
                a["auprc_cell"] = K.auprc(sc, truth)
            A[nm] = a
        except Exception as e:  # noqa: BLE001
            A[nm] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
    tim["g1"] = time.time() - t

    # ---------------- gene metrics for the arms that do not use the held-out program test (B0h, B0p, G1)
    for nm in ("B0p", "B0h", "G1native", "G1heldout"):
        tab = tabs.get(nm)
        if tab is None or "error" in A.get(nm, {}):
            continue
        gene_tab_save(tab, ds, nm)
        gene_metrics(A[nm], tab, is_p1, peaks, troughs)

    # cell sets handed to the held-out program test (stage "genes")
    sets = {arm: np.asarray(g1[arm].gateway_cells, dtype=np.int64) for arm in ("B1", "B2", "B3") if g1[arm].passed}
    sets.update(t1sets)
    tmp = K.STEP / "sims/sets" / f"{ds}.tmp.npz"
    np.savez_compressed(tmp, **{k: v for k, v in sets.items()})
    os.replace(tmp, K.STEP / "sims/sets" / f"{ds}.npz")
    res["seconds"] = {k: round(v, 1) for k, v in tim.items()}
    res["seconds"]["total"] = round(time.time() - t_all, 1)
    K.jdump(res, out)
    print(f"[B] {ds} cells stage done {res['seconds']}", flush=True)


def gene_metrics(a, tab, is_p1, peaks, troughs):
    # P1: recall of peak/trough genes at the empirical FDR and nominal calls; S2: every call is false
    if is_p1:
        a["recall_bell_efdr"] = K.recall_at_efdr(tab, peaks, "bell")
        a["recall_valley_efdr"] = K.recall_at_efdr(tab, troughs, "valley")
        a["nominal_bell"] = K.nominal_calls(tab, peaks, "bell")
        a["nominal_valley"] = K.nominal_calls(tab, troughs, "valley")
    else:
        a["n_false_calls"] = int(a.get("n_bell", 0) + a.get("n_valley", 0))


def process_genes(ci, r, offset_spec):
    """Stage 'genes': held-out program test (B1-B3 if the interface test passed; T1 variants) with the chosen offset,
    and on S2 the boundary-level program decision. Writes sims/results/<id>__v2genes.json."""
    ds = K.ds_id(ci, r)
    out = K.STEP / "sims/results" / f"{ds}__v2genes.json"
    if out.exists():
        return
    t0 = time.time()
    d, seed = K.make_dataset(ci, r)
    R = np.load(K.reps_path(ci, r), allow_pickle=False)
    _Xtr, Xte = K.load_split(ci, r)
    labels = d.labels.astype(str)
    genes = d.genes["gene"].to_numpy().astype(str)
    gtype = d.genes.set_index("gene")["type"]
    peaks = set(gtype.index[gtype == "peak"])
    troughs = set(gtype.index[gtype == "trough"])
    is_p1 = K.CONFIGS[ci][0] == "P1"
    S = dict(np.load(K.STEP / "sims/sets" / f"{ds}.npz"))
    off = K.offset_method(offset_spec)
    res = {"dataset": ds, "offset": off, "arms": {}}
    A = res["arms"]
    gt = K.v2_gene_tests(Xte, genes, labels, S, offset=off, n_workers=min(2, nt_now()))
    for nm in ("B1", "B2", "B3", "T1conn_fixed", "T1conn_matched", "T1pt_fixed", "T1pt_matched"):
        if nm not in S:  # The interface test failed: no interface called, nothing tested
            A[nm] = {"n_bell": 0, "n_valley": 0, "n_tested": 0}
            gene_metrics(A[nm], None, is_p1, peaks, troughs)
            if not is_p1:
                A[nm].update(boundary=None, program=False, program_gene_level=False)
            continue
        called, grp = gt[nm]
        used = called.attrs.get("offset")
        assert used == off, f"gene test ran with offset {used}, expected {off}"
        tab = K.v2_tables_from_called(called)
        gene_tab_save(tab, ds, nm)
        A[nm] = {"n_bell": int(tab["bell"].sum()), "n_valley": int(tab["valley"].sum()), "n_tested": int(len(tab)),
                 "n_gateway_group": int((grp == "gateway").sum()), "offset_used": used}
        gene_metrics(A[nm], tab, is_p1, peaks, troughs)
        if not is_p1:
            key = {"B1": "pca_tr", "B2": "scvi_tr", "B3": "bmi_tr"}.get(nm, "pca_tr")
            bi = K.boundary_test(Xte, genes, labels, R[key], S[nm], seed, offset=off)
            A[nm]["boundary"] = bi
            A[nm]["program"] = bool(bi["p_boundary"] <= 0.05)
            A[nm]["program_gene_level"] = bool(A[nm]["n_bell"] + A[nm]["n_valley"] > 0)
    res["seconds"] = round(time.time() - t0, 1)
    K.jdump(res, out)
    print(f"[C] {ds} genes stage done {res['seconds']}s", flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "cells"
    jobs = [(ci, r) for r in range(K.N_REP) for ci in range(len(K.CONFIGS))]
    offset_spec = K.load_offset_choice(wait=True) if stage == "genes" else None
    only = os.environ.get("BENCH_ONLY")
    if only:
        jobs = [j for j in jobs if K.ds_id(*j) in only.split(",")]
    pending = list(jobs)
    while pending:
        progressed = False
        for j in list(pending):
            done_f = K.STEP / "sims/results" / (f"{K.ds_id(*j)}.json" if stage == "cells" else f"{K.ds_id(*j)}__v2genes.json")
            if done_f.exists():
                pending.remove(j)
                continue
            need = K.reps_path(*j) if stage == "cells" else K.STEP / "sims/sets" / f"{K.ds_id(*j)}.npz"
            if not need.exists():
                continue
            if stage == "genes":  # atomic claim so that several genes workers share one queue
                claim = K.STEP / "sims/claims" / f"{K.ds_id(*j)}.claim"
                claim.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.close(os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    pending.remove(j)
                    continue
            try:
                process(*j) if stage == "cells" else process_genes(*j, offset_spec)
            except Exception:  # noqa: BLE001
                print(f"[B] {K.ds_id(*j)} FAILED\n{traceback.format_exc()}", flush=True)
                (K.STEP / "logs" / f"fail_{stage}_{K.ds_id(*j)}.txt").write_text(traceback.format_exc())
            pending.remove(j)
            progressed = True
        if not progressed and pending:
            time.sleep(60)


if __name__ == "__main__":
    main()
