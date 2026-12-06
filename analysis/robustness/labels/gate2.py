"""Label sensitivity, step 3 of 4: interface test on the training-part representation and program test (glmGamPoi)
on the held-out test part of the counts, for every perturbation of every focal boundary of one atlas (run order in
common.py). Also produces the program outcome of the k x m sweep of robustness/parameters (jobs ``sweep_k<k>_m<m>``).

    python gate2.py <dataset> [--no-majority] [--workers 3] [--batch coarse|full|none] [--gate1-only]

Cells are selected on the training part only (Z_train); the gene test uses only the test-part counts, so the
counts that select the cells are not reused to test them. Perturbed labels are used both for the interface test
and for the A/B flanks of the program test. Covariates: test-part log library size (through the offset of
config/offset_choice.yaml), S and G2M scored on the training part, and a batch factor (``--batch coarse``, the
setting of the paper: WOT sequencing channel C1/C2, gastrulation sequencing batch; pancreas has none).

Inputs: work_dir/labels/fold/<dataset>/ from train_fold.py or adopt_fold.py (SOURCE.json points to a reused split),
config/offset_choice.yaml, archive embeddings (labels, gene names, batch columns).
Outputs (work_dir/labels): gate1_train_runs_<dataset>.csv (interface test of every run on Z_train),
gate2/<boundary>__<tag>.csv.gz (calls per tested gene) and .json (T, numbers of calls and cells),
gate2/<boundary>__none__table.csv (full unperturbed gene table, input of enrichment/enrich.py; for wot_MET_IPS also
the channel-adjusted serum table of Fig. 4), gate2_runs_<dataset>.csv (one row per run). Finished jobs are skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import perturb as PT  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import data, de  # noqa: E402

OFFSET_YAML = P.CONFIG / "offset_choice.yaml"
SWEEP_K = (15, 30, 50)
SWEEP_M = (2, 3, 4)


def log(m):
    print(f"[gate2 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _csrstore(d):
    """Read a CSR matrix stored as separate .npy files (heldout/wot/wotlib.CSRStore layout) into memory."""
    meta = json.load(open(d / "meta.json"))
    data_ = np.load(d / "data.npy", mmap_mode="r")
    ind = np.load(d / "indices.npy", mmap_mode="r")
    ip = np.load(d / "indptr.npy")
    return sparse.csr_matrix((np.asarray(data_, dtype=np.int32), np.asarray(ind, dtype=np.int32), ip), shape=tuple(meta["shape"]))


def load_fold(dataset):
    """Own fold (train_fold.py) or a reused held-out split (SOURCE.json from adopt_fold.py).
    Returns dir, Z_train, test-fold CSR (all genes), test library sizes, S/G2M frame, info, batch (or None)."""
    d = C.STEP_LABELS / "fold" / dataset
    Z = np.load(d / "Z_train.npy")
    if (d / "SOURCE.json").exists():
        S = json.load(open(d / "SOURCE.json"))
        base = P.WORK / S["reused_from"]
        tf = S["test_fold"]
        Xte = sparse.load_npz(base / tf["path"]).tocsr() if tf["kind"] == "npz" else _csrstore(base / tf["path"])
        batch = None
        if "covariates" in S:
            cv = pd.read_csv(base / S["covariates"]["path"])
            lib = np.exp(cv[S["covariates"]["log_L"]].to_numpy())
            cc = pd.DataFrame({"S": cv[S["covariates"]["S"]].to_numpy(), "G2M": cv[S["covariates"]["G2M"]].to_numpy()})
        else:
            lib = pd.read_parquet(base / S["libsizes"]["path"])[S["libsizes"]["column"]].to_numpy().astype(np.float64)
            ccp = pd.read_parquet(base / S["cc"]["path"])
            cc = pd.DataFrame({"S": ccp["S"].to_numpy(), "G2M": ccp["G2M"].to_numpy()})
        if S.get("batch"):
            batch = pd.read_parquet(base / S["cells"]["path"])[S["batch"]].astype(str).to_numpy()
        # the reused library sizes must be the row sums of the reused test part (same cells, same order)
        lib_chk = np.asarray(Xte.sum(1)).ravel()
        assert np.allclose(lib_chk, lib, rtol=1e-6), "test-fold library sizes do not match the reused covariates"
        return d, Z, Xte, lib, cc, S, batch
    Xte = sparse.load_npz(d / "test_fold.npz").tocsr()
    lib = np.load(d / "lib_test.npy").astype(np.float64)
    cc = pd.read_csv(d / "cc_train.csv")
    info = json.load(open(d / "train_info.json"))
    batch = data.read_obs_column(str(C.emb_path(dataset)), "sample").astype(str) if dataset == "gastrulation" else None
    return d, Z, Xte, lib, cc, info, batch


def build_jobs(dataset, Z, labels, with_majority=True):
    """Interface test on Z_train for every perturbation; returns job specs and interface-test rows."""
    reps = {k: C.make_rep("train", Z, k) for k in SWEEP_K}
    rep = reps[30]
    jobs, rows = [], []
    for bi, fb in enumerate(C.FOCAL):
        if fb["dataset"] != dataset:
            continue
        a, b = fb["a"], fb["b"]
        P = C.locked_params()
        base = C.run_gate1(rep, labels, a, b, P)
        G0 = base.gateway_cells
        omega, c_a, c_b, s0 = PT.boundary_zone(rep.idx, labels, a, b)
        meta = dict(boundary=fb["id"], dataset=dataset, a=a, b=b, n_omega=int(omega.size))

        # record one interface-test run; a program-test job is created only if the run passes and all three groups are non-empty
        def add(tag, kind, level, seed, lab, res, extra=None):
            row = {**meta, "tag": tag, "perturbation": kind, "level": level, "seed": seed, "n_changed": int((lab != labels).sum()), **C.gate1_row(res, G0), **(extra or {})}
            rows.append(row)
            if res.passed:
                grp = de.make_groups(len(lab), res.gateway_cells, lab, a, b)
                cells = np.flatnonzero(grp != "")
                if all((grp[cells] == g).any() for g in de.GROUPS):
                    jobs.append({"boundary": fb["id"], "tag": tag, "cells": cells, "group": grp[cells]})

        add("none", "none", 0.0, 0, labels, base)
        for li, x in enumerate(C.LEVELS):
            for s in C.SEEDS:
                sel = PT.select_uniform(omega, x, PT._rng(bi, li, s))
                lab = PT.flip(labels, sel, a, b)
                add(f"flip_{x}_{s}", "flip", x, s, lab, C.run_gate1(rep, lab, a, b, P))
                if with_majority:
                    lab = PT.majority(labels, sel, c_a, c_b, a, b)
                    add(f"majority_{x}_{s}", "majority", x, s, lab, C.run_gate1(rep, lab, a, b, P))
        lab, info = PT.leiden_relabel(Z, labels, a, b, resolution=1.0, seed=0)
        add("leiden_r1_0", "leiden_r1", 1.0, 0, lab, C.run_gate1(rep, lab, a, b, P), {"leiden_frac_changed": info["frac_changed"], "leiden_n_clusters": info["n_clusters"]})
        for k in SWEEP_K:
            for m in SWEEP_M:
                if k == 30 and m == 3:  # locked setting = the unperturbed run "none"
                    continue
                Pk = C.locked_params(k=k, m=m)
                # "level" of a sweep row encodes k and m as 10 k + m (e.g. 153 = k 15, m 3)
                add(f"sweep_k{k}_m{m}", "sweep", float(k * 10 + m), 0, labels, C.run_gate1(reps[k], labels, a, b, Pk), {"k": k, "m": m})
        log(f"{fb['id']}: Z_train base n_gw={base.n_gateway} |Omega|={omega.size}")
    return jobs, rows


def offset_method() -> str:
    """Program-test offset method named in config/offset_choice.yaml (tmm_groups in the paper)."""
    import yaml

    O = yaml.safe_load(open(OFFSET_YAML))
    for key in ("offset", "method", "choice", "offset_method"):
        v = O.get(key) if isinstance(O, dict) else None
        if isinstance(v, dict):
            v = v.get("method", v.get("offset"))
        if isinstance(v, str) and v in de.OFFSET_METHODS:
            return v
    raise SystemExit(f"cannot read an offset method from {OFFSET_YAML}: {O}")


def covars_for(lib, cc, batch):
    """Covariate frame (log_L, S, G2M[, batch]) aligned with the rows of the test part; also whether batch is used."""
    cov = pd.DataFrame({"log_L": np.log(np.maximum(lib, 1.0)), "S": cc["S"].to_numpy(), "G2M": cc["G2M"].to_numpy()})
    if batch is not None:
        cov["batch"] = np.asarray(batch).astype(str)
    return cov, (batch is not None)


def main():
    """Interface test of all runs on Z_train, then the program test of every passing run in chunks of jobs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--no-majority", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=6)
    ap.add_argument("--gate1-only", action="store_true", help="Interface test on Z_train only (the program test waits for offset_choice.yaml)")
    ap.add_argument("--batch", default="coarse", choices=["coarse", "full", "none"],
                    help="batch covariate: coarse = WOT channel C1/C2, gastrulation sequencing.batch (chosen for runtime); full = library / sample")
    a = ap.parse_args()
    ds = a.dataset
    _, labels = C.load_frozen(ds)
    var = data.read_var_names(str(C.emb_path(ds)))
    outdir = C.STEP_LABELS / "gate2"
    outdir.mkdir(exist_ok=True)
    Z = np.load(C.STEP_LABELS / "fold" / ds / "Z_train.npy")
    jobs, rows = build_jobs(ds, Z, labels, with_majority=not a.no_majority)
    G1 = pd.DataFrame(rows)
    G1.to_csv(C.STEP_LABELS / f"gate1_train_runs_{ds}.csv", index=False)
    if a.gate1_only:
        log(f"{ds}: interface test on Z_train written ({len(jobs)} program-test jobs pending)")
        return
    if not OFFSET_YAML.exists():
        raise SystemExit("offset_choice.yaml not found: the program test needs the offset choice")
    d, Z2, Xte, lib, cc, info, batch = load_fold(ds)
    assert np.array_equal(Z2, Z)
    if a.batch == "none":
        batch = None
    elif a.batch == "coarse" and batch is not None:
        if ds == "wot_serum":
            batch = np.array([str(x).rsplit("_", 1)[-1] for x in batch])  # library D<day>_<medium>_<C1|C2> -> channel
        elif ds == "gastrulation":
            batch = data.read_obs_column(str(C.emb_path(ds)), "sequencing.batch").astype(str)
    log(f"batch covariate mode {a.batch}: {None if batch is None else sorted(set(batch))[:10]}")
    offset = offset_method()
    log(f"offset method from offset_choice.yaml: {offset}")
    cov, bk = covars_for(lib, cc, batch)
    zero = np.flatnonzero(lib <= 0)  # cells with no test-part counts are dropped from every job
    cfg = de.DEConfig()
    todo = [j for j in jobs if not (outdir / f"{j['boundary']}__{j['tag']}.csv.gz").exists()]

    def prio(j):  # run order only (all jobs are run): reference, 10% flips (primary level), Leiden, sweep, 5%, 20%
        t = j["tag"]
        return (0 if t == "none" else 1 if t.startswith("flip_0.1_") else 2 if t.startswith("leiden") else 3 if t.startswith("sweep") else 4 if t.startswith("flip_0.05") else 5, t)

    todo.sort(key=prio)
    log(f"{ds}: {len(jobs)} jobs ({len(todo)} to run); batch covariate={bk}; zero-library test cells={zero.size}")
    for j in todo:
        bad = np.isin(j["cells"], zero)
        if bad.any():
            j["group"], j["cells"] = j["group"][~bad], j["cells"][~bad]
    for s in range(0, len(todo), a.chunk):
        chunk = todo[s:s + a.chunk]
        t0 = time.time()
        res = de.run_glmgampoi_jobs(Xte, var, cov, [{"cells": j["cells"], "group": j["group"]} for j in chunk], cfg, mode="de", n_workers=a.workers, offset=offset)
        for j, r in zip(chunk, res):
            called = de.call_genes(r, cfg)
            keep = ["gene", "lfc_A", "lfc_B", "p_bell", "p_valley", "q_bell", "q_valley", "bell", "valley"]
            meta = {"offset": offset, "batch_mode": a.batch, "covariates_used": r.attrs.get("covariates_used"), "n_cells": r.attrs.get("n_cells"), "n_genes_tested": r.attrs.get("n_genes_tested"), "fit_seconds": r.attrs.get("fit_seconds")}
            if j["tag"] == "none":
                called.to_csv(outdir / f"{j['boundary']}__none__table.csv", index=False)
            called[keep].to_csv(outdir / f"{j['boundary']}__{j['tag']}.csv.gz", index=False)
            json.dump({**meta, "T": de.boundary_T(called), "n_bell": int(called["bell"].sum()), "n_valley": int(called["valley"].sum()),
                       "n_gateway": int((j["group"] == "gateway").sum()), "n_A_flank": int((j["group"] == "A_flank").sum()), "n_B_flank": int((j["group"] == "B_flank").sum())},
                      open(outdir / f"{j['boundary']}__{j['tag']}.json", "w"))
        log(f"chunk {s // a.chunk + 1}/{(len(todo) + a.chunk - 1) // a.chunk} done in {time.time() - t0:.0f}s")
    # gather
    out = []
    for r in rows:
        f = outdir / f"{r['boundary']}__{r['tag']}.json"
        g = json.load(open(f)) if f.exists() else {}
        out.append({**r, **{f"g2_{k}": v for k, v in g.items()}})
    pd.DataFrame(out).to_csv(C.STEP_LABELS / f"gate2_runs_{ds}.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
