#!/usr/bin/env python
"""Interface-test calibration on simulations (Supplementary Note 1; Methods, "Interface test") and the
real-data phases (Extended Data Fig. 3; the 27-boundary table behind Fig. 11 and result table R3).

Phases (run in this order):
  dev-precompute    simulate development replicates; PCA (all) and scVI (r < 10); cache per-pair quantities
  dev-grid          evaluate the interface-test grid on development replicates; select; write gate1_locked.yaml
                    (into the output folder; the locked profile used downstream is config/gate1_locked.yaml)
  fresh-precompute  simulate fresh replicates (refuses to run before the locked profile exists)
  fresh-eval        evaluate the locked setting (and the best round-1 setting) on fresh replicates
  real              real pairs (WOT serum, pancreas) on X_bmi_joint of the trained BMI-scVI models
  boundaries27      locked interface test on all 27 original boundaries (full-depth sets)

Usage: python run.py <phase> [--workers N] [--subset all|pca]   (--subset pca: fresh-precompute of the PCA-only
replicates, for a second process). Environment: GW_THREADS (threads per worker), GW_GATE1_CACHE (cache folder,
default the scratch folder gate1_cache). Inputs: config/gate1_locked.yaml (fresh and real phases),
config/datasets.json and archive embeddings (real phases). Outputs in <work>/gate1_calibration/:
dev_grid_round{1,2}.csv, gate1_locked.yaml, dev_selection.md, fresh_replicates.csv, fresh_summary.csv,
real_pairs*.csv/json and boundaries27*.csv/json (run_real.py).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("gate1_calibration")
LOCKED = P.CONFIG / "gate1_locked.yaml"
N_THREADS = int(os.environ.get("GW_THREADS", "2"))
from _lib.core import limit_threads  # noqa: E402

limit_threads(N_THREADS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from _lib.core import doublets, embed, score  # noqa: E402
from _lib.core import simulate as sim  # noqa: E402

CACHE = Path(os.environ.get("GW_GATE1_CACHE", str(P.scratch("gate1_cache"))))
CONFIGS = [
    dict(id=0, name="P1_nT10", scenario="P1", kw=dict(n_T=10)),
    dict(id=1, name="P1_nT30", scenario="P1", kw=dict(n_T=30)),
    dict(id=2, name="P1_nT100", scenario="P1", kw=dict(n_T=100)),
    dict(id=3, name="N1_50", scenario="N1", kw=dict(n_T=30, p_A=0.5)),
    dict(id=4, name="N1_80", scenario="N1", kw=dict(n_T=30, p_A=0.8)),
    dict(id=5, name="N1_95", scenario="N1", kw=dict(n_T=30, p_A=0.95)),
    dict(id=6, name="N2", scenario="N2", kw={}),
    dict(id=7, name="H1", scenario="H1", kw={}),
    dict(id=8, name="N3", scenario="N3", kw={}),
    dict(id=9, name="M1", scenario="M1", kw=dict(n_T=100)),
    dict(id=10, name="P1D_nT30", scenario="P1+D", kw=dict(n_T=30)),
]
CFG_BY_NAME = {c["name"]: c for c in CONFIGS}
N_REP = {"dev": 20, "fresh": 50}
N_SCVI = 10
K = 30
N_PERM = 200
GRID = dict(m=[3, 4, 5, 6, 8], J_min=[0.5, 0.6, 0.7, 0.8], rho_min=[0.6, 0.7, 0.8], n_min=[5, 10, 20],
            pann_thr=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, None])
ROUND2 = dict(variant=["spec", "depth"], assort=[None, 0.01, 0.05])
NULL_CFGS = ["N1_50", "N1_80", "N1_95", "N2"]
DET_CFGS = ["P1_nT30", "P1_nT100"]


def seed_of(phase, cid, r):
    return (100000 if phase == "dev" else 200000) + 1000 * cid + r


# ----------------------------------------------------------------- precompute
def precompute_one(args):
    """Simulate one replicate (``args`` = (phase, config id, replicate)) and cache, per representation and pair,
    the threshold-independent quantities: coherence with its permutation null, and pANN for both doublet
    variants ('spec': downsampled, 'depth': summed library). Returns (cache path, seconds)."""
    phase, cid, r = args
    limit_threads(N_THREADS)
    import warnings
    import logging

    warnings.filterwarnings("ignore")
    for lg in ("lightning", "lightning.pytorch", "scvi"):
        logging.getLogger(lg).setLevel(logging.ERROR)
    cfg = CONFIGS[cid]
    seed = seed_of(phase, cid, r)
    out = CACHE / phase / f"c{cid:02d}_r{r:02d}.pkl"
    if out.exists():
        return str(out), 0.0
    t0 = time.time()
    d = sim.simulate(cfg["scenario"], seed=seed, **cfg["kw"])
    res = {"phase": phase, "cid": cid, "config": cfg["name"], "r": r, "seed": seed, "reps": {}}
    res["truth"] = {
        "role": d.cells["role"].to_numpy().astype(str),
        "is_interface": d.cells["is_interface"].to_numpy(),
        "is_doublet": d.cells["is_doublet"].to_numpy(),
    }
    reps = ["pca"] + (["scvi"] if r < N_SCVI else [])
    for rep in reps:
        t1 = time.time()
        if rep == "pca":
            emb = embed.PCAEmbedding(n_comps=10, seed=seed).fit(d.counts)
            extra = {}
        else:
            emb = embed.ScviEmbedding(n_latent=10, max_epochs=200, batch_size=512, seed=seed, early_stopping=False).fit(d.counts)
            extra = {"epochs": emb.epochs_}
        Z = emb.Z_
        labels = sim.two_means_labels(Z, seed=seed) if cfg["scenario"] == "N3" else d.labels
        idx, _ = score.knn_graph(Z, k=K, n_jobs=N_THREADS)
        pairs = {}
        for a, b in d.pairs:
            coh = score.pair_coherence(idx, labels, a, b, n_perm=N_PERM, seed=seed)
            p_spec = doublets.pann_for_pair(d.counts, labels, a, b, Z, emb.transform, ratio=0.25, k=K, seed=seed + 1, n_jobs=N_THREADS, downsample=True)
            p_depth = doublets.pann_for_pair(d.counts, labels, a, b, Z, emb.transform, ratio=0.25, k=K, seed=seed + 2, n_jobs=N_THREADS, downsample=False)
            pairs[(a, b)] = {"coh": coh, "pann_spec": p_spec.astype(np.float32), "pann_depth": p_depth.astype(np.float32)}
        res["reps"][rep] = {"Z": Z.astype(np.float32), "idx": idx.astype(np.int16), "labels": np.asarray(labels).astype(str), "pairs": pairs, "seconds": time.time() - t1, **extra}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(res, fh)
    return str(out), time.time() - t0


def run_precompute(phase, n_workers, subset="all"):
    """Precompute every (config, replicate) of a phase with ``n_workers`` processes; fresh replicates only
    after the locked profile exists."""
    if phase == "fresh" and not LOCKED.exists():
        raise SystemExit("gate1_locked.yaml missing: fresh replicates are generated only after locking")
    jobs = [(phase, c["id"], r) for c in CONFIGS for r in range(N_REP[phase])]
    # scVI replicates first so that GPU work is spread over the run
    jobs.sort(key=lambda j: (j[2] >= N_SCVI, j[1], j[2]))
    if subset == "pca":  # PCA-only replicates (r >= N_SCVI), for a second process
        jobs = [j for j in jobs if j[2] >= N_SCVI]
    import multiprocessing as mp

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        for i, (path, sec) in enumerate(pool.imap_unordered(precompute_one, jobs)):
            if i % 20 == 0:
                print(f"[{phase}] {i + 1}/{len(jobs)} {Path(path).name} {sec:.1f}s elapsed {time.time() - t0:.0f}s", flush=True)
    print(f"[{phase}] done {len(jobs)} jobs in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ evaluation
def settings_list(round_no):
    """Grid of (m, n_min, pANN threshold, doublet variant, assortativity alpha); round 2 adds the 'depth'
    doublet variant and the assortativity filter. J_min and rho_min are applied later, in :func:`aggregate`."""
    rows = []
    variants = ["spec"] if round_no == 1 else ROUND2["variant"]
    assorts = [None] if round_no == 1 else ROUND2["assort"]
    for m in GRID["m"]:
        for n_min in GRID["n_min"]:
            for assort in assorts:
                for thr in GRID["pann_thr"]:
                    for var in (["none"] if thr is None else variants):
                        rows.append(dict(m=m, n_min=n_min, pann_thr=thr, variant=var, assort=assort))
    return rows


def eval_pair(entry, truth, a, b, Z, idx, labels, settings):
    """Raw counts for every setting (coherence handled at aggregation)."""
    coh = entry["coh"]
    pre = score.Gate1Precomputed(idx.astype(np.int64), labels, a, b, Z=Z, coherence=coh)
    inter = truth["is_interface"]
    dbl = truth["is_doublet"]
    n_int, n_dbl = int(inter.sum()), int(dbl.sum())
    rows = []
    cache_C = {}
    for s in settings:
        pre.pann = None if s["pann_thr"] is None else entry[f"pann_{s['variant']}"].astype(np.float64)
        p = score.Gate1Params(m=s["m"], n_min=s["n_min"], pann_max=s["pann_thr"], assort_alpha=s["assort"], J_min=-np.inf, rho_min=-np.inf, k=K)
        r = pre.evaluate(p, with_compositions=False)
        C = r.contact_cells
        keptC = np.setdiff1d(C, r.removed_cells, assume_unique=True)
        g = r.candidate_cells
        rows.append({
            **s,
            "survive": bool(g.size > 0),
            "n_contact": r.n_contact,
            "n_after_filter": r.n_after_filter,
            "n_gw": int(g.size),
            "int_C": int(inter[C].sum()), "int_Cf": int(inter[keptC].sum()), "int_gw": int(inter[g].sum()),
            "dbl_C": int(dbl[C].sum()), "dbl_Cf": int(dbl[keptC].sum()), "dbl_gw": int(dbl[g].sum()),
            "n_int": n_int, "n_dbl": n_dbl,
            "flagged_any": bool(any(c["flagged"] for c in r.components)) if r.components else False,
        })
    df = pd.DataFrame(rows)
    df["J"] = coh.J
    df["min_rho"] = coh.min_rho
    df["J_q99"] = coh.J_null_q
    return df


def eval_cache_file(args):
    """Evaluate every setting on one cached replicate (``args`` = (path, round, settings or None))."""
    path, round_no, settings_override = args
    limit_threads(1)
    with open(path, "rb") as fh:
        res = pickle.load(fh)
    settings = settings_override if settings_override is not None else settings_list(round_no)
    out = []
    for rep, R in res["reps"].items():
        for (a, b), entry in R["pairs"].items():
            df = eval_pair(entry, res["truth"], a, b, R["Z"], R["idx"], R["labels"], settings)
            df["rep"] = rep
            df["config"] = res["config"]
            df["r"] = res["r"]
            df["pair"] = f"{a}|{b}"
            out.append(df)
    return pd.concat(out, ignore_index=True)


def evaluate_phase(phase, round_no, n_workers, settings_override=None):
    files = sorted((CACHE / phase).glob("c*_r*.pkl"))
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(n_workers) as pool:
        parts = pool.map(eval_cache_file, [(str(f), round_no, settings_override) for f in files])
    return pd.concat(parts, ignore_index=True)


SET_KEYS = ["m", "n_min", "pann_thr", "variant", "assort"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def aggregate(raw: pd.DataFrame, J_list, rho_list) -> pd.DataFrame:
    """Replicate-level metrics per setting x (J_min, rho_min) x representation: passed (all pairs) /
    passed_any, detection (a transition cell among the gateway cells), minimum hub recall over pairs,
    third-state flag, gateway precision and recall, and doublet counts before/after the filter."""
    raw = raw.copy()
    raw["pann_thr"] = raw["pann_thr"].astype(object).where(raw["pann_thr"].notna(), "none")
    raw["assort"] = raw["assort"].astype(object).where(raw["assort"].notna(), "none")
    out = []
    for J_min in J_list:
        for rho_min in rho_list:
            coh_ok = (raw["J"] >= J_min) & (raw["min_rho"] >= rho_min) & (raw["J"] > raw["J_q99"])
            d = raw.assign(passed=coh_ok & raw["survive"], J_min=J_min, rho_min=rho_min)
            d["det"] = d["passed"] & (d["int_gw"] >= 1)
            d["hubrec"] = np.where(d["passed"], d["int_gw"] / d["n_int"].clip(lower=1), 0.0)
            d["flag"] = d["passed"] & d["flagged_any"]
            d["prec"] = np.where(d["passed"] & (d["n_gw"] > 0), d["int_gw"] / d["n_gw"].clip(lower=1), np.nan)
            d["rec"] = np.where(d["passed"], d["int_gw"] / d["n_int"].clip(lower=1), 0.0)
            keys = SET_KEYS + ["J_min", "rho_min", "rep"]
            # per (setting, config) replicate-level aggregation
            g = d.groupby(keys + ["config", "r"], dropna=False).agg(
                passed=("passed", "all"), passed_any=("passed", "any"), det=("det", "any"), hub_min=("hubrec", "min"), flag=("flag", "any"),
                prec=("prec", "mean"), rec=("rec", "mean"),
                int_C=("int_C", "sum"), int_Cf=("int_Cf", "sum"), int_gw=("int_gw", "sum"), n_int=("n_int", "sum"),
                dbl_C=("dbl_C", "sum"), dbl_Cf=("dbl_Cf", "sum"), dbl_gw=("dbl_gw", "sum"), n_dbl=("n_dbl", "sum"),
            ).reset_index()
            out.append(g)
    return pd.concat(out, ignore_index=True)


def setting_metrics(rep_level: pd.DataFrame) -> pd.DataFrame:
    """Selection metrics per setting x (J_min, rho_min) x representation."""
    keys = SET_KEYS + ["J_min", "rho_min", "rep"]
    rows = []
    for k_, g in rep_level.groupby(keys, dropna=False):
        row = dict(zip(keys, k_))
        byc = {c: gg for c, gg in g.groupby("config")}
        for c in NULL_CFGS:
            gg = byc.get(c)
            row[f"FI_{c}"] = gg["passed_any"].mean() if gg is not None else np.nan
            row[f"FIk_{c}"] = int(gg["passed_any"].sum()) if gg is not None else 0
            row[f"FIn_{c}"] = int(len(gg)) if gg is not None else 0
        for c in ["P1_nT10", "P1_nT30", "P1_nT100"]:
            gg = byc.get(c)
            row[f"det_{c}"] = gg["det"].mean() if gg is not None else np.nan
            if gg is not None:
                pr = gg["prec"].fillna(0)
                row[f"prec_{c}"] = gg.loc[gg["det"], "prec"].mean() if gg["det"].any() else np.nan
                row[f"rec_{c}"] = gg["rec"].mean()
        gg = byc.get("H1")
        row["hub_recall"] = gg["hub_min"].mean() if gg is not None else np.nan
        row["hub_ge80"] = (gg["hub_min"] >= 0.8).mean() if gg is not None else np.nan
        gg = byc.get("M1")
        row["M1_flag"] = gg["flag"].mean() if gg is not None else np.nan
        row["M1_pass"] = gg["passed_any"].mean() if gg is not None else np.nan
        gg = byc.get("N3")
        row["N3_pass"] = gg["passed_any"].mean() if gg is not None else np.nan
        gg = byc.get("P1D_nT30")
        if gg is not None:
            row["P1D_kept"] = gg["int_Cf"].sum() / max(gg["int_C"].sum(), 1)
            row["P1D_removed"] = 1 - gg["dbl_Cf"].sum() / max(gg["dbl_C"].sum(), 1)
            row["P1D_det"] = gg["det"].mean()
            row["P1D_gw_int_frac"] = gg["int_gw"].sum() / max(gg["n_int"].sum(), 1)
            row["P1D_gw_dbl_frac"] = gg["dbl_gw"].sum() / max(gg["n_dbl"].sum(), 1)
        rows.append(row)
    M = pd.DataFrame(rows)
    for col in ["P1D_kept", "P1D_removed", "P1D_det", "hub_recall", "M1_flag"] + [f"{p}_{c}" for p in ("det", "prec", "rec") for c in ("P1_nT10", "P1_nT30", "P1_nT100")]:
        if col not in M:
            M[col] = np.nan
    M["det_obj"] = M[["det_P1_nT30", "det_P1_nT100"]].mean(axis=1)
    f1 = []
    for c in DET_CFGS:
        p, r = M[f"prec_{c}"].fillna(0), M[f"rec_{c}"].fillna(0)
        f1.append(np.where(p + r > 0, 2 * p * r / (p + r).replace(0, 1), 0))
    M["loc_F1"] = np.mean(f1, axis=0)
    M["P1D_score"] = np.minimum(M["P1D_kept"] / 0.9, M["P1D_removed"] / 0.8)
    return M


def select(M: pd.DataFrame):
    """Apply the selection hierarchy (Supplementary Note 1). Returns (chosen row, wide table, log lines).

    H0: false-interface rate <= 5% on every null config and representation (at most floor(0.05 n)
    replicates). H1: mean minimum hub recall >= 0.8. H2: P1+D keeps >= 90% of transition contact cells and
    removes >= 80% of doublet contact cells. Among the candidates of the highest attainable level, the
    setting with the highest mean P1 detection (n_T = 30 and 100) wins; ties are broken by the P1+D score,
    M1 flagging, localisation F1, then smaller J_min and rho_min, larger m and n_min, and no or weaker filter."""
    keys = SET_KEYS + ["J_min", "rho_min"]
    W = M.pivot_table(index=keys, columns="rep", values=[c for c in M.columns if c not in keys + ["rep"]], aggfunc="first")
    W.columns = [f"{a}__{b}" for a, b in W.columns]
    W = W.reset_index()
    reps = sorted(M["rep"].unique())
    for rp in reps:  # all-NaN metrics are dropped by pivot_table; restore them
        for c in M.columns:
            if c not in keys + ["rep"] and f"{c}__{rp}" not in W:
                W[f"{c}__{rp}"] = np.nan
    # H0: FI <= 5% on every null config: <= floor(0.05 n) failures per representation
    h0 = np.ones(len(W), dtype=bool)
    for rp in reps:
        for c in NULL_CFGS:
            n = W[f"FIn_{c}__{rp}"]
            h0 &= W[f"FIk_{c}__{rp}"] <= np.floor(0.05 * n + 1e-9)
    W["H0"] = h0
    W["H1"] = np.all([W[f"hub_recall__{rp}"] >= 0.8 for rp in reps], axis=0)
    W["H2"] = np.all([(W[f"P1D_kept__{rp}"] >= 0.9) & (W[f"P1D_removed__{rp}"] >= 0.8) for rp in reps], axis=0)
    W["obj"] = np.mean([W[f"det_obj__{rp}"] for rp in reps], axis=0)
    for col in ["P1D_score", "M1_flag", "loc_F1"]:
        W[col] = np.mean([W[f"{col}__{rp}"] for rp in reps], axis=0)
    W["thr_num"] = W["pann_thr"].map(lambda x: 9.0 if x == "none" else float(x))
    log = []
    if not W["H0"].any():
        log.append("No setting meets H0 ([V] false-interface <= 5% on N1 x3 and N2).")
        return None, W, log
    cand = W[W["H0"]]
    level = "H0+H1+H2"
    if (cand["H1"] & cand["H2"]).any():
        cand = cand[cand["H1"] & cand["H2"]]
    elif cand["H1"].any():
        cand = cand[cand["H1"]]
        level = "H0+H1 (H2 relaxed: no H0 setting meets the P1+D targets)"
    else:
        level = "H0 only (H2 and H1 relaxed)"
    log.append(f"Constraint level used: {level}; candidates: {len(cand)}")
    cand = cand.sort_values(
        ["obj", "P1D_score", "M1_flag", "loc_F1", "J_min", "rho_min", "m", "n_min", "thr_num"],
        ascending=[False, False, False, False, True, True, False, False, False],
    )
    return cand.iloc[0], W, log


def run_grid(n_workers):
    """dev-grid phase: round 1 on development replicates; round 2 (doublet variant and assortativity added)
    if no setting meets H0 or the round-1 optimum misses the 0.80 detection target. Writes the grid tables,
    gate1_locked.yaml and dev_selection.md into the output folder."""
    raw1_path = CACHE / "dev_raw_round1.parquet"
    raw1 = pd.read_parquet(raw1_path) if raw1_path.exists() else evaluate_phase("dev", 1, n_workers)
    raw1.to_parquet(raw1_path)
    lvl = aggregate(raw1, GRID["J_min"], GRID["rho_min"])
    M1 = setting_metrics(lvl)
    best1, W1, log1 = select(M1)
    W1.to_csv(STEP / "dev_grid_round1.csv", index=False)
    log = ["## Round 1"] + log1
    chosen, round_used, W2 = best1, 1, None
    r1_fails_detection = best1 is not None and float(best1["obj"]) < 0.8
    if r1_fails_detection:
        log.append(f"Round-1 optimum under H0 has mean P1 detection {float(best1['obj']):.2f} (< 0.80 [P] target): round-1 Gate 1 fails the detection "
                   "target on development replicates -> round 2 (alternative support statistics; a deviation from the selection rule, "
                   "which named only an H0 failure as the trigger).")
    if best1 is None or r1_fails_detection:
        raw2_path = CACHE / "dev_raw_round2.parquet"
        raw2 = pd.read_parquet(raw2_path) if raw2_path.exists() else evaluate_phase("dev", 2, n_workers)
        raw2.to_parquet(raw2_path)
        lvl2 = aggregate(raw2, GRID["J_min"], GRID["rho_min"])
        M2 = setting_metrics(lvl2)
        best2, W2, log2 = select(M2)
        W2.to_csv(STEP / "dev_grid_round2.csv", index=False)
        log += ["", "## Round 2 (assortativity and the 'depth' doublet variant added)"] + log2
        chosen, round_used = best2, 2
    # best round-1 setting under the smallest attainable FI (transparency)
    W1 = W1.copy()
    fi_cols = [c for c in W1.columns if c.startswith("FI_") and "__" in c]
    W1["max_FI"] = W1[fi_cols].max(axis=1)
    min_fi = W1["max_FI"].min()
    r1b = W1[W1["max_FI"] <= min_fi + 1e-12].sort_values(["obj", "P1D_score", "M1_flag", "loc_F1", "J_min", "rho_min", "m", "n_min", "thr_num"], ascending=[False, False, False, False, True, True, False, False, False]).iloc[0]
    log += ["", f"Best round-1 setting at the smallest attainable max FI ({min_fi:.3f}): " + json.dumps({k: _py(r1b[k]) for k in SET_KEYS + ['J_min', 'rho_min']})]
    r1d = W1.sort_values(["obj", "max_FI", "J_min", "rho_min"], ascending=[False, True, True, True]).iloc[0]
    log += [f"Round-1 maximum-detection setting ignoring H0 (obj {float(r1d['obj']):.3f}, max FI {float(r1d['max_FI']):.3f}): " + json.dumps({k: _py(r1d[k]) for k in SET_KEYS + ['J_min', 'rho_min']})]
    if chosen is None:
        log.append("Round 2 also has no setting meeting H0: Gate 1 fails [V] in simulation. Locking the least-bad round-2 setting (smallest max FI, then objective), labelled as such.")
        W2 = W2.copy()
        fi_cols = [c for c in W2.columns if c.startswith("FI_") and "__" in c]
        W2["max_FI"] = W2[fi_cols].max(axis=1)
        chosen = W2[W2["max_FI"] <= W2["max_FI"].min() + 1e-12].sort_values(["obj", "P1D_score", "M1_flag", "loc_F1", "J_min", "rho_min", "m", "n_min", "thr_num"], ascending=[False, False, False, False, True, True, False, False, False]).iloc[0]
        status = "least-bad (fails H0 on development replicates)"
    else:
        status = "meets H0 on development replicates"
    locked = {
        "gate1": {
            "k": K, "m": int(chosen["m"]), "J_min": float(chosen["J_min"]), "rho_min": float(chosen["rho_min"]), "n_min": int(chosen["n_min"]),
            "pann_max": None if chosen["pann_thr"] == "none" else float(chosen["pann_thr"]),
            "assort_alpha": None if chosen["assort"] == "none" else float(chosen["assort"]),
            "third_frac": 0.2, "n_perm": N_PERM, "perm_quantile": 0.99,
        },
        "doublet_filter": {
            "variant": "none" if chosen["pann_thr"] == "none" else ("downsampled" if chosen["variant"] == "spec" else "depth-preserving (Scrublet default; deviation)"),
            "downsample": bool(chosen["variant"] != "depth"),
            "ratio": 0.25, "k": K, "max_sim_doublets": 20000,
        },
        "round": round_used,
        "status": status,
        "locked_on": time.strftime("%Y-%m-%d %H:%M"),
        "selected_from": "development replicates only (seeds 100000 + 1000*config + r, r < 20)",
        "round1_best_for_transparency": {k: _py(r1b[k]) for k in SET_KEYS + ["J_min", "rho_min"]},
        "round1_max_detection_for_transparency": {k: _py(r1d[k]) for k in SET_KEYS + ["J_min", "rho_min"]},
        "dev_metrics": {k: _py(chosen[k]) for k in chosen.index if "__" in k and not k.startswith(("FIk_", "FIn_"))},
    }
    with open(STEP / "gate1_locked.yaml", "w") as fh:
        yaml.safe_dump(locked, fh, sort_keys=False)
    (STEP / "dev_selection.md").write_text("# Development grid: selection log\n\n" + "\n".join(log) + "\n")
    print("\n".join(log))
    print(yaml.safe_dump(locked["gate1"]))


def _py(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


# --------------------------------------------------------------- fresh eval
def locked_settings():
    """Read config/gate1_locked.yaml. Returns (yaml dict, locked grid setting, (J_min, rho_min), extra settings
    recorded for transparency)."""
    L = yaml.safe_load(open(LOCKED))
    g = L["gate1"]
    var = "none" if g["pann_max"] is None else ("spec" if L["doublet_filter"]["downsample"] else "depth")
    locked = dict(m=g["m"], n_min=g["n_min"], pann_thr=g["pann_max"], variant=var, assort=g["assort_alpha"])
    def conv(r1):
        return (dict(m=int(r1["m"]), n_min=int(r1["n_min"]), pann_thr=None if r1["pann_thr"] == "none" else float(r1["pann_thr"]),
                     variant="none" if r1["pann_thr"] == "none" else r1["variant"], assort=None if r1["assort"] == "none" else float(r1["assort"])),
                (float(r1["J_min"]), float(r1["rho_min"])))
    extra = [("round1_min_FI", *conv(L["round1_best_for_transparency"]))]
    if "round1_max_detection_for_transparency" in L:
        extra.append(("round1_max_detection", *conv(L["round1_max_detection_for_transparency"])))
    return L, locked, (g["J_min"], g["rho_min"]), extra


def run_fresh_eval(n_workers):
    """fresh-eval phase: evaluate the locked and the transparency settings on fresh replicates; writes
    fresh_replicates.csv and fresh_summary.csv."""
    L, locked, (Jm, rm), extra = locked_settings()
    tagged = [("locked", locked, (Jm, rm))] + [e for e in extra if e[1] != locked]
    sets = []
    for _, s_, _ in tagged:
        if s_ not in sets:
            sets.append(s_)
    raw = evaluate_phase("fresh", 0, n_workers, settings_override=sets)
    raw.to_parquet(CACHE / "fresh_raw.parquet")
    rows = []
    for tag, s, (J_min, rho_min) in tagged:
        sel = np.ones(len(raw), dtype=bool)
        for k_ in SET_KEYS:
            v = s[k_]
            sel &= raw[k_].isna().to_numpy() if v is None else (raw[k_] == v).to_numpy()
        lvl = aggregate(raw[sel], [J_min], [rho_min])
        lvl["setting"] = tag
        rows.append(lvl)
    lvl = pd.concat(rows, ignore_index=True)
    lvl.to_csv(STEP / "fresh_replicates.csv", index=False)
    summ = summarize_fresh(lvl)
    summ.to_csv(STEP / "fresh_summary.csv", index=False)
    print(summ.to_string())


def summarize_fresh(lvl):
    """Fresh-replicate summary per setting and representation: false-interface rates, detection, M1 flagging,
    hub recall (bootstrap CI) and P1+D filter performance (bootstrap CI), each with its criterion."""
    out = []
    for (tag, rep), g in lvl.groupby(["setting", "rep"]):
        byc = {c: gg for c, gg in g.groupby("config")}
        def rate(c, col, crit, label, kind):
            gg = byc[c]
            k_, n = int(gg[col].sum()), len(gg)
            lo, hi = wilson(k_, n)
            out.append(dict(setting=tag, rep=rep, metric=label, config=c, value=k_ / n, k=k_, n=n, ci_lo=lo, ci_hi=hi, criterion=crit, kind=kind))
        for c in NULL_CFGS:
            rate(c, "passed_any", "<= 0.05", "false_interface", "[V]")
        for c in ["P1_nT10", "P1_nT30", "P1_nT100"]:
            rate(c, "det", ">= 0.80" if c != "P1_nT10" else "(reported)", "detection", "[P]" if c != "P1_nT10" else "info")
        rate("M1", "flag", ">= 0.90", "M1_flagged", "[P]")
        gg = byc["M1"]
        k_ = int((~gg["passed_any"] | gg["flag"]).sum())
        lo, hi = wilson(k_, len(gg))
        out.append(dict(setting=tag, rep=rep, metric="M1_no_unflagged_direct", config="M1", value=k_ / len(gg), k=k_, n=len(gg), ci_lo=lo, ci_hi=hi, criterion="(reported)", kind="info"))
        rate("N3", "passed_any", "(expected pass; Gate 2 rejects)", "N3_pass", "info")
        gg = byc["H1"]
        v = gg["hub_min"].to_numpy()
        bs = np.random.default_rng(0).choice(v, size=(2000, v.size)).mean(axis=1)
        out.append(dict(setting=tag, rep=rep, metric="hub_recall_mean_min_over_pairs", config="H1", value=v.mean(), k=np.nan, n=v.size, ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975), criterion=">= 0.80", kind="[P]"))
        out.append(dict(setting=tag, rep=rep, metric="hub_recall_frac_reps_ge_0.80", config="H1", value=(v >= 0.8).mean(), k=int((v >= 0.8).sum()), n=v.size, ci_lo=wilson(int((v >= 0.8).sum()), v.size)[0], ci_hi=wilson(int((v >= 0.8).sum()), v.size)[1], criterion="(reported)", kind="info"))
        gg = byc["P1D_nT30"]
        for lab, num, den, inv in [("P1D_transition_kept", "int_Cf", "int_C", False), ("P1D_doublets_removed", "dbl_Cf", "dbl_C", True)]:
            vals = gg[num].to_numpy(), gg[den].to_numpy()
            rng = np.random.default_rng(1)
            bsv = []
            for _ in range(2000):
                ii = rng.integers(0, len(gg), len(gg))
                d_ = vals[1][ii].sum()
                x = vals[0][ii].sum() / d_ if d_ > 0 else np.nan
                bsv.append(1 - x if inv else x)
            x = vals[0].sum() / max(vals[1].sum(), 1)
            out.append(dict(setting=tag, rep=rep, metric=lab, config="P1D_nT30", value=1 - x if inv else x, k=np.nan, n=len(gg), ci_lo=np.nanquantile(bsv, 0.025), ci_hi=np.nanquantile(bsv, 0.975), criterion=">= 0.90" if not inv else ">= 0.80", kind="[P]"))
        rate("P1D_nT30", "det", "(reported)", "P1D_detection", "info")
        for c in ["P1_nT30", "P1_nT100"]:
            gg = byc[c]
            out.append(dict(setting=tag, rep=rep, metric="precision_transition", config=c, value=gg.loc[gg["det"], "prec"].mean() if gg["det"].any() else np.nan, k=np.nan, n=len(gg), ci_lo=np.nan, ci_hi=np.nan, criterion="(reported)", kind="info"))
            out.append(dict(setting=tag, rep=rep, metric="recall_transition", config=c, value=gg["rec"].mean(), k=np.nan, n=len(gg), ci_lo=np.nan, ci_hi=np.nan, criterion="(reported)", kind="info"))
    return pd.DataFrame(out)


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["dev-precompute", "dev-grid", "fresh-precompute", "fresh-eval", "real", "boundaries27"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--subset", choices=["all", "pca"], default="all")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    STEP.mkdir(parents=True, exist_ok=True)
    if a.phase == "dev-precompute":
        run_precompute("dev", a.workers)
    elif a.phase == "fresh-precompute":
        run_precompute("fresh", a.workers, a.subset)
    elif a.phase == "dev-grid":
        run_grid(a.workers)
    elif a.phase == "fresh-eval":
        run_fresh_eval(a.workers)
    else:
        import run_real  # noqa: E402  (real-data phases live in run_real.py)

        run_real.main(a.phase)
