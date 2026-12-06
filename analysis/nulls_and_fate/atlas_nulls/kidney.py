#!/usr/bin/env python
"""Kidney: held-out replication across animals within each time point, and the boundary-level test (Fig. 10;
boundary-level p-values in Fig. 11 and result table R3 via assemble.py; gene lists in result table R2; Methods,
"Count splitting and held-out designs" and "Boundary-level test and specificity nulls").

Discovery unit: the animals of replicates 2 and 3; replication unit: replicate 1 (obs 'Replicates'). Seven pairs
(PAIRS); pseudo-boundaries are drawn in the populations POPS.

Designs (--design): 'strict' (the reported design) selects discovery cells in a BMI-scVI trained on the
discovery animals only (phase disc_rep); 'frozen' (the flag's default; exploratory, not reported) uses the
trained X_bmi_joint of the original analysis, which was trained on all animals. assemble.py and
kidney_tables.py read the strict outputs, so every phase must be run with --design strict.

Phases that do not depend on the program test (outputs in kidney/ or kidney/strict/):
  disc_rep     strict design only: BMI-scVI on the discovery animals (original kidney recipe); replication cells
               projected with its encoder (used only for the null hyperplanes)
  disc_gate1   interface test in the discovery unit; S/G2M covariates of the discovery cells
  nulldraws    discovery side of 999 depth-matched held-out pseudo-boundaries per pair
  conf_cov     S/G2M covariates of the replication cells
Program-test phases (outputs in <design folder>/gate2_<offset>/; offset from config/offset_choice.yaml or GW_OFFSET):
  disc_gate2   glmGamPoi in the discovery unit -> discovery genes (frozen_<pair>.csv), expression bins
  retrain      gene-excluded BMI-scVI on the discovery cells (genes of U = union of the discovery-gene lists
               removed); replication cells projected with its encoder
  conf_gate1   interface test in the replication unit on the gene-excluded latent (X_bmi_joint for comparison)
  conf_gate2   glmGamPoi in the replication unit; replication rate and expression-matched null
  nulls        boundary-level T for the real boundary and the pseudo-boundaries [--pairs]: score test in the
               discovery unit -> bell/valley calls -> score test of those genes in the replication unit ->
               T = number that replicate (BH over the list, q < 0.1); gateway sets capped at C_CAP cells

Outputs: work_dir/nulls/atlases/kidney/ (W13: covariates, fits, offsets, null draws, T and null T) and
work_dir/heldout/atlases/kidney/ (W14: interface-test tables, gene tests, discovery genes, replication).
Inputs: kidney embeddings.h5ad (counts, labels, 'sample', 'Replicates') and the original model under
original_root (config/datasets.json).

Run (reported design), in this order, then kidney_tables.py and assemble.py:
  python kidney.py disc_rep disc_gate1 nulldraws conf_cov --design strict
  python kidney.py disc_gate2 retrain conf_gate1 conf_gate2 nulls --design strict [--workers 2]
BMI-scVI training needs a CUDA GPU.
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

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

PHASES = ["disc_rep", "disc_gate1", "nulldraws", "conf_cov", "disc_gate2", "retrain", "conf_gate1", "conf_gate2", "nulls"]
ap = argparse.ArgumentParser()
ap.add_argument("phases", nargs="+", choices=PHASES)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--pairs", type=int, nargs="*", default=None)
ap.add_argument("--n-null", type=int, default=999)
ap.add_argument("--design", choices=["frozen", "strict"], default="frozen")
args = ap.parse_args()
C.limit(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data, de, score  # noqa: E402

DS = "kidney"
CFG = C.datasets_cfg()[DS]
PATH = str(P.original(CFG["embedding"]))
LK = CFG["label_key"]
PAIRS = [("PTS3", "NewPT1"), ("PTS2", "PTS1"), ("PTS2", "NewPT1"), ("PTS1", "NewPT1"), ("PTS2", "NewPT2"), ("PC1", "PC2"), ("DCT", "DCT-CNT")]
# Null populations (cell types away from the tested boundaries); eligible for a pair if they hold at least
# 3x the tested gateway size in each unit.
POPS = ["MTAL", "EC1", "CTAL2", "DTL-ATL", "CNT"]
# Cap on the gateway cells used for the boundary-level T (random subset, seed 42); the pseudo-boundaries have
# the same size.
C_CAP = 500
W13 = C.OUT13 / "kidney"
W14 = C.OUT14 / "kidney"
OFFSET = C.offset_method()
DESIGN = args.design
# 'frozen': discovery selection in the trained X_bmi_joint of the original analysis (exploratory; trained on all
#           animals)
# 'strict': discovery selection in a BMI-scVI trained on the discovery animals only (the design reported)
W13D = W13 if DESIGN == "frozen" else W13 / "strict"
W14D = W14 if DESIGN == "frozen" else W14 / "strict"
G13 = W13D / f"gate2_{OFFSET}"
G14 = W14D / f"gate2_{OFFSET}"
for d in (W13, W14, W13D, W14D):
    d.mkdir(parents=True, exist_ok=True)


def shared_Z():
    """Representation for discovery selection and the held-out nulls (all cells, n x 10)."""
    if DESIGN == "frozen":
        return data.read_obsm(PATH, "X_bmi_joint").astype(np.float32)
    L = np.load(W13D / "disc_rep.npz", allow_pickle=True)
    Z = np.zeros((L["n_cells"].item(), L["Z_disc"].shape[1]), dtype=np.float32)
    Z[L["disc_idx"]] = L["Z_disc"]
    Z[L["conf_idx"]] = L["Z_conf_proj"]
    return Z


def gdirs():
    G13.mkdir(exist_ok=True)
    G14.mkdir(exist_ok=True)


def tag(a, b):
    return f"{a}__{b}".replace(" ", "_").replace("/", "-")


def meta():
    """Per-cell labels, sample, replicate, replication-unit mask (replicate 1) and gene names."""
    labels = data.read_obs_column(PATH, LK).astype(str)
    sample = data.read_obs_column(PATH, "sample").astype(str)
    rep = data.read_obs_column(PATH, "Replicates").astype(str)
    conf = np.char.startswith(rep.astype(str), "1")
    var = data.read_var_names(PATH).astype(str)
    return labels, sample, rep, conf, var


def gate1_on(Z, labels, pairs):
    """Locked interface test (k = 30) of every pair on ``Z``; returns {(a, b): Gate1Result}."""
    P = C.locked_params()
    idx, _ = score.knn_graph(Z, k=30, n_jobs=C.THREADS)
    out = {}
    for a, b in pairs:
        pre = score.Gate1Precomputed(idx, labels, a, b, Z=Z, n_perm=P.n_perm, seed=0, perm_quantile=P.perm_quantile)
        out[(a, b)] = pre.evaluate(P, with_compositions=True)
    return out


def unit_covariates(unit_idx, sample_u, var, name):
    """Program-test covariates (log L, S, G2M, batch = sample) of one unit's cells; cached as
    W13/<name>_covariates.csv.gz, shared by both designs."""
    f = W13 / f"{name}_covariates.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    X = data.read_counts_rows(PATH, unit_idx)
    S, G2M, cc = C.cell_cycle_scores(X, var, seed=0)
    cov = de.covariates_frame(X, S=S, G2M=G2M, batch=sample_u)
    cov.to_csv(f, index=False)
    json.dump({"cell_cycle": cc, "n_cells": int(unit_idx.size)}, open(W13 / f"{name}_meta.json", "w"), indent=2)
    return cov


def gate2_unit(unit_idx, labels_u, gw_local: dict, var, cov):
    """Program test (glmGamPoi de + fit, configured offset) of every pair with gateway cells in one unit.

    ``gw_local``: {(a, b): gateway indices local to the unit}. Flanks are A / B cells outside the gateway set
    (<= 5,000 each, seed 42). Returns (unit counts, {(a, b): (called, fit, offset)}, {(a, b): job})."""
    X = data.read_counts_rows(PATH, unit_idx)
    jobs, keys = [], []
    for (a, b), gw in gw_local.items():
        if gw.size == 0:
            continue
        g = de.make_groups(X.shape[0], gw, labels_u, a, b, max_flank=5000, seed=42)
        cells = np.flatnonzero(g != "")
        jobs.append({"cells": cells, "group": g[cells]})
        keys.append((a, b))
    t0 = time.time()
    res = C.gate2_defit(X, var, cov, jobs, method=OFFSET, workers=args.workers)
    C.log(f"glmGamPoi {len(jobs)} jobs, offset {OFFSET} ({time.time()-t0:.0f}s)")
    return X, dict(zip(keys, res)), dict(zip(keys, jobs))


# =============================================================== Independent of the program test
def phase_disc_gate1():
    """Interface test in the discovery unit (representation of the design); saves the gateway cells
    (global indices) and discovery_gate1.csv, and the discovery covariates."""
    labels, sample, rep, conf, var = meta()
    Z = shared_Z()
    disc_idx = np.flatnonzero(~conf)
    g1 = gate1_on(Z[disc_idx], labels[disc_idx], PAIRS)
    rows, comps = [], []
    for (a, b), r in g1.items():
        rows.append({"pair": f"{a}|{b}", **r.summary(), "third_state_flag_full_data": (DS, f"{a}|{b}") in C.FLAGGED})
        ct = r.components_table()
        if len(ct):
            comps.append(ct)
        np.save(W13D / f"disc_gateway_{tag(a, b)}.npy", disc_idx[r.gateway_cells])
        C.log(f"  disc {a}|{b}: pass={r.passed} J={r.coherence['J']:.3f} C={r.n_contact} G={r.n_gateway} flag={r.flagged}")
    pd.DataFrame(rows).to_csv(W14D / "discovery_gate1.csv", index=False)
    if comps:
        pd.concat(comps).to_csv(W14D / "discovery_gate1_components.csv", index=False)
    unit_covariates(disc_idx, sample[disc_idx], var, "disc")


def phase_disc_rep():
    """Strict design: BMI-scVI on discovery animals only (all genes; recipe of the original kidney model);
    replication cells projected with its encoder (used only for the null hyperplanes)."""
    import torch

    assert DESIGN == "strict", "disc_rep is the strict design's discovery representation"
    labels, sample, rep, conf, var = meta()
    disc_idx = np.flatnonzero(~conf)
    conf_idx = np.flatnonzero(conf)
    Xd = data.read_counts_rows(PATH, disc_idx)
    prof = dict(n_latent=10, n_hidden=256, n_layers=4, lambda_bmi=100.0, batch_size=4096, lr=1e-3, epochs=400, patience=30)
    tr = C.train_bmi_scvi(Xd, var, n_hvg=4000, tau_absolute=1.0, prof=prof, seed=42, batch=sample[disc_idx], exclude_genes=())
    model = tr.pop("model")
    hvg = tr["hvg"]
    pos = {g: j for j, g in enumerate(var)}
    hcols = np.array([pos[g] for g in hvg])
    mod = model.module
    dev = next(mod.parameters()).device

    def enc(Xs, bidx=0):
        out = []
        with torch.no_grad():
            for s in range(0, Xs.shape[0], 8192):
                xb = torch.tensor(Xs[s:s + 8192].toarray(), dtype=torch.float32, device=dev)
                o = mod.inference(xb, batch_index=torch.full((xb.shape[0], 1), bidx, device=dev))
                out.append(o["qz"].loc.cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    Xc = data.read_counts_rows(PATH, conf_idx, genes=hcols).tocsr().astype(np.float32)
    Zc = enc(Xc)
    # the replication animals are not batches of the model: check that the latent does not depend on the
    # batch index used for encoding (index 3 against 0)
    chk = float(np.abs(enc(Xc[:500], 3) - Zc[:500]).max())
    np.savez_compressed(W13D / "disc_rep.npz", disc_idx=disc_idx, conf_idx=conf_idx, Z_disc=tr["Z"], Z_conf_proj=Zc, hvg=hvg,
                        n_cells=np.array(labels.size))
    info = {k: v for k, v in tr.items() if k not in ("Z", "hvg")}
    info.update({"n_hvg": int(hvg.size), "batch_invariance_max_diff": chk, "trained_on": "discovery animals only (replicates 2, 3)"})
    json.dump(info, open(W13D / "disc_rep_info.json", "w"), indent=2, default=str)
    C.log(f"discovery-only BMI-scVI: {tr['epochs']} epochs ({tr['fit_seconds']:.0f}s); batch-invariance {chk:.2e}")


def phase_conf_cov():
    """S/G2M covariates of the replication cells."""
    labels, sample, rep, conf, var = meta()
    conf_idx = np.flatnonzero(conf)
    unit_covariates(conf_idx, sample[conf_idx], var, "conf")


def phase_nulldraws():
    """Discovery side of the held-out pseudo-boundaries of every pair (``--n-null`` draws, seed 9000 + pair).

    Size = the tested discovery gateway set (capped at C_CAP), depth matched (+-20%) to its median library size.
    If fewer than ``--n-null`` draws pass the depth match, a second set without depth matching is drawn and
    used only as a sensitivity analysis (not for the family)."""
    labels, sample, rep, conf, var = meta()
    lib = data.library_sizes_from_h5(PATH)
    Zf = shared_Z()
    disc_idx = np.flatnonzero(~conf)
    conf_idx = np.flatnonzero(conf)
    info_all = {}
    for i, (a, b) in enumerate(PAIRS):
        t = tag(a, b)
        gw = np.load(W13D / f"disc_gateway_{t}.npy")
        if gw.size == 0:
            continue
        sub = np.sort(np.random.default_rng(42).choice(gw, C_CAP, replace=False)) if gw.size > C_CAP else gw
        n_d = int(sub.size)
        med = float(np.median(lib[sub]))
        # eligibility: >= 3 x n_tested in each unit (replication-unit n_tested <= C_CAP; checked again at the nulls phase)
        elig = [p for p in POPS if (labels[disc_idx] == p).sum() >= 3 * n_d and (labels[conf_idx] == p).sum() >= 3 * C_CAP]
        draws, info = C.held_out_disc_draws(Zf, {p: disc_idx[labels[disc_idx] == p] for p in elig}, n_d, args.n_null, lib, med, seed=9000 + i)
        info.update({"eligible": elig, "n_d_tested": n_d, "n_d_gateway": int(gw.size), "median_lib_disc_tested": med})
        info_all[f"{a}|{b}"] = info
        pickle.dump({"disc_tested": sub, "draws": draws}, open(W13D / f"nulldraws_{t}.pkl", "wb"))
        if info["n_accepted"] < args.n_null:  # labelled sensitivity without the depth constraint
            dr2, inf2 = C.held_out_disc_draws(Zf, {p: disc_idx[labels[disc_idx] == p] for p in elig}, n_d, args.n_null, lib, med, seed=9500 + i, tol=np.inf)
            pickle.dump({"disc_tested": sub, "draws": dr2}, open(W13D / f"nulldraws_nodepth_{t}.pkl", "wb"))
            info["nodepth_sensitivity_accepted"] = inf2["n_accepted"]
        C.log(f"[{a}|{b}] n_d={n_d} med_lib={med:.0f} eligible {elig}: accepted {info['n_accepted']}/{info['n_tries']} {info['per_pop']}")
    json.dump(info_all, open(W13D / "nulldraw_info.json", "w"), indent=2)


# =============================================================== Program-test phases
def phase_disc_gate2():
    """Program test in the discovery unit: gene tables, fits and offsets, the discovery genes (bell and
    valley calls; frozen_<pair>.csv) and the expression bins for the matched null."""
    gdirs()
    labels, sample, rep, conf, var = meta()
    disc_idx = np.flatnonzero(~conf)
    pos = -np.ones(labels.size, dtype=np.int64)
    pos[disc_idx] = np.arange(disc_idx.size)
    gw_local = {(a, b): pos[np.load(W13D / f"disc_gateway_{tag(a, b)}.npy")] for a, b in PAIRS}
    cov = unit_covariates(disc_idx, sample[disc_idx], var, "disc")
    X, res, jobs = gate2_unit(disc_idx, labels[disc_idx], gw_local, var, cov)
    summ = []
    for (a, b), (called, fit, off) in res.items():
        t = tag(a, b)
        called.to_csv(G14 / f"disc_genetest_{t}.csv.gz", index=False)
        fit.to_csv(G13 / f"disc_fit_{t}.csv.gz", index=False)
        np.save(G13 / f"disc_offset_{t}.npy", off)
        fz = pd.concat([called.loc[called["bell"], ["gene", "lfc_A", "lfc_B", "q_bell"]].assign(direction="bell").rename(columns={"q_bell": "q"}),
                        called.loc[called["valley"], ["gene", "lfc_A", "lfc_B", "q_valley"]].assign(direction="valley").rename(columns={"q_valley": "q"})])
        fz.to_csv(G14 / f"frozen_{t}.csv", index=False)
        C.expression_bins(X[jobs[(a, b)]["cells"]], var, called["gene"].to_numpy()).to_csv(G13 / f"disc_bins_{t}.csv.gz", index=False)
        summ.append({"pair": f"{a}|{b}", "offset": OFFSET, "n_gateway": int(gw_local[(a, b)].size), "n_tested": int(len(called)),
                     "n_bell": int(called["bell"].sum()), "n_valley": int(called["valley"].sum()), "covariates": called.attrs.get("covariates_used"),
                     "fit_seconds": called.attrs.get("fit_seconds")})
        C.log(f"  {a}|{b}: bell={summ[-1]['n_bell']} valley={summ[-1]['n_valley']} tested={summ[-1]['n_tested']}")
    pd.DataFrame(summ).to_csv(G14 / "discovery_genetest_summary.csv", index=False)


def phase_retrain():
    """Gene-excluded representation: BMI-scVI on the discovery cells without the genes of U (union of the
    discovery-gene lists of all pairs); the replication cells are projected with its encoder."""
    import torch

    gdirs()
    labels, sample, rep, conf, var = meta()
    disc_idx = np.flatnonzero(~conf)
    conf_idx = np.flatnonzero(conf)
    U = set()
    for a, b in PAIRS:
        f = G14 / f"frozen_{tag(a, b)}.csv"
        if f.exists():
            U |= set(pd.read_csv(f)["gene"].astype(str))
    Xd = data.read_counts_rows(PATH, disc_idx)
    prof = dict(n_latent=10, n_hidden=256, n_layers=4, lambda_bmi=100.0, batch_size=4096, lr=1e-3, epochs=400, patience=30)
    C.log(f"retrain: U = {len(U)} genes excluded; discovery {Xd.shape}")
    tr = C.train_bmi_scvi(Xd, var, n_hvg=4000, tau_absolute=1.0, prof=prof, seed=42, batch=sample[disc_idx], exclude_genes=U)
    model = tr.pop("model")
    hvg = tr["hvg"]
    assert not (set(hvg) & U)
    pos = {g: j for j, g in enumerate(var)}
    hcols = np.array([pos[g] for g in hvg])
    mod = model.module
    dev = next(mod.parameters()).device

    def enc(Xs, bidx=0):
        out = []
        with torch.no_grad():
            for s in range(0, Xs.shape[0], 8192):
                xb = torch.tensor(Xs[s:s + 8192].toarray(), dtype=torch.float32, device=dev)
                o = mod.inference(xb, batch_index=torch.full((xb.shape[0], 1), bidx, device=dev))
                out.append(o["qz"].loc.cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    Xc = data.read_counts_rows(PATH, conf_idx, genes=hcols).tocsr().astype(np.float32)
    Zc = enc(Xc)
    # batch-index check as in phase_disc_rep; re_d: re-encoding the discovery cells reproduces the training latent
    chk = float(np.abs(enc(Xc[:500], 3) - Zc[:500]).max())
    re_d = float(np.abs(enc(Xd[:2000][:, hcols].tocsr().astype(np.float32)) - tr["Z"][:2000]).max())
    C.log(f"trained {tr['epochs']} epochs ({tr['fit_seconds']:.0f}s); batch-invariance {chk:.2e}; re-encode discovery {re_d:.2e}")
    np.savez_compressed(G13 / "retrain_latent.npz", disc_idx=disc_idx, conf_idx=conf_idx, Z_disc=tr["Z"], Z_conf=Zc, hvg=hvg, U=np.array(sorted(U)))
    from _lib.core import embed

    enc0 = embed.BmiCheckpointEncoder(str(Path(PATH).parent.parent / "models/bmi_scvi/model.pt"))
    info = {k: v for k, v in tr.items() if k not in ("Z", "hvg")}
    info.update({"n_U": len(U), "n_hvg": int(hvg.size), "batch_invariance_max_diff": chk, "reencode_disc_max_diff": re_d,
                 "hvg_overlap_with_original_model": int(len(set(hvg) & set(enc0.var_names))), "original_hvg_in_U": int(len(set(enc0.var_names) & U))})
    json.dump(info, open(G13 / "retrain_info.json", "w"), indent=2, default=str)


def phase_conf_gate1():
    """Interface test in the replication unit on the gene-excluded latent; the same test on X_bmi_joint of
    the replication cells is reported next to it (pass, size, Jaccard index of the gateway sets)."""
    gdirs()
    labels, sample, rep, conf, var = meta()
    L = np.load(G13 / "retrain_latent.npz", allow_pickle=True)
    conf_idx = L["conf_idx"]
    g1 = gate1_on(L["Z_conf"], labels[conf_idx], PAIRS)
    g1f = gate1_on(data.read_obsm(PATH, "X_bmi_joint").astype(np.float32)[conf_idx], labels[conf_idx], PAIRS)
    rows, comps = [], []
    for (a, b), r in g1.items():
        rf = g1f[(a, b)]
        inter = np.intersect1d(r.gateway_cells, rf.gateway_cells).size
        uni = np.union1d(r.gateway_cells, rf.gateway_cells).size
        rows.append({"pair": f"{a}|{b}", **r.summary(), "frozen_rep_passed": rf.passed, "frozen_rep_n_gateway": rf.n_gateway,
                     "jaccard_retrained_vs_frozen": inter / uni if uni else np.nan, "third_state_flag_full_data": (DS, f"{a}|{b}") in C.FLAGGED})
        ct = r.components_table()
        if len(ct):
            comps.append(ct)
        np.save(G13 / f"conf_gateway_{tag(a, b)}.npy", conf_idx[r.gateway_cells])
        C.log(f"  conf {a}|{b}: pass={r.passed} J={r.coherence['J']:.3f} C={r.n_contact} G={r.n_gateway} flag={r.flagged} "
              f"| frozen-rep G={rf.n_gateway} Jaccard={rows[-1]['jaccard_retrained_vs_frozen']:.3f}")
    pd.DataFrame(rows).to_csv(G14 / "confirmation_gate1.csv", index=False)
    if comps:
        pd.concat(comps).to_csv(G14 / "confirmation_gate1_components.csv", index=False)


def phase_conf_gate2():
    """One glmGamPoi job per pair (largest first, ``--workers`` at a time); each pair's outputs are written
    as soon as its fit returns, so its nulls can start."""
    from concurrent.futures import ThreadPoolExecutor

    gdirs()
    labels, sample, rep, conf, var = meta()
    conf_idx = np.flatnonzero(conf)
    pos = -np.ones(labels.size, dtype=np.int64)
    pos[conf_idx] = np.arange(conf_idx.size)
    cov = unit_covariates(conf_idx, sample[conf_idx], var, "conf")
    X = data.read_counts_rows(PATH, conf_idx)
    labels_u = labels[conf_idx]
    todo = []
    for i, (a, b) in enumerate(PAIRS):
        if np.load(W13D / f"disc_gateway_{tag(a, b)}.npy").size == 0:
            continue  # discovery interface test failed: no discovery genes, no T
        gw = pos[np.load(G13 / f"conf_gateway_{tag(a, b)}.npy")]
        if gw.size == 0:
            continue
        g = de.make_groups(X.shape[0], gw, labels_u, a, b, max_flank=5000, seed=42)
        cells = np.flatnonzero(g != "")
        todo.append((cells.size, i, a, b, {"cells": cells, "group": g[cells]}))
    todo.sort(key=lambda x: -x[0])

    def one(item):
        n, i, a, b, job = item
        t = tag(a, b)
        t0 = time.time()
        (called, fit, off), = C.gate2_defit(X, var, cov, [job], method=OFFSET, workers=1)
        called.to_csv(G14 / f"conf_genetest_{t}.csv.gz", index=False)
        np.save(G13 / f"conf_offset_{t}.npy", off)
        fit.to_csv(G13 / f"conf_fit_{t}.tmp.csv.gz", index=False)
        os.replace(G13 / f"conf_fit_{t}.tmp.csv.gz", G13 / f"conf_fit_{t}.csv.gz")  # atomic: signals the nulls scheduler
        fz = pd.read_csv(G14 / f"frozen_{t}.csv")
        if not len(fz):  # fit kept for the score-based T pipeline; no glmGamPoi list to replicate
            rows = [{"pair": f"{a}|{b}", "family": "all", "K": 0, "note": "no glmGamPoi bell/valley calls in discovery"}]
            pd.DataFrame(rows).to_csv(G14 / f"replication_rows_{t}.csv", index=False)
            return rows
        rows = C.replication_rows(f"{a}|{b}", fz, called, pd.read_csv(G13 / f"disc_bins_{t}.csv.gz"), seed=11000 + i, out_prefix=G14 / f"replication_{t}")
        pd.DataFrame(rows).to_csv(G14 / f"replication_rows_{t}.csv", index=False)
        C.log(f"conf {a}|{b}: {n} cells, glmGamPoi {time.time()-t0:.0f}s; bell={int(called['bell'].sum())} (confirmation calls, descriptive)")
        return rows

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        allrows = [r for rows in ex.map(one, todo) for r in rows]
    for i, (a, b) in enumerate(PAIRS):
        if not any(r["pair"] == f"{a}|{b}" for r in allrows):
            allrows.append({"pair": f"{a}|{b}", "family": "all", "K": 0, "note": "no frozen list (discovery Gate 1 failed) or no confirmation gateway"})
    R = pd.DataFrame(allrows)
    R["third_state_flag"] = [(DS, p) in C.FLAGGED for p in R["pair"]]
    R["offset"] = OFFSET
    R.to_csv(G14 / "replication_kidney.csv", index=False)
    print(R.to_string())


def phase_nulls():
    """Boundary-level T of the real boundary and of every pseudo-boundary (score tests with overdispersion and
    covariate effects fixed from each unit's glmGamPoi fit of the real boundary). Writes Tobs_<pair>.json and
    nullT_<pair>.csv (and nullT_nodepth_<pair>.csv for the sensitivity draws)."""
    gdirs()
    labels, sample, rep, conf, var = meta()
    lib = data.library_sizes_from_h5(PATH)
    Zf = shared_Z()
    disc_idx = np.flatnonzero(~conf)
    conf_idx = np.flatnonzero(conf)
    pos_d = -np.ones(labels.size, dtype=np.int64)
    pos_d[disc_idx] = np.arange(disc_idx.size)
    pos_c = -np.ones(labels.size, dtype=np.int64)
    pos_c[conf_idx] = np.arange(conf_idx.size)
    cov_d = pd.read_csv(W13 / "disc_covariates.csv.gz")
    cov_c = pd.read_csv(W13 / "conf_covariates.csv.gz")
    t0 = time.time()
    Xd = data.read_counts_rows(PATH, disc_idx)
    Xc = data.read_counts_rows(PATH, conf_idx)
    C.log(f"counts loaded ({time.time()-t0:.0f}s); offset {OFFSET}")
    sel = args.pairs if args.pairs is not None else list(range(len(PAIRS)))
    for i in sel:
        a, b = PAIRS[i]
        t = tag(a, b)
        gw_d_g = np.load(W13D / f"disc_gateway_{t}.npy")
        gw_c_path = G13 / f"conf_gateway_{t}.npy"
        gw_c_g = np.load(gw_c_path) if gw_c_path.exists() else np.zeros(0, int)
        if gw_d_g.size == 0 or gw_c_g.size == 0:
            json.dump({"pair": f"{a}|{b}", "T_obs": 0, "n_null": 0, "note": "Gate 1 failed in discovery or confirmation"}, open(G13 / f"Tobs_{t}.json", "w"))
            C.log(f"[{a}|{b}] skipped: the interface test failed in discovery or confirmation")
            continue
        gd, phid, gamd = C.fixed_from_fit(pd.read_csv(G13 / f"disc_fit_{t}.csv.gz"))
        gc, phic, gamc = C.fixed_from_fit(pd.read_csv(G13 / f"conf_fit_{t}.csv.gz"))
        Xd_f = C.restrict_counts_to(Xd, var, gd)
        Xc_f = C.restrict_counts_to(Xc, var, gc)
        gpos_c = {g: j for j, g in enumerate(gc)}
        D = pickle.load(open(W13D / f"nulldraws_{t}.pkl", "rb"))
        sub_d = pos_d[D["disc_tested"]]
        gw_d = pos_d[gw_d_g]
        gw_c = pos_c[gw_c_g]
        sub_c = np.sort(np.random.default_rng(42).choice(gw_c, C_CAP, replace=False)) if gw_c.size > C_CAP else gw_c
        g_d = de.make_groups(disc_idx.size, gw_d, labels[disc_idx], a, b, max_flank=5000, seed=42)
        g_d[np.setdiff1d(gw_d, sub_d)] = ""
        g_c = de.make_groups(conf_idx.size, gw_c, labels[conf_idx], a, b, max_flank=5000, seed=42)
        g_c[np.setdiff1d(gw_c, sub_c)] = ""

        def T_pipeline(grp_d, grp_c, od=None, oc=None):
            """T for one candidate: discovery score test on groups ``grp_d`` -> bell/valley calls -> score test of
            those genes on ``grp_c`` in the replication unit -> number with q < 0.1 (BH over the list; genes not
            tested count as p = 1). Returns (T, list length K, number of discovery calls)."""
            if od is None:
                od = C.score_offset(Xd, grp_d, method=OFFSET, var=var, base_logL=cov_d["log_L"].to_numpy())
            rd = C.score_test_gpu(Xd_f, gd, grp_d, phid, od, gamma=gamd, covars=cov_d)
            Lb = rd.loc[rd["bell"], "gene"].tolist()
            Lv = rd.loc[rd["valley"], "gene"].tolist()
            Lg = Lb + Lv
            if not Lg:
                return 0, 0, int(rd.attrs["T"])
            mask = np.zeros(gc.size, dtype=bool)
            for g in Lg:
                if g in gpos_c:
                    mask[gpos_c[g]] = True
            if oc is None:
                oc = C.score_offset(Xc, grp_c, method=OFFSET, var=var, base_logL=cov_c["log_L"].to_numpy())
            rc = C.score_test_gpu(Xc_f, gc, grp_c, phic, oc, gamma=gamc, covars=cov_c, genes_subset=mask)
            pbm = dict(zip(rc["gene"], rc["p_bell"]))
            pvm = dict(zip(rc["gene"], rc["p_valley"]))
            p = np.array([pbm.get(g, np.nan) for g in Lb] + [pvm.get(g, np.nan) for g in Lv])
            q, ok = C.confirm(p)
            return int(ok.sum()), len(Lg), int(rd.attrs["T"])

        T_obs, K_obs, Td_obs = T_pipeline(g_d, g_c)
        n_c = int(sub_c.size)
        info = json.load(open(W13D / "nulldraw_info.json"))[f"{a}|{b}"]
        elig_c = {p for p in info["eligible"] if (labels[conf_idx] == p).sum() >= 3 * n_c}
        C.log(f"[{a}|{b}] T_obs={T_obs} (score list K={K_obs}, discovery score calls {Td_obs}); n_d={sub_d.size} n_c={n_c}")
        json.dump({"pair": f"{a}|{b}", "offset": OFFSET, "T_obs": T_obs, "K_score_list": K_obs, "T_disc_score": Td_obs, "n_d_tested": int(sub_d.size),
                   "n_c_tested": n_c, "n_d_gateway": int(gw_d.size), "n_c_gateway": int(gw_c.size), "eligible_pops": info["eligible"]},
                  open(G13 / f"Tobs_{t}.json", "w"), indent=2)
        jobs_ = [("", D["draws"])]
        fnd = W13D / f"nulldraws_nodepth_{t}.pkl"
        if fnd.exists():
            jobs_.append(("nodepth_", pickle.load(open(fnd, "rb"))["draws"]))
        for pref, draws_ in jobs_:
            run_null_set(pref, draws_, t, a, b, T_pipeline, elig_c, Zf, conf_idx, labels, lib, pos_d, pos_c, disc_idx, n_c, Xd, Xc, cov_d, cov_c)


def run_null_set(pref, draws, t, a, b, T_pipeline, elig_c, Zf, conf_idx, labels, lib, pos_d, pos_c, disc_idx, n_c, Xd, Xc, cov_d, cov_c, chunk=100):
    """T of every draw whose population is eligible in the replication unit; the replication side of each
    draw is cut with ``C.held_out_conf_side`` (n_c cells). Offsets are computed ``chunk`` draws at a time and
    nullT_<pref><pair>.csv is rewritten after every chunk."""
    rows = []
    outf = G13 / f"nullT_{pref}{t}.csv"
    t1 = time.time()
    todo = [(j, dr) for j, dr in enumerate(draws) if dr["pop"] in elig_c]
    for s0 in range(0, len(todo), chunk):
        block = []
        for j, dr in todo[s0:s0 + chunk]:
            cd, fad, fbd = (pos_d[x] for x in dr["disc"])
            cc_, fac, fbc = (pos_c[x] for x in C.held_out_conf_side(Zf, dr, conf_idx[labels[conf_idx] == dr["pop"]], n_c))
            block.append((j, dr, C.groups_from_sets(disc_idx.size, cd, fad, fbd), C.groups_from_sets(conf_idx.size, cc_, fac, fbc), (fad, fbd, fac, fbc, cc_)))
        ods = C.batched_offsets(Xd, [x[2] for x in block], OFFSET, base_logL=cov_d["log_L"].to_numpy(), workers=args.workers)
        ocs = C.batched_offsets(Xc, [x[3] for x in block], OFFSET, base_logL=cov_c["log_L"].to_numpy(), workers=args.workers)
        for (j, dr, gdn, gcn, (fad, fbd, fac, fbc, cc_)), od, oc in zip(block, ods, ocs):
            Tn, Kn, Tdn = T_pipeline(gdn, gcn, od, oc)
            rows.append({"draw": j, "pop": dr["pop"], "q": dr["q"], "med_lib_disc": dr["med_lib_disc"], "med_lib_conf": float(np.median(lib[conf_idx[cc_]])),
                         "n_flank_a_d": fad.size, "n_flank_b_d": fbd.size, "n_flank_a_c": fac.size, "n_flank_b_c": fbc.size, "T_disc": Tdn, "K": Kn, "T": Tn})
        pd.DataFrame(rows).to_csv(outf, index=False)
        C.log(f"[{a}|{b}] {pref}{len(rows)} nulls ({(time.time()-t1)/len(rows):.2f}s/null); max T so far {max(r['T'] for r in rows)}")
    pd.DataFrame(rows).to_csv(outf, index=False)
    C.log(f"[{a}|{b}] {pref}done {len(rows)} nulls")


if __name__ == "__main__":
    for ph in args.phases:
        C.log(f"== kidney {ph} (offset {OFFSET})")
        globals()[f"phase_{ph}"]()
