"""Simulation pipeline (Methods, "Simulations"; Fig. 2a, Extended Data Fig. 2; Supplementary Notes 1 and 2):
scenario configs, Stage A (simulate, representation, interface test) and Stage B (held-out program test with
glmGamPoi and the score statistic, boundary-level test with pseudo-boundary nulls).

Unit of work = (config, seed, arm). Inputs: config/gate1_locked.yaml, config/split_choice.yaml,
config/offset_choice.yaml (Stage B), <work>/graph_comparison/sim_levels.yaml (ED scenarios). Outputs under
<work>/simulations/: cache/<config>/<arm>_s<seed>.npz (Stage A) and out/units/<config>/<arm>_s<seed>.json
(Stage B). Driven by run.py.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(next(p for p in HERE.parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths  # noqa: E402  (not "as P": P is the interface-test parameter object below)

STEP = paths.out("simulations")

from _lib.core import de, embed, nulls, score, split  # noqa: E402
from _lib.core import simulate as V  # noqa: E402

import simx  # noqa: E402

GATE1_YAML = paths.CONFIG / "gate1_locked.yaml"
LEVELS_YAML = paths.out("graph_comparison") / "sim_levels.yaml"
SPLIT_YAML = paths.CONFIG / "split_choice.yaml"
OFFSET_YAML = paths.CONFIG / "offset_choice.yaml"
CACHE = STEP / "cache"
RES = STEP / "out" / "units"
P = score.Gate1Params.from_yaml(GATE1_YAML)
K = 30
EVAL_SEEDS = list(range(101, 301))
N_NULL = 999
STOP_EXCEED = 50  # (1 + G)/1000 > 0.05 once G >= 50 exceedances: decision fixed, stop drawing
NULL_BATCH = 50
BMI_LAMBDA = 300.0  # lambda* of the graph comparison for its P1 regime (outcome-blind rule)
# seed offsets of independent random streams (the held-out redraw itself uses simx.HELDOUT_OFFSET)
OFF_HELDOUT, OFF_NULL, OFF_HYPER, OFF_SPLIT = 10_000_000, 20_000_000, 30_000_000, 40_000_000


# ------------------------------------------------------------------------------------------ configs
def _cfg(name, scenario, kw, variants, arms, prio, gene_mode="de", family="null", ed=None):
    return dict(name=name, scenario=scenario, kw=kw, variants=variants, arms=arms, prio=prio, gene_mode=gene_mode,
                family=family, ed=ed)


def build_configs():
    """All simulation configs: dict(name, scenario, kw, label variants, arms {arm: replicates}, priority,
    gene_mode, family, ed). Family codes: "null" (S2, N2, N3, S5a, S5b, endpoint-dominance nulls), "S1"
    (P1 grids over n_T, amplitude, capture and N), "S8" (H1 hub), "S7" (displaced pulse and label noise),
    "DYN" (dyngen), "GIL" (Gillespie). A name can appear in several priority blocks; budgets are merged below."""
    C = []
    nullarms = {"pca": 200, "scvi": 200, "bmi": 50}
    C.append(_cfg("S2", "S2", {}, ["gen"], nullarms, 1, "nullmix"))
    C.append(_cfg("S3", "N2", {}, ["random", "position"], nullarms, 1, "nullmix"))
    C.append(_cfg("S4", "N3", {}, ["2means", "shuffled", "hyperplane"], nullarms, 1, "nullmix"))
    C.append(_cfg("S5a", "S5a", {"n_T": 100}, ["gen"], nullarms, 1, "nullmix"))
    C.append(_cfg("S5b", "S5b", {"n_T": 100}, ["gen"], nullarms, 1, "nullmix"))
    for nT in (3, 10, 30, 100, 300):
        for amp in (0.5, 1.0, 1.5):
            C.append(_cfg(f"S1_N5000_c1_nT{nT}_a{amp}", "P1", {"n_T": nT, "amplitude": amp}, ["gen"],
                          {"pca": 50, "scvi": 20}, 2, "de", "S1"))
    for nf in (3, 4):
        C.append(_cfg(f"S8_f{nf}", "H1", {"n_fates": nf}, ["gen"], {"pca": 50, "scvi": 20}, 2, "de", "S8"))
    for cap in (0.25, 0.5):
        for nT in (3, 10, 30, 100, 300):
            for amp in (0.5, 1.0, 1.5):
                C.append(_cfg(f"S1_N5000_c{cap}_nT{nT}_a{amp}", "P1", {"n_T": nT, "amplitude": amp, "capture": cap},
                              ["gen"], {"pca": 30}, 3, "de", "S1"))
    for cap in (1.0, 0.5, 0.25):
        for nT in (3, 10, 30, 100, 300):
            for amp in (0.5, 1.0, 1.5):
                C.append(_cfg(f"S1_N20000_c{cap if cap < 1 else 1}_nT{nT}_a{amp}", "P1",
                              {"n_T": nT, "amplitude": amp, "capture": cap, "n_cells": 20000}, ["gen"], {"pca": 20}, 3, "de", "S1"))
    for c in (0.35, 0.5, 0.65):
        for ln in (0.0, 0.05, 0.1, 0.2):
            C.append(_cfg(f"S7_c{c}_noise{ln}", "P1", {"n_T": 100, "amplitude": 1.0, "pulse_center": c, "label_noise": ln},
                          ["gen"], {"pca": 30}, 3, "de", "S7"))
    for reg in ("ED", "REV"):
        C.append(_cfg(f"{reg}null_nT100", "ED", {}, ["gen"], {"pca": 200, "scvi": 50}, 3, "nullmix", "null",
                      ed=dict(regime=reg, n_T=100, null_bridge=True)))
        C.append(_cfg(f"{reg}null_nT30", "ED", {}, ["gen"], {"pca": 200}, 3, "nullmix", "null",
                      ed=dict(regime=reg, n_T=30, null_bridge=True)))
    for nT in (30, 100, 300):
        C.append(_cfg(f"S1_N5000_c1_nT{nT}_a1.0", "P1", {"n_T": nT, "amplitude": 1.0}, ["gen"], {"bmi": 20}, 3, "de", "S1"))
    for nm, sc, kw, v in (("S2", "S2", {}, ["gen"]), ("S4", "N3", {}, ["2means", "hyperplane"]), ("S5a", "S5a", {"n_T": 100}, ["gen"])):
        C.append(_cfg(nm, sc, kw, v, {"pca_split": 50}, 3, "nullmix"))
    for nT in (100, 300):
        C.append(_cfg(f"S1_N5000_c1_nT{nT}_a1.0", "P1", {"n_T": nT, "amplitude": 1.0}, ["gen"], {"pca_split": 30}, 3, "de", "S1"))
    for sp in (0.5, 1.0, 2.0):
        for N in (1000, 3000):
            C.append(_cfg(f"DYN_s{sp}_N{N}", "DYN", {"speed": sp, "N": N}, ["milestone"], {"pca": 20}, 3, "de", "DYN"))
    C.append(_cfg("G_mono", "GIL", {"iffl": False}, ["time", "centroid"], {"pca": 50}, 3, "de", "GIL"))
    C.append(_cfg("G_iffl", "GIL", {"iffl": True}, ["time", "centroid"], {"pca": 50}, 3, "de", "GIL"))
    return C


def _rank(c, arm, r):
    """Execution order (scheduling only). Lower runs first; floats interleave work by progress."""
    name, kw = c["name"], c["kw"]
    amp, nT = kw.get("amplitude"), kw.get("n_T")
    if c["prio"] == 1 and c["family"] == "null":
        if arm == "pca":
            return 0
        if arm == "scvi":
            return 1 + r / 200  # neural null budgets first, scVI and BMI-scVI at equal relative progress
        if arm == "bmi":
            return 1 + r / 50
    if arm == "pca_split":  # small end-to-end count-split check
        if name == "S2" and r < 20:
            return 1.18
        if name in ("S1_N5000_c1_nT100_a1.0", "S1_N5000_c1_nT300_a1.0") and r < 15:
            return 1.18
        return 9
    if name.startswith("S1_N5000_c1_"):
        if arm == "pca":
            return 0 if r < 30 else 5
        if arm == "scvi":
            return 0 if (amp == 1.0 and nT in (30, 100, 300) and r < 20) else 6
        return 6
    if name.startswith(("G_",)):
        return 0 if r < 30 else 5
    if name.startswith("DYN_"):
        return 0
    if name.startswith("S8_"):
        if arm == "pca":
            return 0 if r < 20 else 5
        return 6
    if name.startswith("S7_"):
        return 0 if r < 15 else 5
    if name in ("EDnull_nT100", "REVnull_nT100"):
        return (0 if r < 100 else 6) if arm == "pca" else 7
    if name.startswith("S1_N5000_c0"):
        return 1.30 if (amp == 1.0 and nT in (30, 100, 300) and r < 20) else 7
    if name.startswith("S1_N20000"):
        return 1.30 if (amp == 1.0 and nT in (30, 100, 300) and r < 10) else 7
    return 7


def unit_ready(name, seed):
    c = CONFIGS.get(name)
    if c is not None and c["scenario"] == "DYN":
        import dyngen_data

        return dyngen_data.ready(c["kw"]["speed"], seed)
    return True


def unit_list():
    """(config name, seed, arm, prio) in execution order (rank, replicate, config)."""
    units, seen = [], set()
    for i, c in enumerate(build_configs()):
        for arm, n in c["arms"].items():
            for r in range(n):
                key = (c["name"], EVAL_SEEDS[r], arm)
                if key in seen:
                    continue
                seen.add(key)
                units.append((_rank(c, arm, r), r, i, c["name"], EVAL_SEEDS[r], arm, c["prio"]))
    units.sort()
    return [(u[3], u[4], u[5], u[6]) for u in units]


CONFIGS = {}
for _c in build_configs():
    CONFIGS.setdefault(_c["name"], _c)
    # identical names across priority blocks have identical simulation settings; merge arm budgets
    for _a, _n in _c["arms"].items():
        CONFIGS[_c["name"]]["arms"][_a] = max(CONFIGS[_c["name"]]["arms"].get(_a, 0), _n)
    if _c["prio"] < CONFIGS[_c["name"]]["prio"]:
        CONFIGS[_c["name"]]["prio"] = _c["prio"]


# ------------------------------------------------------------------------------------------ data
_LEVELS = None


def simulate_config(cfg, seed):
    """Simulate one replicate of a config: dyngen (DYN, read from the dyngen output), Gillespie (GIL),
    endpoint dominance (ED, levels from sim_levels.yaml) or an NB scenario of ``simx.simulate``.
    Returns a ``simx.SimX``; DYN and GIL carry ``heldout_counts`` (independent capture)."""
    global _LEVELS
    if cfg["scenario"] == "DYN":
        import dyngen_data

        X, Xh, lab, cells, genes, info = dyngen_data.load(cfg["kw"]["speed"], seed, cfg["kw"]["N"])
        d = simx.SimX(X, None, lab, cells, genes, [("sB", "sC")], "DYN", 10.0, dict(seed=seed, **cfg["kw"], **info))
        d.heldout_counts = Xh
        return d
    if cfg["scenario"] == "GIL":
        import gillespie

        g = gillespie.simulate(seed, **cfg["kw"])
        d = simx.SimX(g["counts"], None, g["labels"].astype(str), g["cells"], g["genes"], [("A", "B")], "GIL", 10.0,
                      dict(seed=seed, tstar=g["tstar"], **cfg["kw"]))
        d.heldout_counts = g["heldout"]
        return d
    if cfg["scenario"] == "ED":
        if _LEVELS is None:
            _LEVELS = yaml.safe_load(LEVELS_YAML.read_text())
        e = cfg["ed"]
        return simx.ed_simulate(e["regime"], seed, _LEVELS, N=5000, n_T=e["n_T"], null_bridge=e["null_bridge"])
    return simx.simulate(cfg["scenario"], seed=seed, **cfg["kw"])


def selection_and_test_counts(d, seed, arm):
    """Counts for cell selection and for the program test. Returns (X_selection, X_test or None).

    Primary design: selection = generated counts; test = independent NB redraw (``simx.heldout``,
    seed + 10M), drawn in :func:`stage_b` when this function returns None (Gillespie and dyngen return
    their independent capture instead). Secondary arm 'pca_split': NB count split of the generated counts
    (eps from config/split_choice.yaml, 0.5), train / test folds."""
    if arm == "pca_split":
        sc = yaml.safe_load(SPLIT_YAML.read_text())["split"]
        theta = split.estimate_theta(d.counts)
        Xtr, Xte = split.nb_countsplit(d.counts, eps=float(sc["epsilon_train"]), theta=theta, seed=seed + OFF_SPLIT)
        return Xtr, Xte
    if getattr(d, "heldout_counts", None) is not None:  # Gillespie / dyngen: independent capture of the same molecules
        return d.counts, d.heldout_counts
    return d.counts, None


def representation(arm, X, seed):
    """Latent representation of the selection counts for an arm: 'pca'/'pca_split' (10 PCs), 'scvi'
    (10 latent dimensions, 200 epochs) or 'bmi' (BMI graph with the atlas settings, BMI-scVI with
    lambda = BMI_LAMBDA and the simulation profile of the graph comparison). Returns (Z float32 (n, d), info)."""
    t0 = time.time()
    info = {}
    if arm in ("pca", "pca_split"):
        Z = embed.PCAEmbedding(n_comps=10, seed=seed).fit(X).Z_
    elif arm == "scvi":
        import logging
        import warnings

        warnings.filterwarnings("ignore")
        for lg in ("lightning", "lightning.pytorch", "scvi"):
            logging.getLogger(lg).setLevel(logging.ERROR)
        emb = embed.ScviEmbedding(n_latent=10, max_epochs=200, batch_size=512, seed=seed, early_stopping=False).fit(X)
        Z = emb.Z_
        info["epochs"] = emb.epochs_
        del emb
    elif arm == "bmi":
        import logging
        import warnings

        warnings.filterwarnings("ignore")
        for lg in ("lightning", "lightning.pytorch", "scvi"):
            logging.getLogger(lg).setLevel(logging.ERROR)
        sys.path.insert(0, str(paths.ANALYSIS / "representations/graph_comparison"))
        import graph_arms
        from _lib.core import graphs as gr

        from scipy import sparse
        Xc = sparse.csr_matrix(X, dtype=np.float32)
        idx, w, rep, gm = gr.bmi_graph(Xc, tau_absolute=1.0, n_neighbors=32, det_lo=0.01, det_hi=0.75,
                                       null_percentile=25.0, n_permutations=50, verbose=False)
        obs = pd.DataFrame(index=[f"c{i}" for i in range(Xc.shape[0])])
        adata = graph_arms.make_adata(Xc, obs, [f"g{j}" for j in range(Xc.shape[1])])
        fit = graph_arms.train_arm(adata, idx, w, BMI_LAMBDA, seed, graph_arms.SIM_PROFILE)
        Z = fit["Z"]
        info.update(epochs=fit["epochs"], bmi_genes=int(gm.sum()), bmi_active_neighbors=float(rep.get("mean_neighbors_with_signal", np.nan)))
    else:
        raise ValueError(arm)
    info["rep_seconds"] = time.time() - t0
    return np.asarray(Z, dtype=np.float32), info


def label_variants(cfg, d, Z, seed):
    """Label sets to test for a config (dict variant -> per-cell labels): generated labels, nearest
    centroid (Gillespie), position-based doublet labels (N2), 2-means, shuffled, or a random hyperplane
    split at a random quantile in [0.3, 0.7] (N3)."""
    out = {}
    for v in cfg["variants"]:
        if v in ("gen", "random", "time", "milestone"):
            out[v] = d.labels.copy()
        elif v == "centroid":  # Gillespie secondary labels: nearer reference centroid (tau < -5 h vs tau > 50 h)
            tau = d.cells["tau"].to_numpy()
            ca, cb = Z[tau < -5].mean(0), Z[tau > 50].mean(0)
            out[v] = np.where(np.linalg.norm(Z - ca, axis=1) <= np.linalg.norm(Z - cb, axis=1), "A", "B")
        elif v == "position":  # position-based labels: doublets take the label of the nearer singlet centroid
            dbl = d.cells["is_doublet"].to_numpy()
            lab = d.labels.copy().astype(object)
            ca = Z[(~dbl) & (d.labels == "A")].mean(0)
            cb = Z[(~dbl) & (d.labels == "B")].mean(0)
            da = np.linalg.norm(Z[dbl] - ca, axis=1)
            db = np.linalg.norm(Z[dbl] - cb, axis=1)
            lab[np.flatnonzero(dbl)] = np.where(da <= db, "A", "B")
            out[v] = lab.astype(str)
        elif v == "2means":
            out[v] = V.two_means_labels(Z, seed=seed)
        elif v == "shuffled":
            out[v] = V.shuffle_labels(d.labels, 0.5, seed=seed)
        elif v == "hyperplane":
            rng = np.random.default_rng(seed + OFF_HYPER)
            u = rng.normal(size=Z.shape[1])
            u /= np.linalg.norm(u)
            proj = (Z - Z.mean(0)) @ u
            thr = np.quantile(proj, rng.uniform(0.3, 0.7))
            out[v] = np.where(proj < thr, "A", "B")
        else:
            raise ValueError(v)
    return out


def truth_interface(d, cfg):
    if cfg["scenario"] in ("S2", "N3"):
        return None
    if cfg["scenario"] == "N2":
        return d.cells["is_doublet"].to_numpy()
    return d.cells["is_interface"].to_numpy().astype(bool)


def _auprc(truth, sc):
    from sklearn.metrics import average_precision_score

    if truth is None or truth.sum() == 0 or sc is None:
        return float("nan")
    return float(average_precision_score(truth.astype(int), np.asarray(sc)))


# ------------------------------------------------------------------------------------------ stage A
def stage_a(name, seed, arm, threads=1):
    """Stage A of one unit: simulate, embed, kNN (k = 30), locked interface test for every label variant
    and pair, with gateway precision/recall against the simulated truth. Writes the cache npz (Z, idx,
    labels, gateway cells, result rows); returns the rows, or None if the cache exists."""
    cfg = CONFIGS[name]
    path = CACHE / name / f"{arm}_s{seed}.npz"
    if path.exists():
        return None
    t0 = time.time()
    d = simulate_config(cfg, seed)
    Xsel, _ = selection_and_test_counts(d, seed, arm)
    Z, info = representation(arm, Xsel, seed)
    idx, dist = score.knn_graph(Z, k=K, n_jobs=threads)
    labs = label_variants(cfg, d, Z, seed)
    truth = truth_interface(d, cfg)
    rows, gw = [], {}
    for v, lab in labs.items():
        for a, b in d.pairs:
            g = score.gate1(lab, a, b, P, Z=Z, idx=idx, dist=dist, seed=seed, n_jobs=threads)
            G = g.gateway_cells
            row = dict(config=name, seed=seed, arm=arm, variant=v, pair=f"{a}|{b}", passed=bool(g.passed),
                       coherence_pass=bool(g.coherence_pass), J=g.coherence.get("J"), J_null_q=g.coherence.get("J_null_q"),
                       min_rho=g.coherence.get("min_rho"), n_contact=int(g.n_contact), n_gateway=int(g.n_gateway),
                       n_components=len(g.components), flagged=bool(g.flagged), n_candidate=int(g.candidate_cells.size))
            if truth is not None:
                tp = int(truth[G].sum())
                row.update(n_truth=int(truth.sum()), gw_tp=tp, gw_precision=tp / G.size if G.size else float("nan"),
                           gw_recall=tp / max(int(truth.sum()), 1), auprc_s0=_auprc(truth, g.s0), auprc_s=_auprc(truth, getattr(g, "s", None)),
                           prevalence=float(truth.mean()))
            if cfg["scenario"] == "N2":
                row["frac_doublet_in_gateway"] = float(truth[G].mean()) if G.size else float("nan")
            if cfg["scenario"] == "S5a" and G.size:
                row["frac_stressed_gateway"] = float(d.cells["stressed"].to_numpy()[G].mean())
                row["frac_stressed_all"] = float(d.cells["stressed"].mean())
            if cfg["scenario"] == "S5b" and G.size:
                row["frac_side_gateway"] = float(d.cells["side"].to_numpy()[G].mean())
            rows.append(row)
            gw[f"{v}|{a}|{b}"] = G.astype(np.int32)
    for k in ("tstar", "n_states", "frac_states_on_BC_edge", "frac_states_BC_mid", "n_interface_sampled", "n_sB", "n_sC"):
        if k in d.params:
            info[k] = d.params[k]
    info["n_cells_dataset"] = int(d.n_cells)
    info["stageA_seconds"] = time.time() - t0
    for r in rows:
        r.update(info)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, Z=Z, idx=idx.astype(np.int32),
                        labels=json.dumps({k: v.tolist() for k, v in labs.items()}) if cfg["variants"] != ["gen"] else "gen",
                        gateways=json.dumps({k: v.tolist() for k, v in gw.items()}), rows=json.dumps(rows, default=float))
    os.replace(tmp, path)
    return rows


# ------------------------------------------------------------------------------------------ stage B
def load_offset_spec():
    if not OFFSET_YAML.exists():
        return None
    return yaml.safe_load(OFFSET_YAML.read_text())


def _null_populations(lab, idx, a, b, G):
    # cells that may form pseudo-boundaries: per side, cells with no neighbour of the other label (s0 = 0)
    # outside G; if fewer than |G| + 20, any cell of that label outside G; at least |G| + 20 cells required
    c_a, c_b = score.neighbor_label_counts(idx, lab, a, b)
    s0 = np.minimum(c_a, c_b)
    inG = np.zeros(lab.size, bool)
    inG[G] = True
    pops = []
    for side in (a, b):
        p = np.flatnonzero((lab == side) & (s0 == 0) & ~inG)
        if p.size < G.size + 20:
            p = np.flatnonzero((lab == side) & ~inG)
            kind = "label_outside_C"
        else:
            kind = "s0_zero"
        if p.size >= G.size + 20:
            pops.append((side, kind, p))
    if not pops:  # very large contact sets (e.g. arbitrary splits of one population)
        p = np.flatnonzero(np.isin(lab, [a, b]))
        if p.size >= G.size + 20:
            pops.append((f"{a}+{b}", "union_AB", p))
    return pops


def boundary_test(S, Z, lab, idx, a, b, G, lib_sel, T_obs, seed_base, Xte=None, method="logL"):
    """Sequential (exactly decision-preserving) pseudo-boundary null with n_null = 999.

    Hyperplane pseudo-boundaries of |G| contact cells are drawn in the null populations with the median
    library size of G matched within +-20%; T is recomputed for each with the same score statistic and
    offset as T_obs. Drawing stops after STOP_EXCEED exceedances. Returns a dict with p_boundary =
    (1 + #{T_null >= T_obs}) / (1 + n_null) and null summaries; p is NaN when no null population is
    large enough."""
    info = dict(n_null=0, n_exceed=0, stopped_early=False, null_pops="", resolution_limited=False, p_boundary=1.0,
                null_T_q95=float("nan"), null_T_max=float("nan"), null_T_mean=float("nan"))
    if T_obs == 0:
        info["p_boundary"] = 1.0
        info["note"] = "T_obs = 0: p = 1 for any null set"
        return info
    pops = _null_populations(lab, idx, a, b, G)
    info["null_pops"] = ";".join(f"{s}:{k}:{p.size}" for s, k, p in pops)
    if not pops:
        info.update(p_boundary=float("nan"), resolution_limited=True, note="no null population large enough")
        return info
    import offset_impl

    target = float(np.median(lib_sel[G]))
    off_cache = {}
    Tn = []
    j = 0
    failures = 0
    while len(Tn) < N_NULL and failures < 2 * len(pops):
        side, kind, pop = pops[j % len(pops)]
        need = min(NULL_BATCH, N_NULL - len(Tn))
        pbs, ninfo = nulls.hyperplane_pseudo_boundaries(Z, pop, G.size, need, lib_size=lib_sel, target_median_lib=target,
                                                        tol=0.2, seed=seed_base + j, max_flank=5000)
        j += 1
        if not pbs:
            failures += 1
            continue
        loc = -np.ones(lib_sel.size, np.int64)
        loc[pop] = np.arange(pop.size)
        codes = np.full((len(pbs), pop.size), -1, np.int8)
        for i, pb in enumerate(pbs):
            codes[i, loc[pb.contact]] = 0
            codes[i, loc[pb.flank_a]] = 1
            codes[i, loc[pb.flank_b]] = 2
        logoff = offset_impl.null_offsets(Xte, pop, codes, method, off_cache)
        Tn.extend(S.T_batch(pop, codes, log_offsets=logoff).tolist())
        if sum(t >= T_obs for t in Tn) >= STOP_EXCEED:
            info["stopped_early"] = True
            break
    Tn = np.asarray(Tn)
    gex = int((Tn >= T_obs).sum())
    info.update(n_null=int(Tn.size), n_exceed=gex, p_boundary=float((1 + gex) / (1 + Tn.size)) if Tn.size else float("nan"),
                null_T_q95=float(np.quantile(Tn, 0.95)) if Tn.size else float("nan"), null_T_max=float(Tn.max()) if Tn.size else float("nan"),
                null_T_mean=float(Tn.mean()) if Tn.size else float("nan"),
                resolution_limited=bool(Tn.size < N_NULL and not info["stopped_early"]))
    return info


def gene_metrics(called, gtypes, prefix):
    """Gene-level calls against the simulated truth: T, bell/valley counts, true calls (bell on peak genes,
    valley on trough genes), false calls, false-discovery proportion and recall, plus calls per other gene
    type. ``gtypes`` is aligned with the rows of ``called``; keys are prefixed with ``prefix``."""
    bell = called["bell"].to_numpy().astype(bool)
    valley = called["valley"].to_numpy().astype(bool)
    t = gtypes
    n_peak, n_trough = int((t == "peak").sum()), int((t == "trough").sum())
    tp_b = int((bell & (t == "peak")).sum())
    tp_v = int((valley & (t == "trough")).sum())
    n_calls = int(bell.sum() + valley.sum())
    false = n_calls - tp_b - tp_v
    out = {f"{prefix}T": n_calls, f"{prefix}n_bell": int(bell.sum()), f"{prefix}n_valley": int(valley.sum()),
           f"{prefix}tp_bell": tp_b, f"{prefix}tp_valley": tp_v, f"{prefix}false_calls": false,
           f"{prefix}fdp": false / n_calls if n_calls else 0.0,
           f"{prefix}peak_recall": tp_b / n_peak if n_peak else float("nan"),
           f"{prefix}trough_recall": tp_v / n_trough if n_trough else float("nan"),
           f"{prefix}n_tested": int(len(called))}
    for ty in np.unique(t):
        if ty in ("peak", "trough"):
            continue
        m = t == ty
        out[f"{prefix}calls_{ty}"] = int((bell[m] | valley[m]).sum())
        out[f"{prefix}tested_{ty}"] = int(m.sum())
    return out


def stage_b(name, seed, arm, R, spec, threads=1, device="cuda"):
    """Stage B of one unit: for every pair that passed the interface test, glmGamPoi gene test on the test
    counts (mode 'de', or 'fit' for overdispersion only in most null-config units), T_obs from the GPU score
    statistic, and the boundary-level test (program = p_boundary <= 0.05). Writes the unit JSON and returns
    the result rows; requires the Stage A cache and the offset spec."""
    import torch

    import gpu_score

    cfg = CONFIGS[name]
    out = RES / name / f"{arm}_s{seed}.json"
    if out.exists():
        return None
    cache = np.load(CACHE / name / f"{arm}_s{seed}.npz", allow_pickle=False)
    rowsA = json.loads(str(cache["rows"]))
    passed = [r for r in rowsA if r["passed"]]
    if not passed:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rowsA, default=float))
        return rowsA
    t0 = time.time()
    d = simulate_config(cfg, seed)
    Xsel, Xte = selection_and_test_counts(d, seed, arm)
    if Xte is None:
        Xte = simx.heldout(d, seed)
    Z = cache["Z"]
    idx = cache["idx"]
    labs = {"gen": d.labels} if str(cache["labels"]) == "gen" else {k: np.asarray(v) for k, v in json.loads(str(cache["labels"])).items()}
    gws = {k: np.asarray(v, dtype=np.int64) for k, v in json.loads(str(cache["gateways"])).items()}
    import offset_impl

    lib_sel = np.asarray(Xsel.sum(axis=1)).ravel().astype(np.float64)
    method = offset_impl.method_of(spec)
    cov = pd.DataFrame({"log_L": np.log(np.maximum(np.asarray(Xte.sum(axis=1)).ravel().astype(np.float64), 1.0))})
    genes = d.genes["gene"].to_numpy().astype(str)
    gtype_all = d.genes.set_index("gene")["type"]
    dcfg = de.DEConfig(covariates=())
    mode = cfg["gene_mode"]
    if mode == "nullmix":
        mode = "de" if (arm == "pca" and seed <= 120) else "fit"
    jobs, keys = [], []
    for r in passed:
        v, (a, b) = r["variant"], r["pair"].split("|")
        G = gws[f"{v}|{a}|{b}"]
        grp = de.make_groups(d.n_cells, G, labs[v], a, b)
        cells = np.flatnonzero(grp != "")
        off = offset_impl.job_offset(Xte, cells, grp[cells], method)
        jobs.append({"cells": cells, "group": grp[cells], "offset": off})
        full_off = np.zeros(d.n_cells)
        full_off[cells] = off
        keys.append((r, v, a, b, G, grp, full_off))
    tg = time.time()
    tabs = R.run_jobs(Xte, genes, cov, jobs, dcfg, mode=mode)
    t_glm = time.time() - tg
    res_rows = [r for r in rowsA if not r["passed"]]
    for jk, ((r, v, a, b, G, grp, full_off), tab) in enumerate(zip(keys, tabs)):
        row = dict(r)
        row.update(gene_mode=mode, glm_seconds=t_glm / len(jobs), offset=method)
        fg = tab["gene"].to_numpy().astype(str)
        phi = np.nan_to_num(tab["overdispersion"].to_numpy(), nan=0.0)
        gpos = {g: i for i, g in enumerate(genes)}
        cols = np.array([gpos[x] for x in fg], dtype=np.int64)
        gt = gtype_all.reindex(fg).to_numpy().astype(str)
        if mode == "de":
            called = de.call_genes(tab, dcfg)
            row.update(gene_metrics(called, gt, "glm_"))
        S = gpu_score.ScoreGPU(Xte, full_off, phi, cols, device=device)
        T_obs, kk, bell, valley = S.T_and_calls(S.idx_from_groups(grp))
        sc = pd.DataFrame({"bell": bell, "valley": valley})
        row.update(gene_metrics(sc, gt[kk], "score_"))
        row["T_obs"] = T_obs
        tb = time.time()
        bt = boundary_test(S, Z, labs[v], idx, a, b, G, lib_sel, T_obs, seed + OFF_NULL + 100_000 * jk, Xte=Xte, method=method)
        row.update(bt)
        row["null_seconds"] = time.time() - tb
        row["program"] = bool(row["p_boundary"] <= 0.05) if np.isfinite(row["p_boundary"]) else False
        res_rows.append(row)
        del S
        torch.cuda.empty_cache()
    for r in res_rows:
        r["stageB_seconds"] = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res_rows, default=float))
    os.replace(tmp, out)
    return res_rows
