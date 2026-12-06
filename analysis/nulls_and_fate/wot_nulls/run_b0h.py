#!/usr/bin/env python
"""Fixed-percentile baseline (code name B0h, b0h.py) on the real WOT MET|IPS boundary and on nulls (a)-(d).
Full-depth raw UMIs, X_bmi_joint of the original BMI-scVI embedding. Methods, "Boundary-level test and specificity
nulls"; false-program rates in Extended Data Fig. 3 (through summarize.py).

    python run_b0h.py serum|2i [--stages real a b c d]

Stages:
  real  baseline on the published labels; checks that the selected cells equal the original gateway set and compares
        the p values with the original gene table (archive: outputs/results/wot_<cond>/MET_IPS of the WOT demo)
  a     200 hyperplane pseudo-boundaries of the observed size, round-robin over the homogeneous populations P1-P6
        (heldout/wot/wotlib.py), depth-matched by binomial thinning; unthinned results kept as a sensitivity
  b     non-adjacent label pairs (Neural|IPS, Stromal|IPS, day 0|IPS), full baseline
  c     100 remote sets: kNN balls of the observed size among MET/IPS cells with s0 = 0 (no MET or no IPS cell among
        their 30 neighbours), thinned
  d     20 label permutations within day, full baseline
Inputs: heldout/wot (cell table, raw UMI store, gene list; run heldout/wot/prep.py first), archive embeddings.
Writes work_dir/nulls/wot/out/b0h_<cond>_real.json and gene tables, null_sets/b0h_<cond>_<stage>_index.csv (one row per
set, with T and the program flag) and null_sets/b0h_<cond>_<stage>_cells.parquet (cells of each set).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P.ANALYSIS / "heldout/wot"))
import wotlib as W  # noqa: E402
import b0h  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data, nulls, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cond", choices=["serum", "2i"])
ap.add_argument("--stages", nargs="*", default=["real", "a", "b", "c", "d"])
args = ap.parse_args()
C = args.cond
TAG = f"b0h-{C}"
OUT = W.STEP3 / "out"
NS = W.STEP3 / "null_sets"
OUT.mkdir(parents=True, exist_ok=True); NS.mkdir(parents=True, exist_ok=True)
# seeds per null type and condition (fixed in advance; the (a) seed also depends on population and draw)
SEEDS = {"a": {"serum": 30000, "2i": 40000}, "c": {"serum": 62000, "2i": 63000}, "d": {"serum": 70000, "2i": 71000}}
N_A, N_C, N_D = 200, 100, 20

tab = W.cells(C)
G = W.genes()
L = tab["L"].to_numpy()
fine = tab["wot_fine"].to_numpy().astype(str)
store = W.umi_full(C)
Z = data.read_obsm(str(W.EMB[C]), "X_bmi_joint")
t0 = time.time()
HG = b0h.HistGraph(Z, k=30, n_jobs=3)
W.log(TAG, f"historical kNN/PPR graph built in {time.time() - t0:.0f}s")


def save_sets(kind: str, rows: list, cells: list) -> None:
    pd.DataFrame(rows).to_csv(NS / f"b0h_{C}_{kind}_index.csv", index=False)
    if cells:
        pd.concat(cells, ignore_index=True).to_parquet(NS / f"b0h_{C}_{kind}_cells.parquet")


def cell_frame(set_id, gw, fa, fb):
    return pd.DataFrame({"set_id": set_id, "cell": np.concatenate([gw, fa, fb]).astype(np.int32),
                         "role": np.repeat(["contact", "flank_a", "flank_b"], [len(gw), len(fa), len(fb)])})


def full_pipeline(labels, a, b):
    """Baseline selection and gene test for labels A, B. Returns (gateway, flank A, flank B, gene table or None
    when a flank is empty, percentile threshold)."""
    is_gw, s, thr = HG.select(labels, a, b)
    ra, rb = b0h.reference_masks(labels, is_gw, a, b)
    gw, fa, fb = np.flatnonzero(is_gw), np.flatnonzero(ra), np.flatnonzero(rb)
    if fa.size == 0 or fb.size == 0:
        return gw, fa, fb, None, thr
    de = b0h.run_sets(store, L, G, gw, fa, fb)
    return gw, fa, fb, de, thr


# ------------------------------------------------------------------ real boundary (also gives the observed set size)
real_path = OUT / f"b0h_{C}_real.json"
if "real" in args.stages:
    gw, fa, fb, de, thr = full_pipeline(fine, W.A, W.B)
    hist_gw = np.load(W.HIST_REF[C] / "is_gateway.npy").astype(bool)
    de_loop = b0h.run_sets(store, L, G, gw, fa, fb, vectorised=False)
    hist_de = pd.read_csv(W.HIST_REF[C] / "all_genes_de.csv")
    m = de.merge(hist_de, on="gene", suffixes=("", "_hist"))
    summ = {"cond": C, **b0h.summarize(de), "n_gateway": int(gw.size), "threshold": thr,
            "median_L": float(np.median(L[gw])),
            "same_cells_as_historical": bool(np.array_equal(np.flatnonzero(hist_gw), gw)),
            "historical": json.loads((W.HIST_REF[C] / "summary.json").read_text()),
            "loop_vs_vectorised_max_abs_p_diff": float(max(np.abs(de.pval_vs_A - de_loop.pval_vs_A).max(),
                                                           np.abs(de.pval_vs_B - de_loop.pval_vs_B).max())),
            "n_genes_historical": int(len(hist_de)), "n_genes_common": int(len(m)),
            "max_abs_p_diff_vs_historical": float(np.abs(m.pval_vs_A - m.pval_vs_A_hist).max()) if len(m) else None}
    summ["historical"] = {k: summ["historical"][k] for k in ("n_gateway", "n_bell", "n_valley", "threshold")}
    real_path.write_text(json.dumps(summ, indent=2))
    de.to_csv(OUT / f"b0h_{C}_real_genes.csv.gz", index=False)
    save_sets("real", [{"set_id": 0, "n_contact": gw.size, "median_L": summ["median_L"], **b0h.summarize(de)}],
              [cell_frame(0, gw, fa, fb)])
    W.log(TAG, f"real: {json.dumps({k: v for k, v in summ.items() if k != 'historical'})} hist {summ['historical']}")
real = json.loads(real_path.read_text())
n_obs, med_obs = real["n_gateway"], real["median_L"]

# ------------------------------------------------------------------ (a) pseudo-boundaries
# No +-20% acceptance filter (infeasible for serum); depth matched by binomial thinning of the
# null contact cells to the observed set's library-size quantiles (primary). Unthinned T kept as a sensitivity.
L_obs = L[np.flatnonzero(np.load(W.HIST_REF[C] / "is_gateway.npy"))]
if "a" in args.stages:
    pops = W.population_index(tab, C)
    names = list(pops)
    rows, cells_ = [], []
    t0 = time.time()
    for j in range(N_A):
        pname = names[j % len(names)]
        pnum = int(pname[1:])
        seed = SEEDS["a"][C] + 1000 * pnum + j
        pbs, info = nulls.hyperplane_pseudo_boundaries(Z, pops[pname], n_obs, 1, seed=seed, max_flank=5000)
        pb = pbs[0]
        tgt = W.thin_targets(L[pb.contact], L_obs)
        de = b0h.run_sets(store, L, G, pb.contact, pb.flank_a, pb.flank_b, thin=(tgt, seed + 7))
        de_raw = b0h.run_sets(store, L, G, pb.contact, pb.flank_a, pb.flank_b)
        s = b0h.summarize(de)
        s_raw = {f"{k}_unthinned": v for k, v in b0h.summarize(de_raw).items()}
        rows.append({"set_id": j, "population": pname, "seed": seed, "n_contact": pb.contact.size,
                     "n_flank_a": pb.flank_a.size, "n_flank_b": pb.flank_b.size, "median_L_unthinned": float(np.median(L[pb.contact])),
                     "median_L_target": float(np.median(tgt)), "quantile": pb.quantile, **s, **s_raw})
        cells_.append(cell_frame(j, pb.contact, pb.flank_a, pb.flank_b))
        if (j + 1) % 20 == 0:
            W.log(TAG, f"(a) {j + 1}/{N_A}; programs {sum(r['program'] for r in rows)} (unthinned {sum(r['program_unthinned'] for r in rows)}); {time.time() - t0:.0f}s")
            save_sets("a", rows, cells_)
    save_sets("a", rows, cells_)

# ------------------------------------------------------------------ (b) non-adjacent pairs
if "b" in args.stages:
    rows, cells_ = [], []
    for pair in W.NONADJ_PAIRS:
        lab = W.pair_labels(tab, pair)
        gw, fa, fb, de, thr = full_pipeline(lab, *pair)
        s = b0h.summarize(de) if de is not None else {"n_genes_tested": 0, "n_bell": 0, "n_valley": 0, "T": 0, "program": False}
        r = {"set_id": len(rows), "pair": f"{pair[0]}|{pair[1]}", "n_A": int((lab == pair[0]).sum()),
             "n_B": int((lab == pair[1]).sum()), "n_contact": gw.size, "n_flank_a": fa.size, "n_flank_b": fb.size,
             "median_L": float(np.median(L[gw])), "threshold": thr, **s}
        rows.append(r)
        cells_.append(cell_frame(r["set_id"], gw, fa, fb))
        if de is not None:
            de.to_csv(OUT / f"b0h_{C}_pair_{pair[0]}_{pair[1]}_genes.csv.gz", index=False)
        W.log(TAG, f"(b) {r}")
    save_sets("b", rows, cells_)

# ------------------------------------------------------------------ (c) remote sets
if "c" in args.stages:
    idx30, _ = score.knn_graph(Z, k=30, n_jobs=3)
    ca, cb = score.neighbor_label_counts(idx30, fine, W.A, W.B)
    s0 = score.s0_score(ca, cb, 30)
    popc = np.flatnonzero(np.isin(fine, [W.A, W.B]))
    cand = nulls.remote_sets(Z, s0, popc, n_obs, n_sets=N_C, seed=SEEDS["c"][C])
    rows, cells_, n_seen = [], [], 0
    for rs in cand:
        n_seen += 1
        med = float(np.median(L[rs]))
        mask = np.zeros(len(tab), bool); mask[rs] = True
        ra, rb = b0h.reference_masks(fine, mask, W.A, W.B)
        fa, fb = np.flatnonzero(ra), np.flatnonzero(rb)
        tgt = W.thin_targets(L[rs], L_obs)
        de = b0h.run_sets(store, L, G, rs, fa, fb, thin=(tgt, SEEDS["c"][C] + n_seen))
        de_raw = b0h.run_sets(store, L, G, rs, fa, fb)
        s = b0h.summarize(de)
        s_raw = {f"{k}_unthinned": v for k, v in b0h.summarize(de_raw).items()}
        comp = pd.Series(fine[rs]).value_counts().to_dict()
        rows.append({"set_id": len(rows), "candidate_rank": n_seen - 1, "n_contact": rs.size, "median_L_unthinned": med,
                     "median_L_target": float(np.median(tgt)), "n_MET": comp.get("MET", 0), "n_IPS": comp.get("IPS", 0), **s, **s_raw})
        cells_.append(cell_frame(len(rows) - 1, rs, np.array([], int), np.array([], int)))
        if len(rows) % 20 == 0:
            W.log(TAG, f"(c) {len(rows)}/{N_C}; programs {sum(r['program'] for r in rows)}")
        if len(rows) >= N_C:
            break
    W.log(TAG, f"(c) {len(rows)} remote sets; pool {int((s0[popc] == 0).sum())} cells")
    save_sets("c", rows, cells_)

# ------------------------------------------------------------------ (d) label permutation within day
if "d" in args.stages:
    rows, cells_ = [], []
    day = tab["day"].to_numpy()
    for r in range(N_D):
        seed = SEEDS["d"][C] + r
        lab = nulls.permute_labels_within(fine, strata=day, among=None, seed=seed)
        gw, fa, fb, de, thr = full_pipeline(lab, W.A, W.B)
        s = b0h.summarize(de)
        rows.append({"set_id": r, "seed": seed, "n_contact": gw.size, "median_L": float(np.median(L[gw])),
                     "threshold": thr, **s})
        cells_.append(cell_frame(r, gw, np.array([], int), np.array([], int)))
        W.log(TAG, f"(d) perm {r}: {rows[-1]}")
    save_sets("d", rows, cells_)
W.log(TAG, "done")
