#!/usr/bin/env python
"""Negative-binomial simulation benchmarks: null scenarios S2-S5 and the S1 grid.

Design (Methods, "Simulations"; Supplementary Note 1):
* Selection counts = the generated counts; test counts = an independent NB redraw of every cell from
  its true mean (primary design). ``--design split`` uses the training and test parts of an NB count
  split (eps = 0.5) instead (the count-split check).
* Representation on the selection counts: PCA (10 components; default), scVI or BMI-scVI (``--arms``).
* Interface test with the locked profile; program test on the test counts (glmGamPoi, tmm_groups offset); boundary-
  level test against 999 depth-matched pseudo-boundaries (sampling stops once 50 null statistics reach
  the observed one, which fixes the decision at alpha = 0.05). A program is reported when the interface test
  passes, p <= 0.05 and at least one gene is called.
* Null scenarios: S2 (smooth continuum), S3 (disconnected populations + 2% doublets; random labels,
  and position labels as a sensitivity variant), S4 (one population split by 2-means, shuffled 50:50
  labels or a random hyperplane), S5a (stress module), S5b (side population).
* S1 grid: n_T in {3, 10, 30, 100, 300} transition cells among 5,000 at amplitudes 0.5, 1.0, 1.5
  (``--extended`` adds reduced capture 25% / 50% and N = 20,000, scenario S7 (pulse centre 0.35 / 0.5 /
  0.65 with 0-20% of bridge labels corrupted; 100 transition cells) and scenario S8 (hubs with three
  or four fates, every progenitor-fate pair tested)).

Replicates: the paper used 200 datasets per null scenario and 30 per S1 setting with PCA (scVI: 200 /
20; BMI-scVI: 50 per null scenario). This script defaults to reduced counts (10 per null scenario,
5 per S1 setting); ``--full`` uses the paper's counts (PCA: several days on 8 CPU cores) and
``--quick`` runs a smoke subset (2 datasets per null scenario; S1 at n_T = 30 and 100, amplitude 1.0,
one dataset each; 99 pseudo-boundaries).
Evaluation seeds start at 101 (development seeds were disjoint).

Expected (paper, PCA): a program in at most 4.5% of datasets in every null scenario; with 100 or more
transition cells, the interface test detects the interface in every dataset, every gateway cell is a transition
cell and 72-99% of peak genes are recovered at a 1.1-2.7% false-discovery rate; with 30 cells the
interface is detected in 13-27% of datasets, with 10 or fewer in none.

Input: none (simulated data). Requires R with glmGamPoi; the scVI and BMI-scVI arms also need torch and
scvi-tools (``environment.yml`` or ``pip install -e .[model]``).

Outputs: ``replicates.csv`` (one row per dataset x arm x labeling x pair; rewritten after every dataset)
and ``summary.json``, whose ``by_setting`` list holds per setting, arm, labeling and pair
``gate1_detection`` (share of datasets in which the interface test passes), ``program_rate`` and, for
the S1 grid, ``gateway_precision``, ``peak_recall`` and ``fdp_when_detected``.

Runtime: default (PCA, 125 datasets) about 2 h 40 min with ``--workers 3 --threads 1``; ``--quick``
about 4 min with 2 workers; ``--full`` several days on 8 CPU cores.

Usage:  python demos/06_simulation_benchmarks.py --out-dir outputs/06_sims [--quick | --full] [--workers 4]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data-dir", default=None, help="unused (simulated data)")
ap.add_argument("--out-dir", default="outputs/06_sims")
ap.add_argument("--arms", default="pca", help="comma list of pca, scvi, bmi")
ap.add_argument("--design", choices=["redraw", "split"], default="redraw")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--full", action="store_true")
ap.add_argument("--extended", action="store_true", help="add reduced capture, N = 20,000, S7 and S8 settings")
ap.add_argument("--null-reps", type=int, default=None)
ap.add_argument("--s1-reps", type=int, default=None)
ap.add_argument("--n-null", type=int, default=None, help="pseudo-boundaries per boundary (default 999; quick 99)")
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--threads", type=int, default=1, help="threads per worker")
ap.add_argument("--seed", type=int, default=101, help="first evaluation seed")
args = ap.parse_args()

from gateway import limit_threads  # noqa: E402

limit_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FULL_REPS = {"pca": (200, 30), "scvi": (200, 20), "bmi": (50, 20)}
OFF_NULL, OFF_SPLIT = 20_000_000, 40_000_000


def configs():
    """Settings as (name, scenario, simulate() keywords, labelings): the null scenarios and the S1 grid
    (with ``--extended``: reduced capture, N = 20,000, S7 and S8)."""
    nulls = [("S2", "S2", {}, ["gen"]), ("S3", "S3", {}, ["random", "position"]),
             ("S4", "S4", {}, ["2means", "shuffled", "hyperplane"]), ("S5a", "S5a", {"n_T": 100}, ["gen"]),
             ("S5b", "S5b", {"n_T": 100}, ["gen"])]
    s1 = []
    nts, amps = ((30, 100), (1.0,)) if args.quick else ((3, 10, 30, 100, 300), (0.5, 1.0, 1.5))
    for nT in nts:
        for amp in amps:
            s1.append((f"S1_N5000_c1_nT{nT}_a{amp}", "S1", {"n_T": nT, "amplitude": amp}, ["gen"]))
    if args.extended and not args.quick:
        for cap in (0.25, 0.5):
            for nT in (30, 100, 300):
                s1.append((f"S1_N5000_c{cap}_nT{nT}_a1.0", "S1", {"n_T": nT, "amplitude": 1.0, "capture": cap}, ["gen"]))
        for nT in (30, 100, 300):
            s1.append((f"S1_N20000_c1_nT{nT}_a1.0", "S1", {"n_T": nT, "amplitude": 1.0, "n_cells": 20000}, ["gen"]))
        for c in (0.35, 0.5, 0.65):
            for noise in (0.0, 0.05, 0.1, 0.2):
                s1.append((f"S7_c{c}_noise{noise}", "S7", {"n_T": 100, "amplitude": 1.0, "pulse_center": c, "label_noise": noise},
                           ["gen"]))
        for nf in (3, 4):
            s1.append((f"S8_fates{nf}", "S8", {"n_fates": nf}, ["gen"]))
    return nulls, s1


def units():
    """One work unit per dataset: (name, scenario, keywords, labelings, arm, seed, family); seeds start at ``--seed``."""
    nulls, s1 = configs()
    out = []
    for arm in args.arms.split(","):
        fn, fs = FULL_REPS[arm]
        rn = fn if args.full else (2 if args.quick else 10)
        rs = fs if args.full else (1 if args.quick else 5)
        rn = args.null_reps or rn
        rs = args.s1_reps or rs
        for name, scen, kw, variants in nulls:
            out += [(name, scen, kw, variants, arm, args.seed + r, "null") for r in range(rn)]
        for name, scen, kw, variants in s1:
            out += [(name, scen, kw, variants, arm, args.seed + r, "S1") for r in range(rs)]
    return out


def representation(arm, X, seed):
    """Representation of the selection counts: PCA (10 components), scVI or BMI-scVI (10 latent dimensions)."""
    from gateway import embed

    if arm == "pca":
        return embed.PCAEmbedding(n_comps=10, seed=seed).fit(X).Z_
    if arm == "scvi":
        return embed.ScviEmbedding(n_latent=10, max_epochs=200, batch_size=512, seed=seed).fit(X).Z_
    if arm == "bmi":
        return embed.bmi_scvi_embedding(X, seed=seed)
    raise ValueError(arm)


def labelings(variants, sim, Z, seed):
    """Annotations to test: the generator's labels (``gen``, S3 ``random``) or labels derived from the
    representation (S3 ``position``, S4 ``2means`` / ``hyperplane``) or shuffled (S4 ``shuffled``)."""
    from gateway import simulate as sm

    out = {}
    for v in variants:
        if v in ("gen", "random"):
            out[v] = sim.labels.copy()
        elif v == "position":  # doublets take the label of the nearer singlet centroid
            dbl = sim.cells["is_doublet"].to_numpy()
            lab = sim.labels.copy().astype(object)
            ca = Z[(~dbl) & (sim.labels == "A")].mean(0)
            cb = Z[(~dbl) & (sim.labels == "B")].mean(0)
            lab[dbl] = np.where(np.linalg.norm(Z[dbl] - ca, axis=1) <= np.linalg.norm(Z[dbl] - cb, axis=1), "A", "B")
            out[v] = lab.astype(str)
        elif v == "2means":
            out[v] = sm.two_means_labels(Z, seed=seed)
        elif v == "shuffled":
            out[v] = sm.shuffle_labels(sim.labels, 0.5, seed=seed)
        elif v == "hyperplane":
            out[v] = sm.hyperplane_labels(Z, seed=seed)
    return out


def run_unit(u):
    """Simulate one dataset, build the representation and run both stages for every labeling and pair."""
    name, scen, kw, variants, arm, seed, family = u
    limit_threads(args.threads)
    from gateway import gate1, simulate, split, workflow

    t0 = time.time()
    sim = simulate.simulate(scen, seed=seed, **kw)
    # selection counts (representation and interface test) and test counts (program test)
    if args.design == "split":
        Xsel, Xte = split.nb_countsplit(sim.counts, eps=0.5, theta=split.estimate_theta(sim.counts), seed=seed + OFF_SPLIT)
    else:
        Xsel, Xte = sim.counts, simulate.heldout_counts(sim, seed)
    Z = representation(arm, Xsel, seed)
    lib_sel = np.asarray(Xsel.sum(axis=1)).ravel()
    genes = sim.genes["gene"].to_numpy()
    # truth: simulated doublets for S3 (generator name N2), transition cells otherwise
    truth = sim.cells["is_doublet"].to_numpy() if sim.scenario == "N2" else sim.cells["is_interface"].to_numpy()
    rows = []
    n_null = args.n_null or (99 if args.quick else 999)
    for (v, lab), (a, b) in ((vl, ab) for vl in labelings(variants, sim, Z, seed).items() for ab in sim.pairs):
        # localization p is recorded only (199 relabelings); run_pair adds another 20,000,000 to the seed for the
        # pseudo-boundaries; stop_exceed=50 stops the null sampling once the decision at 0.05 is fixed
        res = workflow.run_pair(Z, lab, a, b, Xte, genes, lib_select=lib_sel, n_null=n_null, localization_perm=199,
                                seed=seed + OFF_NULL, stop_exceed=50, n_jobs=args.threads)
        g1 = res["gate1"]
        row = {"config": name, "scenario": scen, "family": family, "arm": arm, "seed": seed, "labeling": v, "pair": f"{a}|{b}",
               "design": args.design, "gate1_passed": g1.passed, "n_gateway": g1.n_gateway, "J": g1.coherence["J"]}
        if truth.any() and sim.scenario == "N2":  # S3: share of simulated doublets among the gateway cells
            row["frac_doublet_in_gateway"] = float(truth[g1.gateway_cells].mean()) if g1.n_gateway else np.nan
        elif truth.any():
            tp = int(truth[g1.gateway_cells].sum())
            row.update(gateway_precision=tp / g1.n_gateway if g1.n_gateway else np.nan, cell_recall=tp / int(truth.sum()))
        if g1.passed:
            rec = simulate.gene_recall(res["called"], sim.genes)
            bt = res["boundary"]
            row.update(rec)
            row.update(T=bt["T_obs"], p_boundary=bt["p_boundary"], n_null=bt["n_null"], localization_p=res["localization"]["p"])
            row["program"] = bool(np.isfinite(bt["p_boundary"]) and bt["p_boundary"] <= 0.05 and rec["n_bell"] + rec["n_valley"] > 0)
        else:
            row.update(program=False, peak_recall=0.0 if family == "S1" else np.nan)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
    return rows


def summarize(R: pd.DataFrame) -> list:
    """Per setting, arm, labeling and pair: detection and program rates; precision, recall and FDP for the S1 grid."""
    out = []
    for (cfg, arm, lab, pair), g in R.groupby(["config", "arm", "labeling", "pair"], sort=False):
        d = {"config": cfg, "arm": arm, "labeling": lab, "pair": pair, "n_datasets": int(len(g)), "gate1_detection": float(g["gate1_passed"].mean()),
             "program_rate": float(g["program"].mean())}
        if g["family"].iat[0] == "S1":
            gp = g[g["gate1_passed"]]
            d.update(gateway_precision=float(gp["gateway_precision"].mean()) if len(gp) else None,
                     peak_recall=float(g["peak_recall"].fillna(0).mean()),
                     fdp_when_detected=float(gp["fdp"].mean()) if len(gp) and "fdp" in gp else None)
        out.append(d)
    return out


def main():
    """Run all datasets in a process pool and write ``replicates.csv`` and ``summary.json``."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from gateway._r import r_available
    from gateway.io import write_json

    if not r_available(("glmGamPoi",)):
        sys.exit("R with glmGamPoi is required (set GATEWAY_RSCRIPT if Rscript is not on PATH)")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = units()
    print(f"{len(todo)} datasets, {args.workers} workers", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_unit, u): u for u in todo}
        for k, f in enumerate(as_completed(futs)):
            rows.extend(f.result())
            u = futs[f]
            print(f"{k + 1}/{len(todo)} {u[0]} {u[4]} seed {u[5]} ({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(out / "replicates.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(out / "replicates.csv", index=False)
    summary = {"design": args.design, "arms": args.arms, "mode": "full" if args.full else ("quick" if args.quick else "reduced"),
               "runtime_s": round(time.time() - t0, 1), "by_setting": summarize(R)}
    write_json(out / "summary.json", summary)
    print(pd.DataFrame(summary["by_setting"]).to_string(index=False))


if __name__ == "__main__":
    main()
