#!/usr/bin/env python
"""Simulations of the controlled graph comparison (Extended Data Fig. 5; figS4_graph_comparison.py).

  python run_sims.py --regime ED --stage lambda          # dev replicate (sim seed 6999): lambda search per graph arm
  python run_sims.py --regime ED --stage eval --reps 0 1 2   # sim seed 7000+r, training seed r

Graph arms in simulations: BMI (tau_UMI 2), BMI_tau1 (tau_UMI 1), MSE, Pearson. Plus scVI (lambda 0) and PCA.
The lambda of each graph arm is chosen once per regime on a separate development replicate (seed 6999) and then
used unchanged on the evaluation replicates. Readout: AUPRC of the unsmoothed score s0 = min(n_A, n_B)/k (k = 30)
against the true transition cells.

Requires sim_levels.yaml (freeze_levels.py). Outputs in work_dir/graph_comparison/: sims/lambda_<regime>.json,
sims/eval_<regime>_rep<r>.json, latents/sim_<regime>/rep<r>_<arm>.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import graph_arms as K  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--regime", required=True, choices=["P1", "ED", "REV"])
ap.add_argument("--stage", required=True, choices=["lambda", "eval"])
ap.add_argument("--reps", type=int, nargs="*", default=[0, 1, 2])
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
K.set_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from _lib.core import graphs as gr  # noqa: E402
import simgen  # noqa: E402

LEVELS_PATH = K.STEP / "sim_levels.yaml"
levels = yaml.safe_load(LEVELS_PATH.read_text())
assert levels.get("frozen") is True, "sim_levels.yaml must be frozen before any simulation"
OUT = K.STEP / "sims"
OUT.mkdir(exist_ok=True)
GRAPH_ARMS = ["BMI", "BMI_tau1", "MSE", "Pearson"]


def build_graphs(Y):
    """Neighbour graphs of all graph arms on the counts Y (cells x genes, CSR), k = 32.

    Returns {arm: (idx, w, report, gene_mask)}. MSE and Pearson use the gene set of the BMI graph.
    """
    gs = {}
    # tau_absolute follows _lib/bmi_model (ON = count > tau_absolute), so tau_absolute 1.0 is tau_UMI 2
    for name, tau in (("BMI", 1.0), ("BMI_tau1", 0.0)):
        idx, w, rep, gm = gr.bmi_graph(Y, tau_absolute=tau, n_neighbors=32, det_lo=0.01, det_hi=0.75,
                                       null_percentile=25.0, n_permutations=50, verbose=False)
        gs[name] = (idx, w, {k: (float(v) if isinstance(v, (np.floating, float, int)) and not isinstance(v, bool) else v)
                             for k, v in rep.items()}, gm)
    gm = gs["BMI"][3]
    for name, metric in (("MSE", "mse"), ("Pearson", "pearson")):
        F = gr.lognorm_dense(Y, gm)
        idx, w, rep = gr.continuous_graph(F, metric, k=32)
        gs[name] = (idx, w, rep, gm)
    return gs


def graph_info(gs):
    """Graph reports and summaries per arm, plus the pairwise edge overlap between arms."""
    info = {}
    for name, (idx, w, rep, gm) in gs.items():
        info[name] = {**{k: v for k, v in rep.items() if not isinstance(v, np.ndarray)}, **gr.graph_summary(idx, w),
                      "n_genes": int(gm.sum())}
    names = list(gs)
    info["edge_overlap"] = {f"{a}~{b}": gr.edge_overlap(gs[a][0], gs[b][0]) for i, a in enumerate(names) for b in names[i + 1:]}
    return info


def graph_truth_diag(gs, obs):
    """Descriptive: share of graph neighbours of transition cells that are transition cells (not used for selection)."""
    T = obs["is_transition"].to_numpy()
    return {name: float(np.mean(T[idx[T]])) for name, (idx, w, rep, gm) in gs.items()}


def run_lambda():
    """Lambda search on the development replicate: fit scVI (lambda 0) as reference, then every graph arm over
    K.LAMBDA_GRID, and choose lambda* per arm with K.select_lambda (also at budgets 0.5% and 2% as sensitivity)."""
    seed_sim, seed_train = levels["dev_seed"], 0
    Y, obs, var = simgen.simulate(args.regime, seed_sim, levels)
    gs = build_graphs(Y)
    adata = K.make_adata(Y, obs, var.index)
    res = {"regime": args.regime, "sim_seed": seed_sim, "train_seed": seed_train, "grid": K.LAMBDA_GRID,
           "budget": K.BUDGET, "graphs": graph_info(gs), "fits": []}
    base = K.train_arm(adata, gs["BMI"][0], gs["BMI"][1], 0.0, seed_train, K.SIM_PROFILE)
    knn0 = gr.latent_knn(base["Z"], 32)
    res["R0"] = base["R"]
    res["P0"] = {g: gr.neighbor_preservation(base["Z"], gs[g][0], gs[g][1], knn=knn0) for g in GRAPH_ARMS}
    res["val_idx_sha"] = hash(tuple(base["val_idx"][:50]))
    for g in GRAPH_ARMS:
        rows = []
        for lam in K.LAMBDA_GRID:
            fit = K.train_arm(adata, gs[g][0], gs[g][1], lam, seed_train, K.SIM_PROFILE)
            # same seed, same cells: every fit has the validation split of the reference fit, so dR compares like with like
            assert np.array_equal(np.sort(fit["val_idx"]), np.sort(base["val_idx"]))
            P = gr.neighbor_preservation(fit["Z"], gs[g][0], gs[g][1])
            r = dict(arm=g, lam=lam, R=fit["R"], dR=(fit["R"] - base["R"]) / base["R"], P=P, epochs=fit["epochs"],
                     fit_s=fit["fit_s"])
            rows.append(r)
            res["fits"].append(r)
            print(json.dumps(r), flush=True)
        lam_star, flag = K.select_lambda(rows)
        res.setdefault("lambda_star", {})[g] = lam_star
        res.setdefault("flagged", {})[g] = flag
        res.setdefault("lambda_star_sensitivity", {})[g] = {str(b): K.select_lambda(rows, b)[0] for b in (0.005, 0.02)}
    (OUT / f"lambda_{args.regime}.json").write_text(json.dumps(res, indent=2, default=float))
    print("lambda*", res["lambda_star"], flush=True)


def run_eval(reps):
    """Evaluation replicates r (sim seed 7000 + r, training seed r): train every arm at its lambda*, compute the
    AUPRC of s0 on a k = 30 latent kNN graph and save the latents (read by v2_gate_eval.py)."""
    sel = json.loads((OUT / f"lambda_{args.regime}.json").read_text())
    lam_star = sel["lambda_star"]
    for r in reps:
        out_json = OUT / f"eval_{args.regime}_rep{r}.json"
        if out_json.exists():
            print("skip", out_json, flush=True)
            continue
        Y, obs, var = simgen.simulate(args.regime, 7000 + r, levels)
        truth = obs["is_transition"].to_numpy()
        labels = obs["label"].to_numpy()
        gs = build_graphs(Y)
        adata = K.make_adata(Y, obs, var.index)
        res = {"regime": args.regime, "rep": r, "sim_seed": 7000 + r, "train_seed": r, "lambda_star": lam_star,
               "graphs": graph_info(gs), "graph_T_neighbor_share": graph_truth_diag(gs, obs),
               "coverage": K.minibatch_coverage(Y.shape[0], K.SIM_PROFILE["batch_size"], gs["BMI"][0], gs["BMI"][1]),
               "arms": {}}
        reps_Z = {"PCA": K.pca_rep(Y)}
        fits = {"scVI": K.train_arm(adata, gs["BMI"][0], gs["BMI"][1], 0.0, r, K.SIM_PROFILE)}
        for g in GRAPH_ARMS:
            fits[g] = K.train_arm(adata, gs[g][0], gs[g][1], lam_star[g], r, K.SIM_PROFILE)
        for a, f in fits.items():
            reps_Z[a] = f["Z"]
        for a, Z in reps_Z.items():
            knn = gr.latent_knn(Z, 30)
            s0, cA, cB = K.s0_from_knn(knn, labels, "A", "B")
            row = {"auprc_s0": K.auprc(s0, truth), "n_s0_pos": int((s0 > 0).sum()),
                   "mean_s0_truth": float(s0[truth].mean()), "mean_s0_other": float(s0[~truth].mean())}
            if a in fits:
                row.update(R=fits[a]["R"], epochs=fits[a]["epochs"], fit_s=fits[a]["fit_s"])
            res["arms"][a] = row
            K.save_latent(K.STEP / "latents" / f"sim_{args.regime}" / f"rep{r}_{a}.npz", Z, obs.index,
                          {"regime": args.regime, "rep": r, "arm": a, "lambda": lam_star.get(a, 0.0) if a != "PCA" else None,
                           "sim_seed": 7000 + r, "train_seed": r})
        out_json.write_text(json.dumps(res, indent=2, default=float))
        print(json.dumps({a: v["auprc_s0"] for a, v in res["arms"].items()}), flush=True)


if args.stage == "lambda":
    run_lambda()
else:
    run_eval(args.reps)
