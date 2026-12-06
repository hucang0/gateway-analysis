#!/usr/bin/env python
"""Evaluation of the controlled graph comparison (Extended Data Fig. 5; figS4_graph_comparison.py).

Simulations: AUPRC of s0 (k = 30) per arm; paired differences BMI - X with t CIs over replicates;
verdict per regime (primary reps 0-2; secondary reps 0-9 if available). The verdict compares each BMI arm with the
best comparator (scVI, PCA, MSE, Pearson; highest mean AUPRC on the same replicates): "ahead" if the 95% t
interval of the paired difference lies above 0, "behind" if below, otherwise "not resolved".
Real data: neighbour-mixing diagnostics per arm x seed (graph_arms.boundary_diagnostics) and Jaccard overlaps of
the C5 sets between seeds and between arms.

    python evaluate.py [lambda] [sims] [real]     (default: all three)

Outputs (work_dir/graph_comparison/): lambda_search.csv, sim_auprc.csv, sim_auprc_summary.csv,
sim_paired_differences.csv, sim_verdict.csv, real_diagnostics.csv, real_diagnostics_summary.csv,
real_seed_jaccard.csv, real_cross_arm_jaccard.csv.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import graph_arms as K  # noqa: E402

K.set_threads(1)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import graphs as gr  # noqa: E402

S = K.STEP
COMPARATORS = ["scVI", "PCA", "MSE", "Pearson"]
BMI_ARMS = {"P1": ["BMI", "BMI_tau1"], "ED": ["BMI", "BMI_tau1"], "REV": ["BMI", "BMI_tau1"]}
PRIMARY_BMI = {"P1": ["BMI"], "ED": ["BMI", "BMI_tau1"], "REV": ["BMI"]}


def sims():
    """AUPRC table, paired differences and verdicts of the simulation replicates (sims/eval_*_rep*.json)."""
    rows = []
    for f in sorted((S / "sims").glob("eval_*_rep*.json")):
        d = json.loads(f.read_text())
        for arm, v in d["arms"].items():
            rows.append(dict(regime=d["regime"], rep=d["rep"], arm=arm, auprc=v["auprc_s0"],
                             mean_s0_truth=v["mean_s0_truth"], mean_s0_other=v["mean_s0_other"],
                             lam=d["lambda_star"].get(arm, 0.0) if arm not in ("PCA",) else None,
                             epochs=v.get("epochs"), R=v.get("R")))
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(S / "sim_auprc.csv", index=False)
    wide = df.pivot_table(index=["regime", "rep"], columns="arm", values="auprc")
    paired, verdict = [], []
    for regime in ["P1", "ED", "REV"]:
        if regime not in wide.index.get_level_values(0):
            continue
        W = wide.loc[regime]
        for label, reps in (("primary_reps0-2", [0, 1, 2]), ("secondary_reps0-9", list(range(10)))):
            Wr = W.loc[[r for r in reps if r in W.index]].dropna()
            if label.startswith("secondary") and len(Wr) < 10:
                continue
            if len(Wr) < len(reps):
                continue
            means = Wr.mean()
            best = means[COMPARATORS].idxmax()
            for bmi in BMI_ARMS[regime]:
                for X in COMPARATORS + [b for b in BMI_ARMS[regime] if b != bmi]:
                    m, lo, hi, npos, n = K.tci(Wr[bmi] - Wr[X])
                    paired.append(dict(regime=regime, set=label, arm=bmi, vs=X, is_best_comparator=X == best,
                                       mean_diff=m, ci_lo=lo, ci_hi=hi, n_pos=npos, n=n,
                                       mean_arm=float(means[bmi]), mean_vs=float(means[X])))
                m, lo, hi, npos, n = K.tci(Wr[bmi] - Wr[best])
                v = "ahead" if lo > 0 else ("behind" if hi < 0 else "not resolved")
                verdict.append(dict(regime=regime, set=label, bmi_arm=bmi, primary_bmi_arm=bmi in PRIMARY_BMI[regime],
                                    best_comparator=best, auprc_bmi=float(means[bmi]), auprc_best=float(means[best]),
                                    mean_diff=m, ci_lo=lo, ci_hi=hi, n_pos=npos, n=n, verdict=v))
            # all arms summary
            for a in Wr.columns:
                pass
    pd.DataFrame(paired).to_csv(S / "sim_paired_differences.csv", index=False)
    pd.DataFrame(verdict).to_csv(S / "sim_verdict.csv", index=False)
    summ = df.groupby(["regime", "arm"])["auprc"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    summ.to_csv(S / "sim_auprc_summary.csv", index=False)
    print(pd.DataFrame(verdict).to_string())


def lambda_tables():
    """One row per lambda-grid fit of the simulations and real data, with the selected lambda* and its sensitivity."""
    rows = []
    for f in sorted((S / "sims").glob("lambda_*.json")) + sorted((S / "real").glob("*_lambda.json")):
        d = json.loads(f.read_text())
        ds = d.get("regime") or d.get("dataset")
        for r in d["fits"]:
            rows.append(dict(dataset=ds, arm=r["arm"], lam=r["lam"], R=r["R"], dR=r["dR"], P=r["P"], epochs=r["epochs"],
                             selected=d["lambda_star"][r["arm"]] == r["lam"], P_scVI=d["P0"][r["arm"]], R0=d["R0"],
                             lam_star_budget_0p5=d["lambda_star_sensitivity"][r["arm"]]["0.005"],
                             lam_star_budget_2=d["lambda_star_sensitivity"][r["arm"]]["0.02"],
                             flagged=d["flagged"][r["arm"]]))
    if rows:
        pd.DataFrame(rows).to_csv(S / "lambda_search.csv", index=False)


_GRAPHS = {}


def latent_contrast(Z, ds):
    """Post hoc, descriptive diagnostic: latent scale and scale-free graph contrast
    = mean squared distance to graph neighbours / mean squared distance between random pairs."""
    rng = np.random.default_rng(0)
    n = Z.shape[0]
    a, b = rng.integers(0, n, 200000), rng.integers(0, n, 200000)
    d_rand = float(np.mean(((Z[a] - Z[b]) ** 2).sum(1)))
    out = {"latent_mean_sq_pair_dist": d_rand}
    for g in ("BMI", "MSE", "Pearson"):
        if (ds, g) not in _GRAPHS:
            zz = np.load(S / "graphs" / f"{ds}_{g}.npz")
            _GRAPHS[(ds, g)] = (zz["idx"], zz["w"])
        idx, w = _GRAPHS[(ds, g)]
        i = rng.integers(0, n, 50000)
        j = rng.integers(0, idx.shape[1], 50000)
        ok = w[i, j] > 0
        nb = idx[i[ok], j[ok]]
        out[f"graph_contrast_{g}"] = float(np.mean(((Z[i[ok]] - Z[nb]) ** 2).sum(1)) / d_rand)
    return out


def real():
    """Diagnostics of every real-data latent (latents/<dataset>/<arm>_seed<s>.npz), cached per latent."""
    rows, sets = [], {}
    for ds, A, B, bk in (("wot_serum", "MET", "IPS", None),
                         ("gastrulation_aps_de", "Anterior Primitive Streak", "Def. endoderm", "sample")):
        op = S / "real" / f"{ds}_obs.csv.gz"
        if not op.exists():
            continue
        obs = pd.read_csv(op, index_col=0)
        labels = obs["label"].astype(str).to_numpy()
        batches = obs[bk].astype(str).to_numpy() if bk else None
        for p in sorted((S / "latents" / ds).glob("*_seed*.npz")):
            arm, seed = p.stem.rsplit("_seed", 1)
            cache = S / "real" / "diag_cache" / f"{ds}_{arm}_seed{seed}.json"
            cache.parent.mkdir(exist_ok=True)
            if cache.exists():
                c = json.loads(cache.read_text())
                rows.append(c["row"])
                sets[(ds, arm, int(seed))] = np.asarray(c["C5"], dtype=np.int64)
                continue
            z = np.load(p, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            knn, _ = K.gpu_knn(z["Z"], 30)
            d, C5 = K.boundary_diagnostics(knn, labels, A, B, batches)
            d.update(latent_contrast(z["Z"], ds))
            row = dict(dataset=ds, arm=arm, seed=int(seed), lam=meta.get("lambda"), **d)
            rows.append(row)
            sets[(ds, arm, int(seed))] = np.flatnonzero(C5)
            cache.write_text(json.dumps({"row": row, "C5": np.flatnonzero(C5).tolist()}, default=float))
    if not rows:
        return
    df = pd.DataFrame(rows)

    def jac(a, b):
        a, b = set(a), set(b)
        return len(a & b) / len(a | b) if (a | b) else float("nan")

    seedj, armj = [], []
    for (ds, arm, s) in sets:
        pass
    for ds in df.dataset.unique():
        for arm in df[df.dataset == ds].arm.unique():
            ss = sorted(s for (d, a, s) in sets if d == ds and a == arm)
            for s1, s2 in combinations(ss, 2):
                seedj.append(dict(dataset=ds, arm=arm, s1=s1, s2=s2, jaccard_C5=jac(sets[(ds, arm, s1)], sets[(ds, arm, s2)])))
            for s in ss:
                if (ds, "BMI", s) in sets and arm != "BMI":
                    armj.append(dict(dataset=ds, arm=arm, seed=s, jaccard_C5_vs_BMI=jac(sets[(ds, arm, s)], sets[(ds, "BMI", s)])))
                # PCA has one deterministic latent (seed 0); compare it with each BMI seed
                if arm != "BMI" and arm == "PCA":
                    for s2 in (0, 1, 2):
                        if (ds, "BMI", s2) in sets:
                            armj.append(dict(dataset=ds, arm="PCA", seed=s2, jaccard_C5_vs_BMI=jac(sets[(ds, "PCA", 0)], sets[(ds, "BMI", s2)])))
    df.to_csv(S / "real_diagnostics.csv", index=False)
    pd.DataFrame(seedj).to_csv(S / "real_seed_jaccard.csv", index=False)
    pd.DataFrame(armj).drop_duplicates().to_csv(S / "real_cross_arm_jaccard.csv", index=False)
    agg = df.groupby(["dataset", "arm"]).agg(["mean", "std"]).drop(columns=["seed"], level=0, errors="ignore")
    agg.to_csv(S / "real_diagnostics_summary.csv")
    print(df.to_string())


if __name__ == "__main__":
    what = sys.argv[1:] or ["lambda", "sims", "real"]
    if "lambda" in what:
        lambda_tables()
    if "sims" in what:
        sims()
    if "real" in what:
        real()
