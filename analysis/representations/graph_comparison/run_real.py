#!/usr/bin/env python
"""Real-data arms of the controlled graph comparison (WOT serum MET-iPSC, gastrulation APS-DE; Extended Data
Fig. 5, figS4_graph_comparison.py).

  python run_real.py wot_serum            # graphs -> lambda search (seed 0) -> seeds 1,2 -> PCA
  python run_real.py gastrulation_aps_de

Arms: PCA, scVI (lambda 0), BMI, MSE, Pearson; 3 training seeds (0, 1, 2) at the selected lambda. The graphs are
built on the full count matrix, the VAE is trained on the HVG input of the original BMI-scVI model, with the
training settings graph_arms.ATLAS_PROFILE. Gastrulation is restricted to the stages in which the APS has at least
10 cells (E6.75-E7.5), with sample as batch key.

Inputs: archive (traj_hvg/traj_full and the embedding of WOT serum; gastrulation_hvg_4000, gastrulation_full and
the embedding of gastrulation). Requires sim_levels.yaml (freeze_levels.py). Outputs in work_dir/graph_comparison/:
graphs/<ds>_<arm>.npz, real/<ds>_graph_info.json, real/<ds>_lambda.json, real/<ds>_runs.json,
real/<ds>_obs.csv.gz (labels for evaluate.py and v2_gate_eval.py), latents/<ds>/.

For WOT serum the lambda stage of the original run was split over run_real_grid.py workers and assembled by
merge_lambda.py, and seeds 1 and 2 were partly trained by run_real_seeds.py; the fits are the same calls.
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
import graph_arms as K  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["wot_serum", "gastrulation_aps_de"])
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--stages", nargs="*", default=["graphs", "lambda", "seeds", "pca"])
args = ap.parse_args()
K.set_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from _lib.core import graphs as gr  # noqa: E402

assert yaml.safe_load((K.STEP / "sim_levels.yaml").read_text()).get("frozen") is True, "freeze sim_levels.yaml first"
DS = args.dataset
GDIR = K.STEP / "graphs"
LDIR = K.STEP / "latents" / DS
OUT = K.STEP / "real"
for p in (GDIR, LDIR, OUT):
    p.mkdir(parents=True, exist_ok=True)
GRAPH_ARMS = ["BMI", "MSE", "Pearson"]
SEEDS = [0, 1, 2]

if DS == "wot_serum":
    base = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
    VAE = str(base / "data/prepared/traj_hvg_serum.h5ad")
    FULL = str(base / "data/prepared/traj_full_serum.h5ad")
    EMB = str(base / "outputs/wot_serum/trained/embeddings.h5ad")
    LABEL_KEY, BATCH_KEY, A, B = "wot_fine", None, "MET", "IPS"
    rows = None
else:
    gb = P.original("original/bmi_paper/exp/gastrulation/results")
    VAE = str(gb / "inputs/gastrulation_hvg_4000.h5ad")
    FULL = str(gb / "inputs/gastrulation_full.h5ad")
    EMB = str(gb / "gastrulation/trained/embeddings.h5ad")
    LABEL_KEY, BATCH_KEY, A, B = "celltype_gateway", "sample", "Anterior Primitive Streak", "Def. endoderm"
    rows = "stage"
PROF = K.ATLAS_PROFILE


def read_obs(path):
    import h5py
    from anndata.io import read_elem

    with h5py.File(path, "r") as f:
        return read_elem(f["obs"])


obs_emb = read_obs(EMB)
if rows == "stage":
    aps = obs_emb[LABEL_KEY].astype(str) == A
    st_counts = obs_emb.loc[aps, "stage"].astype(str).value_counts()
    stages = sorted(st_counts[st_counts >= 10].index.tolist())
    assert stages == ["E6.75", "E7.0", "E7.25", "E7.5"], stages
    row_idx = np.flatnonzero(obs_emb["stage"].astype(str).isin(stages).to_numpy())
else:
    stages = None
    row_idx = np.arange(obs_emb.shape[0])
obs = obs_emb.iloc[row_idx].copy()
obs["label"] = obs[LABEL_KEY].astype(str).replace("", "unlabeled")
assert np.array_equal(gr.read_obs_names(VAE)[row_idx], obs.index.to_numpy())
assert np.array_equal(gr.read_obs_names(FULL)[row_idx], obs.index.to_numpy())
obs_small = pd.DataFrame({"label": obs["label"].to_numpy()}, index=obs.index)
if BATCH_KEY:
    obs_small[BATCH_KEY] = obs[BATCH_KEY].astype(str).to_numpy()
n = len(row_idx)
print(f"[{DS}] n={n} stages={stages} A={int((obs.label == A).sum())} B={int((obs.label == B).sum())} B/N={PROF['batch_size']/n:.4f}", flush=True)


def gpath(arm):
    return GDIR / f"{DS}_{arm}.npz"


def load_graph(arm):
    z = np.load(gpath(arm), allow_pickle=False)
    return z["idx"], z["w"]


# ----------------------------------------------------------------------------- graphs
if "graphs" in args.stages:
    t0 = time.time()
    need = [a for a in GRAPH_ARMS if not gpath(a).exists()]
    info_path = OUT / f"{DS}_graph_info.json"
    if need or not info_path.exists():
        Xf = gr.read_counts_rows(FULL, None if rows is None else row_idx)
        print(f"[{DS}] full counts {Xf.shape} ({time.time()-t0:.0f}s)", flush=True)
        if not gpath("BMI").exists():
            cached = GDIR / "wot_serum_bmi_tau2.npz"
            if DS == "wot_serum" and cached.exists():  # identical cells and settings as the audit graph (audit_measure.py)
                z = np.load(cached, allow_pickle=False)
                np.savez_compressed(gpath("BMI"), idx=z["idx"], w=z["w"], gene_mask=z["gene_mask"], report=z["report"])
            else:
                idx, w, rep, gm = gr.bmi_graph(Xf, tau_absolute=1.0, n_neighbors=32, det_lo=0.01, det_hi=0.75,
                                               null_percentile=25.0, n_permutations=50, max_gpu_gb=20.0)
                rep = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in rep.items()}
                np.savez_compressed(gpath("BMI"), idx=idx, w=w, gene_mask=gm, report=json.dumps(rep))
        zb = np.load(gpath("BMI"), allow_pickle=False)
        gm = zb["gene_mask"]
        reps = {"BMI": json.loads(str(zb["report"]))}
        for arm, metric in (("MSE", "mse"), ("Pearson", "pearson")):
            if not gpath(arm).exists():
                F = gr.lognorm_dense(Xf, gm)
                idx, w, rep = gr.continuous_graph(F, metric, k=32)
                del F
                np.savez_compressed(gpath(arm), idx=idx, w=w, gene_mask=gm, report=json.dumps(rep))
            reps[arm] = json.loads(str(np.load(gpath(arm))["report"]))
        info = {}
        G = {a: load_graph(a) for a in GRAPH_ARMS}
        for a in GRAPH_ARMS:
            info[a] = {**reps[a], **gr.graph_summary(*G[a]), "n_genes": int(gm.sum())}
        info["edge_overlap"] = {f"{a}~{b}": gr.edge_overlap(G[a][0], G[b][0])
                                for i, a in enumerate(GRAPH_ARMS) for b in GRAPH_ARMS[i + 1:]}
        info["B_over_N"] = PROF["batch_size"] / n
        info["realised_minibatch_coverage"] = {a: K.minibatch_coverage(n, PROF["batch_size"], *G[a]) for a in GRAPH_ARMS}
        info_path.write_text(json.dumps(info, indent=2, default=float))
        del Xf
        print(f"[{DS}] graphs ready ({time.time()-t0:.0f}s) {json.dumps(info['edge_overlap'])}", flush=True)

Xv = gr.read_counts_rows(VAE, None if rows is None else row_idx)
var_v = gr.read_var_names(VAE)
adata = K.make_adata(Xv, obs_small, var_v)
G = {a: load_graph(a) for a in GRAPH_ARMS}
meta_common = {"dataset": DS, "n": n, "profile": PROF, "batch_key": BATCH_KEY}


def lat_path(arm, seed, lam=None):
    if lam is not None:
        return LDIR / "lambda_grid" / f"{arm}_lam{int(lam)}_seed{seed}.npz"
    return LDIR / f"{arm}_seed{seed}.npz"


# ----------------------------------------------------------------------------- lambda search (seed 0)
sel_path = OUT / f"{DS}_lambda.json"
if "lambda" in args.stages and not sel_path.exists():
    res = {"dataset": DS, "grid": K.LAMBDA_GRID, "budget": K.BUDGET, "fits": []}
    base = K.train_arm(adata, G["BMI"][0], G["BMI"][1], 0.0, 0, PROF, batch_key=BATCH_KEY)
    K.save_latent(lat_path("scVI", 0), base["Z"], obs.index, {**meta_common, "arm": "scVI", "lambda": 0.0, "seed": 0,
                                                               "R": base["R"], "epochs": base["epochs"]})
    knn0 = gr.latent_knn(base["Z"], 32)
    res["R0"] = base["R"]
    res["scVI_epochs"] = base["epochs"]
    res["P0"] = {a: gr.neighbor_preservation(base["Z"], *G[a], knn=knn0) for a in GRAPH_ARMS}
    print(f"[{DS}] scVI seed0 R={base['R']:.3f} epochs={base['epochs']} P0={res['P0']}", flush=True)
    for a in GRAPH_ARMS:
        rws = []
        for lam in K.LAMBDA_GRID:
            fit = K.train_arm(adata, G[a][0], G[a][1], lam, 0, PROF, batch_key=BATCH_KEY)
            assert np.array_equal(np.sort(fit["val_idx"]), np.sort(base["val_idx"]))
            P = gr.neighbor_preservation(fit["Z"], *G[a])
            r = dict(arm=a, lam=lam, R=fit["R"], dR=(fit["R"] - base["R"]) / base["R"], P=P, epochs=fit["epochs"], fit_s=fit["fit_s"])
            rws.append(r)
            res["fits"].append(r)
            K.save_latent(lat_path(a, 0, lam), fit["Z"], obs.index, {**meta_common, "arm": a, "lambda": lam, "seed": 0, **r})
            print(f"[{DS}] {json.dumps(r)}", flush=True)
        ls, flag = K.select_lambda(rws)
        res.setdefault("lambda_star", {})[a] = ls
        res.setdefault("flagged", {})[a] = flag
        res.setdefault("lambda_star_sensitivity", {})[a] = {str(b): K.select_lambda(rws, b)[0] for b in (0.005, 0.02)}
        # the seed-0 fit at lambda* is the arm's seed-0 latent (identical training call)
        z = np.load(lat_path(a, 0, ls), allow_pickle=False)
        K.save_latent(lat_path(a, 0), z["Z"], obs.index, {**meta_common, "arm": a, "lambda": ls, "seed": 0,
                                                            "source": str(lat_path(a, 0, ls).name)})
    sel_path.write_text(json.dumps(res, indent=2, default=float))
    print(f"[{DS}] lambda* {res['lambda_star']}", flush=True)

# ----------------------------------------------------------------------------- seeds 1, 2
if "seeds" in args.stages:
    sel = json.loads(sel_path.read_text())
    runs = json.loads((OUT / f"{DS}_runs.json").read_text()) if (OUT / f"{DS}_runs.json").exists() else {}
    for s in SEEDS[1:]:
        for a in ["scVI"] + GRAPH_ARMS:
            p = lat_path(a, s)
            if p.exists():
                continue
            lam = 0.0 if a == "scVI" else sel["lambda_star"][a]
            gidx, gw = G["BMI"] if a == "scVI" else G[a]
            fit = K.train_arm(adata, gidx, gw, lam, s, PROF, batch_key=BATCH_KEY)
            K.save_latent(p, fit["Z"], obs.index, {**meta_common, "arm": a, "lambda": lam, "seed": s, "R": fit["R"], "epochs": fit["epochs"]})
            runs[f"{a}_seed{s}"] = dict(R=fit["R"], epochs=fit["epochs"], fit_s=fit["fit_s"], lam=lam)
            (OUT / f"{DS}_runs.json").write_text(json.dumps(runs, indent=2))
            print(f"[{DS}] {a} seed{s} lam={lam} R={fit['R']:.3f} epochs={fit['epochs']}", flush=True)

# ----------------------------------------------------------------------------- PCA
if "pca" in args.stages and not lat_path("PCA", 0).exists():
    Z = K.pca_rep(Xv)
    K.save_latent(lat_path("PCA", 0), Z, obs.index, {**meta_common, "arm": "PCA", "seed": None})
# labels for evaluation
obs_small.to_csv(OUT / f"{DS}_obs.csv.gz")
print(f"[{DS}] done", flush=True)
