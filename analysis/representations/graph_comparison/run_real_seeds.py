#!/usr/bin/env python
"""Side worker for run_real.py (execution speed-up only; identical training call and outputs).

  python run_real_seeds.py wot_serum scVI:0 BMI:100 --seeds 1 2

Trains the given arm at the given lambda for each seed if latents/<ds>/<arm>_seed<s>.npz does not exist yet,
using the cached graphs and the same profile as run_real.py. For a graph arm the lambda given on the command line
must be the lambda* selected by the lambda rule (real/<ds>_lambda.json); this script does not check it.
Writes the latents and real/<ds>_runs_extra.json.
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
ap.add_argument("dataset", choices=["wot_serum", "gastrulation_aps_de"])
ap.add_argument("arms", nargs="+")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
K.set_threads(args.threads)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import graphs as gr  # noqa: E402

DS = args.dataset
if DS == "wot_serum":
    base = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
    VAE, EMB, LABEL_KEY, BATCH_KEY = str(base / "data/prepared/traj_hvg_serum.h5ad"), str(base / "outputs/wot_serum/trained/embeddings.h5ad"), "wot_fine", None
else:
    gb = P.original("original/bmi_paper/exp/gastrulation/results")
    VAE, EMB, LABEL_KEY, BATCH_KEY = str(gb / "inputs/gastrulation_hvg_4000.h5ad"), str(gb / "gastrulation/trained/embeddings.h5ad"), "celltype_gateway", "sample"
obs = pd.read_csv(K.STEP / "real" / f"{DS}_obs.csv.gz", index_col=0) if (K.STEP / "real" / f"{DS}_obs.csv.gz").exists() else None
names_all = gr.read_obs_names(VAE)
if obs is None:  # WOT: all rows
    import h5py
    from anndata.io import read_elem

    with h5py.File(EMB, "r") as f:
        o = read_elem(f["obs"])
    obs = pd.DataFrame({"label": o[LABEL_KEY].astype(str).replace("", "unlabeled").to_numpy()}, index=o.index)
    if BATCH_KEY:
        obs[BATCH_KEY] = o[BATCH_KEY].astype(str).to_numpy()
row_idx = pd.Index(names_all).get_indexer(obs.index)
assert (row_idx >= 0).all()
rows = None if DS == "wot_serum" else row_idx
Xv = gr.read_counts_rows(VAE, rows)
adata = K.make_adata(Xv, obs, gr.read_var_names(VAE))
PROF = K.ATLAS_PROFILE
LDIR = K.STEP / "latents" / DS
extra = K.STEP / "real" / f"{DS}_runs_extra.json"
runs = json.loads(extra.read_text()) if extra.exists() else {}
for spec in args.arms:
    arm, lam = spec.split(":")
    lam = float(lam)
    g = "BMI" if arm == "scVI" else arm
    z = np.load(K.STEP / "graphs" / f"{DS}_{g}.npz")
    for s in args.seeds:
        p = LDIR / f"{arm}_seed{s}.npz"
        if p.exists():
            continue
        fit = K.train_arm(adata, z["idx"], z["w"], lam, s, PROF, batch_key=BATCH_KEY)
        K.save_latent(p, fit["Z"], obs.index, {"dataset": DS, "n": len(obs), "profile": PROF, "batch_key": BATCH_KEY,
                                               "arm": arm, "lambda": lam, "seed": s, "R": fit["R"], "epochs": fit["epochs"],
                                               "worker": "run_real_seeds.py"})
        runs[f"{arm}_seed{s}"] = dict(R=fit["R"], epochs=fit["epochs"], fit_s=fit["fit_s"], lam=lam)
        extra.write_text(json.dumps(runs, indent=2))
        print(f"[{DS}] {arm} seed{s} lam={lam} R={fit['R']:.3f} epochs={fit['epochs']}", flush=True)
