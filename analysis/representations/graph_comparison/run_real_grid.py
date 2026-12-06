#!/usr/bin/env python
"""Per-arm lambda grid for a real dataset (execution speed-up of run_real.py's 'lambda' stage; same fits, same rule).

  python run_real_grid.py wot_serum Pearson

Seed 0, grid K.LAMBDA_GRID; R0 is recovered from the lambda rows that run_real.py logged (logs/real_<ds>.log,
its saved stdout). The validation split is the one of run_real.py's scVI seed-0 fit because train_arm draws it
from the same seed on the same cells (run_real.py asserts this for its own fits; it is not re-checked here).
Fits already in the log are skipped. Writes real/<ds>_lambda_<arm>.json and latents/<ds>/lambda_grid/*.
Then `merge_lambda.py` assembles real/<ds>_lambda.json from per-arm files and run_real.py log lines.
WOT serum only.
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
ap.add_argument("arm", choices=["BMI", "MSE", "Pearson"])
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--lams", type=float, nargs="*", default=None)
args = ap.parse_args()
K.set_threads(args.threads)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import graphs as gr  # noqa: E402

DS, ARM = args.dataset, args.arm
assert DS == "wot_serum", "only used for WOT"
base = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
VAE, EMB = str(base / "data/prepared/traj_hvg_serum.h5ad"), str(base / "outputs/wot_serum/trained/embeddings.h5ad")
import h5py  # noqa: E402
from anndata.io import read_elem  # noqa: E402

with h5py.File(EMB, "r") as f:
    o = read_elem(f["obs"])
obs = pd.DataFrame({"label": o["wot_fine"].astype(str).replace("", "unlabeled").to_numpy()}, index=o.index)
assert np.array_equal(gr.read_obs_names(VAE), obs.index.to_numpy())
adata = K.make_adata(gr.read_counts_rows(VAE), obs, gr.read_var_names(VAE))
PROF = K.ATLAS_PROFILE
LDIR = K.STEP / "latents" / DS
z = np.load(K.STEP / "graphs" / f"{DS}_{ARM}.npz")
idx, w = z["idx"], z["w"]

# R0 (scVI seed 0, same seed and split) from run_real.py's log: each logged row gives R / (1 + dR) = R0
rows_log = []
for line in (K.STEP / "logs" / f"real_{DS}.log").read_text().splitlines():
    if line.startswith(f"[{DS}] {{"):
        rows_log.append(json.loads(line.split("] ", 1)[1]))
R0 = float(np.median([r["R"] / (1 + r["dR"]) for r in rows_log]))
tag = "" if not args.lams else "_l" + "_".join(str(int(x)) for x in args.lams)
out = K.STEP / "real" / f"{DS}_lambda_{ARM}{tag}.json"
res = json.loads(out.read_text()) if out.exists() else {"dataset": DS, "arm": ARM, "R0": R0, "rows": []}
done = {r["lam"] for r in res["rows"]} | {r["lam"] for r in rows_log if r["arm"] == ARM}
for lam in (args.lams or K.LAMBDA_GRID):
    if lam in done:
        continue
    fit = K.train_arm(adata, idx, w, lam, 0, PROF, batch_key=None)
    P = gr.neighbor_preservation(fit["Z"], idx, w)
    r = dict(arm=ARM, lam=lam, R=fit["R"], dR=(fit["R"] - R0) / R0, P=P, epochs=fit["epochs"], fit_s=fit["fit_s"],
             worker="run_real_grid.py")
    res["rows"].append(r)
    K.save_latent(LDIR / "lambda_grid" / f"{ARM}_lam{int(lam)}_seed0.npz", fit["Z"], obs.index,
                  {"dataset": DS, "arm": ARM, "lambda": lam, "seed": 0, **r})
    out.write_text(json.dumps(res, indent=2))
    print(f"[{DS}] {json.dumps(r)}", flush=True)
print("done", flush=True)
