#!/usr/bin/env python
"""scVI (BmiSCVI at lambda 0) on the full atlas, seeds 0-2, with the VAE input and training settings of the
original BMI-scVI model of that atlas (Methods, "BMI-scVI and scVI training"; Supplementary Note 3; Extended Data
Fig. 10).

  python train_full.py <atlas> [--seeds 0 1 2] [--threads 1]

Inputs: archive (HVG input, embedding, training_summary.json; config/datasets.json). Outputs:
work_dir/scvi_vs_bmiscvi/latents/<atlas>/scVI_seed<s>.npz (+ _history.json). For wot_serum, gate1_loc.py and
fate_by_representation use the scVI latents of graph_comparison/run_real.py when these are absent.
One GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("atlas", choices=E.ATLASES)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
E.set_threads(args.threads)

import numpy as np  # noqa: E402

from _lib.core import data  # noqa: E402
from _lib.core import graphs as gr  # noqa: E402

DS = args.atlas
VAE = E.vae_input(DS)
EMB = E.embedding(DS)
prof = E.profile(DS)
names = gr.read_obs_names(str(VAE))
assert np.array_equal(names, gr.read_obs_names(str(EMB))), "cell order differs from the frozen embedding"
var = gr.read_var_names(str(VAE))
batch = data.read_obs_column(str(VAE), prof["batch_key"]).astype(str) if prof["batch_key"] else None
LDIR = E.STEP / "latents" / DS
for s in args.seeds:
    out = LDIR / f"scVI_seed{s}.npz"
    if out.exists():
        E.log(f"{DS} seed {s}: exists, skipped")
        continue
    X = gr.read_counts_rows(str(VAE), None)
    E.log(f"{DS} seed {s}: input {X.shape}, nnz {X.nnz}, profile {prof}")
    fit = E.train_scvi(X, var, batch, prof, s)
    del X
    meta = {"dataset": DS, "n": int(len(names)), "arm": "scVI", "lambda": 0.0, "seed": s, "profile": prof,
            "vae_input": str(VAE.relative_to(P.ORIGINAL_ROOT)), "vae_input_layer": "counts", "epochs": fit["epochs"],
            "fit_s": fit["fit_s"], "R_heldout_nll_posterior_mean": fit["R"], "export": "module.eval(); posterior mean",
            "worker": "train_full.py"}
    E.save_latent(out, fit["Z"], names, meta)
    (LDIR / f"scVI_seed{s}_history.json").write_text(json.dumps(fit["history"]))
    E.log(f"{DS} seed {s}: done, epochs {fit['epochs']}, fit {fit['fit_s']:.0f}s, R {fit['R']:.3f}, "
          f"latent SD {np.round(fit['Z'].std(0), 3).tolist()}")
