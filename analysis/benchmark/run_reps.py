#!/usr/bin/env python
"""Benchmark against reference methods, process A: count split + representations for every simulated dataset (GPU).

For each dataset (replicate-major order): simulate, NB count split (eps from config/split_choice.yaml), then
  pca_full, pca_tr                      (_lib.core.embed.PCAEmbedding(10))
  scvi_tr                               (scVI settings of the interface-test calibration)
  bmi_tr  (tau_UMI from split_choice)   (BMI-scVI settings of the split choice)
  bmi_full (tau_UMI = 2, as in the original atlas models)
Saves sims/reps/<id>.npz and the split folds in the scratch cache.

Usage: python run_reps.py   (environment: BENCH_THREADS, BENCH_ONLY = comma-separated dataset ids)
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib.core import limit_threads  # noqa: E402

limit_threads(int(os.environ.get("BENCH_THREADS", "1")))
import logging  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import benchlib as K  # noqa: E402

warnings.filterwarnings("ignore")
for lg in ("lightning", "lightning.pytorch", "scvi", "lightning.fabric"):
    logging.getLogger(lg).setLevel(logging.ERROR)


def main():
    eps, tau = K.load_split_choice(wait=True)
    print(f"[A] split choice eps={eps} tau_umi={tau}", flush=True)
    jobs = [(ci, r) for r in range(K.N_REP) for ci in range(len(K.CONFIGS))]
    only = os.environ.get("BENCH_ONLY")
    if only:
        jobs = [j for j in jobs if K.ds_id(*j) in only.split(",")]
    for ci, r in jobs:
        out = K.reps_path(ci, r)
        if out.exists():
            continue
        t0 = time.time()
        d, seed = K.make_dataset(ci, r)
        Xtr, Xte, _theta = K.split_dataset(d, seed, eps)
        K.save_split(ci, r, Xtr, Xte)
        reps, info = {}, {}
        reps["pca_full"] = K.pca_rep(d.counts)
        reps["pca_tr"] = K.pca_rep(Xtr)
        reps["scvi_tr"], info["scvi_tr"] = K.train_scvi(Xtr, seed)
        reps["bmi_tr"], info["bmi_tr"] = K.train_bmi_scvi(Xtr, tau, seed)
        reps["bmi_full"], info["bmi_full"] = K.train_bmi_scvi(d.counts, 2, seed)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **reps, info=np.array(repr(info)), eps=eps, tau=tau, seed=seed)
        os.replace(tmp, out)
        print(f"[A] {K.ds_id(ci, r)} done in {time.time() - t0:.0f}s {info}", flush=True)


if __name__ == "__main__":
    main()
