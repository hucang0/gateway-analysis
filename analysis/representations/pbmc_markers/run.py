#!/usr/bin/env python3
"""PBMC marker task (all arms, incl. the MSE- and Pearson-graph arms) with HVGs selected per thinning draw on the
thinned half A only (Extended Data Fig. 3b; Supplementary Fig. S5; Supplementary Table S1; Methods
"PBMC benchmark").
Driver; stage code in this folder (imports the code of the all-cell HVG analysis, vendored here, unchanged).

Before the first stage: split_truth.py (half A/B split, thinning draws and half-B truth markers, written to the
outputs of the all-cell HVG analysis, P.out("pbmc_markers_allcell_hvg")).
Stages (in order; every process under nice, <= 8 threads in total):
  prepare   fold HVG sets, HVG report, PCA10 per draw                  -> prep.py
  graphs    fold BMI degree, MSE/Pearson dm + 32-NN graphs              -> graphs.py
  train     queue workers: tier 1 (scVI, MI, BMI-scVI), tier 2 (dm)    -> train.py --queue [--tier3]
  analyze   T1/T2 per replicate, arm, resolution (per tier)            -> analyze.py --tier N --loop
  merge     per_replicate_T1T2.csv                                     -> analyze.py --merge
  stats     paired bootstrap CIs, readings, fold vs all-cell           -> stats.py

Usage: python run.py --stage STAGE [--workers 5] [--tier3]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = P.out("pbmc_markers")
PY = P.PYTHON


def sh(args, log=None, wait=True, threads=1):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    cmd = ["nice", PY, *map(str, args)]
    print(" ".join(cmd), flush=True)
    if log:
        f = open(log, "a")
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        return p.wait() if wait else p
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["prepare", "graphs", "train", "analyze", "merge", "stats"])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tier3", action="store_true")
    a = ap.parse_args()
    c = Path(__file__).resolve().parent
    (HERE / "logs").mkdir(parents=True, exist_ok=True)
    if a.stage == "prepare":
        sh([c / "prep.py", "--threads", "2"], log=HERE / "logs/prepare.log", threads=2)
    elif a.stage == "graphs":
        sh([c / "graphs.py", "--threads", "2"], log=HERE / "logs/graphs.log", threads=2)
    elif a.stage == "train":
        extra = ["--tier3"] if a.tier3 else []
        ps = [sh([c / "train.py", "--threads", "1", "--queue", *extra], log=HERE / f"logs/train_worker{w}.log", wait=False)
              for w in range(a.workers)]
        for p in ps:
            p.wait()
    elif a.stage == "analyze":
        tiers = ["1", "2", "3"] if a.tier3 else ["1", "2"]
        for t in tiers:
            sh([c / "analyze.py", "--tier", t, "--loop"], log=HERE / f"logs/analyze_tier{t}.log")
    elif a.stage == "merge":
        sh([c / "analyze.py", "--merge"])
    elif a.stage == "stats":
        sh([c / "stats.py"])
