#!/usr/bin/env python3
"""PBMC held-out marker task with HVGs selected per thinning draw on the thinned half A only: PCA (10 components),
scVI, BMI-scVI and the MSE- and Pearson-graph arms (Extended Data Fig. 7b; Extended Data Fig. 8c-g, drawn by
supplement/figures/figS5_pbmc_metrics.py; result table R1; Methods "PBMC benchmark" and "Comparison of neighbor
graphs"). Driver; the stage code is in this folder.

Design. PBMC cells are split into halves A and B, stratified by cell type. The CD8 T cells of half A are thinned to
10% (keep010) or 5% (keep005), five thinning draws per level; every representation is fitted on the thinned half A
(five training seeds per draw, 25 replicates per level). Two read-outs per replicate, arm and Leiden resolution:
  T1  F1 of the CD8-matched cluster against the CD8 labels (cluster with maximal F1; common.matched_cluster);
  T2  overlap of the matched cluster's top 50 Wilcoxon markers (half A) with the top 50 CD8 markers of half B
      (truth_markers_halfB.csv), divided by 50 ("held-out marker F1").
The MSE- and Pearson-graph arms train the BMI-scVI model with the BMI matrix replaced by an MSE or Pearson similarity
graph on the same genes (dm: each cell keeps as many partners as it has in the BMI matrix of the draw; k32: 32 nearest
neighbours). The primary comparison is T2 of BMI-scVI minus scVI at resolution 1.0, paired bootstrap over the 25
replicates.

Two HVG versions share this folder. The "all-cell HVG" version (common.py, config_allcell.yaml, and the graph-arm
modules graph_common.py, build_graphs.py, scoring.py, paired_stats.py, config_graphs.yaml) trained on the stored
2,000 HVGs, which were selected on all cells of both halves. The reported "fold-HVG" version (lib.py, config.yaml)
selects the HVGs on the thinned half A of each draw, so that no half-B counts enter training; it reuses the split,
thinning draws, half-B truth markers and the functions of the all-cell HVG version unchanged.

Inputs: the full PBMC matrix of the archive (original_root; config_allcell.yaml, "full_data") and
analysis/config/pbmc.yaml (model and BMI settings). Outputs: P.out("pbmc_markers") (per_replicate_T1T2.csv,
paired_differences_T1T2.csv, summary_by_arm.csv, posthoc_granularity.csv, verdict.json, hvg_report.csv, logs/).

Before the first stage: split_truth.py (half A/B split, thinning draws and half-B truth markers, written to the
outputs of the all-cell HVG analysis, P.out("pbmc_markers_allcell_hvg")).
Stages (in order; every process under nice, <= 8 threads in total):
  prepare   fold HVG sets, HVG report, PCA10 per draw                  -> prep.py
  graphs    fold BMI degree, MSE/Pearson dm + 32-NN graphs              -> graphs.py
  train     queue workers: tier 1 (scVI, MI, BMI-scVI), tier 2 (dm)    -> train.py --queue [--tier3]
  analyze   T1/T2 per replicate, arm, resolution (per tier)            -> analyze.py --tier N --loop
  merge     per_replicate_T1T2.csv                                     -> analyze.py --merge
  stats     paired bootstrap CIs, readings, fold vs all-cell           -> stats.py
Tier 3 (MSE and Pearson 32-NN graphs) is optional (--tier3); the graphs stage builds its graphs in any case.
Requires a CUDA GPU (CuPy for the BMI matrix, torch for training and the graph builders) and nvidia-smi.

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
    """Run a stage script under `nice` with `threads` BLAS/OpenMP threads.

    With `log`, output is appended to that file and the exit code (wait=True) or the Popen object (wait=False) is
    returned; the exit code is not checked. Without `log`, the call raises on a non-zero exit code.
    """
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
