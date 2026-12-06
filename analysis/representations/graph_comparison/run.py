#!/usr/bin/env python
"""Driver of the controlled graph comparison (Methods, "Comparison of neighbor graphs"; Extended Data Fig. 5,
drawn by supplement/figures/figS4_graph_comparison.py), the complement-edge audit of the six atlas BMI graphs
(Methods, "BMI computation"; Extended Data Fig. 17, supplement/figures/figS12_threshold_depth.py) and the
measurement of the expression levels that set the simulation regimes.

The comparison trains the same BMI-scVI model with different neighbour graphs (BMI, BMI with tau_UMI 1,
MSE and Pearson kNN graphs on log-normalized counts), plus scVI (lambda 0) and PCA, and scores how well each
latent space recovers known transition cells (simulations) or separates the flanks (WOT serum MET-IPS and
gastrulation APS-DE).

Order (each stage skips finished outputs):
  1. audit      audit_measure.py <atlas> for 6 atlases: rebuild the BMI graphs of the original atlas models
                (checked against their bmi_report.json), complement-edge audit, level measurement
  2. freeze     freeze_levels.py: pool the measurements and write sim_levels.yaml, read-only, before any
                simulated dataset is drawn
  3. sims       run_sims.py --regime {P1,ED,REV} --stage lambda, then --stage eval --reps 0..9
  4. real       run_real.py {wot_serum, gastrulation_aps_de}
  5. evaluate   evaluate.py
Run separately afterwards: v2_gate_eval.py sims --no-gene-test, v2_gate_eval.py real, summarize.py gates.

Inputs: archive (count matrices, original BMI-scVI embeddings and bmi_report.json, top-percentile gateway sets and
bell-gene tables of the original analysis), config/datasets.json, config/gate1_locked.yaml, and the TF/receptor lists
placed by hand in work_dir/graph_comparison/refs/. Outputs: work_dir/graph_comparison/.

Usage: python run.py [stage ...]   (default: all, sequentially; the original run used parallel processes,
                                     including the WOT side workers run_real_grid.py, run_real_seeds.py and
                                     merge_lambda.py, which read the saved stdout of run_real.py,
                                     logs/real_<dataset>.log)
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

PY = P.PYTHON
HERE = Path(__file__).resolve().parent
C = HERE
OUT = P.out("graph_comparison")


def sh(*args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run([PY, *map(str, args)], check=True, cwd=HERE)


stages = sys.argv[1:] or ["audit", "freeze", "sims", "real", "evaluate"]
if "audit" in stages:
    for a in ["pancreas", "pancreas_e14", "kidney", "gastrulation", "wot_serum", "wot_2i"]:
        sh(C / "audit_measure.py", a)
if "freeze" in stages and not (OUT / "sim_levels.yaml").exists():
    sh(C / "freeze_levels.py")
if "sims" in stages:
    for reg in ["P1", "ED", "REV"]:
        if not (OUT / "sims" / f"lambda_{reg}.json").exists():
            sh(C / "run_sims.py", "--regime", reg, "--stage", "lambda")
        sh(C / "run_sims.py", "--regime", reg, "--stage", "eval", "--reps", *range(10))
if "real" in stages:
    for ds in ["gastrulation_aps_de", "wot_serum"]:
        sh(C / "run_real.py", ds)
if "evaluate" in stages:
    sh(C / "evaluate.py")
