#!/usr/bin/env python
"""Driver: controlled graph comparison (Supplementary Fig. S4), complement-edge audit of
the six atlas BMI graphs (Methods, "BMI computation"; Supplementary Fig. S12) and level measurement.

Order (each stage is idempotent and skips finished outputs):
  1. audit      audit_measure.py <atlas> for 6 atlases: rebuild historical BMI graphs (checked against
                bmi_report.json), complement-edge audit, level measurement
  2. freeze     freeze_levels.py: pool measurements, write and chmod 444 sim_levels.yaml
  3. sims       run_sims.py --regime {P1,ED,REV} --stage lambda, then --stage eval --reps 0..9
  4. real       run_real.py {wot_serum, gastrulation_aps_de}
  5. evaluate   evaluate.py
Run separately afterwards: v2_gate_eval.py sims --no-gene-test, v2_gate_eval.py real, summarize.py gates.
Usage: python run.py [stage ...]   (default: all, sequentially; the actual run used parallel processes,
                                     including the WOT side workers run_real_grid.py, run_real_seeds.py and
                                     merge_lambda.py)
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
