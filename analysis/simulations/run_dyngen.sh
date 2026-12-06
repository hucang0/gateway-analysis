#!/bin/bash
# Runs the 60 dyngen simulations (seeds 101-120 x speed 0.5/1/2) sequentially, one thread, skipping finished runs.
# Output folder and Rscript come from analysis/paths.yaml (through analysis/_lib/paths.py); the environment variable
# PYTHON selects the interpreter (default: python on PATH). Outputs: <work>/simulations/cache/dyngen_runs/s<speed>_seed<seed>/,
# read by dyngen_data.py (dyngen configs of pipeline.py). Usage: bash run_dyngen.sh
# dyngen needs the regulatory-network file regulatorycircuits_12_lymphocytes_of_b_lineage.rds; a copy in
# cache/dyngen_runs/ is used if present, otherwise dyngen downloads it (internet access needed).
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python}
STEP=$($PY -c "import sys; sys.path.insert(0, '$HERE/..'); from _lib import paths as P; print(P.out('simulations'))")
RS=$($PY -c "import sys; sys.path.insert(0, '$HERE/..'); from _lib import paths as P; print(P.RSCRIPT)")
for seed in $(seq 101 120); do
  for s in 0.5 1.0 2.0; do
    d=$STEP/cache/dyngen_runs/s${s}_seed${seed}
    [ -f $d/info.txt ] && continue
    mkdir -p $d; cp -n $STEP/cache/dyngen_runs/regulatorycircuits_12_lymphocytes_of_b_lineage.rds $d/ 2>/dev/null
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 12 $RS $HERE/dyngen_run.R $seed $s $d > $d/run.log 2>&1
    echo "$(date +%H:%M:%S) seed $seed speed $s $(tail -n 1 $d/run.log)"
  done
done
