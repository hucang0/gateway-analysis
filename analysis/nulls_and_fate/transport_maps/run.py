"""Driver for the WOT transport maps (Methods, "Data provenance and transport maps"; Fig. 5d).

The stored 2i/LIF transport maps of the original analysis were computed on a BMI-scVI latent, the stored
serum maps on expression. This analysis recomputes the 2i/LIF maps on expression with the serum (WOT
tutorial) recipe, derives the per-cell iPSC fate probability F_iPSC from them, and recomputes every
statistic of the original WOT analysis that uses F_iPSC. Later analyses read the outputs:
wot_sameday (F_iPSC per cell), fate_vs_daynull, comparators, and the figure scripts of Fig. 5d and
Extended Data Fig. 11 (matched_controls_*.csv).

Inputs: archive (original_root): wot_project/ (expression input traj_hvg_*.h5ad, growth prior),
the stored transport maps, the original embeddings and gateway sets (analysis/exp/wot/results).
Outputs: <work_dir>/transport_maps/{tmaps,results,logs}.

Usage:  OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 LOKY_MAX_CPU_COUNT=12 \
        nice -n 10 python run.py [stage ...]

Stages, in order (default: all):
  sanity    s1_sanity.py              serum 9.0->9.5 re-solve check (exit 2 if not reproduced)
  tmaps     s2_compute_tmaps_2i.py    38 new 2i maps in one call (3.4 h on a loaded machine)
            As actually run: windows 0.0->5.0 by this script (stopped by hand after 4.5->5.0 was
            written), then 5.0->18.0 as three parallel day-blocks (s2_compute_tmaps_2i_block.py
            5.0 7.5 A / 7.5 15.5 B / 15.5 18.0 C, 4 threads each) and s2_merge_blocks.py, which moves
            the block maps into tmaps/ and rebuilds _g.txt. Each window uses only the cells of its
            two days, so the block maps equal those of the single call.
  repro     s3_fipsc.py repro         backward F_iPSC on the stored maps, checked against the archived
                                      per-cell values (check labels A3_*)
  fipsc     s3_fipsc.py new           F_iPSC on the new 2i maps
  claims    s4_claims.py              statistics with archived and new F_iPSC, reproduction check of the
                                      archived tables (A4), side-by-side table and verdicts
Logs go to <work_dir>/transport_maps/logs/<script>.log.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
LOGDIR = P.out("transport_maps") / "logs"
PY = P.PYTHON
STAGES = {
    "sanity": [["s1_sanity.py"]],
    "tmaps": [["s2_compute_tmaps_2i.py"]],
    "repro": [["s3_fipsc.py", "repro"]],
    "fipsc": [["s3_fipsc.py", "new"]],
    "claims": [["s4_claims.py"]],
}


def main(stages):
    """Run the named stages in order, each script in this folder with its output in logs/; stop at the first failure."""
    LOGDIR.mkdir(parents=True, exist_ok=True)
    for st in stages:
        for cmd in STAGES[st]:
            logf = LOGDIR / (Path(cmd[0]).stem + "".join("_" + c for c in cmd[1:]) + ".log")
            print(f"[run] {st}: {' '.join(cmd)} -> {logf.name}", flush=True)
            with open(logf, "w") as fh:
                r = subprocess.run([PY, *cmd], cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                print(f"[run] {st} failed with exit code {r.returncode}; see {logf}", flush=True)
                sys.exit(r.returncode)


if __name__ == "__main__":
    main(sys.argv[1:] or list(STAGES))
