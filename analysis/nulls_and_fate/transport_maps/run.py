"""Driver for the WOT transport maps (2i/LIF maps on expression; 2i F_iPSC; claims).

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
  repro     s3_fipsc.py repro         A3 backward-pull reproduction on stored maps
  fipsc     s3_fipsc.py new           F_iPSC on new maps
  claims    s4_claims.py              A4 + side-by-side statistics + verdicts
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
