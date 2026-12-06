#!/usr/bin/env python
"""Driver of the simulations (Methods, "Simulations"; Fig. 2a, Extended Data Fig. 2; Supplementary Notes 1 and 2).

  python run.py worker --wid 0 --a-arms pca,pca_split --prio-max 3   # Stage A (+ Stage B once offset_choice.yaml exists)
  python run.py status
  python run.py aggregate
Workers claim units with lock files (out/locks); every unit writes its own file, so workers can be
stopped and restarted at any time. Inputs and per-unit outputs: see pipeline.py; ``aggregate`` writes
<work>/simulations/results_replicates.csv and the summary_*.csv tables read by figures.py,
figures/fig2_simulations_v2.py and supplement/figures/figS1_simulations.py. The dyngen configs need the
output of run_dyngen.sh.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(next(p for p in HERE.parents if (p / "_lib" / "paths.py").is_file())))
from _lib.core import limit_threads  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("phase", choices=["worker", "status", "aggregate"])
ap.add_argument("--wid", type=int, default=0)
ap.add_argument("--a-arms", default="pca,pca_split,scvi,bmi")
ap.add_argument("--b-arms", default="pca,pca_split,scvi,bmi")
ap.add_argument("--prio-max", type=int, default=3)
ap.add_argument("--stages", default="AB")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--only", default="", help="comma-separated config-name prefixes")
args = ap.parse_args()
limit_threads(args.threads)

import pipeline as PL  # noqa: E402

LOCKS = PL.STEP / "out" / "locks"
LOGS = PL.STEP / "logs"
FAILED = PL.STEP / "out" / "failed"


def mark_failed(name, arm, seed, stage, tb):
    FAILED.mkdir(parents=True, exist_ok=True)
    (FAILED / f"{name}__{arm}__{seed}").write_text(f"stage {stage}\n{tb}")


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def claim(tag):
    """Atomically create the lock file ``tag`` (holding this PID); a lock whose process is gone is taken over.
    Returns True if this worker owns the unit."""
    LOCKS.mkdir(parents=True, exist_ok=True)
    f = LOCKS / tag
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            pid = int(f.read_text().strip() or 0)
        except Exception:
            return False
        if pid and not _pid_alive(pid):
            f.unlink(missing_ok=True)
            return claim(tag)
        return False


def release(tag):
    (LOCKS / tag).unlink(missing_ok=True)


def worker():
    """Process units in order until none is pending: Stage A where the cache is missing, Stage B once
    config/offset_choice.yaml exists. Failed units are recorded in out/failed and not retried."""
    a_arms = set(args.a_arms.split(","))
    b_arms = set(args.b_arms.split(","))
    only = [x for x in args.only.split(",") if x]
    units = [u for u in PL.unit_list() if u[3] <= args.prio_max and (not only or any(u[0].startswith(o) for o in only))]
    R = None
    LOGS.mkdir(parents=True, exist_ok=True)
    log = open(LOGS / f"worker{args.wid}.log", "a")
    import signal

    def _term(signum, frame):  # stop the persistent R process with the worker
        try:
            if R is not None:
                R.p.kill()
        finally:
            os._exit(0)

    signal.signal(signal.SIGTERM, _term)

    def say(*a):
        print(time.strftime("%H:%M:%S"), *a, file=log, flush=True)

    say("start", len(units), "units; A arms", sorted(a_arms), "B arms", sorted(b_arms), "stages", args.stages)
    idle = 0
    while True:
        spec = PL.load_offset_spec() if "B" in args.stages else None
        did = False
        pending = 0
        for name, seed, arm, prio in units:
            ca = PL.CACHE / name / f"{arm}_s{seed}.npz"
            rb = PL.RES / name / f"{arm}_s{seed}.json"
            if rb.exists() or (FAILED / f"{name}__{arm}__{seed}").exists():
                continue
            pending += 1
            if not PL.unit_ready(name, seed):
                continue
            if not ca.exists():
                if "A" not in args.stages or arm not in a_arms:
                    continue
                tag = f"A__{name}__{arm}__{seed}"
                if not claim(tag):
                    continue
                try:
                    t0 = time.time()
                    PL.stage_a(name, seed, arm, threads=args.threads)
                    say("A", name, arm, seed, f"{time.time() - t0:.1f}s")
                except Exception:
                    say("A FAILED", name, arm, seed, traceback.format_exc())
                    mark_failed(name, arm, seed, "A", traceback.format_exc())
                finally:
                    release(tag)
                did = True
                break
            if spec is None or arm not in b_arms:
                continue
            tag = f"B__{name}__{arm}__{seed}"
            if not claim(tag):
                continue
            try:
                if R is None:
                    import rbridge

                    R = rbridge.RServer(log_path=LOGS / f"rserver{args.wid}.log")
                t0 = time.time()
                PL.stage_b(name, seed, arm, R, spec, threads=args.threads)
                say("B", name, arm, seed, f"{time.time() - t0:.1f}s")
            except Exception:
                say("B FAILED", name, arm, seed, traceback.format_exc())
                mark_failed(name, arm, seed, "B", traceback.format_exc())
                try:
                    R.close()
                except Exception:
                    pass
                R = None
            finally:
                release(tag)
            did = True
            break
        if pending == 0:
            say("all units done")
            break
        if not did:
            idle += 1
            if idle % 10 == 1:
                say("idle; pending", pending, "offset spec", "present" if spec else "absent")
            time.sleep(60)
        else:
            idle = 0
    if R is not None:
        R.close()


def status():
    import collections

    units = PL.unit_list()
    c = collections.Counter()
    for name, seed, arm, prio in units:
        ca = (PL.CACHE / name / f"{arm}_s{seed}.npz").exists()
        rb = (PL.RES / name / f"{arm}_s{seed}.json").exists()
        c[(prio, arm, "B" if rb else ("A" if ca else "-"))] += 1
    for k in sorted(c):
        print(k, c[k])


if args.phase == "worker":
    worker()
elif args.phase == "status":
    status()
else:
    import aggregate

    aggregate.main()
