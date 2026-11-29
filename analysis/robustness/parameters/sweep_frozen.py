"""Reduced k x m parameter sweep (Supplementary Fig. S11), interface-test part on the frozen X_bmi_joint.

k in {15, 30, 50} x m in {2, 3, 4} on the four focal boundaries; all other interface-test values locked.
Writes sweep_gate1_frozen.csv. The program outcome (count-split program test) is produced by
robustness/labels/gate2.py (jobs tagged sweep_k*_m*) and merged by summarize_sweep.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("parameters")
sys.path.insert(0, str(P.ANALYSIS / "robustness" / "labels"))
import common as C  # noqa: E402
import pandas as pd  # noqa: E402

K = (15, 30, 50)
M = (2, 3, 4)


def main():
    rows = []
    cur = None
    for fb in C.FOCAL:
        if fb["dataset"] != cur:
            Z, labels = C.load_frozen(fb["dataset"])
            reps = {k: C.make_rep("frozen", Z, k) for k in K}
            cur = fb["dataset"]
        ref = C.run_gate1(reps[30], labels, fb["a"], fb["b"], C.locked_params()).gateway_cells
        for k in K:
            for m in M:
                res = C.run_gate1(reps[k], labels, fb["a"], fb["b"], C.locked_params(k=k, m=m))
                rows.append({"boundary": fb["id"], "dataset": fb["dataset"], "rep": "frozen X_bmi_joint", "k": k, "m": m, **C.gate1_row(res, ref)})
        print(fb["id"], "done", flush=True)
    df = pd.DataFrame(rows)
    STEP.mkdir(parents=True, exist_ok=True)
    df.to_csv(STEP / "sweep_gate1_frozen.csv", index=False)
    print(df[["boundary", "k", "m", "passed", "coh_J", "n_contact", "n_gateway", "jaccard_gw", "flagged_third_state"]].to_string())


if __name__ == "__main__":
    main()
