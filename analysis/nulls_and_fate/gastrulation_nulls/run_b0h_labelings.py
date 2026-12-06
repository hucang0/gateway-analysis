#!/usr/bin/env python
"""Top-percentile procedure (B0h, b0h.py) on the gastrulation labelling nulls: (b) the non-adjacent pairs
and (d) 25 within-stage permutations of the A/B labels per boundary (false-program rates in ED Fig. 3).

Independent of the program-test offset and of Z_R (B0h = top-percentile selection on X_bmi_joint of the
original analysis, same-data Mann-Whitney test on the full counts). Writes
work_dir/nulls/gastrulation/out/b0h_labelings.csv; run_nulls_bcd.py and summarize.py read it.

Run: python run_b0h_labelings.py   (GW_WORKERS sets the number of processes, default 6)
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "heldout/gastrulation"))
from thread_caps import set_threads  # noqa: E402

set_threads(1)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b0h  # noqa: E402
import gastlib as G  # noqa: E402
from _lib.core import nulls as v2nulls  # noqa: E402

N_D = 25
CTX = {}


def _work(task):
    """B0h selection (k = fate k of the boundary) and same-data test for one labelling; returns a result row."""
    tag, labels, a, b, k = task
    t0 = time.time()
    gw, fa, fb, thr, s = CTX["sel"].select(labels, a, b, k)
    cells = np.concatenate([gw, fa, fb])
    order = np.argsort(cells)
    # rows are read in sorted order and put back in the order gateway | A flank | B flank
    X = G.read_counts(cells[order])
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    X = X[inv]
    o = np.cumsum([0, len(gw), len(fa), len(fb)])
    r = b0h.gene_test(X, CTX["vn"], np.arange(o[0], o[1]), np.arange(o[1], o[2]), np.arange(o[2], o[3]))
    return {"tag": tag, "a": a, "b": b, "k": k, "b0h_n_gateway": r["n_gateway"], "b0h_n_A": r["n_A"], "b0h_n_B": r["n_B"],
            "b0h_n_bell": r["n_bell"], "b0h_n_valley": r["n_valley"], "b0h_program": r["program"], "b0h_threshold": thr,
            "b0h_n_bridge_pos": int((s > 0).sum()), "b0h_note": r["note"], "b0h_top_bell": ";".join(r["bell"][:10]),
            "b0h_top_valley": ";".join(r["valley"][:10]), "b0h_sec": time.time() - t0}


def main():
    """All labellings (NONADJ pairs and the within-stage permutations) in a process pool."""
    m = G.meta()
    lab = m["label"].to_numpy()
    stage = m["stage"].to_numpy()
    CTX["vn"] = G.var_names()
    CTX["sel"] = b0h.B0hSelector(G.x_bmi_joint(), k_fate_max=50)
    tasks = [(key, lab, a, b, k) for key, a, b, k in G.NONADJ]
    for bi, (key, a, b, k) in enumerate(G.BOUNDARIES):
        for r in range(N_D):
            # same seeds as part (d) of run_nulls_bcd.py
            lp = v2nulls.permute_labels_within(lab, strata=stage, among=(a, b), seed=3000 + 100 * bi + r)
            tasks.append((f"{key}#{r}", lp, a, b, k))
    with mp.get_context("fork").Pool(int(__import__("os").environ.get("GW_WORKERS", "6"))) as pool:
        res = []
        for r in pool.imap_unordered(_work, tasks):
            res.append(r)
            G.log(f"{r['tag']}: gw {r['b0h_n_gateway']} bell {r['b0h_n_bell']} valley {r['b0h_n_valley']} ({r['b0h_sec']:.0f}s)")
    out = pd.DataFrame(res).sort_values("tag")
    out.to_csv(G.OUT13 / "b0h_labelings.csv", index=False)
    print(out.drop(columns=["b0h_top_bell", "b0h_top_valley"]).to_string(index=False))


if __name__ == "__main__":
    main()
