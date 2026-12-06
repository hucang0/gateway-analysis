#!/usr/bin/env python
"""C1 patch for P1 datasets whose CellRank GMRES solve logged "did not converge": recompute every T1
variant (train / full fold x conn / pt kernel) with CellRank's direct solver and write
sims/results/<id>__t1patch.json; evaluate.py uses these values instead of the cells-stage ones.

Usage: python t1_direct_patch.py <dataset id>[,<dataset id>...]   (ids as in sims/results, e.g. P1_nT30_r07)
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
os.environ["BENCH_T1_SOLVER"] = "direct"
from _lib.core import limit_threads  # noqa: E402

limit_threads(1)
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import benchlib as K  # noqa: E402

warnings.filterwarnings("ignore")

for ds in sys.argv[1].split(","):
    cfg, r = ds.rsplit("_r", 1)
    ci = [K.cfg_name(i) for i in range(len(K.CONFIGS))].index(cfg)
    d, seed = K.make_dataset(ci, int(r))
    R = np.load(K.reps_path(ci, int(r)))
    truth = d.cells["role"].to_numpy() == "transition"
    out = {"dataset": ds, "solver": "direct", "arms": {}}
    for fold, key in (("tr", "pca_tr"), ("full", "pca_full")):
        for kern in ("conn", "pt"):
            H, pB, info = K.cellrank_T1(R[key], d.labels, kern, seed=0)
            out["arms"][f"T1{kern}_{fold}"] = {"auprc": K.auprc(H, truth), **info}
    K.jdump(out, K.STEP / "sims/results" / f"{ds}__t1patch.json")
    print(ds, {k: round(v["auprc"], 4) for k, v in out["arms"].items()}, flush=True)
