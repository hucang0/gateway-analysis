"""Shared paths and helpers of the WOT fate comparison by representation (Supplementary Note 3; Extended Data Fig. 10 a-f;
result table R7).

Imports lib/analyze of the WOT same-day analysis (nulls_and_fate/wot_sameday) read-only (A1 statistic, matching,
bootstrap) and scvilib of the scVI/BMI-scVI comparison (GPU kNN).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

N_THREADS = 4
os.environ["STEP_THREADS"] = str(N_THREADS)  # read by wot_sameday/lib.py at import
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(N_THREADS)
os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))
sys.dont_write_bytecode = True  # never write __pycache__ into other analyses' folders

STEP = P.out("fate_by_representation")
OUT = STEP / "out"
OUT.mkdir(parents=True, exist_ok=True)
CODE_SAMEDAY = P.ANALYSIS / "nulls_and_fate/wot_sameday"
CODE_SV = P.ANALYSIS / "representations/scvi_vs_bmiscvi"
SV = P.out("scvi_vs_bmiscvi")
CMP = P.out("comparators") / "contact_sets"
TMAPS = P.out("transport_maps") / "results"
LOCK = P.CONFIG / "gate1_locked.yaml"
WOT_DEMO = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
CONDS = ("serum", "2i")
ARMS = ("bmi", "scVI_seed0", "scVI_seed1", "scVI_seed2")
SCVI = ARMS[1:]
SEED_PAIRED = 12111  # seed and number of replicates of the paired BMI - scVI bootstrap (analyze.paired_boot)
B_PAIRED = 2000

sys.path.insert(0, str(CODE_SAMEDAY))
import lib as Lb  # noqa: E402  (wot_sameday; sets thread env from STEP_THREADS)
import analyze as SDA  # noqa: E402  (wot_sameday; read-only use of its functions)

from _lib.core import limit_threads  # noqa: E402

limit_threads(N_THREADS)


def log(tag: str, msg: str) -> None:
    print(f"[{tag} {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_json(path: Path, obj) -> None:
    Lb.save_json(path, obj)


def embedding(cond: str) -> Path:
    return WOT_DEMO / f"outputs/wot_{cond}/trained/embeddings.h5ad"


def vae_input(cond: str) -> Path:
    return WOT_DEMO / f"data/prepared/traj_hvg_{cond}.h5ad"


def latent_path(cond: str, arm: str) -> Path:
    """scVI latent of an arm: serum from graph_comparison/run_real.py, 2i from scvi_vs_bmiscvi/train_full.py."""
    if cond == "serum":
        return P.out("graph_comparison") / "latents/wot_serum" / f"{arm}.npz"
    return SV / "latents/wot_2i" / f"{arm}.npz"


def stored_sets(cond: str, arm: str):
    """Sorted (gateway, contact) cell indices of MET|IPS stored by scvi_vs_bmiscvi/gate1_loc.py for this arm."""
    import numpy as np

    z = np.load(SV / "sets" / f"wot_{cond}__{arm}.npz")
    return np.sort(z["MET|IPS::gateway"].astype(np.int64)), np.sort(z["MET|IPS::contact"].astype(np.int64))
