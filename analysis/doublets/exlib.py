"""Shared helpers of the depth diagnostics (Methods, "Summed-doublet model and depth diagnostics"). Imports the v2
library (_lib.core) unchanged."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("depth")

N_THREADS = int(os.environ.get("GW_THREADS", "1"))


def cap_threads(n: int = N_THREADS) -> None:
    from _lib.core import limit_threads

    limit_threads(n)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(STEP / "logs/numba_cache"))


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CFG = {d["name"]: d for d in json.load(open(P.CONFIG / "datasets.json"))}
B27 = P.out("gate1_calibration") / "boundaries27.csv"
CONTACT_DIR = P.out("comparators") / "contact_sets"
WOT_RAW = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/data/raw/wot_tutorial_input/data/ExprMatrix.h5ad")


def emb_path(ds: str) -> Path:
    return P.original(CFG[ds]["embedding"])


def label_key(ds: str) -> str:
    return CFG[ds]["label_key"]


def safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def boundary_tag(ds: str, a: str, b: str) -> str:
    return f"{ds}__{safe(a)}__{safe(b)}"


def boundaries27() -> pd.DataFrame:
    B = pd.read_csv(B27)
    B["row"] = np.arange(len(B))
    B["tag"] = [boundary_tag(d, a, b) for d, a, b in zip(B.dataset, B.a, B.b)]
    return B


def load_contact(ds: str, a: str, b: str) -> dict:
    z = np.load(CONTACT_DIR / f"{boundary_tag(ds, a, b)}.npz", allow_pickle=False)
    return {"gateway": z["gateway_idx"].astype(np.int64), "contact": z["contact_idx"].astype(np.int64)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def versions() -> dict:
    out = {"python": platform.python_version()}
    for m in ("numpy", "scipy", "pandas", "anndata", "scanpy", "scvelo", "cellrank", "h5py", "matplotlib"):
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception:  # pragma: no cover
            out[m] = "not importable"
    return out

