"""Settings of the PBMC neighbourhood analysis read by the FiRE comparator (fire_bonus.py): thinning levels, seeds, rare
label, thinned datasets, latent folder and the paired bootstrap CI. Vendored from the driver of that analysis (the
analysis itself is covered by demos/01_pbmc_thinning.py); its per-level PCA and per-seed scVI/BMI-scVI latents are read
from P.out("pbmc_neighbourhoods")/latents.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "6"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only (no GPU is used here; deterministic)

import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

warnings.filterwarnings("ignore")
HERE = P.out("pbmc_neighbourhoods")
CFG = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml").read_text())
TAGS = list(CFG["design"]["retention"].keys())
RET = CFG["design"]["retention"]
SEEDS = CFG["design"]["seeds"]
RARE = CFG["design"]["rare_label"]
LAT = HERE / "latents"


def data_path(tag):
    """Thinned PBMC dataset of one retention level in the archive (config.yaml, inputs.thinned_data)."""
    return P.original(CFG["inputs"]["thinned_data"].format(tag=tag))


def boot_ci(d, B, seed=0):
    """95% percentile bootstrap CI of the mean of the paired differences d (B resamples)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
