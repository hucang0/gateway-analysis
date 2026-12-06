"""Training helpers of the PBMC marker task (all-cell HVG analysis), loaded as a module by train.py: the scVI and
BMI-scVI trainers of the dense PBMC variant (dense_train.py, available as `legacy`), eval-mode CPU export,
progress-bar silencer and GPU-memory monitor. The command-line options (--queue, rids) belong to the job loop of the
all-cell HVG trainer, which is not part of this folder; train.py passes only --threads.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--queue", action="store_true", help="claim replicates from the full list via logs/claims/")
ap.add_argument("rids", nargs="*")
ARGS = ap.parse_args()
C.set_threads(ARGS.threads)

import json
import os
import subprocess
import threading
import time
import warnings

import numpy as np
import pandas as pd
import torch
import yaml

warnings.filterwarnings("ignore")
torch.set_num_threads(ARGS.threads)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

import dense_train as legacy  # noqa: E402  (imports dense_model.py and dense_bmi_cuda.py unchanged)
import scvi  # noqa: E402
from scvi.model.base import UnsupervisedTrainingMixin  # noqa: E402

# Silence the per-epoch progress bar only (does not touch the optimisation).
_orig_train = UnsupervisedTrainingMixin.train


def _train_quiet(self, *a, **k):
    k.setdefault("enable_progress_bar", False)
    return _orig_train(self, *a, **k)


UnsupervisedTrainingMixin.train = _train_quiet


class GpuPeak(threading.Thread):
    """Polls nvidia-smi for this process's GPU memory (MiB) every 1 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self._stop_evt, self.pid = 0, threading.Event(), os.getpid()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                for line in out.strip().splitlines():
                    p, m = [x.strip() for x in line.split(",")]
                    if int(p) == self.pid:
                        self.peak = max(self.peak, int(m))
            except Exception:
                pass
            self._stop_evt.wait(1.0)

    def stop(self):
        self._stop_evt.set()


def eval_export(model):
    """Latent means on the CPU in eval mode, exported twice; returns (latent float32, repeat identical, max abs diff)."""
    model.to_device("cpu")
    model.module.eval()
    z1 = model.get_latent_representation()
    z2 = model.get_latent_representation()
    return z1.astype(np.float32), bool(np.array_equal(z1, z2)), float(np.abs(z1 - z2).max())


def last_loss(model):
    """Training ELBO of the last epoch (NaN if no history)."""
    try:
        h = model.history["elbo_train"]
        return float(h.iloc[-1, 0])
    except Exception:
        return float("nan")
