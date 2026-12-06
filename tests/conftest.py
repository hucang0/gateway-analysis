"""Shared fixtures: small synthetic data only (no downloads)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def two_state_bridge(n_a=600, n_b=600, n_bridge=60, d=10, seed=0):
    """Two Gaussian blobs joined by a thin bridge; labels A / B by bridge position."""
    rng = np.random.default_rng(seed)
    ca, cb = np.zeros(d), np.zeros(d)
    cb[0] = 8.0
    A = rng.normal(ca, 1.0, size=(n_a, d))
    B = rng.normal(cb, 1.0, size=(n_b, d))
    t = rng.uniform(0.15, 0.85, size=n_bridge)
    M = ca + t[:, None] * (cb - ca) + rng.normal(0, 0.25, size=(n_bridge, d))
    Z = np.vstack([A, B, M]).astype(np.float32)
    labels = np.array(["A"] * n_a + ["B"] * n_b + list(np.where(t < 0.5, "A", "B")))
    is_bridge = np.r_[np.zeros(n_a + n_b, bool), np.ones(n_bridge, bool)]
    return Z, labels, is_bridge


@pytest.fixture
def bridge_data():
    return two_state_bridge()


@pytest.fixture(scope="session")
def has_r():
    from gateway._r import r_available

    return r_available(("glmGamPoi",))
