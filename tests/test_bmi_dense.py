"""Dense BMI matrix of the PBMC variant (CPU path)."""

import numpy as np
import pytest
from scipy import sparse

from gateway import bmi_dense


def _counts(seed=0, n=120, g=60):
    rng = np.random.default_rng(seed)
    mu = np.exp(rng.normal(-0.5, 1.0, size=g))[None, :] * np.exp(rng.normal(0, 0.3, size=n))[:, None]
    mu[: n // 2, : g // 3] *= 4.0  # two groups with different programmes
    return sparse.csr_matrix(rng.poisson(mu))


def test_null_threshold_two_pass_equals_direct():
    X = _counts()
    binary = (X > 1).toarray().astype(np.uint8)
    direct = bmi_dense.null_threshold(binary, n_perm=3, percentile=90.0, use_gpu=False)
    two_pass = bmi_dense.null_threshold(binary, n_perm=3, percentile=90.0, use_gpu=False, max_bytes=1)
    assert direct == pytest.approx(two_pass, abs=1e-9)


def test_dense_bmi_matrix_properties():
    X = _counts(1)
    mi, rep = bmi_dense.dense_bmi_matrix(X, null_n_perm=3, device="cpu")
    assert mi.shape == (X.shape[0], X.shape[0])
    assert np.allclose(np.diag(mi), 0)
    assert np.allclose(mi, mi.T, atol=1e-6)
    assert (mi[mi > 0] >= rep["null_threshold"]).all()
    # cells of the same programme share more partners than cells of different programmes
    n = X.shape[0] // 2
    assert (mi[:n, :n] > 0).mean() > (mi[:n, n:] > 0).mean()
