"""Small statistical helpers shared by several modules."""

from __future__ import annotations

import numpy as np


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN entries stay NaN and are excluded from the family."""
    p = np.asarray(p, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(m)
    qq[order] = np.minimum(ranked, 1.0)
    q[ok] = qq
    return q


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k / n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def permutation_p(observed: float, null, greater: bool = True) -> float:
    """(1 + #{null >= observed}) / (1 + n_null) (or <= for ``greater=False``)."""
    null = np.asarray(null, dtype=np.float64)
    null = null[np.isfinite(null)]
    hits = np.sum(null >= observed) if greater else np.sum(null <= observed)
    return float((1 + hits) / (1 + null.size))
