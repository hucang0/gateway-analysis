"""Gateway-analysis library as used for the reported analyses (two-stage workflow).

Modules
-------
score      interface test: neighbour counts, s0, PPR ranking, balanced coherence J, contact set, components, third-state flag.
split      NB count splitting (beta-binomial, NumPy) and overdispersion estimation.
de         glmGamPoi NB-GLM gene test through Rscript (explicit contrasts, one-sided p, IUT, BH, boundary statistic T).
nulls      Hyperplane pseudo-boundaries, remote sets, within-group label permutation.
doublets   Heterotypic doublet simulation and pANN.
coherence  Held-out program coherence test (section 4.4).
simulate   NB generator (section 4.6) and scenarios.
embed      Representations for simulations (PCA, scVI) and the frozen BMI-scVI checkpoint encoder.
data       Memory-conscious h5ad readers (labels, latent, row subsets of the counts layer).

The original (preprint) procedure is kept separately in ``_lib.original_procedure``.
"""

from __future__ import annotations

import os

__all__ = ["limit_threads"]


def limit_threads(n: int = 6) -> None:
    """Cap BLAS/OpenMP/numba threads. Call before importing numpy-heavy modules in a driver."""
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(n)
    try:  # torch is optional here
        import torch

        torch.set_num_threads(n)
    except Exception:  # pragma: no cover
        pass
