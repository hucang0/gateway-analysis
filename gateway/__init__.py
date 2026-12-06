"""Gateway analysis: interface (gateway) cells between two annotated cell states and the
bell and valley gene programs that mark them.

Modules
-------
gate1          Interface test (neighbour counts, balanced coherence, contact set, components,
               A-B ordering, third-state flag) and the display score.
localization   Localization test: contact ratio against Leiden-subcluster relabelings (interface vs
               broad overlap zone).
split          Negative-binomial count splitting and overdispersion estimation.
gate2          Program test: bell / valley gene test (glmGamPoi through Rscript, intersection-union
               test, BH), boundary statistic T and the fixed-overdispersion score test used for nulls.
nulls          Depth-matched pseudo-boundaries, boundary-level test, remote sets, label permutations.
label_sensitivity  Label perturbations rerun through the interface test, for any representation and annotation.
heldout        Replication of discovery genes in a held-out unit, expression-matched gene null,
               program coherence.
doublets       Summed A+B doublet model (upper limit of the doublet fraction of a gateway set).
simulate       Negative-binomial simulation generator (scenarios S1-S8).
graphs         Binary mutual information (BMI) graph and comparison graphs (MSE, Pearson).
bmi_scvi       BMI-scVI: scVI with a fixed BMI-weighted graph-Laplacian latent penalty.
bmi_dense      Dense all-pairs BMI-scVI variant of the PBMC benchmark and its scVI baseline.
embed          PCA and scVI representations used in simulations.
fate           Same-library matched comparisons (Mantel-Haenszel log odds ratio) and transport-map fate.
classifier     Fully nested cross-validated gateway classifier (NumPy NB GLM inside every fold).
nbglm          NumPy negative-binomial GLM with the program-test model (used by ``classifier``).
cellcycle      S and G2/M scores.
io             h5ad readers that avoid loading large AnnData objects, checksums, JSON output.
stats          Benjamini-Hochberg q-values, Wilson interval, permutation p-value.
workflow       The two-stage workflow for one pair of states in a single call.

The locked defaults are in ``gateway/config/locked_profile.yaml``.
"""

from __future__ import annotations

import os

__version__ = "1.0.0"
__all__ = ["limit_threads", "__version__"]


def limit_threads(n: int = 4) -> None:
    """Cap BLAS / OpenMP / numba / torch threads. Call before heavy imports in a driver script."""
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = str(n)
    try:  # torch is optional
        import torch

        torch.set_num_threads(n)
    except Exception:  # pragma: no cover
        pass
