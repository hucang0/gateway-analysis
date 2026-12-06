"""The two-stage workflow for one pair of annotated states (Algorithm 1 of the Methods).

Input: a representation Z (trained without the test counts), labels, the pair (A, B) and test
counts (a held-out unit, or the test part of a count split).

1. Neighbours and coherence; 2. contact set and components; 3. A-B ordering and third-state flag
   (interface test, :mod:`gateway.gate1`);
4. localization (:mod:`gateway.localization`; adjust across boundaries with
   :func:`gateway.localization.adjust`);
5. gene test on the test counts (program test, :mod:`gateway.gate2`);
6. boundary-level test against depth-matched pseudo-boundaries (:mod:`gateway.nulls`; adjust
   across boundaries with :func:`gateway.nulls.adjust_boundaries`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import gate1 as g1
from . import gate2 as g2
from . import localization, nulls


def run_pair(Z, labels, a: str, b: str, counts_test, gene_names, lib_select=None, covars: pd.DataFrame | None = None,
             cfg: g2.DEConfig | None = None, n_null: int | None = None, localization_perm: int | None = None, seed: int = 0,
             stop_exceed: int | None = None, n_jobs: int = 4) -> dict:
    """Run both stages for one boundary. ``lib_select``: library sizes of the selection counts (depth
    matching of the pseudo-boundaries; default: those of the test counts). ``covars``: program test
    covariates aligned with the cells (default: log_L only). Returns a dict with the interface-test result,
    localization, the gene table (or None) and the boundary-level test."""
    cfg = cfg or g2.DEConfig.locked()
    labels = np.asarray(labels).astype(str)
    params = g1.Gate1Params.locked()
    idx, dist = g1.knn_graph(Z, k=params.k, n_jobs=n_jobs)
    r1 = g1.gate1(labels, a, b, Z=Z, params=params, idx=idx, dist=dist, seed=seed)
    out = {"gate1": r1, "localization": None, "called": None, "boundary": None}
    if not r1.passed:
        return out
    out["localization"] = localization.localization_test(idx, labels, a, b, n_perm=localization_perm, seed=seed)
    covars = g2.covariates_frame(counts_test) if covars is None else covars
    groups = g2.make_groups(labels.size, r1.gateway_cells, labels, a, b)
    called, fit = g2.gene_test(counts_test, gene_names, groups, covars, cfg, with_fit=True)
    out["called"] = called
    # the observed T of the boundary-level test and every null T come from the same score test, with
    # overdispersion and covariate effects fixed from this glmGamPoi fit (T_glm is reported alongside)
    ff = g2.FixedFit.from_fit_table(fit, gene_names)
    T_obs = ff.score(counts_test, groups, covars, cfg).attrs["T"]
    lib = np.asarray(counts_test.sum(axis=1)).ravel() if lib_select is None else np.asarray(lib_select, float)
    pops = nulls.null_populations(labels, idx, a, b, r1.gateway_cells)

    def t_null(pbs):
        return [ff.score(counts_test, pb.groups(labels.size), covars, cfg).attrs["T"] for pb in pbs]

    # null sets match the gateway set's size and median library size; the seed offset keeps the
    # pseudo-boundary stream separate from the permutation streams that use ``seed``
    out["boundary"] = nulls.boundary_test(T_obs, t_null, Z, pops, r1.gateway_cells.size, lib, float(np.median(lib[r1.gateway_cells])),
                                          n_null=n_null, seed=seed + 20_000_000, stop_exceed=stop_exceed)
    out["boundary"]["T_glm"] = int(called.attrs["T"])
    return out
