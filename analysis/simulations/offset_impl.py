"""Gene-test offsets for the simulations, as chosen in config/offset_choice.yaml (key ``offset``).

Every offset is computed with ``_lib.core.de.job_offsets`` on the job's own cells and groups (the observed boundary
and every pseudo-boundary null), from the test counts with all genes, as the yaml's ``how_to_call`` says.
For methods that do not depend on the group labels (logL, poscounts, deconvolution) the offset of a null set
whose cells are the whole null population is the same for every draw, so it is computed once per population.
"""
from __future__ import annotations

import numpy as np

from _lib.core import de  # _lib on sys.path (set by pipeline.py)

GROUP_FREE = ("logL", "poscounts", "deconvolution")
CODE2GROUP = np.array(["gateway", "A_flank", "B_flank"])


def method_of(spec: dict) -> str:
    m = spec.get("offset") if isinstance(spec, dict) else None
    if m not in de.OFFSET_METHODS:
        raise ValueError(f"offset_choice.yaml gives an unknown offset {m!r}")
    return m


def job_offset(Xte, cells, groups, method):
    """Natural-log offsets of the job's cells (same order as ``cells``)."""
    return de.job_offsets(Xte, [np.asarray(cells)], [np.asarray(groups).astype(str)], method)[0]


def _tmm_null_offsets(Xte, pop, codes, cache):
    """Vectorised ``de.job_offsets(..., "tmm_groups")`` for many sets over the same population rows:
    group pseudo-bulks for all sets by one GPU matrix product (integer sums, exact in float64), then
    ``de.tmm_factors`` per set. Checked equal to ``de.job_offsets`` (max abs difference 0)."""
    import torch
    from scipy import sparse

    key = ("tmm_pop", int(pop.size), int(pop[0]), int(pop[-1]))
    if key not in cache:
        if len(cache) > 4:
            cache.clear()
        Xp = sparse.csr_matrix(Xte)[pop].astype(np.float64)
        L = np.asarray(Xp.sum(axis=1)).ravel()
        Xg = torch.as_tensor(Xp.toarray(), dtype=torch.float64, device="cuda")
        cache[key] = (Xg, np.log(np.maximum(L, 1.0)))
    Xg, logL = cache[key]
    B = codes.shape[0]
    C = torch.as_tensor(np.asarray(codes, dtype=np.int64), device="cuda")
    ind = torch.stack([(C == k).to(torch.float64) for k in range(3)], dim=1).reshape(B * 3, -1)  # (3B, n)
    P_all = (ind @ Xg).reshape(B, 3, -1).cpu().numpy()  # (B, 3, G)
    del ind
    out = np.zeros((B, pop.size))
    for b in range(B):
        c = codes[b]
        levels = [k for k in range(3) if np.any(c == k)]
        fac = de.tmm_factors(P_all[b, levels].T)
        f = np.ones(3)
        f[levels] = fac
        inset = c >= 0
        out[b, inset] = logL[inset] + np.log(f[c[inset]])
    return out


def null_offsets(Xte, pop, codes, method, cache: dict):
    """(B, len(pop)) log offsets for null sets given by ``codes`` over the population rows ``pop``."""
    if method == "tmm_groups":
        return _tmm_null_offsets(Xte, pop, codes, cache)
    B = codes.shape[0]
    out = np.zeros((B, pop.size))
    for b in range(B):
        inset = codes[b] >= 0
        if method in GROUP_FREE and inset.all():
            key = ("full", method, int(pop.size), int(pop[0]), int(pop[-1]))
            if key not in cache:
                g = CODE2GROUP[codes[b]]
                cache[key] = job_offset(Xte, pop, g, method)
            out[b] = cache[key]
            continue
        cells = pop[inset]
        out[b, inset] = job_offset(Xte, cells, CODE2GROUP[codes[b][inset]], method)
    return out
