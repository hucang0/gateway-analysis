"""Specificity nulls and the boundary-level test.

* :func:`hyperplane_pseudo_boundaries`: a homogeneous annotated population is split by a random
  hyperplane through the latent space at a quantile q ~ U(0.3, 0.7) of the projection; the
  ``n_obs`` cells nearest the hyperplane form a null contact set of the observed size and the
  remaining cells on each side form the flanks. A draw is kept only if the null set's median
  library size is within 20% of the observed set's (depth matching).
* :func:`held_out_pseudo_boundaries`: the same hyperplane cuts a discovery unit and a
  replication unit that share one representation (held-out designs).
* :func:`boundary_test`: T (bell + valley calls of the fixed-overdispersion score test) of the
  observed set against 999 depth-matched pseudo-boundaries;
  p = (1 + #{T_null >= T_obs}) / (1 + n_null).
* :func:`adjust_boundaries`: Benjamini-Hochberg across the boundaries that pass the interface test; a boundary
  without a full null budget enters with p = 1. A program is named when q <= 0.05 and at least one
  gene passes the gene-level test.
* :func:`remote_sets`, :func:`permute_labels_within`: remote-set and label-permutation nulls.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import section
from .stats import bh


@dataclass
class PseudoBoundary:
    """One pseudo-boundary: a null contact set and its two flanks (cell indices into the full data).

    ``population``: name of the homogeneous population it was cut from; ``direction``, ``quantile``
    and ``threshold``: the hyperplane; ``median_lib``: median library size of the null set.
    """

    contact: np.ndarray
    flank_a: np.ndarray
    flank_b: np.ndarray
    population: str = ""
    direction: np.ndarray = field(default=None, repr=False)
    quantile: float = np.nan
    threshold: float = np.nan
    median_lib: float = np.nan

    def groups(self, n_cells: int) -> np.ndarray:
        """Per-cell program-test groups ('gateway', 'A_flank', 'B_flank', '' elsewhere), as :func:`gateway.gate2.make_groups`."""
        g = np.full(n_cells, "", dtype=object)
        g[self.flank_a] = "A_flank"
        g[self.flank_b] = "B_flank"
        g[self.contact] = "gateway"
        return g


def _draw(rng, Zc, q_range):
    """Random unit direction (isotropic Gaussian) and a threshold at a U(q_range) quantile of the projection."""
    u = rng.normal(size=Zc.shape[1])
    u /= np.linalg.norm(u)
    proj = Zc @ u
    q = rng.uniform(*q_range)
    return u, q, float(np.quantile(proj, q)), proj


def _slab(proj, thr, n_obs, rng, max_flank):
    """The ``n_obs`` cells closest to the hyperplane form the null set; the rest split by side into
    the two flanks (each subsampled to ``max_flank``). Positions refer to ``proj``."""
    order = np.argsort(np.abs(proj - thr), kind="stable")
    c = np.sort(order[:n_obs])
    rest = np.ones(proj.size, dtype=bool)
    rest[c] = False
    fa = np.flatnonzero(rest & (proj < thr))
    fb = np.flatnonzero(rest & (proj >= thr))
    if max_flank is not None:
        if fa.size > max_flank:
            fa = np.sort(rng.choice(fa, max_flank, replace=False))
        if fb.size > max_flank:
            fb = np.sort(rng.choice(fb, max_flank, replace=False))
    return c, fa, fb


def hyperplane_pseudo_boundaries(Z, populations: dict, n_obs: int, n_draws: int, lib_size=None, target_median_lib=None,
                                 tol: float | None = None, q_range=None, seed: int = 0, max_flank: int | None = None,
                                 max_tries_factor: int = 50) -> tuple[list, dict]:
    """Depth-matched pseudo-boundaries, round-robin over ``populations`` (name -> cell indices).

    Returns (list of :class:`PseudoBoundary`, info). Fewer than ``n_draws`` are returned when the
    depth constraint cannot be met within ``max_tries_factor * n_draws`` attempts.
    """
    cfg = section("boundary_test")
    tol = cfg["depth_tol"] if tol is None else tol
    q_range = tuple(cfg["quantile_range"]) if q_range is None else tuple(q_range)
    max_flank = section("gate2")["max_flank"] if max_flank is None else max_flank
    rng = np.random.default_rng(seed)
    Zf = np.asarray(Z, dtype=np.float64)
    names = [k for k, v in populations.items() if np.asarray(v).size > n_obs]
    if not names:
        return [], {"n_requested": n_draws, "n_accepted": 0, "n_tries": 0, "note": "no population larger than the set"}
    pops = {k: np.asarray(populations[k], dtype=np.int64) for k in names}
    Zc = {k: Zf[pops[k]] - Zf[pops[k]].mean(0) for k in names}
    lib = None if lib_size is None else np.asarray(lib_size, dtype=np.float64)
    match = lib is not None and target_median_lib is not None
    out, tries, rr = [], 0, 0
    while len(out) < n_draws and tries < max_tries_factor * n_draws:
        k = names[rr % len(names)]
        rr += 1
        tries += 1
        u, q, thr, proj = _draw(rng, Zc[k], q_range)
        c, fa, fb = _slab(proj, thr, n_obs, rng, max_flank)
        pop = pops[k]
        med = float(np.median(lib[pop[c]])) if lib is not None else np.nan
        if match and abs(med / target_median_lib - 1.0) > tol:
            continue
        out.append(PseudoBoundary(pop[c], pop[fa], pop[fb], k, u, q, thr, med))
    return out, {"n_requested": n_draws, "n_accepted": len(out), "n_tries": tries, "depth_matched": match, "tol": tol}


def held_out_pseudo_boundaries(Z, pops_disc: dict, pops_conf: dict, n_disc: int, n_conf: int, n_draws: int, lib_disc,
                               target_median_lib: float, tol: float | None = None, seed: int = 0, max_flank: int | None = None,
                               max_tries_factor: int = 50) -> tuple[list, dict]:
    """Held-out design: one hyperplane in the shared representation cuts the discovery cells
    (``n_disc`` nearest, depth-matched) and the replication cells (``n_conf`` nearest, same direction
    and threshold; centring on the population's discovery cells). Returns list of
    (discovery PseudoBoundary, replication PseudoBoundary) and info. Depth matching uses the
    discovery cells only (``lib_disc``)."""
    cfg = section("boundary_test")
    tol = cfg["depth_tol"] if tol is None else tol
    q_range = tuple(cfg["quantile_range"])
    max_flank = section("gate2")["max_flank"] if max_flank is None else max_flank
    rng = np.random.default_rng(seed)
    Zf = np.asarray(Z, dtype=np.float64)
    names = [k for k in pops_disc if np.asarray(pops_disc[k]).size > n_disc and np.asarray(pops_conf[k]).size > n_conf]
    lib = np.asarray(lib_disc, dtype=np.float64)
    out, tries, rr = [], 0, 0
    while names and len(out) < n_draws and tries < max_tries_factor * n_draws:
        k = names[rr % len(names)]
        rr += 1
        tries += 1
        pd_, pc_ = np.asarray(pops_disc[k]), np.asarray(pops_conf[k])
        mu = Zf[pd_].mean(0)
        u, q, thr, proj_d = _draw(rng, Zf[pd_] - mu, q_range)
        c, fa, fb = _slab(proj_d, thr, n_disc, rng, max_flank)
        med = float(np.median(lib[pd_[c]]))
        if abs(med / target_median_lib - 1.0) > tol:
            continue
        proj_c = (Zf[pc_] - mu) @ u
        cc, fac, fbc = _slab(proj_c, thr, n_conf, rng, max_flank)
        out.append((PseudoBoundary(pd_[c], pd_[fa], pd_[fb], k, u, q, thr, med),
                    PseudoBoundary(pc_[cc], pc_[fac], pc_[fbc], k, u, q, thr, np.nan)))
    return out, {"n_requested": n_draws, "n_accepted": len(out), "n_tries": tries}


def null_populations(labels, idx, a: str, b: str, gateway, min_extra: int = 20) -> dict:
    """Homogeneous populations for pseudo-boundaries of the boundary (a, b): A- and B-labelled cells
    with S_gateway = 0 outside the gateway set (all A / B cells outside the set if too few; all
    A u B cells, the gateway set included, if neither side is large enough). A population needs at
    least ``|gateway| + min_extra`` cells."""
    from .gate1 import neighbor_label_counts

    lab = np.asarray(labels).astype(str)
    c_a, c_b = neighbor_label_counts(idx, lab, a, b)
    s0 = np.minimum(c_a, c_b)
    in_g = np.zeros(lab.size, bool)
    in_g[np.asarray(gateway, dtype=np.int64)] = True
    n_g = int(in_g.sum())
    pops = {}
    for side in (a, b):
        p = np.flatnonzero((lab == side) & (s0 == 0) & ~in_g)
        if p.size < n_g + min_extra:
            p = np.flatnonzero((lab == side) & ~in_g)
        if p.size >= n_g + min_extra:
            pops[side] = p
    if not pops:
        p = np.flatnonzero(np.isin(lab, [a, b]))
        if p.size >= n_g + min_extra:
            pops[f"{a}+{b}"] = p
    return pops


def boundary_test(T_obs: int, T_null_fn, Z, populations: dict, n_obs: int, lib_size, target_median_lib: float,
                  n_null: int | None = None, seed: int = 0, batch: int = 50, stop_exceed: int | None = None) -> dict:
    """Boundary-level test of one boundary.

    ``T_null_fn(list_of_PseudoBoundary) -> list of T`` computes the null statistics (e.g. with
    :meth:`gateway.gate2.FixedFit.score`). ``stop_exceed``: stop once this many null T reach T_obs
    (the decision at alpha = 0.05 is then fixed; used in large simulation sweeps). Without it the full
    ``n_null`` (999) is drawn.
    """
    n_null = section("boundary_test")["n_null"] if n_null is None else n_null
    info = {"T_obs": int(T_obs), "n_null": 0, "n_exceed": 0, "stopped_early": False, "p_boundary": 1.0}
    if T_obs == 0:
        info["note"] = "T_obs = 0: p = 1 for any null set"
        return info
    if not populations:
        info.update(p_boundary=np.nan, note="no null population large enough")
        return info
    # draws in batches with seeds seed, seed + 1, ...; three empty batches (depth matching impossible) end the loop
    Tn, j, failures = [], 0, 0
    while len(Tn) < n_null and failures < 3:
        need = min(batch, n_null - len(Tn))
        pbs, _ = hyperplane_pseudo_boundaries(Z, populations, n_obs, need, lib_size=lib_size, target_median_lib=target_median_lib,
                                              seed=seed + j)
        j += 1
        if not pbs:
            failures += 1
            continue
        Tn.extend(int(t) for t in T_null_fn(pbs))
        # with stop_exceed exceedances p >= (1 + stop_exceed) / (1 + n_null), e.g. > 0.05 for 50 of 999
        if stop_exceed is not None and sum(t >= T_obs for t in Tn) >= stop_exceed:
            info["stopped_early"] = True
            break
    Tn = np.asarray(Tn)
    g = int((Tn >= T_obs).sum())
    info.update(n_null=int(Tn.size), n_exceed=g, p_boundary=float((1 + g) / (1 + Tn.size)) if Tn.size else np.nan,
                null_T_q95=float(np.quantile(Tn, 0.95)) if Tn.size else np.nan, null_T_mean=float(Tn.mean()) if Tn.size else np.nan,
                full_budget=bool(Tn.size >= n_null or info["stopped_early"]))
    return info


def adjust_boundaries(table: pd.DataFrame, p_col: str = "p_boundary", q_max: float | None = None,
                      full_budget_col: str | None = "full_budget", n_genes_col: str | None = "n_genes_pass") -> pd.DataFrame:
    """BH across boundaries that pass the interface test. Boundaries without a full null budget enter with p = 1.
    ``program`` = q <= q_max and at least one gene passes (if ``n_genes_col`` is present)."""
    q_max = section("boundary_test")["q_max"] if q_max is None else q_max
    t = table.copy()
    # every boundary that passed the interface test stays in the BH family; missing or incomplete nulls count as p = 1
    p = t[p_col].to_numpy(dtype=float).copy()
    if full_budget_col and full_budget_col in t:
        p[~t[full_budget_col].astype(bool).to_numpy()] = 1.0
    p[~np.isfinite(p)] = 1.0
    t["p_family"] = p
    t["q_boundary"] = bh(p)
    t["program"] = t["q_boundary"] <= q_max
    if n_genes_col and n_genes_col in t:
        t["program"] &= t[n_genes_col].to_numpy() > 0
    return t


def remote_sets(Z, s0, population, size: int, n_sets: int, seed: int = 0) -> list:
    """kNN balls of ``size`` cells within ``population`` whose cells all have S_gateway = 0.

    Centres are ``n_sets`` distinct random cells of the eligible population; each ball is the centre
    and its nearest eligible cells in ``Z``. Returns a list of sorted cell-index arrays (empty if the
    eligible population is smaller than ``size``).
    """
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    pop = np.asarray(population, dtype=np.int64)
    pop = pop[np.asarray(s0)[pop] == 0]
    if pop.size < size:
        return []
    Zp = np.asarray(Z)[pop]
    nn = NearestNeighbors(n_neighbors=size).fit(Zp)
    out = []
    for c in rng.permutation(pop.size)[:n_sets]:
        _, ii = nn.kneighbors(Zp[c][None, :])
        out.append(np.sort(pop[ii[0]]))
    return out


def permute_labels_within(labels, strata=None, among=None, seed: int = 0) -> np.ndarray:
    """Permute labels within each stratum (e.g. stage or day); with ``among``, only cells carrying
    one of those labels are permuted (all other labels unchanged)."""
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels).astype(object).copy()
    st = np.zeros(lab.size, dtype=int) if strata is None else np.asarray(strata)
    sel = np.ones(lab.size, dtype=bool) if among is None else np.isin(lab, list(among))
    for s in np.unique(st[sel]):
        ii = np.flatnonzero(sel & (st == s))
        lab[ii] = lab[rng.permutation(ii)]
    return lab.astype(str)
