"""Interface test: do two annotated states A and B meet at an interface?

Definitions (k = 30 exact Euclidean neighbours in the representation Z, the query cell excluded):

* c_A(i), c_B(i): number of A- and B-labelled cells among cell i's neighbours;
  q_A(i) = c_A(i) / k, q_B(i) = c_B(i) / k.
* S_gateway(i) = s0(i) = min(q_A(i), q_B(i)). Its personalised-PageRank smoothing ``s``
  (alpha = 0.5, three steps, inverse-distance weights) ranks and displays cells only; it never
  enters a decision.
* Balanced coherence: for cells of A u B with c_A + c_B > 0, rho(i) = c_own(i) / (c_A(i) + c_B(i));
  rho_A and rho_B are the means within A and within B, and J_AB = rho_A + rho_B - 1 (zero for
  random labels at any class ratio). Coherence passes when J_AB >= J_min, min(rho_A, rho_B) >= rho_min
  and J_AB exceeds the 99th percentile of 200 label permutations within A u B (kNN graph fixed).
* Contact set C = {i : min(c_A(i), c_B(i)) >= m}; cells of any label qualify.
* Connected components of the kNN graph restricted to C; components with >= n_min cells are kept
  if their A- and B-labelled members are ordered along the A-B axis (one-sided Mann-Whitney test,
  alpha = 0.01; components with fewer than two A or two B cells are kept as not assessable).
* A kept component in which more than 20% of cells carry a third label is reported as contact
  through that state ("flagged").

The interface test passes when coherence passes and at least one component remains. The gateway cells are
the cells of the kept components; zero gateway cells is an allowed answer.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .config import section

#: label values treated as "no annotation" (never a third state; reported separately)
UNLABELED = ("", "nan", "NaN", "None", "NA", "unassigned", "Unassigned", "unknown", "Unknown")


# ----------------------------------------------------------------------------- kNN
def knn_graph(Z: np.ndarray, k: int = 30, n_jobs: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean kNN excluding the query cell. Returns ``(idx, dist)``, each (n, k).

    Handles duplicated coordinates: the query's own index is removed wherever it appears; if it
    is absent from the k + 1 list (ties at distance 0), the last neighbour is dropped instead.
    Rows are sorted by increasing distance.
    """
    from sklearn.neighbors import NearestNeighbors

    Z = np.ascontiguousarray(np.asarray(Z, dtype=np.float32))
    n = Z.shape[0]
    if n <= k:
        raise ValueError(f"need more than k={k} cells, got {n}")
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=n_jobs).fit(Z)
    dist, idx = nn.kneighbors(Z)
    # drop exactly one entry per row so that every row keeps k neighbours
    self_mask = idx == np.arange(n)[:, None]
    has_self = self_mask.any(axis=1)
    self_mask[~has_self, -1] = True
    keep = ~self_mask
    idx = idx[keep].reshape(n, k)
    dist = dist[keep].reshape(n, k)
    return idx.astype(np.int32 if n < 2**31 - 1 else np.int64), dist.astype(np.float32)


def _labels(labels: Sequence) -> np.ndarray:
    return np.asarray(labels).astype(str)


def neighbor_label_counts(idx: np.ndarray, labels: Sequence, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """c_A, c_B: counts of A- and B-labelled cells among each cell's neighbours (``idx``: cells x k)."""
    lab = _labels(labels)
    c_a = (lab == a)[idx].sum(axis=1).astype(np.int32)
    c_b = (lab == b)[idx].sum(axis=1).astype(np.int32)
    return c_a, c_b


def gateway_score(c_a: np.ndarray, c_b: np.ndarray, k: int = 30) -> np.ndarray:
    """S_gateway = min(q_A, q_B) (the unsmoothed score s0)."""
    return np.minimum(c_a, c_b).astype(np.float64) / float(k)


def ppr_rank(s0: np.ndarray, idx: np.ndarray, dist: np.ndarray, alpha: float = 0.5, steps: int = 3) -> np.ndarray:
    """s_{t+1} = (1 - alpha) s0 + alpha P s_t on an inverse-distance-weighted kNN graph
    (weights 1 / (d + 1e-6), row-normalised). Ranking and display only."""
    n, k = idx.shape
    # 1e-6 keeps the weight finite for duplicated coordinates (distance 0)
    w = 1.0 / (dist.astype(np.float64) + 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    P = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    s = s0.astype(np.float64).copy()
    for _ in range(steps):
        s = (1.0 - alpha) * s0 + alpha * P.dot(s)
    return s


# ---------------------------------------------------------------------- coherence
@dataclass
class Coherence:
    """Balanced coherence of the pair (A, B) and its permutation null.

    ``rho_A`` / ``rho_B``: mean own-label share among A u B neighbours, over A / B cells with at least
    one A or B neighbour (``n_A_used`` / ``n_B_used`` of ``n_A`` / ``n_B``); ``J`` = rho_A + rho_B - 1;
    ``J_null``: J under label permutations within A u B; ``J_null_q``: its ``perm_quantile``
    (the decision threshold); ``p_perm``: permutation p-value (reported, not used for the decision).
    """

    rho_A: float
    rho_B: float
    J: float
    min_rho: float
    n_A: int
    n_B: int
    n_A_used: int
    n_B_used: int
    J_null: np.ndarray = field(repr=False)
    J_null_q: float = np.nan
    p_perm: float = np.nan
    perm_quantile: float = 0.99

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("J_null")
        return d


def _rho_means(nbr, is_a_all, is_a_ab, tot, valid):
    """rho_A, rho_B and the numbers of A / B cells used, for the A u B cells (rows of ``nbr``).

    ``is_a_all``: A indicator over all cells; ``is_a_ab``: the same restricted to the rows of ``nbr``;
    ``tot``: A u B neighbours per row; ``valid``: rows with ``tot > 0``.
    """
    c_a = is_a_all[nbr].sum(axis=1)
    c_b = tot - c_a
    own = np.where(is_a_ab, c_a, c_b)
    rho = own[valid] / tot[valid]
    a_used = is_a_ab[valid]
    rho_a = rho[a_used].mean() if a_used.any() else np.nan
    rho_b = rho[~a_used].mean() if (~a_used).any() else np.nan
    return rho_a, rho_b, int(a_used.sum()), int((~a_used).sum())


def pair_coherence(idx: np.ndarray, labels: Sequence, a: str, b: str, n_perm: int = 200, seed: int = 0,
                   perm_quantile: float = 0.99) -> Coherence:
    """Balanced coherence J_AB and its within-(A u B) label-permutation null."""
    lab = _labels(labels)
    is_a, is_b = lab == a, lab == b
    ab = np.flatnonzero(is_a | is_b)
    n_a, n_b = int(is_a.sum()), int(is_b.sum())
    if n_a == 0 or n_b == 0:
        return Coherence(np.nan, np.nan, np.nan, np.nan, n_a, n_b, 0, 0, np.full(0, np.nan), np.nan, 1.0, perm_quantile)
    nbr = idx[ab]
    tot = (is_a | is_b)[nbr].sum(axis=1)  # invariant under permutation within A u B
    valid = tot > 0
    rho_a, rho_b, na_used, nb_used = _rho_means(nbr, is_a, is_a[ab], tot, valid)
    J = rho_a + rho_b - 1.0
    rng = np.random.default_rng(seed)
    J_null = np.empty(n_perm)
    is_a_ab = is_a[ab]
    # the kNN graph and the set A u B stay fixed; only the A / B labels are shuffled among A u B cells
    for p in range(n_perm):
        perm = rng.permutation(is_a_ab)
        is_a_perm = np.zeros_like(is_a)
        is_a_perm[ab] = perm
        ra, rb, _, _ = _rho_means(nbr, is_a_perm, perm, tot, valid)
        J_null[p] = ra + rb - 1.0
    # the decision uses J > J_null_q (Gate1Precomputed.coherence_pass); p_perm is descriptive
    q = float(np.quantile(J_null, perm_quantile)) if n_perm > 0 else np.nan
    p_perm = float((1 + np.sum(J_null >= J)) / (1 + n_perm)) if n_perm > 0 else np.nan
    return Coherence(float(rho_a), float(rho_b), float(J), float(min(rho_a, rho_b)), n_a, n_b, na_used, nb_used, J_null, q,
                     p_perm, perm_quantile)


# ------------------------------------------------------------ contact set & parts
def contact_mask(c_a: np.ndarray, c_b: np.ndarray, m: int) -> np.ndarray:
    """Contact set C as a boolean mask over all cells: at least ``m`` A and ``m`` B neighbours, any label."""
    return np.minimum(c_a, c_b) >= m


def components_within(mask: np.ndarray, idx: np.ndarray) -> list[np.ndarray]:
    """Connected components of the (weakly connected) kNN graph restricted to ``mask``, largest first."""
    cells = np.flatnonzero(mask)
    if cells.size == 0:
        return []
    pos = -np.ones(mask.shape[0], dtype=np.int64)
    pos[cells] = np.arange(cells.size)
    nb = pos[idx[cells]]
    rows = np.repeat(np.arange(cells.size), idx.shape[1])
    cols = nb.ravel()
    keep = cols >= 0
    G = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.int8), (rows[keep], cols[keep])), shape=(cells.size, cells.size))
    n_comp, comp = connected_components(G, directed=True, connection="weak")
    out = [cells[comp == c] for c in range(n_comp)]
    out.sort(key=lambda x: (-x.size, int(x[0])))
    return out


def composition(labels: Sequence, cells: np.ndarray, a: str, b: str, unlabeled: Iterable[str] = UNLABELED) -> dict:
    """Label composition of a component: counts and fractions of A, B, third-state and unlabelled cells.

    Third-state cells carry a label other than A, B and the ``unlabeled`` values; ``top_third_label``
    is the most frequent of them; ``counts`` has every label.
    """
    lab = _labels(labels)[cells]
    unl = set(unlabeled)
    vc = pd.Series(lab).value_counts()
    n = max(int(cells.size), 1)
    n_a, n_b = int(vc.get(a, 0)), int(vc.get(b, 0))
    n_unl = int(sum(v for kk, v in vc.items() if kk in unl))
    third = {kk: int(v) for kk, v in vc.items() if kk not in (a, b) and kk not in unl}
    n_third = int(sum(third.values()))
    return {"n": int(cells.size), "n_A": n_a, "n_B": n_b, "n_third": n_third, "n_unlabeled": n_unl,
            "frac_A": n_a / n, "frac_B": n_b / n, "frac_third": n_third / n, "frac_unlabeled": n_unl / n,
            "top_third_label": max(third, key=third.get) if third else "",
            "counts": {str(kk): int(v) for kk, v in vc.items()}}


def ab_axis(Z: np.ndarray, labels: Sequence, a: str, b: str, exclude: np.ndarray | None = None) -> np.ndarray:
    """Unit vector from the A centroid to the B centroid (cells in ``exclude``, e.g. the contact set, ignored)."""
    lab = _labels(labels)
    keep = np.ones(lab.size, dtype=bool) if exclude is None else ~np.asarray(exclude, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # no A or B cell outside the contact set -> NaN axis
        ma = np.asarray(Z)[(lab == a) & keep].mean(axis=0)
        mb = np.asarray(Z)[(lab == b) & keep].mean(axis=0)
    u = mb - ma
    nrm = np.linalg.norm(u)
    return u / nrm if nrm > 0 else u


def component_ordering(Z: np.ndarray, labels: Sequence, cells: np.ndarray, a: str, b: str, u: np.ndarray) -> dict:
    """Are a component's A- and B-labelled members ordered along the A-B axis?

    One-sided Mann-Whitney test that B-labelled members project further along ``u`` than A-labelled
    members (AUROC = P(proj_B > proj_A)). Fewer than two cells of either label: not assessable.
    """
    from scipy.stats import mannwhitneyu

    lab = _labels(labels)[cells]
    proj = np.asarray(Z)[cells] @ u
    pa, pb = proj[lab == a], proj[lab == b]
    if pa.size < 2 or pb.size < 2:
        return {"assessable": False, "n_A": int(pa.size), "n_B": int(pb.size), "auroc": np.nan, "p": np.nan}
    res = mannwhitneyu(pb, pa, alternative="greater", method="auto")
    return {"assessable": True, "n_A": int(pa.size), "n_B": int(pb.size), "auroc": float(res.statistic / (pa.size * pb.size)),
            "p": float(res.pvalue)}


# --------------------------------------------------------------------------- Interface test
@dataclass
class Gate1Params:
    """Interface-test thresholds. ``Gate1Params()`` is the locked profile; ``Gate1Params.locked()`` the same."""

    k: int = 30
    m: int = 3
    J_min: float = 0.5
    rho_min: float = 0.6
    n_min: int = 5
    assort_alpha: float | None = 0.01
    third_frac: float = 0.2
    n_perm: int = 200
    perm_quantile: float = 0.99
    pann_max: float | None = None  # optional simulated-doublet filter; not part of the locked profile

    @classmethod
    def locked(cls) -> "Gate1Params":
        d = section("gate1")
        return cls(**{kk: v for kk, v in d.items() if kk in cls.__dataclass_fields__})

    @classmethod
    def from_yaml(cls, path) -> "Gate1Params":
        import yaml

        d = yaml.safe_load(open(path))
        d = d.get("gate1", d)
        return cls(**{kk: v for kk, v in d.items() if kk in cls.__dataclass_fields__})


@dataclass
class Gate1Result:
    """Outcome of the interface test for one pair.

    ``gateway_cells``: cells of the kept components if the test passed, otherwise empty;
    ``candidate_cells``: the same cells regardless of the coherence decision; ``contact_cells``:
    the contact set C before component filtering; ``components``: one dict per kept component
    (cells, size, composition, third-state flag, A-B ordering statistics); ``s0`` / ``s``: the
    gateway score and its smoothed display version, per cell.
    """

    a: str
    b: str
    params: dict
    passed: bool
    coherence_pass: bool
    coherence: dict
    n_contact: int
    n_gateway: int
    flagged: bool
    components: list = field(default_factory=list)
    gateway_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False)
    contact_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False)
    candidate_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False)
    n_doublet_removed: int = 0
    s0: np.ndarray | None = field(default=None, repr=False)
    s: np.ndarray | None = field(default=None, repr=False)

    def components_table(self) -> pd.DataFrame:
        """One row per kept component (size, label fractions, third-state flag, ordering AUROC and p)."""
        rows = []
        for j, c in enumerate(self.components):
            comp = c["composition"]
            rows.append({"pair": f"{self.a}|{self.b}", "component": j, "size": c["size"], "frac_A": comp["frac_A"],
                         "frac_B": comp["frac_B"], "frac_third": comp["frac_third"], "frac_unlabeled": comp["frac_unlabeled"],
                         "top_third_label": comp["top_third_label"], "flagged_third_state": c["flagged"],
                         "ordering_auroc": c.get("ordering", {}).get("auroc", np.nan),
                         "ordering_p": c.get("ordering", {}).get("p", np.nan),
                         "label_counts": ";".join(f"{kk}:{v}" for kk, v in comp["counts"].items())})
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        return {"a": self.a, "b": self.b, "passed": self.passed, "coherence_pass": self.coherence_pass,
                **{f"coh_{kk}": v for kk, v in self.coherence.items() if kk not in ("n_A", "n_B")},
                "n_A": self.coherence.get("n_A"), "n_B": self.coherence.get("n_B"), "n_contact": self.n_contact,
                "n_components": len(self.components), "n_gateway": self.n_gateway,
                "n_candidate_ignoring_coherence": int(self.candidate_cells.size), "flagged_third_state": self.flagged}


class Gate1Precomputed:
    """Pair-level quantities that do not depend on the interface-test thresholds (reuse across settings)."""

    def __init__(self, idx: np.ndarray, labels: Sequence, a: str, b: str, Z: np.ndarray | None = None, n_perm: int = 200,
                 seed: int = 0, perm_quantile: float = 0.99, unlabeled: Iterable[str] = UNLABELED,
                 pann: np.ndarray | None = None, coherence: Coherence | None = None):
        self.idx, self.Z = idx, Z
        self.labels = _labels(labels)
        self.a, self.b = a, b
        self.c_a, self.c_b = neighbor_label_counts(idx, self.labels, a, b)
        self.coh = coherence if coherence is not None else pair_coherence(idx, self.labels, a, b, n_perm=n_perm, seed=seed,
                                                                           perm_quantile=perm_quantile)
        self.pann = None if pann is None else np.asarray(pann, dtype=np.float64)
        self.unlabeled = tuple(unlabeled)

    def coherence_pass(self, J_min: float, rho_min: float) -> bool:
        c = self.coh
        if not np.isfinite(c.J):
            return False
        return bool(c.J >= J_min and c.min_rho >= rho_min and c.J > c.J_null_q)

    def evaluate(self, p: Gate1Params) -> Gate1Result:
        """Apply the thresholds ``p``: contact set, components, A-B ordering and third-state flag."""
        coh_ok = self.coherence_pass(p.J_min, p.rho_min)
        C = contact_mask(self.c_a, self.c_b, p.m)
        contact = np.flatnonzero(C)
        Cf = C.copy()
        n_removed = 0
        if p.pann_max is not None and self.pann is not None and contact.size:
            rm = contact[self.pann[contact] > p.pann_max]
            Cf[rm] = False
            n_removed = int(rm.size)
        comps = [c for c in components_within(Cf, self.idx) if c.size >= p.n_min]
        # ordering statistics keyed by the component's smallest cell index (unique per component)
        order = {}
        if p.assort_alpha is not None and comps:
            if self.Z is None:
                raise ValueError("the A-B ordering check needs the representation Z")
            # A-B axis from the centroids of the A and B cells outside the contact set
            u = ab_axis(self.Z, self.labels, self.a, self.b, exclude=C)
            kept = []
            for c in comps:
                st = component_ordering(self.Z, self.labels, c, self.a, self.b, u)
                order[int(c[0])] = st
                if (not st["assessable"]) or st["p"] <= p.assort_alpha:
                    kept.append(c)
            comps = kept
        rows, flagged = [], False
        for c in comps:
            comp = composition(self.labels, c, self.a, self.b, self.unlabeled)
            fl = comp["frac_third"] > p.third_frac
            flagged |= bool(fl)
            row = {"cells": c, "size": int(c.size), "composition": comp, "flagged": bool(fl)}
            if int(c[0]) in order:
                row["ordering"] = order[int(c[0])]
            rows.append(row)
        # components are computed even when coherence fails (candidate_cells); gateway cells need both
        candidate = np.sort(np.concatenate(comps)) if comps else np.zeros(0, dtype=np.int64)
        passed = bool(coh_ok and len(comps) > 0)
        gateway = candidate if passed else np.zeros(0, dtype=np.int64)
        return Gate1Result(a=self.a, b=self.b, params=asdict(p), passed=passed, coherence_pass=coh_ok,
                           coherence=self.coh.summary(), n_contact=int(contact.size), n_gateway=int(gateway.size),
                           flagged=bool(flagged and passed), components=rows, gateway_cells=gateway, contact_cells=contact,
                           candidate_cells=candidate, n_doublet_removed=n_removed)


def gate1(labels: Sequence, a: str, b: str, Z: np.ndarray | None = None, params: Gate1Params | None = None,
          idx: np.ndarray | None = None, dist: np.ndarray | None = None, seed: int = 0, n_jobs: int = 4,
          with_ranking: bool = True, pann: np.ndarray | None = None) -> Gate1Result:
    """Run the interface test for the pair (a, b) on the representation ``Z``.

    A precomputed kNN (``idx``, and ``dist`` for the display score) with k = params.k may be given;
    ``Z`` is still needed for the A-B ordering check. Returns gateway cells (possibly none),
    components with label compositions, the third-state flag and the scores ``s0`` / ``s``.
    """
    params = params or Gate1Params.locked()
    if idx is None:
        if Z is None:
            raise ValueError("give Z (or idx and Z)")
        idx, dist = knn_graph(Z, k=params.k, n_jobs=n_jobs)
    if idx.shape[1] != params.k:
        raise ValueError(f"kNN has k={idx.shape[1]} but params.k={params.k}")
    pre = Gate1Precomputed(idx, labels, a, b, Z=Z, n_perm=params.n_perm, seed=seed, perm_quantile=params.perm_quantile, pann=pann)
    res = pre.evaluate(params)
    res.s0 = gateway_score(pre.c_a, pre.c_b, params.k)
    if with_ranking and dist is not None:
        rk = section("ranking")
        res.s = ppr_rank(res.s0, idx, dist, alpha=rk["alpha"], steps=rk["steps"])
    return res


def gate1_pairs(labels: Sequence, pairs: list, Z: np.ndarray, params: Gate1Params | None = None, seed: int = 0,
                n_jobs: int = 4) -> dict:
    """Interface test for several pairs on one representation (one kNN). Returns {(a, b): Gate1Result}."""
    params = params or Gate1Params.locked()
    idx, dist = knn_graph(Z, k=params.k, n_jobs=n_jobs)
    return {(a, b): gate1(labels, a, b, Z=Z, params=params, idx=idx, dist=dist, seed=seed, n_jobs=n_jobs) for a, b in pairs}
