"""Interface test: is there a localized interface between two annotated states?

Definitions (k = 30 Euclidean neighbours, the query cell excluded):

* c_A(i), c_B(i): number of A- and B-labelled cells among cell i's neighbours.
* s0(i) = min(c_A, c_B) / k.
* s = three personalised-PageRank smoothing steps of s0 (alpha = 0.5, inverse-distance
  weights, as in the top-percentile procedure). **Ranking/display only**; s never selects cells.
* Balanced pair coherence: for cells of A u B with c_A + c_B > 0,
  rho(i) = c_own(i) / (c_A(i) + c_B(i)); rho_A, rho_B = means within A and within B;
  J_AB = rho_A + rho_B - 1 (~0 for shuffled labels at any class ratio).
  Pass: J >= J_min, min(rho_A, rho_B) >= rho_min, and J above the 99th percentile of
  ``n_perm`` label permutations within A u B (kNN graph fixed).
* Contact set C = {i : min(c_A(i), c_B(i)) >= m}; cells of ANY label qualify.
* Optional doublet filter: contact cells with pANN > pann_max are removed (see ``doublets``).
* Connected components of the (symmetrised) kNN graph restricted to the filtered C;
  components with >= n_min cells survive.
* Optional assortativity filter (``assort_alpha``; on in the locked profile): a component survives
  only if its A-labelled cells lie on the A side of the A-B axis (one-sided Mann-Whitney p <=
  assort_alpha); components with fewer than 2 A or 2 B cells cannot be assessed and are kept.
* Third-state flag: a surviving component in which > 20% of cells carry a third label
  (neither A nor B, and not an "unlabelled" placeholder) is flagged
  "M-mediated or multi-lineage contact".

The interface test passes when coherence passes AND at least one component survives. Zero gateway
cells is an allowed answer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

DEFAULT_K = 30
#: label values treated as "no annotation" (not a third state); reported separately.
UNLABELED = ("", "nan", "NaN", "None", "NA", "unassigned", "Unassigned", "unknown", "Unknown")


# ----------------------------------------------------------------------------- kNN
def knn_graph(Z: np.ndarray, k: int = DEFAULT_K, n_jobs: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean kNN excluding the query cell. Returns (idx, dist), each (n, k).

    Handles duplicated coordinates: the query's own index is removed wherever it
    appears; if it is absent from the k+1 list (ties), the last neighbour is dropped.
    """
    from sklearn.neighbors import NearestNeighbors

    Z = np.ascontiguousarray(np.asarray(Z, dtype=np.float32))
    n = Z.shape[0]
    if n <= k:
        raise ValueError(f"need more than k={k} cells, got {n}")
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=n_jobs).fit(Z)
    dist, idx = nn.kneighbors(Z)
    self_mask = idx == np.arange(n)[:, None]
    has_self = self_mask.any(axis=1)
    self_mask[~has_self, -1] = True
    keep = ~self_mask
    idx = idx[keep].reshape(n, k)
    dist = dist[keep].reshape(n, k)
    idx_dtype = np.int32 if n < 2**31 - 1 else np.int64
    return idx.astype(idx_dtype), dist.astype(np.float32)


def query_knn(Z_ref: np.ndarray, Z_query: np.ndarray, k: int = DEFAULT_K, n_jobs: int = 6):
    """kNN of new points (not part of Z_ref) among Z_ref. Returns (idx, dist)."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=n_jobs).fit(
        np.asarray(Z_ref, dtype=np.float32)
    )
    dist, idx = nn.kneighbors(np.asarray(Z_query, dtype=np.float32))
    return idx.astype(np.int64), dist.astype(np.float32)


# ------------------------------------------------------------------- basic scores
def _as_str_labels(labels: Sequence) -> np.ndarray:
    lab = np.asarray(labels).astype(str)
    return lab


def neighbor_label_counts(idx: np.ndarray, labels: Sequence, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """c_A, c_B: counts of A- and B-labelled cells among each cell's neighbours."""
    lab = _as_str_labels(labels)
    is_a = lab == a
    is_b = lab == b
    c_a = is_a[idx].sum(axis=1).astype(np.int32)
    c_b = is_b[idx].sum(axis=1).astype(np.int32)
    return c_a, c_b


def s0_score(c_a: np.ndarray, c_b: np.ndarray, k: int = DEFAULT_K) -> np.ndarray:
    return np.minimum(c_a, c_b).astype(np.float64) / float(k)


def ppr_rank(s0: np.ndarray, idx: np.ndarray, dist: np.ndarray, alpha: float = 0.5, steps: int = 3) -> np.ndarray:
    """Personalised-PageRank smoothing of s0 (weights 1/(d + 1e-6), row-normalised, as in the original procedure).

    Used for ranking and display only.
    """
    n, k = idx.shape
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


def _rho_means(nbr: np.ndarray, is_a_all: np.ndarray, is_a_ab: np.ndarray, tot: np.ndarray, valid: np.ndarray):
    """rho_A, rho_B given A-membership of all cells (is_a_all) and of the A u B cells (is_a_ab)."""
    c_a = is_a_all[nbr].sum(axis=1)
    c_b = tot - c_a
    own = np.where(is_a_ab, c_a, c_b)
    rho = own[valid] / tot[valid]
    a_used = is_a_ab[valid]
    rho_a = rho[a_used].mean() if a_used.any() else np.nan
    rho_b = rho[~a_used].mean() if (~a_used).any() else np.nan
    return rho_a, rho_b, int(a_used.sum()), int((~a_used).sum())


def pair_coherence(
    idx: np.ndarray,
    labels: Sequence,
    a: str,
    b: str,
    n_perm: int = 200,
    seed: int = 0,
    perm_quantile: float = 0.99,
) -> Coherence:
    """Balanced pair coherence J_AB and its within-(A u B) label-permutation null."""
    lab = _as_str_labels(labels)
    is_a = lab == a
    is_b = lab == b
    ab = np.flatnonzero(is_a | is_b)
    n_a, n_b = int(is_a.sum()), int(is_b.sum())
    if n_a == 0 or n_b == 0:
        return Coherence(np.nan, np.nan, np.nan, np.nan, n_a, n_b, 0, 0, np.full(0, np.nan), np.nan, 1.0, perm_quantile)
    nbr = idx[ab]
    is_ab_all = is_a | is_b
    tot = is_ab_all[nbr].sum(axis=1)  # invariant under permutation within A u B
    valid = tot > 0
    rho_a, rho_b, na_used, nb_used = _rho_means(nbr, is_a, is_a[ab], tot, valid)
    J = rho_a + rho_b - 1.0
    rng = np.random.default_rng(seed)
    J_null = np.empty(n_perm)
    is_a_ab = is_a[ab]
    for p in range(n_perm):
        perm = rng.permutation(is_a_ab)
        is_a_perm = np.zeros_like(is_a)
        is_a_perm[ab] = perm
        ra, rb, _, _ = _rho_means(nbr, is_a_perm, perm, tot, valid)
        J_null[p] = ra + rb - 1.0
    q = float(np.quantile(J_null, perm_quantile)) if n_perm > 0 else np.nan
    p_perm = float((1 + np.sum(J_null >= J)) / (1 + n_perm)) if n_perm > 0 else np.nan
    return Coherence(
        float(rho_a), float(rho_b), float(J), float(min(rho_a, rho_b)), n_a, n_b, na_used, nb_used, J_null, q, p_perm, perm_quantile
    )


# ------------------------------------------------------------ contact set & parts
def contact_mask(c_a: np.ndarray, c_b: np.ndarray, m: int) -> np.ndarray:
    return np.minimum(c_a, c_b) >= m


def components_within(mask: np.ndarray, idx: np.ndarray) -> list[np.ndarray]:
    """Connected components of the symmetrised kNN graph restricted to ``mask`` (largest first)."""
    cells = np.flatnonzero(mask)
    if cells.size == 0:
        return []
    pos = -np.ones(mask.shape[0], dtype=np.int64)
    pos[cells] = np.arange(cells.size)
    nb = pos[idx[cells]]  # (n_c, k), -1 outside the set
    rows = np.repeat(np.arange(cells.size), idx.shape[1])
    cols = nb.ravel()
    keep = cols >= 0
    G = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.int8), (rows[keep], cols[keep])), shape=(cells.size, cells.size))
    n_comp, comp = connected_components(G, directed=True, connection="weak")
    out = [cells[comp == c] for c in range(n_comp)]
    out.sort(key=lambda x: (-x.size, int(x[0])))
    return out


def composition(labels: Sequence, cells: np.ndarray, a: str, b: str, unlabeled: Iterable[str] = UNLABELED) -> dict:
    """Label composition of a set of cells: counts and fractions of A, B, third labels and unlabelled
    placeholders, the most frequent third label, and the full label counts."""
    lab = _as_str_labels(labels)[cells]
    unl = set(unlabeled)
    vc = pd.Series(lab).value_counts()
    n = max(int(cells.size), 1)
    n_a = int(vc.get(a, 0))
    n_b = int(vc.get(b, 0))
    n_unl = int(sum(v for kk, v in vc.items() if kk in unl))
    third = {kk: int(v) for kk, v in vc.items() if kk not in (a, b) and kk not in unl}
    n_third = int(sum(third.values()))
    top_third = max(third, key=third.get) if third else ""
    return {
        "n": int(cells.size),
        "n_A": n_a,
        "n_B": n_b,
        "n_third": n_third,
        "n_unlabeled": n_unl,
        "frac_A": n_a / n,
        "frac_B": n_b / n,
        "frac_third": n_third / n,
        "frac_unlabeled": n_unl / n,
        "top_third_label": top_third,
        "counts": {str(kk): int(v) for kk, v in vc.items()},
    }


# ------------------------------------------------------- assortativity filter
def ab_axis(Z: np.ndarray, labels: Sequence, a: str, b: str, exclude: np.ndarray | None = None) -> np.ndarray:
    """Unit vector from the centroid of A cells to the centroid of B cells (cells in ``exclude`` ignored)."""
    lab = _as_str_labels(labels)
    keep = np.ones(lab.size, dtype=bool) if exclude is None else ~np.asarray(exclude, dtype=bool)
    ma = np.asarray(Z)[(lab == a) & keep].mean(axis=0)
    mb = np.asarray(Z)[(lab == b) & keep].mean(axis=0)
    u = mb - ma
    nrm = np.linalg.norm(u)
    return u / nrm if nrm > 0 else u


def component_assortativity(Z: np.ndarray, labels: Sequence, cells: np.ndarray, a: str, b: str, u: np.ndarray) -> dict:
    """Local label assortativity along the A-B axis within one contact component.

    Among the component's A- and B-labelled cells, AUROC = P(proj_B > proj_A) of their
    projections on ``u``; one-sided Mann-Whitney p (exact for small groups). A genuine interface
    has A-labelled contact cells on the A side (AUROC > 0.5); a randomly labelled island (e.g. a
    doublet cluster with labels split at random) has AUROC ~ 0.5. Components with < 2 cells of
    either label are 'not assessable'.
    """
    from scipy.stats import mannwhitneyu

    lab = _as_str_labels(labels)[cells]
    proj = np.asarray(Z)[cells] @ u
    pa, pb = proj[lab == a], proj[lab == b]
    if pa.size < 2 or pb.size < 2:
        return {"assessable": False, "n_A": int(pa.size), "n_B": int(pb.size), "auroc": np.nan, "p": np.nan}
    res = mannwhitneyu(pb, pa, alternative="greater", method="auto")
    return {"assessable": True, "n_A": int(pa.size), "n_B": int(pb.size), "auroc": float(res.statistic / (pa.size * pb.size)), "p": float(res.pvalue)}


# --------------------------------------------------------------------------- Interface test
@dataclass
class Gate1Params:
    """Interface-test parameters. The defaults are generic; the reported analyses load the locked
    profile from config/gate1_locked.yaml (``from_yaml``), which sets m = 3, J_min = 0.5,
    rho_min = 0.6, n_min = 5 and assort_alpha = 0.01."""

    m: int = 5
    J_min: float = 0.6
    rho_min: float = 0.7
    n_min: int = 10
    pann_max: float | None = None  # None: no doublet filter
    assort_alpha: float | None = None  # None: off. Otherwise the significance level of the component assortativity filter
    third_frac: float = 0.2
    k: int = DEFAULT_K
    n_perm: int = 200
    perm_quantile: float = 0.99

    @classmethod
    def from_yaml(cls, path) -> "Gate1Params":
        import yaml

        d = yaml.safe_load(open(path))
        d = d.get("gate1", d)
        keys = cls.__dataclass_fields__.keys()
        return cls(**{kk: v for kk, v in d.items() if kk in keys})


@dataclass
class Gate1Result:
    a: str
    b: str
    params: dict
    passed: bool
    coherence_pass: bool
    coherence: dict
    n_contact: int  # |C| before the doublet filter
    n_doublet_removed: int
    n_after_filter: int
    n_gateway: int  # cells in surviving components (0 if the interface test fails)
    flagged: bool
    components: list = field(default_factory=list)  # list of dicts (cells, size, composition, flagged)
    gateway_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False)
    contact_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False)
    removed_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False)
    candidate_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64), repr=False)
    s0: np.ndarray | None = field(default=None, repr=False)
    s: np.ndarray | None = field(default=None, repr=False)

    def components_table(self) -> pd.DataFrame:
        """One row per reported component: size, label fractions, third-state flag, assortativity."""
        rows = []
        for j, c in enumerate(self.components):
            comp = c["composition"]
            rows.append(
                {
                    "pair": f"{self.a}|{self.b}",
                    "component": j,
                    "size": c["size"],
                    "frac_A": comp["frac_A"],
                    "frac_B": comp["frac_B"],
                    "frac_third": comp["frac_third"],
                    "frac_unlabeled": comp["frac_unlabeled"],
                    "top_third_label": comp["top_third_label"],
                    "flagged_third_state": c["flagged"],
                    "assort_auroc": c.get("assortativity", {}).get("auroc", np.nan),
                    "assort_p": c.get("assortativity", {}).get("p", np.nan),
                    "label_counts": ";".join(f"{kk}:{v}" for kk, v in comp["counts"].items()),
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        """Flat dict of the pair-level result (one CSV row); cell arrays are not included."""
        return {
            "a": self.a,
            "b": self.b,
            "passed": self.passed,
            "coherence_pass": self.coherence_pass,
            **{f"coh_{kk}": v for kk, v in self.coherence.items() if kk not in ("n_A", "n_B")},
            "n_A": self.coherence.get("n_A"),
            "n_B": self.coherence.get("n_B"),
            "n_contact": self.n_contact,
            "n_doublet_removed": self.n_doublet_removed,
            "n_after_filter": self.n_after_filter,
            "n_components": len(self.components),
            "n_gateway": self.n_gateway,
            "n_candidate_ignoring_coherence": int(self.candidate_cells.size),
            "flagged_third_state": self.flagged,
        }


class Gate1Precomputed:
    """Pair-level quantities that do not depend on interface-test thresholds (for grid searches)."""

    def __init__(
        self,
        idx: np.ndarray,
        labels: Sequence,
        a: str,
        b: str,
        pann: np.ndarray | None = None,
        n_perm: int = 200,
        seed: int = 0,
        perm_quantile: float = 0.99,
        unlabeled: Iterable[str] = UNLABELED,
        Z: np.ndarray | None = None,
        coherence: "Coherence | None" = None,
    ):
        self.idx = idx
        self.Z = Z
        self.labels = _as_str_labels(labels)
        self.a, self.b = a, b
        self.k = idx.shape[1]
        self.c_a, self.c_b = neighbor_label_counts(idx, self.labels, a, b)
        # ``coherence`` lets callers reuse a cached result (same idx/labels/pair)
        self.coh = coherence if coherence is not None else pair_coherence(idx, self.labels, a, b, n_perm=n_perm, seed=seed, perm_quantile=perm_quantile)
        self.pann = None if pann is None else np.asarray(pann, dtype=np.float64)
        self.unlabeled = tuple(unlabeled)

    def coherence_pass(self, J_min: float, rho_min: float) -> bool:
        c = self.coh
        if not np.isfinite(c.J):
            return False
        return bool(c.J >= J_min and c.min_rho >= rho_min and c.J > c.J_null_q)

    def evaluate(self, p: Gate1Params, with_compositions: bool = True) -> Gate1Result:
        """Apply the thresholds in ``p`` to the precomputed counts and coherence.

        Order: coherence decision, contact set (min(c_A, c_B) >= m), doublet filter (pANN > pann_max
        removed), components with >= n_min cells, assortativity filter, third-state flag. With
        ``with_compositions=False`` only the third-label fraction is computed (faster, for grids).
        """
        coh_ok = self.coherence_pass(p.J_min, p.rho_min)
        C = contact_mask(self.c_a, self.c_b, p.m)
        contact = np.flatnonzero(C)
        removed = np.zeros(0, dtype=np.int64)
        Cf = C.copy()
        if p.pann_max is not None and self.pann is not None and contact.size:
            pc = self.pann[contact]
            if np.isnan(pc).any():
                raise ValueError("pANN missing for some contact cells")
            rm = pc > p.pann_max
            removed = contact[rm]
            Cf[removed] = False
        comps = components_within(Cf, self.idx)
        comps = [c for c in comps if c.size >= p.n_min]
        assort = {}
        if p.assort_alpha is not None and comps:
            if self.Z is None:
                raise ValueError("assortativity needs Z (pass Z= to Gate1Precomputed / gate1)")
            # the A-B axis is computed without the contact cells, so the tested cells do not define it
            u = ab_axis(self.Z, self.labels, self.a, self.b, exclude=C)
            kept = []
            for c in comps:
                st = component_assortativity(self.Z, self.labels, c, self.a, self.b, u)
                assort[int(c[0])] = st
                # components that cannot be assessed (< 2 A or < 2 B cells) are kept
                if (not st["assessable"]) or st["p"] <= p.assort_alpha:
                    kept.append(c)
            comps = kept
        comp_rows = []
        flagged = False
        for c in comps:
            if with_compositions:
                comp = composition(self.labels, c, self.a, self.b, self.unlabeled)
                fl = comp["frac_third"] > p.third_frac
            else:
                lab = self.labels[c]
                third = (lab != self.a) & (lab != self.b) & ~np.isin(lab, self.unlabeled)
                comp = {"frac_third": float(third.mean())}
                fl = comp["frac_third"] > p.third_frac
            flagged |= bool(fl)
            row = {"cells": c, "size": int(c.size), "composition": comp, "flagged": bool(fl)}
            if int(c[0]) in assort:
                row["assortativity"] = assort[int(c[0])]
            comp_rows.append(row)
        candidate = np.sort(np.concatenate(comps)) if comps else np.zeros(0, dtype=np.int64)
        passed = bool(coh_ok and len(comps) > 0)
        gateway = candidate if passed else np.zeros(0, dtype=np.int64)
        return Gate1Result(
            a=self.a,
            b=self.b,
            params=asdict(p),
            passed=passed,
            coherence_pass=coh_ok,
            coherence=self.coh.summary(),
            n_contact=int(contact.size),
            n_doublet_removed=int(removed.size),
            n_after_filter=int(Cf.sum()),
            n_gateway=int(gateway.size),
            flagged=bool(flagged and passed),
            components=comp_rows if passed or with_compositions else [],
            gateway_cells=gateway,
            contact_cells=contact,
            removed_cells=removed,
            candidate_cells=candidate,
        )


def gate1(
    labels: Sequence,
    a: str,
    b: str,
    params: Gate1Params | None = None,
    Z: np.ndarray | None = None,
    idx: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    pann: np.ndarray | None = None,
    seed: int = 0,
    n_jobs: int = 6,
    with_ranking: bool = True,
) -> Gate1Result:
    """Run the interface test for the pair (a, b).

    Provide either the representation ``Z`` or a precomputed kNN (``idx`` and, for the
    ranking score, ``dist``) with k = params.k. ``pann`` (per-cell, NaN allowed outside the
    contact set) activates the doublet filter when ``params.pann_max`` is not None.
    Returns cells (possibly none), components with label compositions, and flags.
    """
    params = params or Gate1Params()
    if idx is None:
        if Z is None:
            raise ValueError("give Z or idx")
        idx, dist = knn_graph(Z, k=params.k, n_jobs=n_jobs)
    if idx.shape[1] != params.k:
        raise ValueError(f"kNN has k={idx.shape[1]} but params.k={params.k}")
    pre = Gate1Precomputed(idx, labels, a, b, pann=pann, n_perm=params.n_perm, seed=seed, perm_quantile=params.perm_quantile, Z=Z)
    res = pre.evaluate(params, with_compositions=True)
    res.s0 = s0_score(pre.c_a, pre.c_b, params.k)
    if with_ranking and dist is not None:
        res.s = ppr_rank(res.s0, idx, dist)
    return res
