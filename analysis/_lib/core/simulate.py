"""Negative-binomial simulation generator and the interface-test calibration scenarios.

Model
-----
Y_ig ~ NB(mean = s_i * mu_g * exp(f_g(cell i)), size = theta) with theta = 10 by default.

* s_i: capture * LogNormal(0, 0.35) size factor.
* mu_g: baseline mean, log mu_g ~ N(-0.5, 1.2) (median total ~2,500 UMI per cell at capture 1
  for 2,000 genes).
* Gene classes (scaled to n_genes; 2,000 genes -> 100 increasing, 100 decreasing,
  50 peak, 50 trough, 1,700 background).
* Two-state geometry (P1, N1, N2, P1+D, S2, M1, endpoint dominance): each cell has a
  position w in [0, 1] (0 = state A, 1 = state B). Increasing genes: f = delta_g * w;
  decreasing genes: f = delta_g * (1 - w), with delta_g ~ U(1.0, 2.5) (natural log).
  Program activity act(w) = exp(-(w - c)^2 / (2 * 0.12^2)), c = 0.5 (pulse centre);
  peak genes f = +amplitude * act, trough genes f = -amplitude * act.
  Pure A cells have w = 0, pure B cells w = 1, and the n_T transition cells have
  w ~ U(0.1, 0.9) (a sparse bridge). Labels: A if w < 0.5 else B.
* Multi-branch hub (H1 / S8): anchors P, F1..F_nf; cell weights on the simplex;
  log-mean = sum_s w_s * (anchor shift). Decreasing genes are P markers (f = delta * w_P),
  increasing genes are split between fates (f = delta * w_Fj). Hub cells (2% of cells)
  have w ~ Dirichlet(40 * uniform) around the simplex centre, so their argmax labels are
  mixed; the program is active at the hub, act = exp(-||w - centre||^2 / (2 * 0.15^2)).
* Doublets (N2, P1+D): heterotypic A+B doublets are the sum of two fresh singlet count
  vectors (one A, one B; not otherwise in the data). Their summed library is kept, as for
  real doublets. Label: A or B at random (annotators cluster them into one side).

All functions are deterministic given ``seed``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

SCENARIOS = (
    "P1",  # true transition with n_T bridge cells and a transient program
    "S2",  # smooth continuum, no program
    "N1",  # P1 data with labels shuffled within A u B at ratio p_A
    "N2",  # disconnected A and B + 2% heterotypic doublets (S3)
    "P1+D",  # P1 + 2% heterotypic doublets
    "H1",  # progenitor splitting into n_fates fates through a hub (S8)
    "N3",  # one homogeneous population; labels from 2-means on the representation (S4)
    "M1",  # chain A -> M -> B with a thin annotated intermediate M
    "ED",  # endpoint dominance: flanks differ by high-copy genes, bridge has a low-copy module
)

INTERFACE_ROLES = ("transition", "hub", "M")


@dataclass
class SimData:
    counts: sparse.csr_matrix  # cells x genes, integer counts
    labels: np.ndarray  # str per cell
    cells: pd.DataFrame  # per-cell truth: role, w, act, size_factor, is_interface, is_doublet
    genes: pd.DataFrame  # per-gene truth: gene, type, base_mean, delta, amp
    pairs: list  # list of (a, b) queries
    scenario: str
    params: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return self.counts.shape[0]

    def to_anndata(self):
        import anndata as ad

        A = ad.AnnData(X=self.counts.astype(np.float32), obs=self.cells.copy(), var=self.genes.set_index("gene").copy())
        A.obs["label"] = pd.Categorical(self.labels)
        A.layers["counts"] = A.X.copy()
        return A


# ------------------------------------------------------------------------- genes
def gene_layout(n_genes: int = 2000) -> dict:
    """Counts per gene class, scaled from the 2,000-gene reference layout."""
    frac = {"increasing": 100, "decreasing": 100, "peak": 50, "trough": 50}
    out = {kk: int(round(v * n_genes / 2000)) for kk, v in frac.items()}
    out["background"] = n_genes - sum(out.values())
    return out


def _gene_table(n_genes, rng, amplitude, base_logmean=-0.5, base_logsd=1.2, delta_range=(1.0, 2.5)) -> pd.DataFrame:
    lay = gene_layout(n_genes)
    types = np.concatenate([np.repeat(t, lay[t]) for t in ("increasing", "decreasing", "peak", "trough", "background")])
    base = np.exp(rng.normal(base_logmean, base_logsd, size=n_genes))
    delta = np.where(np.isin(types, ["increasing", "decreasing"]), rng.uniform(*delta_range, size=n_genes), 0.0)
    amp = np.where(np.isin(types, ["peak", "trough"]), float(amplitude), 0.0)
    return pd.DataFrame(
        {"gene": [f"g{j:04d}" for j in range(n_genes)], "type": types, "base_mean": base, "delta": delta, "amp": amp}
    )


def _nb(mu: np.ndarray, theta: float, rng) -> np.ndarray:
    mu = np.maximum(mu, 1e-12)
    if not np.isfinite(theta):
        return rng.poisson(mu)
    return rng.negative_binomial(theta, theta / (theta + mu))


def _size_factors(n, capture, rng, sd=0.35):
    return capture * np.exp(rng.normal(0.0, sd, size=n))


def pulse(w: np.ndarray, center: float = 0.5, sd: float = 0.12) -> np.ndarray:
    return np.exp(-((w - center) ** 2) / (2 * sd**2))


def _two_state_logfc(genes: pd.DataFrame, w: np.ndarray, act: np.ndarray) -> np.ndarray:
    """f_g(cell) matrix (cells x genes) for the A-B geometry."""
    t = genes["type"].to_numpy()
    d = genes["delta"].to_numpy()
    a = genes["amp"].to_numpy()
    F = np.zeros((w.size, len(genes)))
    inc, dec = t == "increasing", t == "decreasing"
    pk, tr = t == "peak", t == "trough"
    F[:, inc] = w[:, None] * d[inc][None, :]
    F[:, dec] = (1 - w)[:, None] * d[dec][None, :]
    F[:, pk] = act[:, None] * a[pk][None, :]
    F[:, tr] = -act[:, None] * a[tr][None, :]
    return F


def _draw_two_state(genes, w, act, sf, theta, rng) -> np.ndarray:
    F = _two_state_logfc(genes, w, act)
    mu = sf[:, None] * genes["base_mean"].to_numpy()[None, :] * np.exp(F)
    return _nb(mu, theta, rng)


def _doublets_two_state(genes, n_d, capture, theta, rng, pulse_center, pulse_sd):
    """Sum of a fresh pure-A and a fresh pure-B singlet (library kept)."""
    if n_d == 0:
        return np.zeros((0, len(genes)), dtype=np.int64)
    zeros, ones = np.zeros(n_d), np.ones(n_d)
    Xa = _draw_two_state(genes, zeros, pulse(zeros, pulse_center, pulse_sd), _size_factors(n_d, capture, rng), theta, rng)
    Xb = _draw_two_state(genes, ones, pulse(ones, pulse_center, pulse_sd), _size_factors(n_d, capture, rng), theta, rng)
    return Xa + Xb


# ---------------------------------------------------------------------- scenarios
def simulate(
    scenario: str,
    n_cells: int = 5000,
    n_genes: int = 2000,
    n_T: int = 30,
    amplitude: float = 1.0,
    capture: float = 1.0,
    theta: float = 10.0,
    seed: int = 0,
    p_A: float = 0.5,
    doublet_frac: float = 0.02,
    hub_frac: float = 0.02,
    n_fates: int = 3,
    hub_conc: float = 40.0,
    m_window: tuple = (0.4, 0.6),
    pulse_center: float = 0.5,
    pulse_sd: float = 0.12,
    bridge_range: tuple = (0.1, 0.9),
    label_noise: float = 0.0,
    ed_params: dict | None = None,
) -> SimData:
    """Simulate one replicate of ``scenario`` (see ``SCENARIOS``).

    Parameters specific to scenarios: ``p_A`` (N1 class ratio), ``doublet_frac`` (N2, P1+D),
    ``hub_frac``/``n_fates``/``hub_conc`` (H1), ``m_window`` (M1: bridge positions labelled M;
    the M1 bridge has ``n_T`` cells, default 100 recommended), ``pulse_center`` (S7 displaced
    pulse), ``label_noise`` (S7: fraction of bridge-cell labels flipped), ``ed_params`` (ED).
    For N3 the returned labels are a placeholder: call :func:`two_means_labels` on the
    representation, then query ('A', 'B').
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}; choose from {SCENARIOS}")
    rng = np.random.default_rng(seed)
    params = dict(
        scenario=scenario, n_cells=n_cells, n_genes=n_genes, n_T=n_T, amplitude=amplitude, capture=capture,
        theta=theta, seed=seed, p_A=p_A, doublet_frac=doublet_frac, hub_frac=hub_frac, n_fates=n_fates,
        hub_conc=hub_conc, m_window=list(m_window), pulse_center=pulse_center, pulse_sd=pulse_sd,
        bridge_range=list(bridge_range), label_noise=label_noise,
    )
    if scenario == "H1":
        return _simulate_hub(n_cells, n_genes, amplitude, capture, theta, rng, hub_frac, n_fates, hub_conc, params)
    if scenario == "ED":
        return _simulate_endpoint_dominance(n_cells, n_genes, n_T, capture, theta, rng, ed_params or {}, params, bridge_range, pulse_center, pulse_sd)

    genes = _gene_table(n_genes, rng, amplitude if scenario not in ("S2", "N3") else 0.0)
    n_d = int(round(doublet_frac * n_cells)) if scenario in ("N2", "P1+D") else 0
    n_single = n_cells - n_d
    if scenario == "N3":
        w = np.zeros(n_single)
        role = np.repeat("homogeneous", n_single)
    elif scenario == "S2":
        w = rng.uniform(0, 1, size=n_single)
        role = np.repeat("continuum", n_single)
    else:
        nT = 0 if scenario == "N2" else int(n_T)
        n_a = (n_single - nT) // 2
        n_b = n_single - nT - n_a
        w = np.concatenate([np.zeros(n_a), rng.uniform(*bridge_range, size=nT), np.ones(n_b)])
        role = np.concatenate([np.repeat("A", n_a), np.repeat("transition", nT), np.repeat("B", n_b)])
    act = pulse(w, pulse_center, pulse_sd) if scenario not in ("S2", "N3") else np.zeros_like(w)
    sf = _size_factors(n_single, capture, rng)
    X = _draw_two_state(genes, w, act, sf, theta, rng)
    labels = np.where(w < 0.5, "A", "B").astype(object)
    if scenario == "M1":
        is_m = (role == "transition") & (w >= m_window[0]) & (w <= m_window[1])
        labels[is_m] = "M"
        role = np.where(is_m, "M", role)
    if label_noise > 0:
        tr = np.flatnonzero(role == "transition")
        flip = rng.choice(tr, size=int(round(label_noise * tr.size)), replace=False) if tr.size else np.zeros(0, int)
        labels[flip] = np.where(labels[flip] == "A", "B", "A")
    cells = pd.DataFrame({"role": role, "w": w, "act": act, "size_factor": sf, "is_doublet": False})
    if n_d:
        Xd = _doublets_two_state(genes, n_d, capture, theta, rng, pulse_center, pulse_sd)
        X = np.vstack([X, Xd])
        labels = np.concatenate([labels, rng.choice(np.array(["A", "B"], dtype=object), size=n_d)])
        cells = pd.concat(
            [cells, pd.DataFrame({"role": "doublet", "w": np.nan, "act": 0.0, "size_factor": np.nan, "is_doublet": True}, index=range(n_d))],
            ignore_index=True,
        )
    if scenario == "N1":
        n_lab_a = int(round(p_A * labels.size))
        perm = rng.permutation(labels.size)
        labels = np.repeat("B", labels.size).astype(object)
        labels[perm[:n_lab_a]] = "A"
    cells["is_interface"] = cells["role"].isin(INTERFACE_ROLES).to_numpy()
    cells["label"] = labels.astype(str)
    # shuffle cell order so that indices carry no information
    order = rng.permutation(X.shape[0])
    X = X[order]
    cells = cells.iloc[order].reset_index(drop=True)
    labels = cells["label"].to_numpy()
    return SimData(
        counts=sparse.csr_matrix(X.astype(np.int32)),
        labels=labels.astype(str),
        cells=cells,
        genes=genes,
        pairs=[("A", "B")],
        scenario=scenario,
        params=params,
    )


def _simulate_hub(n_cells, n_genes, amplitude, capture, theta, rng, hub_frac, n_fates, hub_conc, params) -> SimData:
    genes = _gene_table(n_genes, rng, amplitude)
    names = ["P"] + [f"F{j + 1}" for j in range(n_fates)]
    S = len(names)
    n_hub = int(round(hub_frac * n_cells))
    n_pure = n_cells - n_hub
    per = np.full(S, n_pure // S)
    per[: n_pure - per.sum()] += 1
    W = np.zeros((n_cells, S))
    pos = 0
    role = []
    for s in range(S):
        W[pos : pos + per[s], s] = 1.0
        role += [names[s]] * per[s]
        pos += per[s]
    center = np.full(S, 1.0 / S)
    W[pos:] = rng.dirichlet(hub_conc * center, size=n_hub)
    role += ["hub"] * n_hub
    role = np.array(role)
    t = genes["type"].to_numpy()
    d = genes["delta"].to_numpy()
    a = genes["amp"].to_numpy()
    fate_of_gene = np.full(len(genes), -1)
    inc_idx = np.flatnonzero(t == "increasing")
    fate_of_gene[inc_idx] = 1 + (np.arange(inc_idx.size) % n_fates)
    act = np.exp(-((W - center) ** 2).sum(axis=1) / (2 * 0.15**2))
    F = np.zeros((n_cells, len(genes)))
    dec = t == "decreasing"
    F[:, dec] = W[:, [0]] * d[dec][None, :]
    for s in range(1, S):
        g = fate_of_gene == s
        F[:, g] = W[:, [s]] * d[g][None, :]
    pk, tr = t == "peak", t == "trough"
    F[:, pk] = act[:, None] * a[pk][None, :]
    F[:, tr] = -act[:, None] * a[tr][None, :]
    sf = _size_factors(n_cells, capture, rng)
    mu = sf[:, None] * genes["base_mean"].to_numpy()[None, :] * np.exp(F)
    X = _nb(mu, theta, rng)
    labels = np.array(names)[W.argmax(axis=1)]
    fate = np.full(len(genes), "", dtype=object)
    fate[dec] = "P"
    fate[inc_idx] = [names[j] for j in fate_of_gene[inc_idx]]
    genes = genes.assign(fate=fate)
    cells = pd.DataFrame({"role": role, "w": W.max(axis=1), "act": act, "size_factor": sf, "is_doublet": False})
    for s, nm in enumerate(names):
        cells[f"w_{nm}"] = W[:, s]
    cells["is_interface"] = cells["role"].eq("hub").to_numpy()
    cells["label"] = labels
    order = rng.permutation(n_cells)
    X = X[order]
    cells = cells.iloc[order].reset_index(drop=True)
    return SimData(
        counts=sparse.csr_matrix(X.astype(np.int32)),
        labels=cells["label"].to_numpy().astype(str),
        cells=cells,
        genes=genes,
        pairs=[("P", f"F{j + 1}") for j in range(n_fates)],
        scenario="H1",
        params=params,
    )


def _simulate_endpoint_dominance(n_cells, n_genes, n_T, capture, theta, rng, ed, params, bridge_range, pulse_center, pulse_sd) -> SimData:
    """Endpoint dominance (graph-comparison regime). Levels are placeholders until measured at the real boundaries.

    ed keys: n_flank (40: half up in A, half up in B), flank_mean (200 UMI/cell, high copy),
    flank_delta (1.5, ln), n_bridge (50), bridge_off (0.02), bridge_on (3.0 UMI/cell),
    reverse (False: if True the bridge module is high copy and the flank genes low copy).
    """
    p = dict(n_flank=40, flank_mean=200.0, flank_delta=1.5, n_bridge=50, bridge_off=0.02, bridge_on=3.0, reverse=False)
    p.update(ed)
    params["ed_params"] = p
    if p["reverse"]:
        flank_mean, bridge_on, bridge_off = 3.0, p["flank_mean"], p["flank_mean"] * 0.01
    else:
        flank_mean, bridge_on, bridge_off = p["flank_mean"], p["bridge_on"], p["bridge_off"]
    nf, nb = int(p["n_flank"]), int(p["n_bridge"])
    n_bg = n_genes - nf - nb
    types = np.array(["increasing"] * (nf // 2) + ["decreasing"] * (nf - nf // 2) + ["peak"] * nb + ["background"] * n_bg)
    base = np.exp(rng.normal(-0.5, 1.2, size=n_genes))
    base[types == "increasing"] = flank_mean
    base[types == "decreasing"] = flank_mean
    base[types == "peak"] = bridge_off
    delta = np.where(np.isin(types, ["increasing", "decreasing"]), p["flank_delta"], 0.0)
    amp = np.where(types == "peak", np.log(bridge_on / bridge_off), 0.0)
    genes = pd.DataFrame({"gene": [f"g{j:04d}" for j in range(n_genes)], "type": types, "base_mean": base, "delta": delta, "amp": amp})
    n_a = (n_cells - n_T) // 2
    n_b = n_cells - n_T - n_a
    w = np.concatenate([np.zeros(n_a), rng.uniform(*bridge_range, size=n_T), np.ones(n_b)])
    role = np.concatenate([np.repeat("A", n_a), np.repeat("transition", n_T), np.repeat("B", n_b)])
    act = pulse(w, pulse_center, pulse_sd)
    sf = _size_factors(n_cells, capture, rng)
    X = _draw_two_state(genes, w, act, sf, theta, rng)
    labels = np.where(w < 0.5, "A", "B")
    cells = pd.DataFrame({"role": role, "w": w, "act": act, "size_factor": sf, "is_doublet": False})
    cells["is_interface"] = cells["role"].isin(INTERFACE_ROLES).to_numpy()
    cells["label"] = labels
    order = rng.permutation(n_cells)
    X = X[order]
    cells = cells.iloc[order].reset_index(drop=True)
    return SimData(sparse.csr_matrix(X.astype(np.int32)), cells["label"].to_numpy().astype(str), cells, genes, [("A", "B")], "ED", params)


# --------------------------------------------------------------------- utilities
def two_means_labels(Z: np.ndarray, seed: int = 0) -> np.ndarray:
    """N3 / S4: labels 'A'/'B' from 2-means on the representation."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(np.asarray(Z))
    return np.where(km.labels_ == 0, "A", "B")


def shuffle_labels(labels: np.ndarray, p_A: float, seed: int = 0, a: str = "A", b: str = "B") -> np.ndarray:
    """Random A/B labels at ratio p_A over the cells currently labelled a or b."""
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels).astype(object).copy()
    ab = np.flatnonzero(np.isin(lab, [a, b]))
    n_a = int(round(p_A * ab.size))
    perm = rng.permutation(ab)
    lab[ab] = b
    lab[perm[:n_a]] = a
    return lab.astype(str)
