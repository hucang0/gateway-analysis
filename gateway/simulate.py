"""Negative-binomial simulation generator (Methods, "Simulations").

Y_gi ~ NB(mean = s_i mu_g exp(f_g(t_i)), size theta = 10).

* s_i = capture x LogNormal(0, 0.35); log mu_g ~ N(-0.5, 1.2).
* 2,000 genes: 100 increasing, 100 decreasing, 50 peak, 50 trough, 1,700 background (scaled with n_genes).
* Two-state geometry: each cell has a bridge position w in [0, 1] (0 = state A, 1 = state B).
  Increasing genes f = delta_g w, decreasing f = delta_g (1 - w), delta_g ~ U(1.0, 2.5) (natural log).
  Transient genes follow a Gaussian pulse act(w) = exp(-(w - 0.5)^2 / (2 * 0.12^2)): peak genes
  f = +amplitude act, trough genes f = -amplitude act. Pure A cells have w = 0, pure B cells w = 1, the
  n_T transition cells w ~ U(0.1, 0.9). Labels: A if w < 0.5 else B.

Scenarios (paper names; generator names in brackets):
  S1 [P1]   transient program carried by n_T transition cells among N cells.
  S2 [S2]   smooth continuum (w ~ U(0, 1)), no program.
  S3 [N2]   disconnected A and B with 2% summed A+B doublets (labelled at random).
  S4 [N3]   one homogeneous population; labels by 2-means (:func:`two_means_labels`), shuffled
            50:50 labels (:func:`shuffle_labels`) or a random hyperplane (:func:`hyperplane_labels`).
  S5a       interface without a program next to a stable stress module (100 genes, +1.5 natural log,
            in a random 10% of cells).
  S5b       interface without a program next to a stable side population (5% of cells, annotated A,
            50 markers, +1.5).
  S7 [P1]   pulse centre 0.35 / 0.5 / 0.65 (``pulse_center``) and corrupted bridge labels (``label_noise``).
  S8 [H1]   hub with three or four fates (``n_fates``).
  S3 + transition [P1+D]: S1 with 2% doublets.
  [N1]      S1 geometry with labels assigned at random (a share ``p_A`` labelled A; interface-test
            calibration).

:func:`heldout_counts` draws the primary test counts of the simulations: an independent NB redraw of
every cell from its true mean. All functions are deterministic given ``seed``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

#: cell roles that count as true interface cells (``cells['is_interface']``)
INTERFACE_ROLES = ("transition", "hub", "M")
#: paper scenario name -> generator name
PAPER_NAMES = {"S1": "P1", "S2": "S2", "S3": "N2", "S4": "N3", "S5a": "S5a", "S5b": "S5b", "S7": "P1", "S8": "H1"}
#: seed offset of the held-out redraw, so that it never reuses the stream of the primary counts
HELDOUT_OFFSET = 10_000_000


@dataclass
class SimData:
    """One simulated dataset with its ground truth (cells in random order)."""

    counts: sparse.csr_matrix   # cells x genes, integer counts
    mean: np.ndarray            # cells x genes, true NB mean
    labels: np.ndarray          # annotation per cell
    cells: pd.DataFrame         # truth per cell: role, w, act, size_factor, is_interface, is_doublet
    genes: pd.DataFrame         # truth per gene: gene, type, base_mean, delta, amp
    pairs: list
    scenario: str
    theta: float = 10.0
    params: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return self.counts.shape[0]


def gene_layout(n_genes: int = 2000) -> dict:
    """Number of genes per type, the 2,000-gene layout scaled to ``n_genes`` (background takes the rest)."""
    frac = {"increasing": 100, "decreasing": 100, "peak": 50, "trough": 50}
    out = {k: int(round(v * n_genes / 2000)) for k, v in frac.items()}
    out["background"] = n_genes - sum(out.values())
    return out


def _gene_table(n_genes, rng, amplitude, base_logmean=-0.5, base_logsd=1.2, delta_range=(1.0, 2.5)) -> pd.DataFrame:
    lay = gene_layout(n_genes)
    types = np.concatenate([np.repeat(t, lay[t]) for t in ("increasing", "decreasing", "peak", "trough", "background")])
    base = np.exp(rng.normal(base_logmean, base_logsd, size=n_genes))
    delta = np.where(np.isin(types, ["increasing", "decreasing"]), rng.uniform(*delta_range, size=n_genes), 0.0)
    amp = np.where(np.isin(types, ["peak", "trough"]), float(amplitude), 0.0)
    return pd.DataFrame({"gene": [f"g{j:04d}" for j in range(n_genes)], "type": types, "base_mean": base, "delta": delta, "amp": amp})


def _nb(mu, theta, rng):
    """NB draws with mean ``mu`` and size ``theta`` (Poisson for infinite theta)."""
    mu = np.maximum(mu, 1e-12)
    if not np.isfinite(theta):
        return rng.poisson(mu)
    return rng.negative_binomial(theta, theta / (theta + mu))


def _size_factors(n, capture, rng, sd=0.35):
    return capture * np.exp(rng.normal(0.0, sd, size=n))


def pulse(w, center: float = 0.5, sd: float = 0.12):
    """Transient activity act(w): Gaussian pulse of height 1 at ``center`` along the bridge position."""
    return np.exp(-((w - center) ** 2) / (2 * sd**2))


def _logfc(genes, w, act):
    """f_g(t_i) of the module docstring, cells x genes (natural log)."""
    t, d, a = genes["type"].to_numpy(), genes["delta"].to_numpy(), genes["amp"].to_numpy()
    F = np.zeros((w.size, len(genes)))
    inc, dec, pk, tr = t == "increasing", t == "decreasing", t == "peak", t == "trough"
    F[:, inc] = w[:, None] * d[inc][None, :]
    F[:, dec] = (1 - w)[:, None] * d[dec][None, :]
    F[:, pk] = act[:, None] * a[pk][None, :]
    F[:, tr] = -act[:, None] * a[tr][None, :]
    return F


def _mean(genes, w, act, sf):
    return sf[:, None] * genes["base_mean"].to_numpy()[None, :] * np.exp(_logfc(genes, w, act))


def simulate(scenario: str, n_cells: int = 5000, n_genes: int = 2000, n_T: int = 30, amplitude: float = 1.0,
             capture: float = 1.0, theta: float = 10.0, seed: int = 0, p_A: float = 0.5, doublet_frac: float = 0.02,
             hub_frac: float = 0.02, n_fates: int = 3, hub_conc: float = 40.0, pulse_center: float = 0.5,
             pulse_sd: float = 0.12, bridge_range=(0.1, 0.9), label_noise: float = 0.0, stress_frac: float = 0.10,
             n_stress: int = 100, stress_amp: float = 1.5, side_frac: float = 0.05, n_side: int = 50,
             side_amp: float = 1.5) -> SimData:
    """Simulate one dataset. ``scenario`` is a paper name (S1, S2, S3, S4, S5a, S5b, S7, S8) or a
    generator name (P1, S2, N1, N2, P1+D, N3, H1, S5a, S5b). For S4 the returned labels are a
    placeholder: relabel with :func:`two_means_labels`, :func:`shuffle_labels` or :func:`hyperplane_labels`."""
    scenario = PAPER_NAMES.get(scenario, scenario)
    rng = np.random.default_rng(seed)
    params = dict(scenario=scenario, n_cells=n_cells, n_genes=n_genes, n_T=n_T, amplitude=amplitude, capture=capture,
                  theta=theta, seed=seed, pulse_center=pulse_center, label_noise=label_noise)
    if scenario == "H1":
        return _hub(n_cells, n_genes, amplitude, capture, theta, rng, hub_frac, n_fates, hub_conc, params)
    if scenario not in ("P1", "S2", "N1", "N2", "P1+D", "N3", "S5a", "S5b"):
        raise ValueError(f"unknown scenario {scenario}")
    s5 = scenario in ("S5a", "S5b")
    genes = _gene_table(n_genes, rng, amplitude if scenario not in ("S2", "N3", "S5a", "S5b") else 0.0)
    n_d = int(round(doublet_frac * n_cells)) if scenario in ("N2", "P1+D") else 0
    n_side_cells = int(round(side_frac * n_cells)) if scenario == "S5b" else 0
    n_single = n_cells - n_d - n_side_cells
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
    if n_side_cells:
        w = np.concatenate([w, np.zeros(n_side_cells)])
        role = np.concatenate([role, np.repeat("side", n_side_cells)])
    act = pulse(w, pulse_center, pulse_sd) if scenario not in ("S2", "N3") else np.zeros_like(w)
    if s5:
        act = np.zeros_like(w)
    n_main = w.size
    sf = _size_factors(n_main, capture, rng)
    mu = _mean(genes, w, act, sf)
    extra = {}
    if s5:
        t = genes["type"].to_numpy().astype(object)
        bg = np.flatnonzero(t == "background")
        if scenario == "S5a":
            sg = bg[:n_stress]
            t[sg] = "stress"
            stressed = np.zeros(n_main, bool)
            stressed[rng.choice(n_main, size=int(round(stress_frac * n_main)), replace=False)] = True
            mu[np.ix_(stressed, sg)] *= np.exp(stress_amp)
            extra["stressed"] = stressed
        else:
            sg = bg[:n_side]
            t[sg] = "side_marker"
            side = role == "side"
            mu[np.ix_(side, sg)] *= np.exp(side_amp)
            extra["side"] = side
        genes = genes.assign(type=t.astype(str))
    X = _nb(mu, theta, rng)
    labels = np.where(w < 0.5, "A", "B").astype(object)
    if label_noise > 0:
        tr = np.flatnonzero(role == "transition")
        flip = rng.choice(tr, size=int(round(label_noise * tr.size)), replace=False) if tr.size else np.zeros(0, int)
        labels[flip] = np.where(labels[flip] == "A", "B", "A")
    cells = pd.DataFrame({"role": role, "w": w, "act": act, "size_factor": sf, "is_doublet": False})
    for k, v in extra.items():
        cells[k] = v
    if n_d:
        # summed doublets: one pure-A (w = 0) and one pure-B (w = 1) cell, drawn separately and added
        zeros, ones = np.zeros(n_d), np.ones(n_d)
        sfa = _size_factors(n_d, capture, rng)
        mua = _mean(genes, zeros, pulse(zeros, pulse_center, pulse_sd), sfa)
        Xa = _nb(mua, theta, rng)
        sfb = _size_factors(n_d, capture, rng)
        mub = _mean(genes, ones, pulse(ones, pulse_center, pulse_sd), sfb)
        Xb = _nb(mub, theta, rng)
        X = np.vstack([X, Xa + Xb])
        mu = np.vstack([mu, mua + mub])
        labels = np.concatenate([labels, rng.choice(np.array(["A", "B"], dtype=object), size=n_d)])
        cells = pd.concat([cells, pd.DataFrame({"role": "doublet", "w": np.nan, "act": 0.0, "size_factor": np.nan,
                                                "is_doublet": True}, index=range(n_d))], ignore_index=True)
    if scenario == "N1":
        n_lab_a = int(round(p_A * labels.size))
        perm = rng.permutation(labels.size)
        labels = np.repeat("B", labels.size).astype(object)
        labels[perm[:n_lab_a]] = "A"
    cells["is_interface"] = cells["role"].isin(INTERFACE_ROLES).to_numpy()
    cells["label"] = labels.astype(str)
    # shuffle cells so that position carries no information about role
    order = rng.permutation(X.shape[0])
    X, mu = X[order], mu[order]
    cells = cells.iloc[order].reset_index(drop=True)
    return SimData(sparse.csr_matrix(X.astype(np.int32)), mu, cells["label"].to_numpy().astype(str), cells, genes, [("A", "B")],
                   scenario, theta, params)


def _hub(n_cells, n_genes, amplitude, capture, theta, rng, hub_frac, n_fates, hub_conc, params) -> SimData:
    """Progenitor P splitting into n_fates fates through a hub (2% of cells, Dirichlet(40 x uniform)
    weights around the simplex centre); the program is active at the hub."""
    genes = _gene_table(n_genes, rng, amplitude)
    names = ["P"] + [f"F{j + 1}" for j in range(n_fates)]
    S = len(names)
    n_hub = int(round(hub_frac * n_cells))
    n_pure = n_cells - n_hub
    per = np.full(S, n_pure // S)
    per[: n_pure - per.sum()] += 1
    W = np.zeros((n_cells, S))
    pos, role = 0, []
    for s in range(S):
        W[pos:pos + per[s], s] = 1.0
        role += [names[s]] * per[s]
        pos += per[s]
    center = np.full(S, 1.0 / S)
    W[pos:] = rng.dirichlet(hub_conc * center, size=n_hub)
    role = np.array(role + ["hub"] * n_hub)
    t, d, a = genes["type"].to_numpy(), genes["delta"].to_numpy(), genes["amp"].to_numpy()
    fate_of_gene = np.full(len(genes), -1)
    inc_idx = np.flatnonzero(t == "increasing")
    fate_of_gene[inc_idx] = 1 + (np.arange(inc_idx.size) % n_fates)  # increasing genes dealt to the fates in turn
    # hub activity: Gaussian in the distance of the weight vector from the simplex centre (sd 0.15)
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
    X, mu = X[order], mu[order]
    cells = cells.iloc[order].reset_index(drop=True)
    return SimData(sparse.csr_matrix(X.astype(np.int32)), mu, cells["label"].to_numpy().astype(str), cells, genes,
                   [("P", f"F{j + 1}") for j in range(n_fates)], "H1", theta, params)


def heldout_counts(sim: SimData, seed: int) -> sparse.csr_matrix:
    """Independent NB redraw of every cell from its true mean (rng seed + 10,000,000)."""
    rng = np.random.default_rng(seed + HELDOUT_OFFSET)
    return sparse.csr_matrix(_nb(sim.mean, sim.theta, rng).astype(np.int32))


# ----------------------------------------------------------------------------- S4 labelings
def two_means_labels(Z, seed: int = 0) -> np.ndarray:
    """S4 labelling: k-means with two clusters on the representation (cluster 0 -> A)."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(np.asarray(Z))
    return np.where(km.labels_ == 0, "A", "B")


def shuffle_labels(labels, p_A: float = 0.5, seed: int = 0, a: str = "A", b: str = "B") -> np.ndarray:
    """S4 labelling: the A u B cells relabelled at random, a share ``p_A`` as A."""
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels).astype(object).copy()
    ab = np.flatnonzero(np.isin(lab, [a, b]))
    n_a = int(round(p_A * ab.size))
    perm = rng.permutation(ab)
    lab[ab] = b
    lab[perm[:n_a]] = a
    return lab.astype(str)


def hyperplane_labels(Z, seed: int = 0) -> np.ndarray:
    """Random hyperplane through the representation at a quantile ~ U(0.3, 0.7) (rng seed + 30,000,000)."""
    rng = np.random.default_rng(seed + 30_000_000)
    Z = np.asarray(Z)
    u = rng.normal(size=Z.shape[1])
    u /= np.linalg.norm(u)
    proj = (Z - Z.mean(0)) @ u
    thr = np.quantile(proj, rng.uniform(0.3, 0.7))
    return np.where(proj < thr, "A", "B")


def gene_recall(called: pd.DataFrame, genes: pd.DataFrame) -> dict:
    """Recall of peak (bell) and trough (valley) genes and the false-discovery proportion of the calls."""
    gt = genes.set_index("gene")["type"].reindex(called["gene"].astype(str)).to_numpy().astype(str)
    bell = called["bell"].to_numpy().astype(bool)
    valley = called["valley"].to_numpy().astype(bool)
    n_peak = int((genes["type"] == "peak").sum())
    n_trough = int((genes["type"] == "trough").sum())
    tp_b = int((bell & (gt == "peak")).sum())
    tp_v = int((valley & (gt == "trough")).sum())
    n_calls = int(bell.sum() + valley.sum())
    return {"n_bell": int(bell.sum()), "n_valley": int(valley.sum()), "peak_recall": tp_b / n_peak if n_peak else np.nan,
            "trough_recall": tp_v / n_trough if n_trough else np.nan,
            "fdp": (n_calls - tp_b - tp_v) / n_calls if n_calls else 0.0}
