"""Generator extension for the simulations (Methods, "Simulations").

The generator of ``_lib.core.simulate`` is imported as is. This module
re-runs its two-state and hub branches with the *same RNG call order* so that the counts are
byte-identical to ``simulate.simulate`` (checked during development), and additionally keeps
the true NB mean of every cell. The mean is needed for the held-out design: an
independent technical replicate drawn from the same truth (``heldout``).

Additional scenarios (not in ``_lib.core.simulate``):
  S5a  stress module: P1 geometry (n_T bridge cells, no transient program) plus a stable
       stress module (``n_stress`` genes taken from the background block, log-fold
       ``stress_amp``) active in a random ``stress_frac`` of all cells, independent of position.
  S5b  stable side population: P1 geometry without a program plus a stable side population
       (``side_frac`` of all cells) that sits at the A end (w = 0), is annotated A, and carries
       ``n_side`` marker genes (log-fold ``side_amp``).
Endpoint dominance uses the graph-comparison generator (``ed_simulate``), a copy of
``representations/graph_comparison/simgen.py`` with one added switch ``null_bridge`` that sets the bridge
(peak) amplitudes to zero *after* all draws, so the RNG stream is unchanged.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib.core import simulate as V  # noqa: E402

HELDOUT_OFFSET = 10_000_000


@dataclass
class SimX:
    counts: sparse.csr_matrix
    mean: np.ndarray  # cells x genes, true NB mean (float64)
    labels: np.ndarray
    cells: pd.DataFrame
    genes: pd.DataFrame  # columns gene, type (+ the other columns of simulate._gene_table)
    pairs: list
    scenario: str
    theta: float = 10.0
    params: dict = field(default_factory=dict)

    @property
    def n_cells(self):
        return self.counts.shape[0]


def _nb_mean(genes, w, act, sf):
    F = V._two_state_logfc(genes, w, act)
    return sf[:, None] * genes["base_mean"].to_numpy()[None, :] * np.exp(F)


def simulate(scenario: str, n_cells=5000, n_genes=2000, n_T=30, amplitude=1.0, capture=1.0, theta=10.0, seed=0,
             p_A=0.5, doublet_frac=0.02, hub_frac=0.02, n_fates=3, hub_conc=40.0, pulse_center=0.5, pulse_sd=0.12,
             bridge_range=(0.1, 0.9), label_noise=0.0,
             stress_frac=0.10, n_stress=100, stress_amp=1.5, side_frac=0.05, n_side=50, side_amp=1.5) -> SimX:
    """Same signature/semantics as ``simulate.simulate`` for P1, S2, N1, N2, P1+D, N3, H1 (including the
    displaced-pulse and label-noise options); adds S5a, S5b."""
    rng = np.random.default_rng(seed)
    params = dict(scenario=scenario, n_cells=n_cells, n_genes=n_genes, n_T=n_T, amplitude=amplitude, capture=capture,
                  theta=theta, seed=seed, p_A=p_A, doublet_frac=doublet_frac, hub_frac=hub_frac, n_fates=n_fates,
                  hub_conc=hub_conc, pulse_center=pulse_center, pulse_sd=pulse_sd, bridge_range=list(bridge_range),
                  label_noise=label_noise)
    if scenario == "H1":
        return _hub(n_cells, n_genes, amplitude, capture, theta, rng, hub_frac, n_fates, hub_conc, params)
    if scenario not in ("P1", "S2", "N1", "N2", "P1+D", "N3", "S5a", "S5b"):
        raise ValueError(scenario)
    s5 = scenario in ("S5a", "S5b")
    if s5:
        params.update(stress_frac=stress_frac, n_stress=n_stress, stress_amp=stress_amp, side_frac=side_frac,
                      n_side=n_side, side_amp=side_amp)
    genes = V._gene_table(n_genes, rng, amplitude if scenario not in ("S2", "N3", "S5a", "S5b") else 0.0)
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
    act = V.pulse(w, pulse_center, pulse_sd) if scenario not in ("S2", "N3") else np.zeros_like(w)
    if s5:
        act = np.zeros_like(w)  # no transient program in S5
    n_main = w.size
    sf = V._size_factors(n_main, capture, rng)
    mu = _nb_mean(genes, w, act, sf)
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
    X = V._nb(mu, theta, rng)
    labels = np.where(w < 0.5, "A", "B").astype(object)
    if label_noise > 0:
        tr = np.flatnonzero(role == "transition")
        flip = rng.choice(tr, size=int(round(label_noise * tr.size)), replace=False) if tr.size else np.zeros(0, int)
        labels[flip] = np.where(labels[flip] == "A", "B", "A")
    cells = pd.DataFrame({"role": role, "w": w, "act": act, "size_factor": sf, "is_doublet": False})
    for k, v in extra.items():
        cells[k] = v
    if n_d:
        zeros, ones = np.zeros(n_d), np.ones(n_d)
        sfa = V._size_factors(n_d, capture, rng)
        mua = _nb_mean(genes, zeros, V.pulse(zeros, pulse_center, pulse_sd), sfa)
        Xa = V._nb(mua, theta, rng)
        sfb = V._size_factors(n_d, capture, rng)
        mub = _nb_mean(genes, ones, V.pulse(ones, pulse_center, pulse_sd), sfb)
        Xb = V._nb(mub, theta, rng)
        X = np.vstack([X, Xa + Xb])
        mu = np.vstack([mu, mua + mub])
        labels = np.concatenate([labels, rng.choice(np.array(["A", "B"], dtype=object), size=n_d)])
        dcells = pd.DataFrame({"role": "doublet", "w": np.nan, "act": 0.0, "size_factor": np.nan, "is_doublet": True}, index=range(n_d))
        cells = pd.concat([cells, dcells], ignore_index=True)
    if scenario == "N1":
        n_lab_a = int(round(p_A * labels.size))
        perm = rng.permutation(labels.size)
        labels = np.repeat("B", labels.size).astype(object)
        labels[perm[:n_lab_a]] = "A"
    cells["is_interface"] = cells["role"].isin(V.INTERFACE_ROLES).to_numpy()
    cells["label"] = labels.astype(str)
    order = rng.permutation(X.shape[0])
    X, mu = X[order], mu[order]
    cells = cells.iloc[order].reset_index(drop=True)
    return SimX(sparse.csr_matrix(X.astype(np.int32)), mu, cells["label"].to_numpy().astype(str), cells, genes,
                [("A", "B")], scenario, theta, params)


def _hub(n_cells, n_genes, amplitude, capture, theta, rng, hub_frac, n_fates, hub_conc, params) -> SimX:
    """Copy of ``simulate._simulate_hub`` that keeps the mean (same RNG order)."""
    genes = V._gene_table(n_genes, rng, amplitude)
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
        W[pos: pos + per[s], s] = 1.0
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
    act = np.exp(-((W - center) ** 2).sum(axis=1) / (2 * 0.15 ** 2))
    F = np.zeros((n_cells, len(genes)))
    dec = t == "decreasing"
    F[:, dec] = W[:, [0]] * d[dec][None, :]
    for s in range(1, S):
        g = fate_of_gene == s
        F[:, g] = W[:, [s]] * d[g][None, :]
    pk, tr = t == "peak", t == "trough"
    F[:, pk] = act[:, None] * a[pk][None, :]
    F[:, tr] = -act[:, None] * a[tr][None, :]
    sf = V._size_factors(n_cells, capture, rng)
    mu = sf[:, None] * genes["base_mean"].to_numpy()[None, :] * np.exp(F)
    X = V._nb(mu, theta, rng)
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
    return SimX(sparse.csr_matrix(X.astype(np.int32)), mu, cells["label"].to_numpy().astype(str), cells, genes,
                [("P", f"F{j + 1}") for j in range(n_fates)], "H1", theta, params)


def heldout(sim: SimX, seed: int) -> sparse.csr_matrix:
    """Held-out design: an independent NB draw of every cell from its true mean
    (same cells, same truth; independent sampling noise). rng = default_rng(seed + 10,000,000)."""
    rng = np.random.default_rng(seed + HELDOUT_OFFSET)
    return sparse.csr_matrix(V._nb(sim.mean, sim.theta, rng).astype(np.int32))


# ------------------------------------------------------------------ endpoint dominance (graph-comparison generator)
N_INC, N_DEC, N_PEAK, N_TROUGH, N_BG = 100, 100, 50, 50, 1700
ED_WIDTH, ED_PULSE_SD, ED_THETA = 0.05, 0.05, 10.0


def _ln(rng, q, size):
    med, q1, q3 = float(q["median"]), float(q["q1"]), float(q["q3"])
    sigma = (np.log(q3) - np.log(q1)) / 1.349
    return np.exp(rng.normal(np.log(med), sigma, size))


def ed_simulate(regime: str, seed: int, levels: dict, N: int = 5000, n_T: int = 30, null_bridge: bool = False) -> SimX:
    """Copy of the graph-comparison ``simgen.simulate`` (identical draws). ``null_bridge`` zeroes the peak (bridge)
    amplitudes after all draws: the flanks keep the measured high-copy contrast, the bridge has no program."""
    rng = np.random.default_rng(seed)
    nA = (N - n_T) // 2
    nB = N - n_T - nA
    t = np.concatenate([rng.uniform(0.0, 0.4, nA), rng.uniform(0.4, 0.6, n_T), rng.uniform(0.6, 1.0, nB)])
    is_T = np.r_[np.zeros(nA, bool), np.ones(n_T, bool), np.zeros(nB, bool)]
    perm = rng.permutation(N)
    t, is_T = t[perm], is_T[perm]
    label = np.where(t < 0.5, "A", "B")
    G = N_INC + N_DEC + N_PEAK + N_TROUGH + N_BG
    gtype = np.array(["inc"] * N_INC + ["dec"] * N_DEC + ["peak"] * N_PEAK + ["trough"] * N_TROUGH + ["bg"] * N_BG)
    mu = _ln(rng, levels["background_mean_umi"], G)
    amp = np.zeros(G)
    amp[gtype == "inc"] = 1.5
    amp[gtype == "dec"] = 1.5
    amp[gtype == "peak"] = 1.0
    amp[gtype == "trough"] = 1.0
    flank = dict(level=levels["flank_marker_own_level"], ratio=levels["flank_marker_ratio_own_over_other"])
    bridge = dict(level=levels["bridge_gateway_level"], ratio=levels["bridge_ratio_gateway_over_flank"])
    if regime in ("ED", "REV"):
        fl, br = (flank, bridge) if regime == "ED" else (bridge, flank)
        m = (gtype == "inc") | (gtype == "dec")
        hi = _ln(rng, fl["level"], m.sum())
        r = np.maximum(_ln(rng, fl["ratio"], m.sum()), 1.0)
        mu[m] = hi / r
        amp[m] = np.log(r)
        m = gtype == "peak"
        hi = _ln(rng, br["level"], m.sum())
        r = np.maximum(_ln(rng, br["ratio"], m.sum()), 1.0)
        mu[m] = hi / r
        amp[m] = np.log(r)
    elif regime != "P1":
        raise ValueError(regime)
    if null_bridge:
        amp[gtype == "peak"] = 0.0
        amp[gtype == "trough"] = 0.0
    L = 1.0 / (1.0 + np.exp(-(t - 0.5) / ED_WIDTH))
    pulse = np.exp(-((t - 0.5) ** 2) / (2 * ED_PULSE_SD ** 2))
    F = np.zeros((N, G))
    F[:, gtype == "inc"] = np.outer(L, amp[gtype == "inc"])
    F[:, gtype == "dec"] = np.outer(1 - L, amp[gtype == "dec"])
    F[:, gtype == "peak"] = np.outer(pulse, amp[gtype == "peak"])
    F[:, gtype == "trough"] = -np.outer(pulse, amp[gtype == "trough"])
    s = np.exp(rng.normal(0.0, float(levels["sd_log_library"]), N))
    mean = s[:, None] * mu[None, :] * np.exp(F)
    Y = rng.negative_binomial(ED_THETA, ED_THETA / (ED_THETA + mean)).astype(np.float32)
    tmap = {"inc": "increasing", "dec": "decreasing", "peak": "peak", "trough": "trough", "bg": "background"}
    gt = np.array([tmap[x] for x in gtype])
    if null_bridge:
        gt = np.where(np.isin(gt, ["peak", "trough"]), "flat_bridge", gt)
    genes = pd.DataFrame({"gene": [f"g{j}_{gtype[j]}" for j in range(G)], "type": gt, "base_mean": mu, "amp": amp})
    cells = pd.DataFrame({"role": np.where(is_T, "transition", label), "w": t, "act": pulse, "size_factor": s,
                          "is_doublet": False, "is_interface": is_T, "label": label})
    return SimX(sparse.csr_matrix(Y.astype(np.int32)), mean, label.astype(str), cells, genes, [("A", "B")],
                f"{regime}{'-null' if null_bridge else ''}", ED_THETA,
                dict(regime=regime, seed=seed, N=N, n_T=n_T, null_bridge=null_bridge))
