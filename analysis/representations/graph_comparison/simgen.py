"""Minimal NB simulator for the controlled graph comparison (Extended Data Fig. 5; figS4_graph_comparison.py).

Y_ig ~ NB(mean = s_i * mu_g * exp(f_g(t_i)), theta = 10)

Genes (2,000): 100 increasing, 100 decreasing, 50 peak, 50 trough, 1,700 background.
Cells (N = 5,000): n_A = n_B = (N - n_T)/2 with t ~ U(0, .4) (A) and U(.6, 1) (B); n_T transition
cells with t ~ U(.4, .6). Labels: "A" if t < .5 else "B". Truth: the transition cells.

  increasing  f = a_g * L(t),       L(t) = 1/(1 + exp(-(t - .5)/.05))
  decreasing  f = a_g * (1 - L(t))
  peak        f =  a_g * exp(-(t - .5)^2 / (2 * .05^2))
  trough      f = -a_g * exp(-(t - .5)^2 / (2 * .05^2))
  background  f = 0
  s_i = exp(N(0, sigma_L^2))

Regimes (levels from sim_levels.yaml, written once by freeze_levels.py from the measured atlas levels):
  P1   all mu_g from the background distribution; a = 1.5 (inc/dec), 1.0 (peak, trough)
  ED   inc/dec: high level ~ flank-marker own-flank level, ratio ~ own/other; mu = high/ratio; a = ln ratio
       peak:    peak level ~ bridge gateway level, ratio ~ gateway/flank;    mu = peak/ratio; a = ln ratio
  REV  inc/dec take the bridge distributions, peak takes the flank-marker distributions
  trough and background genes are identical in all regimes (background mu, trough a = 1.0).

Every per-gene draw is log-normal: log X ~ N(log median, sigma), sigma = (ln Q3 - ln Q1)/1.349.
Ratios are clipped at >= 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

N_INC, N_DEC, N_PEAK, N_TROUGH, N_BG = 100, 100, 50, 50, 1700
WIDTH = 0.05
PULSE_SD = 0.05
THETA = 10.0


def _ln(rng, q, size):
    """Draw from the log-normal with median q['median'] and quartiles q['q1'], q['q3']."""
    med, q1, q3 = float(q["median"]), float(q["q1"]), float(q["q3"])
    sigma = (np.log(q3) - np.log(q1)) / 1.349
    return np.exp(rng.normal(np.log(med), sigma, size))


def simulate(regime: str, seed: int, levels: dict, N: int = 5000, n_T: int = 30, return_mean: bool = False):
    """Draw one simulated dataset of regime P1, ED or REV.

    ``levels`` is the parsed sim_levels.yaml. Returns (Y, obs, var): Y is a CSR float32 count matrix (N x 2,000),
    obs has t, label ("A"/"B"), is_transition and size_factor per cell, var has type, mu and amp per gene.
    With ``return_mean`` the N x 2,000 matrix of NB means is returned as a fourth element (used by
    v2_gate_eval.py to draw independent held-out counts with ``heldout_counts``).
    """
    rng = np.random.default_rng(seed)
    nA = (N - n_T) // 2
    nB = N - n_T - nA
    t = np.concatenate([rng.uniform(0.0, 0.4, nA), rng.uniform(0.4, 0.6, n_T), rng.uniform(0.6, 1.0, nB)])
    is_T = np.r_[np.zeros(nA, bool), np.ones(n_T, bool), np.zeros(nB, bool)]
    perm = rng.permutation(N)  # shuffle so that cell order carries no information on t
    t, is_T = t[perm], is_T[perm]
    label = np.where(t < 0.5, "A", "B")

    G = N_INC + N_DEC + N_PEAK + N_TROUGH + N_BG
    gtype = np.array(["inc"] * N_INC + ["dec"] * N_DEC + ["peak"] * N_PEAK + ["trough"] * N_TROUGH + ["bg"] * N_BG)
    bg = levels["background_mean_umi"]
    mu = _ln(rng, bg, G)  # default base level for every gene (P1; trough/bg in all regimes)
    amp = np.zeros(G)
    amp[gtype == "inc"] = 1.5
    amp[gtype == "dec"] = 1.5
    amp[gtype == "peak"] = 1.0
    amp[gtype == "trough"] = 1.0

    flank = dict(level=levels["flank_marker_own_level"], ratio=levels["flank_marker_ratio_own_over_other"])
    bridge = dict(level=levels["bridge_gateway_level"], ratio=levels["bridge_ratio_gateway_over_flank"])
    # ED: increasing/decreasing genes take the measured flank-marker levels and ratios, peak genes the measured
    # levels of gateway-enriched TF/receptor genes; REV swaps the two. mu is the low level, amp = ln(high/low).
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

    L = 1.0 / (1.0 + np.exp(-(t - 0.5) / WIDTH))
    pulse = np.exp(-((t - 0.5) ** 2) / (2 * PULSE_SD ** 2))
    F = np.zeros((N, G))
    F[:, gtype == "inc"] = np.outer(L, amp[gtype == "inc"])
    F[:, gtype == "dec"] = np.outer(1 - L, amp[gtype == "dec"])
    F[:, gtype == "peak"] = np.outer(pulse, amp[gtype == "peak"])
    F[:, gtype == "trough"] = -np.outer(pulse, amp[gtype == "trough"])
    s = np.exp(rng.normal(0.0, float(levels["sd_log_library"]), N))
    mean = s[:, None] * mu[None, :] * np.exp(F)
    Y = rng.negative_binomial(THETA, THETA / (THETA + mean)).astype(np.float32)
    obs = pd.DataFrame({"t": t, "label": label, "is_transition": is_T, "size_factor": s},
                       index=[f"c{i}" for i in range(N)])
    var = pd.DataFrame({"type": gtype, "mu": mu, "amp": amp}, index=[f"g{j}_{gtype[j]}" for j in range(G)])
    if return_mean:  # used for the held-out gene-test readout; does not change any draw above
        return sparse.csr_matrix(Y), obs, var, mean
    return sparse.csr_matrix(Y), obs, var


def heldout_counts(mean: np.ndarray, seed: int) -> sparse.csr_matrix:
    """Independent NB redraw of every cell from the same means (ideal held-out replicate)."""
    rng = np.random.default_rng(seed)
    return sparse.csr_matrix(rng.negative_binomial(THETA, THETA / (THETA + mean)).astype(np.float32))
