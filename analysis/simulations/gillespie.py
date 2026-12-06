"""Multi-timescale Gillespie simulation (Methods, "Simulations"; Supplementary Note 2; Extended Data Fig. 2).

Exact stochastic simulation (thinning for the time-varying burst frequency) of bursty mRNA in single
cells observed at time tau_i relative to a monotone switch of their input u(t). Time unit: hours.

* u(t) = 0 (t < 0), 1 - exp(-t / tau_in) (t >= 0); tau_in = 0.5 h.
* Monotone genes: burst frequency k(t) = k_A + (k_B - k_A) u(t); geometric bursts on {0, 1, ...} with
  mean b = 4; decay gamma = ln 2 / h, h log-uniform on [1, 10] h. Stationary law NB(k/gamma, 1/(1+b)).
* IFFL: repressor Z (h 4 h; A level 1, B level 50 molecules); pulse genes Y_g with burst frequency
  k0_g + k1_g u(t) K^2 / (K^2 + Z(t)^2), K = 10, h_Y ~ U(0.5, 2) h, base 2 and induced 40 molecules.
  Z and all Y genes of a cell are simulated jointly.
* Every cell starts at t = 0 from the A stationary law (cells with tau <= 0 are drawn from it exactly).
* Background genes: stationary bursty (exact NB), median 5 molecules, log-sd 1.2.
* Capture: Binomial(m, p_i), p_i = min(1, 0.15 LogNormal(0, 0.3)); the held-out replicate is an independent
  Binomial(m, p_i) capture of the same molecules.
``speed`` s multiplies every rate (bursts, decays, 1/tau_in): the same trajectory runs s times faster in a
fixed observation window (used only by the fallback of the dwell-time experiment).
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np
import pandas as pd
from scipy import sparse

B_MEAN = 4.0
P_GEO = 1.0 / (1.0 + B_MEAN)
TAU_IN = 0.5
LN2 = math.log(2.0)


@nb.njit(cache=True)
def _seed(s):
    np.random.seed(s)


@nb.njit(cache=True)
def _mono(tau, m0, kA, kB, gam, tin):
    n = tau.size
    out = m0.copy()
    kmax = max(kA, kB)
    for c in range(n):
        T = tau[c]
        if T <= 0.0:
            continue
        m = m0[c]
        t = 0.0
        while True:
            lam = kmax + gam * m
            t += np.random.exponential(1.0 / lam)
            if t >= T:
                break
            r = np.random.random() * lam
            if r < gam * m:
                m -= 1
            else:
                k = kA + (kB - kA) * (1.0 - math.exp(-t / tin))
                if r - gam * m < k:
                    m += np.random.geometric(P_GEO) - 1
        out[c] = m
    return out


@nb.njit(cache=True)
def _iffl(tau, z0, y0, kZA, kZB, gZ, k0, k1, gY, K, tin):
    n, nY = y0.shape
    zo = z0.copy()
    yo = y0.copy()
    kZmax = max(kZA, kZB)
    kY = k0 + k1
    SkY = kY.sum()
    K2 = K * K
    for c in range(n):
        T = tau[c]
        if T <= 0.0:
            continue
        z = z0[c]
        y = y0[c].copy()
        t = 0.0
        while True:
            dz = gZ * z
            dy = 0.0
            for g in range(nY):
                dy += gY[g] * y[g]
            lam = kZmax + SkY + dz + dy
            t += np.random.exponential(1.0 / lam)
            if t >= T:
                break
            r = np.random.random() * lam
            if r < dz:
                z -= 1
                continue
            r -= dz
            if r < dy:
                acc = 0.0
                for g in range(nY):
                    acc += gY[g] * y[g]
                    if r < acc:
                        y[g] -= 1
                        break
                continue
            r -= dy
            u = 1.0 - math.exp(-t / tin)
            if r < kZmax:
                if r < kZA + (kZB - kZA) * u:
                    z += np.random.geometric(P_GEO) - 1
                continue
            r -= kZmax
            acc = 0.0
            hill = K2 / (K2 + z * z)
            for g in range(nY):
                if r < acc + kY[g]:
                    if r - acc < k0[g] + k1[g] * u * hill:
                        y[g] += np.random.geometric(P_GEO) - 1
                    break
                acc += kY[g]
        zo[c] = z
        yo[c] = y
    return zo, yo


def _stat_nb(rng, k, gam, size):
    """Stationary bursty birth-death law: NB(size = k/gamma, p = 1/(1+b))."""
    return rng.negative_binomial(k / gam, P_GEO, size=size)


def iffl_peak_time(K=10.0, hZ=4.0, hY=1.25, zA=1.0, zB=50.0, y0=2.0, y1=40.0, speed=1.0, t_max=20.0, dt=1e-3):
    """Peak time of the deterministic mean Y trajectory (mean-field Z), used for the time labels."""
    gZ, gY = LN2 / hZ * speed, LN2 / hY * speed
    z, y = zA, y0
    best, tb = y, 0.0
    t = 0.0
    while t < t_max:
        u = 1 - math.exp(-t * speed / TAU_IN)
        z += dt * (gZ * (zA + (zB - zA) * u) - gZ * z)
        y += dt * (gY * (y0 + y1 * u * K * K / (K * K + z * z)) - gY * y)
        t += dt
        if y > best:
            best, tb = y, t
    return tb, best


def simulate(seed: int, iffl: bool, n_cells=4000, n_mono=200, n_y=30, n_bg=1500, t_pre=20.0, t_post=60.0,
             speed=1.0, capture=0.15):
    """Simulate one replicate (cells observed at tau ~ U(-t_pre, t_post) h). ``iffl``: include the IFFL
    pulse genes (else monotone and background genes only). Labels: A if tau < t*, the IFFL peak time,
    else B; true interface cells: 0 <= tau <= 5 h. Cells with no counts in either capture are dropped.
    Returns a dict with ``counts`` and ``heldout`` (two independent captures, int32 CSR), ``cells``,
    ``genes``, ``labels``, ``tstar`` and ``molecules_mean``."""
    rng = np.random.default_rng(seed)
    _seed(seed % (2**31 - 1))
    tau = rng.uniform(-t_pre, t_post, n_cells)
    tin = TAU_IN / speed
    cols, types, hl, meanA, meanB = [], [], [], [], []
    # monotone genes
    h = 10 ** rng.uniform(0, 1, n_mono)
    hi = np.exp(rng.normal(np.log(30.0), 0.7, n_mono))
    fc = rng.uniform(3, 10, n_mono)
    up = np.arange(n_mono) < n_mono // 2
    terc = np.digitize(np.log10(h), [1 / 3, 2 / 3]) + 1
    for g in range(n_mono):
        gam = LN2 / h[g] * speed
        lA, lB = (hi[g] / fc[g], hi[g]) if up[g] else (hi[g], hi[g] / fc[g])
        kA, kB = lA * gam / B_MEAN, lB * gam / B_MEAN
        m0 = _stat_nb(rng, kA, gam, n_cells).astype(np.int64)
        cols.append(_mono(tau, m0, kA, kB, gam, tin))
        types.append(f"mono_{'up' if up[g] else 'down'}_t{terc[g]}")
        hl.append(h[g]); meanA.append(lA); meanB.append(lB)
    tstar, _ = iffl_peak_time(speed=speed)
    if iffl:
        gZ = LN2 / 4.0 * speed
        kZA, kZB = 1.0 * gZ / B_MEAN, 50.0 * gZ / B_MEAN
        hY = rng.uniform(0.5, 2.0, n_y)
        gY = LN2 / hY * speed
        k0 = 2.0 * gY / B_MEAN
        k1 = 40.0 * gY / B_MEAN
        z0 = _stat_nb(rng, kZA, gZ, n_cells).astype(np.int64)
        y0 = np.stack([_stat_nb(rng, k0[g], gY[g], n_cells) for g in range(n_y)], axis=1).astype(np.int64)
        z, y = _iffl(tau, z0, y0, kZA, kZB, gZ, k0, k1, gY, 10.0, tin)
        cols.append(z); types.append("iffl_Z"); hl.append(4.0); meanA.append(1.0); meanB.append(50.0)
        for g in range(n_y):
            cols.append(y[:, g]); types.append("peak"); hl.append(hY[g]); meanA.append(2.0); meanB.append(np.nan)
    lvl = np.exp(rng.normal(np.log(5.0), 1.2, n_bg))
    for g in range(n_bg):
        cols.append(rng.negative_binomial(lvl[g] / B_MEAN, P_GEO, size=n_cells))  # k/gamma = level/b
        types.append("background"); hl.append(np.nan); meanA.append(lvl[g]); meanB.append(lvl[g])
    M = np.stack(cols, axis=1).astype(np.int64)
    p = np.minimum(1.0, capture * np.exp(rng.normal(0, 0.3, n_cells)))
    X = rng.binomial(M, p[:, None])
    Xh = rng.binomial(M, p[:, None])
    keep = (X.sum(1) > 0) & (Xh.sum(1) > 0)
    genes = pd.DataFrame({"gene": [f"g{j:04d}" for j in range(M.shape[1])], "type": types, "half_life": hl,
                          "mean_A": meanA, "mean_B": meanB})
    labels = np.where(tau < tstar, "A", "B")
    cells = pd.DataFrame({"tau": tau, "capture": p, "label": labels, "role": np.where((tau >= 0) & (tau <= 5), "transition", labels),
                          "is_interface": (tau >= 0) & (tau <= 5), "is_doublet": False})
    return dict(counts=sparse.csr_matrix(X[keep].astype(np.int32)), heldout=sparse.csr_matrix(Xh[keep].astype(np.int32)),
                cells=cells[keep].reset_index(drop=True), genes=genes, labels=labels[keep], tstar=tstar,
                molecules_mean=M.mean(0))
