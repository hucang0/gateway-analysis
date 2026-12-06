"""Fate references and same-library matched comparisons (Methods, "WOT same-day comparisons").

* :func:`pull_back_fate`: F_iPSC from transport maps by pulling back the terminal (day-18 iPSC) cells
  to earlier days: uniform initial mass over the terminal cells; each map row-normalised; the
  pulled-back mass written into a global vector that is renormalised to sum 1 after each step.
* :func:`fate_top_decile`: F_iPSC dichotomised at the 90th percentile of non-iPSC cells with
  F_iPSC > 0 on the same day.
* :func:`match_controls`: for each gateway cell up to five controls from the same sequencing library
  with the same cell-cycle phase and the nearest within-library library-size decile (at most two
  deciles apart), ties at random; a control may serve several gateway cells.
* :func:`mh_log_or`, :func:`matched_effect`: Mantel-Haenszel log odds ratio over 1:m matched sets
  with a 95% CI from 2,000 bootstrap resamples of matched sets within days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- transport-map fate
def pull_back_fate(cell_ids, day, terminal_mask, windows) -> np.ndarray:
    """Backward fate probability towards the terminal cells.

    ``windows``: list of (source ids, target ids, transport matrix (n_source x n_target)) in time
    order; the pull-back runs from the last window to the first. Returns one value per cell of
    ``cell_ids`` (0 for non-terminal cells that are not a window source). ``day`` is not used.
    """
    idx = pd.Index(np.asarray(cell_ids).astype(str))
    p = np.zeros(idx.size, dtype=np.float64)
    term = np.asarray(terminal_mask, dtype=bool)
    p[term] = 1.0 / max(int(term.sum()), 1)
    for src, tgt, T in reversed(list(windows)):
        T = np.asarray(T.todense() if hasattr(T, "todense") else T, dtype=np.float64)
        # row-normalised map: P[i, j] = share of source cell i's mass that goes to target j
        rs = T.sum(axis=1)
        P = np.zeros_like(T)
        ok_r = rs > 1e-12
        P[ok_r] = T[ok_r] / rs[ok_r, None]
        tpos = idx.get_indexer(np.asarray(tgt).astype(str))
        p2 = np.zeros(len(tgt))
        ok = tpos >= 0
        p2[ok] = p[tpos[ok]]
        p1 = P @ p2
        spos = idx.get_indexer(np.asarray(src).astype(str))
        ok = spos >= 0
        p[spos[ok]] = p1[ok]
        tot = p.sum()
        if tot > 0:
            p /= tot
    return p


def fate_top_decile(F, day, is_terminal_label, min_ref: int = 50) -> tuple[np.ndarray, pd.DataFrame]:
    """Y = 1 if F >= the 90th percentile of non-terminal-label cells with F > 0 on the same day
    (all cells with F > 0 of that day if fewer than ``min_ref``)."""
    F, day = np.asarray(F, float), np.asarray(day, float)
    non = ~np.asarray(is_terminal_label, dtype=bool)
    Y = np.zeros(F.size, dtype=np.int8)
    info = []
    for d in np.unique(day):
        m = day == d
        R = F[m & non & (F > 0)]
        fb = R.size < min_ref
        if fb:
            R = F[m & (F > 0)]
        q90 = float(np.percentile(R, 90)) if R.size else np.inf
        Y[m] = (F[m] >= q90).astype(np.int8)
        info.append({"day": d, "n_ref": int(R.size), "fallback_all_positive": fb, "q90": q90})
    return Y, pd.DataFrame(info)


# ----------------------------------------------------------------------------- matching
def within_library_decile(library, L) -> np.ndarray:
    """Decile of library size within each library: floor(10 (rank - 1) / n), ranks 'first'."""
    s = pd.DataFrame({"lib": np.asarray(library), "L": np.asarray(L, float)})
    r = s.groupby("lib")["L"].rank(method="first").to_numpy()
    n = s.groupby("lib")["L"].transform("size").to_numpy()
    return np.floor(10.0 * (r - 1) / n).astype(np.int16)


def match_controls(gateway, pool_mask, library, phase, decile, seed: int = 0, n_ctrl: int = 5, max_ddec: int = 2) -> list:
    """Per gateway cell: up to ``n_ctrl`` distinct pool cells of the same library and phase with
    |decile difference| <= ``max_ddec``, nearest decile first, ties at random. Returns list of
    control-index arrays (empty when no eligible control exists)."""
    rng = np.random.default_rng(seed)
    library, phase, decile = np.asarray(library), np.asarray(phase), np.asarray(decile)
    pool = np.flatnonzero(np.asarray(pool_mask, dtype=bool))
    groups = {k: v.to_numpy() for k, v in pd.Series(pool).groupby([library[pool], phase[pool]])}
    out = []
    # sampling with replacement across gateway cells: the same control may be matched to several of them
    for g in np.asarray(gateway):
        cand = groups.get((library[g], phase[g]))
        if cand is None:
            out.append(np.empty(0, np.int64))
            continue
        dd = np.abs(decile[cand].astype(np.int32) - int(decile[g]))
        ok = dd <= max_ddec
        cand, dd = cand[ok], dd[ok]
        if cand.size == 0:
            out.append(np.empty(0, np.int64))
            continue
        o = np.lexsort((rng.random(cand.size), dd))[:n_ctrl]  # sort by decile distance, random keys break ties
        out.append(cand[o].astype(np.int64))
    return out


def mh_log_or(y_gw, c_top, m) -> float:
    """Mantel-Haenszel log odds ratio over 1:m_i matched sets (y_gw in {0, 1}; c_top = controls with Y = 1)."""
    y_gw, c_top, m = (np.asarray(a, float) for a in (y_gw, c_top, m))
    # per set: a = y_gw, b = 1 - y_gw (gateway cell), c = c_top, d = m - c_top (controls); OR = sum(ad/n) / sum(bc/n)
    n = m + 1.0
    num = np.sum(y_gw * (m - c_top) / n)
    den = np.sum((1.0 - y_gw) * c_top / n)
    if den == 0 and num == 0:
        return float("nan")
    if den == 0:
        return float("inf")
    if num == 0:
        return float("-inf")
    return float(np.log(num / den))


def _order_ci(v, lo=0.025, hi=0.975):
    """Percentile interval from order statistics (NaN dropped; +-inf kept)."""
    v = np.sort(np.asarray(v, dtype=float))
    v = v[~np.isnan(v)]
    if v.size == 0:
        return (float("nan"), float("nan"))
    i_lo, i_hi = int(np.floor(lo * v.size)), int(np.ceil(hi * v.size)) - 1
    return float(v[min(max(i_lo, 0), v.size - 1)]), float(v[min(max(i_hi, 0), v.size - 1)])


def matched_effect(Y, gateway, controls: list, day, n_boot: int = 2000, seed: int = 0) -> dict:
    """MH log OR of the binary outcome ``Y`` between gateway cells and their matched controls, with a
    percentile CI from bootstrap resamples of matched sets within days."""
    Y, day = np.asarray(Y), np.asarray(day)
    sets = [(g, c) for g, c in zip(np.asarray(gateway), controls) if c.size > 0]
    if not sets:
        return {"n_sets": 0}
    g = np.array([s[0] for s in sets])
    yg = Y[g].astype(float)
    ctop = np.array([Y[c].sum() for _, c in sets], float)
    m = np.array([c.size for _, c in sets], float)
    lor = mh_log_or(yg, ctop, m)
    rng = np.random.default_rng(seed)
    strata = day[g]
    # bootstrap: resample matched sets with replacement within each day, keeping the per-day counts
    idx = np.empty((n_boot, g.size), dtype=np.int64)
    for s in pd.unique(strata):
        pos = np.flatnonzero(strata == s)
        idx[:, pos] = pos[rng.integers(0, pos.size, size=(n_boot, pos.size))]
    n_ = m + 1
    num = np.sum((yg * (m - ctop) / n_)[idx], axis=1)
    den = np.sum(((1 - yg) * ctop / n_)[idx], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lb = np.where((den == 0) & (num > 0), np.inf, np.where((num == 0) & (den > 0), -np.inf, np.log(num / den)))
    lb[(num == 0) & (den == 0)] = np.nan
    lo, hi = _order_ci(lb)
    return {"n_sets": int(g.size), "n_unmatched": int(len(controls) - g.size), "pct_top_gateway": 100 * float(yg.mean()),
            "pct_top_controls": 100 * float(ctop.sum() / m.sum()), "mh_log_or": lor, "ci_lo": lo, "ci_hi": hi}
