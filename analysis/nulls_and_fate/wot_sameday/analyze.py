#!/usr/bin/env python
"""WOT same-day comparisons: analyses A1-A3 (+ sensitivities, descriptive IPS comparisons); Methods, "WOT same-day
comparisons". Sources of Fig. 5a,b (A1, A2) and of Extended Data Fig. 11 (matching balance, A1 sensitivities and
by-label results); see run.py for A1-A3.

Matching: each gateway cell gets up to 5 controls of the same sequencing library and cell-cycle phase, with
full-depth (or test-fold) UMI depth within 2 within-library deciles; MET controls are the comparison of record
(role "criterion"), iPSC controls are descriptive. Controls come from outside the contact set of the same set.
Confidence intervals: bootstrap of matched sets within day strata (B = 2000), order-statistic 95% CI; for the A1
criterion also a re-matching bootstrap (B = 1000) that resamples cells within libraries and redraws controls.

    python analyze.py

Reads out/cells_<cond>.parquet (prep.py). Writes out/*.csv, out/verdict.json (read by evidence_table/scorecard.py),
out/figure_source/*.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as Lb  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAG = "analyze"
FIG = Lb.OUT / "figure_source"
FIG.mkdir(parents=True, exist_ok=True)

# (gateway column, contact-set column): primary = full-depth set, countsplit = count-split set, historical =
# top-percentile set of the original analysis
SETS = {"primary": ("gw_primary", "ct_primary"), "historical": ("gw_historical", "ct_historical"),
        "countsplit": ("gw_countsplit", "ct_countsplit")}


# ----------------------------------------------------------------------------- F_iPSC outcome
def fipsc_outcomes(tab: pd.DataFrame, reference: str):
    """Per-cell top-decile indicator Y and within-day percentile of F; per-day reference info.

    reference "nonIPS_pos": the non-iPSC cells of the day with F > 0 (all cells of the day with F > 0 if fewer
    than 50); "all_cells_day": every cell of the day, zeros included. Y = F >= 90th percentile of the reference;
    pct = mid-rank percentile of F within the reference (0-100).
    """
    F = tab.F.to_numpy(float)
    day = tab.day.to_numpy(float)
    nonips = tab.wot_fine.to_numpy() != "IPS"
    Y = np.zeros(len(tab), dtype=np.int8)
    pct = np.full(len(tab), np.nan)
    info = []
    for d in np.unique(day):
        m = day == d
        if reference == "nonIPS_pos":
            R = F[m & nonips & (F > 0)]
            fb = False
            if R.size < 50:
                R = F[m & (F > 0)]
                fb = True
        else:  # all cells of the day, all labels, zeros included
            R = F[m]
            fb = False
        R = np.sort(R)
        q90 = float(np.percentile(R, 90)) if R.size else np.inf
        x = F[m]
        Y[m] = (x >= q90).astype(np.int8)
        lo = np.searchsorted(R, x, side="left")
        hi = np.searchsorted(R, x, side="right")
        pct[m] = 100.0 * (lo + 0.5 * (hi - lo)) / max(R.size, 1)
        info.append({"reference": reference, "day": d, "n_ref": int(R.size), "fallback_all_pos": fb, "q90": q90,
                     "n_cells_day": int(m.sum())})
    return Y, pct, pd.DataFrame(info)


# ----------------------------------------------------------------------------- matching
_MATCH_CACHE: dict = {}


def matches(cond, tab, set_name, Lcol):
    """Matched MET and iPSC controls for the gateway cells of one set (cached), depth deciles from column Lcol.

    Both pools exclude the set's contact set. One generator (SEED_MATCH) draws the MET matches, then the iPSC
    matches. Returns {"gw", "dec", "MET", "IPS", "pool"} with the per-gateway (controls, |delta decile|) lists.
    """
    key = (cond, set_name, Lcol)
    if key not in _MATCH_CACHE:
        gw_col, ct_col = SETS[set_name]
        gw = np.flatnonzero(tab[gw_col].to_numpy())
        lib = tab.library.to_numpy()
        dec = Lb.within_library_decile(lib, tab[Lcol].to_numpy(float))
        ct = tab[ct_col].to_numpy()
        lab = tab.wot_fine.to_numpy()
        rng = np.random.default_rng(Lb.SEED_MATCH)
        mt = Lb.match_controls(gw, (lab == "MET") & ~ct, lib, tab.phase.to_numpy(), dec, rng)
        ip = Lb.match_controls(gw, (lab == "IPS") & ~ct, lib, tab.phase.to_numpy(), dec, rng)
        _MATCH_CACHE[key] = {"gw": gw, "dec": dec, "MET": mt, "IPS": ip,
                             "pool": {"MET": (lab == "MET") & ~ct, "IPS": (lab == "IPS") & ~ct}}
    return _MATCH_CACHE[key]


def matches_nn(cond, tab, set_name, Lcol):
    """Post hoc, descriptive: same library, nearest 5 on z-scored (S, G2M, log L) over all cells of the
    condition, any phase; with replacement across gateway cells. Checks the residual S/G2M score imbalance left by
    phase-category matching. The decile distances stored for these matches are placeholders (0)."""
    key = (cond, set_name, Lcol, "nn")
    if key not in _MATCH_CACHE:
        gw_col, ct_col = SETS[set_name]
        gw = np.flatnonzero(tab[gw_col].to_numpy())
        lib = tab.library.to_numpy()
        F = np.column_stack([tab.S.to_numpy(float), tab.G2M.to_numpy(float), np.log(tab[Lcol].to_numpy(float))])
        F = (F - F.mean(0)) / F.std(0)
        ct = tab[ct_col].to_numpy()
        lab = tab.wot_fine.to_numpy()
        out = {"gw": gw, "dec": Lb.within_library_decile(lib, tab[Lcol].to_numpy(float)),
               "pool": {"MET": (lab == "MET") & ~ct, "IPS": (lab == "IPS") & ~ct}}
        for pool in ("MET", "IPS"):
            res = []
            for g in gw:
                cand = np.flatnonzero(out["pool"][pool] & (lib == lib[g]))
                if cand.size == 0:
                    res.append((np.empty(0, np.int64), np.empty(0, np.int16))); continue
                d = np.sqrt(((F[cand] - F[g]) ** 2).sum(1))
                o = np.argsort(d, kind="stable")[:Lb.N_CTRL]
                res.append((cand[o].astype(np.int64), np.zeros(o.size, np.int16)))
            out[pool] = res
        _MATCH_CACHE[key] = out
    return _MATCH_CACHE[key]


def balance_rows(cond, tab, set_name, Lcol, M):
    """Matching diagnostics per pool: matched counts, control reuse, decile distances, and standardised mean
    differences of log depth, S and G2M before (pool cells in the gateway libraries) and after matching."""
    rows = []
    gw = M["gw"]
    libs = np.unique(tab.library.to_numpy()[gw])
    in_libs = np.isin(tab.library.to_numpy(), libs)
    logL = np.log(tab[Lcol].to_numpy(float))
    for pool in ("MET", "IPS"):
        mm = M[pool]
        nctl = np.array([c.size for c, _ in mm])
        matched = nctl > 0
        allc = np.concatenate([c for c, _ in mm]) if matched.any() else np.empty(0, np.int64)
        alld = np.concatenate([d for _, d in mm]) if matched.any() else np.empty(0, np.int16)
        before = np.flatnonzero(M["pool"][pool] & in_libs)
        r = {"condition": cond, "set": set_name, "depth": Lcol, "pool": pool, "n_gateway": int(gw.size),
             "n_matched": int(matched.sum()), "n_unmatched": int((~matched).sum()),
             "n_unmatched_no_pool_in_library": int(sum(1 for g, (c, _) in zip(gw, mm) if c.size == 0 and not
                                                       (M["pool"][pool] & (tab.library.to_numpy() == tab.library.to_numpy()[g])).any())),
             "mean_controls_per_matched": float(nctl[matched].mean()) if matched.any() else np.nan,
             "frac_matched_with_5": float((nctl[matched] == 5).mean()) if matched.any() else np.nan,
             "frac_draws_ddecile_0": float((alld == 0).mean()) if alld.size else np.nan,
             "frac_draws_ddecile_1": float((alld == 1).mean()) if alld.size else np.nan,
             "frac_draws_ddecile_2": float((alld == 2).mean()) if alld.size else np.nan,
             "n_draws": int(allc.size), "n_distinct_controls": int(np.unique(allc).size),
             "max_reuse": int(np.bincount(allc).max()) if allc.size else 0,
             "n_pool_in_libraries": int(before.size)}
        g_m = gw[matched]
        for v, x in (("logL", logL), ("S", tab.S.to_numpy(float)), ("G2M", tab.G2M.to_numpy(float))):
            r[f"smd_{v}_before"] = Lb.smd(x[gw], x[before]) if before.size > 1 else np.nan
            r[f"smd_{v}_after"] = Lb.smd(x[g_m], x[allc]) if allc.size > 1 else np.nan
        ph = tab.phase.to_numpy()
        r["phase_agreement"] = float(np.mean(np.repeat(ph[g_m], nctl[matched]) == ph[allc])) if allc.size else np.nan
        rows.append(r)
    return rows


def pairs_long(cond, set_name, Lcol, M):
    out = []
    for pool in ("MET", "IPS"):
        df = Lb.matched_long(M["gw"], M[pool], pool)
        df.insert(0, "depth", Lcol); df.insert(0, "set", set_name); df.insert(0, "condition", cond)
        out.append(df)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- A1 statistics
def a1_stats(tab, M, pool, Y, pct, rng_boot, rematch_rng=None, label_filter=None):
    """A1 effect sizes over the matched sets with >= 1 control (optionally gateway cells of one label only).

    Mantel-Haenszel log-OR of the top-decile indicator Y (gateway vs its controls) with a day-stratified
    bootstrap CI over matched sets; mean within-day percentile difference with its CI; the unconditional
    Haldane log-OR for reference; with rematch_rng, also the re-matching bootstrap CI.
    """
    gw = M["gw"]
    mm = M[pool]
    keep = np.array([c.size > 0 for c, _ in mm])
    if label_filter is not None:
        keep &= tab.wot_fine.to_numpy()[gw] == label_filter
    sets = [(g, c) for (g, (c, _)), k in zip(zip(gw, mm), keep) if k]
    r = {"n_sets": len(sets)}
    if not sets:
        return r
    g = np.array([s[0] for s in sets])
    yg = Y[g].astype(float)
    ctop = np.array([Y[c].sum() for _, c in sets], float)
    m = np.array([c.size for _, c in sets], float)
    dpct = np.array([pct[gg] - pct[c].mean() for gg, c in sets])
    day = tab.day.to_numpy()[g]
    r.update({"pct_top_gateway": 100 * yg.mean(), "pct_top_controls": 100 * float(np.sum(ctop) / np.sum(m)),
              "mh_log_or": Lb.mh_log_or(yg, ctop, m),
              "mean_pct_gateway": float(pct[g].mean()),
              "mean_pct_controls": float(np.mean([pct[c].mean() for _, c in sets])),
              "mean_pct_diff": float(dpct.mean())})
    a, b = yg.sum(), (1 - yg).sum()
    c_, d_ = ctop.sum(), (m - ctop).sum()
    r["haldane_log_or_unconditional"] = float(np.log(((a + .5) * (d_ + .5)) / ((b + .5) * (c_ + .5))))
    idx = Lb.strata_boot_index(day, Lb.B_BOOT, rng_boot)
    n_ = m + 1
    num = np.sum((yg * (m - ctop) / n_)[idx], axis=1)
    den = np.sum(((1 - yg) * ctop / n_)[idx], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lor_b = np.where((den == 0) & (num > 0), np.inf, np.where((num == 0) & (den > 0), -np.inf, np.log(num / den)))
    lor_b[(num == 0) & (den == 0)] = np.nan
    r["mh_log_or_lo"], r["mh_log_or_hi"] = Lb.order_ci(lor_b)
    r["boot_frac_inf"] = float(np.mean(np.isinf(lor_b)))
    r["boot_n_nan"] = int(np.isnan(lor_b).sum())
    dm = dpct[idx].mean(axis=1)
    r["mean_pct_diff_lo"], r["mean_pct_diff_hi"] = Lb.order_ci(dm)
    if rematch_rng is not None:
        r["rematch_lo"], r["rematch_hi"], r["rematch_frac_inf"] = rematch_boot(tab, M, pool, Y, rematch_rng)
    return r


def rematch_boot(tab, M, pool, Y, rng):
    """Re-matching bootstrap: within each library resample gateway cells and the pool, redraw controls."""
    gw = M["gw"]
    lib = tab.library.to_numpy()
    ph = tab.phase.to_numpy()
    dec = M["dec"]
    poolm = M["pool"][pool]
    per_lib = []
    for L_ in np.unique(lib[gw]):
        g = gw[lib[gw] == L_]
        p = np.flatnonzero(poolm & (lib == L_))
        per_lib.append((g, p))
    vals = np.empty(Lb.B_REMATCH)
    for b in range(Lb.B_REMATCH):
        num = den = 0.0
        for g, p in per_lib:
            gs = g[rng.integers(0, g.size, g.size)]
            if p.size == 0:
                continue
            ps = p[rng.integers(0, p.size, p.size)]
            ph_p, dec_p, y_p = ph[ps], dec[ps].astype(np.int32), Y[ps]
            for gg in gs:
                ok = (ph_p == ph[gg]) & (np.abs(dec_p - int(dec[gg])) <= Lb.MAX_DDEC)
                if not ok.any():
                    continue
                cand = np.flatnonzero(ok)
                dd = np.abs(dec_p[cand] - int(dec[gg]))
                o = cand[np.lexsort((rng.random(cand.size), dd))[:Lb.N_CTRL]]
                mi = o.size; ct = y_p[o].sum(); n_ = mi + 1.0
                num += Y[gg] * (mi - ct) / n_
                den += (1 - Y[gg]) * ct / n_
        vals[b] = np.inf if (den == 0 and num > 0) else (np.nan if den == 0 else (-np.inf if num == 0 else np.log(num / den)))
    lo, hi = Lb.order_ci(vals)
    return lo, hi, float(np.mean(np.isinf(vals)))


# ----------------------------------------------------------------------------- A2 statistics
def a2_stats(tab, M, pool, score_col, rng_boot, label_filter=None):
    """A2 effect sizes: mean over matched sets of (gateway score - mean score of its controls), day-stratified
    bootstrap CI, median, fraction of sets with the gateway cell above, and the difference in pooled-SD units."""
    gw = M["gw"]
    mm = M[pool]
    x = tab[score_col].to_numpy(float)
    keep = np.array([c.size > 0 for c, _ in mm])
    if label_filter is not None:
        keep &= tab.wot_fine.to_numpy()[gw] == label_filter
    sets = [(g, c) for (g, (c, _)), k in zip(zip(gw, mm), keep) if k]
    r = {"n_sets": len(sets)}
    if not sets:
        return r
    g = np.array([s[0] for s in sets])
    d = np.array([x[gg] - x[c].mean() for gg, c in sets])
    allc = np.concatenate([c for _, c in sets])
    sd = np.sqrt((np.var(x[g], ddof=1) + np.var(x[allc], ddof=1)) / 2) if g.size > 1 else np.nan
    idx = Lb.strata_boot_index(tab.day.to_numpy()[g], Lb.B_BOOT, rng_boot)
    lo, hi = Lb.order_ci(d[idx].mean(axis=1))
    r.update({"mean_gateway": float(x[g].mean()), "mean_controls": float(np.mean([x[c].mean() for _, c in sets])),
              "mean_diff": float(d.mean()), "mean_diff_lo": lo, "mean_diff_hi": hi,
              "median_diff": float(np.median(d)), "frac_sets_gw_above": float(np.mean(d > 0)),
              "std_diff_pooled_sd": float(d.mean() / sd) if sd and sd > 0 else np.nan})
    return r


# ----------------------------------------------------------------------------- A3 statistics
def a3_stats(tab, s_col, core_col, gw_col, exclude_col=None, rng=None, cond="", label=""):
    """A3: Spearman correlation of score s_col and core score core_col among the MET cells of each library that
    holds gateway cells (libraries with < 10 MET cells or a constant variable are skipped), pooled by inverse
    variance on Fisher z (lib.fisher_pool); bootstrap of cells within libraries for the CI.
    Returns (summary dict, per-library table)."""
    lib = tab.library.to_numpy()
    libs = np.unique(lib[tab[gw_col].to_numpy()])
    met = tab.wot_fine.to_numpy() == "MET"
    if exclude_col is not None:
        met &= ~tab[exclude_col].to_numpy()
    s = tab[s_col].to_numpy(float)
    y = tab[core_col].to_numpy(float)
    per = []
    used = []
    for L_ in libs:
        cells_l = np.flatnonzero(met & (lib == L_))
        row = {"condition": cond, "analysis": label, "library": L_, "n_met": int(cells_l.size),
               "day": float(tab.day.to_numpy()[lib == L_][0]),
               "n_gateway_in_library": int((tab[gw_col].to_numpy() & (lib == L_)).sum()),
               "n_s_positive": int((s[cells_l] > 0).sum()) if cells_l.size else 0}
        if cells_l.size < 10 or np.ptp(s[cells_l]) == 0 or np.ptp(y[cells_l]) == 0:
            row.update({"rho": np.nan, "included": False,
                        "reason": "n<10" if cells_l.size < 10 else "constant s" if np.ptp(s[cells_l]) == 0 else "constant core"})
        else:
            row.update({"rho": Lb.spearman(s[cells_l], y[cells_l]), "included": True, "reason": ""})
            used.append(cells_l)
        per.append(row)
    per = pd.DataFrame(per)
    inc = per[per.included]
    rho_p, zs, p = Lb.fisher_pool(inc.rho.to_numpy(), inc.n_met.to_numpy())
    r = {"condition": cond, "analysis": label, "s": s_col, "core": core_col, "n_libraries_with_gateway": int(libs.size),
         "n_libraries_included": int(len(inc)), "n_met_cells": int(inc.n_met.sum()), "rho_pooled": rho_p,
         "z": zs, "p_two_sided": p, "n_lib_rho_pos": int((inc.rho > 0).sum()),
         "rho_unweighted_median": float(inc.rho.median()) if len(inc) else np.nan}
    if rng is not None and used:
        boots = np.empty(Lb.B_BOOT)
        for b in range(Lb.B_BOOT):
            rh, ns = [], []
            for cl in used:
                pick = cl[rng.integers(0, cl.size, cl.size)]
                rr = Lb.spearman(s[pick], y[pick])
                if np.isfinite(rr):
                    rh.append(rr); ns.append(cl.size)
            boots[b] = Lb.fisher_pool(np.array(rh), np.array(ns))[0] if rh else np.nan
        r["rho_lo"], r["rho_hi"] = Lb.order_ci(boots)
    return r, per


# ----------------------------------------------------------------------------- driver
def main():
    """Matching, A1-A3 for both conditions, result tables, figure-source tables and verdict.json."""
    a1_rows, a2_rows, a3_rows, a3_lib, bal_rows, lab_rows, ref_info = [], [], [], [], [], [], []
    pairs = []
    fig_a1, fig_a2, fig_a3 = [], [], []
    for cond in Lb.CONDS:
        tab = Lb.cells(cond)
        Lb.log(TAG, f"{cond}: {len(tab)} cells")
        Yp, pctp, inf_p = fipsc_outcomes(tab, "nonIPS_pos")
        Ya, pcta, inf_a = fipsc_outcomes(tab, "all_cells_day")
        inf_p.insert(0, "condition", cond); inf_a.insert(0, "condition", cond)
        ref_info += [inf_p, inf_a]
        # ---------------- matching
        for set_name, Lcol in (("primary", "L"), ("historical", "L"), ("countsplit", "L"), ("countsplit", "L_test")):
            matches(cond, tab, set_name, Lcol)
        matches_nn(cond, tab, "primary", "L"); matches_nn(cond, tab, "countsplit", "L_test")
        for key, M in list(_MATCH_CACHE.items()):
            cn, sn, lc = key[:3]
            if cn != cond:
                continue
            tagged = lc if len(key) == 3 else f"{lc}|posthoc_nn"
            bal_rows += [dict(r, depth=tagged) for r in balance_rows(cond, tab, sn, lc, M)]
            pairs.append(pairs_long(cond, sn, tagged, M))
        # ---------------- A1
        # role "criterion": full-depth set, MET controls, non-iPSC F > 0 reference; other sets and references are
        # sensitivities, iPSC controls descriptive
        for set_name in ("primary", "historical", "countsplit"):
            M = matches(cond, tab, set_name, "L")
            for pool in ("MET", "IPS"):
                for ref, Y, pct in (("nonIPS_pos", Yp, pctp), ("all_cells_day", Ya, pcta)):
                    role = ("criterion" if (set_name == "primary" and pool == "MET" and ref == "nonIPS_pos") else
                            "descriptive_IPS" if pool == "IPS" else "sensitivity")
                    rr = np.random.default_rng(Lb.SEED_REMATCH_A1) if role == "criterion" else None
                    r = a1_stats(tab, M, pool, Y, pct, np.random.default_rng(Lb.SEED_BOOT_A1), rematch_rng=rr)
                    a1_rows.append({"condition": cond, "set": set_name, "pool": pool, "reference": ref, "role": role,
                                    "n_gateway": int(M["gw"].size), **r})
                    Lb.log(TAG, f"A1 {cond} {set_name} {pool} {ref}: logOR {r.get('mh_log_or')} "
                                f"[{r.get('mh_log_or_lo')}, {r.get('mh_log_or_hi')}]")
            # by label (descriptive; primary reference)
            if set_name == "primary":
                Mn = matches_nn(cond, tab, "primary", "L")
                for pool in ("MET", "IPS"):
                    r = a1_stats(tab, Mn, pool, Yp, pctp, np.random.default_rng(Lb.SEED_BOOT_A1))
                    a1_rows.append({"condition": cond, "set": set_name, "pool": pool, "reference": "nonIPS_pos",
                                    "role": "posthoc_nn_S_G2M_logL", "n_gateway": int(Mn["gw"].size), **r})
                    Lb.log(TAG, f"A1 posthoc nn {cond} {pool}: logOR {r.get('mh_log_or')} [{r.get('mh_log_or_lo')}, {r.get('mh_log_or_hi')}]")
                for lab_, pool in (("MET", "MET"), ("IPS", "IPS"), ("MET", "IPS"), ("IPS", "MET")):
                    r = a1_stats(tab, M, pool, Yp, pctp, np.random.default_rng(Lb.SEED_BOOT_A1), label_filter=lab_)
                    lab_rows.append({"condition": cond, "test": "A1_F_iPSC", "set": set_name, "gateway_label": lab_,
                                     "pool": pool, **r})
        # figure source A1 (primary set)
        M = matches(cond, tab, "primary", "L")
        for i, g in enumerate(M["gw"]):
            fig_a1.append({"condition": cond, "set_id": i, "cell": int(g), "role": "gateway", "label": tab.wot_fine.iat[g],
                           "day": tab.day.iat[g], "library": tab.library.iat[g], "F": tab.F.iat[g],
                           "F_pct_within_day": pctp[g], "top_decile": int(Yp[g])})
            for pool in ("MET", "IPS"):
                for c in M[pool][i][0]:
                    fig_a1.append({"condition": cond, "set_id": i, "cell": int(c), "role": f"{pool}_control",
                                   "label": tab.wot_fine.iat[c], "day": tab.day.iat[c], "library": tab.library.iat[c],
                                   "F": tab.F.iat[c], "F_pct_within_day": pctp[c], "top_decile": int(Yp[c])})
        # ---------------- A2
        # criterion: count-split set, matched on test-fold depth, score on the test fold (counts not used to select
        # the cells); full-depth scores of the other sets are not held out
        for set_name, Lcol, score_col in (("countsplit", "L_test", "pluri_test"), ("primary", "L", "pluri_full"),
                                          ("historical", "L", "pluri_full")):
            M = matches(cond, tab, set_name, Lcol)
            for pool in ("MET", "IPS"):
                role = ("criterion" if (set_name == "countsplit" and pool == "MET") else
                        "descriptive_IPS" if pool == "IPS" else "sensitivity_not_held_out")
                r = a2_stats(tab, M, pool, score_col, np.random.default_rng(Lb.SEED_BOOT_A2))
                a2_rows.append({"condition": cond, "set": set_name, "score": score_col, "match_depth": Lcol, "pool": pool,
                                "role": role, "n_gateway": int(M["gw"].size), **r})
                Lb.log(TAG, f"A2 {cond} {set_name} {pool}: diff {r.get('mean_diff')} [{r.get('mean_diff_lo')}, {r.get('mean_diff_hi')}]")
            if set_name == "countsplit":
                Mn = matches_nn(cond, tab, "countsplit", "L_test")
                for pool in ("MET", "IPS"):
                    r = a2_stats(tab, Mn, pool, score_col, np.random.default_rng(Lb.SEED_BOOT_A2))
                    a2_rows.append({"condition": cond, "set": set_name, "score": score_col, "match_depth": "L_test",
                                    "pool": pool, "role": "posthoc_nn_S_G2M_logL", "n_gateway": int(Mn["gw"].size), **r})
                for lab_, pool in (("MET", "MET"), ("IPS", "IPS"), ("MET", "IPS"), ("IPS", "MET")):
                    r = a2_stats(tab, M, pool, score_col, np.random.default_rng(Lb.SEED_BOOT_A2), label_filter=lab_)
                    lab_rows.append({"condition": cond, "test": "A2_pluripotency", "set": set_name, "gateway_label": lab_,
                                     "pool": pool, **r})
                for i, g in enumerate(M["gw"]):
                    fig_a2.append({"condition": cond, "set_id": i, "cell": int(g), "role": "gateway",
                                   "label": tab.wot_fine.iat[g], "day": tab.day.iat[g], "library": tab.library.iat[g],
                                   "pluri_test": tab.pluri_test.iat[g]})
                    for pool in ("MET", "IPS"):
                        for c in M[pool][i][0]:
                            fig_a2.append({"condition": cond, "set_id": i, "cell": int(c), "role": f"{pool}_control",
                                           "label": tab.wot_fine.iat[c], "day": tab.day.iat[c],
                                           "library": tab.library.iat[c], "pluri_test": tab.pluri_test.iat[c]})
        # ---------------- A3
        for label, s_col, core_col, gw_col, excl, role in (
                ("countsplit_heldout", "s_train", "core_test", "gw_countsplit", None, "criterion"),
                ("countsplit_heldout_excl_contact", "s_train", "core_test", "gw_countsplit", "ct_countsplit", "sensitivity"),
                ("primary_full_depth_not_held_out", "s_bmi", "core_full", "gw_primary", None, "sensitivity_not_held_out"),
                ("historical_bridge_full_depth_not_held_out", "bridge_hist", "core_full", "gw_historical", None,
                 "sensitivity_not_held_out")):
            r, per = a3_stats(tab, s_col, core_col, gw_col, excl, np.random.default_rng(Lb.SEED_BOOT_A3), cond, label)
            r["role"] = role
            a3_rows.append(r); a3_lib.append(per)
            Lb.log(TAG, f"A3 {cond} {label}: rho {r['rho_pooled']:.4f} [{r.get('rho_lo')}, {r.get('rho_hi')}]")
            if role == "criterion":
                lib_ = tab.library.to_numpy()
                inc = per.loc[per.included, "library"].to_numpy()
                mcells = np.flatnonzero((tab.wot_fine.to_numpy() == "MET") & np.isin(lib_, inc))
                f = pd.DataFrame({"condition": cond, "cell": mcells, "library": lib_[mcells],
                                  "day": tab.day.to_numpy()[mcells], "s_train": tab.s_train.to_numpy()[mcells],
                                  "core_test": tab.core_test.to_numpy()[mcells],
                                  "is_gateway": tab.gw_countsplit.to_numpy()[mcells]})
                f["rank_s_within_library"] = f.groupby("library")["s_train"].rank(pct=True)
                f["rank_core_within_library"] = f.groupby("library")["core_test"].rank(pct=True)
                fig_a3.append(f)

    a1 = pd.DataFrame(a1_rows); a2 = pd.DataFrame(a2_rows); a3 = pd.DataFrame(a3_rows)
    a1.to_csv(Lb.OUT / "a1_fipsc.csv", index=False)
    a2.to_csv(Lb.OUT / "a2_pluripotency.csv", index=False)
    a3.to_csv(Lb.OUT / "a3_graded.csv", index=False)
    pd.concat(a3_lib, ignore_index=True).to_csv(Lb.OUT / "a3_per_library.csv", index=False)
    pd.DataFrame(bal_rows).to_csv(Lb.OUT / "matching_balance.csv", index=False)
    pd.DataFrame(lab_rows).to_csv(Lb.OUT / "by_label_descriptive.csv", index=False)
    pd.concat(ref_info, ignore_index=True).to_csv(Lb.OUT / "a1_topdecile_reference_by_day.csv", index=False)
    pd.concat(pairs, ignore_index=True).to_csv(Lb.OUT / "matched_pairs.csv.gz", index=False)
    pd.DataFrame(fig_a1).to_csv(FIG / "panel_a_fipsc_primary.csv", index=False)
    pd.DataFrame(fig_a2).to_csv(FIG / "panel_b_pluripotency_countsplit_testfold.csv", index=False)
    pd.concat(fig_a3, ignore_index=True).to_csv(FIG / "panel_c_a3_scatter.csv", index=False)

    # ---------------- verdicts
    # A1 and A2 pass when the 95% CI of the criterion excludes 0 in favour of the gateway cells in both conditions
    v = {}
    c1 = a1[a1.role == "criterion"].set_index("condition")
    v["A1"] = {c: {"log_or": c1.loc[c, "mh_log_or"], "ci": [c1.loc[c, "mh_log_or_lo"], c1.loc[c, "mh_log_or_hi"]],
                   "excludes_0_favoring_gateway": bool(c1.loc[c, "mh_log_or_lo"] > 0)} for c in Lb.CONDS}
    v["A1"]["pass"] = all(v["A1"][c]["excludes_0_favoring_gateway"] for c in Lb.CONDS)
    c2 = a2[a2.role == "criterion"].set_index("condition")
    v["A2"] = {c: {"mean_diff": c2.loc[c, "mean_diff"], "ci": [c2.loc[c, "mean_diff_lo"], c2.loc[c, "mean_diff_hi"]],
                   "excludes_0_favoring_gateway": bool(c2.loc[c, "mean_diff_lo"] > 0)} for c in Lb.CONDS}
    v["A2"]["pass"] = all(v["A2"][c]["excludes_0_favoring_gateway"] for c in Lb.CONDS)
    c3 = a3[a3.role == "criterion"].set_index("condition")
    v["A3"] = {c: {"rho_pooled": c3.loc[c, "rho_pooled"], "ci": [c3.loc[c, "rho_lo"], c3.loc[c, "rho_hi"]],
                   "pass_condition": bool(c3.loc[c, "rho_pooled"] > 0 and c3.loc[c, "rho_lo"] > 0)} for c in Lb.CONDS}
    v["A3"]["pass"] = all(v["A3"][c]["pass_condition"] for c in Lb.CONDS)
    Lb.save_json(Lb.OUT / "verdict.json", v)
    Lb.log(TAG, f"verdict {v}")


if __name__ == "__main__":
    main()
