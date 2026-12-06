#!/usr/bin/env python
"""A1 statistic of the WOT same-day analysis (MET-labelled members) per arm, paired BMI - scVI contrasts, sensitivities,
diagnostics (Supplementary Note 3; Extended Data Fig. 10 a-f; result table R7).

A1: Mantel-Haenszel log odds ratio that a MET-labelled gateway member is in the within-day top decile of F_iPSC
(transport-map fate probability toward iPSC), against up to 5 matched MET controls per member (same library and
cell-cycle phase, depth decile within 2), with the matching, seeds and bootstrap of nulls_and_fate/wot_sameday.

Sets per arm: "gate1" = the gateway cells of the locked interface test (primary); "topN" = the N highest-ranked cells
by s, N = size of the BMI-scVI gateway set (secondary). Control pools exclude the arm's own set ("own") or the union
of all sets ("common"). Contrasts BMI - scVI seed use a paired day-stratified bootstrap over the union of members
(paired_boot); support "library_common" keeps the libraries present in both arms. Verdict per condition: "BMI ahead"
if the 95% interval of every estimable scVI seed lies above 0, "scVI ahead" if every one lies below, else
"not resolved".

    python analyze.py      (needs out/scores_<cond>.npz from prep_scores.py)

Outputs in out/: a1_met_only_by_arm.csv, contrasts.csv, set_sizes.csv, seed_stability.csv, diagnostics_support.csv,
day_distribution.csv, context_all_labels.csv, matched_pairs.csv.gz, topdecile_reference_<cond>.csv, checks.json,
verdict.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

Lb, SDA = C.Lb, C.SDA
TAG = "analyze"
VARIANTS = ("gate1", "topN")


# ----------------------------------------------------------------------------- sets
def top_n(s: np.ndarray, s0: np.ndarray, N: int) -> np.ndarray:
    """Indices (sorted) of the N cells ranked highest by s, ties broken by s0, then by index."""
    o = np.lexsort((np.arange(s.size), -s0, -s))  # s desc, s0 desc, index asc
    return np.sort(o[:N]).astype(np.int64)


def jac(a, b) -> float:
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / len(a | b) if (a | b) else float("nan")


# ----------------------------------------------------------------------------- matching (as in the same-day analysis, MET pool only)
def match_met(tab: pd.DataFrame, gw: np.ndarray, excl: np.ndarray) -> dict:
    """Matched MET controls for the members gw from the MET cells outside ``excl`` (wot_sameday.lib.match_controls)."""
    lib = tab.library.to_numpy()
    dec = Lb.within_library_decile(lib, tab.L.to_numpy(float))
    lab = tab.wot_fine.to_numpy()
    pool = (lab == "MET") & ~np.isin(np.arange(len(tab)), excl)
    rng = np.random.default_rng(Lb.SEED_MATCH)  # fresh per (condition x arm x variant x pool); MET drawn first as in the same-day analysis
    gw = np.sort(np.asarray(gw, np.int64))
    return {"gw": gw, "MET": Lb.match_controls(gw, pool, lib, tab.phase.to_numpy(), dec, rng), "dec": dec, "pool_mask": pool}


def met_rows(tab, M, Y, pct) -> pd.DataFrame:
    """One row per MET-labelled member with >= 1 control (the label_filter='MET' sets of the same-day analysis)."""
    lab, day, lib = tab.wot_fine.to_numpy(), tab.day.to_numpy(float), tab.library.to_numpy()
    rows = []
    for g, (c, dd) in zip(M["gw"], M["MET"]):
        if c.size == 0 or lab[g] != "MET":
            continue
        rows.append((int(g), int(Y[g]), int(Y[c].sum()), int(c.size), float(pct[g] - pct[c].mean()), day[g], lib[g]))
    return pd.DataFrame(rows, columns=["g", "y", "ctop", "m", "dpct", "day", "library"])


def mh_terms(df: pd.DataFrame):
    """Per-member Mantel-Haenszel numerator and denominator terms (stratum = member + its m controls)."""
    n = df.m.to_numpy(float) + 1.0
    y, ct, m = df.y.to_numpy(float), df.ctop.to_numpy(float), df.m.to_numpy(float)
    return y * (m - ct) / n, (1.0 - y) * ct / n


def lor_from(num, den):
    """log(num/den) with +inf for den = 0 < num, -inf for num = 0 < den, NaN for 0/0."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where((den == 0) & (num > 0), np.inf, np.where((num == 0) & (den > 0), -np.inf, np.log(num / den)))
    v = np.where((num == 0) & (den == 0), np.nan, v)
    return v


def mh_point(df) -> float:
    if len(df) == 0:
        return float("nan")
    a, b = mh_terms(df)
    return float(lor_from(a.sum(), b.sum()))


def ci_conservative(d: np.ndarray):
    """95% order-statistic CI; indeterminate (NaN) replicates at -inf for the lower bound, +inf for the upper."""
    lo = Lb.order_ci(np.where(np.isnan(d), -np.inf, d))[0]
    hi = Lb.order_ci(np.where(np.isnan(d), np.inf, d))[1]
    return lo, hi


def paired_boot(dfA: pd.DataFrame, dfB: pd.DataFrame, rng) -> dict:
    """Within each day resample the union of members of the two arms; shared members get one weight."""
    U = np.union1d(dfA.g.to_numpy(), dfB.g.to_numpy())
    dayU = pd.concat([dfA[["g", "day"]], dfB[["g", "day"]]]).drop_duplicates("g").set_index("g").loc[U, "day"].to_numpy()
    W = np.zeros((C.B_PAIRED, U.size), dtype=np.float64)
    for d in np.unique(dayU):
        pos = np.flatnonzero(dayU == d)
        draws = rng.integers(0, pos.size, size=(C.B_PAIRED, pos.size))
        Wd = np.zeros((C.B_PAIRED, pos.size))
        np.add.at(Wd, (np.repeat(np.arange(C.B_PAIRED), pos.size), draws.ravel()), 1.0)
        W[:, pos] = Wd
    out = {}
    for tag, df in (("A", dfA), ("B", dfB)):
        p = np.searchsorted(U, df.g.to_numpy())
        a, b = mh_terms(df)
        Wa = W[:, p]
        out[f"lor_{tag}"] = lor_from(Wa @ a, Wa @ b)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"pct_{tag}"] = (Wa @ df.dpct.to_numpy()) / Wa.sum(1)
    with np.errstate(invalid="ignore"):
        dl = out["lor_A"] - out["lor_B"]
        dp = out["pct_A"] - out["pct_B"]
    lo, hi = ci_conservative(dl)
    plo, phi = ci_conservative(dp)
    return {"n_union": int(U.size), "n_shared": int(np.intersect1d(dfA.g, dfB.g).size),
            "delta_lo": lo, "delta_hi": hi, "n_indeterminate": int(np.isnan(dl).sum()),
            "n_pos_inf": int(np.isposinf(dl).sum()), "n_neg_inf": int(np.isneginf(dl).sum()),
            "frac_delta_gt0": float(np.mean(np.nan_to_num(dl, nan=0.0) > 0)),
            "dpct_lo": plo, "dpct_hi": phi, "dpct_n_indeterminate": int(np.isnan(dp).sum())}


def balance(tab, M, df, lab_filter="MET") -> dict:
    """Diagnostics for MET-labelled members."""
    lab, lib = tab.wot_fine.to_numpy(), tab.library.to_numpy()
    gw = M["gw"]
    is_met = lab[gw] == "MET"
    nct = np.array([c.size for c, _ in M["MET"]])
    sel = is_met & (nct > 0)
    allc = np.concatenate([c for (c, _), k in zip(M["MET"], sel) if k]) if sel.any() else np.empty(0, np.int64)
    alld = np.concatenate([d for (_, d), k in zip(M["MET"], sel) if k]) if sel.any() else np.empty(0, np.int16)
    libs = np.unique(lib[gw[sel]])
    before = np.flatnonzero(M["pool_mask"] & np.isin(lib, libs))
    logL = np.log(tab.L.to_numpy(float))
    r = {"n_members": int(gw.size), "n_MET_labelled": int(is_met.sum()), "n_MET_matched": int(sel.sum()),
         "n_MET_unmatched": int((is_met & (nct == 0)).sum()), "n_days": int(df.day.nunique()) if len(df) else 0,
         "n_libraries": int(libs.size), "mean_controls": float(nct[sel].mean()) if sel.any() else np.nan,
         "frac_with_5": float((nct[sel] == 5).mean()) if sel.any() else np.nan,
         "frac_ddec0": float((alld == 0).mean()) if alld.size else np.nan,
         "frac_ddec1": float((alld == 1).mean()) if alld.size else np.nan,
         "frac_ddec2": float((alld == 2).mean()) if alld.size else np.nan,
         "n_draws": int(allc.size), "n_distinct_controls": int(np.unique(allc).size),
         "max_reuse": int(np.bincount(allc).max()) if allc.size else 0, "n_pool_in_libraries": int(before.size)}
    gm = gw[sel]
    for v, x in (("logL", logL), ("S", tab.S.to_numpy(float)), ("G2M", tab.G2M.to_numpy(float))):
        r[f"smd_{v}_before"] = Lb.smd(x[gm], x[before]) if gm.size > 1 and before.size > 1 else np.nan
        r[f"smd_{v}_after"] = Lb.smd(x[gm], x[allc]) if gm.size > 1 and allc.size > 1 else np.nan
    return r


def verdict(rows: list[dict]) -> str:
    est = [r for r in rows if r["estimable"]]
    if len(est) < 2:
        return "no verdict (< 2 estimable seeds)"
    if all(r["delta_lo"] > 0 for r in est):
        return "BMI ahead"
    if all(r["delta_hi"] < 0 for r in est):
        return "scVI ahead"
    return "not resolved"


# ----------------------------------------------------------------------------- driver
def main():
    """Per-arm A1, contrasts, diagnostics, checks against the same-day analysis and verdicts; writes the outputs above."""
    arm_rows, con_rows, size_rows, stab_rows, diag_rows, day_rows, pair_rows, ctx_rows, verd = [], [], [], [], [], [], [], [], {}
    checks = {}
    fig_rows = []
    for cond in C.CONDS:
        tab = Lb.cells(cond)
        lab = tab.wot_fine.to_numpy()
        # F (F_iPSC) must equal the transport-map output: serum uses F_hist, 2i the recomputed maps (F_new)
        if cond == "serum":
            fp = pd.read_parquet(C.TMAPS / "fipsc_serum.parquet", columns=["barcode", "F_hist"]).F_hist.to_numpy(float)
        else:
            fp = pd.read_parquet(C.TMAPS / "fipsc_2i.parquet", columns=["barcode", "F_new"]).F_new.to_numpy(float)
        checks[f"{cond}_F_equals_transport_maps_source"] = bool(np.array_equal(fp, tab.F.to_numpy(float)))
        Y, pct, ref = SDA.fipsc_outcomes(tab, "nonIPS_pos")
        ref.insert(0, "condition", cond)
        checks[f"{cond}_reference_fallback_days"] = ref.loc[ref.fallback_all_pos, "day"].tolist()
        sc = np.load(C.OUT / f"scores_{cond}.npz")
        sets = {}
        for arm in C.ARMS:
            g, c = C.stored_sets(cond, arm)
            sets[(arm, "gate1")] = (g, np.union1d(g, c))
        N = sets[("bmi", "gate1")][0].size
        for arm in C.ARMS:
            t = top_n(sc[f"s__{arm}"], sc[f"s0__{arm}"], N)
            sets[(arm, "topN")] = (t, t)
        common_excl = np.unique(np.concatenate([np.concatenate(v) for v in sets.values()]))
        # ---- set sizes, seed stability
        for (arm, var), (g, ex) in sets.items():
            lg = lab[g]
            size_rows.append({"condition": cond, "variant": var, "arm": arm, "n_members": int(g.size),
                              "n_excluded_from_pool": int(ex.size), "n_MET": int((lg == "MET").sum()),
                              "n_IPS": int((lg == "IPS").sum()), "n_unlabelled": int((lg == "").sum()),
                              "n_other_label": int(((lg != "MET") & (lg != "IPS") & (lg != "")).sum()),
                              "s_min_in_set": float(sc[f"s__{arm}"][g].min()) if g.size else np.nan})
        for var in VARIANTS:
            for i, a in enumerate(C.ARMS):
                for b in C.ARMS[i + 1:]:
                    ga, gb = sets[(a, var)][0], sets[(b, var)][0]
                    stab_rows.append({"condition": cond, "variant": var, "arm_a": a, "arm_b": b, "jaccard_all": jac(ga, gb),
                                      "jaccard_MET": jac(ga[lab[ga] == "MET"], gb[lab[gb] == "MET"]),
                                      "n_shared": len(set(ga) & set(gb))})
        for arm in C.ARMS:
            stab_rows.append({"condition": cond, "variant": "topN_vs_gate1", "arm_a": arm, "arm_b": arm,
                              "jaccard_all": jac(sets[(arm, "gate1")][0], sets[(arm, "topN")][0]),
                              "jaccard_MET": np.nan, "n_shared": len(set(sets[(arm, "gate1")][0]) & set(sets[(arm, "topN")][0]))})
        # ---- per arm A1 MET-only (own pool and common pool)
        dfs = {}
        for var in VARIANTS:
            for pool_def in ("own", "common"):
                for arm in C.ARMS:
                    g, ex = sets[(arm, var)]
                    M = match_met(tab, g, ex if pool_def == "own" else common_excl)
                    df = met_rows(tab, M, Y, pct)
                    dfs[(var, pool_def, arm)] = df
                    r = SDA.a1_stats(tab, M, "MET", Y, pct, np.random.default_rng(Lb.SEED_BOOT_A1), label_filter="MET")
                    row = {"condition": cond, "variant": var, "pool": pool_def, "arm": arm, "n_members": int(g.size), **r}
                    row["mh_check"] = mh_point(df)
                    arm_rows.append(row)
                    if pool_def == "own":
                        diag_rows.append({"condition": cond, "variant": var, "arm": arm, **balance(tab, M, df),
                                          "n_libraries_shared_with_bmi": np.nan})
                        for d_, n_ in df.groupby("day").size().items():
                            day_rows.append({"condition": cond, "variant": var, "arm": arm, "day": d_, "n_MET_matched": int(n_)})
                        pl = Lb.matched_long(M["gw"], M["MET"], "MET")
                        pl = pl[np.isin(pl.gateway, df.g)]
                        pl.insert(0, "arm", arm); pl.insert(0, "variant", var); pl.insert(0, "condition", cond)
                        pair_rows.append(pl)
                        if var == "gate1":  # context: primary A1 of the same-day analysis (all labels, MET controls)
                            rc = SDA.a1_stats(tab, M, "MET", Y, pct, np.random.default_rng(Lb.SEED_BOOT_A1))
                            ctx_rows.append({"condition": cond, "variant": var, "arm": arm, "analysis": "all labels (same-day primary A1 form)", **rc})
                    C.log(TAG, f"{cond} {var} {pool_def} {arm}: n={r.get('n_sets')} logOR {r.get('mh_log_or')} "
                               f"[{r.get('mh_log_or_lo')}, {r.get('mh_log_or_hi')}]")
        # library overlap with BMI (diagnostic)
        for d in diag_rows:
            if d["condition"] == cond:
                lb = set(dfs[(d["variant"], "own", "bmi")].library)
                d["n_libraries_shared_with_bmi"] = len(set(dfs[(d["variant"], "own", d["arm"])].library) & lb)
        # ---- contrasts
        for var in VARIANTS:
            for pool_def in ("own", "common"):
                for support in ("all", "library_common"):
                    rows_v = []
                    for s in C.SCVI:
                        dA, dB = dfs[(var, pool_def, "bmi")], dfs[(var, pool_def, s)]
                        if support == "library_common":
                            libs = set(dA.library) & set(dB.library)
                            dA, dB = dA[dA.library.isin(libs)], dB[dB.library.isin(libs)]
                        la, lbv = mh_point(dA), mh_point(dB)
                        est = len(dB) > 0 and len(dA) > 0 and not (np.isnan(la) or np.isnan(lbv))
                        row = {"condition": cond, "variant": var, "pool": pool_def, "support": support, "scvi_seed": s,
                               "n_bmi": len(dA), "n_scvi": len(dB), "lor_bmi": la, "lor_scvi": lbv,
                               "delta": (la - lbv) if est else np.nan, "estimable": bool(est),
                               "dpct_bmi": float(dA.dpct.mean()) if len(dA) else np.nan,
                               "dpct_scvi": float(dB.dpct.mean()) if len(dB) else np.nan}
                        row["delta_dpct"] = row["dpct_bmi"] - row["dpct_scvi"]
                        if est:
                            row.update(paired_boot(dA, dB, np.random.default_rng(C.SEED_PAIRED)))
                        else:
                            row.update({"delta_lo": np.nan, "delta_hi": np.nan,
                                        "note": "not estimable: " + ("0 MET-labelled matched members" if len(dB) == 0 else "MH undefined")})
                        rows_v.append(row)
                        C.log(TAG, f"{cond} {var} {pool_def} {support} BMI-{s}: delta {row['delta']} "
                                   f"[{row.get('delta_lo')}, {row.get('delta_hi')}]")
                    v = verdict(rows_v)
                    for r in rows_v:
                        r["verdict_condition"] = v
                    con_rows += rows_v
                    verd[f"{cond}|{var}|{pool_def}|{support}"] = v
        ref.to_csv(C.OUT / f"topdecile_reference_{cond}.csv", index=False)

    arm_df = pd.DataFrame(arm_rows)
    con_df = pd.DataFrame(con_rows)
    arm_df.to_csv(C.OUT / "a1_met_only_by_arm.csv", index=False)
    con_df.to_csv(C.OUT / "contrasts.csv", index=False)
    pd.DataFrame(size_rows).to_csv(C.OUT / "set_sizes.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(C.OUT / "seed_stability.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(C.OUT / "diagnostics_support.csv", index=False)
    pd.DataFrame(day_rows).to_csv(C.OUT / "day_distribution.csv", index=False)
    pd.DataFrame(ctx_rows).to_csv(C.OUT / "context_all_labels.csv", index=False)
    pd.concat(pair_rows, ignore_index=True).to_csv(C.OUT / "matched_pairs.csv.gz", index=False)

    # ---- check: the BMI-scVI rows reproduce the same-day analysis (BMI primary set, MET-labelled row and primary A1)
    bl = pd.read_csv(P.out("wot_sameday") / "out/by_label_descriptive.csv")
    bl = bl[(bl.test == "A1_F_iPSC") & (bl.set == "primary") & (bl.gateway_label == "MET") & (bl.pool == "MET")].set_index("condition")
    a1p = pd.read_csv(P.out("wot_sameday") / "out/a1_fipsc.csv")
    a1p = a1p[a1p.role == "criterion"].set_index("condition")
    for cond in C.CONDS:
        mine = arm_df[(arm_df.condition == cond) & (arm_df.variant == "gate1") & (arm_df.pool == "own") & (arm_df.arm == "bmi")].iloc[0]
        ref_ = bl.loc[cond]
        checks[f"{cond}_bmi_reproduces_sameday_MET_row"] = bool(
            int(mine.n_sets) == int(ref_.n_sets) and all(np.isclose(float(mine[k]), float(ref_[k]), equal_nan=True) or
                                                         (np.isinf(float(mine[k])) and np.isinf(float(ref_[k])))
                                                         for k in ("mh_log_or", "mh_log_or_lo", "mh_log_or_hi")))
        ctx = pd.DataFrame(ctx_rows)
        mc = ctx[(ctx.condition == cond) & (ctx.arm == "bmi")].iloc[0]
        checks[f"{cond}_bmi_reproduces_sameday_primary_A1"] = bool(np.isclose(mc.mh_log_or, a1p.loc[cond, "mh_log_or"]) and
                                                                np.isclose(mc.mh_log_or_lo, a1p.loc[cond, "mh_log_or_lo"]))
    checks["mh_check_equals_a1_stats"] = bool(np.allclose(arm_df.mh_log_or.astype(float), arm_df.mh_check.astype(float), equal_nan=True))
    C.save_json(C.OUT / "checks.json", checks)

    # ---- verdicts
    prim = {c: verd[f"{c}|gate1|own|all"] for c in C.CONDS}
    sec = {c: verd[f"{c}|topN|own|all"] for c in C.CONDS}
    if all(v == "BMI ahead" for v in prim.values()):
        overall = "BMI-scVI gateway sets more fate-enriched than scVI's (both conditions)"
    elif prim["serum"] == "BMI ahead":
        overall = "BMI ahead in serum only: not replicated in 2i (serum generated the hypothesis)"
    elif prim["2i"] == "BMI ahead":
        overall = "BMI ahead in 2i only: condition-specific"
    else:
        overall = "BMI not ahead (no resolved fate-enrichment advantage on the locked Gate 1 sets)"
    out = {"label": json.loads((C.OUT / "comparability.json").read_text())["label"],
           "primary_gate1_own_pool": prim, "secondary_topN_own_pool": sec, "overall": overall, "all": verd, "checks": checks}
    C.save_json(C.OUT / "verdict.json", out)
    C.log(TAG, f"verdict: {json.dumps(out, default=str)}")


if __name__ == "__main__":
    main()
