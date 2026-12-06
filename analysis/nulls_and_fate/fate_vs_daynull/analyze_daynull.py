#!/usr/bin/env python
"""Same-day F_iPSC advantage of real WOT gateway sets vs day-structured null sets (Methods, "WOT same-day
comparisons", last paragraph; Extended Data Figs. 3 and 11).

    PYTHONDONTWRITEBYTECODE=1 nice python -B analyze_daynull.py

The statistic is the code of the WOT same-day comparisons, imported unchanged (read-only) from
../wot_sameday/{lib,analyze}.py: each member is matched to up to N_CTRL MET cells of the same library and cell-cycle
phase with a nearby within-library depth decile, and A1 is the Mantel-Haenszel log odds ratio (one stratum per member and its
controls) of being in the top decile of same-day F_iPSC (members vs matched controls). The primary statistic uses MET-labelled members only.

Real sets: "real_v2" = count-split set (gateway cells of the interface test on the training-fold latent,
heldout/wot); "real_frozen" = full-depth set (gateway cells of the locked interface test on X_bmi_joint of the
original embedding, comparators/contact_sets; the identifier keeps the name of the original run). Null families
from nulls/wot/null_sets (run_v2_nulls.py): (d) gateway sets of within-day label permutations that pass the interface
test, (a) pseudo-boundary contact sets, (c) remote sets. For each statistic, the real value is compared with the
95th percentile of the non-NA null values and an empirical p = (1 + #{null >= real}) / (1 + n non-NA) is reported;
the verdict, given for each real set ("MET" = criterion met), requires the MET-only A1 of that set to exceed the 95th
percentile of null (d) in both conditions.

Inputs: wot_sameday/out (cells_<cond>.parquet, by_label_descriptive.csv, a1_fipsc.csv), heldout/wot, nulls/wot,
comparators/contact_sets, transport_maps/results (F_iPSC). Before the null comparison the script reproduces two
published same-day values exactly and stops otherwise.
Writes out/per_set.csv, out/comparison.csv, out/checks.json, out/verdict.json, out/reproduction_wot_sameday.csv.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the wot_sameday folder
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
N_WORKERS = 6
os.environ["STEP_THREADS"] = "1"  # each worker single-threaded; 6 workers = thread budget
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from _lib.core import limit_threads  # noqa: E402

limit_threads(1)
SAMEDAY_CODE = P.ANALYSIS / "nulls_and_fate/wot_sameday"
sys.path.insert(0, str(SAMEDAY_CODE))
import lib as Lb  # noqa: E402  (same-day comparisons, unchanged)
import analyze as An  # noqa: E402  (same-day comparisons, unchanged)

import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data as v2data  # noqa: E402

STEP = P.out("fate_vs_daynull")
OUT = STEP / "out"
OUT.mkdir(parents=True, exist_ok=True)
NS = P.out("nulls/wot") / "null_sets"
HELDOUT = P.out("heldout/wot")
CONTACT_SETS = P.out("comparators") / "contact_sets"
TMAPS = P.out("transport_maps") / "results"
SAMEDAY_OUT = P.out("wot_sameday") / "out"
CONDS = ("serum", "2i")
MIN_MATCHED = 10  # a statistic needs >= 10 members with matched controls, else NA ("fewer_than_10_matched")
TAG = "fate_vs_daynull"


def log(msg):
    print(f"[{TAG} {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- inputs and checks
def load_condition(cond, checks):
    """Cell table of one condition and the two real sets, after consistency checks against heldout/wot,
    comparators/contact_sets and the F_iPSC tables (serum: F of the original maps, 2i: recomputed maps).
    Returns (table, count-split gateway cells, count-split contact cells, full-depth gateway cells)."""
    tab = Lb.cells(cond)  # wot_sameday out/cells_<cond>.parquet
    n = len(tab)
    bc = tab.barcode.astype(str).to_numpy()
    ck = {"n_cells": n}
    names = v2data.read_obs_names(str(Lb.EMB[cond]))
    ck["obs_names_equal_sameday_barcode"] = bool(np.array_equal(names.astype(str), bc))
    c14 = pd.read_parquet(HELDOUT / "scratch" / f"cells_{cond}.parquet", columns=["barcode"])
    ck["heldout_scratch_barcode_equal"] = bool(np.array_equal(c14.barcode.astype(str).to_numpy(), bc))
    gw_v2 = np.load(HELDOUT / "out" / f"v2_{cond}_gateway_cells.npy").astype(np.int64)
    ct_v2 = np.load(HELDOUT / "out" / f"v2_{cond}_contact_cells.npy").astype(np.int64)
    ck["v2_gateway_n"] = int(gw_v2.size)
    ck["v2_gateway_unique"] = bool(np.unique(gw_v2).size == gw_v2.size)
    ck["v2_gateway_equals_sameday_gw_countsplit"] = bool(np.array_equal(np.isin(np.arange(n), gw_v2), tab.gw_countsplit.to_numpy()))
    z = np.load(CONTACT_SETS / f"wot_{cond}__MET__IPS.npz")
    gw_fr = np.asarray(z["gateway_idx"], np.int64)
    ck["frozen_gateway_n"] = int(gw_fr.size)
    ck["frozen_gateway_equals_sameday_gw_primary"] = bool(np.array_equal(np.isin(np.arange(n), gw_fr), tab.gw_primary.to_numpy()))
    if cond == "serum":
        fp = pd.read_parquet(TMAPS / "fipsc_serum.parquet", columns=["barcode", "F_hist"]).rename(columns={"F_hist": "F"})
    else:
        fp = pd.read_parquet(TMAPS / "fipsc_2i.parquet", columns=["barcode", "F_new"]).rename(columns={"F_new": "F"})
    fpm = fp.set_index(fp.barcode.astype(str)).loc[bc, "F"].to_numpy(float)
    ck["F_equal_transport_maps_parquet"] = bool(np.array_equal(fpm, tab.F.to_numpy(float)))
    ck["F_nan"] = int(np.isnan(tab.F.to_numpy(float)).sum())
    for k, v in ck.items():
        if isinstance(v, bool) and not v:
            raise SystemExit(f"check failed: {cond} {k}")
    checks[cond] = ck
    return tab, gw_v2, ct_v2, gw_fr


def load_sets(cond, tab, gw_v2, ct_v2, gw_fr, checks):
    """List of dicts: family, set_id, members (sorted unique), meta."""
    n = len(tab)
    sets = [{"family": "real_v2", "set_id": 0, "members": np.sort(gw_v2), "exclude_contact_and_gateway": np.union1d(gw_v2, ct_v2)},
            {"family": "real_frozen", "set_id": 0, "members": np.sort(gw_fr),
             "exclude_contact_and_gateway": np.flatnonzero(tab.ct_primary.to_numpy() | tab.gw_primary.to_numpy())}]
    files = sorted(NS.glob(f"v2_{cond}_d*_gateway.csv"), key=lambda p: int(re.search(r"_d(\d+)_gateway", p.name).group(1)))
    dup = 0
    for f in files:
        r = int(re.search(r"_d(\d+)_gateway", f.name).group(1))
        c = pd.read_csv(f)["cell"].to_numpy(np.int64)
        dup += int(c.size - np.unique(c).size)
        assert c.min() >= 0 and c.max() < n
        sets.append({"family": "d", "set_id": r, "members": np.unique(c), "source": f.name})
    ck = {"d_files": len(files), "d_duplicates": dup}
    for fam in ("a", "c"):
        p = pd.read_parquet(NS / f"v2_{cond}_{fam}_cells.parquet")
        p = p[p.role == "contact"]
        idx = pd.read_csv(NS / f"v2_{cond}_{fam}_index.csv")
        meta = idx.set_index("set_id")
        dupf = 0
        for sid, g in p.groupby("set_id", sort=True):
            c = g.cell.to_numpy(np.int64)
            dupf += int(c.size - np.unique(c).size)
            assert c.min() >= 0 and c.max() < n
            assert c.size == int(meta.loc[sid, "n_contact"]), (fam, sid)
            s = {"family": fam, "set_id": int(sid), "members": np.unique(c)}
            if fam == "a":
                s["population"] = meta.loc[sid, "population"]
            sets.append(s)
        ck[f"{fam}_sets"] = int(p.set_id.nunique())
        ck[f"{fam}_duplicates"] = dupf
    checks[cond].update(ck)
    return sets


# ----------------------------------------------------------------------------- per-set statistics
_G = {}


def _init_globals(cond, tab):
    """Per-condition arrays shared with the worker processes (fork): labels, libraries, phase, depth decile and the
    top-decile F_iPSC outcome (reference: non-IPS cells with F > 0 of the same day)."""
    lab = tab.wot_fine.to_numpy()
    lib = tab.library.to_numpy()
    Yp, pctp, _ = An.fipsc_outcomes(tab, "nonIPS_pos")
    dec = Lb.within_library_decile(lib, tab["L"].to_numpy(float))
    _G[cond] = {"tab": tab, "lab": lab, "lib": lib, "phase": tab.phase.to_numpy(), "dec": dec, "Y": Yp, "pct": pctp,
                "n": len(tab)}


def match_met(cond, members, exclude):
    """Matched MET controls for every member; cells in ``exclude`` are removed from the control pool."""
    G = _G[cond]
    ex = np.zeros(G["n"], bool)
    ex[exclude] = True
    pool = (G["lab"] == "MET") & ~ex
    rng = np.random.default_rng(Lb.SEED_MATCH)
    mt = Lb.match_controls(members, pool, G["lib"], G["phase"], G["dec"], rng)
    return {"gw": members, "dec": G["dec"], "MET": mt, "pool": {"MET": pool}}


def match_own(cond, members):
    """Exploratory: each member vs same-library cells of its own original label."""
    G = _G[cond]
    ex = np.zeros(G["n"], bool)
    ex[members] = True
    rng = np.random.default_rng(Lb.SEED_MATCH)
    labs = G["lab"][members]
    gw_all, mm_all = [], []
    for L_ in sorted(np.unique(labs)):
        g = members[labs == L_]
        pool = (G["lab"] == L_) & ~ex
        mm = Lb.match_controls(g, pool, G["lib"], G["phase"], G["dec"], rng)
        gw_all.append(g)
        mm_all += mm
    return {"gw": np.concatenate(gw_all) if gw_all else members, "dec": G["dec"], "OWN": mm_all}


def _a1(cond, M, pool, label_filter):
    G = _G[cond]
    r = An.a1_stats(G["tab"], M, pool, G["Y"], G["pct"], np.random.default_rng(Lb.SEED_BOOT_A1), label_filter=label_filter)
    na = None
    if r["n_sets"] < MIN_MATCHED:
        na = "fewer_than_10_matched"
    elif np.isnan(r.get("mh_log_or", np.nan)):
        na = "mh_undefined"
    return r, na


def _a2(cond, M, label_filter):
    G = _G[cond]
    r = An.a2_stats(G["tab"], M, "MET", "pluri_full", np.random.default_rng(Lb.SEED_BOOT_A2), label_filter=label_filter)
    na = "fewer_than_10_matched" if r["n_sets"] < MIN_MATCHED else None
    return r, na


def per_set(job):
    """All statistics of one set: A1 (MET-only and all members), A2 (difference of the full-count pluripotency score,
    descriptive) and, under the "members" exclusion, the own-label A1. ``job`` = (condition, set dict, exclusion rule);
    the rule "exclude_contact_and_gateway" (real sets only) removes the whole contact set from the control pool, as
    in the same-day comparisons."""
    cond, s, rule = job
    G = _G[cond]
    mem = s["members"]
    lab = G["lab"][mem]
    excl = s["exclude_contact_and_gateway"] if rule == "exclude_contact_and_gateway" else mem
    row = {"condition": cond, "family": s["family"], "set_id": s["set_id"], "exclusion": rule,
           "population": s.get("population", ""), "source": s.get("source", ""), "n_members": int(mem.size),
           "n_MET_members": int((lab == "MET").sum()), "n_IPS_members": int((lab == "IPS").sum()),
           "n_unlabelled_members": int((lab == "").sum()),
           "n_members_in_libs_with_MET": int(np.isin(G["lib"][mem], np.unique(G["lib"][G["lab"] == "MET"])).sum()),
           "median_day": float(np.median(G["tab"].day.to_numpy()[mem]))}
    M = match_met(cond, mem, excl)
    nctl = np.array([c.size for c, _ in M["MET"]])
    allc = np.concatenate([c for c, _ in M["MET"]]) if nctl.sum() else np.empty(0, np.int64)
    row.update({"n_members_matched": int((nctl > 0).sum()), "n_control_draws": int(allc.size),
                "n_unique_controls": int(np.unique(allc).size)})
    for tag, lf in (("met", "MET"), ("full", None)):
        r, na = _a1(cond, M, "MET", lf)
        row[f"{tag}_n_matched"] = r["n_sets"]
        for k in ("mh_log_or", "mh_log_or_lo", "mh_log_or_hi", "pct_top_gateway", "pct_top_controls", "mean_pct_diff"):
            row[f"{tag}_{k}"] = r.get(k, np.nan)
        row[f"{tag}_na"] = na or ""
        r2, na2 = _a2(cond, M, lf)
        row[f"a2{tag}_n_matched"] = r2["n_sets"]
        for k in ("mean_diff", "mean_diff_lo", "mean_diff_hi", "mean_gateway", "mean_controls"):
            row[f"a2{tag}_{k}"] = r2.get(k, np.nan)
        row[f"a2{tag}_na"] = na2 or ""
    if rule == "members":
        Mo = match_own(cond, mem)
        r, na = _a1(cond, Mo, "OWN", None)
        row["own_n_matched"] = r["n_sets"]
        for k in ("mh_log_or", "mh_log_or_lo", "mh_log_or_hi", "pct_top_gateway", "pct_top_controls", "mean_pct_diff"):
            row[f"own_{k}"] = r.get(k, np.nan)
        row["own_na"] = na or ""
    return row


# ----------------------------------------------------------------------------- comparison
def q95(v):
    """95th percentile with linear interpolation (as numpy's default), defined also when values are infinite."""
    v = np.sort(np.asarray(v, float))
    n = v.size
    if n == 0:
        return float("nan")
    h = (n - 1) * 0.95
    lo = int(np.floor(h))
    hi = min(lo + 1, n - 1)
    w = h - lo
    a, b = v[lo], v[hi]
    if w == 0 or a == b:
        return float(a)
    if np.isposinf(b) or np.isposinf(a):
        return float("inf")
    if np.isneginf(a):
        return float("-inf")
    return float(a + w * (b - a))


def compare(per, stat_col, na_col, real_family, null_family, cond, rule="members"):
    """Real value of ``stat_col`` against the non-NA values of one null family (one condition, "members" exclusion):
    95th percentile, number of nulls >= real, empirical p and status."""
    sub = per[(per.condition == cond) & (per.exclusion == rule)]
    real = sub[sub.family == real_family]
    nul = sub[sub.family == null_family]
    rv = float(real[stat_col].iloc[0]) if len(real) and real[na_col].iloc[0] == "" else float("nan")
    ok = nul[na_col] == ""
    vals = nul.loc[ok, stat_col].to_numpy(float)
    q = q95(vals)
    n_ok = int(vals.size)
    p = (1 + int(np.sum(vals >= rv))) / (1 + n_ok) if not np.isnan(rv) else float("nan")
    if n_ok == 0:
        status = "not_evaluable_no_nonNA_null"
    elif np.isnan(rv):
        status = "not_evaluable_real_NA"
    else:
        status = "exceeds_q95" if rv > q else "does_not_exceed_q95"
    return {"condition": cond, "statistic": stat_col, "real_set": real_family, "null_family": null_family,
            "real_value": rv, "real_na": real[na_col].iloc[0] if len(real) else "missing",
            "n_null": int(len(nul)), "n_null_nonNA": n_ok,
            "n_null_NA_small": int((nul[na_col] == "fewer_than_10_matched").sum()),
            "n_null_NA_undefined": int((nul[na_col] == "mh_undefined").sum()),
            "n_null_posinf": int(np.isposinf(vals).sum()), "n_null_neginf": int(np.isneginf(vals).sum()),
            "null_median": float(np.median(vals)) if n_ok else float("nan"),
            "null_max": float(np.max(vals)) if n_ok else float("nan"), "null_q95": q,
            "n_null_ge_real": int(np.sum(vals >= rv)) if n_ok else 0, "p_empirical": p, "status": status}


def main():
    t0 = time.time()
    checks = {}
    jobs = []
    for cond in CONDS:
        tab, gw_v2, ct_v2, gw_fr = load_condition(cond, checks)
        sets = load_sets(cond, tab, gw_v2, ct_v2, gw_fr, checks)
        _init_globals(cond, tab)
        for s in sets:
            jobs.append((cond, s, "members"))
            if s["family"].startswith("real"):
                jobs.append((cond, s, "exclude_contact_and_gateway"))
        log(f"{cond}: {len(sets)} sets; checks {checks[cond]}")
    Lb.save_json(OUT / "checks.json", checks)

    # ---- reproduction of the same-day comparisons through their own matches() (exclusion contact ∪ gateway)
    rep = []
    for cond in CONDS:
        G = _G[cond]
        for set_name, lf, ref in (("primary", "MET", "wot_sameday by_label_descriptive A1 MET/MET"),
                                  ("countsplit", None, "wot_sameday a1_fipsc countsplit MET nonIPS_pos")):
            M = An.matches(cond, G["tab"], set_name, "L")
            r = An.a1_stats(G["tab"], M, "MET", G["Y"], G["pct"], np.random.default_rng(Lb.SEED_BOOT_A1), label_filter=lf)
            rep.append({"condition": cond, "set": set_name, "label_filter": lf or "all", "reference": ref,
                        "n_sets": r["n_sets"], "mh_log_or": r.get("mh_log_or"), "lo": r.get("mh_log_or_lo"),
                        "hi": r.get("mh_log_or_hi")})
    b_lab = pd.read_csv(SAMEDAY_OUT / "by_label_descriptive.csv")
    b_a1 = pd.read_csv(SAMEDAY_OUT / "a1_fipsc.csv")
    for r in rep:
        if r["set"] == "primary":
            m = b_lab[(b_lab.condition == r["condition"]) & (b_lab.test == "A1_F_iPSC") & (b_lab.gateway_label == "MET") & (b_lab.pool == "MET")]
        else:
            m = b_a1[(b_a1.condition == r["condition"]) & (b_a1.set == "countsplit") & (b_a1.pool == "MET") & (b_a1.reference == "nonIPS_pos")]
        r["published_mh_log_or"] = float(m.mh_log_or.iloc[0])
        r["published_n_sets"] = int(m.n_sets.iloc[0])
        r["identical"] = bool(np.isclose(r["mh_log_or"], r["published_mh_log_or"], rtol=0, atol=1e-12) and r["n_sets"] == r["published_n_sets"])
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / "reproduction_wot_sameday.csv", index=False)
    log(f"reproduction of the same-day comparisons:\n{rep.to_string()}")
    if not rep.identical.all():
        raise SystemExit("same-day reproduction failed")

    # ---- all sets
    log(f"{len(jobs)} jobs on {N_WORKERS} workers")
    rows = []
    with get_context("fork").Pool(N_WORKERS) as pool:
        for k, r in enumerate(pool.imap(per_set, jobs, chunksize=4)):
            rows.append(r)
            if (k + 1) % 200 == 0:
                log(f"  {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_set.csv", index=False)

    # ---- check: real sets under the same-day exclusion equal the reproduction above where defined
    comp = []
    stats = (("met_mh_log_or", "met_na", "A1 MET-only (primary statistic)"),
             ("full_mh_log_or", "full_na", "A1 full set (secondary)"),
             ("own_mh_log_or", "own_na", "own-label A1 (exploratory)"),
             ("a2full_mean_diff", "a2full_na", "A2 full counts, full set (descriptive)"),
             ("a2met_mean_diff", "a2met_na", "A2 full counts, MET-only (descriptive)"))
    for cond in CONDS:
        for col, nacol, desc in stats:
            for real in ("real_v2", "real_frozen"):
                for fam in ("d", "a", "c"):
                    c = compare(per, col, nacol, real, fam, cond)
                    c["description"] = desc
                    comp.append(c)
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "comparison.csv", index=False)

    # ---- verdicts
    v = {}
    for real in ("real_v2", "real_frozen"):
        sub = comp[(comp.statistic == "met_mh_log_or") & (comp.real_set == real) & (comp.null_family == "d")].set_index("condition")
        per_c = {c: {"real": sub.loc[c, "real_value"], "q95": sub.loc[c, "null_q95"], "p": sub.loc[c, "p_empirical"],
                     "n_null_nonNA": int(sub.loc[c, "n_null_nonNA"]), "n_null": int(sub.loc[c, "n_null"]),
                     "status": sub.loc[c, "status"]} for c in CONDS}
        met = all(per_c[c]["status"] == "exceeds_q95" for c in CONDS)
        evaluable = all(not per_c[c]["status"].startswith("not_evaluable") for c in CONDS)
        per_c["verdict"] = "MET" if met else ("NOT MET (not evaluable in " + ", ".join(
            c for c in CONDS if per_c[c]["status"].startswith("not_evaluable")) + ")" if not evaluable else "NOT MET")
        v[f"primary_{real}"] = per_c
    Lb.save_json(OUT / "verdict.json", v)
    log(f"verdict {json.dumps(v, default=str)}")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
