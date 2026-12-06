"""Every statistic of the original WOT analysis that uses 2i F_iPSC, historical vs recomputed
(Methods, "WOT same-day comparisons" and "Data provenance and transport maps"). Sources of Fig. 5d and
Extended Data Fig. 11 (results/matched_controls_*.csv), and of the per-day and
matched-control figures figures/ed4_wot_perday.py and figures/ed5_wot_controls.py (results/edfig6_per_day_*,
matched_1to5_neigh_pairs_2i_new.csv, claims_detail.json).
The claim ids C1-C9, the statistic labels (Fig4i, EDFig2c, EDFig6, EDFig8, EDFig12h, ...), the output file and key
names (fig4i_*, edfig6_*, ed10_*) and the "C<n> / ..." comments refer to the figures of the original
analysis, not to the figure numbers of the paper.

Claims (statistics of the original WOT analysis; F = F_iPSC, "top decile" = F at or above the 90th percentile of
the positive F of non-iPSC cells, days 8-18 only for C1 and C5):
  C1   F is higher in MET than in the other non-iPSC lineages on days 8-18 (one-sided Mann-Whitney, AUROC), and
       MET is the largest named lineage among the top-decile cells
  C2   threshold curve of the gateway score (original Fig. 4i): C2a median F of the selected cells rises with the
       score percentile; C2b top-decile odds ratio rises from the 90th to the 99th percentile
  C3   top-decile odds ratio of the diffused score at the 99.95th (operating point) and 99.99th percentiles
  C4   same odds ratio for the raw and the diffused score, and over the diffusion parameter sweep
  C5   per-day gateway vs non-gateway MET enrichment, Mantel-Haenszel pooled odds ratio
  C6   1:5 random matched controls (same day and source lineage), paired one-sided Wilcoxon
  C7   all six matching strategies (1:1, 1:5, 1:10; random or latent-neighbourhood), conditional log-OR
  C8   1:5 latent-neighbourhood matched controls, paired one-sided Wilcoxon
  C9   median F of the gateway cells above those of the CellRank and Palantir selections

The archived analysis functions (original analysis, analysis/exp/wot/scripts) are vendored
unchanged in original_wot/. Only the per-cell F_iPSC is swapped. Gateway set, seeds, control pools
and cutoffs are unchanged.

A4 (reproduction check): each statistic is first recomputed with the archived (historical) F_iPSC, for serum
and 2i, and compared with the archived derived tables (relative difference <= 1e-6 per value). Then 2i is
recomputed with the new F_iPSC (results/fipsc_2i.parquet and 2i_pipsc_lookup_new.csv.gz from s3_fipsc.py new).

Verdicts per claim: "holds", "weakens" or "fails", by the fixed rules of the v_C* functions below; for the
recomputed 2i values several rules compare with the historical 2i value (for example, an odds ratio must keep
at least the square root of its historical value).

Outputs
  results/claims_A4_reproduction.csv     archived vs re-implemented, per value
  results/claims_side_by_side.csv        one row per manuscript statistic
  results/claims_detail.json             all tables (threshold curves, per-day ORs, matching rows, ...)
  results/claims_verdicts.csv            verdict per claim (historical and recomputed)
  results/matched_controls_<cond>_<F>.csv, edfig6_per_day_*, fig4i_*, edfig8_*, edfig2_sweep_*, agreement_2i_*
                                         per-statistic tables (<F> = hist or new)

Run: python s4_claims.py [hist] (from this folder; "hist" stops after the reproduction check). Inputs: archive
(analysis/exp/wot results, derived tables and CellRank/Palantir masks), results/ of s3_fipsc.py.
Environment: S4_N_JOBS (default 12) threads for the kNN graph of the diffusion sweep.
"""
from __future__ import annotations

import json
import sys

sys.dont_write_bytecode = True
import h5py
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from common import EMB, GW_DIR, HIST_JOINED, HIST_LOOKUP, RES, WOT_EXP, log, read_obs_df, write_json  # sets sys.path for _lib

from original_wot import build_local_validation_tables as blv  # noqa: E402
from original_wot import render_ed_th_2_local as edth  # noqa: E402
from original_wot import render_ed_wotVgateway as edw  # noqa: E402
from original_wot import render_wot_matched_control_local as mcl  # noqa: E402
from _lib.original_procedure import build_diffusion_matrix, ppr_diffuse  # noqa: E402

DER = WOT_EXP / "results/derived"
CPL = WOT_EXP / "results/cellrank_palantir_local"
NEW_LOOKUP = RES / "2i_pipsc_lookup_new.csv.gz"
N_JOBS = int(__import__("os").environ.get("S4_N_JOBS", "12"))


# ----------------------------------------------------------------------------- helpers
def haldane_ci(selected, positive):
    """Odds ratio of a 2 x 2 table (selected vs positive) with 0.5 added to every cell, and its Woolf 95% CI."""
    a = float((selected & positive).sum()) + 0.5
    b = float((selected & ~positive).sum()) + 0.5
    c = float((~selected & positive).sum()) + 0.5
    d = float((~selected & ~positive).sum()) + 0.5
    lor = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {"OR": float(np.exp(lor)), "ci_lo": float(np.exp(lor - 1.96 * se)), "ci_hi": float(np.exp(lor + 1.96 * se)),
            "a": int(a - .5), "b": int(b - .5), "c": int(c - .5), "d": int(d - .5)}


def load_cond(cond):
    """Archived per-cell table, gateway set and diffused gateway score of one condition (checked for alignment)."""
    joined = pd.read_csv(HIST_JOINED[cond])
    joined["barcode"] = joined["barcode"].astype(str)
    lk = pd.read_csv(HIST_LOOKUP[cond]).set_index("barcode")["p_ipsc"].reindex(joined["barcode"]).to_numpy(float)
    assert np.array_equal(lk, joined["p_ipsc"].to_numpy(float)), "lookup != joined"
    obs = read_obs_df(EMB[cond])
    assert np.array_equal(obs.index.astype(str), joined["barcode"].to_numpy(str))
    wms = obs["wot_major_simple"].astype(str).to_numpy()
    major_ed = np.where((wms == "") | (wms == "nan"), "MET", wms)          # render_ed_th_2_local / ed_fig2 convention
    gw = np.load(GW_DIR[cond] / "is_gateway.npy").astype(bool)
    assert np.array_equal(gw, joined["is_gateway"].to_numpy(bool))
    return {"cond": cond, "joined": joined, "major_ed": major_ed, "gw": gw,
            "scores": np.load(GW_DIR[cond] / "bridge_diffused.npy").astype(float)}


def with_F(c, F):
    """Copy of the archived per-cell table with the column p_ipsc replaced by F."""
    j = c["joined"].copy()
    j["p_ipsc"] = F
    return j


# ----------------------------------------------------------------------------- statistics
def stat_C1(c, F):
    """C1: F by lineage among non-iPSC cells of days 8-18; MET > other lineages; composition of the top decile."""
    j = with_F(c, F)
    major = j["major"].astype(str).replace({"nan": "Unassigned", "": "Unassigned"}).to_numpy()
    day = j["day"].to_numpy(float)
    m = (major != "IPS") & (day >= 8) & (day <= 18)
    rows = {}
    for L in ["MET", "Epithelial", "Stromal", "Trophoblast", "Neural", "Unassigned"]:
        v = F[m & (major == L)]
        rows[L] = {"n": int(v.size), "mean": float(v.mean()) if v.size else None, "median": float(np.median(v)) if v.size else None,
                   "frac_pos": float((v > 0).mean()) if v.size else None}
    met = F[m & (major == "MET")]
    tests = {}
    for L in ["Stromal", "Trophoblast", "Neural", "Epithelial"]:
        v = F[m & (major == L)]
        if v.size < 20:
            tests[L] = {"n": int(v.size), "tested": False}
            continue
        u = mannwhitneyu(met, v, alternative="greater")
        tests[L] = {"n": int(v.size), "tested": True, "auroc": float(u.statistic / (met.size * v.size)), "p": float(u.pvalue)}
    cutoff = edw.compute_top_decile_cutoff(j.assign(major=j["major"].astype(str)))
    top = m & (F >= cutoff)
    comp = pd.Series(major[top]).value_counts().to_dict()
    named = {k: v for k, v in comp.items() if k in ("MET", "Epithelial", "Stromal", "Trophoblast", "Neural")}
    largest = max(named, key=named.get) if named else None
    return {"per_lineage": rows, "tests_MET_greater": tests, "top_decile_cutoff": cutoff,
            "top_decile_n": int(top.sum()), "top_decile_composition": comp, "top_decile_largest_named": largest,
            "top_decile_MET_share": float(comp.get("MET", 0) / max(top.sum(), 1))}


def stat_C2(c, F):
    """C2: threshold curve of the archived gateway score (bridge_score) against F, and the calibration summary."""
    j = with_F(c, F)
    curve = pd.DataFrame(blv.build_threshold_curve(j))
    cal = blv.summarize_calibration(j)
    med = curve.set_index("pct")["median_selected_p_ipsc"]
    orr = curve.set_index("pct")["wot_or"]
    rho = spearmanr(curve["pct"], curve["median_selected_p_ipsc"]).statistic
    return {"curve": curve, "calibration": cal, "median_ratio_99_50": float(med[99] / med[50]),
            "spearman_pct_median": float(rho), "or_ratio_99_90": float(orr[99] / orr[90]),
            "median_at": {str(k): float(med[k]) for k in (50, 90, 95, 99)}, "or_at": {str(k): float(orr[k]) for k in (90, 95, 99, 99.5)}}


def stat_C3(c, F):
    """C3: threshold sweep of the diffused score, top-decile odds ratios with Woolf CIs added."""
    cd = {"scores": c["scores"], "major": c["major_ed"], "p_ipsc": F}
    curve = edth.build_threshold_curve(cd)
    valid = (c["major_ed"] != "IPS") & np.isfinite(F)
    p = F[valid]
    top = p >= float(np.percentile(p[p > 0], 90))
    sv = c["scores"][valid]
    cis = []
    for pct in curve["pct"]:
        thr = float(np.percentile(c["scores"], pct))
        cis.append(haldane_ci(sv >= thr, top))
    ci = pd.DataFrame(cis)
    assert np.allclose(ci["OR"].to_numpy(), curve["wot_or"].to_numpy(), rtol=1e-12)
    curve = pd.concat([curve, ci[["ci_lo", "ci_hi", "a", "b", "c", "d"]]], axis=1)
    o = curve.set_index("pct")
    return {"curve": curve, "or_9995": float(o.loc[99.95, "wot_or"]), "ci_9995": [float(o.loc[99.95, "ci_lo"]), float(o.loc[99.95, "ci_hi"])],
            "or_9999": float(o.loc[99.99, "wot_or"]), "ci_9999": [float(o.loc[99.99, "ci_lo"]), float(o.loc[99.99, "ci_hi"])],
            "or_99": float(o.loc[99.0, "wot_or"]), "rise_9995_over_99": float(o.loc[99.95, "wot_or"] / o.loc[99.0, "wot_or"])}


_DIFF_CACHE: dict = {}


def diffused_scores(c):
    """Raw score min(pull_MET, pull_IPS) and its PPR diffusion on the kNN graph (k = 30) of the BMI-scVI latent,
    for alpha in 0.3-0.7 and 1-5 steps (cached per condition). (alpha, steps) = (0.5, 3) is the original setting."""
    cond = c["cond"]
    if cond in _DIFF_CACHE:
        return _DIFF_CACHE[cond]
    pull = pd.read_csv(GW_DIR[cond] / "pull_data.csv")
    raw = np.minimum(pull["pull_MET"].to_numpy(float), pull["pull_IPS"].to_numpy(float))
    with h5py.File(EMB[cond], "r") as h:
        lat = np.asarray(h["obsm/X_bmi_joint"][:], dtype=float)
    T = build_diffusion_matrix(lat, k=30, n_jobs=N_JOBS)
    sweep = {(a, s): ppr_diffuse(raw, T, a, s) for a in [0.3, 0.4, 0.5, 0.6, 0.7] for s in [1, 2, 3, 4, 5]}
    _DIFF_CACHE[cond] = (raw, sweep)
    return raw, sweep


def stat_C4(c, F):
    """C4: top-decile odds ratio of the cells above the 99.95th percentile of the raw and of the diffused score."""
    raw, sweep = diffused_scores(c)
    valid = (c["major_ed"] != "IPS") & np.isfinite(F)
    pos = F[valid]
    pos = pos[pos > 0]
    top = np.zeros(len(F), bool)
    top[valid] = F[valid] >= float(np.percentile(pos, 90))

    def ev(scores):
        gw = scores > float(np.percentile(scores, 99.95))
        r = haldane_ci(gw[valid], top[valid])
        r["n_gateway"] = int(gw.sum())
        return r, gw
    out = {}
    out["raw"], _ = ev(raw)
    out["diffused"], gwd = ev(sweep[(0.5, 3)])
    out["diffused_mask_equals_is_gateway"] = bool(np.array_equal(gwd, c["gw"]))
    out["diffused_vs_bridge_diffused_maxabs"] = float(np.abs(sweep[(0.5, 3)] - c["scores"]).max())
    out["sweep"] = pd.DataFrame([{"alpha": a, "steps": s, **ev(v)[0]} for (a, s), v in sweep.items()])
    return out


def stat_C5(c, F):
    """C5: per-day gateway vs non-gateway MET enrichment of the top decile, Mantel-Haenszel pooled."""
    j = with_F(c, F)
    j["major"] = j["major"].astype(str)
    cutoff = edw.compute_top_decile_cutoff(j)
    res = edw.per_day_enrichment(j, cutoff)
    mh = edw.mantel_haenszel(res)
    return {"cutoff_p90": cutoff, "per_day": res, "mh_or": mh[0], "mh_ci": [mh[1], mh[2]], "n_days": int(len(res)),
            "all_days_or_gt1": bool((res["OR"] > 1).all()), "n_days_p05": int((res["p"] < 0.05).sum())}


def stat_C678(c, lookup_path):
    """C6-C8: matched-control comparisons of the archived script, with F read from lookup_path."""
    cond = c["cond"]
    old = dict(mcl.LOOKUP_PATHS)
    mcl.LOOKUP_PATHS[cond] = lookup_path
    try:
        rows, love, main_match, data = mcl.run_condition(cond)
    finally:
        mcl.LOOKUP_PATHS.clear()
        mcl.LOOKUP_PATHS.update(old)
    nb = mcl.match_all(data, ratio=5, use_neighborhood=True)   # = render_wot_weighted_mixtures.compute_neighborhood_match
    p_nb, md_nb, _ = mcl.paired_wilcoxon(nb)
    return {"rows": rows, "main_match": main_match, "nb_match": nb, "ed10_wilcoxon_p": p_nb, "ed10_mean_diff": md_nb,
            "love": love}


def stat_C9(c, F):
    """C9: median F of the gateway cells and of the CellRank and Palantir selections; one-sided Mann-Whitney."""
    out = {"gateway": float(np.nanmedian(F[c["gw"]]))}
    for m in ("cellrank", "palantir"):
        mask = np.load(CPL / c["cond"] / f"{m}_full_mask.npy").astype(bool)
        out[m] = float(np.nanmedian(F[mask]))
        out[f"n_{m}"] = int(mask.sum())
        u = mannwhitneyu(F[c["gw"]], F[mask], alternative="greater")
        out[f"mw_gateway_gt_{m}_p"] = float(u.pvalue)
    return out


def agreement(c, F_hist, F_new):
    """Agreement of historical and recomputed 2i F: correlations over cell subsets and per day, and the same-day
    percentile of each gateway cell among non-iPSC cells under both (mid-rank for ties)."""
    j = c["joined"]
    day = j["day"].to_numpy(float)
    major = j["major"].astype(str).to_numpy()
    gw = c["gw"]

    def corr(mask):
        a, b = F_hist[mask], F_new[mask]
        both = (a > 0) & (b > 0)
        r = {"n": int(mask.sum()), "spearman": float(spearmanr(a, b).statistic) if mask.sum() > 2 else None,
             "pearson": float(np.corrcoef(a, b)[0, 1]) if mask.sum() > 2 else None,
             "n_both_pos": int(both.sum()),
             "pearson_log10": float(np.corrcoef(np.log10(a[both]), np.log10(b[both]))[0, 1]) if both.sum() > 2 else None,
             "median_ratio_new_over_hist": float(np.median(b[both] / a[both])) if both.sum() else None}
        return r
    gw_days = sorted(set(day[gw]))
    met_ips = np.isin(major, ["MET", "IPS"]) & ~gw
    sets = {
        "all_cells": np.ones(len(day), bool),
        "all_except_day18": day < 18,
        "gateway_85": gw,
        "gateway_plus_local_MET_iPSC_flanks": gw | (met_ips & np.isin(day, gw_days)),
        "gateway_plus_all_MET_iPSC": gw | met_ips,
        "non_iPSC_days_8_18": (major != "IPS") & (day >= 8),
    }
    out = {k: corr(v) for k, v in sets.items()}
    out["gateway_days"] = gw_days
    per_day = []
    for d in sorted(set(day)):
        r = corr(day == d)
        r["day"] = d
        per_day.append(r)
    out["per_day"] = pd.DataFrame(per_day)
    # gateway percentile among same-day non-iPSC cells
    pct = {"hist": [], "new": []}
    for i in np.where(gw)[0]:
        ref = (day == day[i]) & (major != "IPS")
        for k, F in (("hist", F_hist), ("new", F_new)):
            pct[k].append(float((F[ref] < F[i]).mean() + 0.5 * (F[ref] == F[i]).mean()))
    out["gateway_sameday_percentile"] = {"median_hist": float(np.median(pct["hist"])), "median_new": float(np.median(pct["new"])),
                                         "spearman": float(spearmanr(pct["hist"], pct["new"]).statistic),
                                         "frac_in_top_decile_hist": float(np.mean(np.array(pct["hist"]) >= 0.9)),
                                         "frac_in_top_decile_new": float(np.mean(np.array(pct["new"]) >= 0.9))}
    out["gateway_percentiles"] = pd.DataFrame({"barcode": j["barcode"].to_numpy()[gw], "day": day[gw], "major": major[gw],
                                               "F_hist": F_hist[gw], "F_new": F_new[gw],
                                               "pct_sameday_nonIPS_hist": pct["hist"], "pct_sameday_nonIPS_new": pct["new"]})
    return out


# ----------------------------------------------------------------------------- verdicts
# Each v_C* returns "holds", "weakens" or "fails" from fixed thresholds on the statistics above; hist holds the
# historical statistics of the same condition where a rule compares with them.
def v_C1(s):
    t = [v for v in s["tests_MET_greater"].values() if v.get("tested")]
    off = [s["tests_MET_greater"][L] for L in ("Stromal", "Trophoblast", "Neural") if s["tests_MET_greater"][L].get("tested")]
    if any(v["auroc"] <= 0.5 or v["p"] >= 0.05 for v in off):
        return "fails"
    if all(v["auroc"] >= 0.7 and v["p"] < 1e-3 for v in off) and s["top_decile_largest_named"] == "MET":
        return "holds"
    return "weakens"


def v_C2a(s):
    if s["median_ratio_99_50"] <= 1:
        return "fails"
    return "holds" if (s["median_ratio_99_50"] >= 2 and s["spearman_pct_median"] >= 0.7) else "weakens"


def v_C2b(s):
    r = s["or_ratio_99_90"]
    return "holds" if r >= 5 else ("weakens" if r > 1 else "fails")


def v_C3(s, hist):
    if s["ci_9995"][0] <= 1:
        return "fails"
    ok = (s["or_9995"] >= np.sqrt(hist["or_9995"]) and s["ci_9999"][0] > 1 and s["or_9999"] >= np.sqrt(hist["or_9999"])
          and s["rise_9995_over_99"] >= 5)
    return "holds" if ok else "weakens"


def v_C4(s, hist):
    for k in ("raw", "diffused"):
        if s[k]["ci_lo"] <= 1:
            return "fails"
    ok = all(s[k]["OR"] >= np.sqrt(hist[k]["OR"]) for k in ("raw", "diffused"))
    return "holds" if ok else "weakens"


def v_C5(s, hist):
    if s["mh_ci"][0] <= 1:
        return "fails"
    return "holds" if (s["mh_or"] >= np.sqrt(hist["mh_or"]) and s["all_days_or_gt1"]) else "weakens"


def row(s, label):
    r = s["rows"].set_index("label").loc[label]
    return r


def v_C6(s):
    r = row(s, "1:5 random")
    if r["wilcoxon_p"] < 1e-6 and r["mean_diff"] > 0 and r["boot_lo"] > 0:
        return "holds"
    return "weakens" if (r["wilcoxon_p"] < 0.05 and r["mean_diff"] > 0) else "fails"


def v_C7(s, hist):
    rows = s["rows"]
    n_pos = int((rows["log_or_ci_lo"] > 0).sum())
    n_hist = int((hist["rows"]["log_or_ci_lo"] > 0).sum())
    rnd_ok = bool((rows.loc[~rows["neighborhood"].astype(bool), "log_or_ci_lo"] > 0).all())
    if n_pos < 3 or not rnd_ok:
        return "fails"
    return "holds" if ((rows["log_or"] > 0).all() and n_pos >= n_hist) else "weakens"


def v_C8(s):
    if s["ed10_wilcoxon_p"] < 1e-3 and s["ed10_mean_diff"] > 0:
        return "holds"
    return "weakens" if (s["ed10_wilcoxon_p"] < 0.05 and s["ed10_mean_diff"] > 0) else "fails"


def v_C9(s):
    if not (s["gateway"] > s["palantir"] and s["gateway"] > s["cellrank"]):
        return "fails"
    return "holds" if s["palantir"] > s["cellrank"] else "weakens"


def combine(vs):
    if any(v == "fails" for v in vs):
        return "fails"
    return "holds" if all(v == "holds" for v in vs) else "weakens"


# ----------------------------------------------------------------------------- A4
def a4_rows(cond, S):
    """A4 rows: every archived value of the original derived tables against its recomputation (historical F)."""
    rows = []

    def add(stat, archived, reimpl):
        a, r = float(archived), float(reimpl)
        rel = abs(a - r) / max(abs(a), 1e-300)
        rows.append({"condition": cond, "statistic": stat, "archived": a, "reimpl": r, "rel_diff": rel, "pass": rel <= 1e-6})
    # C2 / original Fig 4i
    th = json.loads((DER / "local_validation/threshold_summary.json").read_text())[cond]["curve"]
    cur = S["C2"]["curve"].set_index("pct")
    for r in th:
        for k in ("wot_or", "median_selected_p_ipsc", "n_total_selected"):
            add(f"fig4i_{k}_at_{r['pct']}", r[k], cur.loc[r["pct"], k])
    cal = json.loads((DER / "local_validation/calibration_summary.json").read_text())[cond]
    for k in ("spearman_rho", "median_gateway_p_ipsc", "median_non_gateway_p_ipsc", "n_positive_overlap"):
        add(f"calibration_{k}", cal[k], S["C2"]["calibration"][k])
    # C3 / original ED Fig 8
    ed8 = pd.read_csv(DER / f"ed_th_2/{cond}_threshold_curve.csv").set_index("pct")
    c3 = S["C3"]["curve"].set_index("pct")
    for pct in ed8.index:
        for k in ("wot_or", "n_eval_selected", "n_selected_top_decile"):
            add(f"edfig8_{k}_at_{pct}", ed8.loc[pct, k], c3.loc[pct, k])
    # C4 / original ED Fig 2
    ed2 = json.loads((DER / "ed_fig2_local/ed_fig2_local_summary.json").read_text())["conditions"][cond]
    add("edfig2_raw_wot_or", ed2["raw"]["wot_or"], S["C4"]["raw"]["OR"])
    add("edfig2_raw_n_gateway", ed2["raw"]["n_gateway"], S["C4"]["raw"]["n_gateway"])
    add("edfig2_diffused_wot_or", ed2["chosen_diffusion"]["wot_or"], S["C4"]["diffused"]["OR"])
    sw = S["C4"]["sweep"].set_index(["alpha", "steps"])
    for r in ed2["sweep"]:
        add(f"edfig2_sweep_wot_or_at_{r['alpha']},{r['steps']}", r["wot_or"], sw.loc[(r["alpha"], r["steps"]), "OR"])
    # C5 / original ED Fig 6
    ed6 = pd.read_csv(DER / f"local_validation/ed_wotVgateway_{cond}.csv")
    pd_ = S["C5"]["per_day"].reset_index(drop=True)
    for i, r in ed6.iterrows():
        for k in ("OR", "ci_lo", "ci_hi", "p", "a", "c"):
            add(f"edfig6_{k}_at_day{r['day']}", r[k], pd_.loc[i, k])
    ed6s = json.loads((DER / "local_validation/ed_wotVgateway_summary.json").read_text())[cond]
    add("edfig6_mh_or", ed6s["pooled_or"], S["C5"]["mh_or"])
    add("edfig6_mh_ci_lo", ed6s["pooled_ci_lo"], S["C5"]["mh_ci"][0])
    add("edfig6_mh_ci_hi", ed6s["pooled_ci_hi"], S["C5"]["mh_ci"][1])
    add("edfig6_cutoff_p90", ed6s["cutoff_p90"], S["C5"]["cutoff_p90"])
    # C6-C8 / original Fig 6b,c and ED Fig 10
    mc = pd.read_csv(DER / f"local_validation/matched_control_{cond}.csv").set_index("label")
    f7 = pd.read_csv(DER / f"fig7_wot/fig7_wot_matched_control_{cond}.csv").set_index("label")
    rr = S["C678"]["rows"].set_index("label")
    for lab in mc.index:
        for k in ("wilcoxon_p", "mean_diff", "boot_lo", "boot_hi", "log_or", "log_or_ci_lo", "log_or_ci_hi"):
            add(f"matched_{k}_at_{lab}", mc.loc[lab, k], rr.loc[lab, k])
            add(f"fig6_{k}_at_{lab}", f7.loc[lab, k], rr.loc[lab, k])
    nb = pd.read_csv(DER / f"ed16_matched_control_neighborhood_{cond}.csv")
    add("edfig10_sum_gw_p", nb["gw_p_ipsc"].sum(), S["C678"]["nb_match"]["gw_p_ipsc"].sum())
    add("edfig10_sum_mean_ctrl_p", nb["mean_ctrl_p"].sum(), S["C678"]["nb_match"]["mean_ctrl_p"].sum())
    # C9 / original ED Fig 12h
    cp = json.loads((CPL / cond / "summary.json").read_text())
    for m in ("gateway", "cellrank", "palantir"):
        add(f"edfig12h_median_{m}", cp[m]["median_p_ipsc"], S["C9"][m])
    return rows


def compute_all(c, F, lookup_path):
    S = {"C1": stat_C1(c, F), "C2": stat_C2(c, F), "C3": stat_C3(c, F), "C4": stat_C4(c, F), "C5": stat_C5(c, F)}
    log(f"[{c['cond']}] matched controls ({lookup_path.name})")
    S["C678"] = stat_C678(c, lookup_path)
    S["C9"] = stat_C9(c, F)
    return S


def verdicts(S, H):
    v = {"C1": v_C1(S["C1"]), "C2a": v_C2a(S["C2"]), "C2b": v_C2b(S["C2"]), "C3": v_C3(S["C3"], H["C3"]),
         "C4": v_C4(S["C4"], H["C4"]), "C5": v_C5(S["C5"], H["C5"]), "C6": v_C6(S["C678"]),
         "C7": v_C7(S["C678"], H["C678"]), "C8": v_C8(S["C678"]), "C9": v_C9(S["C9"])}
    # composite verdicts: "fate potential" (C2a and C3) and "orthogonal enrichment" (C5-C7); the key names are
    # kept as written in the run outputs
    v["composite_l424_fate_potential"] = combine([v["C2a"], v["C3"]])
    v["composite_orthogonal_enrichment"] = combine([v["C5"], v["C6"], v["C7"]])
    return v


def side_by_side(SS, SH, S2, S2n):
    """One row per statistic: SS serum (hist), SH 2i hist, S2n 2i new (S2 is not used; called with None)."""
    R = []

    def add(cid, stat, f):
        def g(S):
            try:
                return f(S)
            except Exception:  # noqa: BLE001
                return None
        R.append({"claim": cid, "statistic": stat, "serum_historical": g(SS), "2i_historical": g(SH), "2i_recomputed": g(S2n)})
    for L in ("MET", "Epithelial", "Stromal", "Trophoblast", "Neural", "Unassigned"):
        add("C1", f"median F, non-iPSC day 8-18, {L}", lambda S, L=L: S["C1"]["per_lineage"][L]["median"])
        add("C1", f"mean F, non-iPSC day 8-18, {L}", lambda S, L=L: S["C1"]["per_lineage"][L]["mean"])
    for L in ("Stromal", "Trophoblast", "Neural", "Epithelial"):
        add("C1", f"AUROC MET > {L}", lambda S, L=L: S["C1"]["tests_MET_greater"][L].get("auroc"))
        add("C1", f"MW p MET > {L}", lambda S, L=L: S["C1"]["tests_MET_greater"][L].get("p"))
    add("C1", "top decile: MET share", lambda S: S["C1"]["top_decile_MET_share"])
    add("C1", "top decile: largest named lineage", lambda S: S["C1"]["top_decile_largest_named"])
    add("C2a", "Fig4i median F at 50th pct", lambda S: S["C2"]["median_at"]["50"])
    add("C2a", "Fig4i median F at 99th pct", lambda S: S["C2"]["median_at"]["99"])
    add("C2a", "Fig4i median ratio 99th/50th", lambda S: S["C2"]["median_ratio_99_50"])
    add("C2a", "Fig4i Spearman(pct, median F)", lambda S: S["C2"]["spearman_pct_median"])
    add("C2b", "Fig4i OR at 90th pct", lambda S: S["C2"]["or_at"]["90"])
    add("C2b", "Fig4i OR at 99th pct", lambda S: S["C2"]["or_at"]["99"])
    add("C2b", "Fig4i OR ratio 99th/90th", lambda S: S["C2"]["or_ratio_99_90"])
    add("C3", "EDFig8/SuppNote3 OR at 99.95th (op. point)", lambda S: S["C3"]["or_9995"])
    add("C3", "  95% CI (Woolf, added)", lambda S: "[{:.1f}, {:.1f}]".format(*S["C3"]["ci_9995"]))
    add("C3", "EDFig8 OR at 99.99th", lambda S: S["C3"]["or_9999"])
    add("C3", "  95% CI (Woolf, added)", lambda S: "[{:.1f}, {:.1f}]".format(*S["C3"]["ci_9999"]))
    add("C3", "EDFig8 OR at 99th", lambda S: S["C3"]["or_99"])
    add("C3", "rise OR(99.95)/OR(99)", lambda S: S["C3"]["rise_9995_over_99"])
    add("C4", "EDFig2c OR raw score", lambda S: S["C4"]["raw"]["OR"])
    add("C4", "  95% CI (Woolf, added)", lambda S: "[{:.1f}, {:.1f}]".format(S["C4"]["raw"]["ci_lo"], S["C4"]["raw"]["ci_hi"]))
    add("C4", "EDFig2c OR diffused score", lambda S: S["C4"]["diffused"]["OR"])
    add("C4", "  95% CI (Woolf, added)", lambda S: "[{:.1f}, {:.1f}]".format(S["C4"]["diffused"]["ci_lo"], S["C4"]["diffused"]["ci_hi"]))
    add("C5", "EDFig6 pooled MH OR", lambda S: S["C5"]["mh_or"])
    add("C5", "  95% CI", lambda S: "[{:.2f}, {:.1f}]".format(*S["C5"]["mh_ci"]))
    add("C5", "EDFig6 days tested / days OR>1 / days p<0.05",
        lambda S: f"{S['C5']['n_days']} / {int((S['C5']['per_day']['OR'] > 1).sum())} / {S['C5']['n_days_p05']}")
    for lab in ["1:1 random", "1:1 neigh", "1:5 random", "1:5 neigh", "1:10 random", "1:10 neigh"]:
        cid = "C6" if lab == "1:5 random" else ("C8" if lab == "1:5 neigh" else "C7")
        add(cid, f"{lab}: Wilcoxon one-sided p", lambda S, lab=lab: row(S["C678"], lab)["wilcoxon_p"])
        add(cid, f"{lab}: mean diff F (gw - ctrl) [boot 95% CI]",
            lambda S, lab=lab: "{:.2e} [{:.2e}, {:.2e}]".format(*row(S["C678"], lab)[["mean_diff", "boot_lo", "boot_hi"]].astype(float)))
        add("C7" if cid != "C6" else "C6", f"{lab}: cond. log-OR [boot 95% CI]",
            lambda S, lab=lab: "{:.2f} [{:.2f}, {:.2f}]".format(*row(S["C678"], lab)[["log_or", "log_or_ci_lo", "log_or_ci_hi"]].astype(float)))
    add("C7", "strategies with log-OR CI > 0 (of 6)", lambda S: int((S["C678"]["rows"]["log_or_ci_lo"] > 0).sum()))
    for m in ("gateway", "palantir", "cellrank"):
        add("C9", f"EDFig12h median F, {m}", lambda S, m=m: S["C9"][m])
    for m in ("palantir", "cellrank"):
        add("C9", f"MW p gateway > {m} (added)", lambda S, m=m: S["C9"][f"mw_gateway_gt_{m}_p"])
    add("desc", "calibration Spearman rho (score vs F, positive non-iPSC)", lambda S: S["C2"]["calibration"]["spearman_rho"])
    add("desc", "median F gateway", lambda S: S["C2"]["calibration"]["median_gateway_p_ipsc"])
    add("desc", "median F non-gateway non-iPSC", lambda S: S["C2"]["calibration"]["median_non_gateway_p_ipsc"])
    return pd.DataFrame(R)


def jsonable(S):
    out = {}
    for k, v in S.items():
        if isinstance(v, pd.DataFrame):
            out[k] = v.to_dict(orient="records")
        elif isinstance(v, dict):
            out[k] = jsonable(v)
        else:
            out[k] = v
    return out


def main():
    """Statistics with historical F (serum, 2i) and recomputed F (2i), reproduction check, verdicts, tables."""
    detail = {}
    a4 = []
    S_all = {}
    for cond in ("serum", "2i"):
        c = load_cond(cond)
        Fh = c["joined"]["p_ipsc"].to_numpy(float)
        log(f"[{cond}] historical F")
        S_all[(cond, "hist")] = compute_all(c, Fh, HIST_LOOKUP[cond])
        a4 += a4_rows(cond, S_all[(cond, "hist")])
        if cond == "2i" and not HIST_ONLY:
            new = pd.read_csv(NEW_LOOKUP)
            assert np.array_equal(new["barcode"].astype(str).to_numpy(), c["joined"]["barcode"].to_numpy())
            Fn = new["p_ipsc"].to_numpy(float)
            log("[2i] recomputed F")
            S_all[("2i", "new")] = compute_all(c, Fn, NEW_LOOKUP)
            ag = agreement(c, Fh, Fn)
            detail["agreement_2i"] = jsonable(ag)
            ag["per_day"].to_csv(RES / "agreement_2i_per_day.csv", index=False)
            ag["gateway_percentiles"].to_csv(RES / "agreement_2i_gateway_cells.csv", index=False)
            S_all[("2i", "new")]["C678"]["main_match"].to_csv(RES / "matched_1to5_random_pairs_2i_new.csv", index=False)
            S_all[("2i", "new")]["C678"]["nb_match"].to_csv(RES / "matched_1to5_neigh_pairs_2i_new.csv", index=False)
    a4 = pd.DataFrame(a4)
    a4.to_csv(RES / "claims_A4_reproduction.csv", index=False)
    log("A4:", a4.groupby("condition")["pass"].agg(["sum", "count"]).to_dict(), "max rel diff", a4["rel_diff"].max())
    if HIST_ONLY:
        print(a4[~a4["pass"]].to_string())
        return

    SH, S2n, SS = S_all[("2i", "hist")], S_all[("2i", "new")], S_all[("serum", "hist")]
    ver = pd.DataFrame([
        {"condition": "serum", "F": "historical (stored serum maps)", **verdicts(SS, SS)},
        {"condition": "2i", "F": "historical (stored 2i maps)", **verdicts(SH, SH)},
        {"condition": "2i", "F": "recomputed (new 2i maps)", **verdicts(S2n, SH)},
    ])
    ver.to_csv(RES / "claims_verdicts.csv", index=False)
    sbs = side_by_side(SS, SH, None, S2n)
    sbs.to_csv(RES / "claims_side_by_side.csv", index=False)
    for key, S in S_all.items():
        detail["_".join(key)] = jsonable({k: v for k, v in S.items() if k != "C678"} | {
            "C678": {"rows": S["C678"]["rows"], "ed10_wilcoxon_p": S["C678"]["ed10_wilcoxon_p"],
                     "ed10_mean_diff": S["C678"]["ed10_mean_diff"]}})
        S["C3"]["curve"].to_csv(RES / f"edfig8_threshold_curve_{'_'.join(key)}.csv", index=False)
        S["C2"]["curve"].to_csv(RES / f"fig4i_threshold_curve_{'_'.join(key)}.csv", index=False)
        S["C5"]["per_day"].to_csv(RES / f"edfig6_per_day_{'_'.join(key)}.csv", index=False)
        S["C678"]["rows"].to_csv(RES / f"matched_controls_{'_'.join(key)}.csv", index=False)
        S["C4"]["sweep"].to_csv(RES / f"edfig2_sweep_{'_'.join(key)}.csv", index=False)
    write_json(RES / "claims_detail.json", detail)
    print(ver.T.to_string())
    print(sbs.to_string())


HIST_ONLY = len(sys.argv) > 1 and sys.argv[1] == "hist"

if __name__ == "__main__":
    main()
