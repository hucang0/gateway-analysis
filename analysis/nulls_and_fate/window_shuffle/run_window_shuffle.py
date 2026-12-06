#!/usr/bin/env python
"""MET <-> IPS label shuffle inside the WOT co-existence window; locked interface test only (Supplementary Note 1,
Extended Data Fig. 3, panels on the balanced coherence J and gateway-set sizes of label nulls).

The MET and IPS labels of the cells on the co-existence days are permuted. This keeps the numbers of MET and IPS cells
(S2: per day) and asks whether co-occurrence of the two states in time alone lets the interface test pass. Variants (20 permutations each, seeds
81000 + r): P = permutation among the days on which both states have >= 50 cells (W50); S1 = among all days on
which both are present (W_any); S2 = W_any, permuted within each day. The real labels are evaluated as reference.
For every run the interface test is evaluated with the locked profile (config/gate1_locked.yaml) on the kNN graph of
X_bmi_joint (original BMI-scVI embedding of each WOT condition); components are recorded before and after the
assortativity filter. No counts are read; no gene test.

    nice python run_window_shuffle.py > <work_dir>/window_shuffle/logs/run.log 2>&1

Writes work_dir/window_shuffle/out/: runs.csv (one row per run), components.csv, summary.csv (pass rates with
Wilson intervals), met_ips_by_day.csv, windows.json, gateway_sets.npz (gateway cells of passing runs).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as PATHS  # noqa: E402  (P is the interface-test parameter object below)

STEP = PATHS.out("window_shuffle")
from _lib.core import limit_threads  # noqa: E402

THREADS = 4  # thread cap for BLAS and the kNN search
limit_threads(THREADS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _lib.core import data, score  # noqa: E402

A, B = "MET", "IPS"
SEED0 = 81_000
N_PERM = 20
GATE1_SEED = 0
LOCKED = PATHS.CONFIG / "gate1_locked.yaml"
OUT = STEP / "out"
CONDS = ["wot_serum", "wot_2i"]

# expected co-existence windows (days with >= 50 MET and >= 50 IPS cells, and days with both present), checked
# against windows_from_labels below
EXPECTED_WINDOWS = {
    "wot_serum": {"W50": [12.5, 13.0], "W_any": [9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5]},
    "wot_2i": {"W50": [11.0], "W_any": [9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5]},
}
# variant -> (window, within_day)
VARIANTS = {"P": ("W50", False), "S1": ("W_any", False), "S2": ("W_any", True)}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 95% interval for k successes in n trials."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def windows_from_labels(lab: np.ndarray, day: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Co-existence windows from the labels: W50 (days with >= 50 MET and >= 50 IPS cells) and W_any (days with at
    least one of each), plus the per-day MET / IPS counts."""
    met = pd.Series(day[lab == A]).value_counts()
    ips = pd.Series(day[lab == B]).value_counts()
    days = sorted(set(met.index) | set(ips.index))
    tab = pd.DataFrame({"day": days, "n_MET": [int(met.get(d, 0)) for d in days], "n_IPS": [int(ips.get(d, 0)) for d in days]})
    w50 = [float(d) for d in days if met.get(d, 0) >= 50 and ips.get(d, 0) >= 50]
    wany = [float(d) for d in days if met.get(d, 0) >= 1 and ips.get(d, 0) >= 1]
    return {"W50": w50, "W_any": wany}, tab


def permute(lab: np.ndarray, day: np.ndarray, wdays: list, seed: int, within_day: bool) -> np.ndarray:
    """Permute the MET / IPS labels of the cells on the days ``wdays`` (all such cells together, or within each day);
    every other label is unchanged, so the numbers of MET and IPS cells are kept."""
    out = lab.copy()
    rng = np.random.default_rng(seed)
    sel = np.isin(lab, [A, B]) & np.isin(day, wdays)
    if not within_day:
        I = np.flatnonzero(sel)
        out[I] = lab[rng.permutation(I)]
    else:
        for d in sorted(wdays):
            I = np.flatnonzero(sel & (day == d))
            out[I] = lab[rng.permutation(I)]
    return out


def day_hist(day: np.ndarray, cells: np.ndarray) -> str:
    if cells.size == 0:
        return ""
    vc = pd.Series(day[cells]).value_counts().sort_index()
    return ";".join(f"{d:g}:{int(n)}" for d, n in vc.items())


def jaccard(x: np.ndarray, y: np.ndarray) -> float:
    u = np.union1d(x, y).size
    return float(np.intersect1d(x, y).size / u) if u else np.nan


def gate1_run(idx, Z, labels, P):
    """Locked interface test plus the per-component assortativity of every component >= n_min."""
    pre = score.Gate1Precomputed(idx, labels, A, B, n_perm=P.n_perm, seed=GATE1_SEED, perm_quantile=P.perm_quantile, Z=Z)
    res = pre.evaluate(P, with_compositions=True)
    # components before assortativity (same code path, assortativity off)
    res_na = pre.evaluate(replace(P, assort_alpha=None), with_compositions=True)
    C = score.contact_mask(pre.c_a, pre.c_b, P.m)
    comps = [c["cells"] for c in res_na.components]
    comp_rows = []
    if comps:
        u = score.ab_axis(Z, pre.labels, A, B, exclude=C)
        kept_first = {int(c["cells"][0]) for c in res.components} if res.components else set()
        for j, c in enumerate(comps):
            st = score.component_assortativity(Z, pre.labels, c, A, B, u)
            comp = score.composition(pre.labels, c, A, B)
            kept = (not st["assessable"]) or st["p"] <= P.assort_alpha
            comp_rows.append({
                "component": j, "size": int(c.size), "n_MET": comp["n_A"], "n_IPS": comp["n_B"], "n_third": comp["n_third"],
                "n_unlabeled": comp["n_unlabeled"], "frac_third": comp["frac_third"], "top_third_label": comp["top_third_label"],
                "assort_assessable": st["assessable"], "assort_auroc": st["auroc"], "assort_p": st["p"],
                "kept_by_assortativity": bool(kept), "first_cell": int(c[0]),
            })
            # consistency with the locked evaluation
            assert kept == (int(c[0]) in kept_first), "assortativity mismatch"
    n_ge = len(comps)
    n_kept = sum(r["kept_by_assortativity"] for r in comp_rows)
    if res.passed:
        reason = "pass"
    elif not res.coherence_pass:
        reason = "coherence"
    elif n_ge == 0:
        reason = "no_component_ge_nmin"
    else:
        reason = "assortativity"
    extra = {"n_comp_ge_nmin": n_ge, "n_comp_after_assort": n_kept, "fail_reason": reason}
    return res, extra, comp_rows


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    P = score.Gate1Params.from_yaml(LOCKED)
    print("locked interface test:", P, flush=True)
    cfg = {d["name"]: d for d in json.load(open(PATHS.CONFIG / "datasets.json"))}
    runs, comps_all, day_tabs, gw_sets, win_info = [], [], [], {}, {}
    for cond in CONDS:
        emb = PATHS.original(cfg[cond]["embedding"])
        assert cfg[cond]["label_key"] == "wot_fine"
        t0 = time.time()
        Z = data.read_obsm(str(emb), "X_bmi_joint").astype(np.float32)
        lab = np.asarray(data.read_obs_column(str(emb), "wot_fine")).astype(str)
        day = np.asarray(data.read_obs_column(str(emb), "day")).astype(float)
        idx, _ = score.knn_graph(Z, k=P.k, n_jobs=THREADS)
        print(f"{cond}: n={Z.shape[0]} latent dim={Z.shape[1]} load+kNN {time.time() - t0:.1f}s", flush=True)

        W, tab = windows_from_labels(lab, day)
        for key in ("W50", "W_any"):
            assert W[key] == EXPECTED_WINDOWS[cond][key], (cond, key, W[key], EXPECTED_WINDOWS[cond][key])
        tab.insert(0, "condition", cond)
        tab["in_W50"] = tab["day"].isin(W["W50"])
        tab["in_W_any"] = tab["day"].isin(W["W_any"])
        day_tabs.append(tab)
        win_info[cond] = {
            k: {"days": W[k], "n_MET": int(((lab == A) & np.isin(day, W[k])).sum()), "n_IPS": int(((lab == B) & np.isin(day, W[k])).sum())}
            for k in W
        }
        win_info[cond]["n_MET_total"] = int((lab == A).sum())
        win_info[cond]["n_IPS_total"] = int((lab == B).sum())
        print(cond, "windows", win_info[cond], flush=True)

        # ---------------- reference (real labels)
        res, extra, crow = gate1_run(idx, Z, lab, P)
        ref_gw = np.asarray(res.gateway_cells)
        gw_sets[f"{cond}__reference"] = ref_gw
        base = {"condition": cond, "variant": "reference", "window": "", "within_day": False, "r": -1, "seed": np.nan,
                "n_permuted_cells": 0, "n_changed": 0, "n_MET_to_IPS": 0, "n_IPS_to_MET": 0}

        def record(base, res, extra, crow, labels_used):
            g = np.asarray(res.gateway_cells)
            c = np.asarray(res.contact_cells)
            row = {**base, **res.summary(), **extra,
                   "gw_frac_on_W50_days": float(np.isin(day[g], W["W50"]).mean()) if g.size else np.nan,
                   "gw_frac_on_W_any_days": float(np.isin(day[g], W["W_any"]).mean()) if g.size else np.nan,
                   "contact_frac_on_W50_days": float(np.isin(day[c], W["W50"]).mean()) if c.size else np.nan,
                   "contact_frac_on_W_any_days": float(np.isin(day[c], W["W_any"]).mean()) if c.size else np.nan,
                   "gw_n_MET": int((labels_used[g] == A).sum()), "gw_n_IPS": int((labels_used[g] == B).sum()),
                   "jaccard_with_reference": jaccard(g, ref_gw) if g.size else np.nan,
                   "n_reference_gw_in_set": int(np.isin(ref_gw, g).sum()),
                   "gw_day_hist": day_hist(day, g), "contact_day_hist": day_hist(day, c)}
            runs.append(row)
            for cr in crow:
                comps_all.append({**{k: base[k] for k in ("condition", "variant", "r")}, "gate1_passed": res.passed,
                                  "coherence_pass": res.coherence_pass, **cr})
            return row

        row = record(base, res, extra, crow, lab)
        print(f"  reference: passed={row['passed']} J={row['coh_J']:.4f} |C|={row['n_contact']} G={row['n_gateway']} "
              f"reason={row['fail_reason']} gw days={row['gw_day_hist']}", flush=True)

        # ---------------- permutations
        for vname, (wkey, within) in VARIANTS.items():
            wdays = W[wkey]
            sel = np.isin(lab, [A, B]) & np.isin(day, wdays)
            for r in range(N_PERM):
                seed = SEED0 + r
                lp = permute(lab, day, wdays, seed, within)
                assert (lp[~sel] == lab[~sel]).all()
                assert (lp == A).sum() == (lab == A).sum() and (lp == B).sum() == (lab == B).sum()
                res, extra, crow = gate1_run(idx, Z, lp, P)
                b = {"condition": cond, "variant": vname, "window": wkey, "within_day": within, "r": r, "seed": seed,
                     "n_permuted_cells": int(sel.sum()), "n_changed": int((lp != lab).sum()),
                     "n_MET_to_IPS": int(((lab == A) & (lp == B)).sum()), "n_IPS_to_MET": int(((lab == B) & (lp == A)).sum())}
                row = record(b, res, extra, crow, lp)
                if res.passed:
                    gw_sets[f"{cond}__{vname}__r{r}"] = np.asarray(res.gateway_cells)
                print(f"  {vname} r={r} seed={seed}: changed={row['n_changed']} passed={row['passed']} J={row['coh_J']:.4f} "
                      f"|C|={row['n_contact']} G={row['n_gateway']} comps>=nmin={row['n_comp_ge_nmin']} kept={row['n_comp_after_assort']} "
                      f"reason={row['fail_reason']} Jacc_ref={row['jaccard_with_reference']}", flush=True)
        del Z, idx

    R = pd.DataFrame(runs)
    R.to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame(comps_all).to_csv(OUT / "components.csv", index=False)
    pd.concat(day_tabs, ignore_index=True).to_csv(OUT / "met_ips_by_day.csv", index=False)
    np.savez_compressed(OUT / "gateway_sets.npz", **gw_sets)
    json.dump(win_info, open(OUT / "windows.json", "w"), indent=2)

    # ---------------- summary
    srows = []
    for (cond, v), g in R[R.variant != "reference"].groupby(["condition", "variant"], sort=False):
        k, n = int(g.passed.sum()), len(g)
        lo, hi = wilson(k, n)
        gp = g[g.passed]
        srows.append({
            "condition": cond, "variant": v, "window": g.window.iloc[0], "within_day": bool(g.within_day.iloc[0]),
            "n_permuted_cells": int(g.n_permuted_cells.iloc[0]), "n_changed_median": float(g.n_changed.median()),
            "n_pass": k, "n_runs": n, "pass_rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
            "n_coherence_pass": int(g.coherence_pass.sum()),
            "J_median": float(g.coh_J.median()), "J_min": float(g.coh_J.min()), "J_max": float(g.coh_J.max()),
            # coh_J_null_q is the 0.99 quantile of the label-permutation null of J (perm_quantile of the locked profile)
            "J_null_q99_median": float(g.coh_J_null_q.median()),
            "contact_median": float(g.n_contact.median()), "contact_min": int(g.n_contact.min()), "contact_max": int(g.n_contact.max()),
            "gateway_median_pass": float(gp.n_gateway.median()) if len(gp) else np.nan,
            "gateway_min_pass": int(gp.n_gateway.min()) if len(gp) else np.nan,
            "gateway_max_pass": int(gp.n_gateway.max()) if len(gp) else np.nan,
            "jaccard_ref_median_pass": float(gp.jaccard_with_reference.median()) if len(gp) else np.nan,
            "jaccard_ref_min_pass": float(gp.jaccard_with_reference.min()) if len(gp) else np.nan,
            "jaccard_ref_max_pass": float(gp.jaccard_with_reference.max()) if len(gp) else np.nan,
            "n_flagged_third_state": int(g.flagged_third_state.sum()),
            "fail_reasons": ";".join(f"{a}:{b}" for a, b in g.fail_reason.value_counts().items()),
        })
    for _, rr in R[R.variant == "reference"].iterrows():
        srows.append({"condition": rr.condition, "variant": "reference", "window": "", "within_day": False, "n_permuted_cells": 0,
                      "n_changed_median": 0, "n_pass": int(rr.passed), "n_runs": 1, "pass_rate": float(rr.passed),
                      "n_coherence_pass": int(rr.coherence_pass), "J_median": rr.coh_J, "J_min": rr.coh_J, "J_max": rr.coh_J,
                      "J_null_q99_median": rr.coh_J_null_q, "contact_median": rr.n_contact, "contact_min": rr.n_contact,
                      "contact_max": rr.n_contact, "gateway_median_pass": rr.n_gateway if rr.passed else np.nan,
                      "gateway_min_pass": rr.n_gateway if rr.passed else np.nan, "gateway_max_pass": rr.n_gateway if rr.passed else np.nan,
                      "n_flagged_third_state": int(rr.flagged_third_state), "fail_reasons": rr.fail_reason})
    S = pd.DataFrame(srows)
    S.to_csv(OUT / "summary.csv", index=False)
    print(S.to_string(), flush=True)
    print(f"total {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
