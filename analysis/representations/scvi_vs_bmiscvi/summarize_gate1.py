#!/usr/bin/env python
"""Agreement of the interface test and localization calls between the original BMI-scVI embeddings and scVI seeds
0-2 (Supplementary Note 3; Extended Data Fig. 10 g-j, figS7_scvi_vs_bmiscvi.py).

Three-level call per boundary and representation: "no interface" (interface test fails), "interface" (passes and
localized: BH-adjusted localization p <= 0.05) or "broad overlap zone" (passes, not localized). BH runs within each
representation over the 23 boundaries that pass on BMI-scVI; the other four boundaries use BH over all 27. A scVI call is the majority
over the three seeds.

    python summarize_gate1.py      (after gate1_loc.py for every atlas and representation)

Reads gate1/<atlas>__<rep>.csv, localization/<atlas>__<rep>.csv, sets/<atlas>__<rep>.npz, boundaries27.csv and
nulls/atlases/localization/localization.csv (for the checks).
Writes: gate1_localization_long.csv, per_boundary.csv, per_atlas.csv, agreement_summary.csv, jaccard_long.csv,
frozen_bmi_checks.json (BMI-scVI rows reproduce boundaries27.csv and the atlas localization test).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

E.set_threads(1)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPS = ["bmi", "scVI_seed0", "scVI_seed1", "scVI_seed2"]
SEEDS = REPS[1:]
S = E.STEP


def call3(passed, localized):
    if not passed:
        return "no interface"
    return "interface" if localized else "broad overlap zone"


def kappa(a, b):
    """Cohen's kappa of two boolean call vectors."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main():
    """Build the long table, per-boundary, per-atlas and overall agreement summaries; writes the files above."""
    B = pd.read_csv(E.B27)
    rows, sets, missing = [], {}, []
    for ds in E.ATLASES:
        for rep in REPS:
            g = S / "gate1" / f"{ds}__{rep}.csv"
            l = S / "localization" / f"{ds}__{rep}.csv"
            if not (g.exists() and l.exists()):
                missing.append(f"{ds}/{rep}")
                continue
            G = pd.read_csv(g)
            L = pd.read_csv(l)[["pair", "contact_ratio", "resolution", "n_subclusters", "null_q05", "null_q50", "p", "family"]]
            rows.append(G.merge(L, on="pair"))
            z = np.load(S / "sets" / f"{ds}__{rep}.npz")
            for k in z.files:
                pair, kind = k.split("::")
                sets[(ds, pair, rep, kind)] = z[k]
    if missing:
        E.log(f"missing: {missing}")
    D = pd.concat(rows, ignore_index=True)
    # BH within each representation: primary over the 23 family boundaries; secondary over all 27
    D["p_BH"] = np.nan
    D["p_BH27"] = np.nan
    for rep in REPS:
        m = (D["rep"] == rep) & D["family"]
        if m.sum():
            D.loc[m, "p_BH"] = E.bh(D.loc[m, "p"].to_numpy())
        m27 = D["rep"] == rep
        D.loc[m27, "p_BH27"] = E.bh(D.loc[m27, "p"].to_numpy())
    D["localized"] = np.where(D["family"], D["p_BH"] <= 0.05, D["p_BH27"] <= 0.05)
    D["call3"] = [call3(p, l) for p, l in zip(D["passed"], D["localized"])]
    # sensitivity: the same call with the subcluster resolution fixed (0.5 or 2.0) for every representation
    sens = []
    for ds in E.ATLASES:
        for rep in REPS:
            f = S / "localization" / f"{ds}__{rep}_sensitivity.csv"
            if f.exists():
                sens.append(pd.read_csv(f))
    if sens:
        SS = pd.concat(sens, ignore_index=True)
        for res_ in (0.5, 2.0):
            Sr = SS[SS.resolution == res_].copy()
            Sr["pBHr"] = np.nan
            for rep in REPS:
                m = (Sr.rep == rep) & Sr.family
                if m.sum():
                    Sr.loc[m, "pBHr"] = E.bh(Sr.loc[m, "p"].to_numpy())
            key = Sr.set_index(["dataset", "pair", "rep"])
            tag_ = str(res_).replace(".", "p")
            D[f"p_res{tag_}"] = [key["p"].get((d, p_, r), np.nan) for d, p_, r in zip(D.dataset, D.pair, D.rep)]
            D[f"p_BH_res{tag_}"] = [key["pBHr"].get((d, p_, r), np.nan) for d, p_, r in zip(D.dataset, D.pair, D.rep)]
            D[f"call3_res{tag_}"] = [call3(pa, (q <= 0.05) if np.isfinite(q) else False) for pa, q in zip(D["passed"], D[f"p_BH_res{tag_}"])]
    # Jaccard of gateway and contact sets between every pair of representations
    jac = []
    for (ds, pair), grp in D.groupby(["dataset", "pair"], sort=False):
        for kind in ("gateway", "contact"):
            for r1, r2 in itertools.combinations(REPS, 2):
                a, b = sets.get((ds, pair, r1, kind)), sets.get((ds, pair, r2, kind))
                if a is None or b is None:
                    continue
                jac.append({"dataset": ds, "pair": pair, "kind": kind, "rep1": r1, "rep2": r2, "n1": int(a.size), "n2": int(b.size),
                            "intersection": len(set(a.tolist()) & set(b.tolist())), "jaccard": E.jaccard(a, b)})
    J = pd.DataFrame(jac, columns=["dataset", "pair", "kind", "rep1", "rep2", "n1", "n2", "intersection", "jaccard"])
    J.to_csv(S / "jaccard_long.csv", index=False)
    for kind in ("gateway", "contact"):
        jj = J[(J.kind == kind) & (J.rep1 == "bmi")].set_index(["dataset", "pair", "rep2"])["jaccard"]
        D[f"jaccard_{kind}_vs_bmi"] = [jj.get((d, p, r), np.nan) if r != "bmi" else 1.0 for d, p, r in zip(D.dataset, D.pair, D.rep)]
    keep = ["dataset", "pair", "rep", "row", "passed", "coherence_pass", "coh_J", "coh_rho_A", "coh_rho_B", "n_A", "n_B", "n_contact",
            "n_gateway", "n_components", "flagged_third_state", "contact_ratio", "resolution", "n_subclusters", "null_q05", "null_q50", "p",
            "family", "p_BH", "p_BH27", "localized", "call3", "jaccard_gateway_vs_bmi", "jaccard_contact_vs_bmi"] + \
           [c for c in D.columns if c.startswith(("p_res", "p_BH_res", "call3_res"))]
    D = D.sort_values(["row", "rep"])
    D[keep].to_csv(S / "gate1_localization_long.csv", index=False)

    # checks: the BMI-scVI rows must reproduce boundaries27.csv and the localization p-values of nulls/atlases
    b27 = B.set_index(["dataset", "pair"])
    bm = D[D.rep == "bmi"].set_index(["dataset", "pair"])
    chk = {"gate1_passed_equal": bool((bm["passed"] == b27.loc[bm.index, "passed"]).all()),
           "n_contact_equal": bool((bm["n_contact"] == b27.loc[bm.index, "n_contact"]).all()),
           "n_gateway_equal": bool((bm["n_gateway"] == b27.loc[bm.index, "n_gateway"]).all())}
    LNUL = pd.read_csv(P.out("nulls/atlases") / "localization/localization.csv").set_index(["dataset", "pair"])
    common = bm.index.intersection(LNUL.index)
    chk["localization_p_equal_atlas_nulls"] = bool(np.allclose(bm.loc[common, "p"], LNUL.loc[common, "p"]))
    chk["localization_pBH_equal_atlas_nulls"] = bool(np.allclose(bm.loc[common, "p_BH"], LNUL.loc[common, "p_BH"]))
    chk["n_checked_localization"] = int(len(common))
    E.log(f"frozen-BMI checks: {chk}")

    # per boundary (wide)
    pb = []
    for (ds, pair), g in D.groupby(["dataset", "pair"], sort=False):
        g = g.set_index("rep")
        if "bmi" not in g.index:
            continue
        r = {"dataset": ds, "pair": pair, "family": bool(g.loc["bmi", "family"]), "bmi_passed": bool(g.loc["bmi", "passed"]),
             "bmi_n_gateway": int(g.loc["bmi", "n_gateway"]), "bmi_ratio": float(g.loc["bmi", "contact_ratio"]), "bmi_call3": g.loc["bmi", "call3"],
             "bmi_flag": bool(g.loc["bmi", "flagged_third_state"])}
        seeds = [s for s in SEEDS if s in g.index]
        r["n_seeds"] = len(seeds)
        for s in seeds:
            k = s.replace("scVI_seed", "s")
            r[f"{k}_passed"] = bool(g.loc[s, "passed"])
            r[f"{k}_n_gateway"] = int(g.loc[s, "n_gateway"])
            r[f"{k}_ratio"] = float(g.loc[s, "contact_ratio"])
            r[f"{k}_p"] = float(g.loc[s, "p"])
            r[f"{k}_call3"] = g.loc[s, "call3"]
            r[f"{k}_flag"] = bool(g.loc[s, "flagged_third_state"])
            r[f"{k}_jacc_gw_vs_bmi"] = float(g.loc[s, "jaccard_gateway_vs_bmi"])
        if seeds:
            npass = sum(bool(g.loc[s, "passed"]) for s in seeds)
            r["scvi_n_pass"] = npass
            r["scvi_majority_pass"] = npass * 2 > len(seeds)  # >= 2 of 3 seeds
            r["gate1_robust"] = r["scvi_majority_pass"] == r["bmi_passed"]
            r["gate1_unanimous_agree"] = all(bool(g.loc[s, "passed"]) == r["bmi_passed"] for s in seeds)
            calls = [g.loc[s, "call3"] for s in seeds]
            vc = pd.Series(calls).value_counts()
            maj = vc.index[0] if vc.iloc[0] * 2 > len(seeds) else "no majority"
            r["scvi_majority_call3"] = maj
            r["call3_robust"] = maj == r["bmi_call3"]
            r["call3_n_agree"] = int(sum(c == r["bmi_call3"] for c in calls))
            for tag_ in ("0p5", "2p0"):
                c = f"call3_res{tag_}"
                if c in g.columns:
                    cs = [g.loc[s, c] for s in seeds]
                    vc2 = pd.Series(cs).value_counts()
                    mj = vc2.index[0] if vc2.iloc[0] * 2 > len(seeds) else "no majority"
                    r[f"bmi_{c}"] = g.loc["bmi", c]
                    r[f"scvi_majority_{c}"] = mj
                    r[f"{c}_robust"] = mj == g.loc["bmi", c]
            jb = [float(g.loc[s, "jaccard_gateway_vs_bmi"]) for s in seeds]
            r["jacc_gw_bmi_vs_scvi_median"] = float(np.nanmedian(jb)) if np.isfinite(jb).any() else np.nan
            js = J[(J.dataset == ds) & (J.pair == pair) & (J.kind == "gateway") & (J.rep1 != "bmi")]["jaccard"]
            r["jacc_gw_scvi_seed_pairs_median"] = float(js.median()) if len(js) else np.nan
            r["jacc_gw_scvi_seed_pairs_min"] = float(js.min()) if len(js) else np.nan
            r["jacc_gw_scvi_seed_pairs_max"] = float(js.max()) if len(js) else np.nan
            if not r["gate1_robust"]:
                r["direction"] = "scVI stricter (fails)" if r["bmi_passed"] else "scVI looser (passes)"
            elif not r["call3_robust"]:
                order = {"no interface": 0, "broad overlap zone": 1, "interface": 2}
                r["direction"] = ("scVI calls it more localized" if order.get(maj, -1) > order[r["bmi_call3"]] else "scVI calls it less localized") \
                    if maj != "no majority" else "scVI seeds disagree"
            else:
                r["direction"] = ""
        pb.append(r)
    PB = pd.DataFrame(pb)
    PB.to_csv(S / "per_boundary.csv", index=False)
    PB = PB[PB["n_seeds"] > 0].copy()

    # per atlas
    pa = []
    for ds, g in PB.groupby("dataset", sort=False):
        if "gate1_robust" not in g:
            continue
        ok = bool(g["gate1_robust"].all() and g["call3_robust"].all())
        diff = g[~(g["gate1_robust"] & g["call3_robust"])]
        pa.append({"dataset": ds, "n_boundaries": len(g), "bmi_pass": int(g.bmi_passed.sum()), "scvi_majority_pass": int(g.scvi_majority_pass.sum()),
                   "bmi_interfaces": int((g.bmi_call3 == "interface").sum()), "scvi_majority_interfaces": int((g.scvi_majority_call3 == "interface").sum()),
                   "gate1_robust": int(g.gate1_robust.sum()), "call3_robust": int(g.call3_robust.sum()),
                   "verdict": "reproduced with scVI" if ok else "partly reproduced",
                   "differing": "; ".join(f"{p} ({d})" for p, d in zip(diff.pair, diff.direction))})
    PA = pd.DataFrame(pa)
    PA.to_csv(S / "per_atlas.csv", index=False)

    # overall agreement
    ag = []
    if "gate1_robust" in PB:
        k = int(PB.gate1_robust.sum()); n = len(PB)
        ag.append({"metric": "Gate 1 call robust (scVI majority = BMI), 27 boundaries", "k": k, "n": n, "frac": k / n, "ci": E.wilson(k, n)})
        F = PB[PB.family]
        k = int(F.call3_robust.sum()); n = len(F)
        ag.append({"metric": "three-level call robust, 23 family boundaries", "k": k, "n": n, "frac": k / n, "ci": E.wilson(k, n)})
        k = int(PB.call3_robust.sum()); n = len(PB)
        ag.append({"metric": "three-level call robust, 27 boundaries", "k": k, "n": n, "frac": k / n, "ci": E.wilson(k, n)})
        for tag_ in ("0p5", "2p0"):
            c = f"call3_res{tag_}_robust"
            if c in F:
                k = int(F[c].sum())
                ag.append({"metric": f"three-level call robust at fixed resolution {tag_.replace('p', '.')}, family boundaries", "k": k, "n": len(F),
                           "frac": k / len(F), "ci": E.wilson(k, len(F))})
        bm = D[D.rep == "bmi"].set_index(["dataset", "pair"])
        for s in SEEDS:
            sd = D[D.rep == s].set_index(["dataset", "pair"])
            ix = bm.index.intersection(sd.index)
            if not len(ix):
                continue
            a, b = bm.loc[ix, "passed"].to_numpy(bool), sd.loc[ix, "passed"].to_numpy(bool)
            k = int((a == b).sum())
            ag.append({"metric": f"Gate 1 agreement BMI vs {s}", "k": k, "n": len(ix), "frac": k / len(ix), "ci": E.wilson(k, len(ix)),
                       "kappa": kappa(a, b), "bmi_pass_only": int((a & ~b).sum()), "scvi_pass_only": int((~a & b).sum())})
            c1, c2 = bm.loc[ix, "call3"].to_numpy(), sd.loc[ix, "call3"].to_numpy()
            k = int((c1 == c2).sum())
            ag.append({"metric": f"three-level agreement BMI vs {s}", "k": k, "n": len(ix), "frac": k / len(ix), "ci": E.wilson(k, len(ix))})
        for s1, s2 in itertools.combinations(SEEDS, 2):
            a = D[D.rep == s1].set_index(["dataset", "pair"])
            b = D[D.rep == s2].set_index(["dataset", "pair"])
            ix = a.index.intersection(b.index)
            if not len(ix):
                continue
            k = int((a.loc[ix, "passed"].to_numpy() == b.loc[ix, "passed"].to_numpy()).sum())
            ag.append({"metric": f"Gate 1 agreement {s1} vs {s2}", "k": k, "n": len(ix), "frac": k / len(ix), "ci": E.wilson(k, len(ix))})
            k = int((a.loc[ix, "call3"].to_numpy() == b.loc[ix, "call3"].to_numpy()).sum())
            ag.append({"metric": f"three-level agreement {s1} vs {s2}", "k": k, "n": len(ix), "frac": k / len(ix), "ci": E.wilson(k, len(ix))})
        both = J[(J.kind == "gateway") & (J.rep1 == "bmi") & (J.n1 > 0) & (J.n2 > 0)]
        if len(both):
            cont = both.intersection / both.n1
            ag.append({"metric": "fraction of BMI gateway cells inside the scVI gateway set (both non-empty)", "n": len(both), "median": float(cont.median()),
                       "q25": float(cont.quantile(0.25)), "q75": float(cont.quantile(0.75))})
            ratio = both.n2 / both.n1
            ag.append({"metric": "scVI / BMI gateway-set size ratio (both non-empty)", "n": len(both), "median": float(ratio.median()),
                       "q25": float(ratio.quantile(0.25)), "q75": float(ratio.quantile(0.75))})
        seedp = J[(J.kind == "gateway") & (J.rep1 != "bmi") & (J.n1 > 0) & (J.n2 > 0)]
        for name, x in (("gateway Jaccard BMI vs scVI (both non-empty)", both.jaccard), ("gateway Jaccard scVI seed vs seed (both non-empty)", seedp.jaccard)):
            if len(x):
                ag.append({"metric": name, "n": len(x), "median": float(x.median()), "q25": float(x.quantile(0.25)), "q75": float(x.quantile(0.75))})
    AG = pd.DataFrame(ag)
    AG.to_csv(S / "agreement_summary.csv", index=False)
    pd.Series(chk).to_json(S / "frozen_bmi_checks.json", indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(PA.to_string())
        print(AG.to_string())


if __name__ == "__main__":
    main()
