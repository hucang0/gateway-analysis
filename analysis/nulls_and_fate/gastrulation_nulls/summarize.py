#!/usr/bin/env python
"""Summaries of the gastrulation specificity nulls: boundary_pvalues.csv (the four gastrulation rows of the
23-boundary family; Fig. 11 and result table R3 through evidence_table/build_table.py) and the false-program
rates (ED Fig. 3, drawn by supplement/figures/figS2_specificity_nulls.py).

Boundary-level p = (1 + #{T_null >= T_obs}) / (1 + n_null) over the null (a) draws of run_nulls_a.py
(p_bh_local4: BH over the four gastrulation boundaries only; the paper adjusts across all 23 in the evidence
table). False-program rates with Wilson 95% intervals, per null and arm: "v2" = the two-stage workflow
(null (a): leave-one-out boundary p <= 0.05 of each draw against the other draws; nulls (b), (d): the full
workflow; null (c): 0 by construction, with the program test alone as a diagnostic), "B0h" = the original
procedure.

Writes into the run folder (out/run_<offset tag>/phi_<source>/); with --final also copies boundary_pvalues.csv
and false_program_rates.csv to the top of this analysis's output folder (work_dir/nulls/gastrulation), where
the evidence table and ED Fig. 3 read them.

Run: python summarize.py --phi_source real --final   (after run_nulls_a.py and run_nulls_bcd.py)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "heldout/gastrulation"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gastlib as G  # noqa: E402
from _lib.core import de  # noqa: E402


def rate_row(null, arm, x, n, note=""):
    """One row of the false-program rate table: x programs out of n, rate and Wilson 95% interval."""
    lo, hi = G.wilson(int(x), int(n))
    return {"null": null, "arm": arm, "n": int(n), "n_program": int(x), "rate": x / n if n else np.nan, "ci_lo": lo, "ci_hi": hi, "note": note}


def main():
    """Boundary-level p-values and false-program rates of one offset run and --phi_source."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--phi_source", choices=["real", "population"], required=True)
    args = ap.parse_args()
    R14 = G.run14()
    R13 = G.run13() / f"phi_{args.phi_source}"
    rep = pd.read_csv(R14 / "replication.csv")
    tobs14 = pd.read_csv(R14 / "confirmation" / "T_obs_score_path.csv")
    g1d = pd.read_csv(R14 / "discovery" / "gate1_discovery.csv")
    rows, rates = [], []
    for key, a, b, k in G.BOUNDARIES:
        p = R13 / f"nullA_{key}.csv"
        mp = R13 / f"nullA_{key}_meta.json"
        r14 = rep[rep.boundary == key].iloc[0]
        t14 = tobs14[tobs14.boundary == key].iloc[0]
        gd = g1d[(g1d.boundary == key) & (g1d.representation == "Z_D")].iloc[0]
        if not p.exists() or not mp.exists():
            rows.append({"dataset": "gastrulation", "pair": f"{a}|{b}", "design": "embryo-pool split (discovery/confirmation), gene-disjoint retrain",
                         "n_contact": r14.n_contact_conf, "n_gateway": r14.n_gateway_conf, "K_tested": t14.K_score, "T_obs": t14.T_obs_score,
                         "n_null": 0, "p_boundary": 1.0 if t14.T_obs_score == 0 else np.nan, "null_T_q95": np.nan, "resolution_limited": True,
                         "notes": "no null run (Gate 1 failed in a half or T_obs = 0)"})
            continue
        meta = json.loads(mp.read_text())
        d = pd.read_csv(p)
        T = d[d.kind == "T"].copy()
        T["T"] = T["T"].astype(int)
        Tn = T["T"].to_numpy()
        T_obs = int(meta["T_obs"])
        if args.phi_source == "real":
            assert T_obs == int(t14.T_obs_score), (key, T_obs, t14.T_obs_score)
        n_null = len(Tn)
        pval = de.boundary_pvalue(T_obs, Tn) if n_null else np.nan
        notes = (f"focal={'yes' if key in G.FOCAL else 'no'}; T = frozen discovery genes confirmed in confirmation half (score path, BH over K, q<0.1); "
                 f"glmGamPoi path: K={int(r14.K)} (bell {int(r14.K_bell)}), confirmed {int(r14.T_glm)}; "
                 f"discovery n_gateway={int(gd.n_gateway)}, n_contact={int(gd.n_contact)}; third-state flag disc={bool(gd.flagged_third_state)}; "
                 f"null: {n_null} depth-matched hyperplane pseudo-boundaries in Z_R ({';'.join(meta['draw_info'].get('eligible', []))}); "
                 f"offset={G.offset_method()}; score-path phi/gamma source={args.phi_source}")
        rows.append({"dataset": "gastrulation", "pair": f"{a}|{b}", "design": "embryo-pool split (discovery/confirmation), gene-disjoint retrain",
                     "n_contact": int(r14.n_contact_conf), "n_gateway": int(r14.n_gateway_conf), "K_tested": int(meta["K_obs"]), "T_obs": T_obs,
                     "n_null": n_null, "p_boundary": pval, "null_T_q95": float(np.quantile(Tn, 0.95)) if n_null else np.nan,
                     "resolution_limited": bool(n_null < 999), "notes": notes})
        # null (a): leave-one-out p of each draw against the other n_null - 1 draws,
        # (1 + #{others >= T_j}) / n_null; also the fraction with T > 0 (not a program call); B0h on the first 100
        if n_null > 1:
            loo = np.array([(1 + (np.delete(Tn, j) >= Tn[j]).sum()) / n_null for j in range(n_null)])
            rates.append(rate_row("a_pseudo", f"v2 ({key})", (loo <= 0.05).sum(), n_null, "Gate 2 alone; leave-one-out boundary p <= 0.05"))
            rates.append(rate_row("a_pseudo", f"v2 T>0 ({key})", (Tn > 0).sum(), n_null, "any confirmed frozen gene (not a program call)"))
        B = d[d.kind == "B0h"]
        if len(B):
            prog = B["b0h_program"].astype(str).str.lower().eq("true")
            rates.append(rate_row("a_pseudo", f"B0h ({key})", prog.sum(), len(B), "same-data Mann-Whitney on the pseudo-boundary sets"))
    bp = pd.DataFrame(rows)
    ok = bp["p_boundary"].notna()
    bp["p_bh_local4"] = np.nan
    bp.loc[ok, "p_bh_local4"] = de.bh(bp.loc[ok, "p_boundary"].to_numpy())
    bp.to_csv(R13 / "boundary_pvalues.csv", index=False)
    # pooled null (a)
    for arm in ("v2", "v2 T>0", "B0h"):
        sub = [r for r in rates if r["null"] == "a_pseudo" and r["arm"].startswith(arm + " (")]
        if sub:
            rates.append(rate_row("a_pseudo", f"{arm} (pooled)", sum(r["n_program"] for r in sub), sum(r["n"] for r in sub)))
    lab = pd.read_csv(G.OUT13 / "b0h_labelings.csv") if (G.OUT13 / "b0h_labelings.csv").exists() else None
    fb = R13 / "null_b_nonadjacent.csv"
    if fb.exists():
        b = pd.read_csv(fb)
        rates.append(rate_row("b_nonadjacent", "v2", b["program"].astype(bool).sum(), len(b), "full pipeline"))
        rates.append(rate_row("b_nonadjacent", "B0h", b["b0h_program"].astype(bool).sum(), len(b)))
    fc = R13 / "null_c_remote.csv"
    if fc.exists():
        c = pd.read_csv(fc)
        rates.append(rate_row("c_remote", "v2", c["v2_full_program"].astype(bool).sum(), len(c), "full pipeline: Gate 1 cannot select s0 = 0 cells"))
        rates.append(rate_row("c_remote", "v2 Gate 2 alone (diagnostic)", c["gate2_alone_program"].astype(bool).sum(), len(c), "p vs null (a) of the boundary; depth not matched"))
        rates.append(rate_row("c_remote", "B0h", c["b0h_program"].astype(bool).sum(), len(c)))
    fd = R13 / "null_d_permutation.csv"
    if fd.exists():
        dd = pd.read_csv(fd)
        rates.append(rate_row("d_permutation", "v2", dd["program"].astype(bool).sum(), len(dd), "full pipeline"))
        rates.append(rate_row("d_permutation", "v2 Gate 1 passed (disc)", dd["gate1_disc_passed"].astype(bool).sum(), len(dd), "not a program call"))
        rates.append(rate_row("d_permutation", "B0h", dd["b0h_program"].astype(bool).sum(), len(dd)))
    rt = pd.DataFrame(rates)
    rt.to_csv(R13 / "false_program_rates.csv", index=False)
    print(bp.drop(columns="notes").to_string(index=False))
    print(rt.to_string(index=False))
    if args.final:
        shutil.copy(R13 / "boundary_pvalues.csv", G.STEP13 / "boundary_pvalues.csv")
        shutil.copy(R13 / "false_program_rates.csv", G.STEP13 / "false_program_rates.csv")


if __name__ == "__main__":
    main()
