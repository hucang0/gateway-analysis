#!/usr/bin/env python
"""Aggregate the WOT specificity-null outputs: false-program rates per null type/arm/condition
(Extended Data Fig. 3) and boundary_pvalues.csv (WOT rows of the 23-boundary family, adjusted in
evidence_table/build_table.py).

    python summarize.py   (after run_b0h.py and run_v2_nulls.py for both conditions)

Arms: "B0h" = fixed-percentile baseline (run_b0h.py; program = any bell or valley call), "v2" = two-stage workflow
(run_v2_nulls.py; program = boundary-level p <= 0.05). For null (a) of the two-stage workflow the rate is the
leave-one-out false-program rate. Rates carry Wilson 95% intervals. Missing inputs are skipped.
Writes work_dir/nulls/wot/false_program_rates_<offset>.csv and work_dir/nulls/wot/boundary_pvalues.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P.ANALYSIS / "heldout/wot"))
import wotlib as W  # noqa: E402
import v2core as V  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OT = V.OFFTAG
NS, OUT, O4 = W.STEP3 / "null_sets", W.STEP3 / "out", W.STEP4 / "out"
rows = []


def add(cond, ntype, arm, n, k, n_g1=None, note=""):
    """Append one rate row: k programs among n analysed null sets (n_g1: sets that passed the interface test)."""
    lo, hi = W.wilson(int(k), int(n)) if n else (np.nan, np.nan)
    rows.append({"condition": cond, "null": ntype, "arm": arm, "n_analyses": int(n), "n_gate1_pass": n_g1, "n_program": int(k),
                 "rate": k / n if n else np.nan, "ci95_lo": lo, "ci95_hi": hi, "note": note})


for c in ("serum", "2i"):
    # ---------------- B0h
    f = NS / f"b0h_{c}_a_index.csv"
    if f.exists():
        d = pd.read_csv(f)
        add(c, "a pseudo-boundary", "B0h", len(d), d.program.sum(), note=f"depth-matched by thinning; median T {d['T'].median():.0f}")
        add(c, "a pseudo-boundary (unthinned)", "B0h", len(d), d.program_unthinned.sum(), note=f"median T {d['T_unthinned'].median():.0f}")
    f = NS / f"b0h_{c}_b_index.csv"
    if f.exists():
        d = pd.read_csv(f)
        add(c, "b non-adjacent pairs", "B0h", len(d), d.program.sum(), note="; ".join(f"{r.pair}: T={r.T}" for r in d.itertuples()))
    f = NS / f"b0h_{c}_c_index.csv"
    if f.exists():
        d = pd.read_csv(f)
        add(c, "c remote sets", "B0h", len(d), d.program.sum(), note=f"thinned; median T {d['T'].median():.0f}")
        add(c, "c remote sets (unthinned)", "B0h", len(d), d.program_unthinned.sum())
    f = NS / f"b0h_{c}_d_index.csv"
    if f.exists():
        d = pd.read_csv(f)
        add(c, "d label permutation", "B0h", len(d), d.program.sum(), note=f"median n_gateway {d.n_contact.median():.0f}")
    # ---------------- v2
    f = OUT / f"v2_{c}_a_summary_{OT}.json"
    if f.exists():
        s = json.loads(f.read_text())
        add(c, "a pseudo-boundary (leave-one-out)", "v2", s["n_null"], s["loo_false_program"],
            note=f"fraction of null sets with T>0: {s['null_frac_T_gt0']:.3f}")
    f = OUT / f"v2_{c}_b_{OT}.csv"
    if not f.exists() and (OUT / f"v2_{c}_b_gate1.csv").exists():
        d = pd.read_csv(OUT / f"v2_{c}_b_gate1.csv")
        if not d.passed.any():  # every pair failed the interface test: no program test needed, no program
            add(c, "b non-adjacent pairs", "v2", len(d), 0, n_g1=0, note="; ".join(f"{r.pair}: Gate1 fail" for r in d.itertuples()))
    if f.exists():
        d = pd.read_csv(f)
        add(c, "b non-adjacent pairs", "v2", len(d), d.program.sum(), n_g1=int(d.passed.sum()),
            note="; ".join(f"{r.pair}: Gate1 {'pass' if r.passed else 'fail'}" for r in d.itertuples()))
    f = NS / f"v2_{c}_c_index_T_{OT}.csv"
    if f.exists():
        d = pd.read_csv(f)
        add(c, "c remote sets", "v2", len(d), d.program.sum(), note=f"median T {d['T'].median():.0f}")
    f = OUT / f"v2_{c}_d_{OT}.csv"
    if f.exists():
        d = pd.read_csv(f)
        add(c, "d label permutation", "v2", len(d), d.program.sum(), n_g1=int(d.passed.sum()))
tab = pd.DataFrame(rows)
tab.to_csv(W.STEP3 / f"false_program_rates_{OT}.csv", index=False)
print(tab.to_string())

# ---------------- boundary_pvalues.csv (one row per condition of the 23-boundary family)
bp = []
for c in ("serum", "2i"):
    g1f = O4 / f"v2_{c}_gate1.json"
    if not g1f.exists():
        continue
    g1 = json.loads(g1f.read_text())
    rf, sf = O4 / f"v2_{c}_real_{OT}.json", OUT / f"v2_{c}_a_summary_{OT}.json"
    row = {"dataset": f"wot_{c}", "pair": "MET|IPS", "design": f"NB count split within {c} (eps 0.5, tau_UMI 2); Gate 1 on the training fold, genes on the test fold",
           "n_contact": g1.get("n_contact"), "n_gateway": g1.get("n_gateway")}
    if rf.exists() and sf.exists():
        r, s = json.loads(rf.read_text()), json.loads(sf.read_text())
        # fewer than 999 nulls: the smallest attainable p is larger than 1/1000
        rl = s["n_null"] < 999
        row.update({"K_tested": r["K_tested_score"], "T_obs": r["T_obs_score"], "n_null": s["n_null"], "p_boundary": s["p_boundary"],
                    "null_T_q95": s["null_T_q95"], "resolution_limited": rl,
                    "notes": f"offset {OT}; primary statistic T = bell+valley calls by the score fallback (glmGamPoi T={r['T_glm']}); nulls depth-matched by thinning"})
        # optional notes from two sensitivity runs (common flank budget of 600 cells; exact glmGamPoi on 20 nulls)
        # whose scripts are not part of this folder; skipped when the files are absent
        cf, ce = OUT / f"comp_flank600_{c}_{OT}.json", OUT / f"comp_exact_{c}_{OT}.json"
        if cf.exists():
            q = json.loads(cf.read_text())
            row["notes"] += f"; common flank budget 600/600: T_obs {q['T_obs']}, p {q['p']:.3g} (999 nulls)"
        if ce.exists():
            q = json.loads(ce.read_text())
            row["notes"] += f"; exact glmGamPoi on 20 nulls: {q['nulls_ge_obs_glm']} >= observed (score: {q['nulls_ge_obs_score']})"
        # fixed annotation texts of the original run (not computed here)
        row["notes"] += "; specificity check fails for nulls c/d (Gate 2 alone is not interface-specific)"
        if c == "2i":
            row["notes"] += "; contact component flagged third-state (21%)"
    else:
        row.update({"K_tested": None, "T_obs": None, "n_null": 0, "p_boundary": None, "null_T_q95": None, "resolution_limited": None,
                    "notes": "Gate 2 not run" if g1.get("passed") else "Gate 1 failed on the training fold"})
    bp.append(row)
if bp:
    cols = ["dataset", "pair", "design", "n_contact", "n_gateway", "K_tested", "T_obs", "n_null", "p_boundary", "null_T_q95", "resolution_limited", "notes"]
    pd.DataFrame(bp)[cols].to_csv(W.STEP3 / "boundary_pvalues.csv", index=False)
    print(pd.DataFrame(bp)[cols].to_string())
