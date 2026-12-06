#!/usr/bin/env python
"""Boundary-level p-values of the kidney and pancreas boundaries: 17 rows (kidney 7, pancreas E15.5 7,
pancreas E14.5 3) of the 23-boundary family, written to work_dir/nulls/atlases/boundary_pvalues.csv.

evidence_table/build_table.py reads this table together with the gastrulation (nulls/gastrulation) and WOT
(nulls/wot) rows and adjusts across the 23 boundaries (Fig. 11, result table R3).

Kidney (kidney.py, strict design): T = number of discovery genes that replicate (q < 0.1) in the held-out
animals. Pancreas (pancreas_split.py): T = bell + valley calls of the score test on the test part of the count
split. p = (1 + #{T_null >= T_obs}) / (1 + n_null) over the depth-matched pseudo-boundaries. A boundary whose
interface test fails in the discovery unit or in the replication unit gets T_obs = 0 and p = 1.
resolution_limited marks boundaries with fewer than 999 accepted pseudo-boundaries.

Inputs: outputs of kidney.py (--design strict) and pancreas_split.py for the configured offset;
nulls/atlases/localization/localization.csv. Run: python assemble.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

N_REQ = 999  # requested number of pseudo-boundaries per boundary


def loc_table():
    f = C.OUT13 / "localization/localization.csv"
    return pd.read_csv(f).set_index(["dataset", "pair"]) if f.exists() else None


OFF = C.offset_method()


KDESIGN = "strict"  # discovery representation trained on discovery animals only


def kidney_rows(L):
    W = C.OUT13 / "kidney" / KDESIGN / f"gate2_{OFF}"
    pairs = [("PTS3", "NewPT1"), ("PTS2", "PTS1"), ("PTS2", "NewPT1"), ("PTS1", "NewPT1"), ("PTS2", "NewPT2"), ("PC1", "PC2"), ("DCT", "DCT-CNT")]
    dg = pd.read_csv(C.OUT14 / "kidney" / KDESIGN / "discovery_gate1.csv").set_index("pair")
    cgf = C.OUT14 / "kidney" / KDESIGN / f"gate2_{OFF}" / "confirmation_gate1.csv"
    cg = pd.read_csv(cgf).set_index("pair") if cgf.exists() else None
    rows = []
    for a, b in pairs:
        pair = f"{a}|{b}"
        t = f"{a}__{b}"
        tj = W / f"Tobs_{t}.json"
        To = json.load(open(tj)) if tj.exists() else {}
        nf = W / f"nullT_{t}.csv"
        try:
            N = pd.read_csv(nf)
        except Exception:
            N = pd.DataFrame({"T": []})
        if "T" not in N:
            N = pd.DataFrame({"T": []})
        Tn = N["T"].to_numpy()
        T_obs = To.get("T_obs", np.nan)
        n_null = int(Tn.size)
        notes = []
        if not dg.loc[pair, "passed"]:
            notes.append(f"Gate 1 fails in the discovery half (J = {dg.loc[pair, 'coh_J']:.3f}); no frozen list, T_obs = 0, p = 1")
            p = 1.0
            T_obs = 0
        elif cg is not None and not cg.loc[pair, "passed"]:
            notes.append("Gate 1 fails in the confirmation half (retrained representation); T_obs = 0, p = 1")
            p = 1.0
            T_obs = 0
        else:
            p = (1 + np.sum(Tn >= T_obs)) / (1 + n_null) if n_null else np.nan
            sens = W / f"nullT_nodepth_{t}.csv"
            if sens.exists():
                Ts = pd.read_csv(sens)["T"].to_numpy()
                notes.append(f"{n_null} depth-matched nulls (no non-PT population reaches this depth; resolution-limited); sensitivity without depth matching "
                             f"(not for the family): n = {Ts.size}, p = {(1 + np.sum(Ts >= T_obs)) / (1 + Ts.size):.4f}, null q95 = {np.quantile(Ts, 0.95):.1f}")
            notes.append(f"offset {OFF}; T = frozen genes confirmed (BH over K, q<0.1) in the held-out animals; score fallback; contact sets subsampled to <= 500 for T; "
                         f"n_d={To.get('n_d_gateway')} (tested {To.get('n_d_tested')}), n_c={To.get('n_c_gateway')} (tested {To.get('n_c_tested')}); "
                         f"eligible null pops {','.join(To.get('eligible_pops', []))} (EC1 never depth-matched)")
        # resolution-limited: fewer than N_REQ nulls, except for boundaries with no null run because T_obs = 0 by
        # an interface-test failure
        rl = n_null < N_REQ and not (isinstance(p, float) and p == 1.0 and n_null == 0 and T_obs == 0)
        if rl and T_obs == 0:
            notes.append("T_obs = 0: no program at boundary level whatever the null budget")
        pending = dg.loc[pair, "passed"] and not tj.exists()
        if pending:
            notes = ["PENDING: kidney Gate 2 (tmm_groups) still running; not a result"]
            rl = np.nan
        loc = L.loc[("kidney", pair)] if L is not None and ("kidney", pair) in L.index else None
        rows.append({"dataset": "kidney", "pair": pair, "design": "animal split within time point (discovery = replicates 2+3, representation trained on discovery animals only; confirmation = replicate 1, gene-disjoint retrain)",
                     "n_contact": int(dg.loc[pair, "n_contact"]), "n_gateway": int(dg.loc[pair, "n_gateway"]),
                     "K_tested": To.get("K_score_list", 0), "T_obs": T_obs, "n_null": n_null, "p_boundary": p,
                     "null_T_q95": float(np.quantile(Tn, 0.95)) if n_null else np.nan, "resolution_limited": (np.nan if pending else bool(rl and dg.loc[pair, "passed"])),
                     "notes": "; ".join(notes), "third_state_flag": ("kidney", pair) in C.FLAGGED,
                     "localized": bool(loc["localized"]) if loc is not None else np.nan,
                     "n_contact_unit": "discovery half (gateway = Gate 1 components)"})
    return rows


def pancreas_rows(L, ds):
    W = C.OUT13 / "pancreas" / ds
    f = W / f"gate2_{OFF}" / "boundary_T.csv"
    if not f.exists():
        return []
    B = pd.read_csv(f)
    g1 = pd.read_csv(W / "trainfold_gate1.csv").set_index("pair")
    rows = []
    for _, r in B.iterrows():
        pair = r["pair"]
        loc = L.loc[(ds, pair)] if L is not None and (ds, pair) in L.index else None
        n_null = int(r["n_null"])
        notes = f"offset {OFF}; T = bell+valley calls on the test fold (score fallback, phi/gamma from the real test-fold fit); " \
                f"glmGamPoi T = {r.get('T_obs_glmGamPoi', np.nan)}; null pops {r.get('eligible_pops', '')}"
        if r.get("note") and isinstance(r.get("note"), str):
            notes = r["note"]
        rows.append({"dataset": ds, "pair": pair, "design": "NB count split within dataset (eps = 0.5, tau_UMI = 2; training fold selects, test fold tests)",
                     "n_contact": int(g1.loc[pair, "n_contact"]), "n_gateway": int(r["n_gateway"]), "K_tested": int(r.get("K_tested", 0) or 0),
                     "T_obs": int(r["T_obs"]), "n_null": n_null, "p_boundary": r["p_boundary"], "null_T_q95": r.get("null_T_q95", np.nan),
                     "resolution_limited": bool(n_null < N_REQ and int(r["n_gateway"]) > 0), "notes": notes,
                     "third_state_flag": (ds, pair) in C.FLAGGED, "localized": bool(loc["localized"]) if loc is not None else np.nan,
                     "n_contact_unit": "training fold"})
    return rows


def main():
    L = loc_table()
    rows = kidney_rows(L) + pancreas_rows(L, "pancreas") + pancreas_rows(L, "pancreas_e14")
    R = pd.DataFrame(rows)
    cols = ["dataset", "pair", "design", "n_contact", "n_gateway", "K_tested", "T_obs", "n_null", "p_boundary", "null_T_q95", "resolution_limited", "notes",
            "third_state_flag", "localized", "n_contact_unit"]
    R[cols].to_csv(C.OUT13 / "boundary_pvalues.csv", index=False)
    print(R[cols[:11] + ["third_state_flag", "localized"]].to_string())


if __name__ == "__main__":
    main()
