"""Recompute the gateway and contact sets of the 23 boundaries that pass the interface test on full data
(X_bmi_joint of the trained models, locked interface test, the interface-test calibration code path with seed 0)
and save cell ids. Inputs: config/gate1_locked.yaml, config/datasets.json, gate1_calibration/boundaries27.csv.

Writes contact_sets/<tag>.npz (gateway_idx, contact_idx), contact_sets/<tag>_cells.csv
(obs names + role) and contact_sets_summary.csv (counts versus boundaries27.csv).
Usage: python s1_contact_sets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from common import CONTACT_DIR, GATE1, STEP, Timer, cap_threads, emb_path, label_key, log, passing_boundaries

cap_threads(4)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from _lib.core import data, score  # noqa: E402


def main():
    L = yaml.safe_load(open(GATE1))
    P = score.Gate1Params(**{k: v for k, v in L["gate1"].items() if k in score.Gate1Params.__dataclass_fields__})
    B = passing_boundaries()
    CONTACT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, sub in B.groupby("dataset", sort=False):
        tm = Timer()
        with tm("load_knn"):
            p = str(emb_path(ds))
            Z = data.read_obsm(p, "X_bmi_joint").astype(np.float32)
            labels = data.read_obs_column(p, label_key(ds))
            names = data.read_obs_names(p)
            idx, dist = score.knn_graph(Z, k=30, n_jobs=4)
        log(f"{ds}: {Z.shape[0]} cells, knn {tm.t['load_knn']} s")
        for _, r in sub.iterrows():
            a, b = r["a"], r["b"]
            pre = score.Gate1Precomputed(idx, labels, a, b, Z=Z, n_perm=P.n_perm, seed=0)
            res = pre.evaluate(P, with_compositions=True)
            G = np.sort(np.asarray(res.gateway_cells, dtype=np.int64))
            C = np.sort(np.asarray(res.contact_cells, dtype=np.int64))
            np.savez(CONTACT_DIR / f"{r['tag']}.npz", gateway_idx=G, contact_idx=C)
            role = np.where(np.isin(C, G), "gateway", "contact_only")
            pd.DataFrame({"row": C, "obs_name": names[C], "label": labels[C], "role": role}).to_csv(
                CONTACT_DIR / f"{r['tag']}_cells.csv", index=False)
            rows.append({
                "dataset": ds, "pair": r["pair"], "a": a, "b": b, "tag": r["tag"],
                "passed_now": bool(res.passed), "n_gateway_now": int(G.size), "n_contact_now": int(C.size),
                "n_gateway_boundaries27": int(r["n_gateway"]), "n_contact_boundaries27": int(r["n_contact"]),
                "gateway_match": int(G.size) == int(r["n_gateway"]), "contact_match": int(C.size) == int(r["n_contact"]),
                "coh_J_now": float(res.coherence["J"]), "coh_J_boundaries27": float(r["coh_J"]),
                "flagged_third_state": bool(res.flagged), "n_cells": int(Z.shape[0]),
                "n_A": int((labels == a).sum()), "n_B": int((labels == b).sum()),
                "label_composition_G": "; ".join(f"{k} {v}" for k, v in pd.Series(labels[G]).replace("", "(unlabelled)").value_counts().head(6).items()),
            })
            log(f"  {r['pair']}: G={G.size} (boundaries27: {r['n_gateway']}) C={C.size} (boundaries27: {r['n_contact']}) pass={res.passed}")
        del Z, idx, dist
    S = pd.DataFrame(rows)
    S.to_csv(STEP / "contact_sets_summary.csv", index=False)
    print(S[["dataset", "pair", "n_gateway_now", "n_gateway_boundaries27", "n_contact_now", "n_contact_boundaries27", "gateway_match", "contact_match"]].to_string())
    print("ALL MATCH:", bool(S.gateway_match.all() and S.contact_match.all()))


if __name__ == "__main__":
    sys.exit(main())
