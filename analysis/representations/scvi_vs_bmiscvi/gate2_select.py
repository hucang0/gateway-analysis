#!/usr/bin/env python
"""Held-out gene comparison, selection part (offset-independent): locked interface test on the scVI latents of the selection
units (Supplementary Note 3; Extended Data Fig. 10 l). 'gate2' in the file names refers to the program test, which
gate2_test.py runs on these selections.

  python gate2_select.py wot_serum_train|pancreas_train|gastrulation_disc [--seeds 42 0 1 2]

Writes gate2/select/<unit>__scVI_seed<s>.csv (interface-test summary per pair), .npz (gateway/contact cells, unit-local
indices) and the overlap with the BMI-selected gateway set of the held-out analysis on the same unit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as PATHS  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("unit", choices=["wot_serum_train", "pancreas_train", "gastrulation_disc"])
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2])
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
E.set_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data, score  # noqa: E402

WOTH = PATHS.out("heldout/wot")
PAN = PATHS.out("nulls/atlases") / "pancreas/pancreas"
GAS = PATHS.out("heldout/gastrulation")
OUT = E.STEP / "gate2" / "select"
OUT.mkdir(parents=True, exist_ok=True)


def tag(a, b):
    return f"{a}__{b}".replace(" ", "_")


def unit_spec(unit):
    """Labels (unit order), pairs, loader of the BMI-selected gateway set of the held-out analysis, and a note on
    how that analysis ran the interface test."""
    if unit == "wot_serum_train":
        tab = pd.read_parquet(WOTH / "scratch/cells_serum.parquet")
        labels = tab["wot_fine"].to_numpy().astype(str)
        pairs = [("MET", "IPS")]

        def bmi_set(a, b):
            p = WOTH / "out/v2_serum_gateway_cells.npy"
            return np.load(p) if p.exists() else None
        return labels, pairs, bmi_set, "score.gate1 (WOT held-out analysis, Cond.gate1)"
    if unit == "pancreas_train":
        labels = data.read_obs_column(str(E.embedding("pancreas")), "clusters").astype(str)
        pairs = [("Ngn3 low EP", "Ngn3 high EP"), ("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta"),
                 ("Pre-endocrine", "Epsilon"), ("Alpha", "Epsilon"), ("Alpha", "Beta")]

        def bmi_set(a, b):
            p = PAN / f"gateway_{tag(a, b)}.npy"
            return np.load(p) if p.exists() else None
        return labels, pairs, bmi_set, "Gate1Precomputed.evaluate (atlas null analysis, stage_gate1)"
    cov = pd.read_parquet(GAS / "out/covariates_discovery.parquet")
    labels = cov["label"].to_numpy().astype(str)
    keys = {("Anterior Primitive Streak", "Def. endoderm"): "APS_DE", ("Paraxial mesoderm", "Somitic mesoderm"): "PAR_SOM",
            ("Forebrain-Midbrain-Hindbrain", "Neural crest"): "FMH_NC", ("Haematoendothelial progenitors", "Mixed mesoderm"): "HAE_MIX"}

    def bmi_set(a, b):
        # the discovery gateway sets do not depend on the program-test offset, so every run_* folder holds the same sets
        cands = sorted((GAS / "out").glob(f"run_*/discovery/sets_{keys[(a, b)]}.npz"))
        return np.load(cands[0])["gateway_local"] if cands else None
    return labels, list(keys), bmi_set, "score.gate1 (gastrulation held-out analysis, run_gate1); kNN among discovery cells"


def main():
    labels, pairs, bmi_set, how = unit_spec(args.unit)
    P = score.Gate1Params.from_yaml(str(E.LOCK))
    for s in args.seeds:
        lat = E.STEP / "latents/split" / args.unit / f"scVI_seed{s}.npz"
        if not lat.exists():
            E.log(f"{args.unit} seed {s}: latent missing, skipped")
            continue
        out_csv = OUT / f"{args.unit}__scVI_seed{s}.csv"
        if out_csv.exists():
            continue
        Z, meta, _ = E.load_latent(lat)
        assert Z.shape[0] == labels.size
        # exact; gave the same neighbours as score.knn_graph on the latents it was checked on (that log is not shipped)
        idx, dist = E.gpu_knn(Z, k=30)
        rows, sets = [], {}
        for a, b in pairs:
            # each unit uses the interface-test call of its held-out analysis (see unit_spec)
            if args.unit == "pancreas_train":
                r = score.Gate1Precomputed(idx, labels, a, b, Z=Z, n_perm=P.n_perm, seed=0).evaluate(P)
            else:
                r = score.gate1(labels, a, b, P, Z=Z, idx=idx, dist=dist, seed=0)
            sm = {k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in r.summary().items()}
            bm = bmi_set(a, b)
            gw = np.asarray(r.gateway_cells, dtype=np.int64)
            row = {"unit": args.unit, "pair": f"{a}|{b}", "seed": s, **sm, "flagged_third_state": bool(r.flagged),
                   "n_bmi_gateway_unit": None if bm is None else int(len(bm)),
                   "jaccard_vs_bmi_unit": None if bm is None else E.jaccard(gw, bm),
                   "intersection_bmi_unit": None if bm is None else len(set(gw.tolist()) & set(np.asarray(bm).tolist())),
                   "contact_ratio": r.n_contact / max(1, min(int((labels == a).sum()), int((labels == b).sum())))}
            rows.append(row)
            sets[f"{a}|{b}::gateway"] = gw
            sets[f"{a}|{b}::contact"] = np.asarray(r.contact_cells, dtype=np.int64)
            E.log(f"{args.unit} seed {s} {a}|{b}: pass={r.passed} J={r.coherence['J']:.3f} C={r.n_contact} G={r.n_gateway} "
                  f"flag={r.flagged}; BMI set {row['n_bmi_gateway_unit']}, Jaccard {row['jaccard_vs_bmi_unit']}")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        np.savez_compressed(OUT / f"{args.unit}__scVI_seed{s}.npz", **sets)
        (OUT / f"{args.unit}__scVI_seed{s}_how.txt").write_text(how + "\n")


if __name__ == "__main__":
    main()
