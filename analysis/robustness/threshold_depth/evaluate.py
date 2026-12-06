#!/usr/bin/env python
"""Threshold and depth sensitivity, step 3: interface test and graph metrics for every finished arm (Extended Data
Fig. 17; run order in thresholdlib.py).

  python evaluate.py [--designs ...] [--threads 2]

Per arm and boundary: decision, coherence, contact and gateway counts, contact ratio n_contact / min(n_A, n_B)
compared with the 5% quantile of its localization null (nulls/atlases/localization/localization.csv), Jaccard
indices of the gateway and contact sets with the reference (the original latent; the stored training-part latent for
pancreas_split) and with the retraining arms. Pancreas designs evaluate all seven E15.5 boundaries and count the
54 hilltop cells of the original analysis among the gateway cells of Pre-endocrine|Alpha and Pre-endocrine|Beta.
The retraining band of a boundary is the range of Jaccard indices with the reference over tau2, base_s2 and base_s3
(same graph, three training seeds); another arm is "within" the band if its Jaccard index is not below that range.
Graph metrics compare each arm's graph with the tau2 graph (per-cell Jaccard of active neighbours, ON shares).

Writes (work_dir/threshold_depth): gate1_metrics.csv, graph_metrics.csv, band_summary.csv, pancreas_gate1_all7.csv,
graph_reproduction.csv (tau2 graph equals the rebuilt graph of graph_comparison; reference gateway sets equal the
stored count-split sets), wot_effective_threshold.csv, and arms/<design>/gate1_<arm>.npz (gateway and contact cells
per boundary). Rows of designs not given in ``--designs`` are kept from earlier runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thresholdlib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--designs", nargs="*", default=["pancreas_full", "pancreas_split", "gastrulation", "wot_serum"])
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()
L.limit(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOC = pd.read_csv(P.out("nulls/atlases") / "localization/localization.csv")
GRAPH_DIR = P.out("graph_comparison") / "graphs"
BAND_ARMS = ["tau2", "base_s2", "base_s3"]
ALL7 = [("Ngn3 low EP", "Ngn3 high EP"), ("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta"),
        ("Pre-endocrine", "Epsilon"), ("Alpha", "Epsilon"), ("Alpha", "Beta")]
HILL = pd.read_csv(P.original("original/bmi_paper/exp/pancreas/results/derived/pancreas/hilltop_cells_95.csv"))
HILL_PAIRS = ("Pre-endocrine|Alpha", "Pre-endocrine|Beta")
all7_rows = []
hill_idx = None


# 54 hilltop cells of the original pancreas analysis (Fig. 9), as barcodes
def hilltop(gw, contact, pair, D):
    """Hub retention (as in the interface-test calibration): the 54 hilltop cells in the gateway / contact set (Pre-endocrine|Alpha, |Beta only)."""
    if D["dataset"] != "pancreas" or pair not in HILL_PAIRS:
        return {}
    gw, contact = np.asarray(gw), np.asarray(contact)
    return {"hilltop_n": int(hill_idx.size), "hilltop_in_gateway": int(np.isin(hill_idx, gw).sum()),
            "hilltop_recall": float(np.isin(hill_idx, gw).mean()), "hilltop_in_contact": int(np.isin(hill_idx, contact).sum())}


def tag(a, b):
    return f"{a}__{b}".replace(" ", "_")


def null_q05(dataset, pair):
    """5% quantile of the localization null of the contact ratio, and the stored contact ratio on the original latent."""
    r = LOC[(LOC.dataset == dataset) & (LOC.pair == pair)]
    return float(r.null_q05.iloc[0]), float(r.contact_ratio.iloc[0])


def sets_from(res):
    return {k: (np.asarray(r.gateway_cells), np.asarray(r.contact_cells)) for k, r in res.items()}


g1_rows, gr_rows, repro_rows = [], [], []
for DS in args.designs:
    D = L.DESIGNS[DS]
    OUT = L.ARMS / DS
    lab = L.labels(DS)
    pairs = D["pairs"]
    # reference (pancreas designs: all 7 E15.5 boundaries that pass the interface test)
    eval_pairs = ALL7 if D["dataset"] == "pancreas" else pairs
    ref_res = L.gate1_all(L.frozen_latent(DS), lab, eval_pairs, args.threads)
    ref = sets_from(ref_res)
    if D["dataset"] == "pancreas":
        names = L.data_names(DS)
        pos = {n: i for i, n in enumerate(names)}
        hill_idx = np.array([pos[bc] for bc in HILL["barcode"].astype(str)])
        globals()["hill_idx"] = hill_idx
    if DS == "pancreas_split":
        for (a, b), (g, c) in ref.items():
            stored = np.load(L.PANC_SPLIT / f"gateway_{tag(a, b)}.npy")
            repro_rows.append({"design": DS, "check": f"reference gateway set {a}|{b} equals the stored count-split set",
                               "value": bool(np.array_equal(np.sort(stored), np.sort(g)))})
    arms = [a for a in L.ARMS_BY_DESIGN[DS] if (OUT / f"{a}_latent.npz").exists()]
    res_all, sets_all = {}, {}
    for arm in arms:
        Z = np.load(OUT / f"{arm}_latent.npz")["Z"]
        res_all[arm] = L.gate1_all(Z, lab, eval_pairs, args.threads)
        sets_all[arm] = sets_from(res_all[arm])
        np.savez_compressed(OUT / f"gate1_{arm}.npz", **{f"gw_{tag(a, b)}": s[0] for (a, b), s in sets_all[arm].items()},
                            **{f"C_{tag(a, b)}": s[1] for (a, b), s in sets_all[arm].items()})
    for (a, b) in pairs:
        pair = f"{a}|{b}"
        q05, r_frozen = null_q05(D["dataset"], pair)
        nA, nB = int((lab == a).sum()), int((lab == b).sum())
        rr = ref_res[(a, b)]
        r_ref = rr.n_contact / min(nA, nB)
        base = {"design": DS, "dataset": D["dataset"], "boundary": pair, "n_A": nA, "n_B": nB, "null_q05_frozen": q05,
                "contact_ratio_frozen_stored": r_frozen}
        g1_rows.append({**base, "arm": "reference", "tau_umi": 2, "depth": 1.0, "seed": 42, "passed": rr.passed,
                        "J": rr.coherence["J"], "min_rho": rr.coherence["min_rho"], "n_contact": rr.n_contact, "n_gateway": rr.n_gateway,
                        "flagged": rr.flagged, "n_components": len(rr.components), "contact_ratio": r_ref,
                        "contact_ratio_rel_ref": 1.0, "below_null_q05": r_ref < q05, "J_gw_ref": 1.0, "J_C_ref": 1.0,
                        **hilltop(rr.gateway_cells, rr.contact_cells, pair, D)})
        for arm in arms:
            r = res_all[arm][(a, b)]
            g, c = sets_all[arm][(a, b)]
            tau, p, seed = L.ARM_SPEC[arm]
            ratio = r.n_contact / min(nA, nB)
            row = {**base, "arm": arm, "tau_umi": tau, "depth": p, "seed": seed, "passed": r.passed, "J": r.coherence["J"],
                   "min_rho": r.coherence["min_rho"], "n_contact": r.n_contact, "n_gateway": r.n_gateway, "flagged": r.flagged,
                   "n_components": len(r.components), "contact_ratio": ratio, "contact_ratio_rel_ref": ratio / r_ref if r_ref else np.nan,
                   "below_null_q05": ratio < q05, "J_gw_ref": L.jacc(g, ref[(a, b)][0]), "J_C_ref": L.jacc(c, ref[(a, b)][1]),
                   **hilltop(g, c, pair, D)}
            for bs in ("base_s2", "base_s3", "tau2"):
                if bs in sets_all and bs != arm:
                    row[f"J_gw_{bs}"] = L.jacc(g, sets_all[bs][(a, b)][0])
                    row[f"J_C_{bs}"] = L.jacc(c, sets_all[bs][(a, b)][1])
            bb = [row.get(f"J_gw_{bs}") for bs in ("base_s2", "base_s3") if row.get(f"J_gw_{bs}") is not None]
            row["J_gw_base_mean"] = float(np.nanmean(bb)) if bb and not all(np.isnan(bb)) else np.nan
            bc = [row.get(f"J_C_{bs}") for bs in ("base_s2", "base_s3") if row.get(f"J_C_{bs}") is not None]
            row["J_C_base_mean"] = float(np.nanmean(bc)) if bc and not all(np.isnan(bc)) else np.nan
            g1_rows.append(row)
    if D["dataset"] == "pancreas":
        for (a, b) in ALL7:
            rr = ref_res[(a, b)]
            all7_rows.append({"design": DS, "boundary": f"{a}|{b}", "arm": "reference", "tau_umi": 2, "depth": 1.0, "seed": 42,
                              "focal": (a, b) in pairs, "passed": rr.passed, "J": rr.coherence["J"], "n_contact": rr.n_contact,
                              "n_gateway": rr.n_gateway, "flagged": rr.flagged, "agrees_with_ref": True, "J_gw_ref": 1.0})
            for arm in arms:
                r = res_all[arm][(a, b)]
                tau, p, seed = L.ARM_SPEC[arm]
                all7_rows.append({"design": DS, "boundary": f"{a}|{b}", "arm": arm, "tau_umi": tau, "depth": p, "seed": seed,
                                  "focal": (a, b) in pairs, "passed": r.passed, "J": r.coherence["J"], "n_contact": r.n_contact,
                                  "n_gateway": r.n_gateway, "flagged": r.flagged, "agrees_with_ref": bool(r.passed) == bool(rr.passed),
                                  "J_gw_ref": L.jacc(r.gateway_cells, rr.gateway_cells)})
    # graph metrics
    gref = OUT / "graph_tau2_p100.npz"
    if gref.exists():
        z0 = np.load(gref, allow_pickle=False)
        i0, w0 = z0["idx"], z0["w"]
        hist_graph = GRAPH_DIR / f"{D['dataset']}_bmi_tau2.npz"
        if DS != "pancreas_split" and hist_graph.exists():
            z7 = np.load(hist_graph, allow_pickle=False)
            repro_rows.append({"design": DS, "check": "tau2 graph idx/w identical to the rebuilt historical graph (graph comparison)",
                               "value": bool(np.array_equal(z7["idx"], i0) and np.allclose(z7["w"], w0))})
        seen = set()
        for arm in arms:
            info = json.loads((OUT / f"{arm}_info.json").read_text())
            gk = info["graph_key"]
            z = np.load(OUT / f"graph_{gk}.npz", allow_pickle=False)
            rep, ons = json.loads(str(z["report"])), json.loads(str(z["on_stats"]))
            nj_all = L.neighbor_jaccard(z["idx"], z["w"], i0, w0)
            for (a, b) in pairs:
                pair = f"{a}|{b}"
                rows = np.flatnonzero(np.isin(lab, [a, b]))
                nj_ab = nj_all[rows]
                gr_rows.append({"design": DS, "dataset": D["dataset"], "boundary": pair, "arm": arm, "graph": gk,
                                "graph_shared_with_tau2": gk == "tau2_p100" and arm != "tau2",
                                "tau_umi": info["tau_umi"], "depth": info["depth"], "graph_input": info.get("graph_input"),
                                "n_genes_kept": rep["n_genes_kept"], "null_threshold": rep["null_threshold"],
                                "binary_density_report": rep["binary_density"], "on_frac_all": ons["on_frac_all"],
                                "on_genes_per_cell_median": ons["on_genes_per_cell_median"], "on_frac_AB": ons[f"on_frac_{pair}"],
                                "on_genes_median_AB": ons[f"on_genes_median_{pair}"], "detected_frac_all": ons["detected_frac_all"],
                                "mean_active_neighbors": rep["mean_neighbors_with_signal"],
                                "nbr_jaccard_vs_tau2_all": float(np.nanmean(nj_all)), "nbr_jaccard_vs_tau2_AB": float(np.nanmean(nj_ab)),
                                "nbr_jaccard_vs_tau2_AB_median": float(np.nanmedian(nj_ab)),
                                "graph_input_total_counts": info["graph_input_total_counts"]})

G1 = pd.DataFrame(g1_rows)
GR = pd.DataFrame(gr_rows)
CE = L.STEP / "complement_edges.csv"
if CE.exists() and len(GR):
    ce = pd.read_csv(CE)[["design", "graph", "n_edges_active", "n_edges_phi_neg_active", "frac_phi_neg_active", "min_phi_active"]]
    GR = GR.merge(ce, on=["design", "graph"], how="left")
# merge with existing tables for designs not re-evaluated
for name, df in (("gate1_metrics.csv", G1), ("graph_metrics.csv", GR)):
    p = L.STEP / name
    if p.exists() and len(df):
        old = pd.read_csv(p)
        old = old[~old.design.isin(args.designs)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(p, index=False)
if all7_rows:
    p = L.STEP / "pancreas_gate1_all7.csv"
    A7 = pd.DataFrame(all7_rows)
    if p.exists():
        old = pd.read_csv(p)
        A7 = pd.concat([old[~old.design.isin(args.designs)], A7], ignore_index=True)
    A7.to_csv(p, index=False)
if repro_rows:
    p = L.STEP / "graph_reproduction.csv"
    R = pd.DataFrame(repro_rows)
    if p.exists():
        old = pd.read_csv(p)
        R = pd.concat([old[~old.design.isin(args.designs)], R], ignore_index=True)
    R.to_csv(p, index=False)

# band summary
G1 = pd.read_csv(L.STEP / "gate1_metrics.csv")
out = []
for (ds, bd), g in G1.groupby(["design", "boundary"], sort=False):
    band = g[g.arm.isin(BAND_ARMS)]
    if len(band) < 3:
        continue
    lo_gw, hi_gw = band.J_gw_ref.min(), band.J_gw_ref.max()
    lo_c, hi_c = band.J_C_ref.min(), band.J_C_ref.max()
    pairs_gw, pairs_c = [], []
    for i, a in enumerate(BAND_ARMS):
        for b in BAND_ARMS[i + 1:]:
            ra = band[band.arm == a].iloc[0]
            # (``col`` is not used; b is never "tau2" here, so the pairs are tau2-base_s2, tau2-base_s3, base_s2-base_s3)
            col = f"J_gw_{b}" if f"J_gw_{b}" in ra and pd.notna(ra.get(f"J_gw_{b}")) else None
            pairs_gw.append(ra.get(f"J_gw_{b}", np.nan) if b != "tau2" else np.nan)
            pairs_c.append(ra.get(f"J_C_{b}", np.nan) if b != "tau2" else np.nan)
    rr = {"design": ds, "boundary": bd, "band_gw_ref_min": lo_gw, "band_gw_ref_max": hi_gw, "band_C_ref_min": lo_c, "band_C_ref_max": hi_c,
          "retrain_pairs_gw": ";".join(f"{x:.3f}" for x in pairs_gw if pd.notna(x)),
          "retrain_pairs_C": ";".join(f"{x:.3f}" for x in pairs_c if pd.notna(x))}
    for _, r in g.iterrows():
        if r.arm in ("reference",) + tuple(BAND_ARMS):
            continue
        rr[f"{r.arm}_gw_within"] = bool(r.J_gw_ref >= lo_gw) if pd.notna(r.J_gw_ref) and pd.notna(lo_gw) else None
        rr[f"{r.arm}_C_within"] = bool(r.J_C_ref >= lo_c) if pd.notna(r.J_C_ref) and pd.notna(lo_c) else None
    out.append(rr)
pd.DataFrame(out).to_csv(L.STEP / "band_summary.csv", index=False)

# WOT: effective raw-UMI threshold of tau on the original rint(CP10k) scale. For each cell, kmin is the smallest raw
# count k (1-10; 99 if none) with rint(k * 1e4 / L) >= tau, i.e. the UMI count that turns a gene ON in that cell
if "wot_serum" in args.designs:
    W = L.WotRaw()
    Lr = np.load(L.WOT_SCR / "umi_all_L.npy")[W.rowmap]
    s = 1e4 / Lr
    rows = []
    for tau in (1, 2, 3):
        kmin = np.full(s.size, 99)
        for k in range(10, 0, -1):
            kmin = np.where(np.rint(k * s) >= tau, k, kmin)
        vc = pd.Series(kmin).value_counts(normalize=True).sort_index()
        rows.append({"tau_umi_on_cp10k_scale": tau, **{f"frac_cells_kmin_{int(k)}": float(v) for k, v in vc.items()},
                     "raw_lib_median": float(np.median(Lr)), "raw_lib_q05": float(np.quantile(Lr, 0.05)),
                     "raw_lib_q95": float(np.quantile(Lr, 0.95))})
    pd.DataFrame(rows).to_csv(L.STEP / "wot_effective_threshold.csv", index=False)
L.log("evaluate done", args.designs)
