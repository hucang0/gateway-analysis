"""The WOT CellRank/Palantir comparison rebuilt from one script (pinned versions; Supplementary Note 4,
Extended Data Fig. 14; also drawn by figures/ed6_wot_cellrank.py).

Usage: GW_THREADS=2 python s5_wot_rebuild.py serum|2i [--skip-h] [--skip-rt]

Per condition:
  H   design of the original analysis replayed under pinned versions: its cell subset, traj_hvg counts,
      normalise/log/PCA 50/k=30; CellRank 0.8 PseudotimeKernel(day, soft) + 0.2 Connectivity with
      single latest-day medoid terminals IPS and Stromal; Palantir (same root/terminals, seed 42).
  RT  CellRank RealTimeKernel on the verified serum maps / recomputed 2i maps (s2_cellrank.py settings):
      (i) terminal cores IPS vs Stromal, (ii) MET vs IPS (the comparator rows, also written to
      cellrank/wot_<cond>__realtime/ in the s2 format).
Selection: top-N entropy among MET/Epithelial/IPS/Stromal cells (H; RT-i) or the s2_cellrank.py pool (RT-ii),
N in {gateway count of the original procedure, |G| of the interface test}. Metrics: Jaccard with both
gateway sets, F_iPSC of the selected cells, label/day composition. Writes wot_rebuild/<cond>/.
Entropies are in nats for H and in bits for RT; only their ranks are used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from common import (N_THREADS, STEP, WOT_HVG, cap_threads, emb_path, label_composition, load_contact, log,
                    passing_boundaries, reachable_to, terminal_core, top_k, versions, knn_from_connectivity)

cap_threads(N_THREADS)

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

from _lib.core import data  # noqa: E402
import s2_cellrank as s2  # noqa: E402

HIST = P.original("analysis/exp/wot/results")
STATE_KEEP = ["", "MET", "Epithelial", "IPS", "Stromal"]
SELECTION_STATES = ["MET", "Epithelial", "IPS", "Stromal"]
F_NEW = {  # per-cell F_iPSC used for the rebuilt metrics
    "serum": P.out("transport_maps") / "results/fipsc_serum_stored.parquet",  # verified expression maps
    "2i": None,  # filled from the transport-map analysis once its recomputed F_iPSC exists (see find_f_2i)
}


def find_f_2i():
    res = P.out("transport_maps") / "results"
    for pat in ("fipsc_2i_new*.parquet", "fipsc_2i_recomputed*.parquet", "fipsc_2i_expr*.parquet", "fipsc_2i*.parquet"):
        for p in sorted(res.glob(pat)):
            if "stored" not in p.name:
                return p
    return None


def medoid_by_day(obs, x, label, mode):
    idx = np.flatnonzero(obs["wot_fine"].astype(str).to_numpy() == label)
    days = obs["day"].astype(float).to_numpy()[idx]
    target = days.max() if mode == "latest" else days.min()
    idx = idx[days == target]
    c = x[idx].mean(0)
    return int(idx[np.argmin(((x[idx] - c) ** 2).sum(1))])


def historical_subset(labels, day, blank_cap=10000):
    keep = np.isin(labels, STATE_KEEP)
    blank = np.flatnonzero(keep & (labels == ""))
    if blank.size > blank_cap:
        order = np.argsort(day[blank], kind="stable")[:blank_cap]
        keep &= labels != ""
        keep[blank[order]] = True
    return np.flatnonzero(keep)


def run_h(cond, names, labels, day):
    """Historical design under pinned versions. Returns {method: entropy over subset}, subset idx, meta."""
    import cellrank as cr
    import palantir

    t0 = time.time()
    sub = historical_subset(labels, day)
    H = ad.read_h5ad(WOT_HVG[f"wot_{cond}"])
    assert np.array_equal(np.asarray(H.obs_names).astype(str), names), "traj_hvg order differs from atlas"
    a = H[sub].copy()
    del H
    if "counts" in a.layers:
        a.X = a.layers["counts"].copy()
    a.obs["wot_fine"] = labels[sub]
    a.obs["day"] = day[sub]
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.pca(a, n_comps=50)
    sc.pp.neighbors(a, n_neighbors=30, use_rep="X_pca")
    x = np.asarray(a.obsm["X_pca"])
    root = medoid_by_day(a.obs, x, "", "earliest")
    ips = medoid_by_day(a.obs, x, "IPS", "latest")
    stromal = medoid_by_day(a.obs, x, "Stromal", "latest")
    meta = {"n_subset": int(sub.size), "root": a.obs_names[root], "ips_terminal": a.obs_names[ips], "stromal_terminal": a.obs_names[stromal],
            "t_preprocess": round(time.time() - t0, 1)}
    out = {}
    # CellRank, kernel of the original analysis (its macrostate step is omitted: it does not affect
    # fate probabilities once terminal states are set explicitly)
    t1 = time.time()
    try:
        pk = cr.kernels.PseudotimeKernel(a, time_key="day").compute_transition_matrix(
            threshold_scheme="soft", frac_to_keep=0.3, check_irreducibility=False, n_jobs=N_THREADS, show_progress_bar=False)
        ck = cr.kernels.ConnectivityKernel(a).compute_transition_matrix()
        g = cr.estimators.GPCCA(0.8 * pk + 0.2 * ck)
        g.set_terminal_states(states={"IPS": [a.obs_names[ips]], "Stromal": [a.obs_names[stromal]]})
        g.compute_fate_probabilities(use_petsc=True, n_jobs=1, show_progress_bar=False)
        P = np.asarray(g.fate_probabilities)
        out["cellrank_H"] = {"entropy": -np.sum(P * np.log(np.clip(P, 1e-12, 1.0)), axis=1), "p_ips": P[:, list(g.fate_probabilities.names).index("IPS")]}
        meta["cellrank_H_seconds"] = round(time.time() - t1, 1)
        meta["cellrank_H_status"] = "ok"
    except Exception as e:
        meta["cellrank_H_status"] = f"failed: {type(e).__name__}: {e}"[:400]
    t1 = time.time()
    try:
        b = a.copy()
        palantir.utils.run_pca(b, n_components=50, use_hvg=False)
        palantir.utils.run_diffusion_maps(b, n_components=10, knn=30, pca_key="X_pca")
        palantir.utils.determine_multiscale_space(b)
        ts = pd.Series({b.obs_names[ips]: "IPS", b.obs_names[stromal]: "Stromal"})
        palantir.core.run_palantir(b, early_cell=b.obs_names[root], terminal_states=ts, knn=30, num_waypoints=1200,
                                   n_jobs=N_THREADS, use_early_cell_as_start=False, save_as_df=True, seed=42)
        bp = b.obsm["palantir_fate_probabilities"]
        if not isinstance(bp, pd.DataFrame):
            bp = pd.DataFrame(bp, index=b.obs_names, columns=b.uns["palantir_fate_probabilities_columns"])
        out["palantir_H"] = {"entropy": b.obs["palantir_entropy"].to_numpy(float), "p_ips": bp["IPS"].to_numpy(float)}
        meta["palantir_H_seconds"] = round(time.time() - t1, 1)
        meta["palantir_H_status"] = "ok"
        del b
    except Exception as e:
        meta["palantir_H_status"] = f"failed: {type(e).__name__}: {e}"[:400]
    return out, sub, meta


def run_rt(cond, outdir_cr):
    """Real-time kernel (s2_cellrank.py settings); returns entropies for IPS-vs-Stromal and MET-vs-IPS cores."""
    import cellrank as cr

    ds = f"wot_{cond}"
    from common import wait_for_memory

    gb = wait_for_memory(30.0)
    log(f"{cond}: {gb:.0f} GB available before the real-time kernel build (top-500/row couplings, ~10 GB peak)")
    t0 = time.time()
    A, tpre = s2.build_counts_pca(ds, hvg_path=WOT_HVG[ds])
    couplings, cinfo = s2.wot_couplings(ds, A)
    cinfo.to_csv(outdir_cr / "coupling_sparsification.csv", index=False)
    K = s2.realtime_kernel(A, couplings)
    del couplings
    meta = {"t_kernel_total": round(time.time() - t0, 1), "map_dir": str(s2.WOT_MAPS[ds]),
            "coupling_kept_mass_median_over_maps": float(cinfo.kept_mass_median.median()),
            "coupling_kept_mass_min_median": float(cinfo.kept_mass_median.min())}
    # (ii) comparator rows: MET vs IPS, written in the s2 format
    B = passing_boundaries()
    B = B[B.dataset == ds]
    t1 = time.time()
    s2.run_boundaries(ds, "realtime", A, K, B, outdir_cr)
    meta["t_comparator_rows"] = round(time.time() - t1, 1)
    out = {}
    cm = pd.read_parquet(outdir_cr / f"{B.iloc[0]['tag']}_cells.parquet")
    out["cellrank_RT_MET_IPS"] = {"entropy": cm["entropy_bits"].to_numpy(float), "p_ips": cm["P_B"].to_numpy(float),
                                  "pool": np.flatnonzero((cm["core"].to_numpy() == "") & ((cm.P_A + cm.P_B).to_numpy() >= 0.5) & np.isfinite(cm.entropy_bits.to_numpy()))}
    # (i) IPS vs Stromal cores
    t1 = time.time()
    labels = A.obs["label"].astype(str).to_numpy()
    knn = knn_from_connectivity(A.obsp["distances"], 29)
    core_i = terminal_core(labels, knn, "IPS", "Stromal")
    core_s = terminal_core(labels, knn, "Stromal", "IPS")
    reach = reachable_to(K.transition_matrix, np.concatenate([core_i, core_s]))
    states = {"IPS": list(A.obs_names[core_i]), "Stromal": list(A.obs_names[core_s])}
    other = np.flatnonzero(~reach)
    if other.size:
        states["Other"] = list(A.obs_names[other])
    try:
        g = cr.estimators.GPCCA(K)
        g.set_terminal_states(states)
        g.compute_fate_probabilities(solver="gmres", use_petsc=True, n_jobs=1, show_progress_bar=False, tol=1e-6)
        P = pd.DataFrame(np.asarray(g.fate_probabilities.X), columns=list(g.fate_probabilities.names))
        PA, PB = P["IPS"].to_numpy(), P["Stromal"].to_numpy()
        from common import restricted_entropy

        _, Hs = restricted_entropy(PA, PB)
        in_core = np.zeros(A.n_obs, bool)
        in_core[np.concatenate([core_i, core_s, other])] = True
        out["cellrank_RT_IPS_Stromal"] = {"entropy": Hs, "p_ips": PA / np.maximum(PA + PB, 1e-300),
                                          "pool": np.flatnonzero(~in_core & ((PA + PB) >= 0.5) & np.isfinite(Hs) & np.isin(labels, SELECTION_STATES))}
        meta.update({"rt_ips_stromal_seconds": round(time.time() - t1, 1), "rt_ips_stromal_status": "ok",
                     "n_core_IPS": int(core_i.size), "n_core_Stromal": int(core_s.size), "n_other_ips_stromal": int(other.size)})
    except Exception as e:
        meta["rt_ips_stromal_status"] = f"failed: {type(e).__name__}: {e}"[:400]
    return out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cond", choices=["serum", "2i"])
    ap.add_argument("--skip-h", action="store_true")
    ap.add_argument("--skip-rt", action="store_true")
    args = ap.parse_args()
    cond = args.cond
    ds = f"wot_{cond}"
    out = STEP / "wot_rebuild" / cond
    out.mkdir(parents=True, exist_ok=True)
    outdir_cr = STEP / "cellrank" / f"{ds}__realtime"
    outdir_cr.mkdir(parents=True, exist_ok=True)
    p = str(emb_path(ds))
    names = data.read_obs_names(p)
    labels = data.read_obs_column(p, "wot_fine")
    day = data.read_obs_column(p, "day").astype(float)
    n = names.size
    hist_gw = np.flatnonzero(np.load(HIST / "gateway" / ds / "MET_IPS" / "is_gateway.npy").astype(bool))
    v2_gw = load_contact(ds, "MET", "IPS")["gateway"]
    # F_iPSC
    f_path = F_NEW[cond] if cond == "serum" else find_f_2i()
    F = None
    f_note = "not available"
    if f_path is not None and f_path.exists():
        fd = pd.read_parquet(f_path)
        col = next((c for c in ("F_new", "F_recomputed", "F_expr", "F_reimpl_new", "F_reimpl_stored", "F") if c in fd.columns), None)
        if col is not None:
            fd = fd.set_index("barcode") if "barcode" in fd.columns else fd
            F = fd[col].reindex(names).to_numpy(float)
            f_note = f"{f_path.relative_to(P.WORK)}:{col}"
    F_hist = pd.read_csv(HIST / "derived/local_validation" / f"{cond}_pipsc_lookup.csv.gz").set_index("barcode")["p_ipsc"].reindex(names).to_numpy(float)
    meta = {"condition": cond, "versions": versions(), "F_iPSC_new": f_note,
            "F_iPSC_hist": f"analysis/exp/wot/results/derived/local_validation/{cond}_pipsc_lookup.csv.gz"
                           + (" (BMI-latent-growth 2i maps; superseded)" if cond == "2i" else " (verified expression maps)")}
    scores = {}  # method -> (entropy over full index (nan outside), pool full idx)
    if not args.skip_h:
        from common import wait_for_memory

        wait_for_memory(30.0)
        log(f"{cond}: H design")
        hres, sub, hmeta = run_h(cond, names, labels, day)
        meta["H"] = hmeta
        sel_pool = sub[np.isin(labels[sub], SELECTION_STATES)]
        for m, r in hres.items():
            e = np.full(n, np.nan)
            e[sub] = r["entropy"]
            scores[m] = (e, sel_pool)
        log(f"{cond}: H done {hmeta}")
    if not args.skip_rt:
        log(f"{cond}: RT kernel")
        rres, rmeta = run_rt(cond, outdir_cr)
        meta["RT"] = rmeta
        for m, r in rres.items():
            scores[m] = (r["entropy"], r["pool"])
        log(f"{cond}: RT done {rmeta}")
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1, default=str)
    rows = []
    sets = {"gateway_historical": hist_gw, "gateway_v2": v2_gw}
    for m, (e, pool) in scores.items():
        np.save(out / f"entropy_{m}.npy", e.astype(np.float32))
        for nlab, N in (("N_hist", hist_gw.size), ("N_v2", v2_gw.size)):
            sel = top_k(e, pool, N)
            np.save(out / f"selected_{m}_{nlab}.npy", sel)
            sets[f"{m}_{nlab}"] = sel
    for name, sel in sets.items():
        r = {"condition": cond, "set": name, "n": int(sel.size),
             "jaccard_vs_hist_gateway": np.intersect1d(sel, hist_gw).size / max(np.union1d(sel, hist_gw).size, 1),
             "jaccard_vs_v2_gateway": np.intersect1d(sel, v2_gw).size / max(np.union1d(sel, v2_gw).size, 1),
             "shared_with_hist_gateway": int(np.intersect1d(sel, hist_gw).size), "shared_with_v2_gateway": int(np.intersect1d(sel, v2_gw).size),
             "median_F_new": float(np.nanmedian(F[sel])) if F is not None and sel.size else np.nan,
             "mean_F_new": float(np.nanmean(F[sel])) if F is not None and sel.size else np.nan,
             "median_F_hist_maps": float(np.nanmedian(F_hist[sel])) if sel.size else np.nan,
             "day_median": float(np.median(day[sel])) if sel.size else np.nan,
             "day_range": f"{day[sel].min():g}-{day[sel].max():g}" if sel.size else "",
             "composition": label_composition(labels, sel)}
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(out / "comparison.csv", index=False)
    print(R.to_string())


if __name__ == "__main__":
    main()
