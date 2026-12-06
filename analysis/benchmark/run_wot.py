#!/usr/bin/env python
"""Benchmark against reference methods, WOT serum MET|IPS: descriptive comparison (Extended Data Fig. 14;
Supplementary Note 4). No pass/fail.

phase t1 : CellRank RealTimeKernel on the expression-based serum transport maps (days >= 7.0),
           terminal states IPS (IPS-labelled day-18 cells) vs non-IPS (all other day-18 cells);
           secondary restriction IPS vs Stromal. Two-state entropy; overlap of the |G| = 66 highest-entropy
           MET/IPS cells with the gateway cells G (locked interface test on X_bmi_joint of the trained model)
           and with the 83 gateway cells of the original procedure.
phase g1 : Slingshot (start MET, end IPS) + tradeSeq interior-peak contrast on MET u IPS cells; the 66 cells
           nearest the pseudotime of the interior point t* are compared with the same two sets.

Inputs: WOT serum embeddings, original gateway cells and transport maps from the archive. Outputs:
<work>/benchmark/wot/ (t1_wot_cells.csv.gz, t1_wot_summary.json, g1_wot_genes.csv.gz, g1_wot_summary.json).
Usage: python run_wot.py t1 | g1
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths  # noqa: E402  (not "as P": P is used as a local variable below)
from _lib.core import limit_threads  # noqa: E402

NT = int(os.environ.get("BENCH_THREADS", "3"))
limit_threads(NT)
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

import benchlib as K  # noqa: E402

warnings.filterwarnings("ignore")
EMB = paths.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/outputs/wot_serum/trained/embeddings.h5ad")
HIST = paths.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/outputs/results/wot_serum/MET_IPS/is_gateway.npy")
TMAPS = paths.original("original/binary_mi_2025/wot/data/wot_tmap_serum")
OUT = K.STEP / "wot"
D0 = 7.0


def base():
    """Labels, days, cell names, gateway mask of the locked interface test (MET|IPS), gateway mask of the
    original procedure, and the interface-test result."""
    from _lib.core import data, score

    lab = data.read_obs_column(str(EMB), "wot_fine")
    day = data.read_obs_column(str(EMB), "day").astype(float)
    names = data.read_obs_names(str(EMB))
    Z = data.read_obsm(str(EMB), "X_bmi_joint")
    P = score.Gate1Params.from_yaml(str(K.GATE1_YAML))
    g = score.gate1(lab, "MET", "IPS", P, Z=Z, seed=0, n_jobs=NT)
    v2 = np.zeros(lab.size, bool)
    v2[g.gateway_cells] = True
    hist = np.load(HIST)
    return lab, day, names, v2, hist, g


def overlap(sel, ref, pop):
    """sel, ref, pop boolean masks; overlap of sel with ref within pop, hypergeometric upper tail."""
    s, r = sel & pop, ref & pop
    k, n, N, M = int((s & r).sum()), int(s.sum()), int(r.sum()), int(pop.sum())
    p = float(hypergeom.sf(k - 1, M, N, n)) if n and N else float("nan")
    jac = k / max(int((s | r).sum()), 1)
    return {"n_sel": n, "n_ref_in_pop": N, "overlap": k, "expected": n * N / max(M, 1), "jaccard": jac, "p_hypergeom": p}


def build_rtk(sub, days):
    """CellRank RealTimeKernel on the serum maps for consecutive days (threshold 'auto', diagonal self-transitions)."""
    import anndata as ad
    import cellrank as cr

    couplings = {}
    for a, b in zip(days[:-1], days[1:]):
        f = TMAPS / f"wot_tmap_serum_traj_{a}_{b}.h5ad"
        if not f.exists():
            f = TMAPS / f"wot_tmap_serum_traj_{a:g}_{b:g}.h5ad"
        couplings[(a, b)] = ad.read_h5ad(f)
    k = cr.kernels.RealTimeKernel(sub, time_key="day", couplings=couplings, policy="sequential")
    k.compute_transition_matrix(threshold="auto", self_transitions="diagonal")
    return k


def absorb_recursive(T, dvec, days, term_class, n_class):
    """Exact absorption probabilities of the forward real-time chain: every last-day cell is absorbing
    (term_class gives its class), and a cell at day t moves only to day t+1, so P_t = T[t, t+1] P_{t+1}.
    This is the solution of CellRank's linear system (I - Q) X = R for the same transition matrix."""
    T = sparse.csr_matrix(T)
    P = np.zeros((T.shape[0], n_class))
    last = np.flatnonzero(dvec == days[-1])
    P[last, term_class[last]] = 1.0
    max_same = 0.0
    for t, t1 in zip(days[-2::-1], days[:0:-1]):
        idx = np.flatnonzero(dvec == t)
        nxt = np.flatnonzero(dvec == t1)
        Tb = T[idx]
        same_or_other = 1.0 - np.asarray(Tb[:, nxt].sum(axis=1)).ravel()
        max_same = max(max_same, float(np.abs(same_or_other).max()) if idx.size else 0.0)
        P[idx] = Tb[:, nxt] @ P[nxt]
    return P, max_same


def make_sub(lab, day, names, keep):
    import anndata as ad

    sub = ad.AnnData(X=sparse.csr_matrix((int(keep.sum()), 1), dtype=np.float32),
                     obs=pd.DataFrame({"day": day[keep], "label": lab[keep]}, index=names[keep]))
    sub.obs["day"] = sub.obs["day"].astype("category")
    return sub, sorted(sub.obs["day"].cat.categories.astype(float))


def validate_recursion(lab, day, names):
    """Agreement of the recursion with CellRank's own fate-probability solver on days >= 17.0."""
    import cellrank as cr

    keep = day >= 17.0
    sub, days = make_sub(lab, day, names, keep)
    k = build_rtk(sub, days)
    dvec = sub.obs["day"].astype(float).to_numpy()
    sl = sub.obs["label"].to_numpy()
    on = sub.obs_names.to_numpy()
    last = dvec == days[-1]
    est = cr.estimators.GPCCA(k)
    est.set_terminal_states({"IPS": list(on[last & (sl == "IPS")]), "nonIPS": list(on[last & (sl != "IPS")])})
    est.compute_fate_probabilities(show_progress_bar=False, n_jobs=1, use_petsc=False, solver="gmres", tol=1e-10)
    fp = est.fate_probabilities
    P_cr = pd.DataFrame(np.asarray(fp.X), columns=list(fp.names))["IPS"].to_numpy()
    cls = np.where(sl == "IPS", 0, 1)
    P_rec, _ = absorb_recursive(k.transition_matrix, dvec, days, cls, 2)
    return {"days": days, "n_cells": int(sub.n_obs), "max_abs_diff_P_IPS": float(np.max(np.abs(P_cr - P_rec[:, 0]))),
            "pearson": float(np.corrcoef(P_cr, P_rec[:, 0])[0, 1])}


def phase_t1():
    t0 = time.time()
    lab, day, names, v2, hist, g = base()
    val = validate_recursion(lab, day, names)
    print(f"[wot] recursion vs CellRank solver (days >= 17): {val}", flush=True)
    keep = day >= D0
    sub, days = make_sub(lab, day, names, keep)
    t1 = time.time()
    k = build_rtk(sub, days)
    T = k.transition_matrix
    print(f"[wot] transition matrix {T.shape} nnz={T.nnz} in {time.time() - t1:.0f}s", flush=True)
    nnz = int(T.nnz)
    k._couplings = None
    dvec = sub.obs["day"].astype(float).to_numpy()
    sl = sub.obs["label"].to_numpy()
    on = sub.obs_names.to_numpy()
    out = {"d0": D0, "n_cells": int(sub.n_obs), "n_couplings": len(days) - 1, "transition_nnz": nnz, "threshold": "auto", "self_transitions": "diagonal",
           "fate_solver": "exact backward recursion on the CellRank RealTimeKernel transition matrix", "solver_validation_days_ge_17": val}
    res = pd.DataFrame({"cell": on, "day": dvec, "label": sl})
    last = dvec == days[-1]
    for variant, cls_names, cls in (
        ("IPS_vs_nonIPS", ["IPS", "nonIPS"], np.where(sl == "IPS", 0, 1)),
        ("IPS_vs_Stromal", ["IPS", "Stromal", "other"], np.where(sl == "IPS", 0, np.where(sl == "Stromal", 1, 2))),
    ):
        t1 = time.time()
        P, max_same = absorb_recursive(T, dvec, days, cls, len(cls_names))
        H, pB = K._entropy2(P[:, 1], P[:, 0])
        res[f"P_IPS__{variant}"] = pB
        res[f"H__{variant}"] = H
        out[f"{variant}_terminal_sizes"] = {nm: int(np.sum(last & (cls == j))) for j, nm in enumerate(cls_names)}
        out[f"{variant}_row_mass_outside_next_day_max"] = max_same
        out[f"{variant}_seconds"] = round(time.time() - t1, 1)
    del k, T
    res.to_csv(OUT / "t1_wot_cells.csv.gz", index=False)
    # comparisons within MET u IPS cells of days >= d0
    idx_full = np.flatnonzero(keep)
    pop = np.zeros(lab.size, bool)
    pop[idx_full] = np.isin(sl, ["MET", "IPS"])
    n66 = int(v2.sum())
    out["n_v2"] = n66
    out["n_v2_in_pop"] = int((v2 & pop).sum())
    out["n_hist"] = int(hist.sum())
    out["n_hist_in_pop"] = int((hist & pop).sum())
    out["v2_days"] = pd.Series(day[v2]).value_counts().sort_index().to_dict()
    for variant in ("IPS_vs_nonIPS", "IPS_vs_Stromal"):
        H = np.full(lab.size, np.nan)
        H[idx_full] = res[f"H__{variant}"].to_numpy()
        Pi = np.full(lab.size, np.nan)
        Pi[idx_full] = res[f"P_IPS__{variant}"].to_numpy()
        hp = np.where(pop, H, -np.inf)
        top = np.zeros(lab.size, bool)
        top[K.top_cells(hp, n66)] = True
        rk = pd.Series(H[pop]).rank(pct=True).to_numpy()
        rank_full = np.full(lab.size, np.nan)
        rank_full[pop] = rk
        out[variant] = {
            "top66_vs_v2": overlap(top, v2, pop), "top66_vs_hist": overlap(top, hist, pop),
            "v2_entropy_percentile_median": float(np.nanmedian(rank_full[v2 & pop])),
            "hist_entropy_percentile_median": float(np.nanmedian(rank_full[hist & pop])),
            "entropy_median": {"v2": float(np.nanmedian(H[v2 & pop])), "MET": float(np.nanmedian(H[pop & (lab == "MET") & ~v2])),
                               "IPS": float(np.nanmedian(H[pop & (lab == "IPS") & ~v2]))},
            "P_IPS_median": {"v2": float(np.nanmedian(Pi[v2 & pop])), "MET": float(np.nanmedian(Pi[pop & (lab == "MET") & ~v2])),
                             "IPS": float(np.nanmedian(Pi[pop & (lab == "IPS") & ~v2]))},
            "top66_days": pd.Series(day[top]).value_counts().sort_index().to_dict(),
            "top66_labels": pd.Series(lab[top]).value_counts().to_dict(),
        }
    out["seconds_total"] = round(time.time() - t0, 1)
    K.jdump(out, OUT / "t1_wot_summary.json")
    print(json.dumps(out, indent=1, default=str)[:3000], flush=True)


def phase_g1():
    import anndata as ad
    import scanpy as sc

    from _lib.core import data, embed

    t0 = time.time()
    lab, day, names, v2, hist, g = base()
    pop = np.isin(lab, ["MET", "IPS"])
    rows = np.flatnonzero(pop)
    X = data.read_counts_rows(str(EMB), rows)
    var = data.read_var_names(str(EMB))
    a = ad.AnnData(X=X.astype(np.float32), var=pd.DataFrame(index=var))
    sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat_v3")
    hv = np.flatnonzero(a.var["highly_variable"].to_numpy())
    Xh = sparse.csr_matrix(X[:, hv])
    keep_cells = np.asarray(Xh.sum(axis=1)).ravel() > 0
    Zp = embed.PCAEmbedding(n_comps=10, seed=0).fit(Xh[keep_cells]).Z_
    labs = lab[rows][keep_cells]
    genes = var[hv]
    labs_ab = np.where(labs == "MET", "A", "B")
    tab, cells, pts, meta = K.run_g1(Xh[keep_cells], Zp, labs_ab, genes, n_workers=NT, keep_dir=OUT / "g1_raw")
    tab.to_csv(OUT / "g1_wot_genes.csv.gz", index=False)
    cr = rows[keep_cells]
    pt = cells["pseudotime"].to_numpy()
    sc_cell = np.full(lab.size, -np.inf)
    sc_cell[cr] = -np.abs(pt - pts["t_star"])
    popm = np.zeros(lab.size, bool)
    popm[cr] = True
    n66 = int(v2.sum())
    top = np.zeros(lab.size, bool)
    top[K.top_cells(sc_cell, n66)] = True
    out = {"n_cells": int(keep_cells.sum()), "n_hvg": int(hv.size), "points": pts, "meta": meta,
           "n_peak_calls": int(tab["bell"].sum()), "n_trough_calls": int(tab["valley"].sum()),
           "top_peaks": tab.loc[tab["bell"]].sort_values("p_bell")["gene"].head(30).tolist(),
           "top66_vs_v2": overlap(top, v2, popm), "top66_vs_hist": overlap(top, hist, popm),
           "v2_pt_quantiles": np.quantile(sc_cell[v2 & popm], [0.1, 0.5, 0.9]).tolist(),
           "seconds_total": round(time.time() - t0, 1)}
    K.jdump(out, OUT / "g1_wot_summary.json")
    print(json.dumps(out, indent=1, default=str)[:3000], flush=True)


if __name__ == "__main__":
    {"t1": phase_t1, "g1": phase_g1}[sys.argv[1]]()
