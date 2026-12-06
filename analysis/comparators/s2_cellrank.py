"""CellRank 2.0.7 restricted to the two states A and B of each boundary that passes the interface test
(Extended Data Fig. 14; for WOT also Supplementary Note 4).

Usage:  GW_THREADS=2 python s2_cellrank.py <dataset> [--kernel velocity|pseudotime|realtime] [--velocity-mode dynamical|stochastic]

Per dataset: build the comparator representation (PCA of log-normalised counts; never X_bmi_joint)
and the kernel (Methods, "Reference methods"), then per boundary: terminal cores of A and B (no other-label
neighbour in the comparator kNN graph), an `Other` sink for cells that cannot reach either core,
fate probabilities, restricted two-state entropy, top-|G| entropy cells and overlap with the gateway
cells G of the interface test (s1_contact_sets.py). Failures are caught and reported.
Writes cellrank/<dataset>__<kernel>/ (summary.csv, per-cell <tag>_cells.parquet, cache).
The parquet output needs pyarrow.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from common import (KERNEL, N_THREADS, STEP, WOT_HVG, WOT_MAPS, Timer, average_precision, cap_threads, emb_path,
                    knn_from_connectivity, label_composition, label_key, load_contact, log, overlap_metrics,
                    passing_boundaries, reachable_to, restricted_entropy, terminal_core, top_k, versions)

cap_threads(N_THREADS)

import time  # noqa: E402

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import data  # noqa: E402

SEED = 0
TOPK_COUPLING = 500


def read_layer(path, layer):
    with h5py.File(path, "r") as f:
        g = f["layers"][layer] if layer != "X" else f["X"]
        shape = tuple(g.attrs["shape"])
        M = sparse.csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
    return M


# ------------------------------------------------------------------ representations
def build_velocity(ds, mode):
    """scVelo preprocessing of the spliced/unspliced layers (2,000 HVGs, PCA 30, kNN 30, moments) and velocities
    (``mode`` dynamical or stochastic) for one dataset. Returns (AnnData, timings)."""
    import scvelo as scv

    p = str(emb_path(ds))
    obs = pd.DataFrame(index=data.read_obs_names(p))
    obs["label"] = data.read_obs_column(p, label_key(ds))
    var = pd.DataFrame(index=data.read_var_names(p))
    S = read_layer(p, "spliced").astype(np.float32)
    U = read_layer(p, "unspliced").astype(np.float32)
    A = ad.AnnData(X=S.copy(), obs=obs, var=var, layers={"spliced": S, "unspliced": U})
    A.var_names_make_unique()
    tm = {}
    t = time.time()
    scv.pp.filter_and_normalize(A, min_shared_counts=20, n_top_genes=2000, subset_highly_variable=True)
    sc.pp.pca(A, n_comps=30, random_state=SEED)
    sc.pp.neighbors(A, n_neighbors=30, n_pcs=30, random_state=SEED)
    scv.pp.moments(A, n_pcs=None, n_neighbors=None)
    tm["preprocess"] = time.time() - t
    t = time.time()
    if mode == "dynamical":
        scv.tl.recover_dynamics(A, n_jobs=N_THREADS)
        tm["recover_dynamics"] = time.time() - t
        t = time.time()
    scv.tl.velocity(A, mode=mode)
    tm["velocity"] = time.time() - t
    return A, tm


def build_counts_pca(ds, hvg_path=None):
    """normalize_total 1e4 -> log1p -> 2,000 HVG (seurat) -> PCA 30 -> kNN 30. WOT: traj_hvg counts."""
    p = str(emb_path(ds))
    names = data.read_obs_names(p)
    obs = pd.DataFrame(index=names)
    obs["label"] = data.read_obs_column(p, label_key(ds))
    tm = {}
    t = time.time()
    if hvg_path is not None:
        H = ad.read_h5ad(hvg_path)
        if not np.array_equal(np.asarray(H.obs_names).astype(str), names):
            H = H[names].copy()
        X = H.layers["counts"] if "counts" in H.layers else H.X
        A = ad.AnnData(X=sparse.csr_matrix(X, dtype=np.float32), obs=obs, var=pd.DataFrame(index=H.var_names))
        A.obs["day"] = data.read_obs_column(p, "day").astype(float)
        del H
    else:
        X = read_layer(p, "counts").astype(np.float32)
        A = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=data.read_var_names(p)))
        A.var_names_make_unique()
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    if hvg_path is None:
        sc.pp.highly_variable_genes(A, n_top_genes=2000, flavor="seurat", subset=True)
    sc.pp.pca(A, n_comps=30, random_state=SEED)
    sc.pp.neighbors(A, n_neighbors=30, n_pcs=30, random_state=SEED)
    tm["preprocess"] = time.time() - t
    return A, tm


def wot_couplings(ds, A):
    """Load each WOT map, keep the TOPK_COUPLING largest entries per row (sparse), report retained mass."""
    d = WOT_MAPS[ds]
    files = sorted(d.glob("*.h5ad"))
    couplings, info = {}, []
    days = set(A.obs["day"].astype(float).unique())
    for f in files:
        stem = f.stem
        *_, s, t_ = stem.split("_")
        s, t_ = float(s), float(t_)
        if s not in days or t_ not in days:
            raise ValueError(f"map {f.name} days not in atlas")
        M = ad.read_h5ad(f)
        X = np.asarray(M.X, dtype=np.float64)
        n, m = X.shape
        k = min(TOPK_COUPLING, m)
        rs = X.sum(1)
        part = np.argpartition(-X, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(X, part, axis=1)
        kept = vals.sum(1) / np.maximum(rs, 1e-300)
        rows = np.repeat(np.arange(n), k)
        S = sparse.csr_matrix((vals.ravel(), (rows, part.ravel())), shape=(n, m))
        couplings[(s, t_)] = ad.AnnData(S, obs=pd.DataFrame(index=M.obs_names.astype(str)), var=pd.DataFrame(index=M.var_names.astype(str)))
        info.append({"map": f.name, "n_src": n, "n_tgt": m, "k_kept": k, "kept_mass_median": float(np.median(kept)),
                     "kept_mass_q10": float(np.quantile(kept, 0.1)), "kept_mass_min": float(kept.min())})
        del X, M, part, vals
    return couplings, pd.DataFrame(info)


# ------------------------------------------------------------------ kernels
def velocity_kernel(A):
    import cellrank as cr

    vk = cr.kernels.VelocityKernel(A).compute_transition_matrix(n_jobs=N_THREADS, show_progress_bar=False)
    ck = cr.kernels.ConnectivityKernel(A).compute_transition_matrix()
    return 0.8 * vk + 0.2 * ck


def pseudotime_kernel(A, root):
    """CellRank PseudotimeKernel on diffusion pseudotime rooted at cell index ``root``."""
    import cellrank as cr

    A.uns["iroot"] = int(root)
    sc.tl.dpt(A, n_dcs=10)
    pk = cr.kernels.PseudotimeKernel(A, time_key="dpt_pseudotime").compute_transition_matrix(
        threshold_scheme="hard", n_jobs=N_THREADS, show_progress_bar=False)
    ck = cr.kernels.ConnectivityKernel(A).compute_transition_matrix()
    return 0.8 * pk + 0.2 * ck


def realtime_kernel(A, couplings):
    import cellrank as cr

    A.obs["day"] = A.obs["day"].astype(float).astype("category")
    k = cr.kernels.RealTimeKernel(A, time_key="day", couplings=couplings, policy="sequential")
    k.compute_transition_matrix(threshold=None, self_transitions="all", conn_weight=0.2,
                                conn_kwargs={"use_rep": "X_pca", "n_neighbors": 30, "random_state": SEED})
    return k


def medoid(Zp, cells):
    c = Zp[cells].mean(0)
    return int(cells[np.argmin(((Zp[cells] - c) ** 2).sum(1))])


# ------------------------------------------------------------------ per boundary
def fate_one(kernel, A, labels, knn, a, b, G):
    """Fate probabilities for one boundary: terminal cores of A and B, an 'Other' sink for cells that
    cannot reach either core, restricted two-state entropy and overlap of the top-|G| entropy cells with G.
    Returns the per-boundary summary and the per-cell table."""
    import cellrank as cr

    t0 = time.time()
    core_a = terminal_core(labels, knn, a, b)
    core_b = terminal_core(labels, knn, b, a)
    T = kernel.transition_matrix
    reach = reachable_to(T, np.concatenate([core_a, core_b]))
    other = np.flatnonzero(~reach)
    states = {a: list(A.obs_names[core_a]), b: list(A.obs_names[core_b])}
    if other.size:
        states["Other"] = list(A.obs_names[other])
    g = cr.estimators.GPCCA(kernel)
    g.set_terminal_states(states)
    # primary solver first; if its result fails CellRank's own row-sum check (non-convergence),
    # solve the same linear system with a convergent solver (deviation recorded per boundary)
    if A.n_obs <= 30000:
        attempts = [("gmres", True, 1e-6, None), ("direct", False, 1e-6, None)]
        solver_log = []
    else:
        # the primary GMRES (tol 1e-6) did not converge within 30 min on gastrulation APS|DE (89k cells);
        # BiCGStab + ILU(1) converges in ~10 iterations on the same system
        nnz_row = kernel.transition_matrix.nnz / A.n_obs
        if nnz_row > 100:  # WOT real-time kernel (~500 entries/row): ILU(1) fill-in would not fit in memory; PETSc default PC (ILU(0))
            attempts = [("bcgs", True, 1e-10, None), ("gmres", True, 1e-10, None)]
        else:
            attempts = [("bcgs", True, 1e-10, "ilu"), ("gmres", True, 1e-10, "ilu")]
        solver_log = ["gmres/petsc tol=1e-06 pc=None: skipped for n > 30,000 (no convergence within 30 min on gastrulation)"]
    for solver, petsc, tol, pc in attempts:
        try:
            g.compute_fate_probabilities(solver=solver, use_petsc=petsc, n_jobs=1, show_progress_bar=False, tol=tol, preconditioner=pc)
            solver_log.append(f"{solver}{'/petsc' if petsc else ''} tol={tol:g} pc={pc}: ok")
            break
        except Exception as e:
            solver_log.append(f"{solver}{'/petsc' if petsc else ''} tol={tol:g} pc={pc}: {str(e)[:60]}")
    else:
        raise RuntimeError("fate probabilities did not converge with any solver: " + " | ".join(solver_log))
    fp = g.fate_probabilities
    P = pd.DataFrame(np.asarray(fp.X), index=A.obs_names, columns=list(fp.names))
    PA, PB = P[a].to_numpy(), P[b].to_numpy()
    PO = P["Other"].to_numpy() if "Other" in P else np.zeros(len(P))
    p, H = restricted_entropy(PA, PB)
    n = A.n_obs
    in_core = np.zeros(n, bool)
    in_core[core_a] = True
    in_core[core_b] = True
    is_other = np.zeros(n, bool)
    is_other[other] = True
    transient = ~in_core & ~is_other
    pool1 = np.flatnonzero(transient & ((PA + PB) >= 0.5) & np.isfinite(H))
    pool2 = pool1[np.isin(labels[pool1], [a, b])]
    k = G.size
    sel1 = top_k(H, pool1, k)
    sel2 = top_k(H, pool2, k)
    secs = time.time() - t0
    cells = pd.DataFrame({"P_A": PA.astype(np.float32), "P_B": PB.astype(np.float32), "P_Other": PO.astype(np.float32),
                          "p_A_restricted": p.astype(np.float32), "entropy_bits": H.astype(np.float32),
                          "core": np.where(np.isin(np.arange(n), core_a), "A", np.where(np.isin(np.arange(n), core_b), "B", np.where(is_other, "Other", ""))),
                          "in_G": np.isin(np.arange(n), G), "top_primary": np.isin(np.arange(n), sel1),
                          "top_AB_only": np.isin(np.arange(n), sel2)}, index=A.obs_names)
    rowsum_err = float(np.abs(P.sum(1) - 1).max())
    out = {"n_core_A": int(core_a.size), "n_core_B": int(core_b.size), "n_other": int(other.size),
           "fate_rowsum_max_err": rowsum_err, "G_in_core": int(np.isin(G, np.concatenate([core_a, core_b])).sum()),
           "G_frac_in_core": float(np.isin(G, np.concatenate([core_a, core_b])).mean()) if G.size else np.nan,
           "median_H_G": float(np.nanmedian(H[G])) if G.size else np.nan,
           "median_H_pool": float(np.nanmedian(H[pool1])) if pool1.size else np.nan,
           "G_H_percentile_in_pool": float(np.mean(np.searchsorted(np.sort(H[pool1]), H[np.intersect1d(G, pool1)], side="right") / pool1.size)) if np.intersect1d(G, pool1).size else np.nan,
           "AP_primary": average_precision(H, pool1, G), "AP_AB_only": average_precision(H, pool2, G),
           "fate_seconds": round(secs, 2), "solver_log": " | ".join(solver_log),
           "primary_gmres_converged": solver_log[0].endswith(": ok"), "solver_used": solver_log[-1].split(":")[0]}
    for tag, sel, pool in (("primary", sel1, pool1), ("AB_only", sel2, pool2)):
        m = overlap_metrics(sel, G, pool)
        out.update({f"{k_}_{tag}": v for k_, v in m.items()})
        out[f"composition_{tag}"] = label_composition(labels, sel)
        out[f"median_H_selected_{tag}"] = float(np.nanmedian(H[sel])) if sel.size else np.nan
    return out, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--kernel", default=None)
    ap.add_argument("--velocity-mode", default="dynamical")
    ap.add_argument("--from-cache", action="store_true")
    args = ap.parse_args()
    ds = args.dataset
    kname = args.kernel or KERNEL[ds]
    outdir = STEP / "cellrank" / f"{ds}__{kname}"
    outdir.mkdir(parents=True, exist_ok=True)
    B = passing_boundaries()
    B = B[B.dataset == ds]
    tm = Timer()
    T0 = time.time()
    meta = {"dataset": ds, "kernel": kname, "versions": versions(), "seed": SEED, "threads": N_THREADS}
    log(f"{ds}: kernel {kname}; {len(B)} boundaries")
    if args.from_cache:
        A, K = load_cache(outdir)
        meta = json.load(open(outdir / "run_meta.json"))
        meta["boundaries_rerun_from_cache"] = time.strftime("%Y-%m-%d %H:%M")
        log(f"{ds}: loaded cache ({A.n_obs} cells)")
        run_boundaries(ds, kname, A, K, B, outdir)
        meta["t_boundaries_from_cache"] = round(time.time() - T0, 1)
        json.dump(meta, open(outdir / "run_meta.json", "w"), indent=1, default=str)
        return
    if kname == "velocity":
        A, tpre = build_velocity(ds, args.velocity_mode)
        meta["velocity_mode"] = args.velocity_mode
        meta.update({f"t_{k}": round(v, 1) for k, v in tpre.items()})
        with tm("kernel"):
            K = velocity_kernel(A)
    else:
        A, tpre = build_counts_pca(ds, hvg_path=WOT_HVG.get(ds) if kname == "realtime" else None)
        meta.update({f"t_{k}": round(v, 1) for k, v in tpre.items()})
        if kname == "pseudotime":
            with tm("diffmap"):
                sc.tl.diffmap(A, n_comps=15)
            K = None
        elif kname == "realtime":
            with tm("load_couplings"):
                couplings, cinfo = wot_couplings(ds, A)
            cinfo.to_csv(outdir / "coupling_sparsification.csv", index=False)
            meta["coupling_kept_mass_median_over_maps"] = float(cinfo.kept_mass_median.median())
            meta["coupling_kept_mass_min_median"] = float(cinfo.kept_mass_median.min())
            meta["map_dir"] = str(WOT_MAPS[ds])
            with tm("kernel"):
                K = realtime_kernel(A, couplings)
            del couplings
    meta.update({f"t_{k}": v for k, v in tm.t.items()})
    meta["n_cells"] = int(A.n_obs)
    log(f"{ds}: representation + kernel done in {time.time() - T0:.0f} s; {meta}")
    save_cache(A, K, outdir)
    json.dump(meta, open(outdir / "run_meta.json", "w"), indent=1, default=str)
    run_boundaries(ds, kname, A, K, B, outdir)
    meta["total_seconds"] = round(time.time() - T0, 1)
    json.dump(meta, open(outdir / "run_meta.json", "w"), indent=1, default=str)
    log(f"{ds}: done in {meta['total_seconds']} s")


def save_cache(A, K, outdir):
    """Representation (+ transition matrix) so that per-boundary solves can be redone without the kernel build."""
    C = ad.AnnData(obs=A.obs[[c for c in A.obs.columns if c in ("label", "day")]].copy())
    C.obs_names = A.obs_names
    for k in ("X_pca", "X_diffmap"):
        if k in A.obsm:
            C.obsm[k] = np.asarray(A.obsm[k])
    for k in ("distances", "connectivities"):
        C.obsp[k] = A.obsp[k]
    if "neighbors" in A.uns:
        C.uns["neighbors"] = {kk: vv for kk, vv in A.uns["neighbors"].items() if kk != "params"} | {"params": dict(A.uns["neighbors"]["params"])}
    if "diffmap_evals" in A.uns:
        C.uns["diffmap_evals"] = A.uns["diffmap_evals"]
    if "day" in C.obs:
        C.obs["day"] = C.obs["day"].astype(float)
    C.write_h5ad(outdir / "cache.h5ad")
    if K is not None:
        sparse.save_npz(outdir / "transition_matrix.npz", sparse.csr_matrix(K.transition_matrix))


def load_cache(outdir):
    """Reload the representation and transition matrix written by :func:`save_cache`. Returns (AnnData, kernel or None)."""
    import cellrank as cr

    A = ad.read_h5ad(outdir / "cache.h5ad")
    A.X = sparse.csr_matrix((A.n_obs, A.n_vars), dtype=np.float32)  # GPCCA reads adata.X.dtype
    K = None
    f = outdir / "transition_matrix.npz"
    if f.exists():
        K = cr.kernels.PrecomputedKernel(sparse.load_npz(f).tocsr(), adata=A)
    return A, K


def run_boundaries(ds, kname, A, K, B, outdir):
    """Per-boundary fate probabilities and overlap metrics; writes summary.csv and per-cell parquet."""
    labels = A.obs["label"].astype(str).to_numpy()
    knn = knn_from_connectivity(A.obsp["distances"], 29)
    Zp = np.asarray(A.obsm["X_pca"])
    rows = []
    for _, r in B.iterrows():
        a, b = r["a"], r["b"]
        G = load_contact(ds, a, b)["gateway"]
        row = {"dataset": ds, "pair": r["pair"], "a": a, "b": b, "kernel": kname, "n_A": int((labels == a).sum()),
               "n_B": int((labels == b).sum()), "status": "ok", "error": ""}
        t0 = time.time()
        try:
            if kname == "pseudotime":
                core_a = terminal_core(labels, knn, a, b)
                root = medoid(Zp, core_a)
                row["root"] = str(A.obs_names[root])
                Kb = pseudotime_kernel(A, root)
                row["kernel_seconds"] = round(time.time() - t0, 2)
            else:
                Kb = K
            res, cells = fate_one(Kb, A, labels, knn, a, b, G)
            row.update(res)
            cells.to_parquet(outdir / f"{r['tag']}_cells.parquet")
        except Exception as e:  # reported as a failure, not retried with other settings
            row["status"] = "failed"
            row["error"] = f"{type(e).__name__}: {e}"[:500]
            traceback.print_exc()
        row["boundary_seconds"] = round(time.time() - t0, 2)
        rows.append(row)
        log(f"  {r['pair']}: {row['status']} " + (f"J={row.get('jaccard_primary', np.nan):.3f} recall={row.get('recall_of_G_primary', np.nan):.3f} "
                                                  f"J_AB={row.get('jaccard_AB_only', np.nan):.3f} cores={row.get('n_core_A')}/{row.get('n_core_B')} other={row.get('n_other')}"
                                                  if row["status"] == "ok" else row["error"]))
        pd.DataFrame(rows).to_csv(outdir / "summary.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
