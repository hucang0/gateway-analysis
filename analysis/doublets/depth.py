"""Depth diagnostics: total UMI and detected genes of gateway cells vs A/B flanks (one-sided Mann-Whitney,
gateway > flank), plus simulated A+B doublets as reference (_lib.core doublets.simulate_doublets). Methods, "Summed-doublet
model and depth diagnostics"; Extended Data Fig. 13 (supplement/figures/figS9_doublet_depth.py) and the depth column
of the evidence table (evidence_table/scorecard.py).

For every boundary of boundaries27.csv that passes the interface test: gateway cells G and contact set from
comparators/contact_sets, flanks = A and B cells outside the contact set (at most 5000 each, seed 42). A boundary passes the primary check if none of the four one-sided tests (UMI and detected genes,
G > A flank and G > B flank) has p <= 0.05; the secondary check fails only if, for one metric, G is deeper than both
flanks (intersection-union rule). For pancreas and gastrulation, where the counts layer holds spliced counts only,
the tests are repeated on spliced + unspliced counts. WOT depths come from the raw UMIs recovered from ExprMatrix.h5ad,
because the counts layer of the WOT embeddings is rounded CP10k.

Usage: GW_THREADS=1 nice python depth.py
Writes work_dir/depth/e4b/: e4b_depth.csv (one row per boundary), cell_metrics_<ds>.parquet (per-cell totals/detected
used), wot_integer_check.json, e4b_meta.json. The cell-metric files are inputs of prepare.py.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exlib as X  # noqa: E402

X.cap_threads(X.N_THREADS)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from _lib.core import data, de, doublets  # noqa: E402

OUT = X.STEP / "e4b"
OUT.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ per-cell metrics
def stream_metrics(path, layers=("counts",), block_rows=10000):
    """Per-cell total and detected genes of the sum of ``layers`` (CSR in an anndata h5ad)."""
    with h5py.File(path, "r") as f:
        gs = [f["layers"][l] for l in layers]
        shape = tuple(gs[0].attrs["shape"])
        ips = [g["indptr"][:].astype(np.int64) for g in gs]
        n = shape[0]
        tot = np.zeros(n)
        det = np.zeros(n, dtype=np.int64)
        for a in range(0, n, block_rows):
            b = min(n, a + block_rows)
            M = None
            for g, ip in zip(gs, ips):
                s, e = ip[a], ip[b]
                m = sparse.csr_matrix((g["data"][s:e].astype(np.float64), g["indices"][s:e], ip[a:b + 1] - s), shape=(b - a, shape[1]))
                M = m if M is None else M + m
            M.eliminate_zeros()
            tot[a:b] = np.asarray(M.sum(1)).ravel()
            det[a:b] = np.diff(M.indptr) if (M.data > 0).all() else np.asarray((M > 0).sum(1)).ravel()
    return tot, det


def wot_stream(needed_rows: np.ndarray, block_rows=10000):
    """Raw UMIs from ExprMatrix.h5ad (Methods, "Data provenance and transport maps"). Returns totals, detected, max deviation for all
    251,203 rows and a CSR (uint16 counts) of ``needed_rows`` (sorted unique) in that order.

    The stored values are log1p of normalized counts. expm1 divided by the smallest non-zero value of the cell gives
    the raw UMIs if that smallest value is one UMI; the deviation from the nearest integer is kept per cell and
    checked in main() (threshold 0.01)."""
    need = np.zeros(0, dtype=bool)
    with h5py.File(X.WOT_RAW, "r") as f:
        g = f["X"]
        n, p = (int(v) for v in g.attrs["h5sparse_shape"])
        ip = g["indptr"][:].astype(np.int64)
        need = np.zeros(n, dtype=bool)
        need[needed_rows] = True
        L = np.zeros(n)
        det = np.zeros(n, dtype=np.int64)
        dev = np.zeros(n)
        keep_d, keep_i, keep_len = [], [], []
        for a in range(0, n, block_rows):
            b = min(n, a + block_rows)
            s, e = ip[a], ip[b]
            v = np.expm1(g["data"][s:e].astype(np.float64))
            ind = g["indices"][s:e]
            lip = ip[a:b + 1] - s
            nz = np.diff(lip)
            assert (nz > 0).all()
            mn = np.minimum.reduceat(v, lip[:-1])
            k = v / np.repeat(mn, nz)
            r = np.rint(k)
            dev[a:b] = np.maximum.reduceat(np.abs(k - r), lip[:-1])
            L[a:b] = np.add.reduceat(r, lip[:-1])
            det[a:b] = np.add.reduceat((r > 0).astype(np.int64), lip[:-1])
            sel = np.flatnonzero(need[a:b])
            for j in sel:
                keep_d.append(r[lip[j]:lip[j + 1]].astype(np.uint16))
                keep_i.append(ind[lip[j]:lip[j + 1]].astype(np.int32))
                keep_len.append(nz[j])
            if (a // block_rows) % 5 == 0:
                X.log(f"  ExprMatrix rows {b}/{n}")
    indptr = np.concatenate([[0], np.cumsum(keep_len)]).astype(np.int64)
    M = sparse.csr_matrix((np.concatenate(keep_d), np.concatenate(keep_i), indptr), shape=(int(need.sum()), p))
    return L, det, dev, M


# ------------------------------------------------------------------ tests
def mw_greater(x, y):
    """One-sided Mann-Whitney p for x > y (NaN if a group is empty)."""
    if len(x) == 0 or len(y) == 0:
        return np.nan
    return float(mannwhitneyu(x, y, alternative="greater").pvalue)


def doublet_reference(Xab, la, lb, seed):
    """Median total / detected of simulated A+B doublets: summed (downsample=False) and depth-matched (downsample=True,
    the default of simulate_doublets: each sum binomially thinned to a library size drawn from the A and B cells)."""
    n_d = doublets.n_sim_doublets(la.size, lb.size)
    out = {"n_doublets_sim": int(n_d)}
    for tag, ds_ in (("summed", False), ("depthmatched", True)):
        D, _ = doublets.simulate_doublets(Xab, la, lb, n_d, seed=seed, downsample=ds_)
        D = sparse.csr_matrix(D)
        D.eliminate_zeros()
        out[f"dbl_{tag}_median_umi"] = float(np.median(np.asarray(D.sum(1)).ravel()))
        out[f"dbl_{tag}_median_genes"] = float(np.median(np.diff(D.indptr)))
    return out


def boundary_row(r, labels, tot, det, extra_metrics, Xab_fn):
    """One output row for boundary ``r``: medians, ratios and one-sided p values of each depth metric for G vs each
    flank, the pass flags, and the simulated-doublet reference. ``extra_metrics``: further (name, per-cell values)
    pairs (spliced + unspliced sensitivity); ``Xab_fn(ia, ib)`` returns the counts of the A and B cells and their
    row positions in that matrix. Column names starting with E4b keep the identifiers of the original run."""
    n = labels.size
    a, b = r["a"], r["b"]
    cs = X.load_contact(r["dataset"], a, b)
    G, C = cs["gateway"], cs["contact"]
    grp = de.make_groups(n, C, labels, a, b, max_flank=5000, seed=42)
    fa, fb = np.flatnonzero(grp == "A_flank"), np.flatnonzero(grp == "B_flank")
    row = {"dataset": r["dataset"], "pair": r["pair"], "a": a, "b": b, "n_gateway": int(G.size), "n_contact": int(C.size),
           "n_A_flank": int(fa.size), "n_B_flank": int(fb.size)}
    for mname, v in (("umi", tot), ("genes", det)) + tuple(extra_metrics):
        row[f"med_{mname}_G"] = float(np.median(v[G]))
        row[f"med_{mname}_Aflank"] = float(np.median(v[fa]))
        row[f"med_{mname}_Bflank"] = float(np.median(v[fb]))
        row[f"ratio_{mname}_G_over_A"] = row[f"med_{mname}_G"] / row[f"med_{mname}_Aflank"]
        row[f"ratio_{mname}_G_over_B"] = row[f"med_{mname}_G"] / row[f"med_{mname}_Bflank"]
        row[f"p_{mname}_G_gt_A"] = mw_greater(v[G], v[fa])
        row[f"p_{mname}_G_gt_B"] = mw_greater(v[G], v[fb])
    # primary: no evidence that G is deeper than either flank on either metric (no multiplicity correction, so the
    # check is strict); secondary (intersection-union): fails only if G is deeper than both flanks on one metric
    ps = [row[f"p_{m}_G_gt_{s}"] for m in ("umi", "genes") for s in ("A", "B")]
    row["E4b_primary_pass"] = bool(all(p > 0.05 for p in ps))
    row["E4b_secondary_IUT_pass"] = bool(not any(row[f"p_{m}_G_gt_A"] <= 0.05 and row[f"p_{m}_G_gt_B"] <= 0.05 for m in ("umi", "genes")))
    if any(e[0] == "umi_su" for e in extra_metrics):
        ps2 = [row[f"p_{m}_G_gt_{s}"] for m in ("umi_su", "genes_su") for s in ("A", "B")]
        row["E4b_SU_sensitivity_pass"] = bool(all(p > 0.05 for p in ps2))
    ia, ib = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
    Xab, la, lb = Xab_fn(ia, ib)
    # doublet seed: 3000 + row of the boundary in boundaries27.csv
    row.update(doublet_reference(Xab, la, lb, seed=3000 + int(r["row"])))
    row["dbl_seed"] = 3000 + int(r["row"])
    return row


def main():
    t0 = time.time()
    B = X.boundaries27()
    Bp = B[B.passed.astype(bool)]
    rows = []
    meta = {"versions": X.versions(), "threads": X.N_THREADS}
    for ds in ["pancreas", "pancreas_e14", "gastrulation", "kidney"]:
        p = str(X.emb_path(ds))
        labels = data.read_obs_column(p, X.label_key(ds)).astype(str)
        X.log(f"{ds}: streaming counts")
        tot, det = stream_metrics(p, ("counts",))
        extra = []
        cm = pd.DataFrame({"obs_name": data.read_obs_names(p), "label": labels, "total_umi": tot, "detected_genes": det})
        if ds in ("pancreas", "gastrulation"):  # counts = spliced only: S+U sensitivity
            tsu, dsu = stream_metrics(p, ("spliced", "unspliced"))
            extra = [("umi_su", tsu), ("genes_su", dsu)]
            cm["total_umi_su"], cm["detected_genes_su"] = tsu, dsu
        cm.to_parquet(OUT / f"cell_metrics_{ds}.parquet")

        def Xab_fn(ia, ib, p=p):
            rows_ = np.concatenate([ia, ib])
            M = data.read_counts_rows(p, rows_, layer="counts")
            return sparse.csr_matrix(M), np.arange(ia.size), np.arange(ia.size, ia.size + ib.size)

        for _, r in Bp[Bp.dataset == ds].iterrows():
            row = boundary_row(r, labels, tot, det, extra, Xab_fn)
            rows.append(row)
            X.log(f"  {ds} {r['pair']}: UMI G/A/B {row['med_umi_G']:.0f}/{row['med_umi_Aflank']:.0f}/{row['med_umi_Bflank']:.0f} "
                  f"p {row['p_umi_G_gt_A']:.2g}/{row['p_umi_G_gt_B']:.2g}; genes {row['med_genes_G']:.0f}/{row['med_genes_Aflank']:.0f}/{row['med_genes_Bflank']:.0f} "
                  f"p {row['p_genes_G_gt_A']:.2g}/{row['p_genes_G_gt_B']:.2g}; dbl {row['dbl_summed_median_umi']:.0f}/{row['dbl_summed_median_genes']:.0f} -> {row['E4b_primary_pass']}")
            pd.DataFrame(rows).to_csv(OUT / "e4b_depth.csv", index=False)

    # ---------------- WOT: raw UMIs from ExprMatrix.h5ad
    with h5py.File(X.WOT_RAW, "r") as f:
        names = np.array([x[0].decode() if isinstance(x[0], bytes) else str(x[0]) for x in f["obs"][:]])
    pos = pd.Index(names)
    wot = {}
    need = []
    for ds in ("wot_serum", "wot_2i"):
        p = str(X.emb_path(ds))
        bc = data.read_obs_names(p)
        rmap = pos.get_indexer(bc)
        assert (rmap >= 0).all(), ds
        labels = data.read_obs_column(p, X.label_key(ds)).astype(str)
        wot[ds] = (bc, rmap, labels)
        need.append(rmap[np.isin(labels, ["MET", "IPS"])])
    need = np.unique(np.concatenate(need))
    X.log(f"WOT: streaming ExprMatrix ({need.size} rows kept for doublets)")
    L, det_all, dev, M = wot_stream(need)
    # a cell whose recovered counts deviate from integers by >= 0.01 gets NaN depths; the run stops below if a cell of
    # either condition is affected (no exclusion rule is implemented)
    bad = dev >= 0.01
    meta["wot_integer_check"] = {"n_rows": int(L.size), "n_fail": int(bad.sum()), "max_dev": float(dev.max())}
    json.dump(meta["wot_integer_check"], open(OUT / "wot_integer_check.json", "w"), indent=1)
    need_pos = pd.Index(need)
    for ds in ("wot_serum", "wot_2i"):
        bc, rmap, labels = wot[ds]
        tot = L[rmap].astype(float)
        det = det_all[rmap].astype(float)
        badc = bad[rmap]
        tot[badc] = np.nan
        det[badc] = np.nan
        pd.DataFrame({"obs_name": bc, "label": labels, "exprmatrix_row": rmap, "total_umi": tot, "detected_genes": det,
                      "int_dev": dev[rmap]}).to_parquet(OUT / f"cell_metrics_{ds}.parquet")
        if badc.any():
            raise RuntimeError(f"{ds}: {badc.sum()} cells fail the integer check; exclusion path not implemented")

        def Xab_fn(ia, ib, rmap=rmap):
            loc = need_pos.get_indexer(rmap[np.concatenate([ia, ib])])
            assert (loc >= 0).all()
            return M[loc].astype(np.int64), np.arange(ia.size), np.arange(ia.size, ia.size + ib.size)

        for _, r in Bp[Bp.dataset == ds].iterrows():
            row = boundary_row(r, labels, tot, det, [], Xab_fn)
            row["raw_umi_source"] = "ExprMatrix.h5ad (raw UMIs recovered from the log-normalized matrix)"
            rows.append(row)
            X.log(f"  {ds} {r['pair']}: UMI G/A/B {row['med_umi_G']:.0f}/{row['med_umi_Aflank']:.0f}/{row['med_umi_Bflank']:.0f} "
                  f"p {row['p_umi_G_gt_A']:.2g}/{row['p_umi_G_gt_B']:.2g}; genes {row['med_genes_G']:.0f}/{row['med_genes_Aflank']:.0f}/{row['med_genes_Bflank']:.0f} "
                  f"p {row['p_genes_G_gt_A']:.2g}/{row['p_genes_G_gt_B']:.2g}; dbl {row['dbl_summed_median_umi']:.0f}/{row['dbl_summed_median_genes']:.0f} -> {row['E4b_primary_pass']}")
    pd.DataFrame(rows).to_csv(OUT / "e4b_depth.csv", index=False)
    meta["seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(OUT / "e4b_meta.json", "w"), indent=1, default=str)
    X.log(f"done in {meta['seconds']} s")


if __name__ == "__main__":
    main()
