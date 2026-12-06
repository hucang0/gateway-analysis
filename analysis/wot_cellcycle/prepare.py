#!/usr/bin/env python3
"""WOT per-cell preparation (both conditions; run after gene_lists.py; Methods, "Data provenance").

* recovers raw UMI counts from the WOT tutorial log1p(CP10k) matrix (Methods, "Data provenance")
* scores S/G2M with scanpy on log1p(CP10k) of all cells of the condition (Tirosh lists of gene_lists.py)
* reproduces the flank draw of the original analysis and checks it against its stored DE means
* writes a per-cell table (<work>/wot_cellcycle/out/cells_<cond>.csv.gz, read by the WOT held-out,
  same-day, label and doublet analyses) and raw UMI counts of gateway/MET/IPS cells
  (scratch/counts_<cond>.npz; folder set by CELLCYCLE_SCRATCH)

Usage: python prepare.py
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "6"
import json, sys, time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from _lib.original_procedure import GatewayRunConfig, get_reference_masks  # noqa: E402

OUT = P.out("wot_cellcycle") / "out"
SCRATCH = Path(os.environ.get("CELLCYCLE_SCRATCH", P.out("wot_cellcycle") / "scratch"))
DEMO = P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy")
RAW = DEMO / "data/raw/wot_tutorial_input/data/ExprMatrix.h5ad"
EMB = {c: DEMO / f"outputs/wot_{c}/trained/embeddings.h5ad" for c in ("serum", "2i")}
REF = {c: DEMO / f"outputs/results/wot_{c}/MET_IPS" for c in ("serum", "2i")}
PIPSC = {c: P.original(f"analysis/exp/wot/results/derived/local_validation/{c}_pipsc_lookup.csv.gz") for c in ("serum", "2i")}
HIST_S = ["Mcm5", "Pcna", "Tyms", "Fen1", "Mcm2", "Mcm4", "Rrm1", "Ung", "Gins2", "Mcm6", "Cdca7", "Dtl", "Prim1",
          "Uhrf1", "Mlf1ip", "Hells", "Rfc2", "Rpa2", "Nasp", "Rad51ap1", "Gmnn", "Wdr76", "Slbp", "Ccne2", "Ubr7",
          "Pold3", "Msh2", "Atad2", "Rad51", "Rrm2", "Cdc45", "Cdc6", "Exo1", "Tipin", "Dscc1", "Blm", "Casp8ap2",
          "Usp1", "Clspn", "Pola1", "Chaf1b", "Brip1", "E2f8"]
HIST_G2M = ["Hmgb2", "Cdk1", "Nusap1", "Ube2c", "Birc5", "Tpx2", "Top2a", "Ndc80", "Cks2", "Nuf2", "Cks1b", "Mki67",
            "Tmpo", "Cenpf", "Tacc3", "Fam64a", "Smc4", "Ccnb2", "Ckap2l", "Ckap2", "Aurkb", "Bub1", "Kif11", "Anp32e",
            "Tubb4b", "Gtse1", "Kif20b", "Hjurp", "Cdca3", "Hn1", "Cdc20", "Ttk", "Cdc25c", "Kif2c", "Rangap1",
            "Ncapd2", "Dlgap5", "Cdca2", "Cdca8", "Ect2", "Kif23", "Hmmr", "Aurka", "Psrc1", "Anln", "Lbr", "Ckap5",
            "Cenpe", "Ctcf", "Nek2", "G2e3", "Gas2l3", "Cbx5", "Cenpa"]


def log(msg: str) -> None:
    print(f"[prepare {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_raw():
    """Read the WOT tutorial matrix (ExprMatrix.h5ad, log1p(CP10k), CSR) with h5py. Returns (X, cell names, genes)."""
    with h5py.File(RAW, "r") as f:
        obs = f["obs"][:]
        names = np.array([r[0].decode() if isinstance(r[0], bytes) else str(r[0]) for r in obs])
        genes = np.array([r[0].decode() if isinstance(r[0], bytes) else str(r[0]) for r in f["var"][:]])
        log("reading ExprMatrix X (gzip) ...")
        indptr = f["X/indptr"][:].astype(np.int64)
        indices = f["X/indices"][:]
        data = f["X/data"][:]
    X = sparse.csr_matrix((data, indices, indptr), shape=(len(names), len(genes)))
    return X, names, genes


def recover_counts(Xl: sparse.csr_matrix, chunk: int = 20000):
    """Xl: log1p(CP10k) CSR. Returns int32 UMI CSR, L, max deviation from integer.

    Assumes that the smallest non-zero value of each cell is 1 UMI: counts = expm1(x) / min_cell(expm1(x)),
    rounded. ``dev`` (largest distance of a recovered count from an integer, per cell) checks the assumption."""
    n = Xl.shape[0]
    L = np.zeros(n); dev = np.zeros(n); rows = []
    for a in range(0, n, chunk):
        sub = Xl[a:a + chunk]
        ip = sub.indptr
        v = np.expm1(sub.data.astype(np.float64))
        nnz = np.diff(ip)
        assert (nnz > 0).all()
        s = np.minimum.reduceat(v, ip[:-1])
        k = v / np.repeat(s, nnz)
        r = np.rint(k)
        dev[a:a + len(nnz)] = np.maximum.reduceat(np.abs(k - r), ip[:-1])
        L[a:a + len(nnz)] = np.add.reduceat(r, ip[:-1])
        rows.append(sparse.csr_matrix((r.astype(np.int32), sub.indices.copy(), ip.copy()), shape=sub.shape))
    return sparse.vstack(rows, format="csr"), L, dev


def hist_phase(Xl: sparse.csr_matrix, genes: np.ndarray):
    """Phase rule of the original confound analysis on the rounded-CP10k `counts` layer: mean log1p(CP10k)
    of its S and G2M gene lists; S or G2M if that score is the larger one and above 0.5, else G1.
    Returns (S score, G2M score, phase)."""
    C = Xl.copy(); C.data = np.rint(np.expm1(C.data.astype(np.float64)))
    lib = np.asarray(C.sum(axis=1)).ravel()
    gi = pd.Index(genes)
    out = {}
    for key, gl in (("S", HIST_S), ("G2M", HIST_G2M)):
        idx = gi.get_indexer(gl); idx = idx[idx >= 0]
        sub = C[:, idx].multiply((1e4 / lib)[:, None]).tocsr()
        sub.data = np.log1p(sub.data)
        out[key] = np.asarray(sub.mean(axis=1)).ravel()
    ph = np.full(len(lib), "G1", dtype=object)
    ph[(out["S"] > out["G2M"]) & (out["S"] > 0.5)] = "S"
    ph[(out["G2M"] > out["S"]) & (out["G2M"] > 0.5)] = "G2M"
    return out["S"], out["G2M"], ph


def main() -> None:
    import anndata as ad
    import scanpy as sc
    OUT.mkdir(parents=True, exist_ok=True); SCRATCH.mkdir(parents=True, exist_ok=True)
    gl = json.loads((OUT / "genelist_summary.json").read_text())
    X, names, genes = load_raw()
    log(f"raw matrix {X.shape}, nnz {X.nnz}")
    name_idx = pd.Index(names)
    report = {}
    for cond in ("serum", "2i"):
        log(f"== {cond}")
        emb = ad.read_h5ad(EMB[cond], backed="r")
        obs = emb.obs.copy(); bc = np.asarray(emb.obs_names).astype(str)
        assert list(np.asarray(emb.var_names).astype(str)) == list(genes)
        emb.file.close()
        rows = name_idx.get_indexer(bc); assert (rows >= 0).all()
        Xl = X[rows]
        log("recovering UMI counts")
        U, L, dev = recover_counts(Xl)
        log("scanpy cell-cycle scores")
        A = ad.AnnData(X=Xl, obs=pd.DataFrame(index=bc), var=pd.DataFrame(index=genes))
        sc.tl.score_genes_cell_cycle(A, s_genes=gl["S_genes"], g2m_genes=gl["G2M_genes"])
        log("historical phase rule")
        hs, hg, hph = hist_phase(Xl, genes)
        isg = np.load(REF[cond] / "is_gateway.npy").astype(bool)
        gwref = pd.read_csv(REF[cond] / "gateway_cells.csv")
        assert np.array_equal(bc[isg], gwref["barcode"].to_numpy())
        fine = obs["wot_fine"].astype(str).to_numpy()
        cfg = GatewayRunConfig(dataset_name=f"wot_{cond}", embedding_path=EMB[cond], result_root=OUT)
        ref_a, ref_b = get_reference_masks(fine, isg, cfg)
        lib = np.array([b.rsplit("_", 1)[0] for b in bc])
        pip = pd.read_csv(PIPSC[cond]).set_index("barcode")["p_ipsc"].reindex(bc).to_numpy()
        cells = pd.DataFrame({
            "barcode": bc, "day": obs["day"].to_numpy(), "library": lib,
            "channel": [x.rsplit("_", 1)[1] for x in lib], "medium": [x.split("_")[1] for x in lib],
            "wot_fine": fine, "wot_major_simple": obs["wot_major_simple"].astype(str).to_numpy(),
            "L": L, "logL": np.log(L), "n_genes": np.diff(U.indptr), "umi_maxdev": dev,
            "S": A.obs["S_score"].to_numpy(), "G2M": A.obs["G2M_score"].to_numpy(),
            "phase": A.obs["phase"].astype(str).to_numpy(),
            "S_hist": hs, "G2M_hist": hg, "phase_hist": hph,
            "is_gateway": isg, "Aflank_hist": ref_a, "Bflank_hist": ref_b,
            "is_MET": (fine == "MET") & ~isg, "is_IPS": (fine == "IPS") & ~isg, "p_ipsc": pip})
        cells.to_csv(OUT / f"cells_{cond}.csv.gz", index=False)
        keep = np.where(isg | (fine == "MET") | (fine == "IPS"))[0]
        sparse.save_npz(SCRATCH / f"counts_{cond}.npz", U[keep])
        np.save(SCRATCH / f"counts_{cond}_rows.npy", keep)
        # check: flank sample of the original analysis reproduced (log1p means of rounded CP10k as in run_de)
        de = pd.read_csv(REF[cond] / "all_genes_de.csv")
        gi = pd.Index(genes).get_indexer(de["gene"].head(300))
        C = Xl[:, gi].tocsr().astype(np.float64); C.data = np.log1p(np.rint(np.expm1(C.data)))
        mA = np.asarray(C[ref_a].mean(axis=0)).ravel(); mB = np.asarray(C[ref_b].mean(axis=0)).ravel()
        mG = np.asarray(C[isg].mean(axis=0)).ravel()
        rep = {
            "n_cells": int(len(bc)), "n_gateway": int(isg.sum()), "n_Aflank": int(ref_a.sum()), "n_Bflank": int(ref_b.sum()),
            "n_MET_pool": int(cells.is_MET.sum()), "n_IPS_pool": int(cells.is_IPS.sum()),
            "umi_maxdev_max": float(dev.max()), "n_cells_dev_ge_0.01": int((dev >= 0.01).sum()),
            "L_quantiles_0_5_50_95_100": np.percentile(L, [0, 5, 50, 95, 100]).tolist(),
            "counts_layer_rowsum_range": [float(np.rint(np.expm1(Xl[:2000].data.astype(np.float64))).sum() and 0), 0],
            "hist_flank_check_max_abs_diff_meanA": float(np.abs(mA - de["mean_A"].head(300)).max()),
            "hist_flank_check_max_abs_diff_meanB": float(np.abs(mB - de["mean_B"].head(300)).max()),
            "hist_flank_check_max_abs_diff_meanGW": float(np.abs(mG - de["mean_gateway"].head(300)).max()),
            "p_ipsc_nonmissing": int(np.isfinite(pip).sum()),
            "n_libraries": int(len(set(lib))),
        }
        rep.pop("counts_layer_rowsum_range")
        report[cond] = rep
        log(json.dumps(rep))
        del Xl, U, A, C
    (OUT / "prepare_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
