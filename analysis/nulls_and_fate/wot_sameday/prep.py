#!/usr/bin/env python
"""WOT same-day comparisons: per-cell table for one condition (inputs of analyses A1-A3; see run.py).

    python prep.py serum|2i

Writes out/cells_<cond>.parquet and out/prep_<cond>.json:
  day, library, wot_fine, L (full raw UMI), L_test, S, G2M, phase, F (F_iPSC), set flags,
  s_train (A3), s_bmi (A3 sensitivity b), bridge_hist (A3 sensitivity c),
  pluri_test, core_test (A2/A3, test fold), pluri_full, core_full (not-held-out sensitivities).
Set flags gw_<set> (gateway cells) and ct_<set> (contact set, gateway cells included) for three sets:
  primary     full-depth set: locked interface test on the BMI-scVI latent (comparators/contact_sets)
  countsplit  count-split set: interface test on the training-fold latent (heldout/wot)
  historical  top-percentile set of the original analysis (no contact set; ct_historical = gw_historical)
F_iPSC: serum from the stored expression-based maps, 2i/LIF from the recomputed maps (transport_maps).
prep_<cond>.json records alignment checks (depths, rerun of the interface test, stored training-fold s0).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as Lb  # noqa: E402  (sets thread caps before numpy)

from _lib.core import limit_threads  # noqa: E402

limit_threads(Lb.N_THREADS)
import gc  # noqa: E402

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

from _lib.core import data as v2data  # noqa: E402  (h5ad readers of _lib.core)
from _lib.core import score  # noqa: E402

cond = sys.argv[1]
TAG = f"prep-{cond}"
rep: dict = {"cond": cond}

# ---------------------------------------------------------------- base table (WOT cell-cycle analysis)
c12 = pd.read_csv(Lb.CELLCYCLE / "out" / f"cells_{cond}.csv.gz",
                  usecols=["barcode", "day", "library", "wot_fine", "L", "S", "G2M", "phase", "is_gateway"])
bc = c12.barcode.to_numpy().astype(str)
n = len(bc)
tab = pd.DataFrame({"barcode": bc, "day": c12.day.to_numpy(float), "library": c12.library.astype(str).to_numpy(),
                    "wot_fine": c12.wot_fine.fillna("").astype(str).to_numpy(), "L": c12.L.to_numpy(float),
                    "S": c12.S.to_numpy(float), "G2M": c12.G2M.to_numpy(float), "phase": c12.phase.astype(str).to_numpy()})
tab["gw_historical"] = c12.is_gateway.to_numpy(bool)
tab["ct_historical"] = tab["gw_historical"]

# ---------------------------------------------------------------- F_iPSC (transport maps)
if cond == "serum":
    fp = pd.read_parquet(Lb.TMAPS / "fipsc_serum.parquet", columns=["barcode", "F_hist"]).rename(columns={"F_hist": "F"})
    rep["F_source"] = "transport_maps results/fipsc_serum.parquet: F_hist (stored expression-based serum maps)"
else:
    fp = pd.read_parquet(Lb.TMAPS / "fipsc_2i.parquet", columns=["barcode", "F_new"]).rename(columns={"F_new": "F"})
    rep["F_source"] = "transport_maps results/fipsc_2i.parquet: F_new (recomputed expression maps)"
assert np.array_equal(fp.barcode.astype(str).to_numpy(), bc), "F_iPSC barcodes not aligned"
tab["F"] = fp.F.to_numpy(float)
rep["F_nan"] = int(np.isnan(tab.F).sum())

# ---------------------------------------------------------------- primary sets (comparator contact_sets = locked interface test)
z = np.load(Lb.CONTACT_SETS / f"wot_{cond}__MET__IPS.npz")
csv = pd.read_csv(Lb.CONTACT_SETS / f"wot_{cond}__MET__IPS_cells.csv")
assert np.array_equal(bc[csv.row.to_numpy()], csv.obs_name.astype(str).to_numpy())
gw_p, ct_p = np.asarray(z["gateway_idx"], np.int64), np.asarray(z["contact_idx"], np.int64)
tab["gw_primary"] = np.isin(np.arange(n), gw_p)
tab["ct_primary"] = np.isin(np.arange(n), ct_p) | tab["gw_primary"].to_numpy()

# ---------------------------------------------------------------- count-split sets (held-out WOT analysis)
# v2_<cond>_*: outputs of heldout/wot/run_v2_real.py (interface test on the training-fold latent)
c14 = pd.read_parquet(Lb.HELDOUT / "scratch" / f"cells_{cond}.parquet", columns=["barcode", "L"])
assert np.array_equal(c14.barcode.astype(str).to_numpy(), bc), "held-out cell order differs"
gw_c = np.load(Lb.HELDOUT / "out" / f"v2_{cond}_gateway_cells.npy").astype(np.int64)
ct_c = np.load(Lb.HELDOUT / "out" / f"v2_{cond}_contact_cells.npy").astype(np.int64)
tab["gw_countsplit"] = np.isin(np.arange(n), gw_c)
tab["ct_countsplit"] = np.isin(np.arange(n), ct_c) | tab["gw_countsplit"].to_numpy()
ls = pd.read_parquet(Lb.HELDOUT / "out" / f"train_{cond}" / "fold_libsizes.parquet")
tab["L_train"], tab["L_test"] = ls.L_train.to_numpy(float), ls.L_test.to_numpy(float)
rep["L_full_vs_heldout_maxabs"] = float(np.abs(c14.L.to_numpy(float) - tab.L.to_numpy()).max())
rep["L_train_plus_test_vs_full_maxabs"] = float(np.abs(tab.L_train + tab.L_test - tab.L).max())
rep["n_sets"] = {k: int(tab[k].sum()) for k in tab.columns if k.startswith(("gw_", "ct_"))}
Lb.log(TAG, f"sets {rep['n_sets']}")

# ---------------------------------------------------------------- Interface-test re-verification on X_bmi_joint; s_bmi
# rerun of the locked interface test on the BMI-scVI latent; must give the gateway cells of the primary set
labels = v2data.read_obs_column(str(Lb.EMB[cond]), "wot_fine")
names = v2data.read_obs_names(str(Lb.EMB[cond]))
assert np.array_equal(names.astype(str), bc)
Z = v2data.read_obsm(str(Lb.EMB[cond]), "X_bmi_joint").astype(np.float32)
P = score.Gate1Params.from_yaml(Lb.GATE1_YAML)
idx, dist = score.knn_graph(Z, k=P.k, n_jobs=Lb.N_THREADS)
res = score.gate1(labels, "MET", "IPS", P, Z=Z, idx=idx, dist=dist, seed=0, n_jobs=Lb.N_THREADS)
g_re = np.sort(np.asarray(res.gateway_cells, np.int64))
rep["gate1_rerun"] = {"passed": bool(res.passed), "n_gateway": int(g_re.size), "n_contact": int(res.n_contact),
                      "identical_to_contact_sets_npz": bool(np.array_equal(g_re, np.sort(gw_p))),
                      "J": float(res.coherence["J"]) if isinstance(res.coherence, dict) else None}
Lb.log(TAG, f"Interface-test rerun on X_bmi_joint: {rep['gate1_rerun']}")
tab["s_bmi"] = res.s.astype(float)
tab["s0_bmi"] = res.s0.astype(float)
del Z, idx, dist, res
gc.collect()

# ---------------------------------------------------------------- s on the training-fold latent (A3)
# s0 = min(#MET, #iPSC among the k neighbours) / k on the training-fold latent, checked against the stored s0;
# s = its PPR-smoothed version (ranking only)
Zt = np.load(Lb.HELDOUT / "out" / f"train_{cond}" / "latent.npy").astype(np.float32)
idx, dist = score.knn_graph(Zt, k=P.k, n_jobs=Lb.N_THREADS)
ca, cb = score.neighbor_label_counts(idx, labels, "MET", "IPS")
s0 = score.s0_score(ca, cb, P.k)
s0_stored = np.load(Lb.HELDOUT / "out" / f"v2_{cond}_s0_train.npy").astype(np.float64)
rep["s0_train_check_maxabs"] = float(np.abs(s0 - s0_stored).max())
rep["s0_train_check_frac_equal"] = float(np.mean(np.isclose(s0, s0_stored, atol=1e-6)))
Lb.log(TAG, f"s0 train check max|diff| {rep['s0_train_check_maxabs']:.3g}")
tab["s0_train"] = s0
tab["s_train"] = score.ppr_rank(s0, idx, dist)
del Zt, idx, dist
gc.collect()

# ---------------------------------------------------------------- historical score (A3 sensitivity c)
tab["bridge_hist"] = np.load(Lb.HIST_REF[cond] / "bridge_diffused.npy").astype(float)

# ---------------------------------------------------------------- gene sets
G = Lb.genes()
gmx = pd.read_csv(Lb.GMX, sep="\t", dtype=str)
plur = [g for g in gmx["Pluripotency"].dropna().astype(str).str.strip().tolist() if g]
plur_in = [g for g in plur if g in set(G)]
core = pd.read_csv(Lb.P.CONFIG / "wot_core_genes.csv")  # gene list of the shared epithelial core (gene, cell-cycle flag)
core_nc = sorted(core.loc[~core.cell_cycle_primary.astype(bool), "gene"].unique().tolist())
core_in = [g for g in core_nc if g in set(G)]
rep["pluripotency_n_listed"], rep["pluripotency_n_in_wot"] = len(plur), len(plur_in)
rep["pluripotency_missing"] = sorted(set(plur) - set(plur_in))
rep["core_noncc"], rep["core_n_in_wot"] = core_nc, len(core_in)
rep["pluripotency_core_overlap"] = sorted(set(plur_in) & set(core_in))


def score_sets(X, Lrow, tag):
    """Pluripotency and core gene-set scores (scanpy score_genes, 50 control genes, 25 expression bins) on
    log1p counts per 10,000 (Lrow = depth of each row of X). Returns {"pluri": scores, "core": scores}."""
    X = X.tocsr()
    X.data = np.log1p(X.data / np.repeat(Lrow / 1e4, np.diff(X.indptr)).astype(np.float32)).astype(np.float32)
    A = ad.AnnData(X=X, obs=pd.DataFrame(index=bc), var=pd.DataFrame(index=G))
    out = {}
    for name, gl in (("pluri", plur_in), ("core", core_in)):
        sc.tl.score_genes(A, gl, ctrl_size=50, n_bins=25, random_state=0, use_raw=False, score_name="sc")
        out[name] = A.obs["sc"].to_numpy(float).copy()
        Lb.log(TAG, f"{tag} {name} score done")
    del A
    return out


# test fold
Xt = Lb.test_fold(cond).all_rows()
Lt = np.asarray(Xt.sum(axis=1)).ravel().astype(float)
rep["L_test_rowsum_vs_parquet_maxabs"] = float(np.abs(Lt - tab.L_test.to_numpy()).max())
rep["n_cells_L_test_zero"] = int((Lt == 0).sum())
assert (Lt > 0).all()
o = score_sets(Xt, Lt, "test")
tab["pluri_test"], tab["core_test"] = o["pluri"], o["core"]
del Xt
gc.collect()

# full depth (not-held-out sensitivities)
Xf = Lb.full_depth(cond).all_rows()
Lf = np.asarray(Xf.sum(axis=1)).ravel().astype(float)
rep["L_full_rowsum_vs_cellcycle_maxabs"] = float(np.abs(Lf - tab.L.to_numpy()).max())
o = score_sets(Xf, Lf, "full")
tab["pluri_full"], tab["core_full"] = o["pluri"], o["core"]
del Xf
gc.collect()

Lb.OUT.mkdir(parents=True, exist_ok=True)
tab.to_parquet(Lb.OUT / f"cells_{cond}.parquet", index=False)
Lb.save_json(Lb.OUT / f"prep_{cond}.json", rep)
Lb.log(TAG, f"done; {rep}")
