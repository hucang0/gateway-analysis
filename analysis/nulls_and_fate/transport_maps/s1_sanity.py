"""Re-solve check: re-solve the day 9.0 -> 9.5 window and compare with the stored maps (Methods, "Data
provenance and transport maps": mean row total-variation distance 3.5e-5 for serum).

Shows that the WOT tutorial recipe (common.OT_PARAMS) on the expression input reproduces the stored
serum maps, so that the same recipe can be applied to 2i/LIF, and that the stored 2i/LIF maps were not
computed on expression.

(a) serum, probe construction (an AnnData holding only the stored map's obs (day 9.0) and var
    (day 9.5) cells, the construction with which the stored serum maps were first
    re-solved)                                               -> must reproduce (mean row TV <= 1e-3)
(b) serum, full-matrix construction (OTModel on all serum cells, compute_transport_map(9.0, 9.5));
    this is the code path used for the 2i run              -> must reproduce (mean row TV <= 1e-3)
(c) 2i, full-matrix construction, against the stored 2i map  -> expected NOT to reproduce
(d) 2i, BMI latent X_bmi_scvi (recipe of the original map script b_genwot.py, not shipped: float64 latent,
    no z-score/rescale, growth prior, eps 0.05, lambda1 1, lambda2 50, growth_iters 3; local_pca=30 is
    disabled by wot because the latent has 10 dims), against the stored 2i map -> provenance cross-check

TV = mean over rows of the total-variation distance between row-normalised maps (common.compare_maps).
Inputs: archive (wot_project expression input and growth prior, stored maps, the 2i training embedding).
Writes results/sanity_9.0_9.5.json. Stops with exit code 2 if (a) or (b) fails.
Run: python s1_sanity.py (from this folder; stage "sanity" of run.py).
"""
from __future__ import annotations

import sys
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import wot

from common import (FIGWOT1_EMB, OT_FIELDS, OT_PARAMS, RES, STORED_DIR, STORED_PREFIX, build_expression_adata,
                    compare_maps, load_growth, log, read_index, read_tmap_dense, row_normalise, versions, write_json)

T0, T1 = 9.0, 9.5   # one window present in the stored maps of both conditions
TV_PASS = 1e-3      # mean row TV below which a map counts as reproduced


def stored(cond):
    p = STORED_DIR[cond] / f"{STORED_PREFIX[cond]}_{T0}_{T1}.h5ad"
    X, o, v = read_tmap_dense(p)
    return p, X, o, v


def solve(adata, **extra):
    t = time.time()
    m = wot.ot.OTModel(adata, **OT_FIELDS, **{**OT_PARAMS, **extra})
    tm = m.compute_transport_map(T0, T1)
    return tm, time.time() - t


def cmp(tm, Xo, oo, vo):
    """Compare a solved map with the stored one (Xo, obs ids oo, var ids vo) after aligning cell order."""
    if not (np.array_equal(np.asarray(tm.obs_names).astype(str), oo) and np.array_equal(np.asarray(tm.var_names).astype(str), vo)):
        tm = tm[oo][:, vo]
    Xn = np.asarray(tm.X, dtype=np.float64)
    Rn, sn = row_normalise(Xn)
    Ro, so = row_normalise(Xo)
    out = compare_maps(Rn, Ro, sn, so, spearman=True)
    # growth columns are not compared here (the obs g0/g1 of the stored maps were found to be growth iterates 2
    # and 3); the row sums (s_new, s_old) are
    return out


def main():
    res = {"window": [T0, T1], "params": OT_PARAMS, "fields": OT_FIELDS, "versions": versions(), "tv_pass": TV_PASS}

    # (a) serum probe construction
    p, Xo, oo, vo = stored("serum")
    ids = np.concatenate([oo, vo])
    days = np.concatenate([np.full(len(oo), T0), np.full(len(vo), T1)])
    a = build_expression_adata("serum", ids, days)
    log("(a) serum probe construction", a.shape)
    tm, secs = solve(a)
    res["a_serum_probe_construction"] = {**cmp(tm, Xo, oo, vo), "seconds": secs, "stored": str(p), "shape": list(tm.shape)}
    log(res["a_serum_probe_construction"])

    # (b) serum full-matrix construction
    full = build_expression_adata("serum")
    log("(b) serum full matrix", full.shape)
    tm, secs = solve(full)
    res["b_serum_full_matrix"] = {**cmp(tm, Xo, oo, vo), "seconds": secs, "shape": list(tm.shape),
                                  "obs_order_equal_stored": bool(np.array_equal(np.asarray(tm.obs_names).astype(str), oo)),
                                  "var_order_equal_stored": bool(np.array_equal(np.asarray(tm.var_names).astype(str), vo))}
    log(res["b_serum_full_matrix"])
    del full

    ok = (res["a_serum_probe_construction"]["mean_total_variation_rows"] <= TV_PASS and
          res["b_serum_full_matrix"]["mean_total_variation_rows"] <= TV_PASS)
    res["serum_reproduced"] = bool(ok)
    write_json(RES / "sanity_9.0_9.5.json", res)
    if not ok:
        log("SERUM NOT REPRODUCED - stopping")
        sys.exit(2)

    # (c) 2i expression recipe vs stored (latent) 2i map
    p, Xo, oo, vo = stored("2i")
    full = build_expression_adata("2i")
    log("(c) 2i full matrix", full.shape)
    tm, secs = solve(full)
    res["c_2i_expression_vs_stored"] = {**cmp(tm, Xo, oo, vo), "seconds": secs, "stored": str(p), "shape": list(tm.shape)}
    log(res["c_2i_expression_vs_stored"])
    del full
    write_json(RES / "sanity_9.0_9.5.json", res)

    # (d) 2i latent X_bmi_scvi (provenance cross-check), if the embedding is present
    try:
        with h5py.File(FIGWOT1_EMB, "r") as h:
            Z = np.asarray(h["obsm/X_bmi_scvi"][:], dtype=np.float64)
            eids = read_index(h, "obs")
            eday = np.asarray(ad.io.read_elem(h["obs/day"])).astype(float)
        sel = np.isin(eday, [T0, T1])
        obs = pd.DataFrame(index=pd.Index(eids[sel]))
        obs["day"] = eday[sel]
        obs["cell_growth_rate"] = load_growth().reindex(obs.index).to_numpy(float)
        za = ad.AnnData(X=Z[sel], obs=obs, var=pd.DataFrame(index=[f"bmi_scvi_{i}" for i in range(Z.shape[1])]))
        log("(d) 2i X_bmi_scvi latent", za.shape)
        t = time.time()
        m = wot.ot.OTModel(za, day_field="day", epsilon=0.05, lambda1=1.0, lambda2=50.0, growth_iters=3)
        tm = m.compute_transport_map(T0, T1)
        res["d_2i_latent_vs_stored"] = {**cmp(tm, Xo, oo, vo), "seconds": time.time() - t, "embedding": str(FIGWOT1_EMB),
                                        "latent_dim": int(Z.shape[1]),
                                        "note": "b_genwot.py recipe; growth prior attached as obs cell_growth_rate (OTModel default field)"}
        log(res["d_2i_latent_vs_stored"])
    except Exception as e:  # noqa: BLE001
        res["d_2i_latent_vs_stored"] = {"error": repr(e)}
    write_json(RES / "sanity_9.0_9.5.json", res)
    log("wrote", RES / "sanity_9.0_9.5.json")


if __name__ == "__main__":
    main()
