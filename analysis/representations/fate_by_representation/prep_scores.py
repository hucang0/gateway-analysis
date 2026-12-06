#!/usr/bin/env python
"""Ranking score s per arm; check that the stored interface-test sets of the scVI/BMI-scVI comparison are reproduced on the
same kNN.

For each arm (BMI-scVI X_bmi_joint, scVI seeds 0-2) and the MET|IPS boundary: s0 = min(n_MET, n_IPS)/k on the latent
kNN graph and its smoothed ranking s (score.ppr_rank, Supplementary Note 5), used for the size-matched top-N sets of
analyze.py; and the locked interface test, whose gateway and contact sets must equal those of
scvi_vs_bmiscvi/gate1_loc.py. BMI-scVI uses the sklearn kNN as in the same-day analysis; for scVI the GPU kNN is
tried first and replaced by the sklearn kNN if the stored sets are not reproduced.

    python prep_scores.py serum|2i     -> out/scores_<cond>.npz, out/set_checks_<cond>.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as PATHS  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import gc  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data as v2data  # noqa: E402
from _lib.core import score  # noqa: E402

sys.path.insert(0, str(C.CODE_SV))
import scvilib as E  # noqa: E402  (exact GPU kNN)

cond = sys.argv[1]
TAG = f"scores-{cond}"
P = score.Gate1Params.from_yaml(str(C.LOCK))
emb = str(C.embedding(cond))
labels = v2data.read_obs_column(emb, "wot_fine").astype(str)
names = v2data.read_obs_names(emb).astype(str)
tab = C.Lb.cells(cond)
assert np.array_equal(tab.barcode.astype(str).to_numpy(), names), "same-day table not aligned to embedding"
assert np.array_equal(tab.wot_fine.astype(str).to_numpy(), np.where(labels == "nan", "", labels)) or \
    np.array_equal(tab.wot_fine.astype(str).to_numpy(), labels), "labels differ from the same-day table"
n = names.size
out, checks = {}, {"cond": cond, "arms": {}}


def run(arm: str, knn: str):
    """s0, s and the set check for one arm with the given kNN ('sklearn' or 'gpu')."""
    t0 = time.time()
    if arm == "bmi":
        Z = v2data.read_obsm(emb, "X_bmi_joint").astype(np.float32)
        src = "obsm X_bmi_joint (frozen)"  # trained latent of the original BMI-scVI model
    else:
        Z, meta, h = E.load_latent(C.latent_path(cond, arm))
        Z = Z.astype(np.float32)
        src = str(C.latent_path(cond, arm).relative_to(PATHS.WORK))
    if knn == "sklearn":
        idx, dist = score.knn_graph(Z, k=P.k, n_jobs=C.N_THREADS)
    else:
        idx, dist = E.gpu_knn(Z, k=P.k)
    res = score.Gate1Precomputed(idx, labels, "MET", "IPS", Z=Z, n_perm=P.n_perm, seed=0).evaluate(P)
    pre_ca, pre_cb = score.neighbor_label_counts(idx, labels, "MET", "IPS")
    s0 = score.s0_score(pre_ca, pre_cb, P.k)
    s = score.ppr_rank(s0, idx, dist)
    g_st, c_st = C.stored_sets(cond, arm)
    g_new, c_new = np.sort(np.asarray(res.gateway_cells, np.int64)), np.sort(np.asarray(res.contact_cells, np.int64))
    ck = {"source": src, "knn": knn, "passed": bool(res.passed), "n_gateway": int(g_new.size), "n_contact": int(c_new.size),
          "gateway_equal_stored": bool(np.array_equal(g_new, g_st)), "contact_equal_stored": bool(np.array_equal(c_new, c_st)),
          "n_gateway_stored": int(g_st.size), "seconds": round(time.time() - t0, 1)}
    del Z, idx, dist, res
    gc.collect()
    return s0, s, ck


for arm in C.ARMS:
    knn = "sklearn" if arm == "bmi" else "gpu"
    s0, s, ck = run(arm, knn)
    if not (ck["gateway_equal_stored"] and ck["contact_equal_stored"]) and knn == "gpu":
        C.log(TAG, f"{arm}: GPU kNN did not reproduce stored sets ({ck}); redoing with score.knn_graph")
        s0, s, ck = run(arm, "sklearn")
    checks["arms"][arm] = ck
    out[f"s0__{arm}"], out[f"s__{arm}"] = s0, s
    C.log(TAG, f"{arm}: {ck}")

# BMI s must equal s_bmi of the same-day analysis (same call)
d = np.abs(out["s__bmi"] - tab.s_bmi.to_numpy(float))
checks["bmi_s_vs_sameday_s_bmi_maxabs"] = float(d.max())
checks["bmi_s0_vs_sameday_s0_bmi_maxabs"] = float(np.abs(out["s0__bmi"] - tab.s0_bmi.to_numpy(float)).max())
# BMI stored set equals the comparator contact_sets (= same-day primary)
z = np.load(C.CMP / f"wot_{cond}__MET__IPS.npz")
g_st, c_st = C.stored_sets(cond, "bmi")
checks["bmi_gateway_equals_comparator_contact_sets"] = bool(np.array_equal(g_st, np.sort(z["gateway_idx"].astype(np.int64))))
checks["bmi_contact_equals_comparator_contact_sets"] = bool(np.array_equal(c_st, np.sort(z["contact_idx"].astype(np.int64))))
checks["bmi_gateway_equals_sameday_gw_primary"] = bool(np.array_equal(g_st, np.flatnonzero(tab.gw_primary.to_numpy())))
np.savez_compressed(C.OUT / f"scores_{cond}.npz", **out)
C.save_json(C.OUT / f"set_checks_{cond}.json", checks)
C.log(TAG, f"done: {checks}")
