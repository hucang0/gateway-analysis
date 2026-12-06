#!/usr/bin/env python
"""WOT held-out analyses, step 3, split (i): the observed MET|iPSC boundary of one condition (run order in wotlib.py).

    python run_v2_real.py serum|2i [--gate1-only] [--resume]

Interface test on the training-part latent (count-split set); glmGamPoi program test and coefficient fit on the
test-part counts of the gateway cells and of up to 5,000 cells per flank (offset from config/offset_choice.yaml,
covariates S, G2M and sequencing library); T_obs by the score statistic with phi and covariate effects fixed from that
fit, the path used for the specificity nulls (nulls_and_fate/wot_nulls). ``--resume`` recomputes only the score path
from stored glmGamPoi outputs.

Outputs (work_dir/heldout/wot/out/, prefix v2_ = two-stage workflow, see v2core.py): v2_<cond>_gate1.json,
v2_<cond>_gate1_components.csv, v2_<cond>_gateway_cells.npy, v2_<cond>_contact_cells.npy, v2_<cond>_s0_train.npy,
v2_<cond>_genes_glmgampoi_<offset>.csv.gz (bell and valley calls; the serum table holds the discovery genes of
split (ii)), v2_<cond>_fit_<offset>.csv.gz (+ .levels.json), v2_<cond>_genes_score_<offset>.csv.gz,
v2_<cond>_real_<offset>.json (summary).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wotlib as W  # noqa: E402
import v2core as V  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

cond = sys.argv[1]
TAG = f"v2real-{cond}"
OUT = W.STEP4 / "out"
OT = V.OFFTAG
C = V.Cond(cond)
res = C.gate1(C.labels, W.A, W.B, seed=0)
summ = {"cond": cond, **res.summary()}
comps = res.components_table()
comps.to_csv(OUT / f"v2_{cond}_gate1_components.csv", index=False)
W.log(TAG, f"Interface test: {summ}")
gw_all = np.asarray(res.gateway_cells, dtype=np.int64)
np.save(OUT / f"v2_{cond}_gateway_cells.npy", gw_all)
np.save(OUT / f"v2_{cond}_contact_cells.npy", np.asarray(res.contact_cells, dtype=np.int64))
np.save(OUT / f"v2_{cond}_s0_train.npy", res.s0.astype(np.float32))
if not res.passed:
    V.save_json(OUT / f"v2_{cond}_gate1.json", summ)
    W.log(TAG, "The interface test failed on the training fold: no contact set; stop")
    sys.exit(0)
groups = V.groups_for(C.n, gw_all, C.labels, W.A, W.B)
gw, fa, fb = V.fitted_rows(groups)
hist = np.flatnonzero(np.load(W.HIST_REF[cond] / "is_gateway.npy"))  # gateway cells of the original top-percentile procedure
v1 = pd.read_csv(P.out("gate1_calibration") / "boundaries27.csv")  # read but not used below
summ.update({"n_A_flank": int(fa.size), "n_B_flank": int(fb.size),
             "median_L_train_gateway": float(np.median(C.L_train[gw])), "median_L_test_gateway": float(np.median(C.L_test[gw])),
             "median_L_full_gateway": float(np.median(C.tab.L.to_numpy()[gw])),
             "overlap_with_historical_B0h": int(np.isin(gw, hist).sum()), "n_historical": int(hist.size),
             "gateway_label_composition": pd.Series(C.labels[gw]).replace("", "(unlabelled)").value_counts().to_dict(),
             "gateway_days": pd.Series(C.tab.day.to_numpy()[gw]).value_counts().sort_index().to_dict()})
V.save_json(OUT / f"v2_{cond}_gate1.json", summ)
if "--gate1-only" in sys.argv:
    W.log(TAG, "Interface test only (program test on hold until offset_choice.yaml)")
    sys.exit(0)
summ["offset"] = V.OFFSET["method"]; summ["offset_source"] = V.OFFSET["source"]
if "--resume" in sys.argv and (OUT / f"v2_{cond}_genes_score_{OT}.csv.gz").exists():
    from _lib.core import de as _de
    called = pd.read_csv(OUT / f"v2_{cond}_genes_glmgampoi_{OT}.csv.gz")
    called.attrs.update({"T": _de.boundary_T(called), "covariates_used": "S;G2M;batch (from run log)", "seconds": None})
    fit = pd.read_csv(OUT / f"v2_{cond}_fit_{OT}.csv.gz")
    V.save_fit(OUT / f"v2_{cond}_fit_{OT}.csv.gz", fit, C, np.concatenate([gw, fa, fb]))
    ST = V.load_scoreT(C, OUT / f"v2_{cond}_fit_{OT}.csv.gz")
    sc = ST.table(gw, fa, fb)
    sc.to_csv(OUT / f"v2_{cond}_genes_score_{OT}.csv.gz", index=False)
else:
    called, fit, rows, grp = V.glm_gene_test(C, gw, fa, fb)
    called.to_csv(OUT / f"v2_{cond}_genes_glmgampoi_{OT}.csv.gz", index=False)
    V.save_fit(OUT / f"v2_{cond}_fit_{OT}.csv.gz", fit, C, rows)
    ST = V.load_scoreT(C, OUT / f"v2_{cond}_fit_{OT}.csv.gz")
    sc = ST.table(gw, fa, fb)
    sc.to_csv(OUT / f"v2_{cond}_genes_score_{OT}.csv.gz", index=False)
m = called.merge(sc[["gene", "lfc_A", "p_A", "lfc_B", "p_B", "bell", "valley"]], on="gene", suffixes=("", "_score"))
summ.update({"K_tested_glm": int(len(called)), "n_bell_glm": int(called.bell.sum()), "n_valley_glm": int(called.valley.sum()),
             "T_glm": int(called.attrs["T"]), "covariates_used": called.attrs.get("covariates_used"),
             "glm_seconds": called.attrs.get("seconds"),
             "K_tested_score": int(len(sc)), "n_bell_score": int(sc.bell.sum()), "n_valley_score": int(sc.valley.sum()),
             "T_obs_score": int(sc.attrs["T"]),
             "score_vs_glm_spearman_log10pA": float(pd.Series(-np.log10(m.p_A.clip(1e-300))).corr(pd.Series(-np.log10(m.p_A_score.clip(1e-300))), method="spearman")),
             "score_vs_glm_call_jaccard": float(((m.bell & m.bell_score) | (m.valley & m.valley_score)).sum() /
                                                max(1, ((m.bell | m.bell_score) | (m.valley | m.valley_score)).sum())),
             "gamma_columns": list(ST.gamma.columns)[:5] + [f"... ({ST.gamma.shape[1]} total)"],
             "batch_reference_level": ST.batch_ref_levels, "max_abs_batch_effect_after_recentring": ST.max_abs_batch_after})
V.save_json(OUT / f"v2_{cond}_real_{OT}.json", summ)
W.log(TAG, f"T_glm {summ['T_glm']} (bell {summ['n_bell_glm']}, valley {summ['n_valley_glm']}); T_score {summ['T_obs_score']}; "
           f"agreement Jaccard {summ['score_vs_glm_call_jaccard']:.2f}")
