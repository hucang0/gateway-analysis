#!/usr/bin/env python3
"""FiRE comparator (Methods, "Reference methods: rare-cell detector"; Supplementary Table S1, FiRE rows). Post hoc,
descriptive (not part of the decision criterion of the PBMC benchmark).

Arms: FiRE-expr (FiRE's own preprocessing on counts), FiRE-PCA (10 PCs refit), FiRE-scVI, FiRE-BMI (10D latents).
FiRE defaults: L=100, M=50, H=1017881, seed=5489.
FiRE itself is the installed package (fire-rarecell, github.com/princethewinner/FiRE commit 5e08283); its preprocessing
(utils/preprocess.py of commit 5e0828375373f7a5af6381a66c214d61da8a8bf6, GPL-3.0) is loaded unmodified from a
checkout of that commit: set FIRE_PREPROCESS to its utils/preprocess.py (default <data_dir>/raw/FiRE/utils/preprocess.py).
It is not redistributed here (GPL-3.0).
Inputs: thinned PBMC datasets (archive) and the latents of the PBMC neighbourhood analysis (P.out("pbmc_neighbourhoods")).
Outputs (P.out("pbmc_neighbourhoods")): fire_per_replicate.csv, fire_paired_differences.csv
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "6"
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401

import importlib.util, time
import numpy as np, pandas as pd
import FiRE
from scipy import stats
from sklearn.metrics import average_precision_score
from neighbourhoods import LAT, RARE, SEEDS, RET, TAGS, HERE, data_path, boot_ci, CFG

np.int = int      # FiRE's preprocess uses aliases removed in numpy 2 (in-memory only; file unmodified)
np.float = float
FIRE_PREPROCESS = Path(os.environ.get("FIRE_PREPROCESS", P.DATA / "raw/FiRE/utils/preprocess.py"))
spec = importlib.util.spec_from_file_location("FiRE_preprocess", FIRE_PREPROCESS)
pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)


def fire_eval(X, rare):
    m = FiRE.FiRE(L=100, M=50, H=1017881, seed=5489, verbose=0)
    X = np.ascontiguousarray(X, dtype=np.float32)
    m.fit(X)
    s = np.asarray(m.score(X), dtype=float)
    th = np.percentile(s, 75) + 1.5 * stats.iqr(s)
    call = s >= th
    tp = int((call & rare).sum())
    prec = tp / max(int(call.sum()), 1); rec = tp / int(rare.sum())
    return {"F_PRAUC": float(average_precision_score(rare, s)), "F_IQR_n_called": int(call.sum()),
            "F_IQR_precision": prec, "F_IQR_recall": rec,
            "F_IQR_F1": 0.0 if tp == 0 else 2 * prec * rec / (prec + rec), "prevalence": float(rare.mean())}


def main():
    import anndata as ad
    from scipy import sparse
    rows = []
    t0 = time.time()
    for tag in TAGS:
        a = ad.read_h5ad(data_path(tag))
        labels = a.obs[CFG["design"]["label_key"]].astype(str).values
        rare = labels == RARE
        counts = a.layers["counts"]
        counts = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
        Xe, _ = pp.ranger_preprocess(counts.astype(float), np.asarray(a.var_names), ngenes_keep=1000,
                                     optionToSave=False, verbose=False)
        r_expr = fire_eval(Xe, rare)
        p = np.load(LAT / f"{tag}_pca.npz")
        r_pca = fire_eval(p["pca10"], rare)
        for seed in SEEDS:
            z = np.load(LAT / f"{tag}_seed{seed}.npz", allow_pickle=True)
            assert np.array_equal(z["labels"], labels)
            for arm, r in [("fire_expr", r_expr), ("fire_pca10", r_pca),
                           ("fire_scvi", fire_eval(z["scvi"], rare)), ("fire_bmi", fire_eval(z["bmi"], rare))]:
                rows.append({"tag": tag, "retention": RET[tag], "seed": seed, "arm": arm, **r})
        print(tag, f"{time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "fire_per_replicate.csv", index=False)
    out = []
    for b in ["fire_scvi", "fire_pca10", "fire_expr"]:
        for tag in TAGS:
            for m in ["F_PRAUC", "F_IQR_F1"]:
                va = df[(df.tag == tag) & (df.arm == "fire_bmi")].sort_values("seed")[m].values
                vb = df[(df.tag == tag) & (df.arm == b)].sort_values("seed")[m].values
                d = va - vb; lo, hi = boot_ci(d, 20000)
                out.append({"comparison": f"fire_bmi-{b}", "tag": tag, "retention": RET[tag], "metric": m,
                            "mean_bmi": va.mean(), "mean_other": vb.mean(), "mean_diff": d.mean(), "boot_lo": lo,
                            "boot_hi": hi, "n_seeds_bmi_higher": int((d > 0).sum())})
    pd.DataFrame(out).to_csv(HERE / "fire_paired_differences.csv", index=False)
    print(df.groupby(["tag", "arm"])[["F_PRAUC", "F_IQR_n_called", "F_IQR_precision", "F_IQR_recall", "F_IQR_F1",
                                      "prevalence"]].mean().round(3).to_string())
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
