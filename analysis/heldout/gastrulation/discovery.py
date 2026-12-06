#!/usr/bin/env python
"""Gastrulation held-out design, step 4 (run order in gastlib.py): the discovery unit.

    python discovery.py

Locked interface test on Z_D for the four boundaries of gastlib.BOUNDARIES; for each passing boundary a glmGamPoi
program test (covariates S, G2M, sample; offset of config/offset_choice.yaml) of the gateway cells against up to
5,000 cells of each flank, on the discovery counts. Its bell and valley calls are the discovery genes
(``frozen_genes.csv``, made read-only after writing), which prep.py train_R removes from Z_R and confirmation.py tests.

Also: the same interface test on X_bmi_joint restricted to discovery cells (comparison only), the
glmGamPoi 'fit' (phi, gamma) for the score-statistic path, the discovery genes of the score path, and the
gene statistics used to match the replication null.

Outputs (work_dir/heldout/gastrulation/out/run_<offset>/): frozen_genes.csv and discovery/ (gate1_discovery*.csv,
knn_ZD.npz, sets_<boundary>.npz, de_/fit_/score_/genestats_<boundary>.csv.gz, frozen_genes_score_path.csv).
"""
from __future__ import annotations

import json
import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thread_caps import set_threads  # noqa: E402

set_threads(6)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

import gastlib as G  # noqa: E402
from _lib.core import de  # noqa: E402

OUT = None  # set in main(): <run folder>/discovery


def gene_stats(X: sparse.csr_matrix, cells: np.ndarray, cols: np.ndarray) -> pd.DataFrame:
    """Mean (depth-normalised to the median library size) and detection rate of genes ``cols`` over ``cells``."""
    Xs = X[cells][:, cols]
    L = np.asarray(X[cells].sum(axis=1)).ravel().astype(np.float64)
    Xn = sparse.diags(np.median(L) / L) @ Xs
    return pd.DataFrame({"mean": np.asarray(Xn.mean(axis=0)).ravel(), "detect": np.asarray((Xs > 0).mean(axis=0)).ravel()})


def main():
    """Interface test, program test and discovery genes of every boundary."""
    global OUT
    OUT = G.run14() / "discovery"
    OUT.mkdir(parents=True, exist_ok=True)
    G.log(f"offset = {G.offset_method()}; run folder {G.run14()}")
    m = G.meta()
    vn = G.var_names()
    rows = G.half_rows(m, "discovery")
    cov = G.load_covariates("discovery")
    assert np.array_equal(cov["row"].to_numpy(), rows)
    lab = cov["label"].to_numpy()
    ZD = np.load(G.MODELS / "Z_D" / "Z_train.npy")
    assert np.array_equal(np.load(G.MODELS / "Z_D" / "rows.npy"), rows)
    Zj = G.x_bmi_joint()[rows]
    X = G.read_counts(rows)
    covars = G.covars_frame(cov)
    G.log(f"discovery: {X.shape}")

    from _lib.core import score

    P = G.gate1_params()
    idxD, distD = score.knn_graph(ZD, k=P.k, n_jobs=6)
    idxJ, distJ = score.knn_graph(Zj, k=P.k, n_jobs=6)
    np.savez_compressed(OUT / "knn_ZD.npz", idx=idxD, dist=distD)
    summ, comps, sets = [], [], {}
    for key, a, b, k in G.BOUNDARIES:
        for rep, Z, idx, dist in (("Z_D", ZD, idxD, distD), ("X_bmi_joint", Zj, idxJ, distJ)):
            r, _, _ = G.run_gate1(Z, lab, a, b, idx=idx, dist=dist, seed=0)
            s = r.summary()
            s.update({"boundary": key, "representation": rep, "n_A_half": int((lab == a).sum()), "n_B_half": int((lab == b).sum()),
                      "contact_ratio": r.n_contact / max(1, min((lab == a).sum(), (lab == b).sum()))})
            summ.append(s)
            ct = r.components_table()
            ct["boundary"], ct["representation"] = key, rep
            comps.append(ct)
            sets[(key, rep)] = r
            G.log(f"{key} {rep}: passed={r.passed} J={r.coherence['J']:.3f} contact={r.n_contact} gateway={r.n_gateway} flagged={r.flagged}")
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "gate1_discovery.csv", index=False)
    pd.concat(comps).to_csv(OUT / "gate1_discovery_components.csv", index=False)
    # overlap of gateway sets between the two representations
    ov = []
    for key, a, b, k in G.BOUNDARIES:
        g1, g2 = set(sets[(key, "Z_D")].gateway_cells), set(sets[(key, "X_bmi_joint")].gateway_cells)
        ov.append({"boundary": key, "n_ZD": len(g1), "n_Xbmi": len(g2), "intersection": len(g1 & g2),
                   "jaccard": len(g1 & g2) / max(1, len(g1 | g2))})
    pd.DataFrame(ov).to_csv(OUT / "gate1_discovery_overlap_ZD_vs_Xbmi.csv", index=False)

    # groups and gene tests (Z_D, primary)
    jobs = []
    groups_all = {}
    for key, a, b, k in G.BOUNDARIES:
        r = sets[(key, "Z_D")]
        np.savez_compressed(OUT / f"sets_{key}.npz", gateway_local=r.gateway_cells, contact_local=r.contact_cells,
                            gateway_rows=rows[r.gateway_cells], contact_rows=rows[r.contact_cells], s0=r.s0)
        if not r.passed:
            continue
        grp = G.make_groups(len(rows), r.gateway_cells, r.contact_cells, lab, a, b)
        groups_all[key] = grp
        cells = np.flatnonzero(grp != "")
        for mode in ("de", "fit"):
            jobs.append((key, mode, cells, grp[cells]))

    def run(job):
        key, mode, cells, grp = job
        res = G.glm_jobs(X, vn, covars, cells, grp, modes=(mode,))[mode]
        return key, mode, res

    results = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for key, mode, res in ex.map(run, jobs):
            results[(key, mode)] = res
            G.log(f"{key} {mode}: {res.attrs}")
    frozen_rows, score_rows, stats_rows = [], [], []
    for key, a, b, k in G.BOUNDARIES:
        if key not in groups_all:
            continue
        grp = groups_all[key]
        cells = np.flatnonzero(grp != "")
        called = de.call_genes(results[(key, "de")])
        called.attrs.update(results[(key, "de")].attrs)
        called.to_csv(OUT / f"de_{key}.csv.gz", index=False)
        fit = results[(key, "fit")]
        fit.to_csv(OUT / f"fit_{key}.csv.gz", index=False)
        for d in ("bell", "valley"):
            for g in called.loc[called[d], "gene"]:
                rr = called.set_index("gene").loc[g]
                frozen_rows.append({"boundary": key, "gene": g, "direction": d, "lfc_A": rr.lfc_A, "lfc_B": rr.lfc_B,
                                    "q": rr[f"q_{d}"]})
        # score path (fixed phi/gamma from this fit) on the same groups
        gn, phi, gamma = de.fixed_parameters_from_fit(fit)
        col = pd.Series(np.arange(len(vn)), index=vn)
        cols = col.loc[gn].to_numpy()
        sc = de.score_test(X[cells][:, cols], gn, grp[cells], phi, G.job_offset(X, cells, grp[cells]), gamma=gamma,
                           covars=covars.iloc[cells].reset_index(drop=True))
        sc.to_csv(OUT / f"score_{key}.csv.gz", index=False)
        for d in ("bell", "valley"):
            for g in sc.loc[sc[d], "gene"]:
                score_rows.append({"boundary": key, "gene": g, "direction": d})
        st = gene_stats(X, cells, cols)
        st.insert(0, "gene", gn)
        st["frozen"] = st["gene"].isin(called.loc[called.bell | called.valley, "gene"])
        st.to_csv(OUT / f"genestats_{key}.csv.gz", index=False)
        G.log(f"{key}: glmGamPoi bell {int(called.bell.sum())} valley {int(called.valley.sum())} | score bell {int(sc.bell.sum())} valley {int(sc.valley.sum())}")
    fz = pd.DataFrame(frozen_rows)
    path = G.run14() / "frozen_genes.csv"
    if path.exists():
        os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)
    fz.to_csv(path, index=False)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    pd.DataFrame(score_rows).to_csv(OUT / "frozen_genes_score_path.csv", index=False)
    print(S[["boundary", "representation", "passed", "coh_J", "n_contact", "n_gateway", "flagged_third_state", "contact_ratio"]].to_string(index=False))
    print(fz.groupby(["boundary", "direction"]).size().to_string())


if __name__ == "__main__":
    main()
