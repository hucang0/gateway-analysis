#!/usr/bin/env python
"""Gastrulation replication with scVI-selected cells (seed 42; Supplementary Note 3; Extended Data Fig. 10 k), mirroring
prep.train_R and confirmation.py of the gastrulation held-out analysis (heldout/gastrulation/).

Steps: discovery genes = bell and valley calls of gate2_test.py with scVI-selected discovery cells (4 boundaries);
scVI Z_R trained on the discovery cells with the union of these genes removed from the HVG candidates
(gene-excluded replication set); replication-unit cells projected with the encoder; locked interface test among the
replication cells; program test (glmGamPoi) on the replication counts; each discovery gene tested in its own
direction, BH over the K discovery genes of the boundary, replicated at q < 0.1; replication rate with Wilson CI and
an expression-matched null (1,000 random gene sets, seed 1).

The words "confirm"/"confirmation" in the file name, the 'confirmation' half of gastlib and the output names, and
"frozen" in output names, keep the identifiers of the held-out analysis: they mean the replication unit and the
discovery genes.

  python gastr_confirm.py train     # Z_R (GPU)
  python gastr_confirm.py test      # interface test + gene tests + replication (offset tmm_groups)

Outputs (work_dir/scvi_vs_bmiscvi/): gate2/test/gastrulation_conf/ (frozen_genes_scvi_seed42.csv, sets_<key>.npz,
de_<key>.csv.gz, confirmed_<key>.csv, matched_null_<key>.npy, gate1_confirmation.csv, replication_scvi_seed42.csv)
and latents/split/gastrulation_ZR/ (model, HVGs, latents). replication_scvi_seed42.csv is the scVI half of
gate2/gastrulation_replication_bmi_vs_scvi.csv (see analysis/README.md, "Not included").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as PATHS  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

E.set_threads(1)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GAS = PATHS.out("heldout/gastrulation")
sys.path.insert(0, str(PATHS.ANALYSIS / "heldout/gastrulation"))
import gastlib as G  # noqa: E402

SEED = 42
DISC = E.STEP / "gate2/test/gastrulation_disc"
OUT = E.STEP / "gate2/test/gastrulation_conf"
OUT.mkdir(parents=True, exist_ok=True)
ZR = E.STEP / "latents/split/gastrulation_ZR"
ZR.mkdir(parents=True, exist_ok=True)


def ptag(a, b):
    return f"{a}|{b}".replace("|", "__").replace(" ", "_")


def frozen_scvi():
    """Discovery genes with scVI-selected cells (seed 42): one row per boundary, gene and direction (bell/valley)."""
    rows = []
    for key, a, b, k in G.BOUNDARIES:
        p = DISC / f"scVI_seed{SEED}__{ptag(a, b)}__called.csv.gz"
        if not p.exists():
            continue
        c = pd.read_csv(p)
        for d in ("bell", "valley"):
            for _, r in c[c[d]].iterrows():
                rows.append({"boundary": key, "gene": r.gene, "direction": d, "lfc_A": r.lfc_A, "lfc_B": r.lfc_B, "q": r[f"q_{d}"]})
    return pd.DataFrame(rows, columns=["boundary", "gene", "direction", "lfc_A", "lfc_B", "q"])


def train():
    """Train Z_R (scVI, discovery cells, discovery genes excluded from the HVGs) and project the replication cells."""
    m = G.meta()
    vn = G.var_names()
    fz = frozen_scvi()
    fz.to_csv(OUT / "frozen_genes_scvi_seed42.csv", index=False)
    frozen = set(fz["gene"])
    rows = G.half_rows(m, "discovery")
    cov = G.load_covariates("discovery")
    assert np.array_equal(cov["row"].to_numpy(), rows)
    X = G.read_counts(rows)
    hvg = G.select_hvgs(X, vn, cov["sample"].to_numpy(), exclude=frozen, n_top=G.HIST_TRAIN["n_hvg"])
    assert not (set(vn[hvg]) & frozen)
    prof = E.profile("gastrulation")
    fit = E.train_scvi(X[:, hvg].tocsr(), vn[hvg], cov["sample"].astype(str).to_numpy(), prof, SEED, save_model=ZR / "model")
    pd.Series(vn[hvg]).to_csv(ZR / "hvg_genes.csv", index=False, header=["gene"])
    from _lib.core import embed

    enc = embed.BmiCheckpointEncoder(str(ZR / "model" / "model.pt"))
    Zchk = enc.transform(X, vn)
    info = {"n_frozen_union": len(frozen), "n_hvg": int(len(hvg)), "epochs": fit["epochs"], "fit_s": fit["fit_s"], "R": fit["R"],
            "encoder_vs_train_max_abs_diff": float(np.abs(Zchk - fit["Z"]).max()),
            "hvg_overlap_with_ZD_scvi_input": len(set(pd.read_csv(GAS / "models/Z_D/hvg_genes.csv")["gene"]) & set(vn[hvg]))}
    del X
    rows_c = G.half_rows(m, "confirmation")
    Xc = G.read_counts(rows_c)
    Zc = enc.transform(Xc, vn)
    assert enc.missing_ == 0
    np.save(ZR / "Z_conf.npy", Zc)
    np.save(ZR / "rows_conf.npy", rows_c)
    np.save(ZR / "Z_disc.npy", fit["Z"])
    (ZR / "train_info.json").write_text(json.dumps(info, indent=2))
    E.log(f"Z_R trained: {info}")


def matched_null(stats, frozen, conf_table, seed=1, n_sets=1000):
    """Verbatim logic of confirmation.matched_null (gastrulation held-out analysis)."""
    from _lib.core import de

    st = stats.reset_index(drop=True).copy()
    st["mbin"] = pd.qcut(st["mean"].rank(method="first"), 10, labels=False)
    st["dbin"] = pd.qcut(st["detect"].rank(method="first"), 10, labels=False)
    gi = {g: i for i, g in enumerate(st["gene"])}
    fz_set = set(frozen["gene"])
    pool = st[~st["gene"].isin(fz_set)]
    bins = {k: v["gene"].to_numpy() for k, v in pool.groupby(["mbin", "dbin"])}
    cand = []
    for g in frozen["gene"]:
        r = st.iloc[gi[g]]
        c = bins.get((r.mbin, r.dbin))
        if c is None or c.size == 0:
            c = pool.loc[pool.mbin == r.mbin, "gene"].to_numpy()
        cand.append(c)
    t = conf_table.set_index("gene")
    pb = t["p_bell"].to_dict()
    pv = t["p_valley"].to_dict()
    dirs = frozen["direction"].to_numpy()
    is_bell = dirs == "bell"
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sets):
        genes = [rng.choice(c) for c in cand]
        p = np.array([(pb if d == "bell" else pv).get(g, 1.0) for g, d in zip(genes, dirs)])
        q = de.bh(p)
        conf = q < 0.1
        out.append((conf[is_bell].sum() / max(1, is_bell.sum()), conf[~is_bell].sum() / max(1, (~is_bell).sum()), conf.mean()))
    return np.array(out)


def test():
    """Interface test in the replication unit, program test, replication of the discovery genes and matched null."""
    from _lib.core import de, score

    method = "tmm_groups"  # offset_choice.yaml
    vn = G.var_names()
    rows = np.load(ZR / "rows_conf.npy")
    cov = G.load_covariates("confirmation")
    assert np.array_equal(cov["row"].to_numpy(), rows)
    lab = cov["label"].to_numpy()
    Zc = np.load(ZR / "Z_conf.npy")
    X = G.read_counts(rows)
    covars = G.covars_frame(cov)
    fz_all = pd.read_csv(OUT / "frozen_genes_scvi_seed42.csv")
    P = G.gate1_params()
    idx, dist = E.gpu_knn(Zc, k=P.k)
    rep_rows, g1 = [], []
    for key, a, b, k in G.BOUNDARIES:
        r = score.gate1(lab, a, b, P, Z=Zc, idx=idx, dist=dist, seed=0)
        g1.append({"boundary": key, **{kk: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for kk, v in r.summary().items()}})
        np.savez_compressed(OUT / f"sets_{key}.npz", gateway_local=r.gateway_cells, contact_local=r.contact_cells)
        E.log(f"conf {key}: passed={r.passed} J={r.coherence['J']:.3f} contact={r.n_contact} gateway={r.n_gateway} flagged={r.flagged}")
        fz = fz_all[fz_all.boundary == key][["gene", "direction"]].reset_index(drop=True)
        K, Kb = len(fz), int((fz.direction == "bell").sum())
        base = {"boundary": key, "K": K, "K_bell": Kb, "K_valley": K - Kb, "conf_gate1_passed": bool(r.passed),
                "n_contact_conf": int(r.n_contact), "n_gateway_conf": int(r.n_gateway), "offset": method}
        if not r.passed or K == 0:
            rep_rows.append({**base, "note": "confirmation Gate 1 failed" if not r.passed else "K = 0"})
            continue
        grp = G.make_groups(len(rows), r.gateway_cells, r.contact_cells, lab, a, b)
        cells = np.flatnonzero(grp != "")
        called = de.gene_test(X[cells], vn, grp[cells], covars.iloc[cells].reset_index(drop=True), de.DEConfig(), offset="tmm_groups")
        called.to_csv(OUT / f"de_{key}.csv.gz", index=False)
        conf = G.confirm_frozen(called, fz)
        conf.to_csv(OUT / f"confirmed_{key}.csv", index=False)
        cb = int(conf.loc[conf.direction == "bell", "confirmed"].sum())
        cv = int(conf.loc[conf.direction == "valley", "confirmed"].sum())
        stats = pd.read_csv(DISC / f"scVI_seed{SEED}__{ptag(a, b)}__genestats.csv.gz")
        nul = matched_null(stats, fz, called)
        np.save(OUT / f"matched_null_{key}.npy", nul)
        rate_b = cb / Kb if Kb else np.nan
        q99_b = float(np.quantile(nul[:, 0], 0.99)) if Kb else np.nan
        lo, hi = G.wilson(cb, Kb)
        lo2, hi2 = G.wilson(cb + cv, K)
        rep_rows.append({**base, "confirmed_bell": cb, "confirmed_valley": cv, "rate_bell": rate_b, "rate_bell_lo": lo, "rate_bell_hi": hi,
                         "rate_all": (cb + cv) / K, "rate_all_lo": lo2, "rate_all_hi": hi2,
                         "null_bell_mean": float(nul[:, 0].mean()) if Kb else np.nan, "null_bell_q99": q99_b,
                         "null_bell_p": float((1 + (nul[:, 0] >= rate_b).sum()) / (1 + len(nul))) if Kb else np.nan,
                         "null_all_q99": float(np.quantile(nul[:, 2], 0.99)),
                         # the pass_P rule of confirmation.py: bell replication rate >= 0.3 and above the null q99
                         "pass_P_descriptive": bool(Kb and rate_b >= 0.3 and rate_b > q99_b),
                         "frozen_tested_in_conf": int(conf.tested_conf.sum())})
        E.log(f"{key}: K={K} (bell {Kb}) confirmed bell {cb} valley {cv}; rate_bell {rate_b:.3f} null q99 {q99_b:.3f}")
    pd.DataFrame(g1).to_csv(OUT / "gate1_confirmation.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(OUT / "replication_scvi_seed42.csv", index=False)
    print(pd.DataFrame(rep_rows).to_string())


if __name__ == "__main__":
    {"train": train, "test": test}[sys.argv[1]]()
