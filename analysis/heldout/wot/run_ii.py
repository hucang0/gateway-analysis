#!/usr/bin/env python
"""WOT held-out analyses, step 4, split (ii): serum discovery genes replicated in 2i at full depth, plus the coherence
test (run order in wotlib.py; Methods, "Count splitting and held-out designs"; Fig. 4, result table R2).

    python run_ii.py [--stages retrain sens gate1 test coherence]

The discovery genes are the serum split-(i) glmGamPoi bell and valley calls made with the offset of
config/offset_choice.yaml (run_v2_real.py serum). They are removed from the HVG input and the BMI-graph input of the
representation that selects the 2i cells (gene-excluded replication set), so that the counts of the tested genes do
not take part in selection. Stages:
  retrain    serum model without the discovery genes; 2i cells projected through its encoder (route "projection")
  sens       2i model without the discovery genes (route "retrain_2i", sensitivity)
  gate1      locked interface test on both 2i latents; the primary route is "projection" if it passes
  test       program test on full-depth 2i UMIs of the 2i-only cells (cells shared with serum are excluded); a
             discovery gene replicates if its one-sided intersection-union p in the discovery direction has BH q < 0.1
             over the K discovery genes (untested genes count as p = 1); replication rate with Wilson interval and an
             expression-matched null of 1,000 gene sets; pass if the bell rate is >= 0.3 and above the null's 99th
             percentile (``pass_P``)
  coherence  co-expression of the discovery genes within the 2i gateway cells against matched null gene sets

Outputs (work_dir/heldout/wot/out/ii_<offset>/): frozen_serum_list.csv (the discovery genes), latents, gateway sets,
gate1_2i.json, genes_2i_fulldepth_<route>.csv.gz, replication.json, coherence.json and the null draws.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wotlib as W  # noqa: E402
import v2core as V  # noqa: E402
import retrain as R  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import coherence, de, embed, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stages", nargs="*", default=["retrain", "sens", "gate1", "test", "coherence"])
args = ap.parse_args()
OT = V.OFFTAG
TAG = f"ii-{OT}"
O = W.STEP4 / "out"
D = O / f"ii_{OT}"
D.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- discovery genes (serum split (i))
gs = pd.read_csv(O / f"v2_serum_genes_glmgampoi_{OT}.csv.gz")
bell = gs.loc[gs.bell, "gene"].tolist()
valley = gs.loc[gs.valley, "gene"].tolist()
frozen = pd.DataFrame({"gene": bell + valley, "direction": ["bell"] * len(bell) + ["valley"] * len(valley)})
frozen.to_csv(D / "frozen_serum_list.csv", index=False)
remove = set(frozen["gene"])
W.log(TAG, f"frozen serum list: {len(bell)} bell, {len(valley)} valley")

tab2 = W.cells("2i")
lab2 = tab2["wot_fine"].to_numpy().astype(str)
shared = (tab2["condition"].to_numpy() == "both")  # cells present in both the serum and the 2i time courses


def project_2i(model_dir: Path):
    """Encode the 2i cells (traj_hvg_2i counts) with the serum model trained without the discovery genes."""
    X2h, g2h, c2 = R.read_counts_layer(W.HVG_H5["2i"])
    assert np.array_equal(c2, tab2["barcode"].to_numpy())
    enc = embed.BmiCheckpointEncoder(str(model_dir / "model.pt"))
    assert not (set(enc.var_names) & remove), "information-flow guard: encoder sees a frozen gene"
    return enc.transform(X2h, g2h).astype(np.float32), enc


if "retrain" in args.stages:
    md = W.SCR / f"model_ii_serum_{OT}"
    Zs, hk = R.train_without("serum", remove, D / "serum_wo_frozen", md, "serum_wo_frozen", TAG)
    Z2, enc = project_2i(md)
    np.save(D / "latent_2i_projected.npy", Z2)
    Xs, gsh, _ = R.read_counts_layer(W.HVG_H5["serum"])
    rows = np.arange(0, Zs.shape[0], 997)
    chk = float(np.abs(enc.transform(Xs[rows], gsh) - Zs[rows]).max())
    W.log(TAG, f"projection: 2i cells encoded; encoder re-encodes serum training cells to max abs diff {chk:.2e}")
    V.save_json(D / "projection_check.json", {"serum_reencode_max_abs_diff": chk, "missing_genes_in_2i": int(enc.missing_)})

if "sens" in args.stages:
    Z2r, _ = R.train_without("2i", remove, D / "2i_wo_frozen", W.SCR / f"model_ii_2i_{OT}", "2i_wo_frozen", TAG)
    np.save(D / "latent_2i_retrained.npy", Z2r)

P = score.Gate1Params.from_yaml(W.GATE1_YAML)
ROUTES = {"projection": D / "latent_2i_projected.npy", "retrain_2i": D / "latent_2i_retrained.npy"}
if "gate1" in args.stages:
    out = {}
    hist = np.flatnonzero(np.load(W.HIST_REF["2i"] / "is_gateway.npy"))
    for route, f in ROUTES.items():
        if not f.exists():
            continue
        Z = np.load(f)
        res = score.gate1(lab2, W.A, W.B, P, Z=Z, seed=0, n_jobs=3)
        gw = np.asarray(res.gateway_cells, dtype=np.int64)
        np.save(D / f"gateway_{route}.npy", gw)
        out[route] = {**res.summary(), "n_gateway_2i_exclusive": int((~shared[gw]).sum()) if gw.size else 0,
                      # overlap with the 85 2i gateway cells of the original top-percentile procedure
                      "overlap_with_historical_85": int(np.isin(gw, hist).sum())}
        res.components_table().to_csv(D / f"gate1_components_{route}.csv", index=False)
        W.log(TAG, f"Interface test ({route}): passed={res.passed} n_contact={res.n_contact} n_gateway={res.n_gateway} J={out[route]['coh_J']:.3f}")
    primary = "projection" if out.get("projection", {}).get("passed") else "retrain_2i"
    out["primary_route"] = primary
    out["rule"] = "projection if the locked Gate 1 passes on the projected 2i cells, else 2i retrain"
    if all(r in out for r in ROUTES):
        a, b = (np.load(D / f"gateway_{r}.npy") for r in ROUTES)
        out["jaccard_projection_vs_retrain"] = float(np.intersect1d(a, b).size / max(1, np.union1d(a, b).size))
    V.save_json(D / "gate1_2i.json", out)


def test_route(route):
    """Program test of one route on full-depth 2i UMIs (2i-only cells). Returns (called table, counts, rows, group sizes, covariates) or None if the route failed."""
    g1 = json.loads((D / "gate1_2i.json").read_text())
    if not g1.get(route, {}).get("passed"):
        return None
    gw = np.load(D / f"gateway_{route}.npy")
    gw_ex = gw[~shared[gw]]
    lab_ex = lab2.copy()
    lab_ex[shared] = ""
    groups = de.make_groups(len(tab2), gw_ex, lab_ex, W.A, W.B, max_flank=5000, seed=42)
    g, fa, fb = V.fitted_rows(groups)
    rows = np.concatenate([g, fa, fb])
    grp = np.repeat(["gateway", "A_flank", "B_flank"], [g.size, fa.size, fb.size])
    X = W.umi_full("2i").rows(rows)
    L = tab2["L"].to_numpy()[rows]
    cov = pd.DataFrame({"log_L": V.log_offset(X, L, grp), "S": tab2["S_full"].to_numpy()[rows], "G2M": tab2["G2M_full"].to_numpy()[rows],
                        "batch": tab2["library"].to_numpy()[rows]})
    np.save(D / f"offset_test_{route}.npy", cov["log_L"].to_numpy())
    np.save(D / f"rows_test_{route}.npy", rows)
    res, _ = V.glm_chunked(X, W.genes(), cov, grp, V.DE_CFG, n_chunks=6, mode="de")
    called = de.call_genes(res, V.DE_CFG)
    called.attrs.update(res.attrs)
    called.to_csv(D / f"genes_2i_fulldepth_{route}.csv.gz", index=False)
    return called, X, rows, g.size, fa.size, fb.size, cov


def replication(called, X, rows, which):
    """Replication of the discovery genes of one direction ("bell", "valley" or "union") in the 2i table ``called``,
    with Wilson interval and an expression-matched null (1,000 sets of non-discovery genes)."""
    fz = frozen if which == "union" else frozen[frozen.direction == which]
    K = len(fz)
    t = called.set_index("gene")
    pcol = {"bell": "p_bell", "valley": "p_valley"}
    p = np.array([t.at[gn, pcol[d]] if gn in t.index else 1.0 for gn, d in zip(fz.gene, fz.direction)])
    q = de.bh(p)
    conf = q < 0.1
    k = int(conf.sum())
    # matched null: K expression-matched genes (mean x detection deciles over the 2i fitted cells), same directions
    st = coherence.gene_stats(X, np.arange(X.shape[0]))
    st.index = W.genes()
    tested = t.index.to_numpy()
    stt = st.loc[tested].reset_index(drop=True)
    pos = {gn: j for j, gn in enumerate(tested)}
    fz_t = [(gn, d) for gn, d in zip(fz.gene, fz.direction) if gn in pos]
    f_idx = np.array([pos[gn] for gn, _ in fz_t], dtype=int)
    pool = np.setdiff1d(np.arange(len(tested)), [pos[gn] for gn in remove if gn in pos])
    sets = coherence.matched_gene_sets(stt, f_idx, n_sets=1000, seed=0, pool_idx=pool)
    pb, pv = t["p_bell"].to_numpy(), t["p_valley"].to_numpy()
    n_untested = K - len(fz_t)
    rates = []
    for s_ in sets:
        pn = np.array([pb[j] if d == "bell" else pv[j] for j, (_, d) in zip(s_, fz_t)] + [1.0] * n_untested)
        rates.append(float((de.bh(pn) < 0.1).sum() / K))
    rates = np.array(rates)
    out = {"list": which, "K": K, "K_tested_in_2i": len(fz_t), "confirmed": k, "rate": k / K if K else float("nan"),
           "rate_ci95": W.wilson(k, K), "null_q99": float(np.quantile(rates, 0.99)), "null_q95": float(np.quantile(rates, 0.95)),
           "null_mean": float(rates.mean()), "p_vs_null": float((1 + np.sum(rates >= k / K)) / (1 + rates.size)) if K else None,
           "confirmed_genes": fz.gene[conf].tolist()}
    if which == "bell":
        lfc_ok = np.array([(t.at[gn, "lfc_A"] <= -0.5 and t.at[gn, "lfc_B"] <= -0.5) if gn in t.index else False for gn in fz.gene])
        out["confirmed_with_lfc_le_-0.5"] = int((conf & lfc_ok).sum())
    np.save(D / f"replication_null_rates_{which}.npy", rates)
    return out


if "test" in args.stages:
    g1 = json.loads((D / "gate1_2i.json").read_text())
    summ = {"offset": OT, "primary_route": g1["primary_route"], "routes": {}}
    for route in ROUTES:
        r = test_route(route)
        if r is None:
            continue
        called, X, rows, ng, na, nb, cov = r
        rr = {"n_gateway_tested": ng, "n_A_flank": na, "n_B_flank": nb, "K_tested_all_genes": int(len(called)),
              "n_bell_2i": int(called.bell.sum()), "n_valley_2i": int(called.valley.sum())}
        for which in ("bell", "valley", "union"):
            rr[which] = replication(called, X, rows, which)
        # pre-specified criterion: bell replication rate >= 0.3 and above the 99th percentile of the matched null
        rr["pass_P"] = bool(rr["bell"]["rate"] >= 0.3 and rr["bell"]["rate"] > rr["bell"]["null_q99"])
        summ["routes"][route] = rr
        W.log(TAG, f"replication ({route}): bell {rr['bell']['confirmed']}/{rr['bell']['K']} = {rr['bell']['rate']:.3f} "
                   f"CI {rr['bell']['rate_ci95']}; null q99 {rr['bell']['null_q99']:.3f}; pass {rr['pass_P']}")
    V.save_json(D / "replication.json", summ)

if "coherence" in args.stages:
    # Coherence residual model on gateway cells only: TMM between groups is undefined there, so the offset is
    # scran deconvolution on the gateway cells (primary) with log L as a sensitivity.
    g1 = json.loads((D / "gate1_2i.json").read_text())
    out = {"offset_gene_test": OT, "offset_coherence_primary": "deconvolution", "offset_coherence_sensitivity": "logL",
           "primary_route": g1["primary_route"]}
    for route in ROUTES:
        if not g1.get(route, {}).get("passed"):
            continue
        gw = np.load(D / f"gateway_{route}.npy")
        gw = gw[~shared[gw]]
        X = W.umi_full("2i").rows(gw)
        L = tab2["L"].to_numpy()[gw]
        offs = {"deconvolution": de.job_offsets(X, [np.arange(gw.size)], [None], "deconvolution")[0], "logL": np.log(L)}
        for oname, off in offs.items():
            cov = pd.DataFrame({"log_L": off, "S": tab2["S_full"].to_numpy()[gw], "G2M": tab2["G2M_full"].to_numpy()[gw],
                                "batch": tab2["library"].to_numpy()[gw]})
            for lst in ("bell", "valley"):
                fl = frozen.gene[frozen.direction == lst].tolist()
                if len(fl) < 2:
                    continue
                for wc in (True, False):
                    r = coherence.coherence_test(X, W.genes(), np.arange(gw.size), fl, cov, with_covariates=wc, n_null=1000, seed=0)
                    key = f"{route}|{oname}|{lst}|{'with' if wc else 'without'}_covariates"
                    out[key] = {k: v for k, v in r.items() if k != "null"}
                    np.save(D / f"coherence_null_{route}_{oname}_{lst}_{'cov' if wc else 'nocov'}.npy", r["null"])
                    W.log(TAG, f"coherence {key}: obs {r['observed']:.4f}, null q95 {r['null_q95']:.4f}, p {r['p']:.4g}")
    V.save_json(D / "coherence.json", out)
