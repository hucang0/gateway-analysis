#!/usr/bin/env python
"""Locked interface test + contact ratio + localization test on the 27 boundaries of
gate1_calibration/boundaries27.csv, for one atlas and one representation (Supplementary Note 3; Extended Data
Fig. 10 g-j, figS7_scvi_vs_bmiscvi.py).

  python gate1_loc.py <atlas> <rep> [--threads 1] [--no-sens] [--knn gpu|sklearn]
      rep = bmi (X_bmi_joint of the original embedding) | scVI_seed0 | scVI_seed1 | scVI_seed2 | <name of a latent file>

The localization functions (leiden_ab, choose_res, contact_size, null_ratios) are copied verbatim from
the atlas null analysis (nulls_and_fate/atlas_nulls/localization.py; that file imports a module that sets thread
limits at import time, so it cannot be imported here); constants N_PERM=999, M=3, BASE_RES=1.0, MIN_SUB=10.
Localization test: the contact ratio |C| / min(n_A, n_B) is compared with a null in which A u B is cut into Leiden
subclusters and random unions of subclusters (sized close to n_A) are relabelled A; a small p means the contact set
is thinner than a relabelling of the same cells would give. --no-sens skips the fixed-resolution (0.5, 2.0) repeats.

Outputs (work_dir/scvi_vs_bmiscvi/): gate1/<atlas>__<rep>.csv (+ _components.csv, _source.json),
localization/<atlas>__<rep>.csv (+ _sensitivity.csv, null_*.npy), sets/<atlas>__<rep>.npz (gateway and contact cells).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as PATHS  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("atlas", choices=E.ATLASES)
ap.add_argument("rep")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--no-sens", action="store_true")
ap.add_argument("--knn", choices=["sklearn", "gpu"], default="gpu")
args = ap.parse_args()
E.set_threads(args.threads)

import igraph as ig  # noqa: E402
import leidenalg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data, score  # noqa: E402

N_PERM = 999
M = 3
BASE_RES = 1.0
SENS_RES = [0.5, 2.0]
MIN_SUB = 10


# ---------------------------------------------------------------- verbatim from atlas_nulls/localization.py
def leiden_ab(idx, ab, res, seed=0):
    """Leiden on the undirected unweighted graph of kNN edges among A u B cells."""
    pos = -np.ones(idx.shape[0], dtype=np.int64)
    pos[ab] = np.arange(ab.size)
    nb = pos[idx[ab]]
    r = np.repeat(np.arange(ab.size), idx.shape[1])
    c = nb.ravel()
    keep = c >= 0
    e = np.stack([r[keep], c[keep]], 1)
    e = np.unique(np.sort(e, 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    G = ig.Graph(n=ab.size, edges=e.tolist(), directed=False)
    part = leidenalg.find_partition(G, leidenalg.RBConfigurationVertexPartition, resolution_parameter=res, seed=seed, n_iterations=-1)
    return np.asarray(part.membership)


def choose_res(idx, ab, base):
    """Leiden resolution: start at ``base`` and double (at most 3 times) until A u B has >= MIN_SUB subclusters."""
    res = base
    for k in range(4):
        memb = leiden_ab(idx, ab, res)
        if memb.max() + 1 >= MIN_SUB or k == 3:
            return res, memb
        res *= 2


def contact_size(isA, isB, idx):
    ca = isA[idx].sum(1)
    cb = isB[idx].sum(1)
    return int((np.minimum(ca, cb) >= M).sum())


def null_ratios(idx, labels, a, b, memb, ab, n_perm, seed):
    """Null contact ratios: per permutation, shuffle the subclusters ``memb`` of the A u B cells ``ab``, relabel A the
    first j subclusters with total size closest to n_A and B the rest. Returns (ratios, |size deviation| / n_A)."""
    rng = np.random.default_rng(seed)
    n = labels.size
    isA0 = labels == a
    n_a = int(isA0.sum())
    n_sub = memb.max() + 1
    sizes = np.bincount(memb, minlength=n_sub)
    out = np.empty(n_perm)
    dev = np.empty(n_perm)
    for p in range(n_perm):
        order = rng.permutation(n_sub)
        cs = np.cumsum(sizes[order])[:-1]  # cuts j = 1..n_sub-1
        j = int(np.argmin(np.abs(cs - n_a))) + 1
        selA = np.zeros(n_sub, dtype=bool)
        selA[order[:j]] = True
        isA = np.zeros(n, dtype=bool)
        isB = np.zeros(n, dtype=bool)
        isA[ab[selA[memb]]] = True
        isB[ab[~selA[memb]]] = True
        nA, nB = int(isA.sum()), int(isB.sum())
        out[p] = contact_size(isA, isB, idx) / max(min(nA, nB), 1)
        dev[p] = abs(nA - n_a) / n_a
    return out, dev
# ---------------------------------------------------------------- end verbatim


def load_rep(ds, rep):
    emb = str(E.embedding(ds))
    if rep == "bmi":
        # the trained latent of the original BMI-scVI model, read unchanged
        return data.read_obsm(emb, "X_bmi_joint").astype(np.float32), {"source": "obsm X_bmi_joint (frozen)"}
    p = E.STEP / "latents" / ds / f"{rep}.npz"
    # WOT serum scVI seeds 0-2 were trained by graph_comparison/run_real.py (same input and settings)
    if not p.exists() and ds == "wot_serum" and rep.startswith("scVI_seed"):
        p = PATHS.out("graph_comparison") / "latents/wot_serum" / f"{rep}.npz"
    Z, meta, h = E.load_latent(p)
    names = data.read_obs_names(emb)
    import hashlib

    assert h == hashlib.sha256("\n".join(map(str, names)).encode()).hexdigest(), "obs order mismatch"
    return Z.astype(np.float32), {"source": str(p.relative_to(PATHS.WORK)), "sha256": E.sha256(p), **meta}


def main():
    """Run the interface and localization tests for every boundary of the atlas; writes the outputs listed above."""
    ds, rep = args.atlas, args.rep
    cfg = E.datasets_cfg()[ds]
    emb = str(E.embedding(ds))
    t0 = time.time()
    Z, src = load_rep(ds, rep)
    labels = data.read_obs_column(emb, cfg["label_key"]).astype(str)
    if args.knn == "gpu":
        idx, dist = E.gpu_knn(Z, k=30)
        src["knn"] = "e1lib.gpu_knn (exact, float64 on GPU)"  # "e1lib" in this recorded label denotes scvilib
    else:
        idx, dist = score.knn_graph(Z, k=30, n_jobs=args.threads)
        src["knn"] = "score.knn_graph (sklearn exact)"
    E.log(f"{ds}/{rep}: Z {Z.shape}, kNN ({args.knn}) {time.time() - t0:.0f}s")
    P = score.Gate1Params.from_yaml(str(E.LOCK))
    B = pd.read_csv(E.B27)
    B = B[B["dataset"] == ds]
    out_g = E.STEP / "gate1"
    out_l = E.STEP / "localization"
    out_s = E.STEP / "sets"
    for d in (out_g, out_l, out_s):
        d.mkdir(exist_ok=True)
    grows, comps, lrows, srows, sets = [], [], [], [], {}
    for ri, r in B.iterrows():
        a, b = r["a"], r["b"]
        t1 = time.time()
        res = score.Gate1Precomputed(idx, labels, a, b, Z=Z, n_perm=P.n_perm, seed=0).evaluate(P)
        s = res.summary()
        s = {k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in s.items()}
        grows.append({"dataset": ds, "pair": r["pair"], "rep": rep, "row": int(ri), **s, "flagged_third_state": bool(res.flagged),
                      "n_components": len(res.components)})
        ct = res.components_table()
        if len(ct):
            ct = ct.copy()
            if "pair" in ct.columns:
                ct = ct.rename(columns={"pair": "pair_in_table"})
            ct.insert(0, "rep", rep)
            ct.insert(0, "pair", r["pair"])
            comps.append(ct)
        key = r["pair"]
        sets[f"{key}::gateway"] = np.asarray(res.gateway_cells, dtype=np.int64)
        sets[f"{key}::contact"] = np.asarray(res.contact_cells, dtype=np.int64)
        # localization
        isA, isB = labels == a, labels == b
        n_a, n_b = int(isA.sum()), int(isB.sum())
        nC = contact_size(isA, isB, idx)
        assert nC == int(res.n_contact), (nC, res.n_contact)
        ratio = nC / min(n_a, n_b)
        ab = np.flatnonzero(isA | isB)
        resol, memb = choose_res(idx, ab, BASE_RES)
        # speed-up with identical results: relabelling only moves labels within A u B, so a cell with fewer than 2*M
        # A u B neighbours can never be a contact cell; null_ratios uses idx only to count contact rows.
        inab = (isA | isB)[idx].sum(1)
        idx_r = idx[inab >= 2 * M]
        nul, dev = null_ratios(idx_r, labels, a, b, memb, ab, N_PERM, seed=7000 + int(ri))
        p = (1 + np.sum(nul <= ratio)) / (1 + N_PERM)  # one-sided: a smaller contact ratio than the null
        lrows.append(dict(dataset=ds, pair=r["pair"], rep=rep, row=int(ri), a=a, b=b, contact_ratio=ratio, n_contact=nC, n_A=n_a, n_B=n_b,
                          resolution=resol, n_subclusters=int(memb.max() + 1), null_q05=float(np.quantile(nul, 0.05)),
                          null_q50=float(np.quantile(nul, 0.5)), null_q95=float(np.quantile(nul, 0.95)), null_min=float(nul.min()),
                          size_dev_mean=float(dev.mean()), p=float(p), gate1_passed=bool(res.passed), n_gateway=int(res.n_gateway),
                          # family: the boundary passed the interface test on BMI-scVI (the 23 boundaries of the paper)
                          family=bool(r["passed"]), seconds=time.time() - t1))
        np.save(out_l / f"null_{ds}__{rep}__{key.replace('|', '__').replace(' ', '_').replace('/', '-')}.npy", nul)
        if not args.no_sens:
            for sres in SENS_RES:
                memb_s = leiden_ab(idx, ab, sres)
                nul_s, dev_s = null_ratios(idx_r, labels, a, b, memb_s, ab, N_PERM, seed=7000 + int(ri))
                srows.append(dict(dataset=ds, pair=r["pair"], rep=rep, row=int(ri), resolution=sres, n_subclusters=int(memb_s.max() + 1),
                                  contact_ratio=ratio, null_q05=float(np.quantile(nul_s, 0.05)), null_q50=float(np.quantile(nul_s, 0.5)),
                                  p=float((1 + np.sum(nul_s <= ratio)) / (1 + N_PERM)), size_dev_mean=float(dev_s.mean()),
                                  family=bool(r["passed"])))
        E.log(f"  {r['pair']}: pass={res.passed} J={res.coherence['J']:.3f} C={res.n_contact} G={res.n_gateway} "
              f"flag={res.flagged} ratio={ratio:.3f} res={resol} nsub={int(memb.max() + 1)} p={p:.4f} ({time.time() - t1:.0f}s)")
    tag = f"{ds}__{rep}"
    pd.DataFrame(grows).to_csv(out_g / f"{tag}.csv", index=False)
    if comps:
        pd.concat(comps).to_csv(out_g / f"{tag}_components.csv", index=False)
    pd.DataFrame(lrows).to_csv(out_l / f"{tag}.csv", index=False)
    if srows:
        pd.DataFrame(srows).to_csv(out_l / f"{tag}_sensitivity.csv", index=False)
    np.savez_compressed(out_s / f"{tag}.npz", **sets)
    (out_g / f"{tag}_source.json").write_text(json.dumps(src, indent=2, default=str))
    E.log(f"{ds}/{rep}: done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
