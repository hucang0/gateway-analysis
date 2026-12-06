#!/usr/bin/env python
"""Localization test for the 23 boundaries that pass the interface test (Methods, "Interface test").

Supports Extended Data Fig. 9 (drawn by supplement/figures/figS6_localization.py), the localization null shown in
Fig. 3i (figures/fig4_wot_interface.py) and the localization column of the evidence table (Fig. 11, result
table R3; the 'localized' column is also read by doublets/ and assemble.py).

Statistic: contact ratio |C| / min(n_A, n_B), C = {cells with min(c_A, c_B) >= 3} over all cells, in the trained
X_bmi_joint of the original analysis (full data), k = 30. A thin interface has a small ratio.
Null: Leiden subclusters of A u B (same kNN edges; resolution 1, doubled up to three times until there are at
least 10 subclusters); whole subclusters are relabelled A or B at random with the class sizes kept approximately
(random order of subclusters, cut at the prefix whose size is closest to n_A), and the contact set is
recomputed. 999 relabellings; lower-tail p = (1 + #{null <= observed}) / (1 + 999); BH over the 23 boundaries;
localized ("interface") if q <= 0.05, otherwise "broad overlap zone". Sensitivity: the same null at fixed
resolutions 0.5 and 2.

Inputs: config/datasets.json (embeddings and labels under original_root), gate1_calibration/boundaries27.csv.
Outputs (work_dir/nulls/atlases/localization/): localization.csv, localization_sensitivity.csv,
null_<dataset>_<pair>.npy (null contact ratios).

Run: python localization.py [threads]   (~1.3 h)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

C.limit(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
import igraph as ig  # noqa: E402
import leidenalg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import data, score  # noqa: E402

OUT = C.OUT13 / "localization"
OUT.mkdir(parents=True, exist_ok=True)
N_PERM = 999
M = 3  # contact rule of the interface test: at least M neighbours from each state
BASE_RES = 1.0
SENS_RES = [0.5, 2.0]
MIN_SUB = 10  # minimum number of subclusters for the primary null (resolution doubled until reached)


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
    """Leiden resolution for the primary null: ``base``, doubled (at most three times) until the partition of
    A u B has at least MIN_SUB subclusters. Returns (resolution, membership)."""
    res = base
    for k in range(4):
        memb = leiden_ab(idx, ab, res)
        if memb.max() + 1 >= MIN_SUB or k == 3:
            return res, memb
        res *= 2


def contact_size(isA, isB, idx):
    """Number of cells (any label) with at least M A-neighbours and M B-neighbours in the kNN ``idx``."""
    ca = isA[idx].sum(1)
    cb = isB[idx].sum(1)
    return int((np.minimum(ca, cb) >= M).sum())


def null_ratios(idx, labels, a, b, memb, ab, n_perm, seed):
    """Subcluster-relabelling null of the contact ratio.

    ``memb``: subcluster of each cell in ``ab`` (indices of A u B cells). Each permutation shuffles the
    subclusters, labels a prefix A (the prefix whose cumulative size is closest to n_A, at least one subcluster
    on each side) and the rest B; cells of other labels keep their label. Returns (null ratios, relative
    deviation |n_A' - n_A| / n_A of each relabelling)."""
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


def main():
    cfg = C.datasets_cfg()
    B = C.boundaries27()
    B = B[B["passed"]].copy()
    rows, sens = [], []
    for ds in B["dataset"].unique():
        d = cfg[ds]
        path = str(P.original(d["embedding"]))
        t0 = time.time()
        Z = data.read_obsm(path, "X_bmi_joint").astype(np.float32)
        labels = data.read_obs_column(path, d["label_key"]).astype(str)
        idx, _ = score.knn_graph(Z, k=30, n_jobs=C.THREADS)
        C.log(ds, Z.shape, f"kNN {time.time()-t0:.0f}s")
        for ri, r in B[B["dataset"] == ds].iterrows():
            a, b = r["a"], r["b"]
            isA, isB = labels == a, labels == b
            n_a, n_b = int(isA.sum()), int(isB.sum())
            nC = contact_size(isA, isB, idx)
            # the contact set must equal the one of the interface-test calibration (same representation and k)
            assert nC == int(r["n_contact"]), (ds, r["pair"], nC, r["n_contact"])
            ratio = nC / min(n_a, n_b)
            ab = np.flatnonzero(isA | isB)
            res, memb = choose_res(idx, ab, BASE_RES)
            t1 = time.time()
            nul, dev = null_ratios(idx, labels, a, b, memb, ab, N_PERM, seed=7000 + int(ri))
            p = (1 + np.sum(nul <= ratio)) / (1 + N_PERM)
            row = dict(dataset=ds, pair=r["pair"], a=a, b=b, representation="X_bmi_joint (frozen, full data), kNN k=30",
                       contact_ratio=ratio, n_contact=nC, n_A=n_a, n_B=n_b, resolution=res, n_subclusters=int(memb.max() + 1),
                       null_q01=float(np.quantile(nul, 0.01)), null_q05=float(np.quantile(nul, 0.05)), null_q50=float(np.quantile(nul, 0.5)),
                       null_q95=float(np.quantile(nul, 0.95)), null_mean=float(nul.mean()), null_min=float(nul.min()),
                       size_dev_mean=float(dev.mean()), p=float(p), below_null_q05=bool(ratio < np.quantile(nul, 0.05)),
                       third_state_flag=bool(r["flagged_third_state"]), seconds=time.time() - t1)
            rows.append(row)
            np.save(OUT / f"null_{ds}_{r['pair'].replace('|', '__').replace(' ', '_').replace('/', '-')}.npy", nul)
            C.log(f"  {r['pair']}: ratio={ratio:.3f} res={res} nsub={row['n_subclusters']} null q05={row['null_q05']:.3f} q50={row['null_q50']:.3f} p={p:.4f}")
            for sres in SENS_RES:
                memb_s = leiden_ab(idx, ab, sres)
                nul_s, dev_s = null_ratios(idx, labels, a, b, memb_s, ab, N_PERM, seed=7000 + int(ri))
                sens.append(dict(dataset=ds, pair=r["pair"], resolution=sres, n_subclusters=int(memb_s.max() + 1), contact_ratio=ratio,
                                 null_q05=float(np.quantile(nul_s, 0.05)), null_q50=float(np.quantile(nul_s, 0.5)),
                                 p=float((1 + np.sum(nul_s <= ratio)) / (1 + N_PERM)), size_dev_mean=float(dev_s.mean())))
        del Z, labels, idx
    R = pd.DataFrame(rows)
    R["p_BH"] = C.bh(R["p"].to_numpy())
    R["localized"] = R["p_BH"] <= 0.05
    R["term"] = np.where(R["localized"], "interface", "broad overlap zone")
    cols = ["dataset", "pair", "representation", "contact_ratio", "n_contact", "n_A", "n_B", "resolution", "n_subclusters",
            "null_q01", "null_q05", "null_q50", "null_q95", "null_mean", "null_min", "size_dev_mean", "p", "p_BH", "below_null_q05",
            "localized", "term", "third_state_flag", "a", "b", "seconds"]
    R[cols].to_csv(OUT / "localization.csv", index=False)
    S = pd.DataFrame(sens)
    for res in SENS_RES:
        m = S["resolution"] == res
        S.loc[m, "p_BH"] = C.bh(S.loc[m, "p"].to_numpy())
    S["localized"] = S["p_BH"] <= 0.05
    S.to_csv(OUT / "localization_sensitivity.csv", index=False)
    print(R[["dataset", "pair", "contact_ratio", "n_subclusters", "null_q05", "null_q50", "p", "p_BH", "localized", "third_state_flag"]].to_string())


if __name__ == "__main__":
    main()
