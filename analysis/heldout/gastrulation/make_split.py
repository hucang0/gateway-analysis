#!/usr/bin/env python
"""Gastrulation held-out design, step 1 (run order in gastlib.py): embryo-pool split into the discovery unit and the
replication unit ("confirmation" in file and column names) (labels and metadata only; Methods, "Count splitting
and held-out designs").

    python make_split.py [--draft]

Reads only obs/sample, obs/stage and obs/celltype_gateway of the embedding file of the original analysis and the
pool table config/gastrulation_pools.csv (MouseGastrulationData
AtlasSampleMetadata pool_index). No expression value is read.

Rule (the one used; seed 18):
  * E6.75 (one pool) -> discovery as a whole.
  * Every other stage: every partition of its pools into two non-empty groups is a candidate
    (so each half gets >= 1 pool of every stage with >= 2 pools). All combinations over stages
    are enumerated (241,920).
  * Objective (lexicographic): (1) maximise the minimum, over the 8 cell types of the 4 boundaries
    that pass the locked interface test, of min(n_discovery, n_confirmation) / n_total; (2) minimise
    |n_discovery - n_confirmation| over all cells; (3) remaining ties: seeded random choice.
  * An alternative greedy rule (global cell balance; `--draft`) only prints its label counts and writes nothing.
Writes work_dir/heldout/gastrulation/out/split_pools.csv, out/split_cells.csv.gz, out/split_label_counts.csv.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from _lib.core import data  # noqa: E402

HERE = P.out("heldout/gastrulation")
OUT = HERE / "out"
EMB = P.original("original/bmi_paper/exp/gastrulation/results/gastrulation/trained/embeddings.h5ad")
POOLS = P.CONFIG / "gastrulation_pools.csv"
SEED = 18
BOUNDARY_LABELS = [
    "Anterior Primitive Streak", "Def. endoderm", "Paraxial mesoderm", "Somitic mesoderm",
    "Forebrain-Midbrain-Hindbrain", "Neural crest", "Haematoendothelial progenitors", "Mixed mesoderm",
]


def load():
    """One row per cell: name, sample, stage, pool, label (file order)."""
    sample = data.read_obs_column(str(EMB), "sample").astype(str)
    stage = data.read_obs_column(str(EMB), "stage").astype(str)
    label = data.read_obs_column(str(EMB), "celltype_gateway").astype(str)
    names = data.read_obs_names(str(EMB))
    pools = pd.read_csv(POOLS)
    pools["sample"] = pools["sample"].astype(str)
    s2p = dict(zip(pools["sample"], pools["pool_index"]))
    assert set(np.unique(sample)) == set(s2p), "sample set differs from the pool table"
    pool = np.array([s2p[s] for s in sample])
    return pd.DataFrame({"cell": names, "sample": sample, "stage": stage, "pool": pool, "label": label})


def draft_assign(cells):
    """Alternative greedy rule (not used): stages in random order, pools by size to the smaller unit."""
    pc = cells.groupby(["stage", "pool"]).size().rename("n_cells").reset_index()
    rng = np.random.default_rng(SEED)
    stages = sorted(pc["stage"].unique(), key=lambda s: float(s[1:]))
    order = [stages[i] for i in rng.permutation(len(stages))]
    tot = {"discovery": 0, "confirmation": 0}
    assign = {}
    for st in order:
        sub = pc[pc["stage"] == st].reset_index(drop=True)
        if len(sub) == 1:
            assign[int(sub["pool"].iloc[0])] = "discovery"
            tot["discovery"] += int(sub["n_cells"].iloc[0])
            continue
        sub = sub.iloc[rng.permutation(len(sub))].reset_index(drop=True)
        sub = sub.sort_values("n_cells", ascending=False, kind="stable").reset_index(drop=True)
        within = {"discovery": 0, "confirmation": 0}
        for _, r in sub.iterrows():
            if within["discovery"] != within["confirmation"]:
                h = min(within, key=within.get)
            elif tot["discovery"] != tot["confirmation"]:
                h = min(tot, key=tot.get)
            else:
                h = "discovery" if rng.random() < 0.5 else "confirmation"
            assign[int(r["pool"])] = h
            within[h] += int(r["n_cells"])
            tot[h] += int(r["n_cells"])
    return assign


def balanced_assign(cells):
    """Exhaustive search over the per-stage pool partitions (rule in the module docstring).
    Returns ({pool: 'discovery' | 'confirmation'}, search summary)."""
    stages = sorted(cells["stage"].unique(), key=lambda s: float(s[1:]))
    pools_by_stage = {st: sorted(cells.loc[cells.stage == st, "pool"].unique()) for st in stages}
    all_pools = sorted(cells["pool"].unique())
    pidx = {p: j for j, p in enumerate(all_pools)}
    # per pool: counts of each boundary label and of all cells
    M = np.zeros((len(all_pools), len(BOUNDARY_LABELS) + 1))
    for j, lab in enumerate(BOUNDARY_LABELS):
        vc = cells.loc[cells.label == lab, "pool"].value_counts()
        for p, n in vc.items():
            M[pidx[p], j] = n
    vc = cells["pool"].value_counts()
    for p, n in vc.items():
        M[pidx[p], -1] = n
    # per stage options: 0/1 vectors over that stage's pools (1 = discovery), both halves non-empty
    options = []
    for st in stages:
        ps = pools_by_stage[st]
        if len(ps) == 1:
            assert st == "E6.75", st
            options.append([np.array([1])])
            continue
        opts = [np.array(bits) for bits in itertools.product([0, 1], repeat=len(ps)) if 0 < sum(bits) < len(ps)]
        options.append(opts)
    # contribution of each option to discovery counts
    contrib = []
    for st, opts in zip(stages, options):
        rows = np.array([pidx[p] for p in pools_by_stage[st]])
        contrib.append(np.stack([(o[:, None] * M[rows]).sum(axis=0) for o in opts]))
    total = M.sum(axis=0)
    sizes = [len(o) for o in options]
    combos = np.array(list(itertools.product(*[range(s) for s in sizes])), dtype=np.int64)
    disc = np.zeros((combos.shape[0], M.shape[1]))
    for k in range(len(stages)):
        disc += contrib[k][combos[:, k]]
    conf = total[None, :] - disc
    ratio = np.minimum(disc[:, :-1], conf[:, :-1]) / total[None, :-1]
    crit1 = ratio.min(axis=1)
    crit2 = np.abs(disc[:, -1] - conf[:, -1])
    best1 = crit1.max()
    cand = np.flatnonzero(np.isclose(crit1, best1))
    best2 = crit2[cand].min()
    cand = cand[crit2[cand] == best2]
    rng = np.random.default_rng(SEED)
    pick = cand[rng.integers(cand.size)] if cand.size > 1 else cand[0]
    assign = {}
    for k, st in enumerate(stages):
        o = options[k][combos[pick, k]]
        for p, bit in zip(pools_by_stage[st], o):
            assign[int(p)] = "discovery" if bit == 1 else "confirmation"
    info = {"n_candidates": int(combos.shape[0]), "best_min_ratio": float(best1), "n_tied_after_crit2": int(cand.size),
            "cell_imbalance": float(best2)}
    return assign, info


def main():
    """Assign pools, write the cell and pool tables and print the label balance."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="print the superseded draft rule only")
    args = ap.parse_args()
    cells = load()
    if args.draft:
        assign = draft_assign(cells)
        cells["half"] = cells["pool"].map(assign)
        lc = cells[cells.label.isin(BOUNDARY_LABELS)].groupby(["label", "half"]).size().unstack(fill_value=0)
        print("DRAFT rule (superseded):\n", lc.to_string())
        return
    assign, info = balanced_assign(cells)
    print(info)
    cells["half"] = cells["pool"].map(assign)
    assert cells["half"].notna().all()
    pc = cells.groupby(["stage", "pool"]).size().rename("n_cells").reset_index()
    pc["half"] = pc["pool"].map(assign)
    samp = cells.groupby(["stage", "pool"])["sample"].apply(lambda s: ";".join(sorted(set(s), key=int))).rename("samples")
    pc = pc.merge(samp.reset_index(), on=["stage", "pool"])
    pc["stage_num"] = pc["stage"].str[1:].astype(float)
    pc = pc.sort_values(["stage_num", "pool"]).drop(columns="stage_num")
    OUT.mkdir(parents=True, exist_ok=True)
    pc.to_csv(OUT / "split_pools.csv", index=False)
    cells[["cell", "sample", "stage", "pool", "half"]].to_csv(OUT / "split_cells.csv.gz", index=False)
    lc = cells.groupby(["label", "half"]).size().unstack(fill_value=0)
    lc["total"] = lc.sum(axis=1)
    lc["min_frac"] = lc[["discovery", "confirmation"]].min(axis=1) / lc["total"]
    lc.sort_values("total", ascending=False).to_csv(OUT / "split_label_counts.csv")
    print(pc.to_string(index=False))
    print(cells["half"].value_counts().to_string())
    print(cells.groupby(["stage", "half"]).size().unstack(fill_value=0).to_string())
    print(lc.sort_values("total", ascending=False).to_string())


if __name__ == "__main__":
    main()
