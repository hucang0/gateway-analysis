#!/usr/bin/env python
"""Pancreas count split: one table of the test-part bell and valley calls of both datasets.

Collects the genes called bell or valley in the test part of the count split (written by pancreas_split.py,
stage ``test``) for every boundary of E15.5 (``pancreas``) and E14.5 (``pancreas_e14``) into
work_dir/nulls/atlases/pancreas/gene_calls_testfold_<offset>.csv with the columns
dataset, pair, gene, direction, lfc_A, lfc_B, q, third_state_flag, offset.
``q`` is the Benjamini-Hochberg q-value of the gene's own family (q_bell or q_valley); ``third_state_flag`` is the
third-state flag of the interface test on the full data (trainfold_gate1.csv, column third_state_flag_full_data).
Rows are ordered by dataset, pair, direction (bell first) and q.

The table is read by evidence_table/build_table.py, evidence_table/scorecard.py, supplement/tables/build_tables.py
(result table R2) and robustness/threshold_depth/genetest.py.

Run after ``pancreas_split.py pancreas`` and ``pancreas_split.py pancreas_e14``:
  python pancreas_calls.py [--offset tmm_groups]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--offset", default="tmm_groups", help="offset of the program test (subfolder gate2_<offset>)")
args = ap.parse_args()

ROOT = P.out("nulls/atlases") / "pancreas"
rows = []
for ds in ("pancreas", "pancreas_e14"):
    flags = pd.read_csv(ROOT / ds / "trainfold_gate1.csv").set_index("pair")["third_state_flag_full_data"]
    for f in sorted((ROOT / ds / f"gate2_{args.offset}").glob("testfold_genetest_*.csv.gz")):
        # file names encode the pair as <A>__<B> with spaces replaced by underscores (Ngn3_high_EP__Pre-endocrine)
        a, b = (s.replace("_", " ") for s in f.name[len("testfold_genetest_"):-len(".csv.gz")].split("__"))
        pair = f"{a}|{b}"
        tab = pd.read_csv(f)
        for direction in ("bell", "valley"):
            hit = tab[tab[direction]].sort_values(f"q_{direction}", kind="mergesort")
            rows.append(pd.DataFrame({
                "dataset": ds, "pair": pair, "gene": hit["gene"].to_numpy(), "direction": direction,
                "lfc_A": hit["lfc_A"].to_numpy(), "lfc_B": hit["lfc_B"].to_numpy(), "q": hit[f"q_{direction}"].to_numpy(),
                "third_state_flag": bool(flags[pair]), "offset": args.offset}))

out = ROOT / f"gene_calls_testfold_{args.offset}.csv"
calls = pd.concat(rows, ignore_index=True).sort_values(["dataset", "pair"], kind="mergesort")
calls.to_csv(out, index=False)
print(f"{len(calls)} calls -> {out}")
print(calls.groupby(["dataset", "pair", "direction"]).size().to_string())
