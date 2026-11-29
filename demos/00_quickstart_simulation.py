#!/usr/bin/env python
"""Quick start on a laptop CPU (a few minutes): one simulated interface through the two-stage workflow.

1. Simulate scenario S1: 5,000 cells, 2,000 genes, 100 transition cells carrying a transient
   program (50 peak and 50 trough genes), negative-binomial counts (theta = 10).
2. Negative-binomial count split (eps = 0.5): training part for the representation and the interface test,
   test part for the gene test.
3. PCA (10 components) on the training part; interface test with the locked profile; localization test.
4. Program test on the test part (glmGamPoi through Rscript, tmm_groups offset, intersection-union test,
   BH, |log2 FC| >= 0.5) and the boundary-level test against depth-matched pseudo-boundaries.
5. Print the call and the recall of the true peak / trough genes and of the true transition cells.

With ``--null`` the same workflow runs on scenario S2 (a smooth continuum without a program), where
the expected answer is "no program".

Usage:  python demos/00_quickstart_simulation.py --out-dir outputs/quickstart [--n-null 999] [--null]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data-dir", default=None, help="unused (simulated data); accepted for a uniform interface")
ap.add_argument("--out-dir", default="outputs/00_quickstart")
ap.add_argument("--seed", type=int, default=101)
ap.add_argument("--n-transition", type=int, default=100)
ap.add_argument("--n-null", type=int, default=199, help="pseudo-boundaries for the boundary-level test (paper: 999)")
ap.add_argument("--localization-perm", type=int, default=999)
ap.add_argument("--null", action="store_true", help="run scenario S2 (smooth continuum, no program) instead of S1")
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()

from gateway import limit_threads  # noqa: E402

limit_threads(args.threads)

import numpy as np  # noqa: E402

from gateway import embed, simulate, split, workflow  # noqa: E402
from gateway.io import write_json  # noqa: E402
from gateway._r import r_available  # noqa: E402


def main():
    t0 = time.time()
    if not r_available(("glmGamPoi",)):
        sys.exit("R with glmGamPoi is required for the program test (set GATEWAY_RSCRIPT if Rscript is not on PATH)")
    scen = "S2" if args.null else "S1"
    sim = simulate.simulate(scen, n_cells=5000, n_genes=2000, n_T=args.n_transition, amplitude=1.0, seed=args.seed)
    print(f"[sim] scenario {scen}: {sim.n_cells} cells, {sim.counts.shape[1]} genes, "
          f"{int(sim.cells['is_interface'].sum())} true transition cells")
    theta = split.estimate_theta(sim.counts)
    X_train, X_test = split.nb_countsplit(sim.counts, eps=0.5, theta=theta, seed=args.seed + 40_000_000)
    Z = embed.PCAEmbedding(n_comps=10, seed=args.seed).fit(X_train).Z_
    genes = sim.genes["gene"].to_numpy()
    lib_train = np.asarray(X_train.sum(axis=1)).ravel()
    res = workflow.run_pair(Z, sim.labels, "A", "B", X_test, genes, lib_select=lib_train, n_null=args.n_null,
                            localization_perm=args.localization_perm, seed=args.seed, n_jobs=args.threads)
    g1 = res["gate1"]
    truth = sim.cells["is_interface"].to_numpy()
    summary = {"scenario": scen, "seed": args.seed, "n_cells": sim.n_cells, "n_true_transition": int(truth.sum()),
               "gate1_passed": bool(g1.passed), "J_AB": g1.coherence["J"], "n_gateway": g1.n_gateway,
               "third_state_flag": bool(g1.flagged)}
    if g1.n_gateway and truth.any():
        tp = int(truth[g1.gateway_cells].sum())
        summary.update(gateway_precision=tp / g1.n_gateway, transition_cell_recall=tp / max(int(truth.sum()), 1))
    if g1.passed:
        loc = res["localization"]
        summary.update(contact_ratio=loc["contact_ratio"], localization_p=loc["p"],
                       term="interface" if loc["p"] <= 0.05 else "broad overlap zone")
        called, bt = res["called"], res["boundary"]
        rec = simulate.gene_recall(called, sim.genes)
        summary.update({f"genes_{k}": v for k, v in rec.items()})
        summary.update(T_glm=bt.get("T_glm"), T_score=bt["T_obs"], boundary_p=bt["p_boundary"], n_null=bt["n_null"],
                       program=bool(np.isfinite(bt["p_boundary"]) and bt["p_boundary"] <= 0.05 and rec["n_bell"] + rec["n_valley"] > 0))
    else:
        summary.update(program=False)
    summary["runtime_s"] = round(time.time() - t0, 1)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"summary_{scen}.json", summary)
    print("\n=== gateway analysis, one boundary (A|B) ===")
    print(f"Interface test: {'interface found' if g1.passed else 'no interface'}  (J_AB = {g1.coherence['J']:.3f}, "
          f"{g1.n_gateway} gateway cells)")
    if "gateway_precision" in summary:
        print(f"  gateway cells that are true transition cells: {summary['gateway_precision']:.2f}; "
              f"transition cells recovered: {summary['transition_cell_recall']:.2f}")
    if g1.passed:
        print(f"Localization: contact ratio {summary['contact_ratio']:.3f}, p = {summary['localization_p']:.4f} "
              f"-> {summary['term']} (single boundary, unadjusted)")
        print(f"Program test (test part): {summary['genes_n_bell']} bell, {summary['genes_n_valley']} valley genes; "
              f"peak-gene recall {summary['genes_peak_recall']:.2f}, trough-gene recall {summary['genes_trough_recall']:.2f}, "
              f"false-discovery proportion {summary['genes_fdp']:.3f}")
        print(f"Boundary-level test: T = {summary['T_score']}, p = {summary['boundary_p']:.4f} "
              f"({summary['n_null']} pseudo-boundaries)")
    print(f"Call: {'program named' if summary['program'] else 'no program'}   [{summary['runtime_s']} s]")
    print(f"Summary: {out / f'summary_{scen}.json'}")


if __name__ == "__main__":
    main()
