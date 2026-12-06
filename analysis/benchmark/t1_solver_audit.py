#!/usr/bin/env python
"""T1 solver audit (post hoc deviation, applied before the genes stage): for datasets whose CellRank GMRES solve logged
"did not converge", re-solve the fate probabilities with CellRank's direct solver (same kernel,
same terminal states) and, where the top-50 / matched T1 cell sets change, replace them in
sims/sets/<id>.npz (before the genes stage reads them). All other datasets are left unchanged;
for every audited dataset the agreement between the two solvers is written to t1_solver_audit.csv.

Usage: python t1_solver_audit.py <dataset id>[,<dataset id>...]
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib.core import limit_threads  # noqa: E402

limit_threads(1)
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchlib as K  # noqa: E402

warnings.filterwarnings("ignore")


def solve(Z, labels, kernel, solver):
    """Two-state fate entropy per cell from CellRank (kernel 'conn' or 'pt') with the given fate solver;
    terminal states from GPCCA macrostates, or geometric terminal cells if the macrostates do not map to A and B."""
    import anndata as ad
    import cellrank as cr
    import scanpy as sc

    labels = np.asarray(labels).astype(str)
    a = ad.AnnData(X=np.zeros((Z.shape[0], 1), dtype=np.float32), obsm={"X_rep": np.asarray(Z, dtype=np.float32)})
    a.obs_names = [f"c{i}" for i in range(Z.shape[0])]
    a.obs["label"] = pd.Categorical(labels)
    sc.pp.neighbors(a, n_neighbors=30, use_rep="X_rep", random_state=0)
    if kernel == "conn":
        k = cr.kernels.ConnectivityKernel(a).compute_transition_matrix()
    else:
        sc.tl.diffmap(a, random_state=0)
        a.uns["iroot"] = int(K.geometric_terminal_cells(np.asarray(Z), labels, n=1)["A"][0])
        sc.tl.dpt(a)
        k = cr.kernels.PseudotimeKernel(a, time_key="dpt_pseudotime").compute_transition_matrix(threshold_scheme="soft", frac_to_keep=0.3,
                                                                                               show_progress_bar=False)
    g = cr.estimators.GPCCA(k)
    g.compute_schur(n_components=10)
    g.compute_macrostates(n_states=2, cluster_key="label")
    names = list(g.macrostates.cat.categories)
    nA = [n for n in names if str(n).split("_")[0] == "A"]
    nB = [n for n in names if str(n).split("_")[0] == "B"]
    if len(nA) == 1 and len(nB) == 1:
        g.set_terminal_states(states=[nA[0], nB[0]], n_cells=30)
        cA, cB = nA[0], nB[0]
    else:
        g = cr.estimators.GPCCA(k)
        term = K.geometric_terminal_cells(np.asarray(Z), labels, n=30)
        g.set_terminal_states({"A": list(a.obs_names[term["A"]]), "B": list(a.obs_names[term["B"]])})
        cA, cB = "A", "B"
    g.compute_fate_probabilities(show_progress_bar=False, use_petsc=False, solver=solver, tol=1e-6)
    P = pd.DataFrame(np.asarray(g.fate_probabilities.X), columns=list(g.fate_probabilities.names))
    H, pB = K._entropy2(P[cA].to_numpy(), P[cB].to_numpy())
    return H


def main():
    ids = sys.argv[1].split(",")
    rows = []
    for ds in ids:
        cfg, r = ds.rsplit("_r", 1)
        ci = [K.cfg_name(i) for i in range(len(K.CONFIGS))].index(cfg)
        d, seed = K.make_dataset(ci, int(r))
        R = np.load(K.reps_path(ci, int(r)))
        S = dict(np.load(K.STEP / "sims/sets" / f"{ds}.npz"))
        res = json.loads((K.STEP / "sims/results" / f"{ds}.json").read_text())
        b3n = int(res["arms"]["B3"]["n_gateway"]) if res["arms"]["B3"]["gate1_pass"] else 0
        changed = False
        for kern in ("conn", "pt"):
            Hd = solve(R["pca_tr"], d.labels, kern, "direct")
            for rule, n in (("fixed", K.T1_FIXED_N), ("matched", b3n if b3n > 0 else K.T1_FIXED_N)):
                nm = f"T1{kern}_{rule}"
                top_d = K.top_cells(Hd, n)
                same_stored = bool(np.array_equal(np.sort(S[nm]), np.sort(top_d)))
                rows.append({"dataset": ds, "variant": nm, "stored_set_equals_direct": same_stored,
                             "jaccard_stored_vs_direct": len(set(S[nm]) & set(top_d)) / len(set(S[nm]) | set(top_d))})
                if not same_stored:
                    S[nm] = top_d
                    changed = True
        if changed:
            tmp = K.STEP / "sims/sets" / f"{ds}.tmp.npz"
            np.savez_compressed(tmp, **S)
            os.replace(tmp, K.STEP / "sims/sets" / f"{ds}.npz")
        print(ds, "replaced" if changed else "unchanged", flush=True)
    out = K.STEP / "t1_solver_audit.csv"
    old = pd.read_csv(out) if out.exists() else None
    new = pd.DataFrame(rows)
    (pd.concat([old, new]) if old is not None else new).to_csv(out, index=False)


if __name__ == "__main__":
    main()
