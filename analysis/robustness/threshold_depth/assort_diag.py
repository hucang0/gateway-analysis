#!/usr/bin/env python
"""Post hoc, descriptive diagnostic of the threshold and depth arms: for every arm and boundary, the size and label
assortativity (AUROC, one-sided p; interface-test alpha = 0.01) of the largest connected component of the contact set,
i.e. why the interface test passes or fails. Same functions and locked values (k = 30, m = 3, 200 permutations) as
the interface test (``_lib.core.score``).

  python assort_diag.py <design> [<design> ...]

Reads the latents of run_arms.py; writes/merges work_dir/threshold_depth/gate1_component_diagnostics.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import thresholdlib as L  # noqa: E402

L.limit(2)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _lib.core import score  # noqa: E402

rows = []
for DS in sys.argv[1:]:
    D = L.DESIGNS[DS]
    lab = L.labels(DS)
    for arm in ["reference"] + L.ARMS_BY_DESIGN[DS]:
        p = L.ARMS / DS / f"{arm}_latent.npz"
        if arm != "reference" and not p.exists():
            continue
        Z = L.frozen_latent(DS) if arm == "reference" else np.load(p)["Z"]
        idx, _ = score.knn_graph(Z, k=30, n_jobs=2)
        for a, b in D["pairs"]:
            pre = score.Gate1Precomputed(idx, lab, a, b, Z=Z, n_perm=200, seed=0)
            C = score.contact_mask(pre.c_a, pre.c_b, 3)
            comps = sorted(score.components_within(C, idx), key=len, reverse=True)
            u = score.ab_axis(Z, lab, a, b, exclude=C)
            big = comps[0] if comps else np.zeros(0, int)
            st = score.component_assortativity(Z, lab, big, a, b, u) if big.size else {}
            rows.append({"design": DS, "boundary": f"{a}|{b}", "arm": arm, "n_contact": int(C.sum()), "n_components": len(comps),
                         "largest_component": int(big.size), "assort_auroc": st.get("auroc"), "assort_p": st.get("p"),
                         "n_A_in_comp": st.get("n_A"), "n_B_in_comp": st.get("n_B")})
            print(rows[-1], flush=True)
out = L.STEP / "gate1_component_diagnostics.csv"
R = pd.DataFrame(rows)
if out.exists():
    old = pd.read_csv(out)
    R = pd.concat([old[~old.design.isin(sys.argv[1:])], R], ignore_index=True)
R.to_csv(out, index=False)
