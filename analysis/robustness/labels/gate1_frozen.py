"""Label sensitivity, step 1 of 4: every label perturbation through the locked interface test on the full-depth
BMI-scVI latent of the original analysis (``obsm['X_bmi_joint']``; Extended Data Fig. 16, interface-test panels).
Run order and the perturbations are described in common.py.

    python gate1_frozen.py          # no arguments; all four focal boundaries

Inputs: the archive embeddings of wot_serum, pancreas and gastrulation (config/datasets.json), the locked profile
config/gate1_locked.yaml. The unperturbed gateway-cell counts must equal those of gate1_calibration
(common.EXPECTED_N_GATEWAY), otherwise the script stops.

Outputs (work_dir/labels): gate1_frozen_runs.csv (one row per run: decision, coherence, contact and gateway counts,
Jaccard index with the unperturbed gateway set), gate1_frozen_cells.npz (gateway cells per run, key
``rep|boundary|perturbation|level|seed``) and gate1_frozen_omega.csv (size of Omega and histogram of min(c_A, c_B) = 30 s0 over Omega).
"frozen" in the file names refers to this fixed full-depth latent.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import perturb as PT  # noqa: E402


def run_boundary(bi: int, fb: dict, rep: C.Rep, labels: np.ndarray, rep_name: str, out_cells: dict, leiden_extra: bool = True):
    """All perturbation runs of one focal boundary on one representation.

    ``bi``: index of the boundary in common.FOCAL (part of the seed scheme). Per level and seed: uniform flip,
    neighbour majority (same drawn cells) and ranked flip; then Leiden relabelling (resolution 1 with seeds 0-9 and
    resolutions 0.5 and 2 with seed 0 if ``leiden_extra``, else resolution 1, seed 0). Gateway cells of every run
    are added to ``out_cells``. Returns (rows, Omega, s0)."""
    a, b = fb["a"], fb["b"]
    P = C.locked_params()
    rows = []
    t0 = time.time()
    base = C.run_gate1(rep, labels, a, b, P)
    G0 = base.gateway_cells
    out_cells[f"{rep_name}|{fb['id']}|none|0|0"] = G0
    omega, c_a, c_b, s0 = PT.boundary_zone(rep.idx, labels, a, b)
    meta = dict(rep=rep_name, boundary=fb["id"], dataset=fb["dataset"], a=a, b=b, n_A=int((labels == a).sum()), n_B=int((labels == b).sum()), n_omega=int(omega.size))
    rows.append({**meta, "perturbation": "none", "level": 0.0, "seed": 0, "n_relabeled": 0, "n_changed": 0, **C.gate1_row(base, G0)})
    for li, x in enumerate(C.LEVELS):
        for s in C.SEEDS:
            sel = PT.select_uniform(omega, x, PT._rng(bi, li, s))
            for kind in ("flip", "majority"):
                lab = PT.flip(labels, sel, a, b) if kind == "flip" else PT.majority(labels, sel, c_a, c_b, a, b)
                res = C.run_gate1(rep, lab, a, b, P)
                out_cells[f"{rep_name}|{fb['id']}|{kind}|{x}|{s}"] = res.gateway_cells
                rows.append({**meta, "perturbation": kind, "level": x, "seed": s, "n_relabeled": int(sel.size), "n_changed": int((lab != labels).sum()), **C.gate1_row(res, G0)})
            sel_r = PT.select_ranked(omega, s0, x, PT._rng(bi, li, s, offset=1))
            lab = PT.flip(labels, sel_r, a, b)
            res = C.run_gate1(rep, lab, a, b, P)
            out_cells[f"{rep_name}|{fb['id']}|ranked_flip|{x}|{s}"] = res.gateway_cells
            rows.append({**meta, "perturbation": "ranked_flip", "level": x, "seed": s, "n_relabeled": int(sel_r.size), "n_changed": int((lab != labels).sum()), **C.gate1_row(res, G0)})
    leiden_runs = [(1.0, s) for s in (range(10) if leiden_extra else [0])] + ([(0.5, 0), (2.0, 0)] if leiden_extra else [])
    for res_, s in leiden_runs:
        lab, info = PT.leiden_relabel(rep.Z, labels, a, b, resolution=res_, seed=s)
        res = C.run_gate1(rep, lab, a, b, P)
        kind = f"leiden_r{res_:g}"
        out_cells[f"{rep_name}|{fb['id']}|{kind}|{res_}|{s}"] = res.gateway_cells
        rows.append({**meta, "perturbation": kind, "level": res_, "seed": s, "n_relabeled": info["n_changed"], "n_changed": info["n_changed"], "leiden_n_clusters": info["n_clusters"], "leiden_frac_changed": info["frac_changed"], **C.gate1_row(res, G0)})
    print(f"[{rep_name}] {fb['id']}: base n_gw={base.n_gateway} |Omega|={omega.size} ({time.time() - t0:.0f}s)", flush=True)
    return rows, omega, s0


def main():
    """Run the four focal boundaries and write the three output tables."""
    out = C.STEP_LABELS
    out.mkdir(parents=True, exist_ok=True)
    rows, cells, om_rows = [], {}, []
    loaded = {}
    for bi, fb in enumerate(C.FOCAL):
        ds = fb["dataset"]
        if ds not in loaded:
            Z, labels = C.load_frozen(ds)
            loaded = {ds: (C.make_rep("frozen", Z, 30), labels)}  # keep one atlas in memory at a time
        rep, labels = loaded[ds]
        r, omega, s0 = run_boundary(bi, fb, rep, labels, "frozen", cells)
        n0 = r[0]["n_gateway"]
        exp = C.EXPECTED_N_GATEWAY[fb["id"]]
        if n0 != exp:
            raise SystemExit(f"unperturbed {fb['id']} gives {n0} gateway cells, expected {exp} (boundaries27.csv)")
        rows += r
        om_rows.append({"boundary": fb["id"], "n_omega": int(omega.size), "s0_hist": np.bincount((s0[omega] * 30).round().astype(int), minlength=16).tolist()})
    df = pd.DataFrame(rows)
    df.to_csv(out / "gate1_frozen_runs.csv", index=False)
    np.savez_compressed(out / "gate1_frozen_cells.npz", **{k: np.asarray(v, dtype=np.int64) for k, v in cells.items()})
    pd.DataFrame(om_rows).to_csv(out / "gate1_frozen_omega.csv", index=False)
    print(df.groupby(["boundary", "perturbation", "level"])[["passed", "n_gateway", "jaccard_gw"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
