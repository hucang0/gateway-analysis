#!/usr/bin/env python
"""Arms of the controlled graph comparison under the locked interface test (Extended Data Fig. 5,
figS4_graph_comparison.py).

  python v2_gate_eval.py sims [--regimes P1 ED REV] [--reps 0 1 ... 9] [--no-gene-test]
  python v2_gate_eval.py real

Simulations: locked interface test (config/gate1_locked.yaml) on each arm latent saved by run_sims.py,
precision/recall/F1 of the gateway cells against the true transition cells; where the interface test passes,
the program test (_lib/core/de.gene_test: glmGamPoi quasi-likelihood F test, intersection-union test against both
flanks, BH) on an independent NB redraw of all cells from the same means, so the tested counts are not those
that selected the cells. Peak genes are the true bell genes and trough genes the true valley genes.
Real data: locked interface test only (no held-out fold exists for these latents).

'v2' in the file name and in the output folder v2gates/ marks the two-stage workflow of the paper (interface test,
then program test), as distinct from the top-percentile procedure of the original analysis.

Outputs (work_dir/graph_comparison/v2gates/): sim_<regime>_rep<r>.json, real_gate1.csv, real_gate1_jaccard.csv,
real_cache/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as PATHS  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import graph_arms as K  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["sims", "real"])
ap.add_argument("--regimes", nargs="*", default=["P1", "ED", "REV"])
ap.add_argument("--reps", type=int, nargs="*", default=list(range(10)))
ap.add_argument("--no-gene-test", action="store_true")
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
K.set_threads(args.threads)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from _lib.core import de, score  # noqa: E402

P = score.Gate1Params.from_yaml(PATHS.CONFIG / "gate1_locked.yaml")
OUT = K.STEP / "v2gates"
OUT.mkdir(exist_ok=True)
ARMS = ["PCA", "scVI", "BMI", "BMI_tau1", "MSE", "Pearson"]


def sims():
    """Interface test and, unless --no-gene-test, program test for every simulated replicate with all arm latents."""
    import simgen

    levels = yaml.safe_load((K.STEP / "sim_levels.yaml").read_text())
    for reg in args.regimes:
        for r in args.reps:
            out = OUT / f"sim_{reg}_rep{r}.json"
            if out.exists():
                continue
            if not all((K.STEP / "latents" / f"sim_{reg}" / f"rep{r}_{a}.npz").exists() for a in ARMS):
                continue
            Y, obs, var, mean = simgen.simulate(reg, 7000 + r, levels, return_mean=True)
            labels = obs["label"].to_numpy()
            truth = obs["is_transition"].to_numpy()
            T = np.flatnonzero(truth)
            Ytest = None
            res = {"regime": reg, "rep": r, "arms": {}}
            for a in ARMS:
                Z = np.load(K.STEP / "latents" / f"sim_{reg}" / f"rep{r}_{a}.npz")["Z"]
                g = score.gate1(labels, "A", "B", P, Z=Z, seed=0, n_jobs=args.threads, with_ranking=False)
                G = g.gateway_cells
                tp = int(np.isin(G, T).sum())
                prec = tp / G.size if G.size else float("nan")
                rec = tp / T.size
                f1 = 2 * tp / (G.size + T.size) if g.passed else 0.0  # a failed interface test counts as F1 = 0
                row = dict(passed=g.passed, coherence_pass=g.coherence_pass, J=g.coherence.get("J"),
                           n_contact=g.n_contact, n_gateway=int(G.size), n_components=len(g.components),
                           flagged=g.flagged, tp=tp, precision=prec, recall=rec, f1=f1,
                           n_candidate=int(g.candidate_cells.size),
                           candidate_tp=int(np.isin(g.candidate_cells, T).sum()))
                if g.passed and not args.no_gene_test:
                    if Ytest is None:  # one held-out redraw per replicate, shared by all arms
                        Ytest = simgen.heldout_counts(mean, 7000 + r + 1_000_000)
                    groups = de.make_groups(Y.shape[0], G, labels, "A", "B")
                    cov = de.covariates_frame(Ytest)
                    called = de.gene_test(Ytest, var.index.to_numpy(), groups, cov)
                    gt = var["type"].reindex(called["gene"]).to_numpy() if "gene" in called else var["type"].to_numpy()
                    bell = called["bell"].to_numpy().astype(bool)
                    valley = called["valley"].to_numpy().astype(bool)
                    prog = (gt == "peak") | (gt == "trough")
                    n_calls = int(bell.sum() + valley.sum())
                    # false calls: bell genes that are not peak genes, valley genes that are not trough genes;
                    # recalls divide by the 50 peak and 50 trough genes of simgen
                    false = int((bell & (gt != "peak")).sum() + (valley & (gt != "trough")).sum())
                    row.update(gene_test=True, T=int(called.attrs.get("T", n_calls)), n_bell=int(bell.sum()), n_valley=int(valley.sum()),
                               peak_recall=float((bell & (gt == "peak")).sum() / 50), trough_recall=float((valley & (gt == "trough")).sum() / 50),
                               false_calls=false, emp_fdr=float(false / n_calls) if n_calls else float("nan"),
                               de_seconds=float(called.attrs.get("fit_seconds", np.nan)))
                res["arms"][a] = row
                print(reg, r, a, {k: row[k] for k in ("passed", "n_gateway", "precision", "recall") }, row.get("peak_recall"), flush=True)
            out.write_text(json.dumps(res, indent=2, default=float))


def real():
    """Locked interface test on every real-data latent (latents/<dataset>/<arm>_seed<s>.npz) and the pairwise Jaccard
    of the gateway sets."""
    rows, gw = [], {}
    for ds, A, B in (("wot_serum", "MET", "IPS"), ("gastrulation_aps_de", "Anterior Primitive Streak", "Def. endoderm")):
        op = K.STEP / "real" / f"{ds}_obs.csv.gz"
        if not op.exists():
            print("missing obs table for", ds)
            continue
        labels = pd.read_csv(op, index_col=0)["label"].astype(str).to_numpy()
        for p in sorted((K.STEP / "latents" / ds).glob("*_seed*.npz")):
            arm, seed = p.stem.rsplit("_seed", 1)
            cache = OUT / "real_cache" / f"{ds}_{arm}_seed{seed}.json"
            cache.parent.mkdir(exist_ok=True)
            if cache.exists():
                c = json.loads(cache.read_text())
                rows.append(c["row"])
                gw[(ds, arm, int(seed))] = set(c["gateway"])
                continue
            Z = np.load(p)["Z"]
            kidx, kdist = K.gpu_knn(Z, P.k)
            g = score.gate1(labels, A, B, P, Z=Z, idx=kidx.astype(np.int32), dist=kdist, seed=0, n_jobs=args.threads, with_ranking=False)
            comp = g.components_table()
            row = dict(dataset=ds, arm=arm, seed=int(seed), **g.summary(),
                       assort_p=";".join(f"{x:.3g}" for x in comp["assort_p"]) if len(comp) else "",
                       component_sizes=";".join(map(str, comp["size"])) if len(comp) else "",
                       top_third=";".join(map(str, comp["top_third_label"])) if len(comp) else "")
            row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            rows.append(row)
            gw[(ds, arm, int(seed))] = set(g.gateway_cells.tolist())
            cache.write_text(json.dumps({"row": row, "gateway": sorted(int(x) for x in g.gateway_cells)}, default=float))
            print(rows[-1]["dataset"], arm, seed, rows[-1]["passed"], rows[-1]["n_gateway"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "real_gate1.csv", index=False)

    def jac(a, b):
        return len(a & b) / len(a | b) if (a | b) else float("nan")

    jr = []
    for (ds, arm, s), S in gw.items():
        for (ds2, arm2, s2), S2 in gw.items():
            if ds2 == ds and (arm2, s2) > (arm, s):
                jr.append(dict(dataset=ds, arm1=arm, seed1=s, arm2=arm2, seed2=s2, jaccard_gateway=jac(S, S2)))
    pd.DataFrame(jr).to_csv(OUT / "real_gate1_jaccard.csv", index=False)


if args.what == "sims":
    sims()
else:
    real()
