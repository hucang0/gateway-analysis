#!/usr/bin/env python
"""Pancreatic endocrinogenesis: discovery at E15.5, gene-excluded replication at E14.5.

Discovery (E15.5, 3,696 cells, full depth)
  1. Interface test (locked profile) at the 8 E15.5 boundaries on the BMI-scVI representation, with the
     localization test (raw p; the paper adjusts across all boundaries that pass the interface test).
  2. Program test at the three boundaries shared with E14.5 (Ngn3 high EP|Pre-endocrine,
     Pre-endocrine|Alpha, Pre-endocrine|Beta): glmGamPoi with S and G2/M covariates and the
     tmm_groups offset; the bell and valley calls are the discovery genes, fixed before E14.5 is analysed.
Replication (E14.5, 5,385 cells, an independently sampled cohort)
  3. The union of the discovery genes is removed; HVGs (2,000), the BMI graph and BMI-scVI (lambda 1,000,
     seed 42) are computed on the E14.5 counts of the remaining genes; the interface test reselects the
     E14.5 gateway cells (gene-excluded replication sets).
  4. Each discovery gene is tested at E14.5 in its discovery direction (one-sided intersection-union p),
     BH over the discovery genes of each family (bell, valley, all); a gene replicates if q < 0.1; the
     rate is compared with 1,000 sets of genes matched on E15.5 mean expression and detection
     (10 x 10 bins).

Code names: the replication step is ``confirmation`` in file names and summary keys; the discovery
genes are ``frozen`` and replicated genes ``confirmed``.

Inputs (``data/download.py pancreas_e15 pancreas_e14``, then ``data/prepare_pancreas.py``):
``<data-dir>/prepared/pancreas_e15.h5ad`` and ``pancreas_e14.h5ad`` (``layers['counts']``, ``obs['clusters']``).

Representations. The discovery representation is the BMI-scVI latent of the paper, shipped in
``data/frozen/pancreas_e15.npz`` (``X_bmi_joint``) and used by default; ``--e15-latent`` overrides it
(``.npz`` with array ``Z`` or in the ``data/frozen`` format, ``.npy`` or an h5ad with
``obsm['X_bmi_joint']``), and ``--retrain-e15`` trains BMI-scVI on E15.5 instead, which can give a
different (equally valid) latent and then not exactly the paper's gene lists. The gene-excluded E14.5
representation of the paper is shipped in ``data/frozen/pancreas_e14.npz`` (``gene_excluded``, with the
excluded genes in ``gene_excluded_genes``); it is used when the discovery genes of this run are exactly
those genes, otherwise (or with ``--retrain-e14``) BMI-scVI is retrained on E14.5 without the discovery
genes. ``--no-frozen`` ignores ``data/frozen`` (then ``obsm['X_bmi_joint']`` of the E15.5 file is used
if present).

Expected key outputs (paper): E15.5 interface test: no interface at Ductal|Ngn3 low EP; 86 gateway cells
at Ngn3 high EP|Pre-endocrine, 159 and 162 at the alpha and beta exits. Bell genes replicated at
E14.5: 12/16 (Ngn3 high EP|Pre-endocrine, including Cck), 34/45 (Pre-endocrine|Alpha) and 3/3
(Pre-endocrine|Beta: Pam, Id2, Lrpprc).

Outputs (``--out-dir``): ``summary.json`` with ``e15_gate1`` (``n_gateway``, localization per E15.5
boundary), ``frozen_union`` (91 discovery genes), ``e14_gate1`` (gene-excluded replication sets),
``bell_confirmed`` (replicated / discovery bell genes per boundary, e.g. "12/16"),
``confirmed_bell_genes`` and ``confirmation`` (all families with the matched-gene null); tables
``e15_gate1.csv``, ``frozen_<pair>.csv``, ``confirmation_e15_to_e14.csv`` and ``confirmation_genes.csv``.

Runtime: about 3-4 min with the shipped latents (2 CPU threads, 2 R sessions, 4 GB RAM; no GPU needed);
``--retrain-e14`` or ``--retrain-e15`` adds about 1 min of BMI-scVI training on one CUDA GPU (CPU-only
training works but is slower). ``--quick`` uses 200 matched gene sets and, when it has to retrain, reuses
a gene-excluded latent cached by an earlier run in ``--out-dir``.

Usage:  python demos/04_pancreas_cross_stage.py --data-dir data --out-dir outputs/04_pancreas
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data-dir", default="data")
ap.add_argument("--out-dir", default="outputs/04_pancreas")
ap.add_argument("--e15", default=None, help="E15.5 h5ad (default <data-dir>/prepared/pancreas_e15.h5ad)")
ap.add_argument("--e14", default=None, help="E14.5 h5ad (default <data-dir>/prepared/pancreas_e14.h5ad)")
ap.add_argument("--e15-latent", default=None,
                help="frozen E15.5 latent file (default: X_bmi_joint of data/frozen/pancreas_e15.npz)")
ap.add_argument("--retrain-e15", action="store_true", help="train BMI-scVI on E15.5 instead of using the shipped latent")
ap.add_argument("--retrain-e14", action="store_true",
                help="retrain the gene-excluded E14.5 representation instead of using the shipped one")
ap.add_argument("--frozen-dir", default=None, help="folder with the shipped latents (default: data/frozen of the repository)")
ap.add_argument("--no-frozen", action="store_true", help="ignore the shipped latents in data/frozen")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--workers", type=int, default=2, help="parallel R sessions for glmGamPoi")
ap.add_argument("--seed", type=int, default=42, help="BMI-scVI training seed")
args = ap.parse_args()

from gateway import limit_threads  # noqa: E402

limit_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gateway import bmi_scvi, gate1, gate2, heldout, io, localization  # noqa: E402
from gateway.cellcycle import cell_cycle_scores  # noqa: E402
from gateway.config import section  # noqa: E402
import _frozen  # noqa: E402  (demos/_frozen.py)

E15_PAIRS = [("Ductal", "Ngn3 low EP"), ("Ngn3 low EP", "Ngn3 high EP"), ("Ngn3 high EP", "Pre-endocrine"),
             ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta"), ("Pre-endocrine", "Epsilon"), ("Alpha", "Epsilon"),
             ("Alpha", "Beta")]
SHARED = [("Ngn3 high EP", "Pre-endocrine"), ("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta")]
OUT = Path(args.out_dir)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tag(a, b):
    """File-name tag of a boundary."""
    return f"{a}__{b}".replace(" ", "_")


def gene_tests(X, var, labels, gateways: dict):
    """Program test (glmGamPoi, S/G2M covariates, tmm_groups offset) for several boundaries of one unit."""
    S, G2M, cc = cell_cycle_scores(X, var, seed=0)
    cov = gate2.covariates_frame(X, S=S, G2M=G2M)
    keys = [k for k, g in gateways.items() if g.size]
    groups = [gate2.make_groups(X.shape[0], gateways[k], labels, *k) for k in keys]
    called = gate2.gene_tests(X, var, cov, groups, gate2.DEConfig.locked(), n_workers=args.workers)
    return dict(zip(keys, called)), dict(zip(keys, groups)), cc


def main():
    """Discovery at E15.5, gene-excluded replication at E14.5, summary."""
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir)
    f15 = Path(args.e15) if args.e15 else data / "prepared/pancreas_e15.h5ad"
    f14 = Path(args.e14) if args.e14 else data / "prepared/pancreas_e14.h5ad"
    summary = {"inputs": {"e15": f15.name, "e14": f14.name, "e15_sha256": io.sha256(f15), "e14_sha256": io.sha256(f14)}}
    P = gate1.Gate1Params.locked()
    ship15 = _frozen.frozen_file("pancreas_e15", args.frozen_dir, args.no_frozen)
    ship14 = _frozen.frozen_file("pancreas_e14", args.frozen_dir, args.no_frozen)

    # ------------------------------------------------------------------ discovery: E15.5
    # order: --retrain-e15, --e15-latent, the shipped latent, obsm['X_bmi_joint'] of the input
    lab15 = io.read_obs_column(f15, "clusters")
    var15 = io.read_var_names(f15)
    X15 = io.read_counts(f15)
    if args.retrain_e15:
        log("training BMI-scVI on E15.5 (discovery representation)")
        tr = bmi_scvi.train_bmi_scvi(X15, var15, n_hvg=2000, lambda_bmi=section("bmi_scvi")["lambda_bmi"]["pancreas"],
                                     profile="small", seed=args.seed)
        Z15, rep15 = tr["Z"], "BMI-scVI retrained on E15.5"
    elif args.e15_latent:
        Z15 = _frozen.read_latent(args.e15_latent, io.read_obs_names(f15))
        rep15 = f"frozen BMI-scVI latent ({Path(args.e15_latent).name})"
    elif ship15 is not None:
        Z15, rep15 = _frozen.read_frozen(ship15, "X_bmi_joint", io.read_obs_names(f15)), f"frozen BMI-scVI latent ({ship15.name}, shipped)"
    elif io.has_obsm(f15, "X_bmi_joint"):
        Z15, rep15 = io.read_obsm(f15, "X_bmi_joint").astype(np.float32), "frozen BMI-scVI latent (obsm X_bmi_joint)"
    else:
        sys.exit("no frozen E15.5 latent found (data/frozen/pancreas_e15.npz): pass --e15-latent or --retrain-e15")
    summary["e15_representation"] = rep15
    log(f"E15.5 representation: {rep15}")
    # 1. Interface test and localization test at the eight E15.5 boundaries
    idx15, dist15 = gate1.knn_graph(Z15, k=P.k, n_jobs=args.threads)
    rows = []
    g15 = {}
    for a, b in E15_PAIRS:
        r = gate1.gate1(lab15, a, b, Z=Z15, params=P, idx=idx15, dist=dist15, seed=0)
        g15[(a, b)] = r
        row = {"pair": f"{a}|{b}", "passed": r.passed, "J": r.coherence["J"], "n_contact": r.n_contact,
               "n_gateway": r.n_gateway, "third_state_flag": r.flagged}
        if r.passed:
            loc = localization.localization_test(idx15, lab15, a, b, seed=7000 + len(rows))
            row.update(contact_ratio=loc["contact_ratio"], localization_p=loc["p"], localization_null_q05=loc["null_q05"])
        rows.append(row)
        log(f"E15.5 {a}|{b}: passed={r.passed} gateway={r.n_gateway}")
    pd.DataFrame(rows).to_csv(OUT / "e15_gate1.csv", index=False)
    summary["e15_gate1"] = rows

    # 2. Program test at the three shared boundaries -> discovery genes
    called15, groups15, cc15 = gene_tests(X15, var15, lab15, {k: g15[k].gateway_cells for k in SHARED})
    frozen, bins = {}, {}
    for k in SHARED:
        if k not in called15:  # possible with a retrained or user latent: no E15.5 gateway cells, nothing to test
            log(f"E15.5 {k[0]}|{k[1]}: no gateway cells; no discovery genes")
            continue
        c = called15[k]
        c.to_csv(OUT / f"e15_genetest_{tag(*k)}.csv.gz", index=False)
        frozen[k] = gate2.frozen_lists(c)
        frozen[k].to_csv(OUT / f"frozen_{tag(*k)}.csv", index=False)
        # E15.5 expression bins of the tested genes, for the matched-gene null at E14.5
        cells = np.flatnonzero(groups15[k] != "")
        bins[k] = heldout.expression_bins(X15[cells], var15, c["gene"].to_numpy())
        log(f"E15.5 {k[0]}|{k[1]}: {int(c['bell'].sum())} bell, {int(c['valley'].sum())} valley frozen "
            f"(covariates: {c.attrs.get('covariates_used')})")
    del X15

    # ------------------------------------------------------------------ replication: E14.5
    lab14 = io.read_obs_column(f14, "clusters")
    var14 = io.read_var_names(f14)
    X14 = io.read_counts(f14)
    # 3. Gene-excluded E14.5 representation (discovery genes U removed): the shipped latent if it excludes
    # exactly U, in --quick a latent cached in --out-dir by an earlier run with the same U, otherwise retraining
    U = sorted(set().union(*[set(f["gene"]) for f in frozen.values()]))
    summary["frozen_union"] = {"n": len(U), "n_present_e14": int(np.isin(U, var14).sum())}
    log(f"E14.5: {X14.shape[0]} cells; {len(U)} frozen genes removed ({summary['frozen_union']['n_present_e14']} present)")
    cache = OUT / "e14_gene_excluded_latent.npz"
    names14 = io.read_obs_names(f14)
    use_ship = False
    if ship14 is not None and not args.retrain_e14 and _frozen.has_key(ship14, "gene_excluded"):
        U_ship = set(_frozen.read_array(ship14, "gene_excluded_genes").astype(str))
        use_ship = U_ship == set(U)
        if not use_ship:
            log(f"{ship14.name}: the shipped gene-excluded latent excludes {len(U_ship)} other genes; retraining")
    if use_ship:
        Z14 = _frozen.read_frozen(ship14, "gene_excluded", names14)
        summary["e14_representation"] = f"gene-excluded BMI-scVI latent ({ship14.name}, shipped)"
    elif args.quick and cache.exists() and set(np.load(cache)["U"].astype(str)) == set(U):
        Z14 = np.load(cache)["Z"]
        summary["e14_representation"] = "cached gene-excluded BMI-scVI latent"
    else:
        t0 = time.time()
        tr = bmi_scvi.train_bmi_scvi(X14, var14, n_hvg=2000, lambda_bmi=section("bmi_scvi")["lambda_bmi"]["pancreas"],
                                     profile="small", seed=args.seed, exclude_genes=U)
        Z14 = tr["Z"]
        np.savez_compressed(cache, Z=Z14, hvg=tr["hvg"], U=np.array(U))
        summary["e14_representation"] = "BMI-scVI retrained on E14.5 without the frozen genes"
        summary["e14_training"] = {"epochs": tr["epochs"], "graph": tr["graph_report"], "seconds": round(time.time() - t0, 1),
                                   "hvg_overlap_with_frozen": int(np.isin(tr["hvg"], U).sum())}
        log(f"retrained: {tr['epochs']} epochs, {summary['e14_training']['seconds']} s")
    log(f"E14.5 representation: {summary['e14_representation']}")
    # the interface test reselects the E14.5 gateway cells on the gene-excluded representation
    idx14, dist14 = gate1.knn_graph(Z14, k=P.k, n_jobs=args.threads)
    g14 = {k: gate1.gate1(lab14, *k, Z=Z14, params=P, idx=idx14, dist=dist14, seed=0) for k in SHARED}
    summary["e14_gate1"] = [{"pair": f"{a}|{b}", "passed": g14[(a, b)].passed, "n_gateway": g14[(a, b)].n_gateway}
                            for a, b in SHARED]
    Zf = None  # agreement with the full-gene E14.5 latent, when present (diagnostic only)
    if ship14 is not None and _frozen.has_key(ship14, "X_bmi_joint"):
        Zf = _frozen.read_frozen(ship14, "X_bmi_joint", names14)
    elif io.has_obsm(f14, "X_bmi_joint"):
        Zf = io.read_obsm(f14, "X_bmi_joint").astype(np.float32)
    if Zf is not None:
        gf = gate1.gate1_pairs(lab14, SHARED, Zf, P, n_jobs=args.threads)
        for row, k in zip(summary["e14_gate1"], SHARED):
            a_, b_ = g14[k].gateway_cells, gf[k].gateway_cells
            u = np.union1d(a_, b_).size
            row["jaccard_vs_full_gene_latent"] = float(np.intersect1d(a_, b_).size / u) if u else None
    for row in summary["e14_gate1"]:
        log(f"E14.5 {row['pair']}: passed={row['passed']} gateway={row['n_gateway']}")
    # 4. Program test at E14.5 and replication of the discovery genes against the matched-gene null
    called14, _, cc14 = gene_tests(X14, var14, lab14, {k: g14[k].gateway_cells for k in SHARED if g14[k].passed})
    n_sets = 200 if args.quick else section("confirmation")["n_matched_sets"]
    res_rows, genes_out = [], []
    for i, k in enumerate(SHARED):
        if k not in frozen:
            res_rows.append({"pair": f"{k[0]}|{k[1]}", "note": "no E15.5 gateway cells, so no discovery genes"})
            continue
        if k not in called14:
            res_rows.append({"pair": f"{k[0]}|{k[1]}", "note": "interface test found no E14.5 interface"})
            continue
        called14[k].to_csv(OUT / f"e14_genetest_{tag(*k)}.csv.gz", index=False)
        summ, genes = heldout.confirm_frozen(frozen[k], called14[k], bins[k], seed=11100 + i, n_sets=n_sets)
        for r in summ.to_dict("records"):
            res_rows.append({"pair": f"{k[0]}|{k[1]}", **r})
        genes_out.append(genes.assign(pair=f"{k[0]}|{k[1]}"))
    R = pd.DataFrame(res_rows)
    R.to_csv(OUT / "confirmation_e15_to_e14.csv", index=False)
    G = pd.concat(genes_out, ignore_index=True) if genes_out else pd.DataFrame()
    G.to_csv(OUT / "confirmation_genes.csv", index=False)
    summary["confirmation"] = R.to_dict("records")
    bell = R[R["family"] == "bell"] if "family" in R else R.iloc[0:0]
    summary["bell_confirmed"] = {r["pair"]: f"{int(r['confirmed'])}/{int(r['K'])}" for r in bell.to_dict("records") if r.get("K")}
    summary["confirmed_bell_genes"] = {p: sorted(g.loc[(g["direction"] == "bell") & g["confirmed"], "gene"].tolist())
                                       for p, g in G.groupby("pair")} if len(G) else {}
    summary["cell_cycle_genes"] = {"e15": cc15, "e14": cc14}
    summary["runtime_s"] = round(time.time() - t_start, 1)
    io.write_json(OUT / "summary.json", summary)
    print("\nDiscovery bell genes (E15.5) replicated at E14.5:")
    for p, v in summary["bell_confirmed"].items():
        print(f"  {p}: {v}")
    print(f"[{summary['runtime_s']} s] summary: {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
