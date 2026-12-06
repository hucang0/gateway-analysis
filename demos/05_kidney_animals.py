#!/usr/bin/env python
"""Kidney injury (Kirita et al. 2020): discovery and replication in different animals.

Design (strict animal split within each time point)
  * Discovery unit: the animals of replicates 2 and 3 at each of the six time points (12 animals,
    46,109 nuclei). Replication unit: the replicate-1 animal of each time point (6 animals, 80,469
    nuclei; animals sequenced in two libraries keep both libraries together).
  1. Discovery representation: BMI-scVI trained on the discovery animals only (4,000 batch-aware
     seurat_v3 HVGs with batch = library, BMI graph on all genes, lambda_BMI = 100, atlas profile,
     seed 42); the replication nuclei are projected with its encoder (used by the boundary-level test).
  2. Discovery interface test (locked profile) at seven boundaries; program test on the discovery counts
     (glmGamPoi, S and G2/M scores and library as covariates, tmm_groups offset, intersection-union
     test, BH, |log2 FC| >= 0.5) -> discovery genes (the bell and valley lists, fixed before the
     replication unit is analysed).
  3. Gene-excluded representation: BMI-scVI retrained on the discovery animals without the union of
     the discovery genes; the replication animals are projected with its encoder; the interface test
     reselects the gateway cells among the replication nuclei (gene-excluded replication sets).
  4. Each discovery gene is tested on the replication counts in its discovery direction (one-sided
     intersection-union p), BH over the discovery genes of each family (bell, valley, all); a gene
     replicates if q < 0.1; the rate is compared with 1,000 sets of genes matched on discovery mean
     expression and detection (10 x 10 bins).
  5. Optional (``--boundary-test``): held-out boundary-level test. T = number of discovery calls of
     the fixed-overdispersion score test that replicate in the score test of the replication unit (the
     gateway set of each unit capped at 500 cells); null: depth-matched pseudo-boundaries cut by one hyperplane
     in the discovery representation through homogeneous populations (MTAL, EC1, CTAL2, DTL-ATL, CNT)
     of both units; raw p per boundary (the paper adjusts across all boundaries that pass the interface
     test).

Code names: the replication unit is ``confirmation`` in stage names, options, file names and summary
keys; the discovery genes are ``frozen`` and replicated genes ``confirmed``.

Input: ``<data-dir>/prepared/kidney.h5ad`` (``data/download.py kidney``, then ``data/prepare_kidney.py``):
``layers['counts']``, ``obs['cell_type']``, ``obs['sample']``, ``obs['Replicates']``.

Expected key outputs: discovery gateway cells (values of the analysis record; the paper does not report
them) PTS3|NewPT1 2,161; PTS2|PTS1 5,356; PTS2|NewPT1 no interface (J = 0.48); PTS1|NewPT1 2,578;
PTS2|NewPT2 2,992; PC1|PC2 1,683; DCT|DCT-CNT 1,001. Paper values: discovery lists 25 + 4, 9, -, 22 + 5,
1, 3, 0 (bell + valley, same order); 61 distinct discovery genes. Bell genes replicated 22/25
(PTS3|NewPT1), 8/9 (PTS2|PTS1), 22/22 (PTS1|NewPT1), above the matched-gene 99th percentile; PC1|PC2 1/3
(not above). The demo trains both representations; on other hardware or library versions a retrained
representation can differ from the paper's latent in detail, so set sizes and lists can differ
somewhat. ``--frozen-latents`` uses the discovery and gene-excluded latents of the paper shipped in
``data/frozen/kidney.npz`` instead (no GPU needed), which gives the paper's sets and counts.

Outputs (``--out-dir``): ``summary_<stage>.json`` with ``discovery_gateway``, ``discovery_gate1_passed``,
``frozen_bell_valley`` (discovery bell and valley genes per boundary), ``n_frozen_union`` (61),
``confirmation_gateway`` (gene-excluded replication sets), ``confirmed_bell`` (replicated / discovery
bell genes, e.g. "22/25"), ``bell_above_matched_null_q99`` and, with ``--boundary-test``,
``boundary_p``; tables ``discovery_gate1.csv``, ``frozen_<pair>.csv``, ``replication.csv``,
``replication_genes.csv`` and ``boundary_test.csv``; trained latents in ``latents/``.

Runtime and hardware: full run (both representations trained) about 1.5 h with one CUDA GPU, one CPU
thread and two R sessions (``--threads 1 --workers 2``; measured 1 h 25 min, peak RAM 21 GB); BMI graph
30 s and BMI-scVI training 2.5 min per representation on a workstation GPU, the glmGamPoi fits take the
rest (with one R session, ``--workers 1``: discovery fits 41 min, replication fits about 1.5 h).
``--frozen-latents``: no training and no GPU when the shipped latents fit the run (see below).
``--boundary-test`` adds many CPU hours (999 pseudo-boundaries per boundary). ``--quick`` takes the
latents from ``--discovery-latent`` / ``--confirmation-latent``, from a cache written by an earlier run
in ``--out-dir``, from ``data/frozen/kidney.npz``, or else from ``obsm['X_bmi_joint']`` of the input if
it has one (a smoke run without the strict information flow; the file of data/prepare_kidney.py has
none); only when none of these is available does it train. It uses 200 matched gene sets. The shipped
gene-excluded latent is used only if the discovery genes of the run are exactly the genes it excludes.

Latent files (npz): ``disc_idx``, ``conf_idx`` (row indices into the input), ``Z_disc`` (discovery
nuclei) and ``Z_conf`` (replication nuclei projected), optionally ``hvg`` and ``U`` (excluded genes).

Usage:  python demos/05_kidney_animals.py --data-dir data --out-dir outputs/05_kidney [--stage all] [--quick | --frozen-latents]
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
ap.add_argument("--out-dir", default="outputs/05_kidney")
ap.add_argument("--input", default=None, help="kidney h5ad (default <data-dir>/prepared/kidney.h5ad)")
ap.add_argument("--stage", choices=["discovery", "confirmation", "boundary", "all"], default="all")
ap.add_argument("--discovery-latent", default=None, help="npz with the discovery representation (skips training)")
ap.add_argument("--confirmation-latent", default=None, help="npz with the gene-excluded representation (skips training)")
ap.add_argument("--frozen-latents", action="store_true",
                help="use the discovery and gene-excluded latents of the paper shipped in data/frozen/kidney.npz "
                     "instead of training them (tried by default in --quick)")
ap.add_argument("--frozen-dir", default=None, help="folder with the shipped latents (default: data/frozen of the repository)")
ap.add_argument("--no-frozen", action="store_true", help="ignore the shipped latents in data/frozen")
ap.add_argument("--boundary-test", action="store_true", help="run the held-out boundary-level test (stage all)")
ap.add_argument("--n-null", type=int, default=999)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--gate1-only", action="store_true", help="discovery stage: stop after the interface-test calls")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--workers", type=int, default=2, help="parallel R sessions for glmGamPoi")
ap.add_argument("--seed", type=int, default=42, help="BMI-scVI training seed")
args = ap.parse_args()

from gateway import limit_threads  # noqa: E402

limit_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gateway import bmi_scvi, gate1, gate2, heldout, io, nulls  # noqa: E402
from gateway.cellcycle import cell_cycle_scores  # noqa: E402
from gateway.config import section  # noqa: E402
from gateway.stats import bh  # noqa: E402
import _frozen  # noqa: E402  (demos/_frozen.py)

LABEL = "cell_type"
PAIRS = [("PTS3", "NewPT1"), ("PTS2", "PTS1"), ("PTS2", "NewPT1"), ("PTS1", "NewPT1"), ("PTS2", "NewPT2"), ("PC1", "PC2"),
         ("DCT", "DCT-CNT")]
NULL_POPS = ["MTAL", "EC1", "CTAL2", "DTL-ATL", "CNT"]
T_CAP = 500
N_HVG, LAMBDA = 4000, section("bmi_scvi")["lambda_bmi"]["kidney"]
OUT = Path(args.out_dir)
LAT = OUT / "latents"
INPUT = Path(args.input) if args.input else Path(args.data_dir) / "prepared" / "kidney.h5ad"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tag(a, b):
    """File-name tag of a boundary."""
    return f"{a}__{b}".replace(" ", "_").replace("/", "-")


def meta():
    """Cell-type labels, library, replication-unit flag (replicate-1 animals) and gene names of the input."""
    labels = io.read_obs_column(INPUT, LABEL).astype(str)
    sample = io.read_obs_column(INPUT, "sample").astype(str)
    rep = io.read_obs_column(INPUT, "Replicates").astype(str)
    conf = np.char.startswith(rep, "1")
    return labels, sample, conf, io.read_var_names(INPUT)


# ----------------------------------------------------------------------------- representations
def _load_latent(path):
    """All arrays of a latent npz (format in the module docstring)."""
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def train_and_project(Xd, var, sample_d, conf_idx, exclude=()):
    """BMI-scVI on discovery nuclei (genes in ``exclude`` removed first); replication nuclei projected."""
    tr = bmi_scvi.train_bmi_scvi(Xd, var, n_hvg=N_HVG, lambda_bmi=LAMBDA, profile="atlas", seed=args.seed, batch=sample_d,
                                 exclude_genes=exclude, return_model=True)
    model = tr.pop("model")
    pos = {g: j for j, g in enumerate(var)}
    hcols = np.array([pos[g] for g in tr["hvg"]])
    Zc = bmi_scvi.encode(model, io.read_counts(INPUT, conf_idx, genes=hcols), tr["hvg"])
    log(f"BMI-scVI: {tr['epochs']} epochs ({tr['fit_seconds']} s), graph {tr['graph_seconds']} s, "
        f"{tr['graph_report']['n_genes_kept']} BMI genes")
    return tr["Z"], Zc, tr


def _shipped(kind, disc_idx, conf_idx, U):
    """Discovery or gene-excluded representation of the paper from data/frozen/kidney.npz; None if the
    file is absent or does not fit this run (other cells, split or excluded genes)."""
    f = _frozen.frozen_file("kidney", args.frozen_dir, args.no_frozen)
    if f is None:
        return None
    R, why = _frozen.heldout_representation(f, "discovery" if kind == "discovery" else "gene_excluded", io.read_obs_names(INPUT),
                                            disc_idx, conf_idx, U=U if kind == "confirmation" else None)
    if R is None:
        log(f"{kind} representation: shipped latent not used ({why})")
        return None
    log(f"{kind} representation: shipped {why}")
    return {**R, "source": f"shipped {why}"}


def representation(kind, labels, sample, conf, var, U=()):
    """kind 'discovery' or 'confirmation' (gene-excluded, discovery genes ``U`` removed) ->
    dict(disc_idx, conf_idx, Z_disc, Z_conf, source).

    Order: --discovery-latent / --confirmation-latent; the shipped latent with --frozen-latents; a latent
    cached in --out-dir; in --quick the shipped latent, then obsm['X_bmi_joint']; otherwise training."""
    disc_idx, conf_idx = np.flatnonzero(~conf), np.flatnonzero(conf)
    given = args.discovery_latent if kind == "discovery" else args.confirmation_latent
    cache = LAT / f"{kind}_rep.npz"
    if args.frozen_latents and not given:
        R = _shipped(kind, disc_idx, conf_idx, U)
        if R is not None:
            return R
    for path, src in ((given, "given"), (cache if cache.exists() else None, "cached")):
        if path:
            L = _load_latent(path)
            assert np.array_equal(L["disc_idx"], disc_idx) and np.array_equal(L["conf_idx"], conf_idx), "latent rows differ"
            log(f"{kind} representation: {src} ({Path(path).name})")
            return {**L, "source": src}
    if args.quick and not args.frozen_latents:
        R = _shipped(kind, disc_idx, conf_idx, U)
        if R is not None:
            return R
    if args.quick and io.has_obsm(INPUT, "X_bmi_joint"):
        Z = io.read_obsm(INPUT, "X_bmi_joint").astype(np.float32)
        log(f"{kind} representation: obsm['X_bmi_joint'] (quick smoke run; trained on all animals and genes)")
        return {"disc_idx": disc_idx, "conf_idx": conf_idx, "Z_disc": Z[disc_idx], "Z_conf": Z[conf_idx], "source": "X_bmi_joint"}
    log(f"training the {kind} representation ({len(U)} genes excluded)")
    Xd = io.read_counts(INPUT, disc_idx)
    Zd, Zc, tr = train_and_project(Xd, var, sample[disc_idx], conf_idx, exclude=U)
    LAT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, disc_idx=disc_idx, conf_idx=conf_idx, Z_disc=Zd, Z_conf=Zc, hvg=tr["hvg"], U=np.array(sorted(U)))
    io.write_json(LAT / f"{kind}_rep_info.json", {k: v for k, v in tr.items() if k not in ("Z", "hvg")})
    return {"disc_idx": disc_idx, "conf_idx": conf_idx, "Z_disc": Zd, "Z_conf": Zc, "source": "trained"}


# ----------------------------------------------------------------------------- shared steps
def gate1_unit(Z, labels_u):
    """Interface test at the seven boundaries on one unit's representation; results and summary table."""
    res = gate1.gate1_pairs(labels_u, PAIRS, Z, seed=0, n_jobs=args.threads)
    rows = []
    for (a, b), r in res.items():
        rows.append({"pair": f"{a}|{b}", **r.summary()})
        log(f"  {a}|{b}: passed={r.passed} J={r.coherence['J']:.3f} contact={r.n_contact} gateway={r.n_gateway} "
            f"third-state flag={r.flagged}")
    return res, pd.DataFrame(rows)


def covariates(X, var, sample_u, name):
    """Program-test covariates of one unit (log library size, S and G2/M scores, library as batch),
    cached in ``<out-dir>/<name>_covariates.csv.gz``."""
    f = OUT / f"{name}_covariates.csv.gz"
    if f.exists():
        return pd.read_csv(f, dtype={"batch": str})
    S, G2M, _ = cell_cycle_scores(X, var, seed=0)
    cov = gate2.covariates_frame(X, S=S, G2M=G2M, batch=sample_u)
    cov.to_csv(f, index=False)
    return cov


def gene_tests(X, var, cov, labels_u, gateways: dict):
    """glmGamPoi program test for every boundary with gateway cells: {pair: (called, fit, groups)}."""
    keys = [k for k, g in gateways.items() if g.size]
    groups = [gate2.make_groups(X.shape[0], gateways[k], labels_u, *k) for k in keys]
    t0 = time.time()
    res = gate2.gene_tests(X, var, cov, groups, n_workers=args.workers, with_fit=True)
    log(f"glmGamPoi: {len(keys)} boundaries ({time.time() - t0:.0f} s)")
    return {k: (c, f, g) for k, (c, f), g in zip(keys, res, groups)}


# ----------------------------------------------------------------------------- stages
def stage_discovery():
    """Discovery representation, interface test and program test in the discovery animals."""
    # 1. Discovery representation; 2. interface test on the discovery nuclei
    labels, sample, conf, var = meta()
    R = representation("discovery", labels, sample, conf, var)
    disc_idx = R["disc_idx"]
    log(f"discovery: {disc_idx.size} nuclei in {np.unique(sample[disc_idx]).size} libraries")
    res, tab = gate1_unit(R["Z_disc"], labels[disc_idx])
    tab.insert(1, "representation", R["source"])
    tab.to_csv(OUT / "discovery_gate1.csv", index=False)
    for (a, b), r in res.items():
        np.save(OUT / f"disc_gateway_{tag(a, b)}.npy", disc_idx[r.gateway_cells])
    if args.gate1_only:
        return tab, pd.DataFrame(columns=["pair", "n_bell", "n_valley"])
    # 2. Program test on the discovery counts -> discovery genes (frozen_<pair>.csv)
    Xd = io.read_counts(INPUT, disc_idx)
    cov = covariates(Xd, var, sample[disc_idx], "discovery")
    tests = gene_tests(Xd, var, cov, labels[disc_idx], {k: r.gateway_cells for k, r in res.items()})
    summ = []
    for i, (a, b) in enumerate(PAIRS):
        t = tag(a, b)
        if (a, b) not in tests:
            pd.DataFrame(columns=["gene", "lfc_A", "lfc_B", "q", "direction"]).to_csv(OUT / f"frozen_{t}.csv", index=False)
            summ.append({"pair": f"{a}|{b}", "n_gateway": 0, "n_bell": 0, "n_valley": 0})
            continue
        called, fit, groups = tests[(a, b)]
        called.to_csv(OUT / f"disc_genetest_{t}.csv.gz", index=False)
        fit.to_csv(OUT / f"disc_fit_{t}.csv.gz", index=False)
        gate2.frozen_lists(called).to_csv(OUT / f"frozen_{t}.csv", index=False)
        cells = np.flatnonzero(groups != "")
        heldout.expression_bins(Xd[cells], var, called["gene"].to_numpy()).to_csv(OUT / f"disc_bins_{t}.csv.gz", index=False)
        summ.append({"pair": f"{a}|{b}", "n_gateway": int(res[(a, b)].n_gateway), "n_tested": int(len(called)),
                     "n_bell": int(called["bell"].sum()), "n_valley": int(called["valley"].sum()),
                     "covariates": called.attrs.get("covariates_used")})
        log(f"  {a}|{b}: frozen {summ[-1]['n_bell']} bell + {summ[-1]['n_valley']} valley ({summ[-1]['n_tested']} genes tested)")
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "discovery_genetest_summary.csv", index=False)
    return tab, S


def stage_confirmation():
    """Gene-excluded representation, interface test and replication of the discovery genes in the held-out animals."""
    labels, sample, conf, var = meta()
    U = set()
    for a, b in PAIRS:
        U |= set(pd.read_csv(OUT / f"frozen_{tag(a, b)}.csv")["gene"].astype(str))
    log(f"union of frozen genes: {len(U)}")
    # 3. Gene-excluded representation; the interface test reselects the gateway cells of the replication unit
    R = representation("confirmation", labels, sample, conf, var, U=U)
    conf_idx = R["conf_idx"]
    res, tab = gate1_unit(R["Z_conf"], labels[conf_idx])
    tab.insert(1, "representation", R["source"])
    tab.to_csv(OUT / "confirmation_gate1.csv", index=False)
    # 4. Program test on the replication counts (boundaries with gateway cells in both units), replication of the
    # discovery genes against the matched-gene null
    Xc = io.read_counts(INPUT, conf_idx)
    cov = covariates(Xc, var, sample[conf_idx], "confirmation")
    todo = {}
    for a, b in PAIRS:
        np.save(OUT / f"conf_gateway_{tag(a, b)}.npy", conf_idx[res[(a, b)].gateway_cells])
        if np.load(OUT / f"disc_gateway_{tag(a, b)}.npy").size and res[(a, b)].gateway_cells.size:
            todo[(a, b)] = res[(a, b)].gateway_cells
    tests = gene_tests(Xc, var, cov, labels[conf_idx], todo)
    n_sets = 200 if args.quick else None
    rows, genes = [], []
    for i, (a, b) in enumerate(PAIRS):
        t = tag(a, b)
        fz = pd.read_csv(OUT / f"frozen_{t}.csv")
        if (a, b) in tests:  # the fit is kept for the boundary-level test even without discovery genes
            called, fit, _ = tests[(a, b)]
            called.to_csv(OUT / f"conf_genetest_{t}.csv.gz", index=False)
            fit.to_csv(OUT / f"conf_fit_{t}.csv.gz", index=False)
        if (a, b) not in tests or not len(fz):
            note = "no frozen list" if not len(fz) else "no confirmation gateway cells"
            rows.append({"pair": f"{a}|{b}", "family": "all", "K": int(len(fz)), "note": note})
            continue
        summ, gt = heldout.confirm_frozen(fz, called, pd.read_csv(OUT / f"disc_bins_{t}.csv.gz"), seed=11000 + i, n_sets=n_sets)
        summ.insert(0, "pair", f"{a}|{b}")
        rows.extend(summ.to_dict("records"))
        if len(gt):
            genes.append(gt.assign(pair=f"{a}|{b}"))
        b_ = summ[summ.family == "bell"].iloc[0] if (summ.family == "bell").any() else None
        if b_ is not None and b_["K"]:
            log(f"  {a}|{b}: bell {int(b_['confirmed'])}/{int(b_['K'])} confirmed (matched-null q99 {b_['null_q99']:.2f})")
    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "replication.csv", index=False)
    if genes:
        pd.concat(genes, ignore_index=True).to_csv(OUT / "replication_genes.csv", index=False)
    return tab, rep


def stage_boundary():
    """5. Held-out boundary-level test (see the module docstring); overdispersions and covariate effects
    fixed from the observed discovery and replication fits, so each pseudo-boundary needs score tests only."""
    labels, sample, conf, var = meta()
    # pseudo-boundaries are drawn in the discovery representation, with the replication nuclei projected
    R = representation("discovery", labels, sample, conf, var)
    disc_idx, conf_idx = R["disc_idx"], R["conf_idx"]
    Z = np.zeros((labels.size, R["Z_disc"].shape[1]), dtype=np.float32)
    Z[disc_idx], Z[conf_idx] = R["Z_disc"], R["Z_conf"]
    lib = io.library_sizes(INPUT)
    pos_d = -np.ones(labels.size, np.int64)
    pos_d[disc_idx] = np.arange(disc_idx.size)
    pos_c = -np.ones(labels.size, np.int64)
    pos_c[conf_idx] = np.arange(conf_idx.size)
    Xd, Xc = io.read_counts(INPUT, disc_idx), io.read_counts(INPUT, conf_idx)
    cov_d = pd.read_csv(OUT / "discovery_covariates.csv.gz", dtype={"batch": str})
    cov_c = pd.read_csv(OUT / "confirmation_covariates.csv.gz", dtype={"batch": str})
    cfg = gate2.DEConfig.locked()
    rows = []
    for i, (a, b) in enumerate(PAIRS):
        t = tag(a, b)
        gw_d = np.load(OUT / f"disc_gateway_{t}.npy")
        f_c = OUT / f"conf_fit_{t}.csv.gz"
        if gw_d.size == 0 or not f_c.exists():
            rows.append({"pair": f"{a}|{b}", "T_obs": 0, "p_boundary": 1.0, "note": "no discovery or replication set"})
            continue
        gw_c = np.load(OUT / f"conf_gateway_{t}.npy")
        fd = gate2.FixedFit.from_fit_table(pd.read_csv(OUT / f"disc_fit_{t}.csv.gz"), var)
        fc = gate2.FixedFit.from_fit_table(pd.read_csv(f_c), var)
        # T uses at most T_CAP gateway cells per unit (random subsample); the pseudo-boundary sets have the same sizes
        rng = np.random.default_rng(42)
        sub_d = np.sort(rng.choice(gw_d, T_CAP, replace=False)) if gw_d.size > T_CAP else gw_d
        rng = np.random.default_rng(42)
        sub_c = np.sort(rng.choice(gw_c, T_CAP, replace=False)) if gw_c.size > T_CAP else gw_c

        def groups_for(n, gw_local, sub_local, labels_u):
            """Program-test groups with the gateway cells outside the subsample excluded (flanks unchanged)."""
            g = gate2.make_groups(n, gw_local, labels_u, a, b)
            g[np.setdiff1d(gw_local, sub_local)] = ""
            return g

        def T(grp_d, grp_c):
            """Discovery score-test calls for ``grp_d`` that replicate (BH over the calls, q < 0.1) for ``grp_c``."""
            rd = fd.score(Xd, grp_d, cov_d, cfg)
            lb, lv = rd.loc[rd["bell"], "gene"].tolist(), rd.loc[rd["valley"], "gene"].tolist()
            if not lb + lv:
                return 0
            sel = np.isin(fc.genes, lb + lv)
            fsub = gate2.FixedFit(fc.genes[sel], fc.phi[sel], fc.gamma.loc[sel].reset_index(drop=True), fc.cols[sel])
            rc = fsub.score(Xc, grp_c, cov_c, cfg)
            pb, pv = dict(zip(rc["gene"], rc["p_bell"])), dict(zip(rc["gene"], rc["p_valley"]))
            p = np.array([pb.get(g, np.nan) for g in lb] + [pv.get(g, np.nan) for g in lv])
            q = bh(np.where(np.isfinite(p), p, 1.0))
            return int((q < section("confirmation")["q_max"]).sum())

        T_obs = T(groups_for(disc_idx.size, pos_d[gw_d], pos_d[sub_d], labels[disc_idx]),
                  groups_for(conf_idx.size, pos_c[gw_c], pos_c[sub_c], labels[conf_idx]))
        n_d, n_c = int(sub_d.size), int(sub_c.size)
        elig = [p for p in NULL_POPS if (labels[disc_idx] == p).sum() >= 3 * n_d and (labels[conf_idx] == p).sum() >= 3 * T_CAP]
        draws, info = nulls.held_out_pseudo_boundaries(Z, {p: disc_idx[labels[disc_idx] == p] for p in elig},
                                                       {p: conf_idx[labels[conf_idx] == p] for p in elig}, n_d, n_c, args.n_null,
                                                       lib, float(np.median(lib[sub_d])), seed=9000 + i)
        Tn = []
        for k, (pd_, pc_) in enumerate(draws):
            Tn.append(T(pd_.groups(labels.size)[disc_idx], pc_.groups(labels.size)[conf_idx]))
            if (k + 1) % 50 == 0:
                log(f"  {a}|{b}: {k + 1} null sets")
        Tn = np.asarray(Tn)
        full = bool(Tn.size >= args.n_null)
        # T_obs = 0 gives p = 1; a boundary without a full null budget enters the family with p = 1
        p = float((1 + np.sum(Tn >= T_obs)) / (1 + Tn.size)) if (T_obs and full) else 1.0
        rows.append({"pair": f"{a}|{b}", "T_obs": T_obs, "n_null": int(Tn.size), "full_budget": full, "p_boundary": p,
                     "eligible_populations": ";".join(elig), "null_T_q95": float(np.quantile(Tn, 0.95)) if Tn.size else np.nan})
        log(f"  {a}|{b}: T_obs = {T_obs}, p = {rows[-1]['p_boundary']} ({Tn.size} pseudo-boundaries)")
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "boundary_test.csv", index=False)
    return B


def main():
    """Run the selected stages and write ``summary_<stage>.json``."""
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"input": INPUT.name, "quick": args.quick, "stage": args.stage}
    if args.stage in ("discovery", "all"):
        g1, gt = stage_discovery()
        summary["discovery_gateway"] = dict(zip(g1["pair"], g1["n_gateway"].astype(int)))
        summary["discovery_gate1_passed"] = dict(zip(g1["pair"], g1["passed"].astype(bool)))
        summary["frozen_bell_valley"] = {r.pair: [int(r.n_bell), int(r.n_valley)] for r in gt.itertuples()}
        if not args.gate1_only:
            summary["n_frozen_union"] = int(len(set().union(*[set(pd.read_csv(OUT / f"frozen_{tag(a, b)}.csv")["gene"]) for a, b in PAIRS])))
    if args.stage in ("confirmation", "all") and not args.gate1_only:
        g1, rep = stage_confirmation()
        summary["confirmation_gateway"] = dict(zip(g1["pair"], g1["n_gateway"].astype(int)))
        bell = rep[rep.get("family", pd.Series(dtype=str)) == "bell"]
        summary["confirmed_bell"] = {r.pair: f"{int(r.confirmed)}/{int(r.K)}" for r in bell.itertuples() if r.K > 0}
        summary["bell_above_matched_null_q99"] = {r.pair: bool(r.above_null_q99) for r in bell.itertuples() if r.K > 0}
    if args.stage == "boundary" or (args.stage == "all" and args.boundary_test):
        B = stage_boundary()
        summary["boundary_p"] = dict(zip(B["pair"], B["p_boundary"]))
    summary["runtime_s"] = round(time.time() - t0, 1)
    io.write_json(OUT / f"summary_{args.stage}.json", summary)
    log(f"summary: {OUT / f'summary_{args.stage}.json'}")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
