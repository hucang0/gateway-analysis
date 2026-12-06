#!/usr/bin/env python
"""Gastrulation (Pijuan-Sala et al. 2019): discovery and replication in different embryo pools.

Design
  * The 34 10x samples come from 24 independent embryo pools. The pools are split within each stage
    into a discovery unit and a replication unit (E6.75 has one pool and goes to discovery; every
    other stage contributes at least one pool to each unit). The split uses labels and metadata only:
    among all such partitions, the one that maximises the smallest share of the scarcer unit over the
    eight cell types of the four tested boundaries, then minimises the cell imbalance, then a seeded
    random choice (seed 18). Expected: 14 discovery pools (42,476 cells), 10 replication pools
    (46,791 cells).
  1. Discovery representation: BMI-scVI on discovery cells only (4,000 batch-aware seurat_v3 HVGs with
     batch = sample, BMI graph on all genes, lambda_BMI = 1,000, atlas profile, seed 42).
  2. Discovery interface test (locked profile) at four boundaries; program test on the discovery counts
     (glmGamPoi; S and G2/M scores and sample as covariates; tmm_groups offset; gateway cells against A- and
     B-annotated cells outside the contact set, up to 5,000 each) -> discovery genes (the bell and valley
     lists, fixed before the replication unit is analysed).
  3. Gene-excluded representation: BMI-scVI retrained on the discovery cells without the union of the
     discovery genes (removed from the HVG candidates and from the BMI genes); the replication cells are
     projected with its encoder and the interface test reselects the gateway cells of the replication
     unit (gene-excluded replication set).
  4. Replication: each discovery gene is tested on the replication counts in its discovery direction
     (one-sided intersection-union p), BH over the discovery genes of the boundary (bell and valley
     together); a gene replicates if q < 0.1. The replication rate is compared with 1,000 sets of genes
     matched on discovery mean expression and detection deciles. Coherence of each discovery list within
     the held-out gateway cells (NB Pearson residuals, 1,000 matched gene sets). Regulators of the
     literature-compiled list (49 entries; Methods, "Regulator classification in gastrulation") among the
     discovery genes are reported with their replication; other known regulators that replicate in the
     held-out pools are reported separately and not counted.
  5. Optional (``--boundary-test``): held-out boundary-level test. T = number of discovery calls of the
     fixed-overdispersion score test that replicate in the score test of the replication unit; null:
     depth-matched pseudo-boundaries cut by one hyperplane in the gene-excluded representation through
     homogeneous populations of both units; raw p per boundary (the paper adjusts across all boundaries
     that pass the interface test).

Code names: the replication unit is ``confirmation`` in stage names, options, file names and summary
keys; the discovery genes are ``frozen`` and replicated genes ``confirmed``.

Input: ``<data-dir>/prepared/gastrulation.h5ad`` (``data/prepare_gastrulation.py``; the source file is
downloaded in a browser, see data/README.md): ``layers['counts']``, ``obs['celltype_gateway']``,
``obs['sample']``, ``obs['stage']`` and ``obs['pool']`` (if ``pool`` is absent the sample-to-pool table
below is used).

Expected key outputs (paper): discovery genes 4 bell (anterior primitive streak|definitive endoderm),
119 bell + 22 valley (paraxial|somitic mesoderm), 10 bell + 1 valley (forebrain/midbrain/hindbrain|neural
crest), 4 bell (haemato-endothelial progenitors|mixed mesoderm); 159 distinct genes. Replicated in the
held-out pools: 2/4, 87/119 (+ 18/22 valley), 9/10 (+ 1/1), 3/4 bell genes (Krt8, Krt18, Pdlim3); all
but the first above the matched-gene 99th percentile. Listed regulators that replicate: 8 of the 9
among the paraxial|somitic discovery genes (Tcf15, Meox1, Foxc2, Dmrt2, Pax3, Meox2, Tbx18; Ccnd2
valley; not Foxc1) and 4 of 5 at the neural crest (Wnt1, Msx1, Sox9, Pax3; not Dlx5); none of the 4
discovery genes at APS|DE is listed. Other known regulators that replicate, not counted: Ripply2,
Fgf18, Cer1, Aldh1a2 (paraxial|somitic) and Nog, Wnt3a, Edn3 (neural crest). The demo trains both
representations; on other hardware or library versions a retrained representation can differ from
the paper's latent in detail, so set sizes and lists can differ somewhat. ``--frozen-latents`` uses
the discovery and gene-excluded latents of the paper shipped in ``data/frozen/gastrulation.npz``
instead (no GPU needed), which gives the paper's sets and counts.

Outputs (``--out-dir``): ``summary_<stage>.json`` with ``n_pools``, ``n_cells``, ``discovery_gateway``,
``frozen_bell_valley`` (discovery bell and valley genes per boundary), ``n_frozen_union`` (159),
``confirmation_gateway`` (gene-excluded replication sets), ``confirmed_bell`` / ``confirmed_valley``
(replicated / discovery genes, e.g. "87/119"), ``bell_above_matched_null_q99``,
``listed_regulators_confirmed``, ``confirmed_curated_regulators``, ``confirmed_other_known_regulators``,
``coherence_bell_p`` and, with ``--boundary-test``, ``boundary_p``; tables ``split_pools.csv``,
``discovery_gate1.csv``, ``frozen_genes.csv``, ``replication.csv``, ``confirmed_<boundary>.csv``,
``coherence.csv``, ``curated_regulators.csv`` and ``boundary_test.csv``; trained latents in ``latents/``.

Runtime and hardware: full run (both representations trained) about 30 min with one CUDA GPU, one CPU
thread and two R sessions (``--threads 1 --workers 2``; measured 28 min, peak RAM 11 GB; BMI graph 30 s
and BMI-scVI training 2.5 min per representation, the glmGamPoi fits take most of the rest).
``--frozen-latents``: no training and no GPU when the shipped latents fit the run (see below).
``--boundary-test`` adds many CPU hours (999 pseudo-boundaries per boundary). ``--quick`` takes the
latents from ``--discovery-latent`` / ``--confirmation-latent``, from a cache written by an earlier run
in ``--out-dir``, from ``data/frozen/gastrulation.npz``, or else from ``obsm['X_bmi_joint']`` of the
input if it has one (a smoke run without the held-out information flow; the file of
data/prepare_gastrulation.py has none); only when none of these is available does it train. It uses 200 matched gene sets and runs coherence
for the bell lists only. The shipped gene-excluded latent is used only if the discovery genes of the
run are exactly the genes it excludes.

Latent files (npz): ``disc_idx``, ``conf_idx`` (row indices into the input), ``Z_disc`` (discovery cells)
and ``Z_conf`` (replication cells projected), optionally ``hvg`` and ``U`` (excluded genes).

Usage:  python demos/03_gastrulation_embryo_pools.py --data-dir data --out-dir outputs/03_gastrulation [--quick | --frozen-latents]
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data-dir", default="data")
ap.add_argument("--out-dir", default="outputs/03_gastrulation")
ap.add_argument("--input", default=None, help="gastrulation h5ad (default <data-dir>/prepared/gastrulation.h5ad)")
ap.add_argument("--stage", choices=["discovery", "confirmation", "boundary", "all"], default="all")
ap.add_argument("--discovery-latent", default=None, help="npz with the discovery representation (skips training)")
ap.add_argument("--confirmation-latent", default=None, help="npz with the gene-excluded representation (skips training)")
ap.add_argument("--frozen-latents", action="store_true",
                help="use the discovery and gene-excluded latents of the paper shipped in data/frozen/gastrulation.npz "
                     "instead of training them (tried by default in --quick)")
ap.add_argument("--frozen-dir", default=None, help="folder with the shipped latents (default: data/frozen of the repository)")
ap.add_argument("--no-frozen", action="store_true", help="ignore the shipped latents in data/frozen")
ap.add_argument("--boundary-test", action="store_true", help="run the held-out boundary-level test (stage all)")
ap.add_argument("--n-null", type=int, default=999)
ap.add_argument("--no-coherence", action="store_true")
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
from scipy import sparse  # noqa: E402

from gateway import bmi_scvi, gate1, gate2, heldout, io  # noqa: E402
from gateway.config import CELLCYCLE_GENES, section  # noqa: E402
from gateway.stats import bh, wilson  # noqa: E402
import _frozen  # noqa: E402  (demos/_frozen.py)

LABEL = "celltype_gateway"
BOUNDARIES = [("APS_DE", "Anterior Primitive Streak", "Def. endoderm"), ("PAR_SOM", "Paraxial mesoderm", "Somitic mesoderm"),
              ("FMH_NC", "Forebrain-Midbrain-Hindbrain", "Neural crest"),
              ("HAE_MIX", "Haematoendothelial progenitors", "Mixed mesoderm")]
NULL_POPS = ["Epiblast", "Mesenchyme", "Surface ectoderm", "Pharyngeal mesoderm", "Erythroid1", "Erythroid3", "ExE mesoderm"]
#: 10x sample -> embryo pool (MouseGastrulationData AtlasSampleMetadata, pool_index)
SAMPLE_TO_POOL = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 8, 10: 9, 12: 11, 13: 11, 14: 12, 15: 12, 16: 13,
                  17: 14, 18: 15, 19: 16, 20: 16, 23: 18, 24: 19, 25: 19, 26: 20, 27: 20, 28: 21, 29: 22, 30: 23, 31: 23,
                  32: 23, 33: 24, 34: 24, 35: 24, 36: 25, 37: 26}
SPLIT_SEED = 18
#: literature-compiled developmental regulators (49 entries across three boundaries; Methods & Fig. 7)
CURATED = {
    "APS_DE": ["Eomes", "Etv2", "Foxa1", "Foxa2", "Gata4", "Gata6", "Gsc", "Lhx1", "Mixl1", "Ovol2", "Sall4", "Sox17", "T", "Tdgf1"],
    "PAR_SOM": ["Ccnd2", "Cited1", "Dll3", "Dmrt2", "Foxc1", "Foxc2", "Hes7", "Lef1", "Meox1", "Meox2", "Pax3", "Rbp1", "Sox4",
                "Tbx18", "Tbx6", "Tcf15"],
    "FMH_NC": ["Dlx5", "Ets1", "Foxd3", "Id2", "Id3", "Msx1", "Msx2", "Nkd1", "Pax3", "Snai1", "Sox10", "Sox4", "Sox9", "Sp5",
               "Tfap2a", "Tfap2b", "Tfap2c", "Wnt1", "Zic1"],
    "HAE_MIX": [],
}
#: other known regulators, not on the list (7 entries; Fig. 7 gray squares); reported separately, not counted
OTHER_KNOWN = {
    "APS_DE": [],
    "PAR_SOM": ["Ripply2", "Fgf18", "Cer1", "Aldh1a2"],
    "FMH_NC": ["Nog", "Wnt3a", "Edn3"],
    "HAE_MIX": [],
}
N_HVG, LAMBDA = 4000, section("bmi_scvi")["lambda_bmi"]["gastrulation"]
Q_CONF = section("confirmation")["q_max"]
OUT = Path(args.out_dir)
LAT = OUT / "latents"
INPUT = Path(args.input) if args.input else Path(args.data_dir) / "prepared" / "gastrulation.h5ad"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ----------------------------------------------------------------------------- metadata and split
def meta() -> pd.DataFrame:
    """Per-cell sample, stage, embryo pool and cell-type label of the input."""
    sample = np.array([int(float(s)) for s in io.read_obs_column(INPUT, "sample")])
    keys = io.obs_keys(INPUT)
    pool = (np.array([int(float(p)) for p in io.read_obs_column(INPUT, "pool")]) if "pool" in keys
            else np.array([SAMPLE_TO_POOL[s] for s in sample]))
    return pd.DataFrame({"sample": sample, "stage": io.read_obs_column(INPUT, "stage").astype(str), "pool": pool,
                         "label": io.read_obs_column(INPUT, LABEL).astype(str)})


def split_pools(m: pd.DataFrame) -> dict:
    """Pool -> 'discovery' / 'confirmation' (replication unit); labels and metadata only (see the module docstring).

    Enumerates every within-stage assignment (each stage with more than one pool gives at least one pool
    to each unit), scores each combination by the smallest share of the scarcer unit over the eight
    boundary cell types (maximised), then by the cell imbalance (minimised), and breaks ties with seed 18."""
    labels = [x for _, a, b in BOUNDARIES for x in (a, b)]
    stages = sorted(m["stage"].unique(), key=lambda s: float(s[1:]))
    by_stage = {st: sorted(m.loc[m.stage == st, "pool"].unique()) for st in stages}
    pools = sorted(m["pool"].unique())
    pidx = {p: j for j, p in enumerate(pools)}
    M = np.zeros((len(pools), len(labels) + 1))
    for j, lab in enumerate(labels):
        for p, n in m.loc[m.label == lab, "pool"].value_counts().items():
            M[pidx[p], j] = n
    for p, n in m["pool"].value_counts().items():
        M[pidx[p], -1] = n
    options = []
    for st in stages:
        ps = by_stage[st]
        options.append([np.array([1])] if len(ps) == 1 else
                       [np.array(bits) for bits in itertools.product([0, 1], repeat=len(ps)) if 0 < sum(bits) < len(ps)])
    contrib = [np.stack([(o[:, None] * M[[pidx[p] for p in by_stage[st]]]).sum(axis=0) for o in opts])
               for st, opts in zip(stages, options)]
    total = M.sum(axis=0)
    combos = np.array(list(itertools.product(*[range(len(o)) for o in options])), dtype=np.int64)
    disc = np.zeros((combos.shape[0], M.shape[1]))
    for k in range(len(stages)):
        disc += contrib[k][combos[:, k]]
    conf = total[None, :] - disc
    crit1 = (np.minimum(disc[:, :-1], conf[:, :-1]) / total[None, :-1]).min(axis=1)
    crit2 = np.abs(disc[:, -1] - conf[:, -1])
    cand = np.flatnonzero(np.isclose(crit1, crit1.max()))
    cand = cand[crit2[cand] == crit2[cand].min()]
    rng = np.random.default_rng(SPLIT_SEED)
    pick = cand[rng.integers(cand.size)] if cand.size > 1 else cand[0]
    out = {}
    for k, st in enumerate(stages):
        for p, bit in zip(by_stage[st], options[k][combos[pick, k]]):
            out[int(p)] = "discovery" if bit == 1 else "confirmation"
    return out


# ----------------------------------------------------------------------------- helpers
def cc_lists(var):
    """Tirosh S / G2M mouse genes; a gene absent under its current symbol is looked up under its older symbol."""
    t = pd.read_csv(CELLCYCLE_GENES)
    v = set(var)
    out = {}
    for ph in ("S", "G2M"):
        sub = t[t.phase == ph]
        out[ph] = [a if a in v else b for a, b in zip(sub["mouse"], sub["mouse_wot_release"]) if a in v or b in v]
    return out


def covariates(X, var, sample_u, name):
    """Program-test covariates of one unit (log library size, S and G2/M scores of scanpy
    score_genes_cell_cycle, sample as batch), cached in ``<out-dir>/<name>_covariates.csv.gz``."""
    import anndata as ad
    import scanpy as sc

    f = OUT / f"{name}_covariates.csv.gz"
    if f.exists():
        return pd.read_csv(f, dtype={"batch": str})
    a = ad.AnnData(X=sparse.csr_matrix(X, dtype=np.float32), var=pd.DataFrame(index=pd.Index(var).astype(str)))
    a.var_names_make_unique()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    L = cc_lists(var)
    sc.tl.score_genes_cell_cycle(a, s_genes=L["S"], g2m_genes=L["G2M"], random_state=0)
    cov = gate2.covariates_frame(X, S=a.obs["S_score"].to_numpy(), G2M=a.obs["G2M_score"].to_numpy(), batch=sample_u.astype(str))
    cov.to_csv(f, index=False)
    return cov


def groups_outside_contact(n, gateway, contact, labels_u, a, b, max_flank=5000, seed=42):
    """gateway = interface-test gateway cells (any label); flanks = A / B cells outside the contact set
    (up to ``max_flank`` each). The other demos take flanks outside the gateway set (gate2.make_groups)."""
    g = np.full(n, "", dtype=object)
    in_c = np.zeros(n, dtype=bool)
    in_c[np.asarray(contact, dtype=np.int64)] = True
    in_c[np.asarray(gateway, dtype=np.int64)] = True
    rng = np.random.default_rng(seed)
    for lv, name in ((a, "A_flank"), (b, "B_flank")):
        ii = np.flatnonzero((labels_u == lv) & ~in_c)
        if ii.size > max_flank:
            ii = np.sort(rng.choice(ii, size=max_flank, replace=False))
        g[ii] = name
    g[np.asarray(gateway, dtype=np.int64)] = "gateway"
    return g.astype(str)


def confirm(test_table: pd.DataFrame, frozen: pd.DataFrame) -> pd.DataFrame:
    """Replication test of a boundary's discovery genes (``frozen``: gene, direction): one-sided IUT p in the
    discovery direction from the replication-unit table (untested -> 1), BH over all discovery genes of the
    boundary (bell and valley together); ``confirmed`` = replicates (q < 0.1)."""
    t = test_table.set_index("gene")
    rows = []
    for g, d in zip(frozen["gene"], frozen["direction"]):
        if g in t.index:
            r = t.loc[g]
            rows.append((g, d, float(r["p_bell"] if d == "bell" else r["p_valley"]), float(r["lfc_A"]), float(r["lfc_B"]), True))
        else:
            rows.append((g, d, 1.0, np.nan, np.nan, False))
    out = pd.DataFrame(rows, columns=["gene", "direction", "p_conf", "lfc_A_conf", "lfc_B_conf", "tested_conf"])
    out["q_conf"] = bh(out["p_conf"].to_numpy()) if len(out) else []
    out["confirmed"] = out["q_conf"] < Q_CONF
    return out


def gene_stats(X, cells, var, genes):
    """Mean (counts scaled to the median library size) and detection fraction of ``genes`` over ``cells``."""
    pos = {g: j for j, g in enumerate(var)}
    cols = np.array([pos[g] for g in genes])
    Xs = X[cells][:, cols]
    L = np.asarray(X[cells].sum(axis=1)).ravel().astype(np.float64)
    Xn = sparse.diags(np.median(L) / L) @ Xs
    return pd.DataFrame({"gene": genes, "mean": np.asarray(Xn.mean(axis=0)).ravel(), "detect": np.asarray((Xs > 0).mean(axis=0)).ravel()})


def matched_null(stats, frozen, conf_table, n_sets, seed=1):
    """Replication rates (bell, valley, all) of ``n_sets`` gene sets matched gene by gene on discovery mean
    and detection deciles (non-discovery genes; each set tested and BH-adjusted like the discovery genes)."""
    st = stats.reset_index(drop=True).copy()
    st["mbin"] = pd.qcut(st["mean"].rank(method="first"), 10, labels=False)
    st["dbin"] = pd.qcut(st["detect"].rank(method="first"), 10, labels=False)
    gi = {g: i for i, g in enumerate(st["gene"])}
    pool = st[~st["gene"].isin(set(frozen["gene"]))]
    bins = {k: v["gene"].to_numpy() for k, v in pool.groupby(["mbin", "dbin"])}
    cand = []
    for g in frozen["gene"]:
        r = st.iloc[gi[g]]
        c = bins.get((r.mbin, r.dbin))
        cand.append(c if c is not None and c.size else pool.loc[pool.mbin == r.mbin, "gene"].to_numpy())
    t = conf_table.set_index("gene")
    pb, pv = t["p_bell"].to_dict(), t["p_valley"].to_dict()
    dirs = frozen["direction"].to_numpy()
    is_b = dirs == "bell"
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sets):
        genes = [rng.choice(c) for c in cand]
        p = np.array([(pb if d == "bell" else pv).get(g, 1.0) for g, d in zip(genes, dirs)])
        c = bh(p) < Q_CONF
        out.append((c[is_b].sum() / max(1, is_b.sum()), c[~is_b].sum() / max(1, (~is_b).sum()), c.mean()))
    return np.array(out)


# ----------------------------------------------------------------------------- representations
def _load_latent(path):
    """All arrays of a latent npz (format in the module docstring)."""
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def _shipped(kind, disc_idx, conf_idx, U):
    """Discovery or gene-excluded representation of the paper from data/frozen/gastrulation.npz; None if
    the file is absent or does not fit this run (other cells, split or excluded genes)."""
    f = _frozen.frozen_file("gastrulation", args.frozen_dir, args.no_frozen)
    if f is None:
        return None
    R, why = _frozen.heldout_representation(f, "discovery" if kind == "discovery" else "gene_excluded", io.read_obs_names(INPUT),
                                            disc_idx, conf_idx, U=U if kind == "confirmation" else None)
    if R is None:
        log(f"{kind} representation: shipped latent not used ({why})")
        return None
    log(f"{kind} representation: shipped {why}")
    return {**R, "source": f"shipped {why}"}


def representation(kind, m, var, U=()):
    """Discovery (``kind='discovery'``) or gene-excluded (``kind='confirmation'``, discovery genes ``U``
    removed) representation: dict(disc_idx, conf_idx, Z_disc, Z_conf, source).

    Order: --discovery-latent / --confirmation-latent; the shipped latent with --frozen-latents; a latent
    cached in --out-dir; in --quick the shipped latent, then obsm['X_bmi_joint']; otherwise training on the
    discovery cells, with the replication cells projected through the trained encoder."""
    disc_idx = np.flatnonzero(m["half"].to_numpy() == "discovery")
    conf_idx = np.flatnonzero(m["half"].to_numpy() == "confirmation")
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
        log(f"{kind} representation: obsm['X_bmi_joint'] (quick smoke run; trained on all cells and genes)")
        return {"disc_idx": disc_idx, "conf_idx": conf_idx, "Z_disc": Z[disc_idx], "Z_conf": Z[conf_idx], "source": "X_bmi_joint"}
    log(f"training the {kind} representation ({len(U)} genes excluded)")
    Xd = io.read_counts(INPUT, disc_idx)
    tr = bmi_scvi.train_bmi_scvi(Xd, var, n_hvg=N_HVG, lambda_bmi=LAMBDA, profile="atlas", seed=args.seed,
                                 batch=m["sample"].to_numpy()[disc_idx].astype(str), exclude_genes=U, return_model=True)
    model = tr.pop("model")
    del Xd
    pos = {g: j for j, g in enumerate(var)}
    Zc = bmi_scvi.encode(model, io.read_counts(INPUT, conf_idx, genes=np.array([pos[g] for g in tr["hvg"]])), tr["hvg"])
    log(f"BMI-scVI: {tr['epochs']} epochs ({tr['fit_seconds']} s), graph {tr['graph_seconds']} s")
    LAT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, disc_idx=disc_idx, conf_idx=conf_idx, Z_disc=tr["Z"], Z_conf=Zc, hvg=tr["hvg"], U=np.array(sorted(U)))
    io.write_json(LAT / f"{kind}_rep_info.json", {k: v for k, v in tr.items() if k not in ("Z", "hvg")})
    return {"disc_idx": disc_idx, "conf_idx": conf_idx, "Z_disc": tr["Z"], "Z_conf": Zc, "source": "trained"}


def gate1_half(Z, labels_u):
    """Interface test at the four boundaries on one unit's representation (one kNN graph); returns the
    results and a table with the contact set size relative to the smaller state."""
    params = gate1.Gate1Params.locked()
    idx, dist = gate1.knn_graph(Z, k=params.k, n_jobs=args.threads)
    res, rows = {}, []
    for key, a, b in BOUNDARIES:
        r = gate1.gate1(labels_u, a, b, Z=Z, params=params, idx=idx, dist=dist, seed=0)
        res[key] = r
        n_min = max(1, min(int((labels_u == a).sum()), int((labels_u == b).sum())))
        rows.append({"boundary": key, **r.summary(), "contact_ratio": r.n_contact / n_min})
        log(f"  {key}: passed={r.passed} J={r.coherence['J']:.3f} contact={r.n_contact} gateway={r.n_gateway} "
            f"third-state flag={r.flagged}")
    return res, pd.DataFrame(rows)


def gene_tests(X, var, cov, labels_u, res):
    """glmGamPoi program test at every boundary that passed the interface test: {key: (called, fit, groups)}."""
    keys = [key for key, a, b in BOUNDARIES if res[key].passed]
    ab = {key: (a, b) for key, a, b in BOUNDARIES}
    groups = [groups_outside_contact(X.shape[0], res[k].gateway_cells, res[k].contact_cells, labels_u, *ab[k]) for k in keys]
    t0 = time.time()
    out = gate2.gene_tests(X, var, cov, groups, n_workers=args.workers, with_fit=True)
    log(f"glmGamPoi: {len(keys)} boundaries ({time.time() - t0:.0f} s)")
    return {k: (c, f, g) for k, (c, f), g in zip(keys, out, groups)}


def with_halves():
    """Metadata with the unit of each cell (column ``half``) and the gene names."""
    m = meta()
    assign = split_pools(m)
    m["half"] = m["pool"].map(assign)
    return m, io.read_var_names(INPUT)


# ----------------------------------------------------------------------------- stages
def stage_discovery():
    """Pool split, discovery representation, interface test and program test in the discovery unit."""
    # Embryo-pool split
    m, var = with_halves()
    pools = m.groupby(["stage", "pool"]).size().rename("n_cells").reset_index()
    pools["half"] = pools["pool"].map(dict(zip(m["pool"], m["half"])))
    pools.to_csv(OUT / "split_pools.csv", index=False)
    nd, nc = int((m.half == "discovery").sum()), int((m.half == "confirmation").sum())
    log(f"split: {int((pools.half == 'discovery').sum())} discovery pools ({nd} cells), "
        f"{int((pools.half == 'confirmation').sum())} confirmation pools ({nc} cells)")
    # 1. Discovery representation; 2. interface test on the discovery cells
    R = representation("discovery", m, var)
    rows = R["disc_idx"]
    lab = m["label"].to_numpy()[rows]
    res, tab = gate1_half(R["Z_disc"], lab)
    tab.insert(1, "representation", R["source"])
    tab.to_csv(OUT / "discovery_gate1.csv", index=False)
    if args.gate1_only:
        return pools, tab, pd.DataFrame(columns=["boundary", "n_bell", "n_valley"]), pd.DataFrame(columns=["gene"])
    # 2. Program test on the discovery counts -> discovery genes (frozen_genes.csv)
    X = io.read_counts(INPUT, rows)
    cov = covariates(X, var, m["sample"].to_numpy()[rows], "discovery")
    tests = gene_tests(X, var, cov, lab, res)
    frozen, summ = [], []
    for key, a, b in BOUNDARIES:
        np.savez_compressed(OUT / f"disc_sets_{key}.npz", gateway=rows[res[key].gateway_cells], contact=rows[res[key].contact_cells])
        if key not in tests:
            summ.append({"boundary": key, "n_gateway": 0, "n_bell": 0, "n_valley": 0})
            continue
        called, fit, groups = tests[key]
        called.to_csv(OUT / f"disc_genetest_{key}.csv.gz", index=False)
        fit.to_csv(OUT / f"disc_fit_{key}.csv.gz", index=False)
        frozen.append(gate2.frozen_lists(called).assign(boundary=key))
        # expression of the tested genes in the discovery unit, for the matched-gene null
        cells = np.flatnonzero(groups != "")
        gene_stats(X, cells, var, fit["gene"].astype(str).to_numpy()).to_csv(OUT / f"disc_genestats_{key}.csv.gz", index=False)
        summ.append({"boundary": key, "n_gateway": int(res[key].n_gateway), "n_tested": int(len(called)),
                     "n_bell": int(called["bell"].sum()), "n_valley": int(called["valley"].sum())})
        log(f"  {key}: frozen {summ[-1]['n_bell']} bell + {summ[-1]['n_valley']} valley ({summ[-1]['n_tested']} genes tested)")
    fz = pd.concat(frozen, ignore_index=True) if frozen else pd.DataFrame(columns=["gene", "direction", "boundary"])
    fz.to_csv(OUT / "frozen_genes.csv", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "discovery_genetest_summary.csv", index=False)
    return pools, tab, S, fz


def stage_confirmation():
    """Gene-excluded representation, interface test and replication of the discovery genes in the replication unit."""
    m, var = with_halves()
    fz_all = pd.read_csv(OUT / "frozen_genes.csv")
    U = set(fz_all["gene"].astype(str))
    log(f"union of frozen genes: {len(U)}")
    # 3. Gene-excluded representation; the interface test reselects the gateway cells of the replication unit
    R = representation("confirmation", m, var, U=U)
    rows = R["conf_idx"]
    lab = m["label"].to_numpy()[rows]
    res, tab = gate1_half(R["Z_conf"], lab)
    tab.insert(1, "representation", R["source"])
    tab.to_csv(OUT / "confirmation_gate1.csv", index=False)
    # 4. Program test on the replication counts, replication of the discovery genes, matched-gene null
    X = io.read_counts(INPUT, rows)
    cov = covariates(X, var, m["sample"].to_numpy()[rows], "confirmation")
    tests = gene_tests(X, var, cov, lab, res)
    n_sets = 200 if args.quick else 1000
    rep, coh, regs = [], [], []
    for key, a, b in BOUNDARIES:
        np.savez_compressed(OUT / f"conf_sets_{key}.npz", gateway=rows[res[key].gateway_cells], contact=rows[res[key].contact_cells])
        fz = fz_all[fz_all.boundary == key][["gene", "direction"]].reset_index(drop=True)
        K, Kb, Kv = len(fz), int((fz.direction == "bell").sum()), int((fz.direction == "valley").sum())
        base = {"boundary": key, "K": K, "K_bell": Kb, "K_valley": Kv, "conf_gate1_passed": bool(res[key].passed),
                "n_gateway_conf": int(res[key].n_gateway)}
        if key not in tests or K == 0:
            rep.append({**base, "note": "interface test failed in the replication unit" if key not in tests else "no discovery genes"})
            continue
        called, fit, _ = tests[key]
        called.to_csv(OUT / f"conf_genetest_{key}.csv.gz", index=False)
        fit.to_csv(OUT / f"conf_fit_{key}.csv.gz", index=False)
        c = confirm(called, fz)
        c.to_csv(OUT / f"confirmed_{key}.csv", index=False)
        cb, cv = int(c.loc[c.direction == "bell", "confirmed"].sum()), int(c.loc[c.direction == "valley", "confirmed"].sum())
        nul = matched_null(pd.read_csv(OUT / f"disc_genestats_{key}.csv.gz"), fz, called, n_sets)
        rate_b = cb / Kb if Kb else np.nan
        q99_b = float(np.quantile(nul[:, 0], 0.99)) if Kb else np.nan
        lo, hi = wilson(cb, Kb)
        rep.append({**base, "confirmed_bell": cb, "confirmed_valley": cv, "rate_bell": rate_b, "rate_bell_lo": lo, "rate_bell_hi": hi,
                    "null_bell_mean": float(nul[:, 0].mean()) if Kb else np.nan, "null_bell_q99": q99_b,
                    "bell_above_null_q99": bool(Kb and rate_b > q99_b),
                    "rate_all": (cb + cv) / K, "null_all_q99": float(np.quantile(nul[:, 2], 0.99))})
        log(f"  {key}: confirmed bell {cb}/{Kb}, valley {cv}/{Kv}; matched-null q99 (bell) {q99_b:.3f}")
        # listed and other known regulators among the discovery genes, with their replication
        listed, other = set(CURATED[key]), set(OTHER_KNOWN[key])
        for _, r in c[c.gene.isin(listed | other)].iterrows():
            cls = "listed regulator" if r.gene in listed else "other known regulator (not on the list)"
            regs.append({"boundary": key, "gene": r.gene, "direction": r.direction, "listed": r.gene in listed,
                         "regulator_class": cls, "confirmed": bool(r.confirmed), "q_conf": r.q_conf})
        # program coherence of each discovery list within the held-out gateway cells
        if not args.no_coherence:
            for lst in (("bell",) if args.quick else ("bell", "valley")):
                genes = fz.loc[fz.direction == lst, "gene"].tolist()
                if len(genes) < 2:
                    continue
                for wc in ((True,) if args.quick else (True, False)):
                    try:
                        r = heldout.coherence_test(X, var, res[key].gateway_cells, genes, cov, with_covariates=wc, n_null=n_sets, seed=0,
                                                   offset="deconvolution")
                        off = "deconvolution"
                    except Exception as exc:  # scran can fail on very small sets
                        log(f"  coherence {key}: deconvolution failed ({str(exc)[-120:]}); using log library size")
                        r = heldout.coherence_test(X, var, res[key].gateway_cells, genes, cov, with_covariates=wc, n_null=n_sets, seed=0,
                                                   offset="logL")
                        off = "logL"
                    coh.append({"boundary": key, "list": lst, "with_covariates": wc, "offset": off, **r})
                    log(f"  coherence {key} {lst} (covariates {wc}): {r['observed']:.4f}, p = {r['p']:.4f}")
    R1 = pd.DataFrame(rep)
    R1.to_csv(OUT / "replication.csv", index=False)
    pd.DataFrame(coh).to_csv(OUT / "coherence.csv", index=False)
    pd.DataFrame(regs).to_csv(OUT / "curated_regulators.csv", index=False)
    return tab, R1, pd.DataFrame(regs), pd.DataFrame(coh)


def stage_boundary():
    """5. Held-out boundary-level test (see the module docstring); overdispersions and covariate effects
    fixed from the observed discovery and replication fits, so each pseudo-boundary needs score tests only."""
    m, var = with_halves()
    R = representation("confirmation", m, var, U=set(pd.read_csv(OUT / "frozen_genes.csv")["gene"].astype(str)))
    di, ci = R["disc_idx"], R["conf_idx"]
    lab_d, lab_c = m["label"].to_numpy()[di], m["label"].to_numpy()[ci]
    Xd, Xc = io.read_counts(INPUT, di), io.read_counts(INPUT, ci)
    Ld, Lc = np.asarray(Xd.sum(1)).ravel(), np.asarray(Xc.sum(1)).ravel()
    cov_d = pd.read_csv(OUT / "discovery_covariates.csv.gz", dtype={"batch": str})
    cov_c = pd.read_csv(OUT / "confirmation_covariates.csv.gz", dtype={"batch": str})
    cfg = gate2.DEConfig.locked()
    pos_d = -np.ones(m.shape[0], np.int64)
    pos_d[di] = np.arange(di.size)
    pos_c = -np.ones(m.shape[0], np.int64)
    pos_c[ci] = np.arange(ci.size)
    rows = []
    for bi, (key, a, b) in enumerate(BOUNDARIES):
        f_d, f_c = OUT / f"disc_fit_{key}.csv.gz", OUT / f"conf_fit_{key}.csv.gz"
        if not (f_d.exists() and f_c.exists()):
            rows.append({"boundary": key, "T_obs": 0, "p_boundary": 1.0, "note": "no discovery or replication set"})
            continue
        fd = gate2.FixedFit.from_fit_table(pd.read_csv(f_d), var)
        fc = gate2.FixedFit.from_fit_table(pd.read_csv(f_c), var)

        def T(gd, gc):
            """Discovery score-test calls for groups ``gd`` that replicate in the replication score test for groups ``gc``."""
            if min((gd == k).sum() for k in gate2.GROUPS) == 0:
                return 0
            sd = fd.score(Xd, gd, cov_d, cfg)
            F = gate2.frozen_lists(sd)[["gene", "direction"]]
            if not len(F) or min((gc == k).sum() for k in gate2.GROUPS) == 0:
                return 0
            sel = np.isin(fc.genes, F["gene"])
            if not sel.any():
                return 0
            fs = gate2.FixedFit(fc.genes[sel], fc.phi[sel], fc.gamma.loc[sel].reset_index(drop=True), fc.cols[sel])
            return int(confirm(fs.score(Xc, gc, cov_c, cfg), F)["confirmed"].sum())

        sd_ = np.load(OUT / f"disc_sets_{key}.npz")
        sc_ = np.load(OUT / f"conf_sets_{key}.npz")
        gd = groups_outside_contact(di.size, pos_d[sd_["gateway"]], pos_d[sd_["contact"]], lab_d, a, b)
        gc = groups_outside_contact(ci.size, pos_c[sc_["gateway"]], pos_c[sc_["contact"]], lab_c, a, b)
        T_obs = T(gd, gc)
        n_d, n_c = int((gd == "gateway").sum()), int((gc == "gateway").sum())
        med_d, med_c = float(np.median(Ld[gd == "gateway"])), float(np.median(Lc[gc == "gateway"]))
        rng = np.random.default_rng(1000 + bi)
        pidx = {p: (np.flatnonzero(lab_d == p), np.flatnonzero(lab_c == p)) for p in NULL_POPS}
        elig = [p for p in NULL_POPS if pidx[p][0].size >= 2 * n_d and pidx[p][1].size >= 2 * n_c]
        # pseudo-boundaries: one random hyperplane through a homogeneous population cuts both units and the
        # cells nearest to it form the two sets; a draw is rejected unless the median library size of each set
        # is within 20% of that of the observed set of the same unit
        Tn, tries = [], 0
        while elig and T_obs and len(Tn) < args.n_null and tries < 100 * args.n_null:
            tries += 1
            p = elig[rng.integers(len(elig))]
            pd_, pc_ = pidx[p]
            Zd, Zc = R["Z_disc"][pd_], R["Z_conf"][pc_]
            mu = np.vstack([Zd, Zc]).mean(axis=0)
            u = rng.normal(size=Zd.shape[1])
            u /= np.linalg.norm(u)
            prd, prc = (Zd - mu) @ u, (Zc - mu) @ u
            thr = float(np.quantile(np.concatenate([prd, prc]), rng.uniform(0.3, 0.7)))
            od = np.argsort(np.abs(prd - thr), kind="stable")[:n_d]
            oc = np.argsort(np.abs(prc - thr), kind="stable")[:n_c]
            if abs(np.median(Ld[pd_[od]]) / med_d - 1) > 0.2 or abs(np.median(Lc[pc_[oc]]) / med_c - 1) > 0.2:
                continue
            grp = []
            for prj, o, pidx_, n in ((prd, od, pd_, di.size), (prc, oc, pc_, ci.size)):
                rest = np.ones(prj.size, dtype=bool)
                rest[o] = False
                fa, fb = np.flatnonzero(rest & (prj < thr)), np.flatnonzero(rest & (prj >= thr))
                if fa.size > 5000:
                    fa = np.sort(rng.choice(fa, 5000, replace=False))
                if fb.size > 5000:
                    fb = np.sort(rng.choice(fb, 5000, replace=False))
                g = np.full(n, "", dtype=object)
                g[pidx_[fa]], g[pidx_[fb]], g[pidx_[o]] = "A_flank", "B_flank", "gateway"
                grp.append(g.astype(str))
            Tn.append(T(*grp))
            if len(Tn) % 50 == 0:
                log(f"  {key}: {len(Tn)} null sets")
        Tn = np.asarray(Tn)
        full = bool(Tn.size >= args.n_null)
        # T_obs = 0 gives p = 1; a boundary without a full null budget enters the family with p = 1
        p = float((1 + np.sum(Tn >= T_obs)) / (1 + Tn.size)) if (T_obs and full) else 1.0
        rows.append({"boundary": key, "T_obs": T_obs, "n_null": int(Tn.size), "full_budget": full, "p_boundary": p,
                     "eligible_populations": ";".join(elig)})
        log(f"  {key}: T_obs = {T_obs}, p = {p} ({Tn.size} pseudo-boundaries)")
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "boundary_test.csv", index=False)
    return B


def main():
    """Run the selected stages and write ``summary_<stage>.json``."""
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"input": INPUT.name, "quick": args.quick, "stage": args.stage}
    if args.stage in ("discovery", "all"):
        pools, g1, gt, fz = stage_discovery()
        summary["n_pools"] = {h: int((pools.half == h).sum()) for h in ("discovery", "confirmation")}
        summary["n_cells"] = {h: int(pools.loc[pools.half == h, "n_cells"].sum()) for h in ("discovery", "confirmation")}
        summary["discovery_gateway"] = dict(zip(g1["boundary"], g1["n_gateway"].astype(int)))
        summary["frozen_bell_valley"] = {r.boundary: [int(r.n_bell), int(r.n_valley)] for r in gt.itertuples()}
        summary["n_frozen_union"] = int(fz["gene"].nunique())
    if args.stage in ("confirmation", "all") and not args.gate1_only:
        g1, rep, regs, coh = stage_confirmation()
        summary["confirmation_gateway"] = dict(zip(g1["boundary"], g1["n_gateway"].astype(int)))
        ok = rep[rep["K_bell"] > 0] if "K_bell" in rep else rep.iloc[0:0]
        summary["confirmed_bell"] = {r.boundary: f"{int(r.confirmed_bell)}/{int(r.K_bell)}" for r in ok.itertuples() if r.K_bell}
        summary["confirmed_valley"] = {r.boundary: f"{int(r.confirmed_valley)}/{int(r.K_valley)}" for r in ok.itertuples() if r.K_valley}
        summary["bell_above_matched_null_q99"] = {r.boundary: bool(r.bell_above_null_q99) for r in ok.itertuples() if r.K_bell}
        if len(regs):
            lr, ok_ = regs[regs["listed"]], regs[~regs["listed"]]
            summary["confirmed_curated_regulators"] = {k: sorted(v.loc[v.confirmed, "gene"]) for k, v in lr.groupby("boundary")}
            summary["listed_regulators_confirmed"] = {k: f"{int(v.confirmed.sum())}/{len(v)}" for k, v in lr.groupby("boundary")}
            summary["confirmed_other_known_regulators"] = {k: sorted(v.loc[v.confirmed, "gene"]) for k, v in ok_.groupby("boundary")}
        if len(coh):
            sel = coh[(coh["list"] == "bell") & coh["with_covariates"]]
            summary["coherence_bell_p"] = dict(zip(sel["boundary"], sel["p"]))
    if args.stage == "boundary" or (args.stage == "all" and args.boundary_test):
        B = stage_boundary()
        summary["boundary_p"] = dict(zip(B["boundary"], B["p_boundary"]))
    summary["runtime_s"] = round(time.time() - t0, 1)
    io.write_json(OUT / f"summary_{args.stage}.json", summary)
    log(f"summary: {OUT / f'summary_{args.stage}.json'}")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
