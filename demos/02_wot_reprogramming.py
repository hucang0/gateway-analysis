#!/usr/bin/env python
"""WOT reprogramming (Schiebinger et al. 2019), serum and 2i/LIF: the MET|iPSC interface.

Two gateway sets are used per condition (the pair is A = MET, B = IPS). The full-depth set is selected
on the BMI-scVI latent of all counts and enters the same-library fate comparison. The count-split set
is selected on a BMI-scVI latent of the training part of a negative-binomial count split, and its
program is tested on the test part, which the selection never saw.

Stages (``--stages``; per condition):

1. ``gate1``   Interface test on the full-depth BMI-scVI latent -> full-depth set; localization test
               (contact ratio against subcluster relabelings).
2. ``split``   Negative-binomial count split within the condition (eps = 0.5; regularised gene-wise
               overdispersion); BMI-scVI on the training part (atlas profile, lambda_BMI = 8,000,
               1,479 seurat_v3 HVGs of the training part, BMI graph on all genes, seed 42; shipped as
               ``X_train``); interface test on that representation -> count-split set.
3. ``gate2``   Program test on the test part (glmGamPoi; offset log total counts + log TMM factor of the
               cell's group; S and G2/M scores from the training part and sequencing library as
               covariates; intersection-union test, BH within boundary, |log2 FC| >= 0.5); flanks:
               up to 5,000 MET and 5,000 iPSC cells outside the set; with the library factor in the
               model the gateway-flank contrasts are made within libraries.
4. ``boundary`` Boundary-level test: T (calls of the fixed-overdispersion score test) against
               pseudo-boundaries drawn by random hyperplanes in homogeneous populations (fixed
               label/day populations, ``POPULATIONS`` below) of the training-part representation;
               depth matching by binomial thinning of the test counts of each pseudo-boundary's set
               cells (not its flanks) to the observed set's library-size quantiles.
5. ``fate``    Same-library comparison: F_iPSC from transport maps (pulled back from the day-18
               iPSC cells), dichotomised at the 90th percentile of non-iPSC cells with F_iPSC > 0 on
               the same day; each gateway cell of the full-depth set matched to up to five
               MET cells of the same library and cell-cycle phase with the nearest within-library
               library-size decile (at most two apart); Mantel-Haenszel log odds ratio with a 95% CI
               from 2,000 bootstrap resamples of matched sets within days. Also the WOT pluripotency
               gene-set score on the test part for the count-split set versus same-library MET cells.
6. ``classifier`` Fully nested 5-fold classifier (gateway.classifier) of count-split gateway cells
               versus their flanks on test-part counts, against pseudo-boundary sets run through the
               identical procedure.

Inputs (``--data-dir``):
* ``prepared/wot_{serum,2i}.h5ad`` from ``data/download.py wot`` and ``data/prepare_wot.py`` (raw UMIs,
  labels, days, libraries, full-depth S/G2M/phase) and ``raw/wot/gene_sets.gmx`` (pluripotency gene set).
* Representations: the BMI-scVI latents of the paper are shipped in ``data/frozen/wot_<cond>.npz``
  (``X_bmi_joint``: full-depth latent; ``X_train``: latent of the count-split training part) and are used
  by default. ``--frozen-latent <cond>=<path>`` / ``--train-latent <cond>=<path>`` override them (``.npy``
  in prepared cell order, ``.npz`` or an h5ad with ``obsm['X_bmi_joint']``); ``--retrain-split`` trains
  BMI-scVI on the training part instead of using the shipped ``X_train``; ``--no-frozen`` ignores
  ``data/frozen``. Without a full-depth latent, full mode retrains BMI-scVI on the full-depth
  tutorial counts (counts per 10,000 rounded, the 1,479 tutorial HVGs).
* Transport maps: ``<data-dir>/tmaps/<cond>/*_<t0>_<t1>.h5ad`` (wot format). They are not part of the
  downloads; without them stage ``fate`` skips the F_iPSC comparison (the summary says so).
  ``--compute-tmaps`` computes them with wot 1.0.8 (``pip install wot==1.0.8``; CPU, hours) as in the
  Methods: ``wot.ot.OTModel(adata, day_field="day", growth_rate_field=
  "cell_growth_rate", local_pca=30, epsilon=0.05, lambda1=1, lambda2=50, growth_iters=3)`` on the tutorial
  expression input (counts per 10,000 on the 1,479 HVGs) with the tutorial growth prior
  (``growth_gs_init.txt``), then ``compute_all_transport_maps``.

Modes:
The program test always uses glmGamPoi (quasi-likelihood F test). The model has one coefficient per sequencing
library (~78 levels), which makes each fit slow, so the genes are fitted in random chunks in separate R
sessions (``--r-chunks``, default 6, ``--r-workers`` in parallel); the boundary-level T uses the score test
with dispersions and covariate effects fixed from that fit. ``--gate2-engine numpy`` replaces the
glmGamPoi calls by the NumPy NB GLM with the fixed-overdispersion score test (an approximation that runs
in minutes; it calls more genes than the quasi-likelihood F test); it is never the default.

* full (default): paper settings. 999 pseudo-boundaries, 100 classifier null sets; with ``--retrain-split``
  (or without the shipped training-part latent) BMI-scVI training on a GPU (about 10 min per condition,
  ~32 GB RAM). Program test: about 20 min per gene chunk on one core (six chunks;
  ~1 h with two R workers). Each nested classifier run takes 5-10 min on one core, so the 100 classifier
  nulls take about 10-15 h of CPU per condition; the 999 boundary nulls about 40 min.
* ``--quick``: serum only (unless ``--condition`` is given); never trains: the shipped, supplied or
  cached training-part latent (if there is none, the full-depth latent is used for selection and the
  summary says so); 20 pseudo-boundaries; localization with 199 relabelings; the classifier on the
  observed set only (``--quick-classifier-null N`` adds N null sets). Serum: about 10 min plus the
  glmGamPoi program test (~1 h with ``--r-workers 2``, ~20 min with ``--r-workers 6``); ~14 GB of RAM; no GPU.

Expected key outputs (paper): full-depth sets of 66 (serum) and 243 (2i/LIF) cells, contact ratio
0.018 and 0.009; count-split sets of 81 and 423 cells; held-out calls serum 3 bell + 4 valley genes,
2i/LIF 4 bell + 79 valley genes; boundary p 0.025 (serum) and 0.001 (2i/LIF) with 999 nulls; matched
gateway cells 56/66 and 198/243, top-decile F_iPSC 93% vs 41% (log-OR 2.71 [1.88, 4.83]) and 85% vs 53%
(1.90 [1.51, 2.40]); pluripotency score difference 0.15 and 0.19; nested classifier AUROC 0.86 and 0.87
(AUPRC 0.09 and 0.36), null 95th percentiles 0.66 and 0.65.

Outputs (``--out-dir``): ``summary_<cond>.json`` (and ``summary.json`` with all conditions). Keys
(code names): ``gate1_frozen.n_gateway`` (full-depth set), ``localization.contact_ratio`` / ``p``,
``gate1_countsplit.n_gateway`` (count-split set), ``gate2.n_bell`` / ``n_valley`` / ``bell_genes``,
``boundary.p_boundary``, ``fate_frozen_set`` (``n_sets`` matched gateway cells, ``pct_top_gateway``,
``pct_top_controls``, ``mh_log_or``, ``ci_lo``, ``ci_hi``), ``pluripotency_countsplit_set.mean_diff`` and
``classifier`` (``auroc``, ``auprc``, ``null_auroc_q95``, ``p_auroc``); the per-gene program-test table
``wot_<cond>_gate2_testpart.csv.gz``; latents and F_iPSC in ``cache/``.

Usage:
    python demos/02_wot_reprogramming.py --data-dir data --out-dir outputs/02_wot --quick
    python demos/02_wot_reprogramming.py --data-dir data --out-dir outputs/02_wot --quick --condition 2i --stages gate1 split
    python demos/02_wot_reprogramming.py --data-dir data --out-dir outputs/02_wot --condition both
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
ap.add_argument("--out-dir", default="outputs/02_wot")
ap.add_argument("--condition", choices=["serum", "2i", "both"], default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--seed", type=int, default=0, help="seed of interface-test permutations and the classifier folds")
ap.add_argument("--stages", nargs="*", default=["gate1", "split", "gate2", "boundary", "fate", "classifier"])
ap.add_argument("--frozen-latent", action="append", default=[], metavar="COND=PATH",
                help="full-depth latent (default: X_bmi_joint of data/frozen/wot_<cond>.npz)")
ap.add_argument("--train-latent", action="append", default=[], metavar="COND=PATH",
                help="training-part latent (default: X_train of data/frozen/wot_<cond>.npz)")
ap.add_argument("--retrain-split", action="store_true",
                help="train BMI-scVI on the training part instead of using the shipped training-part latent")
ap.add_argument("--frozen-dir", default=None, help="folder with the shipped latents (default: data/frozen of the repository)")
ap.add_argument("--no-frozen", action="store_true", help="ignore the shipped latents in data/frozen")
ap.add_argument("--n-null", type=int, default=None, help="pseudo-boundaries (full 999, quick 20)")
ap.add_argument("--n-classifier-null", type=int, default=None, help="classifier null sets (full 100, quick 0)")
ap.add_argument("--quick-classifier-null", type=int, default=0)
ap.add_argument("--gate2-engine", choices=["glmgampoi", "numpy"], default="glmgampoi",
                help="glmGamPoi quasi-likelihood F test (default, as in the Methods) or, as an explicitly "
                     "labelled approximation, the NumPy NB GLM with the fixed-overdispersion score test")
ap.add_argument("--r-chunks", type=int, default=6, help="glmGamPoi gene chunks (separate R sessions)")
ap.add_argument("--r-workers", type=int, default=None, help="parallel R sessions (default: --threads)")
ap.add_argument("--compute-tmaps", action="store_true", help="compute transport maps with wot (CPU, hours)")
args = ap.parse_args()

from gateway import limit_threads  # noqa: E402

limit_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

from gateway import fate as gfate  # noqa: E402
from gateway import gate1 as g1  # noqa: E402
from gateway import gate2 as g2  # noqa: E402
from gateway import io, localization, nulls  # noqa: E402
from gateway.cellcycle import cell_cycle_scores  # noqa: E402
from gateway.config import section  # noqa: E402
import _frozen  # noqa: E402  (demos/_frozen.py)

A, B = "MET", "IPS"
SPLIT_SEED0 = {"serum": 1000, "2i": 2000}       # count-split seed of row chunk c: SEED0 + c (chunks of 20,000 cells)
NULL_SEED = {"serum": 10000, "2i": 20000}       # pseudo-boundary j in population P<p>: base + 1000 p + j
MATCH_SEED, BOOT_SEED_FATE, BOOT_SEED_PLURI = 12011, 12021, 12031
CHUNK = 20000
# Homogeneous populations for pseudo-boundaries: (name, label, sampling days); fixed from labels and days only.
POPULATIONS = {
    "serum": [("P1", "MET", [5.0]), ("P2", "MET", [7.0]), ("P3", "Stromal", [15.5]),
              ("P4", "IPS", [15.5, 16.0, 16.5, 17.0, 17.5, 18.0]), ("P5", "Epithelial", [16.5, 17.0, 17.5, 18.0]),
              ("P6", "", [3.0])],
    "2i": [("P1", "MET", [5.0]), ("P2", "MET", [7.0]), ("P3", "Stromal", [9.5, 10.0, 10.5]),
           ("P4", "IPS", [15.5]), ("P5", "IPS", [17.0]), ("P6", "", [3.0])],
}


def log(msg):
    print(f"[wot {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kv(items):
    """``['serum=a.npz', '2i=b.npz']`` -> ``{'serum': 'a.npz', '2i': 'b.npz'}`` (``--frozen-latent``, ``--train-latent``)."""
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        out[k] = v
    return out


# ----------------------------------------------------------------------------- inputs
class Condition:
    """Cell metadata of one condition (prepared by data/prepare_wot.py); counts are read on demand."""

    def __init__(self, data_dir: Path, cond: str):
        self.cond = cond
        self.path = data_dir / "prepared" / f"wot_{cond}.h5ad"
        if not self.path.exists():
            sys.exit(f"missing {self.path}: run python data/prepare_wot.py --data-dir {data_dir}")
        import anndata as ad

        a = ad.read_h5ad(self.path, backed="r")
        self.obs = a.obs.copy()
        self.genes = np.asarray(a.var_names).astype(str)
        self.hvg = a.var["wot_hvg"].to_numpy().astype(bool)
        a.file.close()
        self.names = np.asarray(self.obs.index).astype(str)
        self.n = self.names.size
        self.labels = self.obs["wot_fine"].astype(str).to_numpy()
        self.day = self.obs["day"].to_numpy(float)
        self.library = self.obs["library"].astype(str).to_numpy()
        self.L = self.obs["L"].to_numpy(float)

    def counts(self):
        return io.read_counts(self.path)


def load_latent(spec: str | None, names: np.ndarray, what: str, key: str = "X_bmi_joint"):
    """Latent given on the command line (``.npy``, ``.npz`` or h5ad); (None, None) if not given."""
    if not spec:
        return None, None
    path = Path(spec)
    if not path.exists():
        sys.exit(f"{what}: {path} does not exist")
    try:
        return _frozen.read_latent(path, names, key=key), path.name
    except (ValueError, KeyError) as exc:
        sys.exit(f"{what}: {exc}")


def shipped_latent(cond: str, key: str, names: np.ndarray):
    """Latent ``key`` of the shipped ``data/frozen/wot_<cond>.npz``; (None, None) if absent."""
    f = _frozen.frozen_file(f"wot_{cond}", args.frozen_dir, args.no_frozen)
    if f is None or not _frozen.has_key(f, key):
        return None, None
    return _frozen.read_frozen(f, key, names), f"{f.name} ({key}, shipped)"


# ----------------------------------------------------------------------------- count split
def theta_chunked(X: sparse.csr_matrix, L: np.ndarray) -> np.ndarray:
    """gateway.split.estimate_theta from row-chunked sufficient statistics (same formulas, less memory)."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    cfg = section("split")
    G = X.shape[1]
    colsum, sum_x2, sum_xL = np.zeros(G), np.zeros(G), np.zeros(G)
    for a in range(0, X.shape[0], CHUNK):
        Xc = X[a:a + CHUNK].astype(np.float64)
        colsum += np.asarray(Xc.sum(axis=0)).ravel()
        sum_x2 += np.asarray(Xc.multiply(Xc).sum(axis=0)).ravel()
        sum_xL += np.asarray(Xc.T @ L[a:a + CHUNK]).ravel()
    tmax, tmin = cfg["theta_max"], cfg["theta_min"]
    p = colsum / L.sum()
    sum_mu2 = (L**2).sum() * p**2
    excess = sum_x2 - 2 * sum_xL * p + sum_mu2 - L.sum() * p
    with np.errstate(divide="ignore", invalid="ignore"):
        th = np.where(excess > 0, sum_mu2 / excess, tmax)
    th = np.clip(np.nan_to_num(th, nan=tmax, posinf=tmax), 1e-3, tmax)
    gmean = colsum / X.shape[0]
    ok = (gmean >= 1e-3) & (th < tmax)
    fit = lowess(np.log(th[ok]), np.log(gmean[ok]), frac=cfg["theta_lowess_frac"], return_sorted=True)
    xs, uniq = np.unique(fit[:, 0], return_index=True)
    out = np.full_like(th, tmax)
    has = gmean > 0
    out[has] = np.exp(np.interp(np.log(gmean[has]), xs, fit[uniq, 1]))
    return np.clip(out, tmin, tmax)


def count_split(X: sparse.csr_matrix, L: np.ndarray, cond: str):
    """Negative-binomial count split (eps of the locked profile) in row chunks of 20,000 cells, with one
    gene-wise overdispersion estimated on all cells. Returns (training part, test part, theta)."""
    from gateway.split import nb_countsplit

    theta = theta_chunked(X, L)
    tr, te = [], []
    for ci, a in enumerate(range(0, X.shape[0], CHUNK)):
        Xtr, Xte = nb_countsplit(X[a:a + CHUNK], eps=section("split")["epsilon"], theta=theta, seed=SPLIT_SEED0[cond] + ci)
        tr.append(Xtr.astype(np.float32))
        te.append(Xte.astype(np.float32))
    return sparse.vstack(tr, format="csr"), sparse.vstack(te, format="csr"), theta


# ----------------------------------------------------------------------------- Program-test helpers
def fixed_fit_recentred(fit: pd.DataFrame, genes, batch_levels) -> g2.FixedFit:
    """FixedFit with per-gene batch effects re-centred: glmGamPoi gives very large coefficients to batch
    levels in which a gene is never detected relative to the reference library; the score test is
    invariant to adding a per-gene constant to all batch levels, so each gene's effects (reference = 0,
    made explicit) are shifted by their median over levels."""
    names, phi, gamma = g2.fixed_parameters_from_fit(fit)
    gamma = gamma.fillna(0.0).copy()
    bcols = [c for c in gamma.columns if c.startswith("batch")]
    if bcols:
        present = {c[len("batch"):] for c in bcols}
        ref = sorted(set(map(str, batch_levels)) - present)
        Bm = gamma[bcols].to_numpy(dtype=np.float64)
        allB = np.column_stack([Bm] + [np.zeros(Bm.shape[0])] * len(ref))
        shift = np.median(allB, axis=1)
        gamma[bcols] = Bm - shift[:, None]
        for r in ref:
            gamma[f"batch{r}"] = -shift
    pos = {x: j for j, x in enumerate(np.asarray(genes).astype(str))}
    return g2.FixedFit(names, np.nan_to_num(phi, nan=0.0), gamma, np.array([pos[x] for x in names], dtype=np.int64))


def _fast_covariate_offset(gamma: pd.DataFrame, cov: pd.DataFrame) -> np.ndarray:
    """Same result as gateway.gate2._covariate_offset; the batch part is one lookup instead of a loop
    over the ~78 library levels (speed only)."""
    total = np.zeros((len(cov), len(gamma)))
    bcols = []
    for col in gamma.columns:
        if col in cov.columns and np.issubdtype(cov[col].dtype, np.number):
            total += cov[col].to_numpy()[:, None] * gamma[col].to_numpy()[None, :]
        elif col.startswith("batch") and "batch" in cov.columns:
            bcols.append(col)
    if bcols:
        levels = pd.Index([c[len("batch"):] for c in bcols])
        Gb = np.vstack([gamma[bcols].to_numpy(dtype=np.float64).T, np.zeros((1, len(gamma)))])
        ix = levels.get_indexer(cov["batch"].astype(str).to_numpy())
        ix[ix < 0] = len(bcols)
        total += Gb[ix]
    return total


# the score test of gateway.gate2 (FixedFit.score) calls _covariate_offset for the observed set and for every
# pseudo-boundary; the version above gives the same offsets faster for the ~78 library levels of this design
g2._covariate_offset = _fast_covariate_offset


def gate2_glmgampoi_chunked(Xs, genes, grp, cov, cfg, n_chunks: int, workers: int, seed: int = 0):
    """glmGamPoi program test with the genes fitted in random chunks in separate R sessions (the model has one
    coefficient per sequencing library, which makes a single fit over all genes slow). The group-blind
    detection filter is applied first; the retained genes are permuted (seed 0) and split into
    ``n_chunks``; every chunk uses the offset computed on all genes. Chunking changes only the gene set
    over which glmGamPoi's quasi-likelihood shrinkage is estimated."""
    from concurrent.futures import ThreadPoolExecutor

    n = Xs.shape[0]
    det = np.asarray((Xs > 0).sum(axis=0)).ravel()
    keep = np.flatnonzero(det >= max(cfg.min_cells, int(np.ceil(cfg.min_detect_frac * n))))
    keep = np.random.default_rng(seed).permutation(keep)
    chunks = [np.sort(c) for c in np.array_split(keep, max(1, n_chunks))]
    off = g2.job_offsets(Xs, [np.arange(n)], [grp], cfg.offset)[0]
    job = [{"cells": np.arange(n), "group": grp, "offset": off}]

    def one(cols):
        return g2.run_glmgampoi(Xs[:, cols], genes[cols], cov, job, cfg, mode="defit")[0]

    with ThreadPoolExecutor(max(1, min(workers, len(chunks)))) as ex:
        outs = list(ex.map(one, chunks))
    res = pd.concat([o[0] for o in outs], ignore_index=True)
    fit = pd.concat([o[1] for o in outs], ignore_index=True).fillna(0.0)
    called = g2.call_genes(res, cfg)
    called.attrs.update(outs[0][0].attrs)
    called.attrs["T"] = g2.boundary_T(called)
    called.attrs["engine"] = f"glmGamPoi, {len(chunks)} gene chunks"
    return called, fit


def gate2_numpy(Xs, genes, grp, cov, cfg):
    """Quick engine: the same NB model fitted with the NumPy GLM (gateway.nbglm; glmGamPoi's fitting
    sequence with the Cox-Reid adjustment), then the fixed-overdispersion score test for the calls.
    Returns (called table, FixedFit)."""
    from gateway import nbglm

    n = Xs.shape[0]
    det = np.asarray((Xs > 0).sum(axis=0)).ravel()
    gidx = np.flatnonzero(det >= max(cfg.min_cells, int(np.ceil(cfg.min_detect_frac * n))))
    off = g2.job_offsets(Xs, [np.arange(n)], [grp], cfg.offset)[0]
    fit = nbglm.fit(Xs[:, gidx], off, grp, {"S": cov["S"].to_numpy(), "G2M": cov["G2M"].to_numpy()}, cov["batch"].to_numpy())
    gamma = pd.DataFrame(fit["gamma"], columns=fit["gamma_names"])
    ff = g2.FixedFit(np.asarray(genes)[gidx], fit["phi"], gamma, gidx)
    called = ff.score(Xs, grp, cov, cfg)
    called.attrs["engine"] = "NumPy NB GLM + score test (quick)"
    called.attrs["covariates_used"] = ";".join(fit["design"]["cont"] + (["batch"] if len(fit["design"]["batch_levels"]) > 1 else []))
    return called, ff


def thin_targets(L_null: np.ndarray, L_obs: np.ndarray) -> np.ndarray:
    """Quantile-matched target library sizes: the null cell of rank r gets the observed (r + 0.5)/n quantile."""
    r = np.argsort(np.argsort(np.asarray(L_null, float), kind="stable"), kind="stable")
    return np.quantile(np.asarray(L_obs, float), (r + 0.5) / len(L_null))


def thin_rows(U: sparse.csr_matrix, target: np.ndarray, seed: int) -> sparse.csr_matrix:
    """Binomial thinning of each row (all genes) by min(1, target / row total)."""
    U = sparse.csr_matrix(U)
    L = np.asarray(U.sum(axis=1)).ravel()
    f = np.minimum(1.0, np.asarray(target, float) / np.maximum(L, 1))
    rng = np.random.default_rng(seed)
    y = rng.binomial(np.rint(U.data).astype(np.int64), np.repeat(f, np.diff(U.indptr)))
    V = sparse.csr_matrix((y.astype(np.float32), U.indices.copy(), U.indptr.copy()), shape=U.shape)
    V.eliminate_zeros()
    return V


def set_matrix(X_test, gw, fa, fb, thin=None):
    """Test-part rows of a (gateway, A-flank, B-flank) set, groups; ``thin`` = (observed L, seed) thins the
    contact rows to the observed set's library-size quantiles."""
    rows = np.concatenate([gw, fa, fb]).astype(np.int64)
    X = X_test[rows]
    if thin is not None and gw.size:
        Lc = np.asarray(X[:gw.size].sum(axis=1)).ravel()
        X = sparse.vstack([thin_rows(X[:gw.size], thin_targets(Lc, thin[0]), thin[1]), X[gw.size:]], format="csr")
    grp = np.repeat(["gateway", "A_flank", "B_flank"], [gw.size, fa.size, fb.size])
    return rows, sparse.csr_matrix(X), grp


def pseudo_boundary_sets(C: Condition, Z, n_obs: int, n_draws: int):
    """Hyperplane pseudo-boundaries in the fixed populations, round robin; a draw with a flank of fewer
    than 10 cells is redrawn (seed + 100,000 t, t = 1..5); populations too small for the set hand their
    draws to the next one. Returns list of (population, contact, flank_a, flank_b, thin seed)."""
    pops = {}
    for name, lab, days in POPULATIONS[C.cond]:
        pops[name] = np.flatnonzero((C.labels == lab) & np.isin(C.day, days))
    names = list(pops)
    elig = [n for n in names if pops[n].size >= n_obs + 200]
    if not elig:
        raise RuntimeError(f"no population can host a pseudo-boundary of {n_obs} cells")
    out = []
    for j in range(n_draws):
        k = j % len(names)
        while names[k % len(names)] not in elig:
            k += 1
        pname = names[k % len(names)]
        seed0 = NULL_SEED[C.cond] + 1000 * int(pname[1:]) + j
        for t in range(6):
            pb = nulls.hyperplane_pseudo_boundaries(Z, {pname: pops[pname]}, n_obs, 1, seed=seed0 + 100000 * t)[0][0]
            if min(pb.flank_a.size, pb.flank_b.size) >= 10:
                break
        out.append((pname, pb.contact, pb.flank_a, pb.flank_b, seed0 + 100000 * t + 7))
    return out


# ----------------------------------------------------------------------------- matching statistics
def pct_scores(X: sparse.csr_matrix, genes, gene_set, names) -> np.ndarray:
    """scanpy score_genes (50 control genes, 25 expression bins) on log1p(counts per 10,000)."""
    import anndata as ad
    import scanpy as sc

    L = np.asarray(X.sum(axis=1)).ravel()
    Xn = sparse.diags(1e4 / np.maximum(L, 1)) @ sparse.csr_matrix(X, dtype=np.float32)
    Xn = sparse.csr_matrix(Xn, dtype=np.float32)
    Xn.data = np.log1p(Xn.data)
    Aa = ad.AnnData(X=Xn, obs=pd.DataFrame(index=names), var=pd.DataFrame(index=genes))
    sc.settings.verbosity = 0
    sc.tl.score_genes(Aa, [g for g in gene_set if g in set(genes)], ctrl_size=50, n_bins=25, random_state=0, use_raw=False,
                      score_name="sc")
    return Aa.obs["sc"].to_numpy(float)


def matched_mean_difference(x, gateway, controls, day, n_boot=2000, seed=0):
    """Mean over matched sets of x(gateway cell) - mean x(its controls), with a percentile 95% CI from
    ``n_boot`` bootstrap resamples of matched sets within days (gateway cells without controls dropped)."""
    sets = [(g, c) for g, c in zip(gateway, controls) if c.size]
    if not sets:
        return {"n_sets": 0}
    g = np.array([s[0] for s in sets])
    d = np.array([x[gg] - x[c].mean() for gg, c in sets])
    rng = np.random.default_rng(seed)
    strata = np.asarray(day)[g]
    idx = np.empty((n_boot, g.size), dtype=np.int64)
    for s in pd.unique(strata):
        pos = np.flatnonzero(strata == s)
        idx[:, pos] = pos[rng.integers(0, pos.size, size=(n_boot, pos.size))]
    bm = np.sort(d[idx].mean(axis=1))
    lo, hi = bm[int(np.floor(0.025 * n_boot))], bm[int(np.ceil(0.975 * n_boot)) - 1]
    return {"n_sets": int(g.size), "mean_diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def transport_windows(tdir: Path):
    """Transport maps in ``tdir`` sorted by time: (t0, t1, path) per window and lazy readers that load
    one map at a time as (source ids, target ids, dense matrix) for gateway.fate.pull_back_fate."""
    import re

    pat = re.compile(r"_([0-9.]+)_([0-9.]+)\.h5ad$")
    ws = []
    for p in sorted(tdir.glob("*.h5ad")):
        m = pat.search(p.name)
        if m:
            ws.append((float(m.group(1)), float(m.group(2)), p))
    ws.sort()

    class Lazy:
        """One transport map, read only when unpacked as (source ids, target ids, matrix)."""

        def __init__(self, path):
            self.path = path

        def __iter__(self):
            import anndata as ad

            a = ad.read_h5ad(self.path)
            T = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
            return iter((np.asarray(a.obs_names).astype(str), np.asarray(a.var_names).astype(str), T))

    return ws, [Lazy(p) for _, _, p in ws]


def compute_tmaps(C: Condition, X: sparse.csr_matrix, data_dir: Path, tdir: Path):
    """Transport maps with wot 1.0.8 and the Methods' settings on the tutorial expression input
    (counts per 10,000 of the full counts ``X``, rounded, on the tutorial HVGs) and the tutorial growth prior."""
    import anndata as ad
    import wot

    growth = pd.read_csv(data_dir / "raw" / "wot" / "growth_gs_init.txt", sep=None, engine="python")
    growth = growth.set_index(growth.columns[0])["cell_growth_rate"].astype(float).reindex(C.names)
    Xn = sparse.diags(1e4 / C.L) @ sparse.csr_matrix(X[:, np.flatnonzero(C.hvg)], dtype=np.float64)
    Xn.data = np.rint(Xn.data)
    a = ad.AnnData(X=sparse.csr_matrix(Xn), obs=pd.DataFrame({"day": C.day, "cell_growth_rate": growth.to_numpy()},
                                                                index=C.names), var=pd.DataFrame(index=C.genes[C.hvg]))
    tdir.mkdir(parents=True, exist_ok=True)
    model = wot.ot.OTModel(a, day_field="day", growth_rate_field="cell_growth_rate", local_pca=30, growth_iters=3, epsilon=0.05,
                           lambda1=1.0, lambda2=50.0)
    model.compute_all_transport_maps(tmap_out=str(tdir / f"tmap_{C.cond}"))


# ----------------------------------------------------------------------------- one condition
def run_condition(cond: str, out: Path, data_dir: Path) -> dict:
    """All selected stages for one condition; returns the condition's summary (see the module docstring)."""
    t_start = time.time()
    quick = args.quick
    n_null = args.n_null if args.n_null is not None else (20 if quick else section("boundary_test")["n_null"])
    n_clf_null = args.n_classifier_null if args.n_classifier_null is not None else (args.quick_classifier_null if quick else 100)
    C = Condition(data_dir, cond)
    S: dict = {"condition": cond, "n_cells": C.n, "mode": "quick" if quick else "full"}
    params = g1.Gate1Params.locked()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    log(f"{cond}: {C.n} cells, {C.genes.size} genes")

    # ---------------------------------------------------------------- 0. full-depth representation
    # order: --frozen-latent, the shipped X_bmi_joint, a latent cached by an earlier run, retraining (full mode)
    X = None
    Zf, src = load_latent(kv(args.frozen_latent).get(cond), C.names, "frozen latent")
    if Zf is None:
        Zf, src = shipped_latent(cond, "X_bmi_joint", C.names)
    if Zf is None and (cache / f"wot_{cond}_frozen_retrained.npy").exists():
        Zf, src = np.load(cache / f"wot_{cond}_frozen_retrained.npy"), "retrained (cache)"
    if Zf is None:
        if quick:
            sys.exit("quick mode needs a frozen latent (data/frozen/wot_<cond>.npz or --frozen-latent)")
        from gateway.bmi_scvi import fit_model, training_profile
        from gateway.graphs import bmi_graph

        log("no frozen latent: training BMI-scVI on the full-depth tutorial counts (counts per 10,000, rounded)")
        X = C.counts()
        Xn = sparse.diags(1e4 / C.L) @ sparse.csr_matrix(X, dtype=np.float64)
        Xn.data = np.rint(Xn.data)
        Xn = sparse.csr_matrix(Xn, dtype=np.float32)
        idx_g, w_g, _, _ = bmi_graph(Xn)
        model = fit_model(Xn[:, np.flatnonzero(C.hvg)], C.genes[C.hvg], idx_g, w_g,
                          section("bmi_scvi")["lambda_bmi"]["wot"], training_profile("atlas"), seed=42)
        Zf, src = model.get_latent_representation().astype(np.float32), "retrained"
        np.save(cache / f"wot_{cond}_frozen_retrained.npy", Zf)
        del Xn, model
    S["frozen_latent"] = src
    log(f"frozen full-depth latent: {src}")

    # ---------------------------------------------------------------- 1. Interface test on the full-depth latent (full-depth set)
    idx_f, dist_f = g1.knn_graph(Zf, k=params.k, n_jobs=args.threads)
    r_f = g1.gate1(C.labels, A, B, Z=Zf, params=params, idx=idx_f, dist=dist_f, seed=args.seed)
    gw_f = np.asarray(r_f.gateway_cells, dtype=np.int64)
    ct_f = np.union1d(np.asarray(r_f.contact_cells, dtype=np.int64), gw_f)
    S["gate1_frozen"] = {"passed": r_f.passed, "J": r_f.coherence["J"], "n_contact": r_f.n_contact, "n_gateway": r_f.n_gateway,
                         "flagged_third_state": r_f.flagged, "n_MET_labelled": int((C.labels[gw_f] == A).sum()),
                         "frac_days_9_to_13.5": float(np.mean((C.day[gw_f] >= 9) & (C.day[gw_f] <= 13.5))) if gw_f.size else None}
    log(f"Interface test (frozen): {S['gate1_frozen']}")
    if "gate1" in args.stages and r_f.passed:
        loc = localization.localization_test(idx_f, C.labels, A, B, n_perm=199 if quick else None, seed=args.seed)
        S["localization"] = {k: loc[k] for k in ("contact_ratio", "n_contact", "resolution", "n_subclusters", "null_q05", "p")}
        log(f"localization: {S['localization']}")
    del idx_f, dist_f

    if not set(args.stages) & {"split", "gate2", "boundary", "fate", "classifier"}:
        return S
    if X is None:
        X = C.counts()

    # ---------------------------------------------------------------- 2. count split, training-part representation
    t0 = time.time()
    X_train, X_test, theta = count_split(X, C.L, cond)
    del X
    L_test = np.asarray(X_test.sum(axis=1)).ravel()
    S["split"] = {"eps": section("split")["epsilon"], "median_L_train": float(np.median(np.asarray(X_train.sum(axis=1)))),
                  "median_L_test": float(np.median(L_test)), "theta_median": float(np.median(theta)), "seconds": round(time.time() - t0)}
    log(f"count split: {S['split']}")
    # order: --train-latent, the shipped X_train (unless --retrain-split), a cached latent, training (full mode)
    Zt, src_t = load_latent(kv(args.train_latent).get(cond), C.names, "training latent", key="X_train")
    if Zt is None and not args.retrain_split:
        Zt, src_t = shipped_latent(cond, "X_train", C.names)
    if Zt is None and (cache / f"wot_{cond}_train_latent.npy").exists():
        Zt, src_t = np.load(cache / f"wot_{cond}_train_latent.npy"), "trained (cache)"
    if Zt is None and not quick:
        from gateway.bmi_scvi import train_bmi_scvi

        log("training BMI-scVI on the training part (GPU recommended)")
        tr = train_bmi_scvi(X_train, C.genes, n_hvg=int(C.hvg.sum()), lambda_bmi=section("bmi_scvi")["lambda_bmi"]["wot"],
                            profile="atlas", seed=42)
        Zt, src_t = tr["Z"], "trained"
        np.save(cache / f"wot_{cond}_train_latent.npy", Zt)
        S["training"] = {k: tr[k] for k in ("graph_seconds", "fit_seconds", "epochs")}
    if Zt is None:
        log("quick mode without a training-part latent: selecting on the frozen latent (it saw the test counts)")
        Zt, src_t = Zf, "frozen latent (quick approximation; not a held-out selection)"
    S["selection_latent"] = src_t
    log(f"training-part latent: {src_t}")
    # interface test on the training-part representation -> count-split set (the set whose program is tested)
    idx_t, dist_t = g1.knn_graph(Zt, k=params.k, n_jobs=args.threads)
    r_t = g1.gate1(C.labels, A, B, Z=Zt, params=params, idx=idx_t, dist=dist_t, seed=args.seed)
    gw_c = np.asarray(r_t.gateway_cells, dtype=np.int64)
    ct_c = np.union1d(np.asarray(r_t.contact_cells, dtype=np.int64), gw_c)
    S["gate1_countsplit"] = {"passed": r_t.passed, "n_contact": r_t.n_contact, "n_gateway": r_t.n_gateway,
                             "flagged_third_state": r_t.flagged,
                             "labels": pd.Series(C.labels[gw_c]).replace("", "(unlabelled)").value_counts().to_dict()}
    log(f"Interface test (training part): {S['gate1_countsplit']}")
    del idx_t, dist_t

    # program-test groups of the count-split set: gateway cells, MET and iPSC flanks outside the set
    groups = g2.make_groups(C.n, gw_c, C.labels, A, B)
    gw = np.flatnonzero(groups == "gateway")
    fa = np.flatnonzero(groups == "A_flank")
    fb = np.flatnonzero(groups == "B_flank")
    S_tr = G_tr = None
    if r_t.passed and set(args.stages) & {"gate2", "boundary"}:
        # cell-cycle covariates from the training part, so the test part enters only the gene test
        S_tr, G_tr, _ = cell_cycle_scores(X_train, C.genes, seed=0, column="mouse_wot_release")

    # ---------------------------------------------------------------- 3. Program test on the test part
    ff = None
    cfg = g2.DEConfig.locked()
    if r_t.passed and "gate2" in args.stages:
        t0 = time.time()
        rows, Xs, grp = set_matrix(X_test, gw, fa, fb)
        cov = g2.covariates_frame(Xs, S=S_tr[rows], G2M=G_tr[rows], batch=C.library[rows])
        engine = args.gate2_engine
        if engine == "glmgampoi":
            called, fit = gate2_glmgampoi_chunked(Xs, C.genes, grp, cov, cfg, args.r_chunks, args.r_workers or args.threads)
            ff = fixed_fit_recentred(fit, C.genes, np.unique(C.library[rows]))
            # observed T of the score test, the statistic that is compared with the pseudo-boundaries
            sc_obs = ff.score(Xs, grp, cov, cfg)
        else:
            called, ff = gate2_numpy(Xs, C.genes, grp, cov, cfg)
            sc_obs = called
        called.to_csv(out / f"wot_{cond}_gate2_testpart.csv.gz", index=False)
        S["gate2"] = {"n_gateway": int(gw.size), "n_A_flank": int(fa.size), "n_B_flank": int(fb.size),
                      "n_tested": int(len(called)), "n_bell": int(called["bell"].sum()), "n_valley": int(called["valley"].sum()),
                      "bell_genes": called.loc[called["bell"], "gene"].tolist(),
                      "valley_genes_first20": called.loc[called["valley"], "gene"].tolist()[:20],
                      "engine": called.attrs.get("engine"),
                      "covariates_used": called.attrs.get("covariates_used"), "T_calls": int(called.attrs["T"]),
                      "T_score": int(sc_obs.attrs["T"]), "seconds": round(time.time() - t0)}
        log(f"Program test: {S['gate2']['n_bell']} bell, {S['gate2']['n_valley']} valley; T_score {S['gate2']['T_score']}")

    # ---------------------------------------------------------------- 4. boundary-level test
    # the same pseudo-boundary sets serve the boundary-level test and the classifier null
    null_sets = []
    if r_t.passed and (("boundary" in args.stages and ff is not None) or "classifier" in args.stages):
        null_sets = pseudo_boundary_sets(C, Zt, int(gw.size), max(n_null if "boundary" in args.stages else 0, n_clf_null))
    if r_t.passed and "boundary" in args.stages and ff is not None:
        t0 = time.time()
        ref_L = L_test[gw]
        T_obs = S["gate2"]["T_score"]
        Tn = []
        if T_obs > 0:
            for pname, c, a_, b_, tseed in null_sets[:n_null]:
                rows_n, Xn, grp_n = set_matrix(X_test, c, a_, b_, thin=(ref_L, tseed))
                cov_n = pd.DataFrame({"log_L": np.log(np.maximum(np.asarray(Xn.sum(axis=1)).ravel(), 1)), "S": S_tr[rows_n],
                                      "G2M": G_tr[rows_n], "batch": C.library[rows_n]})
                Tn.append(int(ff.score(Xn, grp_n, cov_n, cfg).attrs["T"]))
        Tn = np.asarray(Tn)
        S["boundary"] = {"T_obs": T_obs, "n_null": int(Tn.size),
                         "p_boundary": float((1 + np.sum(Tn >= T_obs)) / (1 + Tn.size)) if T_obs > 0 else 1.0,
                         "null_T_q95": float(np.quantile(Tn, 0.95)) if Tn.size else None,
                         "null_T_first10": Tn[:10].tolist(), "seconds": round(time.time() - t0)}
        log(f"boundary test: {S['boundary']}")

    # ---------------------------------------------------------------- 5. same-library comparisons
    # F_iPSC for the full-depth set; pluripotency score on the test part for the count-split set
    if "fate" in args.stages:
        tdir = data_dir / "tmaps" / cond
        if args.compute_tmaps and not list(tdir.glob("*.h5ad")):
            log("computing transport maps with wot (hours)")
            compute_tmaps(C, X_train + X_test, data_dir, tdir)
        ws, lazies = transport_windows(tdir)
        if ws:
            t0 = time.time()
            major = C.obs["wot_major_simple"].astype(str).to_numpy()
            terminal = (C.day == max(w[1] for w in ws)) & (major == "IPS")
            F = gfate.pull_back_fate(C.names, C.day, terminal, lazies)
            np.save(cache / f"wot_{cond}_F_iPSC.npy", F)
            Y, _ = gfate.fate_top_decile(F, C.day, C.labels == "IPS")
            phase = C.obs["phase_full"].astype(str).to_numpy()
            dec = gfate.within_library_decile(C.library, C.L)
            ctrl = gfate.match_controls(gw_f, (C.labels == A) & ~np.isin(np.arange(C.n), ct_f), C.library, phase, dec, seed=MATCH_SEED)
            eff = gfate.matched_effect(Y, gw_f, ctrl, C.day, n_boot=2000, seed=BOOT_SEED_FATE)
            S["fate_frozen_set"] = {**eff, "n_gateway": int(gw_f.size), "n_windows": len(ws), "seconds": round(time.time() - t0)}
            log(f"F_iPSC same-library comparison: {S['fate_frozen_set']}")
        else:
            S["fate_frozen_set"] = {"note": f"no transport maps in tmaps/{cond}/ (see --compute-tmaps)"}
        gmx = data_dir / "raw" / "wot" / "gene_sets.gmx"
        if gmx.exists() and r_t.passed:
            t0 = time.time()
            plur = [g for g in pd.read_csv(gmx, sep="\t", dtype=str)["Pluripotency"].dropna().astype(str).str.strip() if g]
            x = pct_scores(X_test, C.genes, plur, C.names)
            phase = C.obs["phase_full"].astype(str).to_numpy()
            dec_t = gfate.within_library_decile(C.library, L_test)
            ctrl = gfate.match_controls(gw_c, (C.labels == A) & ~np.isin(np.arange(C.n), ct_c), C.library, phase, dec_t, seed=MATCH_SEED)
            S["pluripotency_countsplit_set"] = {**matched_mean_difference(x, gw_c, ctrl, C.day, seed=BOOT_SEED_PLURI),
                                                "n_gateway": int(gw_c.size), "seconds": round(time.time() - t0)}
            log(f"pluripotency score (test part): {S['pluripotency_countsplit_set']}")

    # ---------------------------------------------------------------- 6. nested classifier
    if r_t.passed and "classifier" in args.stages:
        from gateway.classifier import nested_cv

        def run_set(c, a_, b_, thin):
            rows, Xs, grp = set_matrix(X_test, c, a_, b_, thin=thin)

            def cc_fn(local):
                s_, g_, _ = cell_cycle_scores(X_train[rows[local]], C.genes, seed=0, column="mouse_wot_release")
                return s_, g_

            return nested_cv(Xs, grp, C.genes, cc_fn, batch=C.library[rows], seed=args.seed)

        t0 = time.time()
        real = run_set(gw, fa, fb, None)
        res = {"auroc": real["auroc"], "auprc": real["auprc"], "prevalence": real["prevalence"], "n": real["n"],
               "seconds_observed": round(time.time() - t0)}
        log(f"classifier (observed): AUROC {real['auroc']:.3f}, AUPRC {real['auprc']:.3f} ({res['seconds_observed']} s)")
        nul_auc, nul_pr = [], []
        for pname, c, a_, b_, tseed in null_sets[:n_clf_null]:
            r = run_set(c, a_, b_, (L_test[gw], tseed))
            nul_auc.append(r["auroc"])
            nul_pr.append(r["auprc"])
            log(f"classifier null {len(nul_auc)}/{n_clf_null}: AUROC {r['auroc']:.3f}")
        if nul_auc:
            na, npr = np.asarray(nul_auc), np.asarray(nul_pr)
            res.update(n_null=int(na.size), null_auroc_q95=float(np.quantile(na, 0.95)), null_auroc_median=float(np.median(na)),
                       null_auprc_q95=float(np.quantile(npr, 0.95)), p_auroc=float((1 + np.sum(na >= real["auroc"])) / (1 + na.size)),
                       p_auprc=float((1 + np.sum(npr >= real["auprc"])) / (1 + npr.size)))
        else:
            res["n_null"] = 0
        S["classifier"] = res
    S["runtime_s"] = round(time.time() - t_start)
    return S


def main():
    """Run each condition and write ``summary_<cond>.json`` and ``summary.json``."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    cond = args.condition or ("serum" if args.quick else "both")
    conds = ["serum", "2i"] if cond == "both" else [cond]
    # R is needed only by the glmGamPoi engine; --gate2-engine numpy runs the program and boundary tests in Python
    if args.gate2_engine == "glmgampoi" and set(args.stages) & {"gate2", "boundary"} and not g2._r.r_available(("glmGamPoi",)):
        sys.exit("R with glmGamPoi is required for the program test (set GATEWAY_RSCRIPT if Rscript is not on PATH)")
    summary = {"demo": "02_wot_reprogramming", "pair": f"{A}|{B}", "conditions": {}}
    for c in conds:
        summary["conditions"][c] = run_condition(c, out, data_dir)
        io.write_json(out / f"summary_{c}.json", summary["conditions"][c])
    io.write_json(out / "summary.json", summary)
    log(f"summary: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
