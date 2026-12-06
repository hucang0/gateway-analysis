"""Shared helpers of the atlas analyses in this folder: boundary-level tests and held-out replication for
kidney and pancreas (E15.5, E14.5), and the localization test of the 23 boundaries that pass the interface test.

Imported by kidney.py, kidney_tables.py, pancreas_split.py, pancreas_rep.py, localization.py and assemble.py,
and (program-test path only) by robustness/threshold_depth/genetest.py. The analysis library ``_lib.core`` is
used unchanged; "v2" in docstrings below refers to it (``v2.de`` = ``_lib.core.de``, ``v2.nulls`` =
``_lib.core.nulls``). Code added here:

* ``score_test_gpu``: float64 torch port of ``_lib.core.de.score_test`` (same gene filter, Newton steps and
  chunking), used for the many score tests of the boundary-level nulls.
* ``split_null_draws`` (count-split design) and ``held_out_disc_draws`` / ``held_out_conf_side`` (held-out
  design): depth-matched hyperplane pseudo-boundaries, following ``_lib.core.nulls``.
* ``replication_rows`` / ``matched_gene_null``: replication rate of the discovery genes in the replication unit
  and its expression-matched gene-set null.
* ``glmgampoi_defit`` / ``gate2_defit``: program test and parameter fit from one glmGamPoi fit
  (``de_glmgampoi_defit.R``).
* ``train_bmi_scvi``: BMI-scVI training with the recipe of the original atlas models.
* small utilities (Wilson interval, BH, cell-cycle scores, dataset configuration, offsets).

Environment: ``GW_THREADS`` (default thread cap, 6), ``GW_OFFSET`` (overrides the program-test offset).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

# OUT13: boundary-level tests and localization; OUT14: held-out replication (interface-test tables of each
# unit, gene tests, discovery genes, replication rates).
OUT13 = P.out("nulls/atlases")
OUT14 = P.out("heldout/atlases")
TMP_DIR = str(P.scratch("gateway_tmp"))
Path(TMP_DIR).mkdir(parents=True, exist_ok=True)

THREADS = int(os.environ.get("GW_THREADS", "6"))


def limit(n=THREADS):
    """Cap BLAS/OpenMP/numba threads at ``n`` and put the numba cache under ``scratch_dir``."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = str(n)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(P.scratch("numba_cache")))
    from _lib.core import limit_threads

    limit_threads(n)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# Boundaries whose full-data gateway set is flagged for a third state (interface test: more than 20% of a
# component's cells carry a third label); carried as a column into the output tables.
FLAGGED = {("gastrulation", "Anterior Primitive Streak|Def. endoderm"), ("kidney", "PTS3|NewPT1"), ("kidney", "PTS2|NewPT1"),
           ("kidney", "PTS1|NewPT1"), ("kidney", "PTS2|NewPT2")}


def datasets_cfg():
    return {d["name"]: d for d in json.load(open(P.CONFIG / "datasets.json"))}


def locked_params():
    from _lib.core import score

    return score.Gate1Params.from_yaml(P.CONFIG / "gate1_locked.yaml")


def boundaries27():
    return pd.read_csv(P.out("gate1_calibration") / "boundaries27.csv")


# ------------------------------------------------------------------ statistics
def bh(p):
    from _lib.core.de import bh as _bh

    return _bh(np.asarray(p, dtype=float))


def wilson(k, n, z=1.96):
    """Wilson score interval (95% by default) for k successes out of n; (nan, nan) if n = 0."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ------------------------------------------------------------------ cell cycle
def tirosh_lists():
    """S-phase and G2/M gene lists (Tirosh et al., mouse symbols) from config/genelist_tirosh_mouse.csv."""
    t = pd.read_csv(P.CONFIG / "genelist_tirosh_mouse.csv")
    s = t.loc[t["phase"] == "S", "mouse_mgi_current"].dropna().astype(str).tolist()
    g = t.loc[t["phase"] == "G2M", "mouse_mgi_current"].dropna().astype(str).tolist()
    return s, g


def cell_cycle_scores(counts, var_names, seed=0):
    """S and G2M scores (scanpy defaults, random_state=seed) on log1p(CP10k) of ``counts``."""
    import anndata as ad
    import scanpy as sc

    A = ad.AnnData(X=sparse.csr_matrix(counts, dtype=np.float32))
    A.var_names = pd.Index(np.asarray(var_names).astype(str))
    A.var_names_make_unique()
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    s, g = tirosh_lists()
    s = [x for x in s if x in A.var_names]
    g = [x for x in g if x in A.var_names]
    sc.tl.score_genes_cell_cycle(A, s_genes=s, g2m_genes=g, random_state=seed)
    return A.obs["S_score"].to_numpy(), A.obs["G2M_score"].to_numpy(), {"n_S_genes": len(s), "n_G2M_genes": len(g)}


# ------------------------------------------------------------------ GPU score test
def _covariate_offset_t(gamma: pd.DataFrame, cov: pd.DataFrame, torch, dev):
    """(cells x genes) sum of the fixed covariate effects ``gamma`` (columns as in glmGamPoi's model matrix:
    numeric covariates by name, batch levels as 'batch<level>'); torch version of ``de._covariate_offset``."""
    total = torch.zeros((len(cov), len(gamma)), dtype=torch.float64, device=dev)
    for col in gamma.columns:
        g = torch.as_tensor(gamma[col].to_numpy(dtype=np.float64), device=dev)[None, :]
        if col in cov.columns and np.issubdtype(cov[col].dtype, np.number):
            total += torch.as_tensor(cov[col].to_numpy(dtype=np.float64), device=dev)[:, None] * g
        elif col.startswith("batch") and "batch" in cov.columns:
            lvl = col[len("batch"):]
            ind = (cov["batch"].astype(str).to_numpy() == lvl).astype(np.float64)
            total += torch.as_tensor(ind, device=dev)[:, None] * g
    return total


def _sums_t(parts, eta, ph, torch):
    """NB score of the log mean ``eta`` and its derivative, summed over ``parts`` = [(Y, E)] (counts and
    exp(offset)), for fixed overdispersion ``ph``."""
    m = torch.exp(eta)[None, :]
    f = 0.0
    fp = 0.0
    for Y, E in parts:
        mu = E * m
        den = 1.0 + ph[None, :] * mu
        f = f + ((Y - mu) / den).sum(0)
        fp = fp - (mu * (1.0 + ph[None, :] * Y) / den**2).sum(0)
    return f, fp


def _group_mle_t(parts, phi, n_iter, torch):
    """Per-gene NB mean of the pooled ``parts`` with fixed overdispersion: Poisson start, then ``n_iter``
    Newton steps on the log mean (steps clipped to +-5)."""
    G = parts[0][0].shape[1]
    sy = sum(Y.sum(0) for Y, _ in parts)
    se = sum(E.expand(E.shape[0], G).sum(0) for _, E in parts)
    m = torch.where(sy > 0, sy / torch.clamp(se, min=1e-300), torch.zeros_like(sy))
    pos = torch.nonzero(sy > 0).ravel()
    if pos.numel() == 0 or n_iter == 0:
        return m
    sub = [(Y[:, pos], E if E.shape[1] == 1 else E[:, pos]) for Y, E in parts]
    ph = phi[pos]
    eta = torch.log(m[pos])
    for _ in range(n_iter):
        f, fp = _sums_t(sub, eta, ph, torch)
        step = torch.clamp(f / torch.where(fp < 0, fp, torch.full_like(fp, -1e-12)), -5, 5)
        eta = eta - step
        if float(step.abs().max()) < 1e-8:
            break
    m = m.clone()
    m[pos] = torch.exp(eta)
    return m


def score_test_gpu(counts, gene_names, groups, phi, offset, gamma=None, covars=None, cfg=None, gene_chunk=2000,
                   newton_iter=3, device="cuda", genes_subset=None):
    """Float64 torch port of ``v2.de.score_test`` (identical algorithm; validated against it).

    ``groups``: per cell 'gateway' / 'A_flank' / 'B_flank' / '' (excluded). ``phi``, ``gamma``: overdispersion and
    covariate effects fixed from a glmGamPoi fit (``fixed_from_fit``). ``offset``: per-cell natural-log
    offset over all rows of ``counts`` (an array; method names are not accepted here). ``genes_subset``:
    optional boolean mask over ``gene_names``; genes outside it are not tested (used in the replication unit,
    where only the discovery genes are needed). The detection filter is applied as in v2 on the fitted cells.
    Returns the same table as v2 (``call_genes`` applied; lfc = log2(flank / gateway)) with T in attrs.
    Runs on CPU when CUDA is not available.
    """
    import torch
    from scipy.stats import norm

    from _lib.core.de import GROUPS, DEConfig, boundary_T, call_genes

    cfg = cfg or DEConfig()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    groups = np.asarray(groups).astype(str)
    idx = {k: np.flatnonzero(groups == k) for k in GROUPS}
    cells = np.concatenate([idx[k] for k in GROUPS])
    sizes = [idx[k].size for k in GROUPS]
    bounds = np.cumsum([0] + sizes)
    sl = {k: slice(int(bounds[j]), int(bounds[j + 1])) for j, k in enumerate(GROUPS)}
    X = sparse.csr_matrix(counts)[cells]
    off = np.asarray(offset, dtype=np.float64)[cells]
    n = cells.size
    gene_names = np.asarray(gene_names).astype(str)
    phi = np.asarray(phi, dtype=np.float64)
    det = np.asarray((X > 0).sum(axis=0)).ravel()
    keep = det >= max(cfg.min_cells, int(np.ceil(cfg.min_detect_frac * n)))
    if genes_subset is not None:
        keep_test = keep & np.asarray(genes_subset, dtype=bool)
    else:
        keep_test = keep
    out = {k: np.full(gene_names.size, np.nan) for k in ("lfc_A", "p_A", "z_A", "lfc_B", "p_B", "z_B")}
    Xc = X.tocsc()
    cov_cells = covars.iloc[cells].reset_index(drop=True) if (gamma is not None and covars is not None) else None
    off_t = torch.as_tensor(off, device=dev)
    e_vec = torch.exp(off_t)[:, None]
    for s0 in range(0, gene_names.size, gene_chunk):
        cols = np.arange(s0, min(s0 + gene_chunk, gene_names.size))
        cols = cols[keep_test[cols]]
        if cols.size == 0:
            continue
        Ys = Xc[:, cols].tocoo()
        Y = torch.zeros((n, cols.size), dtype=torch.float64, device=dev)
        if Ys.nnz:
            Y[torch.as_tensor(Ys.row, device=dev, dtype=torch.long), torch.as_tensor(Ys.col, device=dev, dtype=torch.long)] = \
                torch.as_tensor(Ys.data.astype(np.float64), device=dev)
        if cov_cells is not None:
            E = torch.exp(off_t[:, None] + _covariate_offset_t(gamma.iloc[cols].reset_index(drop=True), cov_cells, torch, dev))
        else:
            E = e_vec
        part = {k: (Y[sl[k]], E[sl[k]]) for k in GROUPS}
        ph = torch.as_tensor(phi[cols], device=dev)
        m_full = {k: _group_mle_t([part[k]], ph, newton_iter, torch) for k in GROUPS}
        for side in ("A_flank", "B_flank"):
            merged = [part["gateway"], part[side]]
            m0 = _group_mle_t(merged, ph, newton_iter, torch)
            stats = []
            for Yk, Ek in merged:
                mu = Ek * m0[None, :]
                den = 1.0 + ph[None, :] * mu
                stats.append((((Yk - mu) / den).sum(0), (mu / den).sum(0)))
            (rg, Wg), (rk, Wk) = stats
            tot = Wk + Wg
            totc = torch.clamp(tot, min=1e-300)
            U = rk - torch.where(tot > 0, Wk / totc, torch.zeros_like(tot)) * (rk + rg)
            I = torch.where(tot > 0, Wk * Wg / totc, torch.zeros_like(tot))
            z = torch.where(I > 0, U / torch.sqrt(torch.clamp(I, min=1e-300)), torch.zeros_like(I))
            z = z.cpu().numpy()
            Iv = I.cpu().numpy()
            p = np.where(Iv > 0, 2 * norm.sf(np.abs(z)), 1.0)
            mg, ms = m_full["gateway"].cpu().numpy(), m_full[side].cpu().numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                lfc = np.log2(ms / mg)
            lfc = np.where((mg == 0) & (ms == 0), 0.0, lfc)
            lfc = np.clip(np.nan_to_num(lfc, nan=0.0, posinf=10.0, neginf=-10.0), -10, 10)
            key = "A" if side == "A_flank" else "B"
            out[f"lfc_{key}"][cols] = lfc
            out[f"p_{key}"][cols] = p
            out[f"z_{key}"][cols] = z
        del Y, E, part
    res = pd.DataFrame({"gene": gene_names, **out, "overdispersion": phi})
    res = res[keep_test].reset_index(drop=True)
    called = call_genes(res, cfg)
    called.attrs["T"] = boundary_T(called)
    called.attrs["method"] = "score (fixed overdispersion), torch float64"
    return called


def fixed_from_fit(fit_table):
    """(gene names, phi, gamma DataFrame) from a glmGamPoi fit table, for the score test."""
    from _lib.core.de import fixed_parameters_from_fit

    return fixed_parameters_from_fit(fit_table)


def restrict_counts_to(counts_csr, all_genes, fit_genes):
    """Columns of ``counts_csr`` (named ``all_genes``) reordered to ``fit_genes``."""
    pos = {g: j for j, g in enumerate(np.asarray(all_genes).astype(str))}
    cols = np.array([pos[g] for g in fit_genes])
    return sparse.csr_matrix(counts_csr)[:, cols]


# ------------------------------------------------------------------ replication scoring
def confirm(p_dir: np.ndarray, q_thr=0.1):
    """BH over the given directional p-values (NaN = untestable, counted as p = 1); returns (q, q < q_thr).

    A discovery gene replicates if its one-sided p in the discovery direction has q < 0.1 after BH over
    all discovery genes of the list."""
    p = np.where(np.isfinite(p_dir), p_dir, 1.0)
    q = bh(p)
    return q, q < q_thr


# ------------------------------------------------------------------ pseudo-boundaries
def _hyperplane_draw(rng, Zp, n_obs, q_range=(0.3, 0.7)):
    """Random unit direction u, quantile q ~ U(q_range) and threshold thr = q-quantile of the projection
    of the centred population ``Zp`` on u. Returns (u, q, thr, projection); ``n_obs`` is not used."""
    u = rng.normal(size=Zp.shape[1])
    u /= np.linalg.norm(u)
    proj = Zp @ u
    q = rng.uniform(*q_range)
    thr = np.quantile(proj, q)
    return u, q, thr, proj


def _slab(proj, thr, n_obs, rng, max_flank):
    """Pseudo-boundary sets from a projection: the ``n_obs`` cells closest to the threshold form the contact
    set, the remaining cells below / above it the two flanks (each subsampled to ``max_flank``).
    Returns local indices (contact, flank_a, flank_b)."""
    order = np.argsort(np.abs(proj - thr), kind="stable")
    c = np.sort(order[:n_obs])
    rest = np.ones(proj.size, dtype=bool)
    rest[c] = False
    fa = np.flatnonzero(rest & (proj < thr))
    fb = np.flatnonzero(rest & (proj >= thr))
    if max_flank is not None:
        if fa.size > max_flank:
            fa = np.sort(rng.choice(fa, max_flank, replace=False))
        if fb.size > max_flank:
            fb = np.sort(rng.choice(fb, max_flank, replace=False))
    return c, fa, fb


def split_null_draws(Z, pops: dict, n_obs, n_draws, lib, target_med, seed, tol=0.2, max_flank=5000, max_tries_factor=50):
    """Count-split design: depth-matched hyperplane pseudo-boundaries in ``Z`` (training-fold latent).

    Populations ``pops`` (name -> cell indices) are tried in turn. Each try centres the population, draws a
    hyperplane (``_hyperplane_draw``) and cuts the sets with ``_slab``; it is kept if the median library
    size ``lib`` of the contact set is within +-``tol`` of ``target_med`` (the real gateway set's median).
    Stops after ``n_draws`` accepted draws or ``max_tries_factor * n_draws`` tries.
    Returns (list of dicts with pop, contact, flank_a, flank_b, q, med_lib; info with acceptance counts)."""
    rng = np.random.default_rng(seed)
    names = list(pops)
    Zc = {k: np.asarray(Z, dtype=np.float64)[pops[k]] - np.asarray(Z, dtype=np.float64)[pops[k]].mean(0) for k in names}
    out, tries, rr = [], 0, 0
    acc = {k: [0, 0] for k in names}
    while len(out) < n_draws and tries < max_tries_factor * n_draws:
        k = names[rr % len(names)]
        rr += 1
        tries += 1
        u, q, thr, proj = _hyperplane_draw(rng, Zc[k], n_obs)
        c, fa, fb = _slab(proj, thr, n_obs, rng, max_flank)
        pop = pops[k]
        med = float(np.median(lib[pop[c]]))
        acc[k][1] += 1
        if abs(med / target_med - 1.0) > tol:
            continue
        acc[k][0] += 1
        out.append({"pop": k, "contact": pop[c], "flank_a": pop[fa], "flank_b": pop[fb], "q": q, "med_lib": med})
    info = {"n_requested": n_draws, "n_accepted": len(out), "n_tries": tries, "per_pop": {k: {"accepted": a, "tried": t} for k, (a, t) in acc.items()}}
    return out, info


def held_out_null_draws(Z, pops_disc: dict, pops_conf: dict, n_d, n_c, n_draws, lib_disc, target_med, seed, tol=0.2,
                        max_flank=5000, max_tries_factor=50):
    """Held-out design: one hyperplane in the shared representation ``Z`` defines a pseudo-boundary in
    the discovery cells (n_d nearest, depth-matched) and in the replication cells (n_c nearest, same
    direction and threshold). Centering uses the population's discovery cells.

    Not called by the scripts in this folder: kidney.py uses the two-step version
    ``held_out_disc_draws`` + ``held_out_conf_side`` (same draws, replication side cut later)."""
    rng = np.random.default_rng(seed)
    names = list(pops_disc)
    Zf = np.asarray(Z, dtype=np.float64)
    mu = {k: Zf[pops_disc[k]].mean(0) for k in names}
    out, tries, rr = [], 0, 0
    acc = {k: [0, 0] for k in names}
    while len(out) < n_draws and tries < max_tries_factor * n_draws:
        k = names[rr % len(names)]
        rr += 1
        tries += 1
        pd_, pc_ = pops_disc[k], pops_conf[k]
        u, q, thr, proj_d = _hyperplane_draw(rng, Zf[pd_] - mu[k], n_d)
        c_d, fa_d, fb_d = _slab(proj_d, thr, n_d, rng, max_flank)
        med = float(np.median(lib_disc[pd_[c_d]]))
        acc[k][1] += 1
        if abs(med / target_med - 1.0) > tol:
            continue
        acc[k][0] += 1
        proj_c = (Zf[pc_] - mu[k]) @ u
        c_c, fa_c, fb_c = _slab(proj_c, thr, n_c, rng, max_flank)
        out.append({"pop": k, "q": q, "med_lib_disc": med,
                    "disc": (pd_[c_d], pd_[fa_d], pd_[fb_d]), "conf": (pc_[c_c], pc_[fa_c], pc_[fb_c])})
    info = {"n_requested": n_draws, "n_accepted": len(out), "n_tries": tries, "per_pop": {k: {"accepted": a, "tried": t} for k, (a, t) in acc.items()}}
    return out, info


def groups_from_sets(n, contact, fa, fb):
    """Per-cell group labels (length n) for a pseudo-boundary: 'gateway' / 'A_flank' / 'B_flank' / ''."""
    g = np.full(n, "", dtype=object)
    g[fa] = "A_flank"
    g[fb] = "B_flank"
    g[contact] = "gateway"
    return g


# ------------------------------------------------------------------ matched genes
def expression_bins(counts_fitted, var_names, tested_genes, n_bins=10):
    """Mean CP10k and detection fraction over the fitted cells; 2-D decile bins over tested genes
    (bin = n_bins * mean decile + detection decile). Used to match genes in ``matched_gene_null``."""
    X = sparse.csr_matrix(counts_fitted, dtype=np.float64)
    L = np.asarray(X.sum(1)).ravel()
    L[L == 0] = 1
    Xn = sparse.diags(1e4 / L) @ X
    mean = np.asarray(Xn.mean(0)).ravel()
    det = np.asarray((X > 0).mean(0)).ravel()
    pos = {g: j for j, g in enumerate(np.asarray(var_names).astype(str))}
    cols = np.array([pos[g] for g in tested_genes])
    m, d = mean[cols], det[cols]
    qm = np.quantile(m, np.linspace(0, 1, n_bins + 1)[1:-1])
    qd = np.quantile(d, np.linspace(0, 1, n_bins + 1)[1:-1])
    bm = np.searchsorted(qm, m, side="right")
    bd = np.searchsorted(qd, d, side="right")
    return pd.DataFrame({"gene": np.asarray(tested_genes).astype(str), "mean_cp10k": m, "det": d, "bin": bm * n_bins + bd})


def matched_gene_null(bins: pd.DataFrame, frozen: pd.DataFrame, p_lookup: dict, n_sets=1000, seed=0, q_thr=0.1):
    """Replication-rate null: each discovery gene (``frozen``: columns gene, direction) is replaced by a random
    gene of the same expression bin that is not a discovery gene, and that gene's p-value in the direction
    of the gene it replaces is looked up; BH over the K genes; rate = fraction with q < ``q_thr``.

    ``p_lookup``: {'bell': gene -> p_bell, 'valley': gene -> p_valley} from the replication-unit program test
    (genes not tested there count as p = 1, as for the observed rate). Bins with fewer candidates than
    discovery genes are sampled with replacement (counted in ``short_bins``).
    Returns (array of ``n_sets`` rates, {"short_bins": int})."""
    rng = np.random.default_rng(seed)
    fz = set(frozen["gene"])
    b = bins.set_index("gene")["bin"]
    cand = {k: np.array([g for g in v if g not in fz]) for k, v in bins.groupby("bin")["gene"].apply(list).items()}
    fb = frozen.assign(bin=frozen["gene"].map(b)).reset_index(drop=True)
    K = len(fb)
    if K == 0:
        return np.full(n_sets, np.nan), {"short_bins": 0}
    by_bin = {bn: np.flatnonzero(fb["bin"].to_numpy() == bn) for bn in fb["bin"].dropna().unique()}
    dirs = fb["direction"].to_numpy()
    short = sum(1 for bn, ii in by_bin.items() if len(cand.get(bn, [])) < ii.size)
    rates = np.empty(n_sets)
    for s in range(n_sets):
        p = np.ones(K)
        for bn, ii in by_bin.items():
            pool = cand.get(bn, np.array([]))
            if pool.size == 0:
                continue
            pick = rng.choice(pool, size=ii.size, replace=pool.size < ii.size)
            for i, h in zip(ii, pick):
                p[i] = p_lookup[dirs[i]].get(h, 1.0)
        q = bh(p)
        rates[s] = float(np.mean(q < q_thr))
    return rates, {"short_bins": int(short)}


def sha256(path, chunk=1 << 24):
    """SHA-256 hex digest of a file (recorded in run information files)."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ glmGamPoi: de + fit in one fit
R_DEFIT = Path(__file__).with_name("de_glmgampoi_defit.R")


def glmgampoi_defit(counts, gene_names, covars, jobs, cfg=None, n_workers=1, tmp_root=None, offsets=None):
    """Like ``v2.de.run_glmgampoi_jobs(mode='de')`` + ``mode='fit'`` from ONE glm_gp fit per job.

    ``jobs``: list of {'cells', 'group'} (cells index rows of ``counts``); ``offsets``: optional per-job
    natural-log offsets (None = covars['log_L']). Jobs are spread over ``n_workers`` Rscript processes.
    Returns list of (called_table, fit_table) per job; called_table = ``de.call_genes`` output
    with attrs (covariates_used, fit_seconds, n_cells, n_genes_tested, T)."""
    import shutil
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    from _lib.core import de

    cfg = cfg or de.DEConfig()
    td = Path(tempfile.mkdtemp(prefix="gw_defit_", dir=tmp_root))
    try:
        n_jobs = de._write_inputs(td, counts, gene_names, covars, jobs, cfg, offsets=offsets)
        out = td / "out"
        chunks = [c for c in ([list(range(n_jobs))[w::n_workers] for w in range(max(1, n_workers))]) if c]

        def _run(ci):
            f = td / f"jobids_{ci}.txt"
            f.write_text("\n".join(map(str, chunks[ci])) + "\n")
            cp = subprocess.run([de.RSCRIPT, str(R_DEFIT), str(td), str(out), "defit", str(f)], capture_output=True, text=True,
                                env=de._r_env(1), timeout=48 * 3600)
            if cp.returncode != 0:
                raise RuntimeError(f"glmGamPoi defit failed:\n{cp.stderr[-4000:]}")

        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            list(ex.map(_run, range(len(chunks))))
        res = []
        for jid in range(n_jobs):
            meta = (out / f"meta_{jid}.txt").read_text().splitlines()
            attrs = {"covariates_used": meta[0], "fit_seconds": float(meta[1]), "n_cells": int(meta[2]), "n_genes_tested": int(meta[3])}
            d = pd.read_csv(out / f"job_{jid}.csv")
            called = de.call_genes(d, cfg)
            called.attrs.update(attrs)
            called.attrs["T"] = de.boundary_T(called)
            fit = pd.read_csv(out / f"fit_{jid}.csv")
            res.append((called, fit))
        return res
    finally:
        shutil.rmtree(td, ignore_errors=True)


# ------------------------------------------------------------------ replication (held-out units)
def replication_rows(pair, fz, called, bins, seed, out_prefix):
    """Replication of the discovery genes ``fz`` (gene, direction) in the replication-unit program test ``called``.

    Families: bell (primary; BH over K_bell), valley and all (secondary). For each family: K, the number that
    replicate (one-sided p in the discovery direction, BH over the K genes, q < 0.1; genes not tested in the
    replication unit count as p = 1), the rate with its Wilson 95% interval, the expression-matched null
    (1,000 gene sets matched on ``bins`` of the discovery unit) with p_vs_null = (1 + #{null rate >= rate}) /
    (1 + 1,000), and pass_P = rate >= 0.3 and rate above the null 99th percentile.
    Writes ``<out_prefix>_null_<family>.npy`` (null rates) and ``<out_prefix>_genes.csv`` (per gene, q over all
    K and within its family). Returns one row (dict) per family."""
    pb = dict(zip(called["gene"], called["p_bell"]))
    pv = dict(zip(called["gene"], called["p_valley"]))
    lfcA = dict(zip(called["gene"], called["lfc_A"]))
    lfcB = dict(zip(called["gene"], called["lfc_B"]))
    lookup = {"bell": pb, "valley": pv}
    out = []
    gene_tab = []
    for fam, dirs in (("bell", ["bell"]), ("valley", ["valley"]), ("all", ["bell", "valley"])):
        f = fz[fz["direction"].isin(dirs)].reset_index(drop=True)
        K = len(f)
        if K == 0:
            out.append({"pair": pair, "family": fam, "K": 0})
            continue
        p = np.array([lookup[d].get(g, np.nan) for g, d in zip(f["gene"], f["direction"])])
        testable = np.isfinite(p)
        q, ok = confirm(p)
        k = int(ok.sum())
        lo, hi = wilson(k, K)
        rates, ninfo = matched_gene_null(bins, f[["gene", "direction"]], lookup, n_sets=1000, seed=seed + (0 if fam == "bell" else 100 if fam == "valley" else 200))
        q99 = float(np.nanquantile(rates, 0.99))
        # testable-only (secondary)
        if testable.any():
            q_t, ok_t = confirm(p[testable])
            rate_t = float(ok_t.mean())
        else:
            rate_t = np.nan
        out.append({"pair": pair, "family": fam, "K": K, "K_testable": int(testable.sum()), "confirmed": k, "rate": k / K, "ci_lo": lo, "ci_hi": hi,
                    "null_mean": float(np.nanmean(rates)), "null_q95": float(np.nanquantile(rates, 0.95)), "null_q99": q99,
                    "p_vs_null": float((1 + np.sum(rates >= k / K)) / (1 + rates.size)), "above_null_q99": bool(k / K > q99),
                    "rate_testable_only": rate_t, "pass_P": bool(k / K >= 0.3 and k / K > q99), "null_short_bins": ninfo["short_bins"]})
        if fam == "all":
            gene_tab = f.assign(p_conf=p, q_conf_allK=q, confirmed_allK=ok, lfc_A_conf=[lfcA.get(g, np.nan) for g in f["gene"]],
                                lfc_B_conf=[lfcB.get(g, np.nan) for g in f["gene"]])
        np.save(f"{out_prefix}_null_{fam}.npy", rates)
    if len(gene_tab):
        # add per-family q (bell / valley separately, the primary families)
        for fam in ("bell", "valley"):
            m = gene_tab["direction"] == fam
            if m.any():
                gene_tab.loc[m, "q_conf_family"] = confirm(gene_tab.loc[m, "p_conf"].to_numpy())[0]
        gene_tab["confirmed_family"] = gene_tab["q_conf_family"] < 0.1
        gene_tab.to_csv(f"{out_prefix}_genes.csv", index=False)
    return out




# ------------------------------------------------------------------ BMI-scVI training (recipe of the original models)
# Hyperparameters of the original pancreas BMI-scVI models (config/datasets.json, 'historical_training').
PANCREAS_PROFILE = dict(n_latent=10, n_hidden=128, n_layers=2, lambda_bmi=1000.0, batch_size=512, lr=1e-3, epochs=400, patience=45)


def train_bmi_scvi(X_counts, var, n_hvg, tau_absolute, prof, seed=42, batch=None, exclude_genes=(), max_gpu_gb=20.0):
    """BMI-scVI with the training recipe of the original atlas models (``_lib/train.py``): seurat_v3 HVGs
    (span 0.3) on ``X_counts`` (genes in ``exclude_genes`` removed first, for the gene-excluded
    representations), BMI graph on all remaining genes (``v2.graphs.bmi_graph``, 32 neighbours, detection
    0.01-0.75, absolute UMI threshold ``tau_absolute``), ``_lib.bmi_model.BmiSCVI`` with the profile ``prof``.
    Needs a CUDA GPU. Returns dict(Z, hvg, graph_report, graph_seconds, epochs, fit_seconds, model, n_excluded)."""
    import anndata as ad
    import scanpy as sc
    import scvi

    sys.path.insert(0, str(P.ANALYSIS / "representations/graph_comparison"))
    import graph_arms as K
    from _lib.bmi_model.model import BmiSCVI
    from _lib.core import graphs as gr

    var = np.asarray(var).astype(str)
    keep = ~np.isin(var, list(exclude_genes))
    Xk = sparse.csr_matrix(X_counts)[:, np.flatnonzero(keep)].astype(np.float32).tocsr()
    var_k = var[keep]
    obs = pd.DataFrame(index=np.arange(Xk.shape[0]).astype(str))
    if batch is not None:
        obs["batch"] = np.asarray(batch).astype(str)
    A = ad.AnnData(X=Xk.copy(), obs=obs.copy())
    A.var_names = pd.Index(var_k)
    A.layers["counts"] = A.X
    kw = dict(n_top_genes=n_hvg, flavor="seurat_v3", layer="counts", span=0.3)
    if batch is not None:
        kw["batch_key"] = "batch"
    sc.pp.highly_variable_genes(A, **kw)
    hvg = var_k[A.var["highly_variable"].to_numpy()]
    del A
    K.set_seed(seed)
    t0 = time.time()
    idx, w, rep, gm = gr.bmi_graph(Xk, tau_absolute=float(tau_absolute), n_neighbors=32, det_lo=0.01, det_hi=0.75, null_percentile=25.0,
                                   n_permutations=50, max_gpu_gb=max_gpu_gb, verbose=False)
    graph_s = time.time() - t0
    pos = {g: j for j, g in enumerate(var_k)}
    adata = K.make_adata(Xk[:, np.array([pos[g] for g in hvg])].tocsr(), obs, hvg)
    scvi.settings.dl_num_workers = 0
    K.set_seed(seed)
    BmiSCVI.setup_anndata(adata, layer="counts", batch_key="batch" if batch is not None else None)
    model = BmiSCVI(adata, neighbors_idx=idx, neighbors_weight=w, n_latent=prof["n_latent"], lambda_bmi=prof["lambda_bmi"],
                    softmax_temp=0.25, softmax_alpha=1.0, n_hidden=prof["n_hidden"], n_layers=prof["n_layers"])
    t0 = time.time()
    model.train(max_epochs=prof["epochs"], accelerator="gpu", devices=1, batch_size=prof["batch_size"], plan_kwargs={"lr": prof["lr"]},
                early_stopping=True, early_stopping_patience=prof["patience"], check_val_every_n_epoch=5, enable_progress_bar=False,
                enable_model_summary=False)
    fit_s = time.time() - t0
    model.module.eval()
    Z = model.get_latent_representation().astype(np.float32)
    rep = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in rep.items() if not isinstance(v, np.ndarray)}
    return dict(Z=Z, hvg=hvg, graph_report=rep, graph_seconds=graph_s, epochs=int(len(model.history["elbo_train"])), fit_seconds=fit_s,
                model=model, n_excluded=int((~keep).sum()))


def fold_corr_check(Xtr, Xte, pops: dict, eps, theta, seed=0, min_mean=0.1):
    """Per-dataset NB check (Methods, "Count splitting and held-out designs"): per-gene train/test fold correlation in each population, next to
    the same statistic on NB data simulated with the fitted parameters (mu = L p_g, theta_g) and split alike."""
    from _lib.core import split as sp

    rng = np.random.default_rng(seed)
    rows = []
    X = (sparse.csr_matrix(Xtr) + sparse.csr_matrix(Xte)).tocsr()
    for k, cells in pops.items():
        Xp = X[cells]
        L = np.asarray(Xp.sum(1)).ravel()
        mean = np.asarray(Xp.mean(0)).ravel()
        g = np.flatnonzero(mean >= min_mean)
        r_real = sp.fold_correlation(Xtr[cells][:, g], Xte[cells][:, g])
        p = np.asarray(Xp[:, g].sum(0)).ravel() / L.sum()
        mu = L[:, None] * p[None, :]
        th = np.asarray(theta)[g]
        Ysim = rng.negative_binomial(th[None, :], th[None, :] / (th[None, :] + mu))
        a_, b_ = sp.nb_countsplit(sparse.csr_matrix(Ysim), eps, th, seed=seed + 1)
        r_sim = sp.fold_correlation(a_, b_)
        for nm, r in (("observed", r_real), ("simulated_NB", r_sim)):
            r = r[np.isfinite(r)]
            rows.append({"population": k, "data": nm, "n_cells": int(len(cells)), "n_genes": int(r.size), "median": float(np.median(r)),
                         "q25": float(np.quantile(r, 0.25)), "q75": float(np.quantile(r, 0.75)), "q95": float(np.quantile(r, 0.95)),
                         "mean": float(np.mean(r))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Program-test offset (parameter)
# The offset of the reported results is recorded in config/offset_choice.yaml (tmm_groups: log total UMI plus
# the log TMM factor of the cell's group, which removes the composition bias of log L). All program-test calls
# here take the offset method as a parameter, and output folders are named gate2_<offset>;
# 'logL' = natural log of total UMI over all genes.
OFFSET_CHOICE = P.CONFIG / "offset_choice.yaml"


def offset_method():
    """Program-test offset: GW_OFFSET if set, else config/offset_choice.yaml, else 'logL'."""
    m = os.environ.get("GW_OFFSET")
    if m:
        return m
    if OFFSET_CHOICE.exists():
        import yaml

        y = yaml.safe_load(open(OFFSET_CHOICE))
        return str(y.get("method", y.get("offset", "logL")) if isinstance(y, dict) else y)
    return "logL"


def job_offset(X_all, cells, groups=None, method="logL", var=None):
    """Per-cell natural-log offset for the fitted cells of one job (aligned with ``cells``), via
    ``v2.de.job_offsets`` (X_all must hold ALL genes; ``groups`` full-length or None)."""
    from _lib.core import de

    cells = np.asarray(cells)
    g = None if groups is None else np.asarray(groups).astype(str)[cells]
    return np.asarray(de.job_offsets(X_all, [cells], [g], method, tmp_root=TMP_DIR)[0], dtype=np.float64)


def gate2_defit(X_all, var, cov, jobs, method="logL", workers=1, tmp_root=TMP_DIR):
    """glmGamPoi de+fit for several jobs with the chosen offset (``v2.de.job_offsets``; 'logL' uses
    cov['log_L']). Returns list of (called, fit, offset_vector_for_job_cells)."""
    from _lib.core import de

    if method == "logL":
        offs = [cov["log_L"].to_numpy()[np.asarray(j["cells"])] for j in jobs]
    else:
        offs = de.job_offsets(X_all, [j["cells"] for j in jobs], [np.asarray(j["group"]).astype(str) for j in jobs], method, tmp_root=tmp_root)
    res = glmgampoi_defit(X_all, var, cov, jobs, n_workers=workers, tmp_root=tmp_root, offsets=None if method == "logL" else offs)
    out = []
    for (c, f), o in zip(res, offs):
        c.attrs["offset_method"] = method
        out.append((c, f, np.asarray(o)))
    return out


def score_offset(X_all, groups, method="logL", var=None, base_logL=None):
    """Full-length offset array for a score test on ``groups`` (NaN outside the fitted cells)."""
    groups = np.asarray(groups).astype(str)
    cells = np.flatnonzero(groups != "")
    off = np.full(groups.size, np.nan)
    if method == "logL" and base_logL is not None:
        off[cells] = np.asarray(base_logL)[cells]
    else:
        off[cells] = job_offset(X_all, cells, groups=groups, method=method, var=var)
    return off


def score_offsets_batch(X_all, groups_list, method, base_logL=None):
    """Offsets for many score-test jobs at once (one R session for 'deconvolution')."""
    from _lib.core import de

    outs = []
    cells_l = [np.flatnonzero(np.asarray(g).astype(str) != "") for g in groups_list]
    if method == "logL" and base_logL is not None:
        vals = [np.asarray(base_logL)[c] for c in cells_l]
    else:
        vals = de.job_offsets(X_all, cells_l, [np.asarray(g).astype(str)[c] for g, c in zip(groups_list, cells_l)], method, tmp_root=TMP_DIR)
    for g, c, v in zip(groups_list, cells_l, vals):
        off = np.full(len(g), np.nan)
        off[c] = v
        outs.append(off)
    return outs


def held_out_disc_draws(Z, pops_disc: dict, n_d, n_draws, lib, target_med, seed, tol=0.2, max_flank=5000, max_tries_factor=50):
    """Discovery side of held-out pseudo-boundaries; stores (pop, u, thr, centre, seed_j) so the replication
    side can be cut later for any n_c (``held_out_conf_side``).

    Same draw and depth matching as ``split_null_draws`` (on the discovery cells ``pops_disc``; centre = mean
    of the population's discovery cells in ``Z``). Returns (list of draws, info)."""
    rng = np.random.default_rng(seed)
    names = list(pops_disc)
    Zf = np.asarray(Z, dtype=np.float64)
    mu = {k: Zf[pops_disc[k]].mean(0) for k in names}
    out, tries, rr = [], 0, 0
    acc = {k: [0, 0] for k in names}
    while len(out) < n_draws and tries < max_tries_factor * n_draws:
        k = names[rr % len(names)]
        rr += 1
        tries += 1
        pd_ = pops_disc[k]
        u, q, thr, proj_d = _hyperplane_draw(rng, Zf[pd_] - mu[k], n_d)
        c_d, fa_d, fb_d = _slab(proj_d, thr, n_d, rng, max_flank)
        med = float(np.median(lib[pd_[c_d]]))
        acc[k][1] += 1
        if abs(med / target_med - 1.0) > tol:
            continue
        acc[k][0] += 1
        out.append({"pop": k, "q": q, "u": u, "thr": float(thr), "centre": mu[k], "med_lib_disc": med, "seed_j": int(rng.integers(2**31)),
                    "disc": (pd_[c_d], pd_[fa_d], pd_[fb_d])})
    info = {"n_requested": n_draws, "n_accepted": len(out), "n_tries": tries, "per_pop": {k: {"accepted": a, "tried": t} for k, (a, t) in acc.items()}}
    return out, info


def held_out_conf_side(Z, draw, pop_conf, n_c, max_flank=5000):
    """Replication side of a held-out draw: the same hyperplane (direction, threshold, centre) applied to the
    population's replication cells ``pop_conf``; returns global indices (contact, flank_a, flank_b)."""
    rng = np.random.default_rng(draw["seed_j"])
    proj = (np.asarray(Z, dtype=np.float64)[pop_conf] - draw["centre"]) @ draw["u"]
    c, fa, fb = _slab(proj, draw["thr"], n_c, rng, max_flank)
    return pop_conf[c], pop_conf[fa], pop_conf[fb]


def batched_offsets(X_all, groups_list, method, base_logL=None, workers=2, chunk=100):
    """score_offsets_batch over chunks of ``chunk`` jobs, ``workers`` R sessions in parallel."""
    if method == "logL":
        return score_offsets_batch(X_all, groups_list, method, base_logL=base_logL)
    from concurrent.futures import ThreadPoolExecutor

    chunks = [groups_list[i:i + chunk] for i in range(0, len(groups_list), chunk)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        res = list(ex.map(lambda gl: score_offsets_batch(X_all, gl, method), chunks))
    return [o for r in res for o in r]
