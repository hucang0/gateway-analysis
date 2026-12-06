"""Program test: gene test with glmGamPoi through Rscript.

Model per gene, on the test counts: log E[X_ig] = log L_i + b0 + bA 1[A-flank] + bB 1[B-flank] + g'c_i,
with one mutually exclusive group factor {gateway (reference), A_flank, B_flank} and
covariates c_i in {S, G2M, batch} (absent/constant covariates and absent batch levels dropped).
``glmGamPoi::glm_gp(..., offset = log L, size_factors = FALSE)`` then ``test_de`` with the explicit
contrasts ``groupA_flank`` and ``groupB_flank`` (quasi-likelihood F test). ``lfc`` returned by
``test_de`` is log2(flank / gateway). The offset log L_i can be replaced by another normalisation
(``offset`` argument, :data:`OFFSET_METHODS`); the reported analyses use ``tmm_groups``
(config/offset_choice.yaml).

* One-sided p: p/2 if lfc has the expected sign, else 1 - p/2. Bell genes expect lfc < 0 in
  both contrasts (gateway above both flanks); valley genes expect lfc > 0.
* IUT: p_bell = max(one-sided p_A, one-sided p_B); same for valley.
* BH within the boundary, across tested genes, separately for the bell and valley families
  (``direction_correction='separate'``, the default). ``'bonferroni2'`` instead uses
  p_dir = min(1, 2 min(p_bell, p_valley)) in one BH family (strict joint control).
* Calls: bell if q_bell < fdr and lfc_A <= -0.5 and lfc_B <= -0.5 (log2); valley symmetric.
* Boundary statistic T = number of bell + valley calls.

Gene filter (applied per fit, group-blind): detected (count >= 1) in at least
max(min_cells, ceil(min_detect_frac * n_cells)) of the fitted cells.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as spio
from scipy import sparse

from .. import paths as _paths

# Rscript executable: paths.yaml ``rscript`` (or GATEWAY_RSCRIPT); GW_RSCRIPT, if set, takes precedence.
RSCRIPT = os.environ.get("GW_RSCRIPT", _paths.RSCRIPT)
R_BACKEND = Path(__file__).with_name("de_glmgampoi.R")
GROUPS = ("gateway", "A_flank", "B_flank")


@dataclass
class DEConfig:
    lfc_thr: float = 0.5  # log2
    fdr: float = 0.05
    min_detect_frac: float = 0.01
    min_cells: int = 3
    covariates: tuple = ("S", "G2M", "batch")
    direction_correction: str = "separate"  # or "bonferroni2"


# ------------------------------------------------------------------ statistics
def one_sided(p: np.ndarray, lfc: np.ndarray, expect_negative: bool) -> np.ndarray:
    """Two-sided p and estimated lfc -> one-sided p for the expected direction."""
    p = np.asarray(p, dtype=np.float64)
    lfc = np.asarray(lfc, dtype=np.float64)
    good = lfc < 0 if expect_negative else lfc > 0
    out = np.where(good, p / 2.0, 1.0 - p / 2.0)
    out[~np.isfinite(p) | ~np.isfinite(lfc)] = 1.0
    return np.clip(out, 0.0, 1.0)


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN entries are left NaN and excluded."""
    p = np.asarray(p, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(m)
    qq[order] = np.minimum(ranked, 1.0)
    q[ok] = qq
    return q


def call_genes(res: pd.DataFrame, cfg: DEConfig | None = None) -> pd.DataFrame:
    """Add one-sided p, IUT p, BH q and bell/valley calls to a raw glmGamPoi table."""
    cfg = cfg or DEConfig()
    r = res.copy()
    r["p1_bell_A"] = one_sided(r["p_A"], r["lfc_A"], True)
    r["p1_bell_B"] = one_sided(r["p_B"], r["lfc_B"], True)
    r["p1_valley_A"] = one_sided(r["p_A"], r["lfc_A"], False)
    r["p1_valley_B"] = one_sided(r["p_B"], r["lfc_B"], False)
    r["p_bell"] = np.maximum(r["p1_bell_A"], r["p1_bell_B"])
    r["p_valley"] = np.maximum(r["p1_valley_A"], r["p1_valley_B"])
    tested = r["p_A"].notna() & r["p_B"].notna()
    if cfg.direction_correction == "separate":
        r["q_bell"] = bh(np.where(tested, r["p_bell"], np.nan))
        r["q_valley"] = bh(np.where(tested, r["p_valley"], np.nan))
    elif cfg.direction_correction == "bonferroni2":
        pdir = np.minimum(1.0, 2 * np.minimum(r["p_bell"], r["p_valley"]))
        q = bh(np.where(tested, pdir, np.nan))
        r["q_bell"] = q
        r["q_valley"] = q
    else:
        raise ValueError(cfg.direction_correction)
    thr = cfg.lfc_thr
    r["bell"] = (r["q_bell"] < cfg.fdr) & (r["lfc_A"] <= -thr) & (r["lfc_B"] <= -thr)
    r["valley"] = (r["q_valley"] < cfg.fdr) & (r["lfc_A"] >= thr) & (r["lfc_B"] >= thr)
    return r


def boundary_T(called: pd.DataFrame) -> int:
    # boundary statistic T: number of bell + valley calls
    return int(called["bell"].sum() + called["valley"].sum())


def boundary_pvalue(T_obs: float, T_null: np.ndarray) -> float:
    T_null = np.asarray(T_null)
    # permutation p with the observed boundary counted in the null: (1 + #{T_null >= T_obs}) / (1 + n_null)
    return float((1 + np.sum(T_null >= T_obs)) / (1 + T_null.size))


def null_budget(m: int, alpha: float = 0.05) -> int:
    """n_null = max(999, ceil(2 m / alpha))."""
    return int(max(999, int(np.ceil(2 * m / alpha))))


# --------------------------------------------------------------------- groups
def make_groups(n_cells: int, gateway: np.ndarray, labels: np.ndarray, a: str, b: str, max_flank: int = 5000, seed: int = 42) -> np.ndarray:
    """Group per cell: 'gateway' for every contact cell (any label), A_flank / B_flank for A / B
    cells outside the contact set (subsampled to ``max_flank`` each, seed 42), '' otherwise."""
    lab = np.asarray(labels).astype(str)
    g = np.full(n_cells, "", dtype=object)
    in_c = np.zeros(n_cells, dtype=bool)
    in_c[np.asarray(gateway, dtype=np.int64)] = True
    rng = np.random.default_rng(seed)
    for lv, name in ((a, "A_flank"), (b, "B_flank")):
        idx = np.flatnonzero((lab == lv) & ~in_c)
        if idx.size > max_flank:
            idx = np.sort(rng.choice(idx, size=max_flank, replace=False))
        g[idx] = name
    g[in_c] = "gateway"
    return g


# ------------------------------------------------------------------- offsets
#: Offset (normalisation) methods for the gene test. "logL" is the default; the reported analyses use
#: "tmm_groups" (analysis/config/offset_choice.yaml).
OFFSET_METHODS = ("logL", "poscounts", "deconvolution", "excl_flank_markers", "tmm_groups")
R_SCRAN = Path(__file__).with_name("sizefactors_scran.R")


def tmm_factors(P: np.ndarray, logratio_trim: float = 0.3, sum_trim: float = 0.05) -> np.ndarray:
    """edgeR ``calcNormFactors(method = "TMM")`` (edgeR 4.0 defaults) for the columns of ``P``
    (genes x samples, e.g. group pseudo-bulks). Returns factors scaled to geometric mean 1."""
    from scipy.stats import rankdata

    P = np.asarray(P, dtype=np.float64)
    lib = P.sum(axis=0)
    P = P[(P > 0).any(axis=1)]  # edgeR drops rows that are zero in every sample (lib.size unchanged)
    f75 = np.array([np.quantile(P[:, j] / lib[j], 0.75) for j in range(P.shape[1])])
    ref = int(np.argmax(np.sqrt(P).sum(axis=0))) if np.median(f75) < 1e-20 else int(np.argmin(np.abs(f75 - f75.mean())))
    out = np.ones(P.shape[1])
    for j in range(P.shape[1]):
        obs, rf, nO, nR = P[:, j], P[:, ref], lib[j], lib[ref]
        with np.errstate(divide="ignore", invalid="ignore"):
            logR = np.log2((obs / nO) / (rf / nR))
            absE = (np.log2(obs / nO) + np.log2(rf / nR)) / 2
            v = (nO - obs) / nO / obs + (nR - rf) / nR / rf
        fin = np.isfinite(logR) & np.isfinite(absE)
        logR, absE, v = logR[fin], absE[fin], v[fin]
        if logR.size == 0 or np.max(np.abs(logR)) < 1e-6:
            continue
        n = logR.size
        loL = np.floor(n * logratio_trim) + 1
        hiL = n + 1 - loL
        loS = np.floor(n * sum_trim) + 1
        hiS = n + 1 - loS
        rR, rE = rankdata(logR), rankdata(absE)
        keep = (rR >= loL) & (rR <= hiL) & (rE >= loS) & (rE <= hiS)
        f = np.nansum(logR[keep] / v[keep]) / np.nansum(1 / v[keep])
        out[j] = 2 ** (0.0 if not np.isfinite(f) else f)
    return out / np.exp(np.mean(np.log(out)))


def size_factors_poscounts(X) -> np.ndarray:
    """glmGamPoi ``size_factors = "poscounts"`` in NumPy (cells x genes input).

    log gm_g = mean_i log(y_ig + 0.5); sf_i = exp(median over genes with y_ig > 0 of
    (log y_ig - log gm_g)); scaled to geometric mean 1. Cells without positive counts -> 0.001.
    """
    X = sparse.csr_matrix(X, dtype=np.float64)
    n = X.shape[0]
    nnz = np.asarray((X > 0).sum(axis=0)).ravel()
    Xl = X.copy()
    Xl.data = np.log(Xl.data + 0.5)
    log_gm = (np.asarray(Xl.sum(axis=0)).ravel() + (n - nnz) * np.log(0.5)) / n
    sf = np.full(n, np.nan)
    for i in range(n):
        a, b = X.indptr[i], X.indptr[i + 1]
        if b > a:
            sf[i] = np.exp(np.median(np.log(X.data[a:b]) - log_gm[X.indices[a:b]]))
    ok = np.isfinite(sf) & (sf > 0)
    sf[ok] = sf[ok] / np.exp(np.mean(np.log(sf[ok])))
    sf[~ok] = 0.001
    return sf


def flank_marker_genes(X, groups: np.ndarray, lfc: float = 1.0, pseudo_cp10k: float = 0.01, min_detect: float = 0.01) -> np.ndarray:
    """Genes that differ between the A- and B-flank, chosen on **flank cells only**.

    Per-cell CP10k (total-count normalised); flank means m_A, m_B; marker if
    |log2((m_A + 0.01) / (m_B + 0.01))| >= ``lfc`` and detected in >= 1% of the cells of either flank.
    Gateway cells are never used.
    """
    X = sparse.csr_matrix(X, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    fa, fb = groups == "A_flank", groups == "B_flank"
    if not fa.any() or not fb.any():
        raise ValueError("excl_flank_markers needs both flanks")
    L = np.asarray(X.sum(axis=1)).ravel()
    L[L == 0] = 1.0
    Xn = sparse.diags(1e4 / L) @ X
    ma = np.asarray(Xn[fa].mean(axis=0)).ravel()
    mb = np.asarray(Xn[fb].mean(axis=0)).ravel()
    da = np.asarray((X[fa] > 0).mean(axis=0)).ravel()
    db = np.asarray((X[fb] > 0).mean(axis=0)).ravel()
    d = np.abs(np.log2((ma + pseudo_cp10k) / (mb + pseudo_cp10k)))
    return (d >= lfc) & (np.maximum(da, db) >= min_detect)


def size_factors_deconvolution(Xs: list, tmp_root: str | None = None, timeout: int = 24 * 3600) -> list:
    """scran pooled-deconvolution size factors (``sizefactors_scran.R``) for several cell sets at once.

    ``Xs``: list of cells x genes count matrices. One R session for all of them.
    """
    td = Path(tempfile.mkdtemp(prefix="gw_sf_", dir=tmp_root))
    try:
        mats = [sparse.csr_matrix(X) for X in Xs]
        big = sparse.vstack(mats).T.tocoo()
        if np.issubdtype(big.dtype, np.integer) or np.all(np.mod(big.data, 1) == 0):
            big = big.astype(np.int64)
        spio.mmwrite(str(td / "counts.mtx"), big)
        off, rows = 0, []
        for j, X in enumerate(mats):
            rows.append(pd.DataFrame({"job": j, "cell": np.arange(off, off + X.shape[0]) + 1}))
            off += X.shape[0]
        pd.concat(rows).to_csv(td / "jobs.csv", index=False)
        cp = subprocess.run([RSCRIPT, str(R_SCRAN), str(td)], capture_output=True, text=True, env=_r_env(1), timeout=timeout)
        if cp.returncode != 0:
            raise RuntimeError(f"scran size factors failed:\n{cp.stderr[-4000:]}")
        return [pd.read_csv(td / f"sf_{j}.csv")["sf"].to_numpy() for j in range(len(mats))]
    finally:
        shutil.rmtree(td, ignore_errors=True)


def job_offsets(counts, cells_list: list, groups_list: list, method: str, flank_lfc: float = 1.0, tmp_root: str | None = None) -> list:
    """Natural-log offsets for each job (cells_list[j] rows of ``counts``; groups_list[j] their groups).

    * ``logL``: log total counts over the genes in ``counts``.
    * ``poscounts``: log glmGamPoi poscounts size factors, computed on the job's cells.
    * ``deconvolution``: log scran pooled size factors (quickCluster pre-clustering), on the job's cells.
    * ``excl_flank_markers``: log of total counts minus the counts of flank-marker genes
      (:func:`flank_marker_genes`, chosen on the job's flank cells only, from the same counts).
    * ``tmm_groups``: log total counts + log TMM factor of the cell's group, with TMM (edgeR defaults)
      computed between the gateway, A-flank and B-flank pseudo-bulks (composition correction).
    """
    if method not in OFFSET_METHODS:
        raise ValueError(f"offset must be one of {OFFSET_METHODS}")
    X = sparse.csr_matrix(counts)
    out = []
    if method == "deconvolution":
        sfs = size_factors_deconvolution([X[np.asarray(c)] for c in cells_list], tmp_root=tmp_root)
        return [np.log(np.maximum(sf, 1e-3)) for sf in sfs]
    for cells, grp in zip(cells_list, groups_list):
        Xj = X[np.asarray(cells)]
        if method == "logL":
            L = np.asarray(Xj.sum(axis=1)).ravel().astype(np.float64)
            out.append(np.log(np.maximum(L, 1.0)))
        elif method == "poscounts":
            out.append(np.log(size_factors_poscounts(Xj)))
        elif method == "tmm_groups":
            if grp is None:
                raise ValueError("tmm_groups needs groups")
            g = np.asarray(grp).astype(str)
            levels = [k for k in GROUPS if np.any(g == k)]
            P = np.column_stack([np.asarray(Xj[np.flatnonzero(g == k)].sum(axis=0)).ravel() for k in levels])
            fac = dict(zip(levels, tmm_factors(P)))
            L = np.asarray(Xj.sum(axis=1)).ravel().astype(np.float64)
            out.append(np.log(np.maximum(L, 1.0)) + np.log(np.array([fac.get(x, 1.0) for x in g])))
        else:
            if grp is None:
                raise ValueError("excl_flank_markers needs groups (A_flank / B_flank)")
            mk = flank_marker_genes(Xj, grp, lfc=flank_lfc)
            L = np.asarray(Xj[:, np.flatnonzero(~mk)].sum(axis=1)).ravel().astype(np.float64)
            out.append(np.log(np.maximum(L, 1.0)))
    return out


# ------------------------------------------------------------------ R bridge
def _r_env(n_threads=1):
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = str(n_threads)
    return env


def _write_inputs(td: Path, counts, gene_names, covars: pd.DataFrame, jobs: list, cfg: DEConfig, residual_genes=None, offsets=None):
    """Write the union of job cells once; jobs reference columns of counts.mtx."""
    X = sparse.csr_matrix(counts)
    union = np.unique(np.concatenate([np.asarray(j["cells"], dtype=np.int64) for j in jobs]))
    pos = -np.ones(X.shape[0], dtype=np.int64)
    pos[union] = np.arange(union.size)
    Xu = X[union].T.tocoo()
    if np.issubdtype(Xu.dtype, np.integer) or np.all(np.mod(Xu.data, 1) == 0):
        Xu = Xu.astype(np.int64)
    spio.mmwrite(str(td / "counts.mtx"), Xu)
    (td / "genes.txt").write_text("\n".join(map(str, gene_names)) + "\n")
    cv = covars.iloc[union].reset_index(drop=True).copy()
    if "log_L" not in cv:
        raise ValueError("covars needs a log_L column (natural log of the library size)")
    keep_cols = ["log_L"] + [c for c in cfg.covariates if c in cv.columns]
    cv[keep_cols].to_csv(td / "covars.csv", index=False)
    rows = []
    for jid, j in enumerate(jobs):
        cells = np.asarray(j["cells"], dtype=np.int64)
        grp = np.asarray(j.get("group", np.repeat("gateway", cells.size))).astype(str)
        df = pd.DataFrame({"job": jid, "cell": pos[cells] + 1, "group": grp})
        if offsets is not None:
            df["offset"] = np.asarray(offsets[jid], dtype=np.float64)
        rows.append(df)
    pd.concat(rows).to_csv(td / "jobs.csv", index=False)
    params = {"min_detect_frac": cfg.min_detect_frac, "min_cells": cfg.min_cells, "covariates": ";".join(cfg.covariates)}
    if residual_genes is not None:
        (td / "residual_genes.txt").write_text("\n".join(map(str, residual_genes)) + "\n")
        params["residual_genes_file"] = "residual_genes.txt"
    pd.DataFrame({"key": list(params), "value": [str(v) for v in params.values()]}).to_csv(td / "params.csv", index=False)
    return len(jobs)


def run_glmgampoi_jobs(
    counts,
    gene_names,
    covars: pd.DataFrame,
    jobs: list,
    cfg: DEConfig | None = None,
    mode: str = "de",
    n_workers: int = 1,
    residual_genes=None,
    tmp_root: str | None = None,
    keep_tmp: bool = False,
    timeout: int = 24 * 3600,
    offset: str = "logL",
) -> list:
    """Run several glmGamPoi fits that share one count matrix.

    ``offset``: one of ``OFFSET_METHODS``. ``"logL"`` (default) uses ``covars['log_L']``;
    the other methods compute a per-job offset from ``counts`` (see :func:`job_offsets`). A job dict
    may also carry its own ``"offset"`` array, which takes precedence.

    ``counts``: cells x genes (all cells; jobs index rows). ``covars``: DataFrame aligned with
    rows of ``counts`` with ``log_L`` and optional S, G2M, batch. ``jobs``: list of dicts with
    ``cells`` (row indices) and ``group`` (same length; values in GROUPS) for mode 'de'/'fit'.
    Returns one DataFrame per job (mode 'de': gene, lfc_A, p_A, f_A, lfc_B, p_B, f_B,
    overdispersion, df2; mode 'fit': Beta coefficients and overdispersion per gene; mode 'residuals': cells x genes residual DataFrame) with ``attrs`` holding
    the covariates used and the fit time.
    """
    cfg = cfg or DEConfig()
    td = Path(tempfile.mkdtemp(prefix="gw_de_", dir=tmp_root))
    try:
        offsets = None
        if offset != "logL" or any("offset" in j for j in jobs):
            need = [k for k, j in enumerate(jobs) if "offset" not in j]
            computed = {}
            if offset != "logL" and need:
                vals = job_offsets(counts, [jobs[k]["cells"] for k in need], [jobs[k].get("group") for k in need], offset, tmp_root=tmp_root)
                computed = dict(zip(need, vals))
            offsets = []
            for k, j in enumerate(jobs):
                if "offset" in j:
                    offsets.append(np.asarray(j["offset"], dtype=np.float64))
                elif k in computed:
                    offsets.append(computed[k])
                else:  # logL for this job, from covars
                    offsets.append(covars["log_L"].to_numpy()[np.asarray(j["cells"])])
        n_jobs = _write_inputs(td, counts, gene_names, covars, jobs, cfg, residual_genes, offsets=offsets)
        out = td / "out"
        chunks = [list(range(n_jobs))[w::n_workers] for w in range(max(1, n_workers))]
        chunks = [c for c in chunks if c]

        def _run(ci):
            f = td / f"jobids_{ci}.txt"
            f.write_text("\n".join(map(str, chunks[ci])) + "\n")
            cp = subprocess.run([RSCRIPT, str(R_BACKEND), str(td), str(out), mode, str(f)], capture_output=True, text=True, env=_r_env(1), timeout=timeout)
            if cp.returncode != 0:
                raise RuntimeError(f"glmGamPoi backend failed:\n{cp.stderr[-4000:]}")

        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            list(ex.map(_run, range(len(chunks))))
        results = []
        for jid in range(n_jobs):
            meta = (out / f"meta_{jid}.txt").read_text().splitlines()
            attrs = {"covariates_used": meta[0], "fit_seconds": float(meta[1]), "n_cells": int(meta[2]), "n_genes_tested": int(meta[3]), "offset": offset}
            if mode == "de":
                df = pd.read_csv(out / f"job_{jid}.csv")
            elif mode == "fit":
                df = pd.read_csv(out / f"fit_{jid}.csv")
            else:
                g = (out / f"resgenes_{jid}.txt").read_text().splitlines()
                v = np.fromfile(out / f"res_{jid}.bin", dtype=np.float64)
                n_c = attrs["n_cells"]
                df = pd.DataFrame(v.reshape(len(g), n_c).T if g else np.zeros((n_c, 0)), columns=g)
            df.attrs.update(attrs)
            results.append(df)
        return results
    finally:
        if not keep_tmp:
            shutil.rmtree(td, ignore_errors=True)


def gene_test(
    counts,
    gene_names,
    groups: np.ndarray,
    covars: pd.DataFrame,
    cfg: DEConfig | None = None,
    offset: str = "logL",
) -> pd.DataFrame:
    """Gene test for one boundary. ``groups``: per cell 'gateway'/'A_flank'/'B_flank'/'' (excluded).

    ``offset``: normalisation, one of ``OFFSET_METHODS`` (default ``"logL"`` = covars['log_L']).
    See ``analysis/config/offset_choice.yaml`` for the chosen offset. Returns the table of
    :func:`call_genes` (one row per tested gene) with ``attrs['T']`` = number of bell + valley calls."""
    cfg = cfg or DEConfig()
    groups = np.asarray(groups).astype(str)
    cells = np.flatnonzero(np.isin(groups, GROUPS))
    for g in GROUPS:
        if not np.any(groups[cells] == g):
            raise ValueError(f"group {g} is empty")
    res = run_glmgampoi_jobs(counts, gene_names, covars, [{"cells": cells, "group": groups[cells]}], cfg, offset=offset)[0]
    called = call_genes(res, cfg)
    called.attrs.update(res.attrs)
    called.attrs["T"] = boundary_T(called)
    return called


def covariates_frame(counts, S=None, G2M=None, batch=None) -> pd.DataFrame:
    """Covariate table: log_L (natural log of total counts) and optional S, G2M, batch."""
    L = np.asarray(sparse.csr_matrix(counts).sum(axis=1)).ravel().astype(np.float64)
    if (L <= 0).any():
        raise ValueError("cells with zero library size")
    d = {"log_L": np.log(L)}
    if S is not None:
        d["S"] = np.asarray(S, dtype=np.float64)
    if G2M is not None:
        d["G2M"] = np.asarray(G2M, dtype=np.float64)
    if batch is not None:
        d["batch"] = np.asarray(batch).astype(str)
    return pd.DataFrame(d)


# ===================================================== score-statistic fallback
# Boundary-level test: T is computed from a score statistic with the overdispersion fixed from the
# fit at the observed boundary, the same way for observed and null sets. NB log-link GLM with offset
# O_ig = log L_i + gamma_g' c_i (covariate effects gamma_g and overdispersion phi_g fixed from the
# real boundary's glmGamPoi fit). For the contrast "A_flank vs gateway" (H0: beta_A = 0, beta_B free)
# the score is U_A = sum_{i in A} (y_i - mu_i) / (1 + phi mu_i) at the H0 MLE (gateway and A_flank
# share a mean), and the efficient information reduces exactly to W_A W_gw / (W_A + W_gw) with
# W_k = sum_{i in k} mu_i / (1 + phi mu_i). z = U / sqrt(I_eff) ~ N(0, 1); two-sided p = 2 Phi(-|z|).
# lfc (log2) comes from the per-group MLEs of the full model (capped at +-10 like glmGamPoi).
# Everything downstream (one-sided p, IUT, BH, calls, T) is identical to the glmGamPoi path.


def _sums(parts, eta, ph):
    """f and f' of the NB score equation summed over (Y, E) parts for log-mean eta."""
    m = np.exp(eta)[None, :]
    f = 0.0
    fp = 0.0
    for Y, E in parts:
        mu = E * m
        den = 1.0 + ph[None, :] * mu
        f = f + ((Y - mu) / den).sum(axis=0)
        fp = fp - (mu * (1.0 + ph[None, :] * Y) / den**2).sum(axis=0)
    return f, fp


def _group_mle(parts, phi: np.ndarray, n_iter: int = 3) -> np.ndarray:
    """MLE of m_g in mu_ig = E_ig * m_g over the cells in ``parts`` [(Y, E), ...] (phi fixed).

    E may be (n, 1) (offset only) or (n, genes). Newton in log m from the Poisson estimate.
    """
    sy = sum(Y.sum(axis=0) for Y, _ in parts)
    G = sy.size
    se = sum(np.broadcast_to(E, (E.shape[0], G)).sum(axis=0) for _, E in parts)
    m = np.where(sy > 0, sy / np.maximum(se, 1e-300), 0.0)
    pos = np.flatnonzero(sy > 0)
    if pos.size == 0 or n_iter == 0:
        return m
    sub = [(Y[:, pos], E if E.shape[1] == 1 else E[:, pos]) for Y, E in parts]
    ph = phi[pos]
    eta = np.log(m[pos])
    for _ in range(n_iter):
        f, fp = _sums(sub, eta, ph)
        step = np.clip(f / np.where(fp < 0, fp, -1e-12), -5, 5)
        eta = eta - step
        if np.max(np.abs(step)) < 1e-8:
            break
    m[pos] = np.exp(eta)
    return m


def score_test(
    counts,
    gene_names,
    groups: np.ndarray,
    phi: np.ndarray,
    offset,
    gamma: np.ndarray | None = None,
    covars: pd.DataFrame | None = None,
    cfg: DEConfig | None = None,
    gene_chunk: int = 2000,
    newton_iter: int = 3,
) -> pd.DataFrame:
    """Score-statistic gene test with fixed overdispersion (fallback for large null budgets).

    ``phi``: per-gene overdispersion (glmGamPoi ``overdispersion``) for ``gene_names``.
    ``offset``: per-cell natural-log offset (array over all rows of ``counts``; e.g. log library size),
    or a method name from ``OFFSET_METHODS`` computed on this call's cells and groups (use the same
    method as the real fit that supplied ``phi``). ``gamma``: optional DataFrame (rows aligned with
    ``gene_names``; columns as in glmGamPoi's model matrix) of covariate effects fixed from the real
    fit, applied to ``covars`` (missing batch levels -> 0).
    Nuisance means come from ``newton_iter`` Newton steps started at the Poisson estimate; the
    Neyman-orthogonalised (efficient) score U_A - W_A/(W_A+W_gw) * sum_{gw u A} r is used, which is
    valid with a root-n-consistent nuisance estimate and equals U_A at the exact H0 MLE.
    Returns the same columns as ``gene_test`` (``lfc_A``, ``p_A``, ``lfc_B``, ``p_B``, calls, T).
    """
    from scipy.stats import norm

    cfg = cfg or DEConfig()
    groups = np.asarray(groups).astype(str)
    # cells ordered gateway | A_flank | B_flank so that groups are contiguous row slices (views)
    idx = {k: np.flatnonzero(groups == k) for k in GROUPS}
    cells = np.concatenate([idx[k] for k in GROUPS])
    sizes = [idx[k].size for k in GROUPS]
    bounds = np.cumsum([0] + sizes)
    sl = {k: slice(bounds[j], bounds[j + 1]) for j, k in enumerate(GROUPS)}
    X = sparse.csr_matrix(counts)[cells]
    if isinstance(offset, str):
        off = job_offsets(counts, [cells], [groups[cells]], offset)[0]
    else:
        off = np.asarray(offset, dtype=np.float64)[cells]
    n = cells.size
    gene_names = np.asarray(gene_names).astype(str)
    phi = np.asarray(phi, dtype=np.float64)
    det = np.asarray((X > 0).sum(axis=0)).ravel()
    keep = det >= max(cfg.min_cells, int(np.ceil(cfg.min_detect_frac * n)))
    out = {k: np.full(gene_names.size, np.nan) for k in ("lfc_A", "p_A", "z_A", "lfc_B", "p_B", "z_B")}
    Xc = X.tocsc()
    cov_cells = covars.iloc[cells].reset_index(drop=True) if (gamma is not None and covars is not None) else None
    e_vec = np.exp(off)[:, None]
    for s0 in range(0, gene_names.size, gene_chunk):
        cols = np.arange(s0, min(s0 + gene_chunk, gene_names.size))
        cols = cols[keep[cols]]
        if cols.size == 0:
            continue
        Y = Xc[:, cols].toarray().astype(np.float64)
        if cov_cells is not None:
            E = np.exp(off[:, None] + _covariate_offset(gamma.iloc[cols].reset_index(drop=True), cov_cells))
        else:
            E = e_vec
        part = {k: (Y[sl[k]], E[sl[k]]) for k in GROUPS}
        ph = phi[cols]
        m_full = {k: _group_mle([part[k]], ph, n_iter=newton_iter) for k in GROUPS}
        for side in ("A_flank", "B_flank"):
            merged = [part["gateway"], part[side]]
            m0 = _group_mle(merged, ph, n_iter=newton_iter)
            stats = []
            for Yk, Ek in merged:
                mu = Ek * m0[None, :]
                den = 1.0 + ph[None, :] * mu
                stats.append((((Yk - mu) / den).sum(axis=0), (mu / den).sum(axis=0)))
            (rg, Wg), (rk, Wk) = stats
            tot = Wk + Wg
            U = rk - np.where(tot > 0, Wk / np.maximum(tot, 1e-300), 0.0) * (rk + rg)
            I = np.where(tot > 0, Wk * Wg / np.maximum(tot, 1e-300), 0.0)
            z = np.where(I > 0, U / np.sqrt(np.maximum(I, 1e-300)), 0.0)
            p = np.where(I > 0, 2 * norm.sf(np.abs(z)), 1.0)
            mg, ms = m_full["gateway"], m_full[side]
            with np.errstate(divide="ignore", invalid="ignore"):
                lfc = np.log2(ms / mg)
            lfc = np.where((mg == 0) & (ms == 0), 0.0, lfc)
            lfc = np.clip(np.nan_to_num(lfc, nan=0.0, posinf=10.0, neginf=-10.0), -10, 10)
            key = "A" if side == "A_flank" else "B"
            out[f"lfc_{key}"][cols] = lfc
            out[f"p_{key}"][cols] = p
            out[f"z_{key}"][cols] = z
    res = pd.DataFrame({"gene": gene_names, **out, "overdispersion": phi})
    res = res[keep].reset_index(drop=True)
    called = call_genes(res, cfg)
    called.attrs["T"] = boundary_T(called)
    called.attrs["method"] = "score (fixed overdispersion)"
    called.attrs["offset"] = offset if isinstance(offset, str) else "given"
    return called


def _covariate_offset(gamma_rows: np.ndarray, cov: pd.DataFrame) -> np.ndarray:
    """(cells x genes) sum of fixed covariate effects. ``gamma_rows`` is a DataFrame-like array with
    columns named like glmGamPoi's model matrix (e.g. 'S', 'G2M', 'batchX')."""
    if isinstance(gamma_rows, pd.DataFrame):
        G = gamma_rows
    else:
        raise TypeError("gamma must be a DataFrame (genes x covariate columns)")
    total = np.zeros((len(cov), len(G)))
    for col in G.columns:
        if col in cov.columns and np.issubdtype(cov[col].dtype, np.number):
            total += cov[col].to_numpy()[:, None] * G[col].to_numpy()[None, :]
        elif col.startswith("batch") and "batch" in cov.columns:
            lvl = col[len("batch"):]
            total += (cov["batch"].astype(str).to_numpy() == lvl)[:, None] * G[col].to_numpy()[None, :]
    return total


def fixed_parameters_from_fit(fit_table: pd.DataFrame) -> tuple:
    """(gene_names, phi, gamma DataFrame) from ``run_glmgampoi_jobs(mode='fit')`` output.
    gamma holds covariate coefficients (natural log scale), excluding intercept and group terms."""
    cov_cols = [c for c in fit_table.columns if c not in ("gene", "overdispersion", "Intercept", "groupA_flank", "groupB_flank")]
    return fit_table["gene"].to_numpy().astype(str), fit_table["overdispersion"].to_numpy(), fit_table[cov_cols].reset_index(drop=True)
