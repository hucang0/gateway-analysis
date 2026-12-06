"""Program test: bell and valley gene tests on counts not used to select the cells.

Model per gene (glmGamPoi through Rscript, ``r/glmgampoi.R``), on the test counts:

    log E[y_ig] = o_i + b0 + bA 1[A-flank] + bB 1[B-flank] + g' c_i

with one group factor {gateway (reference), A_flank, B_flank}, covariates c_i in {S, G2M, batch}
(absent or constant covariates and absent batch levels are dropped) and the offset
o_i = log(total counts of cell i over all genes) + log(TMM factor of the cell's group), with edgeR
TMM computed between the gateway, A-flank and B-flank pseudo-bulks (``offset="tmm_groups"``,
the locked choice). Each flank-versus-gateway contrast is tested with a quasi-likelihood F test
(``test_de``; lfc = log2(flank / gateway)) and converted to a one-sided p-value.

* Bell gene: gateway above both flanks. p_bell = max of the two one-sided p-values
  (intersection-union test); BH within the boundary; call if q_bell < 0.05 and
  log2 FC >= 0.5 against each flank (lfc_A <= -0.5 and lfc_B <= -0.5). Valley genes symmetric.
  Bell and valley genes are separate BH families.
* Gene filter (group-blind): detected in at least max(3, 1%) of the fitted cells.
* Boundary statistic T = number of bell + valley calls.

For null budgets (999 pseudo-boundaries per boundary), :func:`score_test` computes the same
calls from a negative-binomial score test with the overdispersion and covariate effects fixed
from the observed boundary's glmGamPoi fit (``mode="fit"``); the observed T of the boundary-level
test is computed the same way.
"""

from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as spio
from scipy import sparse

from . import _r
from .config import section
from .stats import bh

GROUPS = ("gateway", "A_flank", "B_flank")
OFFSET_METHODS = ("tmm_groups", "logL", "poscounts", "deconvolution")


@dataclass
class DEConfig:
    """Program-test settings (defaults: the locked profile)."""

    lfc_thr: float = 0.5
    fdr: float = 0.05
    min_detect_frac: float = 0.01
    min_cells: int = 3
    covariates: tuple = ("S", "G2M", "batch")
    offset: str = "tmm_groups"

    @classmethod
    def locked(cls, **override) -> "DEConfig":
        g = section("gate2")
        d = dict(lfc_thr=g["lfc_min"], fdr=g["fdr"], min_detect_frac=g["min_detect_frac"], min_cells=g["min_cells"],
                 covariates=tuple(g["covariates"]), offset=g["offset"])
        d.update(override)
        return cls(**d)


# ------------------------------------------------------------------ statistics
def one_sided(p, lfc, expect_negative: bool) -> np.ndarray:
    """Two-sided p and estimated lfc -> one-sided p for the expected direction."""
    p = np.asarray(p, dtype=np.float64)
    lfc = np.asarray(lfc, dtype=np.float64)
    # half the two-sided p when the estimate points in the expected direction, 1 - p / 2 otherwise
    good = lfc < 0 if expect_negative else lfc > 0
    out = np.where(good, p / 2.0, 1.0 - p / 2.0)
    out[~np.isfinite(p) | ~np.isfinite(lfc)] = 1.0
    return np.clip(out, 0.0, 1.0)


def call_genes(res: pd.DataFrame, cfg: DEConfig | None = None) -> pd.DataFrame:
    """Add one-sided p, intersection-union p, BH q and bell / valley calls to a per-gene table
    with columns gene, lfc_A, p_A, lfc_B, p_B (lfc = log2(flank / gateway))."""
    cfg = cfg or DEConfig.locked()
    r = res.copy()
    # bell: gateway above the flank, i.e. lfc = log2(flank / gateway) < 0 against both flanks
    r["p1_bell_A"] = one_sided(r["p_A"], r["lfc_A"], True)
    r["p1_bell_B"] = one_sided(r["p_B"], r["lfc_B"], True)
    r["p1_valley_A"] = one_sided(r["p_A"], r["lfc_A"], False)
    r["p1_valley_B"] = one_sided(r["p_B"], r["lfc_B"], False)
    r["p_bell"] = np.maximum(r["p1_bell_A"], r["p1_bell_B"])
    r["p_valley"] = np.maximum(r["p1_valley_A"], r["p1_valley_B"])
    # genes without both p-values leave the BH family; bell and valley are adjusted separately
    tested = r["p_A"].notna() & r["p_B"].notna()
    r["q_bell"] = bh(np.where(tested, r["p_bell"], np.nan))
    r["q_valley"] = bh(np.where(tested, r["p_valley"], np.nan))
    thr = cfg.lfc_thr
    r["bell"] = (r["q_bell"] < cfg.fdr) & (r["lfc_A"] <= -thr) & (r["lfc_B"] <= -thr)
    r["valley"] = (r["q_valley"] < cfg.fdr) & (r["lfc_A"] >= thr) & (r["lfc_B"] >= thr)
    return r


def boundary_T(called: pd.DataFrame) -> int:
    """Boundary statistic T: the number of bell plus valley calls."""
    return int(called["bell"].sum() + called["valley"].sum())


def frozen_lists(called: pd.DataFrame) -> pd.DataFrame:
    """Bell and valley calls of a discovery test as the list of discovery genes carried to a held-out
    unit (gene, direction, lfc_A, lfc_B, q)."""
    b = called.loc[called["bell"], ["gene", "lfc_A", "lfc_B", "q_bell"]].rename(columns={"q_bell": "q"}).assign(direction="bell")
    v = called.loc[called["valley"], ["gene", "lfc_A", "lfc_B", "q_valley"]].rename(columns={"q_valley": "q"}).assign(direction="valley")
    return pd.concat([b, v], ignore_index=True)


# --------------------------------------------------------------------- groups
def make_groups(n_cells: int, gateway, labels, a: str, b: str, max_flank: int | None = None, seed: int | None = None) -> np.ndarray:
    """Per-cell group: 'gateway' for every gateway cell (any label); 'A_flank' / 'B_flank' for A / B cells
    outside the gateway set (subsampled to ``max_flank`` each); '' otherwise."""
    g2 = section("gate2")
    max_flank = g2["max_flank"] if max_flank is None else max_flank
    seed = g2["flank_seed"] if seed is None else seed
    lab = np.asarray(labels).astype(str)
    g = np.full(n_cells, "", dtype=object)
    in_c = np.zeros(n_cells, dtype=bool)
    in_c[np.asarray(gateway, dtype=np.int64)] = True
    rng = np.random.default_rng(seed)
    # flanks: A / B cells outside the gateway set (contact-set cells of rejected components included)
    for lv, name in ((a, "A_flank"), (b, "B_flank")):
        idx = np.flatnonzero((lab == lv) & ~in_c)
        if idx.size > max_flank:
            idx = np.sort(rng.choice(idx, size=max_flank, replace=False))
        g[idx] = name
    g[in_c] = "gateway"
    return g


def covariates_frame(counts, S=None, G2M=None, batch=None) -> pd.DataFrame:
    """Covariates: log_L (natural log of total counts over all genes) and optional S, G2M, batch."""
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


# ------------------------------------------------------------------- offsets
def tmm_factors(P: np.ndarray, logratio_trim: float = 0.3, sum_trim: float = 0.05) -> np.ndarray:
    """edgeR ``calcNormFactors(method = "TMM")`` (edgeR 4 defaults) for the columns of ``P``
    (genes x samples, here group pseudo-bulks). Factors scaled to geometric mean 1."""
    from scipy.stats import rankdata

    P = np.asarray(P, dtype=np.float64)
    lib = P.sum(axis=0)  # library sizes before dropping all-zero genes, as in edgeR
    P = P[(P > 0).any(axis=1)]
    # reference column: upper quartile closest to the mean upper quartile (edgeR's refColumn rule)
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
        # trim 30% of log ratios (M) and 5% of mean log expression (A) at each end, then take the
        # inverse-variance weighted mean of the kept M values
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
    """glmGamPoi ``size_factors = "poscounts"`` (cells x genes), scaled to geometric mean 1."""
    X = sparse.csr_matrix(X, dtype=np.float64)
    n = X.shape[0]
    # per-gene log geometric mean of (count + 0.5) over all cells; zeros contribute log(0.5)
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
    sf[~ok] = 0.001  # cells without counts, as in glmGamPoi
    return sf


def size_factors_deconvolution(Xs: list, tmp_root=None) -> list:
    """scran pooled-deconvolution size factors for several cell sets (one R session)."""
    td = Path(tempfile.mkdtemp(prefix="gw_sf_", dir=tmp_root))
    try:
        mats = [sparse.csr_matrix(X) for X in Xs]
        big = sparse.vstack(mats).T.tocoo()
        if np.all(np.mod(big.data, 1) == 0):
            big = big.astype(np.int64)
        spio.mmwrite(str(td / "counts.mtx"), big)
        off, rows = 0, []
        for j, X in enumerate(mats):
            rows.append(pd.DataFrame({"job": j, "cell": np.arange(off, off + X.shape[0]) + 1}))
            off += X.shape[0]
        pd.concat(rows).to_csv(td / "jobs.csv", index=False)
        _r.run(_r.R_DIR / "scran_sizefactors.R", [td])
        return [pd.read_csv(td / f"sf_{j}.csv")["sf"].to_numpy() for j in range(len(mats))]
    finally:
        shutil.rmtree(td, ignore_errors=True)


def job_offsets(counts, cells_list: list, groups_list: list, method: str = "tmm_groups", tmp_root=None) -> list:
    """Natural-log offsets for each job (rows ``cells_list[j]`` of ``counts``; their groups).

    ``counts`` must hold all genes (library sizes and TMM use every gene).
    * ``tmm_groups``: log total counts + log TMM factor of the cell's group (locked choice).
    * ``logL``: log total counts.
    * ``poscounts``: log glmGamPoi poscounts size factors on the job's cells.
    * ``deconvolution``: log scran pooled size factors on the job's cells.
    """
    if method not in OFFSET_METHODS:
        raise ValueError(f"offset must be one of {OFFSET_METHODS}")
    X = sparse.csr_matrix(counts)
    if method == "deconvolution":
        sfs = size_factors_deconvolution([X[np.asarray(c)] for c in cells_list], tmp_root=tmp_root)
        return [np.log(np.maximum(sf, 1e-3)) for sf in sfs]
    out = []
    for cells, grp in zip(cells_list, groups_list):
        Xj = X[np.asarray(cells)]
        L = np.asarray(Xj.sum(axis=1)).ravel().astype(np.float64)
        if method == "logL":
            out.append(np.log(np.maximum(L, 1.0)))
        elif method == "poscounts":
            out.append(np.log(size_factors_poscounts(Xj)))
        else:
            if grp is None:
                raise ValueError("tmm_groups needs the groups")
            g = np.asarray(grp).astype(str)
            levels = [k for k in GROUPS if np.any(g == k)]
            P = np.column_stack([np.asarray(Xj[np.flatnonzero(g == k)].sum(axis=0)).ravel() for k in levels])
            fac = dict(zip(levels, tmm_factors(P)))
            out.append(np.log(np.maximum(L, 1.0)) + np.log(np.array([fac.get(x, 1.0) for x in g])))
    return out


# ------------------------------------------------------------------ R bridge
def _write_inputs(td: Path, counts, gene_names, covars: pd.DataFrame, jobs: list, cfg: DEConfig, offsets=None,
                  residual_genes=None) -> int:
    """Write the file-exchange inputs of ``r/glmgampoi.R`` (see its header) to ``td``; returns the number of jobs.

    Only the union of the job cells is written, as a genes x cells MatrixMarket file; ``jobs.csv``
    refers to its columns (1-based). ``covars`` rows must be aligned with the rows of ``counts``.
    """
    X = sparse.csr_matrix(counts)
    union = np.unique(np.concatenate([np.asarray(j["cells"], dtype=np.int64) for j in jobs]))
    pos = -np.ones(X.shape[0], dtype=np.int64)
    pos[union] = np.arange(union.size)
    Xu = X[union].T.tocoo()
    if np.all(np.mod(Xu.data, 1) == 0):
        Xu = Xu.astype(np.int64)
    spio.mmwrite(str(td / "counts.mtx"), Xu)
    (td / "genes.txt").write_text("\n".join(map(str, gene_names)) + "\n")
    cv = covars.iloc[union].reset_index(drop=True).copy()
    if "log_L" not in cv:
        raise ValueError("covars needs a log_L column")
    cv[["log_L"] + [c for c in cfg.covariates if c in cv.columns]].to_csv(td / "covars.csv", index=False)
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


def run_glmgampoi(counts, gene_names, covars: pd.DataFrame, jobs: list, cfg: DEConfig | None = None, mode: str = "de",
                  n_workers: int = 1, residual_genes=None, tmp_root=None, offset: str | None = None) -> list:
    """Run several glmGamPoi fits that share one count matrix (``counts``: cells x genes, all genes).

    ``jobs``: dicts with ``cells`` (row indices) and ``group`` (GROUPS values; not needed for
    ``mode="residuals"``) and optionally a precomputed ``offset`` array. ``offset`` (default
    ``cfg.offset``) names the offset method for jobs without their own. Returns per job:
    mode "de" -> raw test table; "fit" -> coefficient table; "defit" -> (raw test table, coefficient
    table); "residuals" -> cells x genes DataFrame. ``attrs`` hold covariates used and fit time.
    """
    cfg = cfg or DEConfig.locked()
    offset = cfg.offset if offset is None else offset
    td = Path(tempfile.mkdtemp(prefix="gw_de_", dir=tmp_root))
    try:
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
            else:
                offsets.append(covars["log_L"].to_numpy()[np.asarray(j["cells"])])
        n_jobs = _write_inputs(td, counts, gene_names, covars, jobs, cfg, offsets=offsets, residual_genes=residual_genes)
        out = td / "out"
        # jobs dealt round-robin to n_workers concurrent R sessions (one Rscript process each)
        chunks = [c for c in (list(range(n_jobs))[w::max(1, n_workers)] for w in range(max(1, n_workers))) if c]

        def _run(ci):
            f = td / f"jobids_{ci}.txt"
            f.write_text("\n".join(map(str, chunks[ci])) + "\n")
            _r.run(_r.R_DIR / "glmgampoi.R", [td, out, mode, f])

        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            list(ex.map(_run, range(len(chunks))))
        results = []
        for jid in range(n_jobs):
            meta = (out / f"meta_{jid}.txt").read_text().splitlines()
            attrs = {"covariates_used": meta[0] if meta else "", "fit_seconds": float(meta[1]), "n_cells": int(meta[2]),
                     "n_genes_tested": int(meta[3]), "offset": offset}
            if mode == "de":
                res = pd.read_csv(out / f"job_{jid}.csv")
                res.attrs.update(attrs)
            elif mode == "fit":
                res = pd.read_csv(out / f"fit_{jid}.csv")
                res.attrs.update(attrs)
            elif mode == "defit":
                d1, d2 = pd.read_csv(out / f"job_{jid}.csv"), pd.read_csv(out / f"fit_{jid}.csv")
                d1.attrs.update(attrs)
                d2.attrs.update(attrs)
                res = (d1, d2)
            else:
                g = (out / f"resgenes_{jid}.txt").read_text().splitlines()
                # R writes t(R) column-major, i.e. genes x cells row-major; transposed to cells x genes
                v = np.fromfile(out / f"res_{jid}.bin", dtype=np.float64)
                n_c = attrs["n_cells"]
                res = pd.DataFrame(v.reshape(len(g), n_c).T if g else np.zeros((n_c, 0)), columns=g)
                res.attrs.update(attrs)
            results.append(res)
        return results
    finally:
        shutil.rmtree(td, ignore_errors=True)


def gene_tests(counts, gene_names, covars: pd.DataFrame, groups_list: list, cfg: DEConfig | None = None, n_workers: int = 1,
               with_fit: bool = False, tmp_root=None) -> list:
    """Program test for several boundaries on one count matrix.

    ``groups_list``: per boundary, a full-length array of groups (:func:`make_groups`). Returns per
    boundary the called table (``call_genes``; ``attrs['T']``), or (called, fit table) if ``with_fit``.
    """
    cfg = cfg or DEConfig.locked()
    jobs = []
    for groups in groups_list:
        groups = np.asarray(groups).astype(str)
        cells = np.flatnonzero(np.isin(groups, GROUPS))
        for g in GROUPS:
            if not np.any(groups[cells] == g):
                raise ValueError(f"group {g} is empty")
        jobs.append({"cells": cells, "group": groups[cells]})
    raw = run_glmgampoi(counts, gene_names, covars, jobs, cfg, mode="defit" if with_fit else "de", n_workers=n_workers,
                        tmp_root=tmp_root)
    out = []
    for r in raw:
        tab, fit = r if with_fit else (r, None)
        called = call_genes(tab, cfg)
        called.attrs.update(tab.attrs)
        called.attrs["T"] = boundary_T(called)
        out.append((called, fit) if with_fit else called)
    return out


def gene_test(counts, gene_names, groups, covars: pd.DataFrame, cfg: DEConfig | None = None, with_fit: bool = False):
    """Program test for one boundary. ``groups``: per cell 'gateway' / 'A_flank' / 'B_flank' / '' (excluded)."""
    return gene_tests(counts, gene_names, covars, [groups], cfg, with_fit=with_fit)[0]


def fixed_parameters_from_fit(fit_table: pd.DataFrame) -> tuple:
    """(gene names, overdispersion, covariate-effect DataFrame) from a glmGamPoi coefficient table.
    Covariate effects exclude the intercept and the group terms (natural-log scale)."""
    cov_cols = [c for c in fit_table.columns if c not in ("gene", "overdispersion", "Intercept", "groupA_flank", "groupB_flank")]
    return (fit_table["gene"].to_numpy().astype(str), fit_table["overdispersion"].to_numpy(),
            fit_table[cov_cols].reset_index(drop=True))


# ===================================================== fixed-overdispersion score test
# NB log-link GLM with offset O_ig = o_i + gamma_g' c_i (gamma_g and phi_g fixed from the observed
# boundary's glmGamPoi fit). For "A_flank vs gateway" (H0: b_A = 0) the efficient score is
# U = r_A - W_A / (W_A + W_gw) (r_A + r_gw), r_k = sum_{i in k} (y_i - mu_i) / (1 + phi mu_i),
# W_k = sum_{i in k} mu_i / (1 + phi mu_i), evaluated at the H0 mean shared by gateway and A_flank;
# I = W_A W_gw / (W_A + W_gw); z = U / sqrt(I); two-sided p = 2 Phi(-|z|). lfc (log2) comes from
# the per-group MLEs (capped at +-10). Everything downstream is identical to the glmGamPoi path.


def _sums(parts, eta, ph):
    """Score of log m and its derivative for a group mean m = exp(eta) shared by ``parts``.

    ``parts``: list of (Y cells x genes, E multiplicative offset, cells x 1 or cells x genes).
    """
    m = np.exp(eta)[None, :]
    f = 0.0
    fp = 0.0
    for Y, E in parts:
        mu = E * m
        den = 1.0 + ph[None, :] * mu
        f = f + ((Y - mu) / den).sum(axis=0)
        fp = fp - (mu * (1.0 + ph[None, :] * Y) / den**2).sum(axis=0)
    return f, fp


def _group_mle(parts, phi, n_iter: int = 3):
    """Per-gene MLE of a common mean multiplier m for the cells of ``parts`` (NB with fixed ``phi``).

    Starts from the Poisson solution sum(y) / sum(E) and takes ``n_iter`` Newton steps on log m
    (steps capped at +-5); genes without counts keep m = 0.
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


def _covariate_offset(gamma: pd.DataFrame, cov: pd.DataFrame) -> np.ndarray:
    """Fixed covariate part of the linear predictor, cells x genes (natural log).

    ``gamma``: genes x coefficients with glmGamPoi names. Numeric columns of ``cov`` (S, G2M) are
    multiplied by their coefficient; a coefficient ``batch<level>`` applies to the cells whose
    ``cov['batch']`` equals ``<level>`` (the reference level has no coefficient and contributes 0).
    Coefficients without a matching covariate are ignored.
    """
    total = np.zeros((len(cov), len(gamma)))
    for col in gamma.columns:
        if col in cov.columns and np.issubdtype(cov[col].dtype, np.number):
            total += cov[col].to_numpy()[:, None] * gamma[col].to_numpy()[None, :]
        elif col.startswith("batch") and "batch" in cov.columns:
            lvl = col[len("batch"):]
            total += (cov["batch"].astype(str).to_numpy() == lvl)[:, None] * gamma[col].to_numpy()[None, :]
    return total


def score_test(counts, gene_names, groups, phi, offset, gamma: pd.DataFrame | None = None, covars: pd.DataFrame | None = None,
               cfg: DEConfig | None = None, gene_chunk: int = 2000, newton_iter: int = 3, offset_counts=None) -> pd.DataFrame:
    """Score-statistic gene test with fixed overdispersion (null budgets).

    ``counts``: cells x genes for ``gene_names`` (typically the genes of the observed fit);
    ``phi``: their overdispersions; ``offset``: per-cell natural-log offset over all rows, or a
    method name computed on this call's cells and groups from ``offset_counts`` (all genes;
    default ``counts``); ``gamma``: covariate effects fixed from the observed fit, applied to
    ``covars``. Returns the same columns as :func:`gene_test` with ``attrs['T']``.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _score_test(counts, gene_names, groups, phi, offset, gamma, covars, cfg, gene_chunk, newton_iter, offset_counts)


def _score_test(counts, gene_names, groups, phi, offset, gamma, covars, cfg, gene_chunk, newton_iter, offset_counts):
    from scipy.stats import norm

    cfg = cfg or DEConfig.locked()
    groups = np.asarray(groups).astype(str)
    # fitted cells reordered as gateway | A_flank | B_flank; ``sl`` holds each group's row slice
    idx = {k: np.flatnonzero(groups == k) for k in GROUPS}
    cells = np.concatenate([idx[k] for k in GROUPS])
    bounds = np.cumsum([0] + [idx[k].size for k in GROUPS])
    sl = {k: slice(bounds[j], bounds[j + 1]) for j, k in enumerate(GROUPS)}
    X = sparse.csr_matrix(counts)[cells]
    if isinstance(offset, str):
        src = counts if offset_counts is None else offset_counts
        off = job_offsets(src, [cells], [groups[cells]], offset)[0]
    else:
        off = np.asarray(offset, dtype=np.float64)[cells]
    n = cells.size
    gene_names = np.asarray(gene_names).astype(str)
    phi = np.asarray(phi, dtype=np.float64)
    # same group-blind gene filter as the R backend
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
        E = np.exp(off[:, None] + _covariate_offset(gamma.iloc[cols].reset_index(drop=True), cov_cells)) if cov_cells is not None else e_vec
        part = {k: (Y[sl[k]], E[sl[k]]) for k in GROUPS}
        ph = phi[cols]
        # per-group means give the reported lfc; the score itself is evaluated at the H0 mean m0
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
    called.attrs["method"] = "score test (fixed overdispersion)"
    return called


@dataclass
class FixedFit:
    """Fixed parameters of an observed boundary's fit, for score tests on null sets.

    With a batch factor, glmGamPoi can return very large coefficients for batch levels in which a gene
    is never detected; such genes become untestable in the score test (p = 1). The score test is
    invariant to adding a per-gene constant to all batch effects, so they can be re-centred per gene
    (median over levels) when many genes are affected (as done for the many-library WOT design).
    """

    genes: np.ndarray
    phi: np.ndarray
    gamma: pd.DataFrame
    cols: np.ndarray = field(repr=False)  # column indices of ``genes`` in the full count matrix

    @classmethod
    def from_fit_table(cls, fit_table: pd.DataFrame, all_genes) -> "FixedFit":
        g, phi, gamma = fixed_parameters_from_fit(fit_table)
        pos = {x: j for j, x in enumerate(np.asarray(all_genes).astype(str))}
        return cls(g, np.nan_to_num(phi, nan=0.0), gamma, np.array([pos[x] for x in g], dtype=np.int64))

    def score(self, counts_all, groups, covars: pd.DataFrame | None, cfg: DEConfig | None = None, offset=None) -> pd.DataFrame:
        """Score test on ``groups`` with the offset method of ``cfg`` computed on all genes.

        ``counts_all``: cells x all genes (the genes of the fit are taken by ``cols``); ``groups``: per
        cell group labels, e.g. :meth:`gateway.nulls.PseudoBoundary.groups`. Returns the called table.
        """
        cfg = cfg or DEConfig.locked()
        X = sparse.csr_matrix(counts_all)
        off = cfg.offset if offset is None else offset
        gamma = self.gamma if (covars is not None and self.gamma.shape[1]) else None
        return score_test(X[:, self.cols], self.genes, groups, self.phi, off, gamma=gamma, covars=covars, cfg=cfg,
                          offset_counts=X)
