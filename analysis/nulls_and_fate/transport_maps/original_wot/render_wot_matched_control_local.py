"""Functions of the original WOT analysis (archive: analysis/exp/wot/scripts/render_wot_matched_control_local.py),
vendored unchanged: the matched-control comparison (1:1, 1:5, 1:10; random and latent-neighbourhood matching) used by
s4_claims.py, which replaces LOOKUP_PATHS[cond] to swap the per-cell F_iPSC."""
from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

EXP_DIR = P.original("analysis/exp/wot")
RESULTS_DIR = EXP_DIR / "results"
VALIDATION_DIR = RESULTS_DIR / "derived" / "local_validation"
EMB_PATHS = {
    "serum": RESULTS_DIR / "wot_serum" / "trained" / "embeddings.h5ad",
    "2i": RESULTS_DIR / "wot_2i" / "trained" / "embeddings.h5ad",
}
LOOKUP_PATHS = {
    "serum": VALIDATION_DIR / "serum_pipsc_lookup.csv.gz",
    "2i": VALIDATION_DIR / "2i_pipsc_lookup.csv.gz",
}
SOURCE_LOOKUP_PATHS = {
    "serum": RESULTS_DIR / "inputs" / "wot_serum_non_ips_source.csv.gz",
    "2i": RESULTS_DIR / "inputs" / "wot_2i_non_ips_source.csv.gz",
}

SEED = 42
RATIOS = [1, 5, 10]
N_BOOT = 600


def coarsen_fate(values: np.ndarray) -> np.ndarray:
    coarse = np.array([str(value).split(";")[0] if str(value) not in {"", "nan"} else "" for value in values], dtype=object)
    coarse[(coarse == "")] = "MET"
    return coarse.astype(str)


def load_data(cond: str) -> dict[str, object]:
    """Per-cell gateway flag, day, fate, source lineage (matching stratum), BMI-scVI latent and p_ipsc of one
    condition; p_ipsc comes from LOOKUP_PATHS[cond]."""
    adata = ad.read_h5ad(EMB_PATHS[cond], backed="r")
    obs = adata.obs
    barcodes = np.asarray(adata.obs_names).astype(str)
    fine = np.array(obs["wot_fine"]).astype(str)
    fate = np.array(obs["wot_major_simple"]).astype(str) if "wot_major_simple" in obs.columns else coarsen_fate(fine)
    fate[(fine == "MET") & (fate == "")] = "MET"
    if SOURCE_LOOKUP_PATHS[cond].exists():
        source_lookup = pd.read_csv(SOURCE_LOOKUP_PATHS[cond]).set_index("barcode")
        source = source_lookup.reindex(barcodes)["NON_IPS_SOURCE"].fillna("").astype(str).to_numpy()
    else:
        source = (
            np.array(obs["NON_IPS_SOURCE"]).astype(str)
            if "NON_IPS_SOURCE" in obs.columns
            else coarsen_fate(fine)
        )
    source[(source == "") | (source == "nan")] = "MET"
    latent_key = "X_bmi_joint" if "X_bmi_joint" in adata.obsm else "X_bmi_scvi"
    latent = np.asarray(adata.obsm[latent_key])
    lookup = pd.read_csv(LOOKUP_PATHS[cond]).set_index("barcode")
    p_ipsc = lookup.reindex(barcodes)["p_ipsc"].to_numpy(dtype=float)
    if np.isnan(p_ipsc).all():
        raise ValueError(f"{cond}: local P(iPSC) lookup did not align to embeddings")
    gateway = np.load(RESULTS_DIR / "gateway" / f"wot_{cond}" / "MET_IPS" / "is_gateway.npy").astype(bool)
    day = pd.to_numeric(obs["day"], errors="coerce").to_numpy()
    adata.file.close()
    return {
        "is_gateway": gateway,
        "day": day,
        "fate": fate,
        "source": source,
        "latent": latent,
        "p_ipsc": p_ipsc,
        "n_cells": len(barcodes),
    }


def build_control_pool_mask(data: dict[str, object]) -> np.ndarray:
    return (~data["is_gateway"]) & (np.asarray(data["fate"]) != "IPS")


def match_single(
    gw_idx: int,
    data: dict[str, object],
    pool_indices_by_stratum: dict[tuple[float, str], np.ndarray],
    pool_indices_by_day: dict[float, np.ndarray],
    ratio: int,
    use_neighborhood: bool,
    rng: np.random.RandomState,
) -> tuple[list[int], int]:
    """Controls for one gateway cell from the non-gateway, non-iPSC pool: same day and source lineage (fallback:
    same day), either at random or the nearest in the latent. Returns (control indices, fallback code), fallback
    0 = exact stratum, 1 = day only, 2 = too few candidates (drawn with replacement) or none."""
    gw_day = float(data["day"][gw_idx])
    gw_src = str(data["source"][gw_idx])

    candidates = pool_indices_by_stratum.get((gw_day, gw_src), np.array([], dtype=int))
    fallback = 0

    # Preserve exact day+source balance whenever the stratum exists.
    # If the stratum is small, sample with replacement rather than
    # immediately broadening to day-only controls.
    if len(candidates) == 0:
        candidates = pool_indices_by_day.get(gw_day, np.array([], dtype=int))
        fallback = 1
    if len(candidates) == 0:
        return [], 2

    if use_neighborhood:
        gw_latent = data["latent"][gw_idx].reshape(1, -1)
        ctrl_latent = data["latent"][candidates]
        order = np.argsort(cdist(gw_latent, ctrl_latent, metric="euclidean").ravel())
        if len(order) >= ratio:
            selected = candidates[order[:ratio]]
        else:
            selected = candidates[order]
            extra = rng.choice(candidates, ratio - len(selected), replace=True)
            selected = np.concatenate([selected, extra])
            fallback = max(fallback, 2)
    else:
        replace = len(candidates) < ratio
        selected = rng.choice(candidates, ratio, replace=replace)
        if replace:
            fallback = max(fallback, 2)
    return list(np.asarray(selected, dtype=int)), fallback


def match_all(data: dict[str, object], ratio: int, use_neighborhood: bool, seed: int = SEED) -> pd.DataFrame:
    """1:ratio controls for every gateway cell (controls may be reused across gateway cells); one row per
    gateway cell with its p_ipsc and the mean p_ipsc of its controls."""
    rng = np.random.RandomState(seed)
    pool_mask = build_control_pool_mask(data)
    pool_idx = np.where(pool_mask)[0]
    pool_days = np.asarray(data["day"])[pool_idx]
    pool_sources = np.asarray(data["source"])[pool_idx]

    pool_by_stratum: dict[tuple[float, str], list[int]] = {}
    pool_by_day: dict[float, list[int]] = {}
    for i, pi in enumerate(pool_idx):
        d = float(pool_days[i])
        s = str(pool_sources[i])
        pool_by_stratum.setdefault((d, s), []).append(int(pi))
        pool_by_day.setdefault(d, []).append(int(pi))
    pool_by_stratum = {k: np.array(v, dtype=int) for k, v in pool_by_stratum.items()}
    pool_by_day = {k: np.array(v, dtype=int) for k, v in pool_by_day.items()}

    records = []
    gw_indices = np.where(np.asarray(data["is_gateway"], dtype=bool))[0]
    for pair_id, gw_idx in enumerate(gw_indices):
        ctrl_indices, fallback = match_single(
            int(gw_idx),
            data,
            pool_by_stratum,
            pool_by_day,
            ratio,
            use_neighborhood,
            rng,
        )
        ctrl_ps = [float(np.asarray(data["p_ipsc"])[c]) for c in ctrl_indices]
        records.append(
            {
                "pair_id": pair_id,
                "gw_idx": int(gw_idx),
                "gw_p_ipsc": float(np.asarray(data["p_ipsc"])[gw_idx]),
                "ctrl_indices": ctrl_indices,
                "mean_ctrl_p": float(np.mean(ctrl_ps)) if ctrl_ps else np.nan,
                "day": float(np.asarray(data["day"])[gw_idx]),
                "source": str(np.asarray(data["source"])[gw_idx]),
                "fallback": fallback,
                "n_controls": len(ctrl_indices),
            }
        )
    return pd.DataFrame(records)


def paired_wilcoxon(match_df: pd.DataFrame) -> tuple[float, float, float]:
    """One-sided Wilcoxon signed-rank p (gateway > mean of its controls), mean and median paired difference."""
    gw = match_df["gw_p_ipsc"].to_numpy(dtype=float)
    ctrl = match_df["mean_ctrl_p"].to_numpy(dtype=float)
    mask = ~(np.isnan(gw) | np.isnan(ctrl))
    if int(mask.sum()) < 5:
        return np.nan, np.nan, np.nan
    _, pval = wilcoxon(gw[mask], ctrl[mask], alternative="greater")
    diff = gw[mask] - ctrl[mask]
    return float(pval), float(np.mean(diff)), float(np.median(diff))


def bootstrap_ci(match_df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Bootstrap over matched sets of the mean paired difference: (bootstrap mean, 2.5th, 97.5th percentile)."""
    rng = np.random.RandomState(seed)
    gw = match_df["gw_p_ipsc"].to_numpy(dtype=float)
    ctrl = match_df["mean_ctrl_p"].to_numpy(dtype=float)
    mask = ~(np.isnan(gw) | np.isnan(ctrl))
    gw, ctrl = gw[mask], ctrl[mask]
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.choice(len(gw), len(gw), replace=True)
        diffs[i] = np.mean(gw[idx] - ctrl[idx])
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def conditional_logit(match_df: pd.DataFrame, data: dict[str, object], n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float, float]:
    """Conditional logistic regression of case status on the within-set rank of p_ipsc (rank / set size).

    Penalised (Firth-type, -0.5 log information) conditional likelihood, maximised over beta in [-20, 20]; the
    "log-OR" is per unit of this scaled rank. Returns (beta, bootstrap 2.5th and 97.5th percentiles over matched
    sets, bootstrap SD).
    """
    sets = []
    p_ipsc = np.asarray(data["p_ipsc"], dtype=float)
    for _, row in match_df.iterrows():
        raw_case = p_ipsc[int(row["gw_idx"])]
        raw_ctrl = np.array([p_ipsc[int(c)] for c in row["ctrl_indices"]], dtype=float)
        vals = np.concatenate([[raw_case], raw_ctrl])
        ranks = rankdata(vals, method="average") / len(vals)
        sets.append((ranks[0], ranks[1:]))

    def neg_pcll(beta: float, subset=None) -> float:
        use = subset if subset is not None else range(len(sets))
        nll = 0.0
        info = 0.0
        for i in use:
            x_case = sets[i][0]
            x_ctrl = sets[i][1]
            vals = np.concatenate([[x_case], x_ctrl])
            shift = vals.max()
            exp_v = np.exp(beta * (vals - shift))
            denom = exp_v.sum()
            probs = exp_v / denom
            nll -= beta * x_case - np.log(denom) - beta * shift
            mu = np.dot(probs, vals)
            info += np.dot(probs, (vals - mu) ** 2)
        nll -= 0.5 * np.log(max(info, 1e-30))
        return float(nll)

    beta = float(minimize_scalar(neg_pcll, bounds=(-20, 20), method="bounded").x)
    rng = np.random.RandomState(seed)
    betas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.choice(len(sets), len(sets), replace=True)
        betas[b] = float(minimize_scalar(neg_pcll, bounds=(-20, 20), method="bounded", args=(idx,)).x)
    return beta, float(np.percentile(betas, 2.5)), float(np.percentile(betas, 97.5)), float(np.std(betas))


def smd(a: np.ndarray, b: np.ndarray) -> float:
    m_a, m_b = float(np.mean(a)), float(np.mean(b))
    v_a, v_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    denom = np.sqrt((v_a + v_b) / 2.0)
    return 0.0 if denom == 0 else (m_a - m_b) / denom


def love_plot_data(data: dict[str, object], match_df: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Standardised mean differences (gateway vs pool, gateway vs matched controls) of day and source lineage."""
    gw_mask = np.asarray(data["is_gateway"], dtype=bool)
    pool_mask = build_control_pool_mask(data)
    ctrl_flat = np.array([c for row in match_df["ctrl_indices"] for c in row], dtype=int)
    covariates: list[tuple[str, float, float]] = []
    covariates.append(
        (
            "Day",
            smd(np.asarray(data["day"])[gw_mask], np.asarray(data["day"])[pool_mask]),
            smd(np.asarray(data["day"])[gw_mask], np.asarray(data["day"])[ctrl_flat]),
        )
    )
    for src in ["MET", "Epithelial", "Trophoblast", "Neural", "Stromal"]:
        gw_f = (np.asarray(data["source"])[gw_mask] == src).astype(float)
        pool_f = (np.asarray(data["source"])[pool_mask] == src).astype(float)
        ctrl_f = (np.asarray(data["source"])[ctrl_flat] == src).astype(float)
        covariates.append((src, smd(gw_f, pool_f), smd(gw_f, ctrl_f)))
    return covariates


def run_condition(cond: str) -> tuple[pd.DataFrame, list[tuple[str, float, float]], pd.DataFrame, dict[str, object]]:
    """All six matching strategies (RATIOS x random/neighbourhood): one summary row each; also returns the
    balance table and the matched sets of the 1:5 random strategy, and the per-cell data."""
    data = load_data(cond)
    rows = []
    main_match = None
    love = None
    for ratio in RATIOS:
        for use_nb in (False, True):
            mdf = match_all(data, ratio, use_nb)
            pval, mdiff, meddiff = paired_wilcoxon(mdf)
            bmean, blo, bhi = bootstrap_ci(mdf)
            lor, lor_lo, lor_hi, se = conditional_logit(mdf, data)
            rows.append(
                {
                    "ratio": ratio,
                    "neighborhood": use_nb,
                    "label": f"1:{ratio} {'neigh' if use_nb else 'random'}",
                    "wilcoxon_p": pval,
                    "mean_diff": mdiff,
                    "med_diff": meddiff,
                    "boot_mean": bmean,
                    "boot_lo": blo,
                    "boot_hi": bhi,
                    "log_or": lor,
                    "log_or_ci_lo": lor_lo,
                    "log_or_ci_hi": lor_hi,
                    "log_or_se": se,
                    "n_gw": int(np.asarray(data["is_gateway"]).sum()),
                    "n_fb1": int((mdf["fallback"] == 1).sum()),
                    "n_fb2": int((mdf["fallback"] == 2).sum()),
                }
            )
            if ratio == 5 and not use_nb:
                main_match = mdf
                love = love_plot_data(data, mdf)
    return pd.DataFrame(rows), love, main_match, data
