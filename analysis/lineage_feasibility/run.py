"""Lineage-tracing feasibility (Supplementary Note 2): LARRY in vitro (GEO GSE140802, sample GSM4185642) and
CellTag (GEO GSE99915; clone calls from the processed object distributed by CellRank, figshare file 25503773).

Two separate code paths that are never joined:
  * geometry path  : SPRING neighbour label mix at the scored time point -> per-clone
                     early-cell proxy (mean s0, contact membership) -> f and tie fraction.
  * outcome path   : per-clone later-cell labels -> Y and outcome classes -> class counts.
No association between the two is computed.

Run with an isolated interpreter because it reads downloaded files:
  OMP_NUM_THREADS=6 python -I run.py counts  <data_dir>
  OMP_NUM_THREADS=6 python -I run.py celltag <h5ad_path>
<data_dir> holds the GEO supplementary files of GSM4185642 (GSM4185642_stateFate_inVitro_metadata.txt.gz and
_clone_matrix.mtx.gz are read; as run: <work_dir>/lineage_feasibility/data/GSE140802_inVitro). <h5ad_path> is
reprogramming_morris.h5ad (cellrank.datasets.reprogramming_morris, figshare file 25503773; as run:
<work_dir>/lineage_feasibility/data/figshare_25503773_reprogramming_morris/reprogramming_morris.h5ad).
Writes feasibility.json, feasibility_counts.csv (LARRY) and feasibility_celltag.json,
feasibility_counts_celltag.csv (CellTag) into <work_dir>/lineage_feasibility.
"""
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.optimize import brentq
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

OUT = P.out("lineage_feasibility")
PREFIX = "GSM4185642_stateFate_inVitro_"
SALT = "E6-split-v1"  # hash salt of the confirmation/discovery split; the value as run (changing it changes the split)
K = 30
M_VALUES = (1, 2, 3)
ALPHA = 0.05
RHO_PRIMARY = 0.25
RHO_REF = (0.2, 0.25, 0.3)
ORS = (2.0, 3.0, 4.0)
N_SIM = 2000
SEED = 20261111

DESIGNS = {
    "Und-Mo": dict(t_early=2.0, t_later=(4.0, 6.0), A="Undifferentiated", B="Monocyte", kind="fraction"),
    "Und-Neu": dict(t_early=2.0, t_later=(4.0, 6.0), A="Undifferentiated", B="Neutrophil", kind="fraction"),
    "Neu-Mo": dict(t_early=4.0, t_later=(6.0,), A="Neutrophil", B="Monocyte", kind="bipotency"),
}


def confirmation(clone_j, key=None):
    key = key if key is not None else f"GSE140802_inVitro:clone_{clone_j}"
    h = hashlib.sha256(f"{key}:{SALT}".encode()).hexdigest()
    return int(h[:16], 16) % 2 == 1


def load(data_dir):
    d = Path(data_dir)
    meta = pd.read_csv(d / f"{PREFIX}metadata.txt.gz", sep="\t")
    with gzip.open(d / f"{PREFIX}clone_matrix.mtx.gz", "rt") as f:
        from scipy.io import mmread
        C = sp.csr_matrix(mmread(f))
    assert C.shape[0] == meta.shape[0]
    return meta, C


def clone_table(meta, C):
    """Cell -> clone assignment (cells in >1 clone excluded) and per-clone experiment check."""
    per_cell = np.asarray(C.sum(1)).ravel()
    multi = per_cell > 1
    single = per_cell == 1
    Cs = C[single]
    rows_single = np.where(single)[0]
    clone_of = np.full(C.shape[0], -1, dtype=np.int64)
    coo = Cs.tocoo()
    clone_of[rows_single[coo.row]] = coo.col + 1  # 1-based clone_j
    meta = meta.copy()
    meta["clone_j"] = clone_of
    meta["experiment"] = meta["Library"].str.extract(r"^(LK|LSK|d)")[0]
    info = {"n_cells": int(C.shape[0]), "n_clone_columns": int(C.shape[1]),
            "n_cells_in_any_clone": int((per_cell > 0).sum()),
            "n_cells_in_multiple_clones_excluded": int(multi.sum()),
            "n_cells_assigned": int(single.sum())}
    cl = meta[meta.clone_j > 0]
    ex = cl.groupby("clone_j")["experiment"].nunique()
    info["clones_spanning_multiple_experiments"] = int((ex > 1).sum())
    info["n_clones_with_cells"] = int(cl.clone_j.nunique())
    return meta, info


def eligibility(meta, design, min_later, keys=None):
    """Eligible clones for a design: >=1 early cell and >= min_later later cells. Labels unused."""
    cl = meta[meta.clone_j > 0]
    tp = cl["Time point"].astype(float)
    n_early = cl[tp == design["t_early"]].groupby("clone_j").size()
    n_later = cl[tp.isin(design["t_later"])].groupby("clone_j").size()
    df = pd.concat([n_early.rename("n_early"), n_later.rename("n_later")], axis=1).fillna(0).astype(int)
    df = df[(df.n_early >= 1) & (df.n_later >= min_later)].copy()
    df["half"] = np.where([confirmation(j, None if keys is None else keys[j]) for j in df.index],
                          "confirmation", "discovery")
    return df


# ---------------------------------------------------------------- geometry path
def geometry_proxy(meta, design):
    """SPRING kNN label mix among all cells of the scored time point. No barcode/outcome use."""
    tp = meta["Time point"].astype(float)
    cells = meta[tp == design["t_early"]]
    xy = cells[["SPRING-x", "SPRING-y"]].to_numpy(float)
    nn = NearestNeighbors(n_neighbors=K + 1).fit(xy)
    _, idx = nn.kneighbors(xy)
    idx = idx[:, 1:]  # drop self (ties at distance 0 handled below)
    lab = cells["Cell type annotation"].to_numpy()
    lab_nb = lab[idx]
    cA = (lab_nb == design["A"]).sum(1)
    cB = (lab_nb == design["B"]).sum(1)
    g = pd.DataFrame({"clone_j": cells["clone_j"].to_numpy(), "s0": np.minimum(cA, cB) / K,
                      "minc": np.minimum(cA, cB)}, index=cells.index)
    n_dup = int(pd.DataFrame(xy).duplicated().sum())
    summary = {"n_cells_scored_timepoint": int(len(cells)), "duplicate_xy": n_dup}
    for m in M_VALUES:
        summary[f"contact_cells_m{m}"] = int((g.minc >= m).sum())
        comp = cells.loc[g.minc >= m, "Cell type annotation"].value_counts().to_dict()
        summary[f"contact_label_mix_m{m}"] = {k: int(v) for k, v in comp.items()}
    return g, summary


def clone_geometry(g, elig):
    """Per eligible clone: mean s0 over early cells and contact membership. Early cells only."""
    e = g[g.clone_j.isin(elig.index)]
    agg = e.groupby("clone_j").agg(mean_s0=("s0", "mean"), max_minc=("minc", "max"))
    agg = agg.reindex(elig.index)
    agg["half"] = elig["half"]
    out = {}
    for half in ("confirmation", "discovery"):
        a = agg[agg.half == half]
        out[half] = {"n": int(len(a)), "frac_mean_s0_zero": float((a.mean_s0 == 0).mean())}
        for m in M_VALUES:
            out[half][f"f_member_m{m}"] = float((a.max_minc >= m).mean())
            out[half][f"n_member_m{m}"] = int((a.max_minc >= m).sum())
    return out


# ---------------------------------------------------------------- outcome path
def outcomes(meta, elig, design):
    """Per eligible clone: Y = fraction of later cells in B, and outcome classes. No geometry use."""
    cl = meta[(meta.clone_j > 0) & meta.clone_j.isin(elig.index)]
    tp = cl["Time point"].astype(float)
    later = cl[tp.isin(design["t_later"])]
    lab = later["Cell type annotation"]
    n_L = later.groupby("clone_j").size()
    n_B = (lab == design["B"]).groupby(later["clone_j"]).sum()
    df = pd.DataFrame({"n_L": n_L, "n_B": n_B}).reindex(elig.index).fillna(0)
    df["Y"] = df.n_B / df.n_L
    if design["kind"] == "fraction":
        df["cls"] = np.select([df.Y == 0, df.Y < 0.5], ["B-absent", "B-minor"], "B-dominant")
        df["binary"] = df.cls == "B-dominant"
        classes = ["B-absent", "B-minor", "B-dominant"]
    else:
        n_A = (lab == design["A"]).groupby(later["clone_j"]).sum().reindex(elig.index).fillna(0)
        both = (n_A > 0) & (df.n_B > 0)
        one = (n_A > 0) ^ (df.n_B > 0)
        df["cls"] = np.select([both, one], ["bipotent", "unipotent"], "neither")
        df["binary"] = df.cls == "bipotent"
        classes = ["bipotent", "unipotent", "neither"]
    df["half"] = elig["half"]
    out = {}
    for half in ("confirmation", "discovery"):
        a = df[df.half == half]
        out[half] = {"n": int(len(a)),
                     "class_counts": {c: int((a.cls == c).sum()) for c in classes},
                     "binary_prevalence": float(a.binary.mean()) if len(a) else float("nan"),
                     "n_later_median": float(a.n_L.median()) if len(a) else float("nan")}
    return out, df["n_L"].to_numpy()


# ---------------------------------------------------------------- power
def spearman_power(n, rho, alpha=ALPHA):
    if n <= 4:
        return 0.0
    se = np.sqrt((1 + rho ** 2 / 2) / (n - 3))
    z = np.arctanh(rho) / se
    zc = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(z - zc) + stats.norm.cdf(-z - zc))


def n_required(rho, power=0.8):
    n = 5
    while spearman_power(n, rho) < power:
        n += 1
    return n


def spearman_power_sim(n, rho_target, frac_zero, n_later, rng, n_sim=N_SIM):
    """Power with ties: predictor zero for a fraction frac_zero; outcome = Binomial(n_L, p)/n_L.

    A Gaussian copula with latent correlation r gives the tie-structured pair; r is
    calibrated (on a 200,000-clone population) so that the population Spearman of the
    observed, tied variables equals rho_target. n_L values are resampled from the
    eligible clones' later-cell counts (no outcome labels involved); p = Phi(latent).
    If rho_target is not reachable under these ties, the maximum reachable value is
    reported instead of a power.
    """
    q0 = stats.norm.ppf(frac_zero) if frac_zero > 0 else -np.inf

    def draw(r, size):
        z1 = rng.standard_normal(size)
        z2 = r * z1 + np.sqrt(1 - r ** 2) * rng.standard_normal(size)
        x = np.where(z1 < q0, 0.0, z1 - (q0 if np.isfinite(q0) else 0.0))
        p = stats.norm.cdf(z2)
        nl = rng.choice(n_later, size=size, replace=True)
        y = rng.binomial(nl, p) / nl
        return x, y

    def pop_rho(r):
        x, y = draw(r, 200_000)
        return stats.spearmanr(x, y)[0]

    rho_max = pop_rho(0.999) if frac_zero < 1 else 0.0  # all-zero predictor: no correlation possible
    if not np.isfinite(rho_max) or rho_max < rho_target:
        return float("nan"), {"latent_r": None, "rho_max_reachable": float(rho_max)}
    r = brentq(lambda r: pop_rho(r) - rho_target, 0.0, 0.999, xtol=1e-3)
    hits = 0
    for _ in range(n_sim):
        x, y = draw(r, n)
        if stats.spearmanr(x, y)[1] < ALPHA:
            hits += 1
    return hits / n_sim, {"latent_r": float(r), "rho_max_reachable": float(rho_max)}


def or_power(n, f, p, OR, alpha=ALPHA):
    """Wald test on log OR, expected cell counts; exposure fraction f, outcome prevalence p."""
    if n == 0 or f <= 0 or f >= 1 or p <= 0 or p >= 1:
        return float("nan")

    def p1_of(p0):
        return OR * p0 / (1 - p0 + OR * p0)

    p0 = brentq(lambda q: f * p1_of(q) + (1 - f) * q - p, 1e-9, 1 - 1e-9)
    p1 = p1_of(p0)
    n1, n0 = n * f, n * (1 - f)
    se = np.sqrt(1 / (n1 * p1) + 1 / (n1 * (1 - p1)) + 1 / (n0 * p0) + 1 / (n0 * (1 - p0)))
    z = np.log(OR) / se
    zc = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(z - zc) + stats.norm.cdf(-z - zc))


def mde_or(n, f, p, power=0.8):
    if np.isnan(or_power(n, f, p, 2.0)):
        return float("nan")
    try:
        return float(brentq(lambda o: or_power(n, f, p, o) - power, 1.01, 200.0))
    except ValueError:
        return float("inf")


# ---------------------------------------------------------------- main
def counts(data_dir):
    T0 = time.time()
    meta, C = load(data_dir)
    meta, cinfo = clone_table(meta, C)
    res, rows = evaluate(meta, DESIGNS, keys=None)
    res["clone_matrix"] = cinfo
    res["seconds"] = round(time.time() - T0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feasibility.json").write_text(json.dumps(res, indent=1, default=str))
    pd.DataFrame(rows).to_csv(OUT / "feasibility_counts.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print(json.dumps(cinfo, indent=1))


CT_DESIGNS = {
    "CT-12": dict(t_early=12.0, t_later=(15.0, 21.0, 28.0), A="Fibroblast", B="iEP", kind="fraction"),
    "CT-9": dict(t_early=9.0, t_later=(12.0, 15.0, 21.0, 28.0), A="Fibroblast", B="iEP", kind="fraction"),
}


def celltag(h5ad_path):
    """CellTag (Biddy 2018) via the CellRank-distributed object (Supplementary Note 2)."""
    import h5py
    import anndata as ad
    T0 = time.time()
    with h5py.File(h5ad_path, "r") as h:
        obs = ad.io.read_elem(h["obs"])
        xy = h["obsm"]["X_tsne"][...]
    has_xy = ~np.isnan(xy).any(1)
    obs = obs.loc[has_xy].copy()
    xy = xy[has_xy]
    day = obs["reprogramming_day"].astype(str).replace("nan", np.nan).astype(float)
    lab = obs["cell_type"].astype(object).where(obs["cell_type"].notna(), "NA").astype(str)
    tc = obs["timecourse"].astype(str)
    cid = obs["CellTagD3_48k"]
    key = np.where(cid.notna(), "tc" + tc + ":clone_" + cid.fillna(-1).astype(int).astype(str), None)
    uniq = sorted(set(k for k in key if k is not None))
    kmap = {k: i + 1 for i, k in enumerate(uniq)}
    clone_j = np.array([kmap[k] if k is not None else -1 for k in key], dtype=np.int64)
    meta = pd.DataFrame({"Time point": day.to_numpy(), "Cell type annotation": lab.to_numpy(),
                         "SPRING-x": xy[:, 0], "SPRING-y": xy[:, 1], "clone_j": clone_j},
                        index=obs.index)
    res_all, rows_all = {}, []
    info = {"n_cells_with_tsne": int(len(meta)), "n_cells_in_D3_clone": int((clone_j > 0).sum()),
            "n_D3_clones": len(uniq),
            "clone_ids_in_both_timecourses": int(pd.Series([k.split(":")[1] for k in uniq]).duplicated().sum())}
    keys = {v: f"GSE99915_CellTagD3_48k:{k}" for k, v in kmap.items()}
    for name, des in CT_DESIGNS.items():
        m = meta.copy()
        # later cells count only if annotated (outcome measurable); early cells need coordinates only
        later_unlab = m["Time point"].isin(des["t_later"]) & (m["Cell type annotation"] == "NA")
        m.loc[later_unlab, "clone_j"] = -1
        res, rows = evaluate(m, {name: des}, keys=keys)
        res_all[name] = res["designs"][name]
        rows_all += rows
    out = {"info": info, "designs": res_all, "seconds": round(time.time() - T0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feasibility_celltag.json").write_text(json.dumps(out, indent=1, default=str))
    pd.DataFrame(rows_all).to_csv(OUT / "feasibility_counts_celltag.csv", index=False)
    print(pd.DataFrame(rows_all).to_string())
    print(json.dumps(info, indent=1))
    for n, d in res_all.items():
        print(n, d["geometry_scored_timepoint"])


def evaluate(meta, designs, keys=None):
    rng = np.random.default_rng(SEED)
    res = {"designs": {}}
    rows = []
    for name, des in designs.items():
        g, gsum = geometry_proxy(meta, des)
        dres = {"design": des, "geometry_scored_timepoint": gsum, "by_min_later": {}}
        for min_later in (2, 3):
            elig = eligibility(meta, des, min_later, keys)
            geo = clone_geometry(g, elig)              # geometry path
            out, n_later = outcomes(meta, elig, des)   # outcome path (never joined with geo)
            conf_n = geo["confirmation"]["n"]
            f_plan = min(geo["confirmation"][f"f_member_m{m}"] for m in M_VALUES)
            p = out["confirmation"]["binary_prevalence"]
            power = {f"rho={r}": spearman_power(conf_n, r) for r in RHO_REF}
            entry = {"n_eligible_total": int(len(elig)), "geometry": geo, "outcome": out,
                     "power_spearman_analytic": power,
                     "n_required_80pct": {f"rho={r}": n_required(r) for r in RHO_REF},
                     "binary": {"f_plan_min_over_m": f_plan, "p_binary_outcome": p,
                                "power_at_OR": {str(o): or_power(conf_n, f_plan, p, o) for o in ORS},
                                "mde_OR_80pct": mde_or(conf_n, f_plan, p),
                                "by_m": {m: {"f": geo["confirmation"][f"f_member_m{m}"],
                                             "mde_OR_80pct": mde_or(conf_n, geo["confirmation"][f"f_member_m{m}"], p),
                                             "power_at_OR": {str(o): or_power(conf_n, geo["confirmation"][f"f_member_m{m}"], p, o) for o in ORS}}
                                         for m in M_VALUES}}}
            if min_later == 2 and name in ("Und-Mo", "Neu-Mo", "CT-12", "CT-9"):
                sim_pow, sim_info = spearman_power_sim(conf_n, RHO_PRIMARY,
                                                    geo["confirmation"]["frac_mean_s0_zero"],
                                                    n_later, rng)
                entry["power_spearman_sim_with_ties"] = {"rho": RHO_PRIMARY, "power": sim_pow,
                                                         **sim_info, "n_sim": N_SIM,
                                                         "frac_zero": geo["confirmation"]["frac_mean_s0_zero"]}
            cc = out["confirmation"]["class_counts"]
            crit = {"ge100_eligible_conf": conf_n >= 100,
                    "ge20_per_class_conf": min(cc.values()) >= 20,
                    "power_ge80_at_rho0.25": power["rho=0.25"] >= 0.8}
            entry["criteria"] = crit
            entry["feasible"] = all(crit.values())
            dres["by_min_later"][min_later] = entry
            rows.append({"design": name, "min_later": min_later, "n_eligible": len(elig),
                         "n_conf": conf_n, "n_disc": geo["discovery"]["n"],
                         **{f"conf_{k}": v for k, v in cc.items()},
                         "p_binary_conf": round(p, 3),
                         **{f"f_m{m}": round(geo["confirmation"][f"f_member_m{m}"], 3) for m in M_VALUES},
                         "frac_s0_zero": round(geo["confirmation"]["frac_mean_s0_zero"], 3),
                         "power_rho0.25": round(power["rho=0.25"], 3),
                         "power_rho0.3": round(power["rho=0.3"], 3),
                         "mde_OR": round(entry["binary"]["mde_OR_80pct"], 2),
                         **{f"power_OR{int(o)}": round(entry["binary"]["power_at_OR"][str(o)], 3) for o in ORS},
                         "feasible": entry["feasible"]})
        res["designs"][name] = dres
    return res, rows


if __name__ == "__main__":
    {"counts": counts, "celltag": celltag}[sys.argv[1]](sys.argv[2])
