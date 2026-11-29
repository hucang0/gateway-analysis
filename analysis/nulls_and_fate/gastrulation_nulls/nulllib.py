"""Gastrulation specificity nulls: null construction and the split-design score-path statistic.

T for any candidate (real, pseudo-boundary, remote set, null labelling) is computed by the same
two-stage function ``split_T``: discovery score test on the discovery groups (phi/gamma fixed from
a glmGamPoi fit in discovery) -> frozen F (bell/valley calls, q < 0.05, |lfc| >= 0.5) ->
confirmation score test of F on the confirmation groups (phi/gamma fixed from a confirmation fit)
-> one-sided IUT in the frozen direction, BH over |F|, T = #(q < 0.1).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "heldout/gastrulation"))
import gastlib as G  # noqa: E402
from _lib.core import de  # noqa: E402

GROUPS = ("gateway", "A_flank", "B_flank")


@dataclass
class Half:
    name: str
    rows: np.ndarray
    X: sparse.csr_matrix
    cov: pd.DataFrame
    covars: pd.DataFrame
    Z_R: np.ndarray
    labels: np.ndarray
    L: np.ndarray = field(init=False)

    def __post_init__(self):
        self.L = self.cov["L"].to_numpy()


def load_halves():
    m = G.meta()
    out = {}
    for half in ("discovery", "confirmation"):
        rows = G.half_rows(m, half)
        cov = G.load_covariates(half)
        assert np.array_equal(cov["row"].to_numpy(), rows)
        X = G.read_counts(rows)
        Z = np.load(G.models_run() / "Z_R" / ("Z_train.npy" if half == "discovery" else "Z_conf.npy"))
        out[half] = Half(half, rows, X, cov, G.covars_frame(cov), Z, cov["label"].to_numpy())
        G.log(f"loaded {half}: {X.shape}")
    return out


@dataclass
class FitParams:
    genes: np.ndarray
    cols: np.ndarray  # column indices into the full gene space
    phi: np.ndarray
    gamma: pd.DataFrame


def fit_params(fit: pd.DataFrame, vn: np.ndarray) -> FitParams:
    gn, phi, gamma = de.fixed_parameters_from_fit(fit)
    colmap = pd.Series(np.arange(len(vn)), index=vn)
    return FitParams(gn, colmap.loc[gn].to_numpy(), phi, gamma)


def groups_from_sets(n: int, contact: np.ndarray, fa: np.ndarray, fb: np.ndarray) -> tuple:
    cells = np.concatenate([contact, fa, fb]).astype(np.int64)
    grp = np.array(["gateway"] * len(contact) + ["A_flank"] * len(fa) + ["B_flank"] * len(fb))
    return cells, grp


def score_stage(H: Half, Xu: sparse.csr_matrix, fp: FitParams, cells: np.ndarray, grp: np.ndarray, sel: np.ndarray | None = None):
    """Score test on rows ``cells`` of half H. ``Xu`` = H.X[:, fp.cols] (precomputed) or None."""
    if sel is None:
        Y = H.X[cells][:, fp.cols]  # rows first, then the fit's gene universe (``Xu`` kept for API compatibility)
        gn, phi, gamma = fp.genes, fp.phi, fp.gamma
    else:
        Y = H.X[cells][:, fp.cols[sel]]
        gn, phi, gamma = fp.genes[sel], fp.phi[sel], fp.gamma.iloc[sel].reset_index(drop=True)
    return de.score_test(Y, gn, grp, phi, G.job_offset(H.X, cells, grp), gamma=gamma,
                         covars=H.covars.iloc[cells].reset_index(drop=True))


def frozen_from(sc: pd.DataFrame) -> pd.DataFrame:
    rows = [(g, "bell") for g in sc.loc[sc["bell"], "gene"]] + [(g, "valley") for g in sc.loc[sc["valley"], "gene"]]
    return pd.DataFrame(rows, columns=["gene", "direction"])


def split_T(D: Half, C: Half, XuD: sparse.csr_matrix, fpD: FitParams, fpC: FitParams,
            disc_sets: tuple, conf_sets: tuple) -> dict:
    """disc_sets / conf_sets = (contact, flank_a, flank_b) local indices in each half."""
    cd, gd = groups_from_sets(len(D.rows), *disc_sets)
    if min(len(s) for s in disc_sets) == 0:
        return {"K": 0, "K_bell": 0, "K_valley": 0, "T": 0, "T_bell": 0, "note": "empty discovery group"}
    sd = score_stage(D, XuD, fpD, cd, gd)
    F = frozen_from(sd)
    res = {"K": len(F), "K_bell": int((F.direction == "bell").sum()), "K_valley": int((F.direction == "valley").sum()), "T": 0, "T_bell": 0, "note": ""}
    if len(F) == 0:
        return res
    if min(len(s) for s in conf_sets) == 0:
        res["note"] = "empty confirmation group"
        return res
    cc, gc = groups_from_sets(len(C.rows), *conf_sets)
    sel = np.flatnonzero(np.isin(fpC.genes, F["gene"]))
    if sel.size == 0:
        return res
    sc = score_stage(C, None, fpC, cc, gc, sel=sel)
    conf = G.confirm_frozen(sc, F)
    res["T"] = int(conf["confirmed"].sum())
    res["T_bell"] = int(conf.loc[conf.direction == "bell", "confirmed"].sum())
    res["frozen"] = F
    res["confirmed_genes"] = conf.loc[conf.confirmed, "gene"].tolist()
    return res


# ------------------------------------------------------------------ pseudo-boundaries (null a)
def population_indices(H: Half, pop: str) -> np.ndarray:
    return np.flatnonzero(H.labels == pop)


def draw_pseudo(D: Half, C: Half, pops: list, n_d: int, n_c: int, med_d: float, med_c: float, n_draws: int,
                seed: int, tol: float = 0.2, max_tries_factor: int = 100, max_flank: int = 5000):
    """Hyperplane pseudo-boundaries in the shared space Z_R selecting cells in both halves."""
    rng = np.random.default_rng(seed)
    pidx = {p: (population_indices(D, p), population_indices(C, p)) for p in pops}
    eligible = [p for p in pops if len(pidx[p][0]) >= 2 * n_d and len(pidx[p][1]) >= 2 * n_c]
    out, tries = [], 0
    rej = {p: 0 for p in eligible}
    acc = {p: 0 for p in eligible}
    if not eligible:
        return out, {"eligible": [], "n_tries": 0, "accepted": 0}
    while len(out) < n_draws and tries < max_tries_factor * n_draws:
        tries += 1
        p = eligible[rng.integers(len(eligible))]
        pd_, pc_ = pidx[p]
        Zd, Zc = D.Z_R[pd_], C.Z_R[pc_]
        mu = np.vstack([Zd, Zc]).mean(axis=0)
        u = rng.normal(size=Zd.shape[1])
        u /= np.linalg.norm(u)
        prd, prc = (Zd - mu) @ u, (Zc - mu) @ u
        q = rng.uniform(0.3, 0.7)
        thr = float(np.quantile(np.concatenate([prd, prc]), q))
        od = np.argsort(np.abs(prd - thr), kind="stable")[:n_d]
        oc = np.argsort(np.abs(prc - thr), kind="stable")[:n_c]
        md, mc = float(np.median(D.L[pd_[od]])), float(np.median(C.L[pc_[oc]]))
        if abs(md / med_d - 1) > tol or abs(mc / med_c - 1) > tol:
            rej[p] += 1
            continue
        sets = []
        for prj, o, pop_idx in ((prd, od, pd_), (prc, oc, pc_)):
            rest = np.ones(len(prj), dtype=bool)
            rest[o] = False
            fa = np.flatnonzero(rest & (prj < thr))
            fb = np.flatnonzero(rest & (prj >= thr))
            if fa.size > max_flank:
                fa = np.sort(rng.choice(fa, max_flank, replace=False))
            if fb.size > max_flank:
                fb = np.sort(rng.choice(fb, max_flank, replace=False))
            sets.append((np.sort(pop_idx[o]), pop_idx[fa], pop_idx[fb]))
        acc[p] += 1
        out.append({"draw": len(out), "population": p, "u": u, "q": q, "thr": thr, "disc": sets[0], "conf": sets[1],
                    "med_lib_d": md, "med_lib_c": mc, "try": tries})
    info = {"eligible": eligible, "n_tries": tries, "accepted": len(out), "accepted_by_pop": acc, "depth_rejected_by_pop": rej}
    return out, info


def save_null_sets(path: Path, draws: list, D: Half, C: Half, extra: dict | None = None):
    """Ragged storage: concatenated local indices + offsets, per half and group; lib-size quantiles."""
    payload = {}
    for half, H in (("disc", D), ("conf", C)):
        for gi, g in enumerate(("contact", "flank_a", "flank_b")):
            arrs = [d[half][gi] for d in draws]
            payload[f"{half}_{g}_idx"] = np.concatenate(arrs) if arrs else np.zeros(0, np.int64)
            payload[f"{half}_{g}_off"] = np.cumsum([0] + [len(a) for a in arrs])
        payload[f"{half}_rows"] = H.rows
        payload[f"{half}_contact_lib_q"] = np.array([np.quantile(H.L[d[half][0]], [0.1, 0.25, 0.5, 0.75, 0.9]) for d in draws]) if draws else np.zeros((0, 5))
    for key in ("population", "q", "thr", "med_lib_d", "med_lib_c"):
        if draws and key in draws[0]:
            payload[key] = np.array([d[key] for d in draws])
    if draws and "u" in draws[0]:
        payload["u"] = np.stack([d["u"] for d in draws])
    if extra:
        payload.update(extra)
    np.savez_compressed(path, **payload)


def load_null_sets(path: Path) -> list:
    z = np.load(path, allow_pickle=False)
    n = len(z["disc_contact_off"]) - 1
    out = []
    for j in range(n):
        d = {}
        for half in ("disc", "conf"):
            d[half] = tuple(z[f"{half}_{g}_idx"][z[f"{half}_{g}_off"][j]:z[f"{half}_{g}_off"][j + 1]] for g in ("contact", "flank_a", "flank_b"))
        out.append(d)
    return out


# ------------------------------------------------------------------ remote sets (null c)
def s0_half(idx: np.ndarray, labels: np.ndarray, a: str, b: str) -> np.ndarray:
    ca = (labels == a)[idx].sum(axis=1)
    cb = (labels == b)[idx].sum(axis=1)
    return np.minimum(ca, cb) / idx.shape[1]


def remote_sets(D: Half, C: Half, s0d: np.ndarray, s0c: np.ndarray, a: str, b: str, n_d: int, n_c: int, n_sets: int, seed: int):
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    pd_ = np.flatnonzero(np.isin(D.labels, [a, b]) & (s0d == 0))
    pc_ = np.flatnonzero(np.isin(C.labels, [a, b]) & (s0c == 0))
    if len(pd_) < n_d or len(pc_) < n_c:
        return [], {"pool_d": len(pd_), "pool_c": len(pc_)}
    nnd = NearestNeighbors(n_neighbors=n_d).fit(D.Z_R[pd_])
    nnc = NearestNeighbors(n_neighbors=n_c).fit(C.Z_R[pc_])
    centres = rng.permutation(pd_)[:n_sets]
    out = []
    for j, c in enumerate(centres):
        _, i1 = nnd.kneighbors(D.Z_R[c][None, :])
        _, i2 = nnc.kneighbors(D.Z_R[c][None, :])
        ball_d, ball_c = np.sort(pd_[i1[0]]), np.sort(pc_[i2[0]])
        sets = []
        for H, ball in ((D, ball_d), (C, ball_c)):
            g = G.make_groups(len(H.rows), ball, ball, H.labels, a, b)
            sets.append((ball, np.flatnonzero(g == "A_flank"), np.flatnonzero(g == "B_flank")))
        out.append({"draw": j, "centre_local_disc": int(c), "disc": sets[0], "conf": sets[1],
                    "frac_A_d": float((D.labels[ball_d] == a).mean()), "frac_A_c": float((C.labels[ball_c] == a).mean()),
                    "med_lib_d": float(np.median(D.L[ball_d])), "med_lib_c": float(np.median(C.L[ball_c]))})
    return out, {"pool_d": len(pd_), "pool_c": len(pc_)}


# ------------------------------------------------------------------ B0h on given sets (full data = both halves)
def b0h_given(D: Half, C: Half, vn: np.ndarray, disc_sets: tuple, conf_sets: tuple, seed: int = 42, max_flank: int = 5000) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import b0h

    rng = np.random.default_rng(seed)
    parts, sizes = [], []
    for gi in range(3):
        Xd = D.X[disc_sets[gi]]
        Xc = C.X[conf_sets[gi]]
        M = sparse.vstack([Xd, Xc]).tocsr()
        if gi > 0 and M.shape[0] > max_flank:
            keep = np.sort(rng.choice(M.shape[0], max_flank, replace=False))
            M = M[keep]
        parts.append(M)
        sizes.append(M.shape[0])
    X = sparse.vstack(parts).tocsr()
    o = np.cumsum([0] + sizes)
    r = b0h.gene_test(X, vn, np.arange(o[0], o[1]), np.arange(o[1], o[2]), np.arange(o[2], o[3]))
    r.pop("table", None)
    return r
