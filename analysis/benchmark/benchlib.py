"""Helpers of the benchmark against reference methods (Methods, "Benchmark against reference methods";
Fig. 2b; Extended Data Fig. 4): datasets, representations, arms (B0h, B0p, B1-B3, T1, G1), metrics.

B1-B3 use the two-stage workflow of ``_lib.core`` (interface test, then the held-out program test); B0h and
B0p use the original procedure (``_lib.original_procedure``); T1 is CellRank, G1 Slingshot + tradeSeq.
Inputs: config/gate1_locked.yaml, config/split_choice.yaml, config/offset_choice.yaml. Outputs under
<work>/benchmark/ (sims/reps, sims/results, sims/genes, sims/sets, wot) and the scratch folder.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths  # noqa: E402  (not "as P": P is used as a local variable below)

STEP = paths.out("benchmark")
SCRATCH = paths.scratch("benchmark")
for _d in ("sims/reps", "sims/results", "sims/genes", "sims/sets", "logs", "wot"):  # output layout
    (STEP / _d).mkdir(parents=True, exist_ok=True)
(SCRATCH / "tmp").mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import sparse  # noqa: E402

RSCRIPT = paths.RSCRIPT
G1_R = Path(__file__).with_name("g1_tradeseq.R")
GATE1_YAML = paths.CONFIG / "gate1_locked.yaml"
SPLIT_YAML = paths.CONFIG / "split_choice.yaml"

# ------------------------------------------------------------------ design (Methods, "Benchmark against reference methods")
CONFIGS = [("P1", 10), ("P1", 30), ("P1", 100), ("S2", 0)]
N_REP = 20
N_CELLS, N_GENES, AMPLITUDE = 5000, 2000, 1.0
HIST_PERCENTILE = 99.0  # operating point of the original procedure for ~5,000-cell atlases (pancreas E15.5/E14.5)
HIST_K = 30
T1_FIXED_N = 50  # 1% of 5,000 cells
BMI_SIM = dict(n_latent=10, n_hidden=128, n_layers=2, lambda_bmi=1000.0, softmax_temp=0.25, softmax_alpha=1.0,
               max_epochs=400, batch_size=512, lr=1e-3, patience=45, n_neighbors=32, det_lo=0.01, det_hi=0.75,
               null_percentile=25.0, n_permutations=50)
SCVI_SIM = dict(n_latent=10, max_epochs=200, batch_size=512, early_stopping=False)  # as in the interface-test calibration
NULL_MAX, NULL_STOP_EXCEED, NULL_BATCH = 99, 5, 20  # reduced null budget (compute): m = 1 per replicate, decision at alpha 0.05
TRADESEQ_NKNOTS = 6


def seed_of(ci: int, r: int) -> int:
    return 101 + N_REP * ci + r


def cfg_name(ci: int) -> str:
    s, n = CONFIGS[ci]
    return f"P1_nT{n}" if s == "P1" else "S2"


def ds_id(ci: int, r: int) -> str:
    return f"{cfg_name(ci)}_r{r:02d}"


def load_split_choice(wait: bool = True, poll_s: int = 600):
    while not SPLIT_YAML.exists():
        if not wait:
            return None
        print(f"[benchmark] waiting for {SPLIT_YAML}", flush=True)
        time.sleep(poll_s)
    s = yaml.safe_load(open(SPLIT_YAML))["split"]
    return float(s["epsilon_train"]), int(s["tau_umi"])


OFFSET_YAML = paths.CONFIG / "offset_choice.yaml"


def load_offset_choice(wait: bool = True, poll_s: int = 600):
    """Offset for the held-out program test, read from config/offset_choice.yaml (waits for the file if
    ``wait``); the same offset is applied to every arm that uses this test."""
    while not OFFSET_YAML.exists():
        if not wait:
            return None
        print(f"[benchmark] waiting for {OFFSET_YAML}", flush=True)
        time.sleep(poll_s)
    return yaml.safe_load(open(OFFSET_YAML))


def offset_method(spec) -> str:
    """Offset method name for de.run_glmgampoi_jobs / de.job_offsets, from offset_choice.yaml."""
    from _lib.core import de

    cand = None
    if isinstance(spec, dict):
        for key in ("offset", "method", "chosen", "choice", "offset_method"):
            v = spec.get(key)
            if isinstance(v, str):
                cand = v
                break
            if isinstance(v, dict):
                for k2 in ("method", "offset", "name"):
                    if isinstance(v.get(k2), str):
                        cand = v[k2]
                        break
            if cand:
                break
    if cand not in de.OFFSET_METHODS:
        raise ValueError(f"cannot read an offset method from offset_choice.yaml: {spec}")
    return cand


def gate1_params():
    from _lib.core import score

    return score.Gate1Params.from_yaml(str(GATE1_YAML))


# ------------------------------------------------------------------ data
def make_dataset(ci: int, r: int):
    from _lib.core import simulate as sim

    scen, nT = CONFIGS[ci]
    seed = seed_of(ci, r)
    d = sim.simulate(scen, n_cells=N_CELLS, n_genes=N_GENES, n_T=(nT if scen == "P1" else 30), amplitude=AMPLITUDE, seed=seed)
    return d, seed


def split_dataset(d, seed: int, eps: float):
    from _lib.core import split

    theta = split.estimate_theta(d.counts)
    Xtr, Xte = split.nb_countsplit(d.counts, eps=eps, theta=theta, seed=seed + 10000)
    return sparse.csr_matrix(Xtr), sparse.csr_matrix(Xte), theta


def split_path(ci, r):
    return SCRATCH / "cache" / f"{ds_id(ci, r)}_split.npz"


def save_split(ci, r, Xtr, Xte):
    p = split_path(ci, r)
    p.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(str(p).replace("_split.npz", "_tr.npz"), Xtr)
    sparse.save_npz(str(p).replace("_split.npz", "_te.npz"), Xte)


def load_split(ci, r):
    p = str(split_path(ci, r))
    return sparse.load_npz(p.replace("_split.npz", "_tr.npz")).tocsr(), sparse.load_npz(p.replace("_split.npz", "_te.npz")).tocsr()


# ------------------------------------------------------------------ representations (GPU stage)
def train_bmi_scvi(X, tau_umi: int, seed: int):
    """BMI-scVI exactly as in the split-choice run (config/split_choice.yaml; ``_lib.bmi_model`` BmiSCVI with
    the simulation settings ``BMI_SIM``); ``tau_umi`` sets the binarisation (count >= tau_umi is ON)."""
    import anndata as ad
    import scvi
    import torch

    from _lib.bmi_model.bmi_sparse import compute_sparse_bmi_knn
    from _lib.bmi_model.model import BmiSCVI

    p = BMI_SIM
    scvi.settings.seed = seed
    scvi.settings.verbosity = 0
    scvi.settings.dl_num_workers = 0
    idx, wt, rep = compute_sparse_bmi_knn(sparse.csr_matrix(X, dtype=np.float32), n_neighbors=p["n_neighbors"], tau_absolute=float(tau_umi - 1),
                                          det_lo=p["det_lo"], det_hi=p["det_hi"], null_percentile=p["null_percentile"],
                                          n_permutations=p["n_permutations"], verbose=False)
    A = ad.AnnData(X=sparse.csr_matrix(X, dtype=np.float32))
    A.layers["counts"] = A.X.copy()
    BmiSCVI.setup_anndata(A, layer="counts")
    m = BmiSCVI(A, neighbors_idx=idx, neighbors_weight=wt, n_latent=p["n_latent"], lambda_bmi=p["lambda_bmi"], softmax_temp=p["softmax_temp"],
                softmax_alpha=p["softmax_alpha"], n_hidden=p["n_hidden"], n_layers=p["n_layers"])
    t0 = time.time()
    m.train(max_epochs=p["max_epochs"], accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1, batch_size=p["batch_size"],
            plan_kwargs={"lr": p["lr"]}, early_stopping=True, early_stopping_patience=p["patience"], check_val_every_n_epoch=5,
            enable_progress_bar=False, enable_model_summary=False)
    m.module.eval()
    Z = m.get_latent_representation().astype(np.float32)
    info = {"tau_umi": tau_umi, "epochs": int(len(m.history["elbo_train"])), "fit_s": round(time.time() - t0, 1),
            "active_neighbors": rep.get("mean_neighbors_with_signal"), "binary_density": rep.get("binary_density")}
    del m
    torch.cuda.empty_cache()
    return Z, info


def train_scvi(X, seed: int):
    """scVI representation with the settings of the interface-test calibration. Returns (Z, info)."""
    from _lib.core import embed

    e = embed.ScviEmbedding(n_latent=SCVI_SIM["n_latent"], max_epochs=SCVI_SIM["max_epochs"], batch_size=SCVI_SIM["batch_size"], seed=seed,
                            early_stopping=SCVI_SIM["early_stopping"]).fit(X)
    Z = e.Z_
    info = {"epochs": e.epochs_}
    del e
    return Z, info


def pca_rep(X, seed: int = 0):
    from _lib.core import embed

    return embed.PCAEmbedding(n_comps=10, seed=seed).fit(X).Z_


def reps_path(ci, r):
    return STEP / "sims/reps" / f"{ds_id(ci, r)}.npz"


# ------------------------------------------------------------------ interface test (B1-B3)
def run_gate1(labels, Z, seed, n_jobs):
    from _lib.core import score

    P = gate1_params()
    return score.gate1(labels, "A", "B", P, Z=Z, seed=seed, n_jobs=n_jobs)


def s0_s(labels, Z, n_jobs):
    """Raw score s0 and PPR ranking s of the interface test (k = 30), without the test decision."""
    from _lib.core import score

    idx, dist = score.knn_graph(Z, k=30, n_jobs=n_jobs)
    ca, cb = score.neighbor_label_counts(idx, labels, "A", "B")
    s0 = score.s0_score(ca, cb, 30)
    return s0, score.ppr_rank(s0, idx, dist)


# ------------------------------------------------------------------ B0h / B0p: original procedure
def historical(counts, labels, Z, n_jobs):
    """Top-percentile gateway procedure (functions of _lib/original_procedure.py):
    min(pull_A, pull_B) at k = 30 -> PPR (alpha 0.5, 3 steps, inverse-distance weights) ->
    cells above the 99th percentile -> same-data two-sided Mann-Whitney vs A/B references (BH per
    comparison) -> bell: log1p-mean difference > 0.25 and q < 0.05 against both flanks."""
    import anndata as ad

    from _lib import original_procedure as gw

    cfg = gw.GatewayRunConfig(dataset_name="sim", embedding_path=Path("."), result_root=Path("."), fate_a="A", fate_b="B",
                              knn_k_fate_pulls=HIST_K, diffusion_k=HIST_K, percentile=HIST_PERCENTILE, n_jobs=n_jobs)
    pull = gw.compute_knn_fate_pulls(Z, labels, ["A", "B"], cfg.knn_k_fate_pulls, n_jobs)
    P = gw.build_diffusion_matrix(Z, cfg.diffusion_k, n_jobs)
    is_gw, s_hist, thr = gw.compute_gateway_cells(pull, P, cfg)
    ref_a, ref_b = gw.get_reference_masks(labels, is_gw, cfg)
    A = ad.AnnData(X=sparse.csr_matrix(counts, dtype=np.float32))
    A.layers["counts"] = A.X
    A.var_names = [f"g{j:04d}" for j in range(counts.shape[1])]
    gmask, gnames = gw.filter_genes(A, is_gw | ref_a | ref_b, cfg.min_pct_expressed, cfg.min_variance)
    de_df = gw.run_de(A, gmask, gnames, is_gw, ref_a, ref_b)
    bell, valley = gw.classify_bell_valley(de_df, cfg.lfc_threshold, cfg.fdr_alpha)
    # ranking statistics: one-sided p from the two-sided MW p and the sign of the log1p-mean difference; IUT
    from _lib.core.de import one_sided

    pb = np.maximum(one_sided(de_df["pval_vs_A"], -de_df["lfc_vs_A"], True), one_sided(de_df["pval_vs_B"], -de_df["lfc_vs_B"], True))
    pv = np.maximum(one_sided(de_df["pval_vs_A"], -de_df["lfc_vs_A"], False), one_sided(de_df["pval_vs_B"], -de_df["lfc_vs_B"], False))
    tab = pd.DataFrame({"gene": de_df["gene"].astype(str), "p_bell": pb, "p_valley": pv,
                        "eff_bell": np.minimum(de_df["lfc_vs_A"], de_df["lfc_vs_B"]),
                        "eff_valley": np.minimum(-de_df["lfc_vs_A"], -de_df["lfc_vs_B"]),
                        "bell": de_df["gene"].isin(bell["gene"]).to_numpy(), "valley": de_df["gene"].isin(valley["gene"]).to_numpy()})
    return {"is_gateway": is_gw, "score": s_hist, "threshold": thr, "genes": tab, "n_gateway": int(is_gw.sum())}


# ------------------------------------------------------------------ T1: CellRank restricted to A and B
def _entropy2(pa, pb):
    tot = pa + pb
    p = np.where(tot > 0, pb / np.maximum(tot, 1e-300), 0.5)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p)), p


def geometric_terminal_cells(Z, labels, n=30):
    """Fallback terminal cells: the n cells of each label farthest from the other label's centroid."""
    out = {}
    for a, b in (("A", "B"), ("B", "A")):
        ia = np.flatnonzero(labels == a)
        cb = Z[labels == b].mean(axis=0)
        dd = np.linalg.norm(Z[ia] - cb, axis=1)
        out[a] = ia[np.argsort(-dd)[:n]]
    return out


def cellrank_T1(Z, labels, kernel: str, seed: int = 0, n_jobs: int = 1):
    """CellRank 2 GPCCA fate probabilities restricted to terminal states A and B; two-state entropy.

    kernel 'conn': ConnectivityKernel on a k = 30 scanpy kNN graph of Z.
    kernel 'pt':   PseudotimeKernel (soft scheme, CellRank defaults) on DPT pseudotime rooted at the
                   A cell farthest from the B centroid, on the same graph.
    Terminal states: GPCCA macrostates (n_states = 2, cluster_key = label, 30 cells each) when they map
    to distinct labels A and B; otherwise the geometric fallback (30 cells per label).
    """
    import anndata as ad
    import cellrank as cr
    import scanpy as sc

    labels = np.asarray(labels).astype(str)
    a = ad.AnnData(X=np.zeros((Z.shape[0], 1), dtype=np.float32), obsm={"X_rep": np.asarray(Z, dtype=np.float32)})
    a.obs_names = [f"c{i}" for i in range(Z.shape[0])]
    a.obs["label"] = pd.Categorical(labels)
    sc.pp.neighbors(a, n_neighbors=30, use_rep="X_rep", random_state=seed)
    info = {"kernel": kernel}
    if kernel == "conn":
        k = cr.kernels.ConnectivityKernel(a).compute_transition_matrix()
    elif kernel == "pt":
        sc.tl.diffmap(a, random_state=seed)
        term = geometric_terminal_cells(np.asarray(Z), labels, n=1)
        a.uns["iroot"] = int(term["A"][0])
        sc.tl.dpt(a)
        k = cr.kernels.PseudotimeKernel(a, time_key="dpt_pseudotime").compute_transition_matrix(threshold_scheme="soft", frac_to_keep=0.3,
                                                                                               show_progress_bar=False)
    else:
        raise ValueError(kernel)
    g = cr.estimators.GPCCA(k)
    used = "macrostates"
    try:
        g.compute_schur(n_components=10)
        g.compute_macrostates(n_states=2, cluster_key="label")
        names = list(g.macrostates.cat.categories)
        nA = [n for n in names if str(n).split("_")[0] == "A"]
        nB = [n for n in names if str(n).split("_")[0] == "B"]
        if len(nA) != 1 or len(nB) != 1:
            raise RuntimeError(f"macrostates {names} do not map to distinct A and B")
        g.set_terminal_states(states=[nA[0], nB[0]], n_cells=30)
        g.compute_fate_probabilities(show_progress_bar=False, use_petsc=False, solver=os.environ.get("BENCH_T1_SOLVER", "gmres"))
        fp = g.fate_probabilities
        P = pd.DataFrame(np.asarray(fp.X), columns=list(fp.names))
        pa, pb = P[nA[0]].to_numpy(), P[nB[0]].to_numpy()
    except Exception as e:  # noqa: BLE001
        used = f"geometric_fallback ({type(e).__name__}: {str(e)[:120]})"
        g = cr.estimators.GPCCA(k)
        term = geometric_terminal_cells(np.asarray(Z), labels, n=30)
        g.set_terminal_states({"A": list(a.obs_names[term["A"]]), "B": list(a.obs_names[term["B"]])})
        g.compute_fate_probabilities(show_progress_bar=False, use_petsc=False, solver=os.environ.get("BENCH_T1_SOLVER", "gmres"))
        fp = g.fate_probabilities
        P = pd.DataFrame(np.asarray(fp.X), columns=list(fp.names))
        pa, pb = P["A"].to_numpy(), P["B"].to_numpy()
    H, pB = _entropy2(pa, pb)
    info["terminal_rule"] = used
    info["solver"] = os.environ.get("BENCH_T1_SOLVER", "gmres")
    return H, pB, info


def top_cells(score, n):
    """Indices of the n highest scores (stable; ties broken by index)."""
    order = np.lexsort((np.arange(score.size), -np.asarray(score)))
    return np.sort(order[:n])


# ------------------------------------------------------------------ G1: Slingshot + tradeSeq
def detection_filter(counts, cells=None, min_frac=0.01, min_cells=3):
    X = sparse.csr_matrix(counts)
    if cells is not None:
        X = X[cells]
    det = np.asarray((X > 0).sum(axis=0)).ravel()
    return det >= max(min_cells, int(np.ceil(min_frac * X.shape[0])))


def run_g1(counts, rd, labels, gene_names, n_workers=3, nknots=TRADESEQ_NKNOTS, keep_dir=None):
    """Slingshot (start A, end B) on rd + tradeSeq fitGAM on counts; interior-peak contrasts.

    Returns (gene table in the convention of the program test, cell table, points dict, meta dict)."""
    from scipy import io as spio
    from scipy.stats import norm

    from _lib.core import de

    td = Path(tempfile.mkdtemp(prefix="bench_g1_", dir=str(SCRATCH / "tmp")))
    try:
        X = sparse.csr_matrix(counts)
        spio.mmwrite(str(td / "counts.mtx"), X.T.tocoo().astype(np.int64))
        (td / "genes.txt").write_text("\n".join(map(str, gene_names)) + "\n")
        np.savetxt(td / "rd.csv", np.asarray(rd, dtype=np.float64), delimiter=",", fmt="%.8g")
        (td / "labels.txt").write_text("\n".join(map(str, labels)) + "\n")
        keep = detection_filter(X)
        (td / "tested.txt").write_text("\n".join(str(i + 1) for i in np.flatnonzero(keep)) + "\n")
        env = dict(os.environ)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[v] = "1"
        cp = subprocess.run([RSCRIPT, str(G1_R), str(td), str(td / "out"), str(n_workers), str(nknots)], capture_output=True, text=True, env=env,
                            timeout=6 * 3600)
        if cp.returncode != 0:
            raise RuntimeError(f"g1_tradeseq.R failed:\n{cp.stderr[-3000:]}")
        g = pd.read_csv(td / "out/genes.csv")
        cells = pd.read_csv(td / "out/cells.csv")
        pts = pd.read_csv(td / "out/points.csv").iloc[0].to_dict()
        meta = dict(l.split(" ", 1) for l in (td / "out/meta.txt").read_text().splitlines())
        if keep_dir is not None:
            Path(keep_dir).mkdir(parents=True, exist_ok=True)
            for f in ("genes.csv", "cells.csv", "points.csv", "meta.txt"):
                (Path(keep_dir) / f).write_bytes((td / "out" / f).read_bytes())
    finally:
        import shutil

        shutil.rmtree(td, ignore_errors=True)
    # program-test convention: lfc_X = log2(flank / interface) = -est / ln 2 ; Wald z = est / se
    raw = pd.DataFrame({"gene": g["gene"].astype(str)})
    for s in ("A", "B"):
        est, se = g[f"est_{s}"].to_numpy(), g[f"se_{s}"].to_numpy()
        ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
        z = np.where(ok, est / np.where(ok, se, 1.0), np.nan)
        raw[f"lfc_{s}"] = np.where(ok, -est / np.log(2), np.nan)
        raw[f"p_{s}"] = np.where(ok, 2 * norm.sf(np.abs(z)), np.nan)
    called = de.call_genes(raw, de.DEConfig(covariates=()))
    tab = pd.DataFrame({"gene": called["gene"], "p_bell": called["p_bell"].fillna(1.0), "p_valley": called["p_valley"].fillna(1.0),
                        "eff_bell": np.minimum(-called["lfc_A"], -called["lfc_B"]).fillna(-np.inf),
                        "eff_valley": np.minimum(called["lfc_A"], called["lfc_B"]).fillna(-np.inf),
                        "bell": called["bell"].fillna(False).astype(bool), "valley": called["valley"].fillna(False).astype(bool)})
    return tab, cells, pts, meta


# ------------------------------------------------------------------ held-out program test (B1-B3, T1 sets)
def v2_tables_from_called(called):
    return pd.DataFrame({"gene": called["gene"].astype(str), "p_bell": called["p_bell"].fillna(1.0), "p_valley": called["p_valley"].fillna(1.0),
                         "eff_bell": np.minimum(-called["lfc_A"], -called["lfc_B"]).fillna(-np.inf),
                         "eff_valley": np.minimum(called["lfc_A"], called["lfc_B"]).fillna(-np.inf),
                         "bell": called["bell"].fillna(False).astype(bool), "valley": called["valley"].fillna(False).astype(bool)})


def v2_gene_tests(Xte, gene_names, labels, sets: dict, offset="logL", n_workers=2):
    """glmGamPoi gene test (Methods, "Program test: bell and valley genes") on test-fold counts for each named interface cell set.
    sets: name -> cell indices. Returns name -> (called table, groups)."""
    from _lib.core import de

    cfg = de.DEConfig(covariates=())
    cov = de.covariates_frame(Xte)
    jobs, names, groups = [], [], {}
    for nm, cells in sets.items():
        grp = de.make_groups(Xte.shape[0], np.asarray(cells, dtype=np.int64), labels, "A", "B")
        sel = np.flatnonzero(np.isin(grp, de.GROUPS))
        jobs.append({"cells": sel, "group": grp[sel]})
        names.append(nm)
        groups[nm] = grp
    if not jobs:
        return {}
    res = de.run_glmgampoi_jobs(Xte, gene_names, cov, jobs, cfg, mode="de", n_workers=n_workers, offset=offset, tmp_root=str(SCRATCH / "tmp"))
    out = {}
    for nm, r in zip(names, res):
        c = de.call_genes(r, cfg)
        c.attrs.update(r.attrs)
        out[nm] = (c, groups[nm])
    return out


def _full_offset(Xte, grp, offset):
    """Offset over all rows (score_test indexes it by cell): the job offset of `offset` method on the
    job's cells (gateway + flanks), NaN elsewhere."""
    from _lib.core import de

    sel = np.flatnonzero(np.isin(grp, de.GROUPS))
    full = np.full(Xte.shape[0], np.nan)
    full[sel] = de.job_offsets(Xte, [sel], [grp[sel]], offset, tmp_root=str(SCRATCH / "tmp"))[0]
    return full


def boundary_test(Xte, gene_names, labels, Z, gateway, seed, offset="logL", n_workers=1):
    """Boundary-level test (Methods, "Boundary-level test and specificity nulls"; score-statistic fallback as in the null analyses).

    T_obs and T_null from de.score_test with overdispersion fixed from the observed glmGamPoi fit.
    Nulls: hyperplane pseudo-boundaries in Z within the A-labelled and the B-labelled cells outside the
    observed set (alternating), size = |gateway|, test-fold median library size matched +-20%.
    n_null = NULL_MAX (99, reduced budget); sequential stop once NULL_STOP_EXCEED (5) null T >= T_obs (p > 0.05 is then certain, so the decision at
    alpha = 0.05 equals that of the full budget). T_obs = 0 gives p = 1 without nulls."""
    from _lib.core import de, nulls

    cfg = de.DEConfig(covariates=())
    cov = de.covariates_frame(Xte)
    lib = np.exp(cov["log_L"].to_numpy())  # depth matching of the nulls uses the total UMI count
    gw = np.asarray(gateway, dtype=np.int64)
    grp = de.make_groups(Xte.shape[0], gw, labels, "A", "B")
    sel = np.flatnonzero(np.isin(grp, de.GROUPS))
    fit = de.run_glmgampoi_jobs(Xte, gene_names, cov, [{"cells": sel, "group": grp[sel]}], cfg, mode="fit", n_workers=1, offset=offset,
                                tmp_root=str(SCRATCH / "tmp"))[0]
    gn, phi, _gamma = de.fixed_parameters_from_fit(fit)
    pos = {g: j for j, g in enumerate(map(str, gene_names))}
    cols = np.array([pos[g] for g in gn])
    Xs = sparse.csr_matrix(Xte)[:, cols]
    T_obs = int(de.score_test(Xs, gn, grp, phi, offset=_full_offset(Xte, grp, offset), cfg=cfg).attrs["T"])
    info = {"T_obs_score": T_obs, "n_null": 0, "n_exceed": 0, "p_boundary": 1.0, "stopped_early": False, "accept": None,
            "offset_fit": fit.attrs.get("offset"), "offset_score": offset}
    assert fit.attrs.get("offset") == offset
    if T_obs == 0:
        return info
    in_c = np.zeros(Xte.shape[0], bool)
    in_c[gw] = True
    pops = [np.flatnonzero((labels == "A") & ~in_c), np.flatnonzero((labels == "B") & ~in_c)]
    target = float(np.median(lib[gw]))
    n_done, n_ex, acc = 0, 0, []
    b = 0
    while n_done < NULL_MAX and n_ex < NULL_STOP_EXCEED:
        want = min(NULL_BATCH, NULL_MAX - n_done)
        draws = []
        for half in range(2):
            nh = want // 2 + (want % 2 if half == 0 else 0)
            pb_, inf = nulls.hyperplane_pseudo_boundaries(Z, pops[(b + half) % 2], gw.size, nh, lib_size=lib, target_median_lib=target, tol=0.2,
                                                         seed=seed * 1000 + 2 * b + half)
            draws += pb_
            acc.append(inf["acceptance"])
        if not draws:
            break
        for pbd in draws:
            g = np.full(Xte.shape[0], "", dtype=object)
            g[pbd.flank_a] = "A_flank"
            g[pbd.flank_b] = "B_flank"
            g[pbd.contact] = "gateway"
            Tn = int(de.score_test(Xs, gn, g, phi, offset=_full_offset(Xte, g, offset), cfg=cfg).attrs["T"])
            n_done += 1
            n_ex += int(Tn >= T_obs)
            if n_ex >= NULL_STOP_EXCEED:
                break
        b += 1
    info.update(n_null=n_done, n_exceed=n_ex, p_boundary=(1 + n_ex) / (1 + n_done) if n_done else float("nan"),
                stopped_early=bool(n_ex >= NULL_STOP_EXCEED and n_done < NULL_MAX), accept=float(np.mean(acc)) if acc else None)
    return info


# ------------------------------------------------------------------ metrics
def auprc(score, truth):
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(np.asarray(truth).astype(int), np.asarray(score, dtype=np.float64)))


def recall_at_efdr(tab: pd.DataFrame, positives: set, direction: str = "bell", level: float = 0.05, n_pos: int = 50) -> dict:
    """Rank tested genes by the one-sided IUT p (ties: larger effect, then gene name); return the recall of
    `positives` at the largest list length k whose false discovery proportion is <= level."""
    if tab is None or len(tab) == 0:
        return {"recall": 0.0, "k": 0}
    p = tab[f"p_{direction}"].to_numpy(dtype=np.float64)
    eff = tab[f"eff_{direction}"].to_numpy(dtype=np.float64)
    names = tab["gene"].astype(str).to_numpy()
    order = np.lexsort((names, -np.nan_to_num(eff, nan=-np.inf, neginf=-1e300), np.nan_to_num(p, nan=1.0)))
    tp = np.cumsum(np.isin(names[order], list(positives)))
    k = np.arange(1, order.size + 1)
    fdp = (k - tp) / k
    ok = np.flatnonzero(fdp <= level)
    if ok.size == 0:
        return {"recall": 0.0, "k": 0}
    kk = int(ok.max())
    return {"recall": float(tp[kk] / n_pos), "k": kk + 1}


def nominal_calls(tab: pd.DataFrame, positives: set, direction: str = "bell", n_pos: int = 50) -> dict:
    if tab is None or len(tab) == 0:
        return {"n_calls": 0, "tp": 0, "recall": 0.0, "fdp": 0.0}
    called = tab.loc[tab[direction].astype(bool), "gene"].astype(str)
    tp = int(called.isin(list(positives)).sum())
    n = int(called.size)
    return {"n_calls": n, "tp": tp, "recall": tp / n_pos, "fdp": (n - tp) / n if n else 0.0}


def set_metrics(cells, truth):
    cells = np.asarray(cells, dtype=np.int64)
    t = np.asarray(truth).astype(bool)
    n = cells.size
    tp = int(t[cells].sum()) if n else 0
    return {"size": n, "tp": tp, "precision": tp / n if n else float("nan"), "recall": tp / max(int(t.sum()), 1)}


def jdump(obj, path):
    """Write ``obj`` as JSON, converting NumPy scalars and arrays (anything else unknown becomes a string)."""
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    Path(path).write_text(json.dumps(obj, indent=1, default=conv))
