"""Held-out embryo-pool design of the mouse gastrulation atlas: overview, run order and shared helpers (Methods,
"Count splitting and held-out designs"; Figs. 6 and 7, result table R2). Also used by
nulls_and_fate/gastrulation_nulls (specificity nulls) and representations/scvi_vs_bmiscvi/gastr_confirm.py.

The embryo pools are split into a discovery unit and a replication unit (in code and file names "discovery" and
"confirmation"). The discovery unit selects gateway cells on its own representation Z_D and tests them, giving the
discovery genes (bell and valley calls; file frozen_genes.csv). The replication unit selects its cells on a
representation Z_R trained on discovery cells with the discovery genes removed from the HVGs and from the BMI graph
(gene-excluded replication set), and tests the discovery genes on its own counts; a gene replicates at BH q < 0.1
over the K discovery genes of its boundary.

Run order (outputs in work_dir/heldout/gastrulation; about 3 h with one GPU):
  1. ``python make_split.py``           embryo-pool split (labels and metadata only)
  2. ``python prep.py covariates``      log L, S and G2M of each unit, scored on its own cells
  3. ``python prep.py train_D``         Z_D: HVGs, BMI graph and BMI-scVI on the discovery cells
  4. ``python discovery.py``            interface test on Z_D, program test, discovery genes
  5. ``python prep.py train_R``         Z_R without the discovery genes; replication cells projected
  6. ``python confirmation.py``         interface test on the projected replication cells, replication, coherence
Steps 4-6 write into a run folder named after the program-test offset (``out/run_offset_tmm_groups`` in the paper;
``GW_OFFSET`` overrides config/offset_choice.yaml). Threads: ``thread_caps.set_threads``.

This module: paths, boundaries and null populations, per-unit metadata and counts, covariates, BMI-scVI training with
the settings of the original gastrulation model (``HIST_TRAIN``), interface test, groups and glmGamPoi wrappers; it
imports the analysis library ``_lib.core`` unchanged.
"""
from __future__ import annotations

import hashlib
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

STEP14 = P.out("heldout/gastrulation")
STEP13 = P.out("nulls/gastrulation")
OUT14 = STEP14 / "out"
OUT13 = STEP13 / "out"
MODELS = STEP14 / "models"
EMB = P.original("original/bmi_paper/exp/gastrulation/results/gastrulation/trained/embeddings.h5ad")
HIST_MODEL = P.original("original/bmi_paper/exp/gastrulation/results/gastrulation/models/bmi_scvi/model.pt")  # not used by the shipped scripts
LOCK = P.CONFIG / "gate1_locked.yaml"
TIROSH = P.CONFIG / "genelist_tirosh_mouse.csv"
LABEL_KEY = "celltype_gateway"

# (key, A, B, fate k of the original top-percentile procedure; not used by the held-out design)
BOUNDARIES = [
    ("APS_DE", "Anterior Primitive Streak", "Def. endoderm", 50),
    ("PAR_SOM", "Paraxial mesoderm", "Somitic mesoderm", 50),
    ("FMH_NC", "Forebrain-Midbrain-Hindbrain", "Neural crest", 50),
    ("HAE_MIX", "Haematoendothelial progenitors", "Mixed mesoderm", 30),
]
FOCAL = ["APS_DE", "PAR_SOM", "FMH_NC"]
# stable populations and non-adjacent pairs of the specificity nulls (nulls_and_fate/gastrulation_nulls)
POPULATIONS = ["Epiblast", "Mesenchyme", "Surface ectoderm", "Pharyngeal mesoderm", "Erythroid1", "Erythroid3", "ExE mesoderm"]
NONADJ = [
    ("NA1_APS_SPC", "Anterior Primitive Streak", "Spinal cord", 50),
    ("NA2_SOM_GUT", "Somitic mesoderm", "Gut", 50),
    ("NA3_NC_ALL", "Neural crest", "Allantois", 50),
]
# training recipe of the original gastrulation BMI-scVI model (BMI graph on all genes with ON = count >= 2)
HIST_TRAIN = dict(n_latent=10, n_hidden=256, n_layers=4, epochs=400, batch_size=4096, lr=1e-3, early_stopping=True,
                  patience=30, seed=42, lambda_bmi=1000.0, softmax_temp=0.25, softmax_alpha=1.0, batch_key="sample",
                  n_neighbors=32, det_lo=0.01, det_hi=0.75, tau_absolute=1.0, null_percentile=25.0, n_permutations=50,
                  n_hvg=4000, hvg_flavor="seurat_v3", hvg_span=0.3, hvg_batch_key="sample")


OFFSET_CHOICE = P.CONFIG / "offset_choice.yaml"


def offset_method() -> str:
    """Program-test offset. GW_OFFSET overrides; otherwise config/offset_choice.yaml (tmm_groups in the paper).

    'logL' (ln total UMI) is not used in the paper; runs made with it are written to their own run folder
    (``run_offset_logL_superseded``).
    """
    m = os.environ.get("GW_OFFSET")
    if m:
        return m
    if OFFSET_CHOICE.exists():
        import yaml

        d = yaml.safe_load(OFFSET_CHOICE.read_text())
        for k in ("offset", "method", "choice", "chosen"):
            if isinstance(d, dict) and k in d:
                v = d[k]
                return v if isinstance(v, str) else json.dumps(v, sort_keys=True)
        raise RuntimeError(f"cannot read the offset from {OFFSET_CHOICE}: {d}")
    raise RuntimeError("no offset chosen yet: set GW_OFFSET=logL for a superseded run")


def run_tag() -> str:
    """Run-folder name derived from the offset method."""
    m = offset_method()
    return "offset_logL_superseded" if m == "logL" else "offset_" + "".join(c if c.isalnum() else "_" for c in m)[:60]


def run14() -> Path:
    p = OUT14 / f"run_{run_tag()}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def run13() -> Path:
    p = OUT13 / f"run_{run_tag()}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_run() -> Path:
    p = MODELS / f"run_{run_tag()}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def job_offset(X_half, cells: np.ndarray, groups: np.ndarray | None, method: str | None = None) -> np.ndarray:
    """Natural-log offset for ``cells`` (rows of ``X_half``, ALL genes) with their ``groups``.

    Delegates to ``_lib.core.de.job_offsets`` so that every method is computed on the job's own cells
    and groups over all genes (never on a gene subset such as the pre-filtered or discovery genes).
    'logL' = ln total UMI over all genes (identical to covars['log_L']).
    """
    from _lib.core import de

    method = method or offset_method()
    cells = np.asarray(cells, dtype=np.int64)
    if method == "logL":
        L = np.asarray(sparse.csr_matrix(X_half)[cells].sum(axis=1)).ravel().astype(np.float64)
        return np.log(np.maximum(L, 1.0))
    grp = None if groups is None else np.asarray(groups).astype(str)
    return np.asarray(de.job_offsets(X_half, [cells], [grp], method)[0], dtype=np.float64)


def nogroup_offset_method() -> str:
    """Offset for no-group fits (phi/gamma for the score path under phi_source=population): group-based
    methods (tmm_groups, excl_flank_markers) are undefined without groups, so ln total UMI is used for every
    such fit (real sets and null populations alike)."""
    m = offset_method()
    return "logL" if m in ("tmm_groups", "excl_flank_markers") else m


def coherence_offset() -> str:
    """Offset for the gateway-only residual model of the coherence test (group-based methods are
    undefined there; _lib.core.coherence). Taken from offset_choice.yaml ('coherence_offset') if given.
    Not called by the shipped scripts: confirmation.py uses scran deconvolution (logL if that fails)."""
    m = offset_method()
    if m in ("logL", "poscounts", "deconvolution"):
        return m
    if OFFSET_CHOICE.exists():
        import yaml

        d = yaml.safe_load(OFFSET_CHOICE.read_text())
        for k in ("coherence_offset", "coherence", "residual_offset"):
            if isinstance(d, dict) and isinstance(d.get(k), str):
                return d[k]
    return "poscounts"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- metadata
def meta() -> pd.DataFrame:
    """Per-cell metadata (labels, stage, sample, pool, half = discovery or confirmation) in file order."""
    from _lib.core import data

    sp = pd.read_csv(OUT14 / "split_cells.csv.gz", dtype={"sample": str})
    names = data.read_obs_names(str(EMB))
    assert np.array_equal(sp["cell"].to_numpy().astype(str), names), "split table order differs from the h5ad"
    sp["label"] = data.read_obs_column(str(EMB), LABEL_KEY).astype(str)
    return sp


def var_names() -> np.ndarray:
    from _lib.core import data

    return data.read_var_names(str(EMB))


def half_rows(m: pd.DataFrame, half: str) -> np.ndarray:
    return np.flatnonzero(m["half"].to_numpy() == half)


def read_counts(rows: np.ndarray) -> sparse.csr_matrix:
    """UMI counts (layers/counts, rounded) of the given rows, cells x all genes."""
    from _lib.core import graphs

    X = graphs.read_counts_rows(str(EMB), np.asarray(rows), layer="counts", dtype=np.float32, round_counts=True)
    return X.tocsr()


def x_bmi_joint() -> np.ndarray:
    from _lib.core import data

    return data.read_obsm(str(EMB), "X_bmi_joint").astype(np.float32)


# --------------------------------------------------------------------------- covariates
def tirosh_lists(vn: np.ndarray):
    """S and G2M genes of config/genelist_tirosh_mouse.csv present in ``vn`` (current MGI symbol, else the WOT symbol)."""
    t = pd.read_csv(TIROSH)
    v = set(vn)
    out = {}
    for ph in ("S", "G2M"):
        genes = []
        for a, b in zip(t.loc[t.phase == ph, "mouse_mgi_current"], t.loc[t.phase == ph, "wot_symbol"]):
            if a in v:
                genes.append(a)
            elif isinstance(b, str) and b in v:
                genes.append(b)
        out[ph] = genes
    return out


def cell_cycle_scores(X: sparse.csr_matrix, vn: np.ndarray, lists: dict) -> pd.DataFrame:
    """scanpy S and G2M scores and phase on log1p(CP10k) of ``X``."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(X=X.astype(np.float32).copy(), var=pd.DataFrame(index=pd.Index(vn).astype(str)))
    a.var_names_make_unique()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.tl.score_genes_cell_cycle(a, s_genes=lists["S"], g2m_genes=lists["G2M"], random_state=0)
    return pd.DataFrame({"S": a.obs["S_score"].to_numpy(), "G2M": a.obs["G2M_score"].to_numpy(), "phase": a.obs["phase"].astype(str).to_numpy()})


def load_covariates(half: str) -> pd.DataFrame:
    return pd.read_parquet(OUT14 / f"covariates_{half}.parquet")


# --------------------------------------------------------------------------- Interface test
def gate1_params():
    from _lib.core import score

    return score.Gate1Params.from_yaml(str(LOCK))


def run_gate1(Z: np.ndarray, labels: np.ndarray, a: str, b: str, idx=None, dist=None, seed: int = 0):
    """Locked interface test of A|B on Z. Returns (result, idx, dist)."""
    from _lib.core import score

    P = gate1_params()
    if idx is None:
        idx, dist = score.knn_graph(Z, k=P.k, n_jobs=6)
    return score.gate1(labels, a, b, P, Z=Z, idx=idx, dist=dist, seed=seed), idx, dist


def make_groups(n: int, gateway: np.ndarray, contact: np.ndarray, labels: np.ndarray, a: str, b: str,
                max_flank: int = 5000, seed: int = 42) -> np.ndarray:
    """gateway = interface-test gateway cells (any label); flanks = A / B cells outside the contact set C,
    at most ``max_flank`` each (seeded subsample). Unlike ``_lib.core.de.make_groups``, which excludes only the
    gateway cells from the flanks, contact cells outside the kept components are also excluded here."""
    lab = np.asarray(labels).astype(str)
    g = np.full(n, "", dtype=object)
    in_c = np.zeros(n, dtype=bool)
    in_c[np.asarray(contact, dtype=np.int64)] = True
    in_c[np.asarray(gateway, dtype=np.int64)] = True
    rng = np.random.default_rng(seed)
    for lv, name in ((a, "A_flank"), (b, "B_flank")):
        idx = np.flatnonzero((lab == lv) & ~in_c)
        if idx.size > max_flank:
            idx = np.sort(rng.choice(idx, size=max_flank, replace=False))
        g[idx] = name
    g[np.asarray(gateway, dtype=np.int64)] = "gateway"
    return g.astype(str)


# --------------------------------------------------------------------------- glmGamPoi wrappers
def prefilter_genes(X: sparse.csr_matrix, cells: np.ndarray, min_frac=0.01, min_cells=3) -> np.ndarray:
    """Column indices detected in >= max(min_cells, ceil(min_frac n)) of ``cells`` (the R filter, applied early)."""
    det = np.asarray((X[cells] > 0).sum(axis=0)).ravel()
    return np.flatnonzero(det >= max(min_cells, int(np.ceil(min_frac * len(cells)))))


def glm_jobs(X: sparse.csr_matrix, vn: np.ndarray, covars: pd.DataFrame, cells: np.ndarray, groups: np.ndarray,
             modes=("de",), with_covariates=True, n_workers=1):
    """Run glmGamPoi in the requested modes on one cell set (cells index rows of X/covars)."""
    from _lib.core import de

    cols = prefilter_genes(X, cells)
    off = job_offset(X, cells, groups)  # all genes, this job's cells and groups
    Xs = X[:, cols]
    cfg = de.DEConfig() if with_covariates else de.DEConfig(covariates=())
    out = {}
    for mode in modes:
        res = de.run_glmgampoi_jobs(Xs, vn[cols], covars, [{"cells": cells, "group": groups, "offset": off}], cfg, mode=mode,
                                    n_workers=n_workers, offset=offset_method())[0]
        res.attrs["offset_method"] = offset_method()
        out[mode] = res
    return out


def fit0(X: sparse.csr_matrix, vn: np.ndarray, covars: pd.DataFrame, cells: np.ndarray, offset: np.ndarray) -> pd.DataFrame:
    """glmGamPoi fit WITHOUT a group term (y ~ 1 + S + G2M + batch, given offset) on ``cells``
    (local R helper fit0_glmgampoi.R; same file exchange as _lib.core.de). Returns Beta + overdispersion."""
    import subprocess
    import tempfile
    import shutil
    from _lib.core import de

    cols = prefilter_genes(X, cells)
    td = Path(tempfile.mkdtemp(prefix="gw_fit0_"))
    try:
        de._write_inputs(td, X[:, cols], vn[cols], covars, [{"cells": cells}], de.DEConfig(), offsets=[np.asarray(offset, dtype=np.float64)])
        cp = subprocess.run([de.RSCRIPT, str(Path(__file__).with_name("fit0_glmgampoi.R")), str(td), str(td / "out")],
                            capture_output=True, text=True, env=de._r_env(1))
        if cp.returncode != 0:
            raise RuntimeError(cp.stderr[-3000:])
        res = pd.read_csv(td / "out" / "fit_0.csv")
        meta = (td / "out" / "meta_0.txt").read_text().splitlines()
        res.attrs.update({"covariates_used": meta[0], "fit_seconds": float(meta[1]), "n_cells": int(meta[2]), "n_genes_tested": int(meta[3])})
        return res
    finally:
        shutil.rmtree(td, ignore_errors=True)


def covars_frame(cov: pd.DataFrame) -> pd.DataFrame:
    """Program-test covariates of one unit: log_L, S, G2M and the sample as batch."""
    return pd.DataFrame({"log_L": cov["log_L"].to_numpy(), "S": cov["S"].to_numpy(), "G2M": cov["G2M"].to_numpy(),
                         "batch": cov["sample"].astype(str).to_numpy()})


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson 95% interval of the proportion k / n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def confirm_frozen(test_table: pd.DataFrame, frozen: pd.DataFrame, fdr: float = 0.1) -> pd.DataFrame:
    """Replication test of the discovery genes: one-sided IUT p in the discovery direction for every discovery gene
    (untested -> 1), BH over the K discovery genes; ``confirmed`` = replicates (q < ``fdr``).

    ``test_table``: output of de.call_genes / de.score_test (gene, p_bell, p_valley, lfc_A, lfc_B).
    ``frozen``: DataFrame of the discovery genes with gene, direction ('bell'/'valley').
    """
    from _lib.core import de

    t = test_table.set_index("gene")
    rows = []
    for g, d in zip(frozen["gene"], frozen["direction"]):
        if g in t.index:
            r = t.loc[g]
            p = float(r["p_bell"] if d == "bell" else r["p_valley"])
            rows.append((g, d, p, float(r["lfc_A"]), float(r["lfc_B"]), True))
        else:
            rows.append((g, d, 1.0, np.nan, np.nan, False))
    out = pd.DataFrame(rows, columns=["gene", "direction", "p_conf", "lfc_A_conf", "lfc_B_conf", "tested_conf"])
    out["q_conf"] = de.bh(out["p_conf"].to_numpy()) if len(out) else []
    out["confirmed"] = out["q_conf"] < fdr
    return out


# --------------------------------------------------------------------------- BMI-scVI training
def select_hvgs(X: sparse.csr_matrix, vn: np.ndarray, batch: np.ndarray, exclude: set | None = None, n_top=4000):
    """seurat_v3 HVGs (batch = sample) among the genes not in ``exclude``. Returns column indices into ``vn``."""
    import anndata as ad
    import scanpy as sc

    keep_cols = np.arange(X.shape[1]) if not exclude else np.flatnonzero(~np.isin(vn, list(exclude)))
    a = ad.AnnData(X=X[:, keep_cols].astype(np.float32), obs=pd.DataFrame({"sample": np.asarray(batch).astype(str)}),
                   var=pd.DataFrame(index=pd.Index(vn[keep_cols]).astype(str)))
    a.layers["counts"] = a.X
    sc.pp.highly_variable_genes(a, n_top_genes=n_top, flavor="seurat_v3", layer="counts", span=0.3, batch_key="sample")
    hv = a.var["highly_variable"].to_numpy()
    return keep_cols[hv]


def train_bmiscvi(X_full: sparse.csr_matrix, vn: np.ndarray, batch: np.ndarray, hvg_cols: np.ndarray,
                  bmi_exclude_cols: np.ndarray | None, out_dir: Path, gpu_gb: float = 16.0):
    """BMI-scVI with the recipe of the original gastrulation model on the given cells; requires a CUDA GPU.
    The BMI graph uses all genes except ``bmi_exclude_cols``; the VAE uses ``hvg_cols``. Writes the graph, model,
    latent, HVG list and training record to ``out_dir``. Returns (Z, info)."""
    import anndata as ad
    import scvi
    import torch
    import random

    from _lib.bmi_model.model import BmiSCVI
    from _lib.core import graphs

    H = HIST_TRAIN
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"n_cells": int(X_full.shape[0]), "n_hvg": int(len(hvg_cols))}
    t0 = time.time()
    Xg = X_full
    if bmi_exclude_cols is not None and len(bmi_exclude_cols):
        keep = np.ones(X_full.shape[1], dtype=bool)
        keep[bmi_exclude_cols] = False
        Xg = X_full[:, np.flatnonzero(keep)]
        info["bmi_genes_excluded"] = int((~keep).sum())
    idx, w, rep, gm = graphs.bmi_graph(Xg.tocsr(), tau_absolute=H["tau_absolute"], n_neighbors=H["n_neighbors"], det_lo=H["det_lo"],
                                       det_hi=H["det_hi"], null_percentile=H["null_percentile"], n_permutations=H["n_permutations"],
                                       max_gpu_gb=gpu_gb)
    info["bmi_report"] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in rep.items() if not isinstance(v, np.ndarray)}
    info["bmi_graph_s"] = time.time() - t0
    np.savez_compressed(out_dir / "bmi_graph.npz", idx=idx, w=w)
    log(f"BMI graph {info['bmi_report']} in {info['bmi_graph_s']:.0f}s")
    seed = H["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scvi.settings.seed = seed
    scvi.settings.dl_num_workers = 0
    Xh = X_full[:, hvg_cols].astype(np.float32)
    A = ad.AnnData(X=Xh, obs=pd.DataFrame({"sample": pd.Categorical(np.asarray(batch).astype(str))}),
                   var=pd.DataFrame(index=pd.Index(vn[hvg_cols]).astype(str)))
    A.layers["counts"] = A.X
    BmiSCVI.setup_anndata(A, layer="counts", batch_key=H["batch_key"])
    model = BmiSCVI(A, neighbors_idx=idx, neighbors_weight=w, n_latent=H["n_latent"], lambda_bmi=H["lambda_bmi"],
                    softmax_temp=H["softmax_temp"], softmax_alpha=H["softmax_alpha"], n_hidden=H["n_hidden"], n_layers=H["n_layers"])
    t1 = time.time()
    model.train(max_epochs=H["epochs"], accelerator="gpu", devices=1, batch_size=H["batch_size"], plan_kwargs={"lr": H["lr"]},
                early_stopping=H["early_stopping"], early_stopping_patience=H["patience"], check_val_every_n_epoch=5,
                enable_progress_bar=False, enable_model_summary=False)
    info["fit_s"] = time.time() - t1
    info["epochs"] = int(len(model.history["elbo_train"]))
    model.module.eval()
    Z = model.get_latent_representation().astype(np.float32)
    model.save(str(out_dir / "bmi_scvi"), overwrite=True)
    np.save(out_dir / "Z_train.npy", Z)
    pd.Series(vn[hvg_cols]).to_csv(out_dir / "hvg_genes.csv", index=False, header=["gene"])
    hist = {k: v.iloc[:, 0].astype(float).tolist() for k, v in model.history.items() if hasattr(v, "iloc")}
    (out_dir / "history.json").write_text(json.dumps(hist))
    info["torch"] = torch.__version__
    info["scvi"] = scvi.__version__
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=2, default=str))
    del model
    torch.cuda.empty_cache()
    return Z, info


def encoder(model_dir: Path):
    """Encoder of a model trained by train_bmiscvi, for projecting other cells."""
    from _lib.core import embed

    return embed.BmiCheckpointEncoder(str(model_dir / "bmi_scvi" / "model.pt"))
