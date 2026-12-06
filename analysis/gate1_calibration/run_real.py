"""Real-data phases of the interface-test calibration (called from run.py): ``real`` (real pairs; Extended Data
Fig. 3) and ``boundaries27`` (locked interface test on all 27 original boundaries, full-depth sets; the table
behind Fig. 11 and result table R3). Uses the locked interface test only (config/gate1_locked.yaml).

Inputs: config/datasets.json, archive embeddings and BMI-scVI checkpoints, gateway cells of the original
procedure, pancreas hilltop cells. Outputs in <work>/gate1_calibration/: real_pairs.csv,
real_pairs_components.csv, real_pairs_doublet_contamination.csv, real_pairs_meta.json, boundaries27.csv,
boundaries27_components.csv, boundaries27_meta.json. Usage: python run.py real | boundaries27"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths  # noqa: E402  (not "as P": P is the interface-test parameter object below)
from _lib.core import data, doublets, embed, score  # noqa: E402

STEP = paths.out("gate1_calibration")

N_JOBS = int(os.environ.get("GW_THREADS", "6"))


def locked():
    """Locked profile: (yaml dict, Gate1Params)."""
    L = yaml.safe_load(open(paths.CONFIG / "gate1_locked.yaml"))
    P = score.Gate1Params(**{k: v for k, v in L["gate1"].items() if k in score.Gate1Params.__dataclass_fields__})
    return L, P


def model_pt_for(emb_path: Path) -> Path:
    return emb_path.parent.parent / "models" / "bmi_scvi" / "model.pt"


class Dataset:
    """One atlas with its trained BMI-scVI model: latent, labels, library sizes, kNN (k = 30); counts read on
    demand (rows only). The checkpoint encoder is checked on 200 cells (``encoder_max_abs_diff``)."""

    def __init__(self, name, emb_path, label_key):
        t0 = time.time()
        self.name, self.path, self.label_key = name, Path(emb_path), label_key
        self.Z = data.read_obsm(str(self.path), "X_bmi_joint").astype(np.float32)
        self.labels = data.read_obs_column(str(self.path), label_key)
        self.var = data.read_var_names(str(self.path))
        self.lib = data.library_sizes_from_h5(str(self.path))
        self.idx, self.dist = score.knn_graph(self.Z, k=30, n_jobs=N_JOBS)
        self.enc = embed.BmiCheckpointEncoder(str(model_pt_for(self.path)))
        pos = {g: j for j, g in enumerate(self.var)}
        self.hvg_cols = np.array([pos[g] for g in self.enc.var_names if g in pos])
        self.load_seconds = time.time() - t0
        # encoder check on 200 evenly spaced cells: re-encoded counts vs the stored latent
        rows = np.linspace(0, self.Z.shape[0] - 1, 200).astype(int)
        Zc = self.encode(self.counts_hvg(rows))
        self.encoder_max_abs_diff = float(np.abs(Zc - self.Z[rows]).max())

    def counts_hvg(self, rows):
        return data.read_counts_rows(str(self.path), rows, genes=self.hvg_cols)

    def counts_all(self, rows):
        return data.read_counts_rows(str(self.path), rows)

    def encode(self, X_hvg):
        return self.enc.transform(X_hvg, self.var[self.hvg_cols])


def pann_pair(ds: Dataset, labels, a, b, query, P_doublet, seed=0):
    """pANN for ``query`` cells, simulated A+B doublets from full-data counts (HVG columns)."""
    ia, ib = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
    rows = np.concatenate([ia, ib])
    X = ds.counts_hvg(rows)
    lib_pool = ds.lib[rows]  # observed library sizes (all genes)
    n_d = doublets.n_sim_doublets(ia.size, ib.size, ratio=P_doublet.get("ratio", 0.25), max_n=P_doublet.get("max_sim_doublets", 20000))
    # simulate on full-gene libraries: downsample HVG counts by the same factor as full counts
    rng = np.random.default_rng(seed)
    pa = rng.choice(ia.size, n_d)
    pb = rng.choice(ib.size, n_d) + ia.size
    from scipy import sparse

    D = (X[pa] + X[pb]).tocsr()
    D.data = D.data.astype(np.int64)
    if P_doublet.get("downsample", True):
        tgt = rng.choice(lib_pool, n_d)
        lib_d = ds.lib[rows][pa] + ds.lib[rows][pb]
        p = np.minimum(1.0, tgt / np.maximum(lib_d, 1))
        D.data = rng.binomial(D.data, np.repeat(p, np.diff(D.indptr)))
        D.eliminate_zeros()
        dbl_lib = np.minimum(tgt, lib_d)
    else:
        dbl_lib = ds.lib[rows][pa] + ds.lib[rows][pb]
    Zd = ds.enc.transform(D, ds.var[ds.hvg_cols])
    out = np.full(ds.Z.shape[0], np.nan)
    q = np.asarray(query)
    if q.size:
        out[q] = doublets.compute_pann(ds.Z, Zd, q, k=30, n_jobs=N_JOBS)
    return out, Zd, D, dbl_lib


def run_pair(ds, a, b, P, L, labels=None, tag=None, seed=0, extra=None, do_scrublet=False):
    """Locked interface test for one pair (optionally with other ``labels``). pANN is computed when the
    doublet filter is on or ``do_scrublet``. Returns (summary row, result, components table, contamination table)."""
    labels = ds.labels if labels is None else labels
    tag = tag or f"{a}|{b}"
    t0 = time.time()
    pre = score.Gate1Precomputed(ds.idx, labels, a, b, Z=ds.Z, n_perm=P.n_perm, seed=seed)
    C = np.flatnonzero(score.contact_mask(pre.c_a, pre.c_b, P.m))
    pann = None
    contam = None
    if C.size and (P.pann_max is not None or do_scrublet):
        pann, Zd, D, dbl_lib = pann_pair(ds, labels, a, b, C, L["doublet_filter"], seed=seed)
        pre.pann = pann
    res = pre.evaluate(P, with_compositions=True)
    if P.pann_max is None:
        res_nf = res
    else:
        res_nf = pre.evaluate(score.Gate1Params(**{**P.__dict__, "pann_max": None}), with_compositions=True)
    row = {"dataset": ds.name, "pair": tag, **res.summary(), "n_gateway_without_filter": res_nf.n_gateway, "seconds": time.time() - t0}
    if extra:
        row.update(extra)
    if C.size and pann is not None:
        contam = contamination(ds, labels, a, b, res, pann, D, dbl_lib, do_scrublet, seed)
        contam.insert(0, "pair", tag)
        contam.insert(0, "dataset", ds.name)
    comps = res.components_table()
    if len(comps):
        comps.insert(0, "dataset", ds.name)
        comps["pair"] = tag
        comps["gate1_passed"] = res.passed
    return row, res, comps, contam


def contamination(ds, labels, a, b, res, pann, D_dbl, dbl_lib, do_scrublet, seed):
    """pANN, total UMI, detected genes (HVG and all) for contact cells before/after the filter,
    matched flank controls (5 per contact cell, nearest log library) and simulated doublets."""
    rng = np.random.default_rng(seed)
    C = res.contact_cells
    after = np.setdiff1d(C, res.removed_cells)
    flank_pool = np.flatnonzero(np.isin(labels, [a, b]))
    flank_pool = np.setdiff1d(flank_pool, C)
    loglib = np.log(ds.lib)
    ctrl = []
    avail = np.ones(flank_pool.size, dtype=bool)
    order = np.argsort(loglib[flank_pool])
    srt = loglib[flank_pool][order]
    for c in rng.permutation(C):
        p_ = np.searchsorted(srt, loglib[c])
        lo, hi = max(0, p_ - 200), min(srt.size, p_ + 200)
        cand = order[lo:hi]
        cand = cand[avail[cand]]
        if cand.size == 0:
            continue
        pick = cand[np.argsort(np.abs(loglib[flank_pool[cand]] - loglib[c]))[:5]]
        avail[pick] = False
        ctrl.extend(flank_pool[pick].tolist())
    ctrl = np.array(sorted(ctrl), dtype=np.int64)
    sets = {"contact_before_filter": C, "contact_after_filter": after, "matched_flank_controls": ctrl}
    # pANN for controls (same simulated doublets as the filter)
    Zd = ds.enc.transform(D_dbl, ds.var[ds.hvg_cols])
    pann_all = pann.copy()
    if ctrl.size:
        pann_all[ctrl] = doublets.compute_pann(ds.Z, Zd, ctrl, k=30, n_jobs=N_JOBS)
    scr = {}
    if do_scrublet:
        scr = scrublet_scores(ds, labels, a, b, C)
    rows = []
    for nm, cells in sets.items():
        if cells.size == 0:
            rows.append({"set": nm, "n": 0})
            continue
        Xh = ds.counts_hvg(cells)
        Xa = ds.counts_all(cells)
        rows.append({
            "set": nm, "n": int(cells.size),
            "pANN_median": float(np.nanmedian(pann_all[cells])), "pANN_mean": float(np.nanmean(pann_all[cells])),
            "frac_pANN_gt_thr": float(np.nanmean(pann_all[cells] > (res.params["pann_max"] if res.params["pann_max"] is not None else np.inf))),
            "total_UMI_median": float(np.median(ds.lib[cells])),
            "detected_genes_median": float(np.median(np.diff(Xa.indptr))),
            "hvg_detected_median": float(np.median(np.diff(Xh.indptr))),
            "scrublet_median": float(np.nanmedian([scr.get(int(c), np.nan) for c in cells])) if scr else np.nan,
        })
    rows.append({"set": "simulated_doublets", "n": int(D_dbl.shape[0]), "pANN_median": np.nan, "pANN_mean": np.nan, "frac_pANN_gt_thr": np.nan,
                 "total_UMI_median": float(np.median(dbl_lib)), "detected_genes_median": np.nan, "hvg_detected_median": float(np.median(np.diff(D_dbl.indptr))), "scrublet_median": np.nan})
    return pd.DataFrame(rows)


def scrublet_scores(ds, labels, a, b, C, max_cells=40000, seed=0):
    """Scrublet doublet scores for the A u B and contact cells (other cells subsampled to ``max_cells``);
    dict row index -> score."""
    import scrublet as scr

    cells = np.union1d(np.flatnonzero(np.isin(labels, [a, b])), C)
    if cells.size > max_cells:
        rng = np.random.default_rng(seed)
        others = np.setdiff1d(cells, C)
        cells = np.union1d(C, rng.choice(others, max_cells - C.size, replace=False))
    X = ds.counts_all(cells)
    s = scr.Scrublet(X, expected_doublet_rate=0.06, random_state=seed)
    sc, _ = s.scrub_doublets(min_counts=2, min_cells=3, min_gene_variability_pctl=85, n_prin_comps=30, verbose=False)
    return dict(zip(cells.tolist(), sc.tolist()))


# ------------------------------------------------------------------ phases
def phase_real():
    """WOT serum MET|IPS (expected pass), Neural|IPS, MET|IPS with labels shuffled within MET u IPS (expected
    to fail coherence), and pancreas Pre-endocrine|Alpha and |Beta with recall of the hilltop cells and of
    the gateway cells of the original procedure."""
    L, P = locked()
    rows, comps, contams, meta = [], [], [], {}
    # --- WOT serum
    cfg = {d["name"]: d for d in json.load(open(paths.CONFIG / "datasets.json"))}
    w = cfg["wot_serum"]
    ds = Dataset("wot_serum", paths.original(w["embedding"]), "wot_fine")
    meta["wot_serum"] = {"load_seconds": ds.load_seconds, "encoder_max_abs_diff": ds.encoder_max_abs_diff, "n_cells": int(ds.Z.shape[0])}
    print("wot loaded", meta["wot_serum"], flush=True)
    for a, b, tag, lab in [("MET", "IPS", "MET|IPS", None), ("Neural", "IPS", "Neural|IPS", None)]:
        r, res, c, ct = run_pair(ds, a, b, P, L, labels=lab, tag=tag, do_scrublet=True)
        rows.append({**r, "expected": "pass" if tag == "MET|IPS" else "fail or tiny (<20 cells)"})
        comps.append(c)
        contams.append(ct)
        print(tag, {k: r[k] for k in ("passed", "coherence_pass", "coh_J", "n_contact", "n_gateway", "flagged_third_state")}, flush=True)
    lab_sh = ds.labels.copy()
    ab = np.flatnonzero(np.isin(lab_sh, ["MET", "IPS"]))
    lab_sh[ab] = lab_sh[np.random.default_rng(0).permutation(ab)]
    r, res, c, ct = run_pair(ds, "MET", "IPS", P, L, labels=lab_sh, tag="MET|IPS shuffled (seed 0)")
    rows.append({**r, "expected": "fail coherence"})
    comps.append(c)
    contams.append(ct)
    print("shuffled", {k: r[k] for k in ("passed", "coherence_pass", "coh_J", "n_contact", "n_gateway")}, flush=True)
    del ds
    # --- pancreas
    pz = cfg["pancreas"]
    ds = Dataset("pancreas", paths.original(pz["embedding"]), "clusters")
    meta["pancreas"] = {"load_seconds": ds.load_seconds, "encoder_max_abs_diff": ds.encoder_max_abs_diff, "n_cells": int(ds.Z.shape[0])}
    hill = pd.read_csv(paths.original("original/bmi_paper/exp/pancreas/results/derived/pancreas/hilltop_cells_95.csv"))
    names = data.read_obs_names(str(ds.path))
    pos = {n: i for i, n in enumerate(names)}
    hill_idx = np.array([pos[bc] for bc in hill["barcode"].astype(str)])
    for a, b in [("Pre-endocrine", "Alpha"), ("Pre-endocrine", "Beta")]:
        hist = np.load(paths.original(pz["reference_root"]) / f"{a}_{b}" / "is_gateway.npy")
        r, res, c, ct = run_pair(ds, a, b, P, L, do_scrublet=True)
        g = res.gateway_cells
        extra = {
            "expected": "pass with hub cells kept",
            "hilltop_n": int(hill_idx.size), "hilltop_in_gateway": int(np.isin(hill_idx, g).sum()), "hilltop_recall": float(np.isin(hill_idx, g).mean()),
            "hilltop_in_contact_before_filter": int(np.isin(hill_idx, res.contact_cells).sum()),
            "historical_n": int(hist.sum()), "historical_in_gateway": int(np.isin(np.flatnonzero(hist), g).sum()),
            "historical_recall": float(np.isin(np.flatnonzero(hist), g).mean()),
            "jaccard_historical": float(np.intersect1d(np.flatnonzero(hist), g).size / max(np.union1d(np.flatnonzero(hist), g).size, 1)),
        }
        rows.append({**r, **extra})
        comps.append(c)
        contams.append(ct)
        print(a, b, {k: rows[-1][k] for k in ("passed", "coh_J", "n_contact", "n_gateway", "hilltop_recall", "historical_recall", "flagged_third_state")}, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(STEP / "real_pairs.csv", index=False)
    pd.concat([c for c in comps if c is not None and len(c)], ignore_index=True).to_csv(STEP / "real_pairs_components.csv", index=False)
    pd.concat([c for c in contams if c is not None], ignore_index=True).to_csv(STEP / "real_pairs_doublet_contamination.csv", index=False)
    json.dump(meta, open(STEP / "real_pairs_meta.json", "w"), indent=2)
    print(R.to_string())


def phase_boundaries27():
    """Locked interface test on every boundary of config/datasets.json, with the overlap with the gateway
    cells of the original procedure where they exist."""
    L, P = locked()
    cfg = json.load(open(paths.CONFIG / "datasets.json"))
    rows, comps = [], []
    meta = {}
    for d in cfg:
        ds = Dataset(d["name"], paths.original(d["embedding"]), d["label_key"])
        meta[d["name"]] = {"load_seconds": ds.load_seconds, "encoder_max_abs_diff": ds.encoder_max_abs_diff, "n_cells": int(ds.Z.shape[0])}
        print(d["name"], meta[d["name"]], flush=True)
        for p in d["pairs"]:
            a, b = p["fate_a"], p["fate_b"]
            hist_path = paths.original(d["reference_root"]) / f"{a}_{b}" / "is_gateway.npy"
            hist = np.load(hist_path) if hist_path.exists() else None
            exp = p.get("expected_summary", {})
            r, res, c, _ = run_pair(ds, a, b, P, L)
            g = res.gateway_cells
            hist_idx = np.flatnonzero(hist) if hist is not None else np.zeros(0, int)
            rows.append({
                **r, "label_key": d["label_key"], "historical_k": p.get("fate_k", d.get("fate_k")), "historical_percentile": d.get("percentile"),
                "historical_n_gateway": exp.get("n_gateway", int(hist.sum()) if hist is not None else np.nan),
                "historical_n_bell": exp.get("n_bell"), "historical_n_valley": exp.get("n_valley"),
                "overlap_with_historical": int(np.isin(hist_idx, g).sum()) if hist is not None else np.nan,
                "contact_overlap_with_historical": int(np.isin(hist_idx, res.contact_cells).sum()) if hist is not None else np.nan,
            })
            if len(c):
                comps.append(c)
            print(f"  {a} | {b}: C={res.n_contact} removed={res.n_doublet_removed} G={res.n_gateway} pass={res.passed} J={res.coherence['J']:.3f} flag={res.flagged}", flush=True)
        del ds
    R = pd.DataFrame(rows)
    R.to_csv(STEP / "boundaries27.csv", index=False)
    if comps:
        pd.concat(comps, ignore_index=True).to_csv(STEP / "boundaries27_components.csv", index=False)
    json.dump(meta, open(STEP / "boundaries27_meta.json", "w"), indent=2)
    print(R[["dataset", "pair", "historical_n_gateway", "n_contact", "n_doublet_removed", "n_gateway", "passed", "coh_J", "flagged_third_state"]].to_string())


def main(phase):
    {"real": phase_real, "boundaries27": phase_boundaries27}[phase]()
