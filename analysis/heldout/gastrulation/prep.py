#!/usr/bin/env python
"""Gastrulation held-out design, steps 2, 3 and 5 (run order in gastlib.py): covariates and the two representations.

  python prep.py covariates      # step 2: log L, S, G2M of both units, each scored on its own cells
  python prep.py train_D         # step 3: Z_D, HVGs + BMI graph (all genes) + BMI-scVI on the discovery cells
  python prep.py train_R         # step 5 (after discovery.py): Z_R, as Z_D but without the discovery genes,
                                 #   then the replication cells projected through its encoder

Outputs (work_dir/heldout/gastrulation): out/covariates_{discovery,confirmation}.parquet; models/Z_D/;
models/run_<offset>/Z_R/ (model, Z_train.npy of the discovery cells, Z_conf.npy of the projected replication cells).
Training needs a CUDA GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thread_caps import set_threads  # noqa: E402

set_threads(6)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gastlib as G  # noqa: E402


def covariates():
    """Library size, log library size, S/G2M scores and phase of every cell, per unit."""
    m = G.meta()
    vn = G.var_names()
    lists = G.tirosh_lists(vn)
    G.log(f"Tirosh S {len(lists['S'])}, G2M {len(lists['G2M'])}")
    for half in ("discovery", "confirmation"):
        rows = G.half_rows(m, half)
        X = G.read_counts(rows)
        L = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
        assert (L > 0).all()
        cc = G.cell_cycle_scores(X, vn, lists)
        df = pd.DataFrame({"row": rows, "sample": m["sample"].to_numpy()[rows], "stage": m["stage"].to_numpy()[rows],
                           "pool": m["pool"].to_numpy()[rows], "label": m["label"].to_numpy()[rows],
                           "L": L, "log_L": np.log(L), "S": cc["S"].to_numpy(), "G2M": cc["G2M"].to_numpy(), "phase": cc["phase"].to_numpy()})
        df.to_parquet(G.OUT14 / f"covariates_{half}.parquet", index=False)
        G.log(f"{half}: {len(rows)} cells, nnz {X.nnz}, median L {np.median(L):.0f}; phases {df.phase.value_counts().to_dict()}")
        del X


def train_D():
    """Discovery-only representation Z_D (all genes eligible for HVGs and the BMI graph)."""
    m = G.meta()
    vn = G.var_names()
    rows = G.half_rows(m, "discovery")
    cov = G.load_covariates("discovery")
    assert np.array_equal(cov["row"].to_numpy(), rows)
    X = G.read_counts(rows)
    G.log(f"discovery counts {X.shape} nnz {X.nnz}")
    hvg = G.select_hvgs(X, vn, cov["sample"].to_numpy(), exclude=None, n_top=G.HIST_TRAIN["n_hvg"])
    G.log(f"HVGs {len(hvg)}")
    Z, info = G.train_bmiscvi(X, vn, cov["sample"].to_numpy(), hvg, None, G.MODELS / "Z_D")
    np.save(G.MODELS / "Z_D" / "rows.npy", rows)
    G.log(f"Z_D trained: {json.dumps({k: v for k, v in info.items() if k != 'bmi_report'})}")


def train_R():
    """Gene-excluded representation Z_R: discovery cells, the discovery genes (union over boundaries) removed from the
    HVG candidates and from the BMI gene set; then the replication ("confirmation") cells are projected."""
    m = G.meta()
    vn = G.var_names()
    G.log(f"offset = {G.offset_method()}; run folder {G.run14()}")
    fz = pd.read_csv(G.run14() / "frozen_genes.csv")
    frozen = set(fz["gene"])
    G.log(f"frozen union: {len(frozen)} genes")
    rows = G.half_rows(m, "discovery")
    cov = G.load_covariates("discovery")
    assert np.array_equal(cov["row"].to_numpy(), rows)
    X = G.read_counts(rows)
    hvg = G.select_hvgs(X, vn, cov["sample"].to_numpy(), exclude=frozen, n_top=G.HIST_TRAIN["n_hvg"])
    assert not (set(vn[hvg]) & frozen)
    excl = np.flatnonzero(np.isin(vn, list(frozen)))
    hvg_D = set(pd.read_csv(G.MODELS / "Z_D" / "hvg_genes.csv")["gene"])
    G.log(f"HVGs {len(hvg)}; overlap with Z_D HVGs {len(hvg_D & set(vn[hvg]))}; frozen among Z_D HVGs {len(hvg_D & frozen)}")
    out = G.models_run() / "Z_R"
    Z, info = G.train_bmiscvi(X, vn, cov["sample"].to_numpy(), hvg, excl, out)
    np.save(out / "rows.npy", rows)
    enc = G.encoder(out)
    Zchk = enc.transform(X, vn)
    info["encoder_vs_train_max_abs_diff"] = float(np.abs(Zchk - Z).max())
    del X
    rows_c = G.half_rows(m, "confirmation")
    Xc = G.read_counts(rows_c)
    Zc = enc.transform(Xc, vn)
    assert enc.missing_ == 0
    np.save(out / "Z_conf.npy", Zc)
    np.save(out / "rows_conf.npy", rows_c)
    info["n_frozen_union"] = len(frozen)
    info["frozen_in_hvg"] = 0
    info["hvg_overlap_with_ZD"] = len(hvg_D & set(vn[hvg]))
    (out / "train_info.json").write_text(json.dumps(info, indent=2, default=str))
    G.log(f"Z_R trained and confirmation projected: {Zc.shape}; encoder check {info['encoder_vs_train_max_abs_diff']:.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["covariates", "train_D", "train_R"])
    a = ap.parse_args()
    {"covariates": covariates, "train_D": train_D, "train_R": train_R}[a.stage]()
