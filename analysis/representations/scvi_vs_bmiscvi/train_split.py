#!/usr/bin/env python
"""scVI (lambda 0) on the selection units of the held-out analyses (read-only use of their folds/HVGs;
Supplementary Note 3; Extended Data Fig. 10 k, l).

Units: wot_serum_train = training fold of the WOT serum count split (heldout/wot/split_train.py);
pancreas_train = training fold of the pancreas E15.5 count split (nulls/atlases, pancreas_split.py);
gastrulation_disc = discovery unit of the gastrulation embryo-pool split (heldout/gastrulation/prep.py, Z_D).
Seed 42 is the primary scVI fit; seeds 0-2 are repeats.

  python train_split.py wot_serum_train   [--seeds 42 0 1 2]
  python train_split.py pancreas_train    [--seeds 42 0 1 2]
  python train_split.py gastrulation_disc [--seeds 42 0 1 2]

Same input matrix, gene set and profile as the BMI-scVI of that analysis on that unit; only lambda differs (0).
Outputs: latents/split/<unit>/scVI_seed<s>.npz (+ history, saved model for gastrulation).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("unit", choices=["wot_serum_train", "pancreas_train", "gastrulation_disc"])
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2])
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
E.set_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

WOTH = P.out("heldout/wot")
PAN = P.out("nulls/atlases") / "pancreas/pancreas"
GAS = P.out("heldout/gastrulation")


def load_unit(unit):
    """Returns X (cells x genes CSR of the unit's VAE input), gene names, batch, cell ids, profile, provenance."""
    if unit == "wot_serum_train":
        sys.path.insert(0, str(P.ANALYSIS / "heldout/wot"))
        import wotlib as W  # read-only use: CSRStore, cells(), genes()

        tab = W.cells("serum")
        G = W.genes()
        hvg = pd.read_csv(WOTH / "out/train_serum/hvg.csv")["gene"].to_numpy().astype(str)
        pos = {g: j for j, g in enumerate(G)}
        cols = np.array([pos[g] for g in hvg])
        X = W.fold_store("serum", "train").rows(None, cols=cols, dtype=np.float32).tocsr()
        prof = E.profile("wot_serum")
        prov = {"fold_store": str((W.SCR / "split_serum_train").relative_to(P.WORK)), "hvg": str((WOTH / "out/train_serum/hvg.csv").relative_to(P.WORK)),
                "hvg_sha256": E.sha256(WOTH / "out/train_serum/hvg.csv"), "bmi_latent": str((WOTH / "out/train_serum/latent.npy").relative_to(P.WORK))}
        return X, hvg, None, tab["barcode"].to_numpy().astype(str), prof, prov
    if unit == "pancreas_train":
        from _lib.core import data

        emb = str(E.embedding("pancreas"))
        var = data.read_var_names(emb).astype(str)
        hvg = np.load(PAN / "train_latent.npz", allow_pickle=True)["hvg"].astype(str)
        pos = {g: j for j, g in enumerate(var)}
        cols = np.array([pos[g] for g in hvg])
        Xtr = sparse.load_npz(PAN / "fold_train.npz").tocsr()
        X = Xtr[:, cols].astype(np.float32).tocsr()
        prof = E.profile("pancreas")
        prov = {"fold": str((PAN / "fold_train.npz").relative_to(P.WORK)), "fold_sha256": E.sha256(PAN / "fold_train.npz"),
                "hvg_from": str((PAN / "train_latent.npz").relative_to(P.WORK))}
        return X, hvg, None, data.read_obs_names(emb).astype(str), prof, prov
    # gastrulation discovery
    from _lib.core import data
    from _lib.core import graphs as gr

    emb = str(E.embedding("gastrulation"))
    rows = np.load(GAS / "models/Z_D/rows.npy")
    hvg = pd.read_csv(GAS / "models/Z_D/hvg_genes.csv")["gene"].to_numpy().astype(str)
    var = data.read_var_names(emb).astype(str)
    pos = {g: j for j, g in enumerate(var)}
    cols = np.array([pos[g] for g in hvg])
    X = gr.read_counts_rows(emb, rows, layer="counts").tocsr()[:, cols].tocsr()
    cov = pd.read_parquet(GAS / "out/covariates_discovery.parquet")
    assert np.array_equal(cov["row"].to_numpy(), rows)
    batch = cov["sample"].astype(str).to_numpy()
    prof = E.profile("gastrulation")
    prov = {"rows": str((GAS / "models/Z_D/rows.npy").relative_to(P.WORK)), "hvg": str((GAS / "models/Z_D/hvg_genes.csv").relative_to(P.WORK)),
            "hvg_sha256": E.sha256(GAS / "models/Z_D/hvg_genes.csv"), "counts": "embeddings.h5ad layers/counts (spliced UMIs, full depth)"}
    return X, hvg, batch, data.read_obs_names(emb).astype(str)[rows], prof, prov


def main():
    X, genes, batch, cells, prof, prov = load_unit(args.unit)
    E.log(f"{args.unit}: X {X.shape}, nnz {X.nnz}, profile {prof}, batch {None if batch is None else len(set(batch))} levels")
    D = E.STEP / "latents" / "split" / args.unit
    D.mkdir(parents=True, exist_ok=True)
    for s in args.seeds:
        out = D / f"scVI_seed{s}.npz"
        if out.exists():
            E.log(f"seed {s}: exists, skipped")
            continue
        save_model = D / f"model_seed{s}" if args.unit == "gastrulation_disc" else None
        fit = E.train_scvi(X, genes, batch, prof, s, save_model=save_model)
        meta = {"unit": args.unit, "arm": "scVI", "lambda": 0.0, "seed": s, "profile": prof, "n": int(X.shape[0]), "n_genes": int(X.shape[1]),
                "epochs": fit["epochs"], "fit_s": fit["fit_s"], "R_heldout_nll_posterior_mean": fit["R"], "export": "module.eval(); posterior mean",
                **prov}
        E.save_latent(out, fit["Z"], cells, meta)
        (D / f"scVI_seed{s}_history.json").write_text(json.dumps(fit["history"]))
        E.log(f"seed {s}: done, epochs {fit['epochs']}, fit {fit['fit_s']:.0f}s, R {fit['R']:.3f}")


if __name__ == "__main__":
    main()
