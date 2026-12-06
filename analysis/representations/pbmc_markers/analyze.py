"""Stage 'analyze': T1/T2 per replicate, arm and resolution with the functions of the all-cell HVG analysis unchanged
(`scoring.draw_context` and `score`, which call `cluster_markers.cluster_all`, `top_markers` and
`common.matched_cluster`; truth = `truth_markers_halfB.csv` of the all-cell HVG analysis).

T1: F1 of the CD8-matched Leiden cluster against the CD8 labels of the thinned half A. T2: overlap of the matched
cluster's top 50 Wilcoxon markers (thinned half A, all 3,346 genes of .raw) with the 50 half-B truth markers, divided
by 50. Resolutions 1.0 (primary), 0.5 and 1.5.
Inputs: latents of prep.py (PCA) and train.py (scVI, BMI-scVI, graph arms) in P.out("pbmc_markers")/latents.
Outputs in P.out("pbmc_markers"): parts/T1T2_*.csv, parts/markers_*.csv.gz, clusters/*.npz; with --merge,
per_replicate_T1T2.csv and matched_cluster_markers_top50.csv.gz.

One task per (level, draw, tier). Usage:
  python analyze.py --tier 1 --loop      # run tasks whose latents are all present; keep polling
  python analyze.py --merge
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as C  # noqa: E402

C.set_threads(1)

import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scoring as AN  # noqa: E402  (imports cluster_markers.py and common.py unchanged)

warnings.filterwarnings("ignore")
RES = AN.RES
SEEDS = C.CA.CFG["design"]["train_seeds"]
ARMS = {1: ["pca10", "scvi", "bmi"], 2: ["mse_dm", "pearson_dm"], 3: ["mse_k32", "pearson_k32"]}


def latent(lat_dir, tag, d, s, arm):
    """Latent (cells x 10) and cell names of one arm; PCA has one latent per draw (s is ignored)."""
    if arm == "pca10":
        z = np.load(lat_dir / f"{tag}_d{d}_pca10.npz", allow_pickle=True)
        return z["Z"], z["obs_names"]
    if arm in ("scvi", "bmi"):
        z = np.load(lat_dir / f"{tag}_d{d}_s{s}.npz", allow_pickle=True)
        return z[arm], z["obs_names"]
    z = np.load(lat_dir / f"{tag}_d{d}_s{s}_{arm}.npz", allow_pickle=True)
    return z["Z"], z["obs_names"]


def ready(lat_dir, tag, d, tier):
    """True when every latent of the tier's arms (all training seeds) exists for this draw."""
    for arm in ARMS[tier]:
        if arm == "pca10":
            if not (lat_dir / f"{tag}_d{d}_pca10.npz").exists():
                return False
            continue
        for s in SEEDS:
            f = lat_dir / (f"{tag}_d{d}_s{s}.npz" if arm in ("scvi", "bmi") else f"{tag}_d{d}_s{s}_{arm}.npz")
            if not f.exists():
                return False
    return True


def task(tag, d, tier, lat_dir=None, seeds=None, write=True):
    """Cluster every latent of one draw and tier, score T1/T2 at each resolution and (write=True) save the parts.

    Returns (T1/T2 rows, marker-list rows) as DataFrames."""
    lat_dir = lat_dir or C.LAT
    seeds = SEEDS if seeds is None else seeds
    t0 = time.time()
    obs_names, rare, expr, truth = AN.draw_context(tag, d)
    out, mout, cls = [], [], {}
    for arm in ARMS[tier]:
        if arm == "pca10":
            Z, on = latent(lat_dir, tag, d, None, arm)
            assert np.array_equal(on, obs_names)
            cl, rr, mm = AN.score(arm, Z, f"{tag}_d{d}_s{seeds[0]}", tag, d, seeds[0], obs_names, rare, expr, truth)
            for s in seeds:          # PCA has no training seed: its value repeats for the 5 seeds of a draw (as in the all-cell HVG analysis)
                rid = f"{tag}_d{d}_s{s}"
                out += [dict(r, rid=rid, seed=s) for r in rr]
                mout += [dict(m, rid=rid) for m in mm]
            cls["pca10"] = cl
            continue
        for s in seeds:
            rid = f"{tag}_d{d}_s{s}"
            Z, on = latent(lat_dir, tag, d, s, arm)
            assert np.array_equal(on, obs_names)
            cl, rr, mm = AN.score(arm, Z, rid, tag, d, s, obs_names, rare, expr, truth)
            out += rr
            mout += mm
            cls[f"{arm}_s{s}"] = cl
    if write:
        C.CL.mkdir(exist_ok=True)
        np.savez_compressed(C.CL / f"{tag}_d{d}_tier{tier}.npz", obs_names=obs_names,
                            **{f"{k}_r{r}": v[r] for k, v in cls.items() for r in RES})
        C.PARTS.mkdir(exist_ok=True)
        pd.DataFrame(out).to_csv(C.PARTS / f"T1T2_{tag}_d{d}_tier{tier}.csv", index=False)
        pd.DataFrame(mout).to_csv(C.PARTS / f"markers_{tag}_d{d}_tier{tier}.csv.gz", index=False)
    print(tag, d, f"tier{tier}", f"{time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(out), pd.DataFrame(mout)


def merge():
    """Concatenate the per-task parts into per_replicate_T1T2.csv and matched_cluster_markers_top50.csv.gz."""
    parts = sorted(C.PARTS.glob("T1T2_*.csv"))
    df = pd.concat([pd.read_csv(p, dtype={"matched_label": str}) for p in parts], ignore_index=True)
    df = df.sort_values(["tag", "draw", "seed", "arm", "resolution"], ascending=[False, True, True, True, True])
    df.to_csv(C.HERE / "per_replicate_T1T2.csv", index=False)
    mk = pd.concat([pd.read_csv(p) for p in sorted(C.PARTS.glob("markers_*.csv.gz"))], ignore_index=True)
    mk.to_csv(C.HERE / "matched_cluster_markers_top50.csv.gz", index=False)
    print("rows", len(df), df.groupby("arm").size().to_dict())


def main():
    """Run the tasks of one tier whose latents are ready (with --loop, poll every 60 s until all are done)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
        return
    while True:
        todo = [(t, d) for t, d in C.draws() if not (C.PARTS / f"T1T2_{t}_d{d}_tier{a.tier}.csv").exists()]
        rdy = [x for x in todo if ready(C.LAT, x[0], x[1], a.tier)]
        for t, d in rdy:
            task(t, d, a.tier)
        if not a.loop or not todo:
            break
        if not rdy:
            time.sleep(60)


if __name__ == "__main__":
    main()
