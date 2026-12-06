"""Spike-in validation of the summed-doublet model, run before any real set is fitted (fit.py refuses to run
without its summary). Methods, "Summed-doublet model and depth diagnostics"; Extended Data Fig. 13.

Flank-only validation sets with known doublet fractions 0, 5, 10, 20 % (true w = 0.5), n = |G|, 200 replicates.
Reference KDEs and doublets from reference halves; validation cells from held-out halves.
A boundary x variant counts as validated if the upper bound f_U covers the true fraction in >= 90% of the
replicates at every fraction. Variants: primary for all 23 boundaries, within_library for WOT.
Input: out/d1_cache/<tag>.npz (prepare.py).
Writes out/d1_spikein_reps.csv.gz, out/d1_spikein.csv, out/d1_spikein_summary.csv.

Usage: GW_THREADS=6 nice python spikein.py   (--summarize-only rebuilds the summaries from the stored replicates)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dlib as D  # noqa: E402

D.cap_threads()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def counts_matrix(nA_ho, nB_ho, nD_ho, pA, pB, n, rng):
    """(J, len(SPIKE_F)*N_REP) multiplicities over the held-out pool [A_ho | B_ho | D_ho]; column order f-major.

    For fraction f, a replicate of n cells has round(f * n) doublets drawn uniformly from D_ho and the singlets split
    evenly between A and B (true w = 0.5), drawn with replacement with probabilities pA, pB (uniform for the primary
    variant, gateway library composition for the within-library variant). Also returns one
    (f, rep, n_doublets, n_A, n_B) tuple per column."""
    J = nA_ho + nB_ho + nD_ho
    cols, meta = [], []
    for f in D.SPIKE_F:
        n_d = int(np.floor(f * n + 0.5))
        n_s = n - n_d
        n_a = int(np.floor(n_s / 2 + 0.5))
        n_b = n_s - n_a
        for r in range(D.N_REP):
            c = np.zeros(J)
            c[:nA_ho] = np.bincount(rng.choice(nA_ho, size=n_a, replace=True, p=pA), minlength=nA_ho)
            c[nA_ho:nA_ho + nB_ho] = np.bincount(rng.choice(nB_ho, size=n_b, replace=True, p=pB), minlength=nB_ho)
            c[nA_ho + nB_ho:] = np.bincount(rng.integers(0, nD_ho, size=n_d), minlength=nD_ho)
            cols.append(c)
            meta.append((f, r, n_d, n_a, n_b))
    return np.column_stack(cols), meta


def run_variant(z, variant, n):
    """Fit all spike-in replicates of one boundary and variant (``z``: its cache file; ``n``: set size |G|).
    The densities of the held-out pool are evaluated once under the reference-half KDEs; each replicate is a column
    of multiplicities. Returns one row per replicate with the fitted f_hat, w_hat and bounds."""
    if variant == "primary":
        A_ref, B_ref, D_ref = (z["v_xA_ref"], None), (z["v_xB_ref"], None), (z["v_xD_ref"], None)
        xA_ho, xB_ho, xD_ho = z["v_xA_ho"], z["v_xB_ho"], z["v_xD_ho"]
        pA = np.full(xA_ho.shape[0], 1.0 / xA_ho.shape[0])
        pB = np.full(xB_ho.shape[0], 1.0 / xB_ho.shape[0])
    else:  # within-library (primary form, all gateway cells)
        A_ref, B_ref, D_ref = (z["wlv_xA_ref"], z["wlv_wA_ref"]), (z["wlv_xB_ref"], z["wlv_wB_ref"]), (z["wlv_xD_ref"], None)
        xA_ho, xB_ho, xD_ho = z["wlv_xA_ho"], z["wlv_xB_ho"], z["wlv_xD_ho"]
        pA, pB = z["wlv_pA_ho"], z["wlv_pB_ho"]
    pts = np.vstack([xA_ho, xB_ho, xD_ho])
    P = D.densities(pts, A_ref, B_ref, D_ref)
    rng = np.random.default_rng(D.SEED_REP)
    C, meta = counts_matrix(xA_ho.shape[0], xB_ho.shape[0], xD_ho.shape[0], pA / pA.sum(), pB / pB.sum(), n, rng)
    fit = D.fit_grid(P, C)
    df = pd.DataFrame(meta, columns=["f_true", "rep", "n_doublets", "n_A", "n_B"])
    for k in ("f_hat", "w_hat", "f_U", "f_U_interp", "Lambda0"):
        df[k] = fit[k]
    df["n_floor_pool"] = int((P.max(axis=1) < D.FLOOR).sum())
    return df


def main():
    B = D.boundaries23()
    reps = []
    for _, r in B.iterrows():
        z = np.load(D.CACHE / f"{r['tag']}.npz")
        n = int(z["xG"].shape[0])
        variants = ["primary"] + (["within_library"] if r["dataset"].startswith("wot") else [])
        for v in variants:
            df = run_variant(z, v, n)
            df.insert(0, "variant", v)
            df.insert(0, "n_set", n)
            df.insert(0, "localized", bool(r["localized"]))
            df.insert(0, "pair", r["pair"])
            df.insert(0, "dataset", r["dataset"])
            df.insert(0, "order", int(r["order"]))
            reps.append(df)
            mf = [df[df.f_true == f].f_hat.mean() for f in D.SPIKE_F]
            cov = [(df[df.f_true == f].f_U >= f - 1e-9).mean() for f in D.SPIKE_F]
            D.log(f"{r['tag']} [{v}] n={n}: mean f_hat {np.round(mf, 3)}; coverage {np.round(cov, 3)}")
            pd.concat(reps, ignore_index=True).to_csv(D.OUT / "d1_spikein_reps.csv.gz", index=False)
    R = pd.concat(reps, ignore_index=True)
    R.to_csv(D.OUT / "d1_spikein_reps.csv.gz", index=False)
    summarize(R)


def summarize(R: pd.DataFrame) -> None:
    """Bias, RMSE and coverage of f_U per boundary, variant and true fraction (d1_spikein.csv) and the validation
    flag per boundary and variant (d1_spikein_summary.csv)."""
    keys = ["order", "dataset", "pair", "localized", "n_set", "variant", "f_true"]
    rows = []
    for k, g in R.groupby(keys, sort=True):
        f = k[-1]
        rows.append({**dict(zip(keys, k)), "mean_f_hat": g.f_hat.mean(), "sd_f_hat": g.f_hat.std(ddof=1),
                     "bias": g.f_hat.mean() - f, "rmse": float(np.sqrt(np.mean((g.f_hat - f) ** 2))),
                     "mean_f_U": g.f_U.mean(), "median_f_U": g.f_U.median(),
                     "coverage": float(np.mean(g.f_U >= f - 1e-9)), "share_f_hat_0": float(np.mean(g.f_hat == 0)),
                     "mean_w_hat": g.w_hat.mean(), "n_rep": len(g)})
    S = pd.DataFrame(rows)
    S.to_csv(D.OUT / "d1_spikein.csv", index=False)
    V = S.groupby(["order", "dataset", "pair", "localized", "n_set", "variant"]).agg(
        min_coverage=("coverage", "min"), max_abs_bias=("bias", lambda x: float(np.max(np.abs(x))))).reset_index()
    V["validated"] = V.min_coverage >= 0.90
    V.to_csv(D.OUT / "d1_spikein_summary.csv", index=False)
    D.log(f"spike-in done: {int(V.validated.sum())}/{len(V)} boundary x variant validated")


if __name__ == "__main__":
    if "--summarize-only" in sys.argv:  # re-summarize the saved replicates (no refit)
        summarize(pd.read_csv(D.OUT / "d1_spikein_reps.csv.gz"))
    else:
        main()
