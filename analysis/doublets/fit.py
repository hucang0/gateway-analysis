"""Summed-doublet model, real fits. Refuses to run before the spike-in table exists (validation first).
Methods, "Summed-doublet model and depth diagnostics"; Extended Data Fig. 13.

For each of the 23 boundaries that pass the interface test, the gateway set is fitted as a mixture of the A and B
flank KDEs and the summed-doublet KDE (dlib.fit_grid). Variants: primary (all boundaries); within_library and
within_library_strict (WOT only, library-matched references; see prepare.py). Each row carries the spike-in
validation flag of its boundary (the strict variant uses that of within_library).
Inputs: out/d1_cache/<tag>.npz (prepare.py), out/d1_spikein_summary.csv (spikein.py).
Writes out/d1_fit.csv (per boundary x variant) and out/d1_profiles.csv (profile likelihood over the f grid).
The reported bounds are derived from these files by report_outward.py.

Usage: GW_THREADS=6 nice python fit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dlib as D  # noqa: E402

D.cap_threads()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# variant -> cache keys: (gateway features, (A reference, A weights), (B reference, B weights), doublets)
VARIANTS = {
    "primary": ("xG", ("xA", None), ("xB", None), "xD"),
    "within_library": ("wl_xG", ("wl_xA", "wl_wA"), ("wl_xB", "wl_wB"), "wl_xD"),
    "within_library_strict": ("wls_xG", ("wls_xA", "wls_wA"), ("wls_xB", "wls_wB"), "wls_xD"),
}


def wmedian(x, w=None):
    """Weighted median (lower median: first value whose cumulative weight reaches 0.5); plain median if w is None."""
    if w is None:
        return float(np.median(x))
    o = np.argsort(x)
    c = np.cumsum(w[o]) / np.sum(w)
    return float(x[o][np.searchsorted(c, 0.5)])


def main():
    summ = D.OUT / "d1_spikein_summary.csv"
    if not summ.exists():
        raise SystemExit("spike-in validation has not been run (run spikein.py first)")
    V = pd.read_csv(summ)
    B = D.boundaries23()
    rows, profs = [], []
    for _, r in B.iterrows():
        z = np.load(D.CACHE / f"{r['tag']}.npz")
        for v, (kG, (kA, kwA), (kB, kwB), kD) in VARIANTS.items():
            if kG not in z.files:
                continue
            xG = z[kG]
            A = (z[kA], z[kwA] if kwA else None)
            Bb = (z[kB], z[kwB] if kwB else None)
            P = D.densities(xG, A, Bb, (z[kD], None))
            fit = D.fit_grid(P)
            vv = V[(V.dataset == r["dataset"]) & (V.pair == r["pair"]) & (V.variant == ("within_library" if v.startswith("within") else "primary"))]
            row = {"order": int(r["order"]), "dataset": r["dataset"], "pair": r["pair"], "localized": bool(r["localized"]),
                   "variant": v, "n_set": int(xG.shape[0]), "n_A_ref": int(A[0].shape[0]), "n_B_ref": int(Bb[0].shape[0]),
                   "f_hat": float(fit["f_hat"][0]), "w_hat": float(fit["w_hat"][0]), "f_U": float(fit["f_U"][0]),
                   "f_U_interp": float(fit["f_U_interp"][0]), "Lambda0": float(fit["Lambda0"][0]),
                   "n_cells_all_densities_below_floor": int((P.max(axis=1) < D.FLOOR).sum()),
                   "median_log10umi_G": float(np.median(xG[:, 0])), "median_log10umi_A": wmedian(A[0][:, 0], A[1]),
                   "median_log10umi_B": wmedian(Bb[0][:, 0], Bb[1]), "median_log10umi_D": float(np.median(z[kD][:, 0])),
                   "median_log10genes_G": float(np.median(xG[:, 1])), "median_log10genes_A": wmedian(A[0][:, 1], A[1]),
                   "median_log10genes_B": wmedian(Bb[0][:, 1], Bb[1]), "median_log10genes_D": float(np.median(z[kD][:, 1])),
                   "spikein_validated": bool(vv.validated.iat[0]) if len(vv) else np.nan,
                   "spikein_min_coverage": float(vv.min_coverage.iat[0]) if len(vv) else np.nan}
            row["f_U_le_0.10"] = row["f_U"] <= 0.10 + 1e-9
            rows.append(row)
            profs.append(pd.DataFrame({"order": row["order"], "dataset": r["dataset"], "pair": r["pair"], "variant": v,
                                       "f": D.GRID, "profile_loglik": fit["profile"][:, 0], "Lambda": fit["Lambda"][:, 0]}))
            D.log(f"{r['tag']} [{v}] n={row['n_set']}: f_hat {row['f_hat']:.2f} (w {row['w_hat']:.2f}), f_U {row['f_U']:.2f} "
                  f"(interp {row['f_U_interp']:.3f}), Lambda0 {row['Lambda0']:.2f}, validated {row['spikein_validated']}")
    pd.DataFrame(rows).to_csv(D.OUT / "d1_fit.csv", index=False)
    pd.concat(profs, ignore_index=True).to_csv(D.OUT / "d1_profiles.csv", index=False)
    D.log("fit done")


if __name__ == "__main__":
    main()
