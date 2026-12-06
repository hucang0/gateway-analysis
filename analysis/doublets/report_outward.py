"""Reporting step for the summed-doublet upper limits (Extended Data Fig. 13): outward rounding of the upper limit.
The rounding rule was set after the fits (post hoc) and is applied to the stored outputs only; no new fit and no
new test.

`dlib.fit_grid` stores f_U = GRID[k-1], the last grid point BELOW the first likelihood-ratio crossing (inward rounding),
and f_U_interp, the linearly interpolated crossing. Reported bound here: the interpolated crossing rounded OUTWARD to
a whole percent, ceil(100 * f_U_interp) / 100 (no crossing on (f_hat, 1] -> 1). Also reported: the upper bracketing grid
point (first grid point above the crossing), taken from the stored real-data profile (d1_profiles.csv) and, for the
spike-in replicates (whose profiles were not stored), from the stored inward grid point (+0.01 when a crossing exists).

Inputs: out/d1_fit.csv, out/d1_profiles.csv, out/d1_spikein_reps.csv.gz
Writes: out/d1_bounds_reported.csv, out/d1_spikein_coverage_outward.csv, out/d1_spikein_summary_outward.csv,
        out/d1_posthoc_counts_outward.csv (the first two are read by supplement/figures/figS9_doublet_depth.py)

Usage: python report_outward.py   (after fit.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dlib as D  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def outward_pct(f_interp) -> np.ndarray:
    """Interpolated crossing rounded up to a whole percent (fraction scale). 1e-6 guards float noise at grid points."""
    x = np.asarray(f_interp, float)
    return np.minimum(np.ceil(np.round(100.0 * x, 6)) / 100.0, 1.0)


def bracket_from_inward(f_U) -> np.ndarray:
    """First grid point above the crossing, from the stored inward grid point (f_U + 0.01; 1 if no crossing)."""
    f = np.asarray(f_U, float)
    return np.where(f < 1.0 - 1e-9, np.round(f + 0.01, 2), 1.0)


def main():
    F = pd.read_csv(D.OUT / "d1_fit.csv")
    Pr = pd.read_csv(D.OUT / "d1_profiles.csv")
    R = pd.read_csv(D.OUT / "d1_spikein_reps.csv.gz")

    # ---------------- spike-in coverage under the outward convention (per replicate stored values)
    R["bound_outward"] = outward_pct(R.f_U_interp)
    R["bound_bracket"] = bracket_from_inward(R.f_U)
    keys = ["order", "dataset", "pair", "localized", "n_set", "variant", "f_true"]
    rows = []
    for k, g in R.groupby(keys, sort=True):
        f = k[-1]
        rows.append({**dict(zip(keys, k)), "n_rep": len(g),
                     "coverage_inward_stored": float(np.mean(g.f_U >= f - 1e-9)),
                     "coverage_interp": float(np.mean(g.f_U_interp >= f - 1e-9)),
                     "coverage_outward": float(np.mean(g.bound_outward >= f - 1e-9)),
                     "coverage_bracket": float(np.mean(g.bound_bracket >= f - 1e-9)),
                     "n_covered_outward": int(np.sum(g.bound_outward >= f - 1e-9)),
                     "mean_f_hat": g.f_hat.mean(), "mean_bound_outward": g.bound_outward.mean()})
    C = pd.DataFrame(rows)
    C.to_csv(D.OUT / "d1_spikein_coverage_outward.csv", index=False)
    V = C.groupby(["order", "dataset", "pair", "localized", "n_set", "variant"]).apply(
        lambda g: pd.Series({"n_rep_per_fraction": int(g.n_rep.iloc[0]),
                             "coverage_0": g.loc[np.isclose(g.f_true, 0), "coverage_outward"].iat[0],
                             "coverage_5": g.loc[np.isclose(g.f_true, 0.05), "coverage_outward"].iat[0],
                             "coverage_10": g.loc[np.isclose(g.f_true, 0.10), "coverage_outward"].iat[0],
                             "coverage_20": g.loc[np.isclose(g.f_true, 0.20), "coverage_outward"].iat[0],
                             "min_coverage_outward": g.coverage_outward.min(),
                             "min_coverage_inward_stored": g.coverage_inward_stored.min()}),
        include_groups=False).reset_index()
    V["passes_90pct_check"] = V.min_coverage_outward >= 0.90
    V.to_csv(D.OUT / "d1_spikein_summary_outward.csv", index=False)

    # ---------------- real-data bounds: outward value and the bracketing grid point from the stored profile
    out = []
    for _, r in F.iterrows():
        p = Pr[(Pr.dataset == r.dataset) & (Pr.pair == r.pair) & (Pr.variant == r.variant)].sort_values("f")
        fhat_i = int(round(r.f_hat * 100))
        above = p[(np.round(p.f * 100).astype(int) > fhat_i) & (p.Lambda > D.CHI2_1_95_ONESIDED)]
        bracket = float(above.f.iloc[0]) if len(above) else 1.0
        vv = V[(V.dataset == r.dataset) & (V.pair == r.pair) &
               (V.variant == ("within_library" if r.variant.startswith("within") else "primary"))]
        b_out = float(outward_pct([r.f_U_interp])[0])
        out.append({"order": r.order, "dataset": r.dataset, "pair": r.pair, "localized": r.localized, "variant": r.variant,
                    "n_set": r.n_set, "f_hat": r.f_hat, "w_hat": r.w_hat, "Lambda0": r.Lambda0,
                    "f_U_inward_stored": r.f_U, "f_U_interp_stored": r.f_U_interp,
                    "upper_bracket_from_profile": bracket, "bound_reported_outward": b_out,
                    "bound_reported_pct": int(round(100 * b_out)),
                    "bracket_matches_inward_plus_0.01": bool(np.isclose(bracket, min(r.f_U + 0.01, 1.0)) or r.f_U >= 1),
                    "le_0.10": bool(b_out <= 0.10 + 1e-9),
                    "spikein_n_rep_per_fraction": int(vv.n_rep_per_fraction.iat[0]) if len(vv) else np.nan,
                    "spikein_cov_0": vv.coverage_0.iat[0] if len(vv) else np.nan,
                    "spikein_cov_5": vv.coverage_5.iat[0] if len(vv) else np.nan,
                    "spikein_cov_10": vv.coverage_10.iat[0] if len(vv) else np.nan,
                    "spikein_cov_20": vv.coverage_20.iat[0] if len(vv) else np.nan,
                    "spikein_min_coverage_outward": vv.min_coverage_outward.iat[0] if len(vv) else np.nan,
                    "spikein_passes_90pct_check": bool(vv.passes_90pct_check.iat[0]) if len(vv) else np.nan})
    B = pd.DataFrame(out)
    B.to_csv(D.OUT / "d1_bounds_reported.csv", index=False)

    # ---------------- post hoc (labelled): for each true fraction, the number of spike-in replicates whose outward
    # bound is <= the observed outward bound (how often a set with that doublet fraction would give a bound as low)
    rows = []
    for _, r in B.iterrows():
        if r.variant == "within_library_strict":
            continue
        v = "within_library" if r.variant == "within_library" else "primary"
        g = R[(R.dataset == r.dataset) & (R.pair == r.pair) & (R.variant == v)]
        row = {"order": r.order, "dataset": r.dataset, "pair": r.pair, "variant": r.variant,
               "bound_reported_outward": r.bound_reported_outward}
        for f in (0.05, 0.10, 0.20):
            gg = g[np.isclose(g.f_true, f)]
            row[f"n_reached_at_{int(round(f * 100))}pct"] = int(np.sum(gg.bound_outward <= r.bound_reported_outward + 1e-9))
            row[f"n_rep_at_{int(round(f * 100))}pct"] = len(gg)
        rows.append(row)
    pd.DataFrame(rows).to_csv(D.OUT / "d1_posthoc_counts_outward.csv", index=False)
    D.log("outward reporting written")


if __name__ == "__main__":
    main()
