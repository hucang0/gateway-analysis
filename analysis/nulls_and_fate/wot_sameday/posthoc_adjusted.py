#!/usr/bin/env python
"""Post hoc, descriptive: same-library outcome model for A1 (Methods, "WOT same-day comparisons").

Logistic regression of top-decile F_iPSC (A1 primary outcome: non-IPS, F > 0 reference within day) on gateway status,
adjusting for continuous S, G2M and log full-depth UMI, with library fixed effects, on common support:
  * cells: primary gateway cells + MET-labelled cells outside the contact set, in libraries that hold >= 1 gateway cell;
  * common support: cells whose S, G2M and log L all lie inside the overlap of the gateway and MET ranges
    (max of the two minima to min of the two maxima, per condition);
  * libraries kept only if they still hold >= 1 gateway and >= 1 MET cell and the outcome varies within them
    (libraries without outcome variation carry no within-library information and make the fixed effect infinite).
Wald 95% CI from the GLM; a library-stratified cell bootstrap (B = 1000, seed 12051) as a check.
Writes out/a1_adjusted_model.csv (read by figure.py and by Extended Data Fig. 11, figS8_wot_sameday.py).
Run: python posthoc_adjusted.py, after prep.py for both conditions.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as Lb  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from analyze import fipsc_outcomes  # noqa: E402

B, SEED = 1000, 12051


def design(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Design matrix [1, gateway, S, G2M, log L, library dummies (first library dropped)] and outcome Y."""
    lib = pd.get_dummies(d.library, drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(d)), d.gateway.to_numpy(float), d.S.to_numpy(float), d.G2M.to_numpy(float),
                         d.logL.to_numpy(float), lib.to_numpy()])
    return X, d.Y.to_numpy(float)


def fit(d: pd.DataFrame):
    X, y = design(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    return r


def keep_varying(d: pd.DataFrame) -> pd.DataFrame:
    """Rows of the libraries that hold >= 1 gateway cell, >= 1 MET cell and both outcome values."""
    g = d.groupby("library")
    ok = (g.gateway.transform("sum") > 0) & (g.gateway.transform(lambda x: (1 - x).sum()) > 0) & \
         (g.Y.transform("min") < g.Y.transform("max"))
    return d[ok.to_numpy()]


def main():
    """Fit the adjusted model per condition; coefficient 1 of the design is the gateway log-OR."""
    rows = []
    for cond in Lb.CONDS:
        tab = Lb.cells(cond)
        Y, _, _ = fipsc_outcomes(tab, "nonIPS_pos")
        gw = tab.gw_primary.to_numpy()
        libs = np.unique(tab.library.to_numpy()[gw])
        met = (tab.wot_fine.to_numpy() == "MET") & ~tab.ct_primary.to_numpy()
        m = np.isin(tab.library.to_numpy(), libs) & (gw | met)
        d = pd.DataFrame({"library": tab.library.to_numpy()[m], "gateway": gw[m].astype(int), "Y": Y[m].astype(int),
                          "S": tab.S.to_numpy()[m], "G2M": tab.G2M.to_numpy()[m], "logL": np.log(tab.L.to_numpy()[m])})
        n0 = {"n_gateway_in": int(d.gateway.sum()), "n_met_in": int((1 - d.gateway).sum())}
        sup = np.ones(len(d), bool)
        bounds = {}
        for v in ("S", "G2M", "logL"):
            a, b = d.loc[d.gateway == 1, v], d.loc[d.gateway == 0, v]
            lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
            bounds[v] = (float(lo), float(hi))
            sup &= d[v].between(lo, hi).to_numpy()
        d = keep_varying(d[sup])
        r = fit(d)
        beta, se = float(r.params[1]), float(r.bse[1])
        # library-stratified cell bootstrap
        rng = np.random.default_rng(SEED)
        groups = [np.flatnonzero(d.library.to_numpy() == L_) for L_ in pd.unique(d.library)]
        bs = []
        for _ in range(B):
            idx = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in groups])
            db = keep_varying(d.iloc[idx])
            try:
                bs.append(float(fit(db).params[1]))
            except Exception:  # noqa: BLE001
                bs.append(np.nan)
        lo_b, hi_b = Lb.order_ci(np.array(bs))
        rows.append({"condition": cond, "set": "primary", "role": "posthoc_adjusted_model",
                     "model": "logit(top-decile F_iPSC) ~ gateway + S + G2M + log L + library FE; common support",
                     **n0, "n_gateway_used": int(d.gateway.sum()), "n_met_used": int((1 - d.gateway).sum()),
                     "n_libraries_used": int(d.library.nunique()), "n_libraries_with_gateway": int(libs.size),
                     "support_S": bounds["S"], "support_G2M": bounds["G2M"], "support_logL": bounds["logL"],
                     "log_or_gateway": beta, "se": se, "wald_lo": beta - 1.959964 * se, "wald_hi": beta + 1.959964 * se,
                     "p_wald": float(r.pvalues[1]), "boot_lo": lo_b, "boot_hi": hi_b,
                     "boot_n_failed": int(np.isnan(bs).sum()),
                     "beta_S": float(r.params[2]), "beta_G2M": float(r.params[3]), "beta_logL": float(r.params[4]),
                     "pct_top_gateway_used": 100 * float(d.Y[d.gateway == 1].mean()),
                     "pct_top_met_used": 100 * float(d.Y[d.gateway == 0].mean())})
        Lb.log("adjusted", f"{cond}: {rows[-1]}")
    pd.DataFrame(rows).to_csv(Lb.OUT / "a1_adjusted_model.csv", index=False)


if __name__ == "__main__":
    main()
