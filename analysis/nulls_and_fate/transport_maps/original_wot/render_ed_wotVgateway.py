"""Functions of the original WOT analysis (archive: analysis/exp/wot/scripts/render_ed_wotVgateway.py), vendored
unchanged: the per-day gateway vs MET enrichment and its Mantel-Haenszel pooling used by s4_claims.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def compute_top_decile_cutoff(df: pd.DataFrame) -> float:
    """One cutoff per condition: 90th percentile of the positive p_ipsc of non-iPSC cells on days 8-18."""
    mask = (df["major"] != "IPS") & df["day"].between(8, 18) & (df["p_ipsc"] > 0)
    vals = df.loc[mask, "p_ipsc"].to_numpy(dtype=float)
    if vals.size == 0:
        raise ValueError("No positive local WOT P(iPSC) values available for top-decile cutoff")
    return float(np.percentile(vals, 90))


def per_day_enrichment(df: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Per day with >= 3 gateway and >= 3 non-gateway MET cells: 2 x 2 table of top-decile membership
    (a, b gateway in / out; c, d MET in / out), odds ratio with Woolf 95% CI after adding 0.5 to every cell,
    and two-sided Fisher exact p."""
    work = df.copy()
    work["in_top"] = work["p_ipsc"].to_numpy(dtype=float) >= cutoff
    gw = work.loc[work["is_gateway"].astype(bool)]
    ctrl = work.loc[(~work["is_gateway"].astype(bool)) & (work["major"] == "MET")]
    rows = []
    for day in sorted(gw["day"].dropna().unique()):
        gw_d = gw.loc[gw["day"] == day]
        ctrl_d = ctrl.loc[ctrl["day"] == day]
        n_gw = len(gw_d)
        n_ctrl = len(ctrl_d)
        if n_gw < 3 or n_ctrl < 3:
            continue
        a = int(gw_d["in_top"].sum())
        b = int(n_gw - a)
        c = int(ctrl_d["in_top"].sum())
        d = int(n_ctrl - c)
        _, p_val = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        log_or = np.log((aa * dd) / (bb * cc))
        se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
        rows.append(
            {
                "day": float(day),
                "n_gw": n_gw,
                "n_ctrl": n_ctrl,
                "a": a,
                "b": b,
                "c": c,
                "d": d,
                "pct_gw": 100.0 * a / n_gw,
                "pct_ctrl": 100.0 * c / n_ctrl,
                "OR": float(np.exp(log_or)),
                "ci_lo": float(np.exp(log_or - 1.96 * se)),
                "ci_hi": float(np.exp(log_or + 1.96 * se)),
                "p": float(p_val),
            }
        )
    return pd.DataFrame(rows)


def mantel_haenszel(df: pd.DataFrame) -> tuple[float, float, float]:
    """Mantel-Haenszel pooled odds ratio over the per-day tables (uncorrected counts) and its 95% CI from the
    Robins-Breslow-Greenland variance of the log odds ratio. Returns (OR, lower, upper)."""
    R = S = P_num = Q_num = Q_den = 0.0
    for _, row in df.iterrows():
        a, b, c, d = row["a"], row["b"], row["c"], row["d"]
        n = a + b + c + d
        if n == 0:
            continue
        R += a * d / n
        S += b * c / n
        P_num += (a + d) * a * d / (n**2)
        Q_num += ((a + d) * b * c + (b + c) * a * d) / (n**2)
        Q_den += (b + c) * b * c / (n**2)
    if S == 0:
        return float("inf"), 0.0, float("inf")
    if R == 0:
        return 0.0, 0.0, float("inf")
    or_mh = R / S
    var_ln = P_num / (2 * R**2) + Q_num / (2 * R * S) + Q_den / (2 * S**2)
    se = np.sqrt(var_ln)
    return float(or_mh), float(np.exp(np.log(or_mh) - 1.96 * se)), float(np.exp(np.log(or_mh) + 1.96 * se))
