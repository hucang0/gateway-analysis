"""Functions of the original WOT analysis (archive: analysis/exp/wot/scripts/build_local_validation_tables.py),
vendored unchanged: the threshold curve and calibration summary used by s4_claims.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PERCENTILES = [50, 60, 70, 80, 85, 90, 92, 94, 95, 96, 97, 98, 99, 99.5, 99.9, 99.95, 99.99]


def haldane_odds_ratio(selected: np.ndarray, positive: np.ndarray) -> float:
    a = float((selected & positive).sum()) + 0.5
    b = float((selected & ~positive).sum()) + 0.5
    c = float((~selected & positive).sum()) + 0.5
    d = float((~selected & ~positive).sum()) + 0.5
    return (a * d) / (b * c)


def build_threshold_curve(joined: pd.DataFrame) -> list[dict[str, object]]:
    """Top-decile F_iPSC odds ratio and F of the cells selected at each percentile of the positive bridge scores.

    Non-iPSC cells with a finite p_ipsc only; top decile = p_ipsc at or above the 90th percentile of the positive
    values. Returns one dict per entry of PERCENTILES.
    """
    non_ips = joined["major"].to_numpy() != "IPS"
    valid = non_ips & joined["p_ipsc"].notna().to_numpy()
    if int(valid.sum()) == 0:
        return []

    p_ipsc = joined.loc[valid, "p_ipsc"].to_numpy(dtype=float)
    bridge = joined.loc[valid, "bridge_score"].to_numpy(dtype=float)
    positive_p = p_ipsc[p_ipsc > 0]
    positive_bridge = bridge[bridge > 0]
    if len(positive_p) == 0 or len(positive_bridge) == 0:
        return []

    top_decile = p_ipsc >= float(np.percentile(positive_p, 90))
    curve: list[dict[str, object]] = []
    for pct in PERCENTILES:
        threshold = float(np.percentile(positive_bridge, pct))
        selected = bridge >= threshold
        curve.append(
            {
                "pct": pct,
                "threshold": threshold,
                "n_total_selected": int(selected.sum()),
                "n_selected_top_decile": int((selected & top_decile).sum()),
                "wot_or": float(haldane_odds_ratio(selected, top_decile)),
                "mean_selected_p_ipsc": float(np.mean(p_ipsc[selected])) if int(selected.sum()) else None,
                "median_selected_p_ipsc": float(np.median(p_ipsc[selected])) if int(selected.sum()) else None,
            }
        )
    return curve


def summarize_calibration(joined: pd.DataFrame) -> dict[str, object]:
    """Spearman correlation of bridge score and p_ipsc (non-iPSC cells with both > 0) and median p_ipsc of
    gateway and non-gateway non-iPSC cells."""
    non_ips = joined["major"].to_numpy() != "IPS"
    valid = non_ips & joined["p_ipsc"].notna().to_numpy()
    positive = valid & (joined["p_ipsc"].to_numpy(dtype=float) > 0) & (joined["bridge_score"].to_numpy(dtype=float) > 0)
    rho = None
    rho_p = None
    if int(positive.sum()) > 10:
        rho, rho_p = spearmanr(
            joined.loc[positive, "bridge_score"].to_numpy(dtype=float),
            joined.loc[positive, "p_ipsc"].to_numpy(dtype=float),
        )
        rho = float(rho)
        rho_p = float(rho_p)
    gw_valid = valid & joined["is_gateway"].to_numpy(dtype=bool)
    nongw_valid = valid & (~joined["is_gateway"].to_numpy(dtype=bool))
    return {
        "n_reference_overlap": int(valid.sum()),
        "n_positive_overlap": int(positive.sum()),
        "spearman_rho": rho,
        "spearman_p": rho_p,
        "median_gateway_p_ipsc": float(np.nanmedian(joined.loc[gw_valid, "p_ipsc"])) if int(gw_valid.sum()) else None,
        "median_non_gateway_p_ipsc": float(np.nanmedian(joined.loc[nongw_valid, "p_ipsc"])) if int(nongw_valid.sum()) else None,
    }
