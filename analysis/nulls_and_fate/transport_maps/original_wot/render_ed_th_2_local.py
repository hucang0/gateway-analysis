"""Functions of the original WOT analysis (archive: analysis/exp/wot/scripts/render_ed_th_2_local.py), vendored
unchanged: the threshold sweep of the diffused gateway score used by s4_claims.py."""
from __future__ import annotations

import numpy as np
import pandas as pd


FULL_SWEEP_PCTS = [25, 50, 75, 90, 95, 99, 99.5, 99.9, 99.95, 99.99]


def build_threshold_curve(cond_data: dict[str, object]) -> pd.DataFrame:
    """Top-decile odds ratio of the cells at or above each percentile of the diffused score (all cells).

    cond_data: "scores" (diffused score per cell), "major" (lineage), "p_ipsc" (F_iPSC). The odds ratio is
    evaluated on non-iPSC cells with finite p_ipsc; top decile = 90th percentile of their positive values.
    """
    all_scores = cond_data["scores"]
    non_ips = cond_data["major"] != "IPS"
    valid = non_ips & np.isfinite(cond_data["p_ipsc"])
    p_ipsc = cond_data["p_ipsc"][valid]
    scored_valid = all_scores[valid]
    top_decile = p_ipsc >= float(np.percentile(p_ipsc[p_ipsc > 0], 90))
    rows = []
    for pct in FULL_SWEEP_PCTS:
        # Threshold on the full diffused gateway-score distribution so the
        # sweep is directly comparable to the downstream gateway calls.
        threshold = float(np.percentile(all_scores, pct))
        selected_all = all_scores >= threshold
        selected_valid = scored_valid >= threshold
        rows.append(
            {
                "pct": pct,
                "threshold": threshold,
                "n_total_selected": int(selected_all.sum()),
                "n_eval_selected": int(selected_valid.sum()),
                "n_selected_top_decile": int((selected_valid & top_decile).sum()),
                "wot_or": float(haldane_or(selected_valid, top_decile)),
            }
        )
    return pd.DataFrame(rows)


def haldane_or(selected: np.ndarray, positive: np.ndarray) -> float:
    a = float((selected & positive).sum()) + 0.5
    b = float((selected & ~positive).sum()) + 0.5
    c = float((~selected & positive).sum()) + 0.5
    d = float((~selected & ~positive).sum()) + 0.5
    return (a * d) / (b * c)
