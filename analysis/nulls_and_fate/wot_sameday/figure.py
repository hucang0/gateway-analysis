#!/usr/bin/env python
"""WOT same-day comparison figures; also writes out/figure_source/main_panels_matched_subsets.csv (Fig. 5a,b source).

The paper figure (Fig. 5) is drawn by figures/fig6_wot.py from the tables written here and by analyze.py; the
figures written below (out/fig_wot_sameday.*, out/fig_wot_sameday_suppA3.*) are the analysis' own views.
Run: python figure.py, after analyze.py and posthoc_adjusted.py.

Main figure (fig_wot_sameday): rows = serum, 2i.
  (a) within-day F_iPSC percentile; (b) test-fold pluripotency score.
  Each panel shows two paired comparisons, using only the gateway cells that enter each annotated estimate:
  [gateway cells with >= 1 MET control | their MET controls] and [gateway cells with >= 1 iPSC control | their iPSC
  controls]. Control n = draws (controls can serve several gateway cells) and the number of unique cells.
Supplementary figure (fig_wot_sameday_suppA3): A3 within-library ranks of s vs core score, MET cells.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as Lb  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = Lb.OUT / "figure_source"
COL = {"gateway": "#2a78d6", "MET_control": "#eb6834", "IPS_control": "#1baf7a"}  # gateway, MET and iPSC controls
TXT, TXT2 = "#0b0b0b", "#52514e"
TITLE = {"serum": "Serum", "2i": "2i/LIF"}
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "axes.edgecolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.labelcolor": TXT, "font.family": "DejaVu Sans"})


def f(v, d):
    """Number with d decimals, or the infinity sign (bootstrap log-OR bounds can be infinite)."""
    return "∞" if v == np.inf else "−∞" if v == -np.inf else f"{v:.{d}f}"


def ci(x, lo, hi, d=2):
    return f"{f(x, d)} [{f(lo, d)}, {f(hi, d)}]"


def matched_groups(df: pd.DataFrame, val: str):
    """Rows for the 4 strips: gateway cells with >= 1 control of each pool, and those controls."""
    out = []
    for pool in ("MET", "IPS"):
        ctrl = df[df.role == f"{pool}_control"]
        sets = np.unique(ctrl.set_id)
        g = df[(df.role == "gateway") & df.set_id.isin(sets)]
        out.append((f"Gateway\n({'MET' if pool == 'MET' else 'iPSC'}-\nmatched)", "gateway", g[val].to_numpy(float),
                    f"n={len(g)}", g.assign(strip=f"gateway_{pool}_matched")))
        out.append(("MET" if pool == "MET" else "iPSC", f"{pool}_control", ctrl[val].to_numpy(float),
                    f"n={len(ctrl)}\n({ctrl.cell.nunique()} unique)", ctrl.assign(strip=f"{pool}_control")))
    return out


def strips(ax, groups, rng):
    """Jittered strips of the four groups of matched_groups() with median and interquartile range."""
    xs = [0, 1, 2.4, 3.4]
    for x, (lab, role, v, ntxt, _) in zip(xs, groups):
        v = v[np.isfinite(v)]
        jit = x + rng.uniform(-0.28, 0.28, v.size)
        gw = role == "gateway"
        ax.scatter(jit, v, s=5 if gw else 3, color=COL[role], alpha=0.7 if gw else 0.35, linewidths=0, rasterized=True)
        if v.size:
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([x - 0.36, x + 0.36], [med, med], color=TXT, lw=1.6, solid_capstyle="round", zorder=5)
            ax.plot([x, x], [q1, q3], color=TXT, lw=0.8, zorder=5)
    ax.set_xticks(xs, [f"{g[0]}\n{g[3]}" for g in groups], fontsize=5.6)
    ax.axvline(1.7, color="#d6d5d0", lw=0.6)
    ax.set_xlim(-0.6, 4.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", lw=0.5)
    ax.set_axisbelow(True)


def main():
    """Main figure (A1, A2 per condition), its source table, and the A3 figure with its source tables."""
    a1 = pd.read_csv(FIG / "panel_a_fipsc_primary.csv")
    a2 = pd.read_csv(FIG / "panel_b_pluripotency_countsplit_testfold.csv")
    a3 = pd.read_csv(FIG / "panel_c_a3_scatter.csv")
    r1 = pd.read_csv(Lb.OUT / "a1_fipsc.csv")
    r2 = pd.read_csv(Lb.OUT / "a2_pluripotency.csv")
    r3 = pd.read_csv(Lb.OUT / "a3_graded.csv")
    adj = pd.read_csv(Lb.OUT / "a1_adjusted_model.csv")
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ main figure
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    src = []
    for row, cond in enumerate(Lb.CONDS):
        ax = axes[row, 0]
        G = matched_groups(a1[a1.condition == cond], "F_pct_within_day")
        strips(ax, G, rng)
        src += [g[4].assign(panel="a_F_iPSC_primary_set") for g in G]
        ax.set_ylabel(f"{TITLE[cond]}\nF$_{{iPSC}}$ percentile within day")
        ax.set_ylim(-3, 108)
        sel = r1[(r1.condition == cond) & (r1.set == "primary") & (r1.reference == "nonIPS_pos")]
        p = sel[(sel.pool == "MET") & (sel.role == "criterion")].iloc[0]
        nn = sel[(sel.pool == "MET") & (sel.role == "posthoc_nn_S_G2M_logL")].iloc[0]
        q = adj[adj.condition == cond].iloc[0]
        i_ = sel[(sel.pool == "IPS") & (sel.role == "descriptive_IPS")].iloc[0]
        ax.set_title(f"vs MET, log-OR: {ci(p.mh_log_or, p.mh_log_or_lo, p.mh_log_or_hi)} (phase-matched, primary)\n"
                     f"{ci(nn.mh_log_or, nn.mh_log_or_lo, nn.mh_log_or_hi)} (continuous-matched); "
                     f"{ci(q.log_or_gateway, q.wald_lo, q.wald_hi)} (adjusted model)\n"
                     f"vs iPSC, log-OR: {ci(i_.mh_log_or, i_.mh_log_or_lo, i_.mh_log_or_hi)}",
                     fontsize=5.4, color=TXT, loc="left")
        ax = axes[row, 1]
        G = matched_groups(a2[a2.condition == cond], "pluri_test")
        strips(ax, G, rng)
        src += [g[4].assign(panel="b_pluripotency_countsplit_set_heldout_fold") for g in G]
        ax.set_ylabel("Pluripotency score (held-out fold)")
        sel = r2[(r2.condition == cond) & (r2.set == "countsplit")]
        p = sel[(sel.pool == "MET") & (sel.role == "criterion")].iloc[0]
        nn = sel[(sel.pool == "MET") & (sel.role == "posthoc_nn_S_G2M_logL")].iloc[0]
        i_ = sel[(sel.pool == "IPS") & (sel.role == "descriptive_IPS")].iloc[0]
        ax.set_title(f"vs MET, Δ: {ci(p.mean_diff, p.mean_diff_lo, p.mean_diff_hi, 3)} (phase-matched, primary)\n"
                     f"{ci(nn.mean_diff, nn.mean_diff_lo, nn.mean_diff_hi, 3)} (continuous-matched)\n"
                     f"vs iPSC, Δ: {ci(i_.mean_diff, i_.mean_diff_lo, i_.mean_diff_hi, 3)}",
                     fontsize=5.4, color=TXT, loc="left")
    for ax, lab in zip(axes[0], "ab"):
        ax.text(-0.2, 1.22, lab, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")
    fig.tight_layout(h_pad=2.0)
    for ext in ("png", "pdf"):
        fig.savefig(Lb.OUT / f"fig_wot_sameday.{ext}", dpi=300)
    plt.close(fig)
    pd.concat(src, ignore_index=True).to_csv(FIG / "main_panels_matched_subsets.csv", index=False)

    # ------------------------------------------------------------------ supplementary figure: A3
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    binned = []
    for k, cond in enumerate(Lb.CONDS):
        ax = axes[k]
        d = a3[a3.condition == cond].copy()
        d["_tie"] = rng.random(len(d))  # display ranks: ties in s (many at 0) broken at random
        d = d.sort_values(["library", "_tie"])
        d["xr"] = d.groupby("library")["s_train"].rank(method="first", pct=True)
        d["yr"] = d.groupby("library")["core_test"].rank(method="average", pct=True)
        ax.scatter(d.xr, d.yr, s=1.5, color="#86b6ef", alpha=0.35, linewidths=0, rasterized=True, label="MET cells")
        g = d[d.is_gateway]
        ax.scatter(g.xr, g.yr, s=5, color=COL["gateway"], linewidths=0, label="MET-labelled gateway cells")
        bb = pd.cut(d.xr, np.linspace(0, 1, 11), include_lowest=True)
        m = d.groupby(bb, observed=True).yr.agg(["mean", "std", "size"]).reset_index()
        mid = np.array([iv.mid for iv in m.xr])
        se = m["std"] / np.sqrt(m["size"])
        ax.errorbar(mid, m["mean"], yerr=1.96 * se, color=TXT, lw=1.6, marker="o", ms=3, capsize=0, elinewidth=0.8,
                    label="decile mean ± 95% CI", zorder=6)
        ax.axhline(0.5, color=TXT2, lw=0.5, ls=(0, (2, 2)))
        binned.append(pd.DataFrame({"condition": cond, "rank_s_bin_mid": mid, "mean_rank_core": m["mean"], "se": se,
                                    "n": m["size"]}))
        d[["condition", "cell", "library", "day", "s_train", "core_test", "is_gateway", "xr", "yr"]].rename(
            columns={"xr": "display_rank_s_ties_random", "yr": "rank_core"}).to_csv(
            FIG / f"supp_a3_display_ranks_{cond}.csv", index=False)
        q = r3[(r3.condition == cond) & (r3.role == "criterion")].iloc[0]
        ax.set_title(f"{TITLE[cond]}: pooled within-library ρ {ci(q.rho_pooled, q.rho_lo, q.rho_hi, 3)}\n"
                     f"{int(q.n_libraries_included)} libraries, {int(q.n_met_cells)} MET cells", fontsize=6.2, loc="left")
        ax.set_xlabel("Gateway score s (training fold), rank within library")
        ax.set_ylabel("Core score (held-out fold), rank within library")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        if k == 1:
            ax.legend(loc="lower right", fontsize=5.0, frameon=True, framealpha=0.85, edgecolor="none", markerscale=1.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(Lb.OUT / f"fig_wot_sameday_suppA3.{ext}", dpi=300)
    plt.close(fig)
    pd.concat(binned).to_csv(FIG / "supp_a3_binned_means.csv", index=False)
    Lb.log("figure", "written")


if __name__ == "__main__":
    main()
