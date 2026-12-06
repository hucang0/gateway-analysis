#!/usr/bin/env python
"""Analysis figure of the fate comparison by representation: per-arm MET-only F_iPSC log-OR, paired BMI - scVI
contrasts, day distribution. This working figure is not the paper figure; out/figure_source.csv is read by Extended
Data Fig. 10 a-f (supplement/figures/figS7_scvi_vs_bmiscvi.py).

    python figure.py     -> out/fig_fate_bmi_vs_scvi.{png,pdf}, out/figure_source.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BMI, SCVI = "#2a78d6", "#eb6834"  # blue/orange pair, distinguishable on a white background
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
ARM_LAB = {"bmi": "BMI-scVI", "scVI_seed0": "scVI seed 0", "scVI_seed1": "scVI seed 1", "scVI_seed2": "scVI seed 2"}
LS = {"scVI_seed0": "--", "scVI_seed1": ":", "scVI_seed2": "-."}

arm = pd.read_csv(C.OUT / "a1_met_only_by_arm.csv")
con = pd.read_csv(C.OUT / "contrasts.csv")
days = pd.read_csv(C.OUT / "day_distribution.csv")
src = []


def interval(ax, y, est, lo, hi, color, xlim, marker="o", filled=True, label=None):
    """Horizontal interval [lo, hi] with point estimate at height y, clipped to xlim (arrows mark clipped ends)."""
    a, b = xlim
    lo_c, hi_c = max(lo, a) if np.isfinite(lo) else a, min(hi, b) if np.isfinite(hi) else b
    ax.plot([lo_c, hi_c], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    if not np.isfinite(hi) or hi > b:
        ax.plot([b], [y], marker=">", color=color, ms=5, zorder=3, clip_on=False)
    if not np.isfinite(lo) or lo < a:
        ax.plot([a], [y], marker="<", color=color, ms=5, zorder=3, clip_on=False)
    if np.isfinite(est):
        ax.plot([min(max(est, a), b)], [y], marker=marker, ms=6.5, mfc=color if filled else "white", mec=color,
                mew=1.6, zorder=4, label=label)


fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.6), gridspec_kw={"width_ratios": [1.05, 1.05, 1.1]})
for r, cond in enumerate(C.CONDS):
    # ---- a: per-arm log-OR
    ax = axes[r, 0]
    xl = (-0.5, 4.6)
    for i, a in enumerate(C.ARMS):
        y0 = len(C.ARMS) - 1 - i
        for var, dy, filled in (("gate1", 0.14, True), ("topN", -0.14, False)):
            row = arm[(arm.condition == cond) & (arm.variant == var) & (arm.pool == "own") & (arm.arm == a)].iloc[0]
            col = BMI if a == "bmi" else SCVI
            if row.n_sets == 0 or pd.isna(row.mh_log_or):
                ax.text(xl[0] + 0.1, y0 + dy, "Gate 1 set has no MET-labelled member", va="center", fontsize=6.5, color=INK2)
            else:
                interval(ax, y0 + dy, row.mh_log_or, row.mh_log_or_lo, row.mh_log_or_hi, col, xl, filled=filled)
                ax.text(xl[1] + 0.2, y0 + dy, f"n={int(row.n_sets)}", va="center", fontsize=6.5, color=INK2)
            src.append({"panel": "a", "condition": cond, "arm": a, "variant": var, "n": row.n_sets, "est": row.mh_log_or,
                        "lo": row.mh_log_or_lo, "hi": row.mh_log_or_hi})
    ax.set_yticks(range(len(C.ARMS)))
    ax.set_yticklabels([ARM_LAB[a] for a in C.ARMS[::-1]])
    ax.set_xlim(xl[0], xl[1] + 1.1)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_ylim(-0.5, len(C.ARMS) - 0.5)
    if r == 0:
        ax.legend(handles=[Line2D([], [], color=INK2, lw=2, marker="o", ms=6, mfc=INK2, mec=INK2, label="Gate 1 set"),
                           Line2D([], [], color=INK2, lw=2, marker="o", ms=6, mfc="white", mec=INK2, label="top-N by s (N = BMI set size)")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5, frameon=False, ncol=2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("log-OR, top-decile F$_{iPSC}$ (MET-labelled members vs matched MET)")
    ax.set_title(f"{'a' if r == 0 else 'd'}  WOT {cond}: enrichment per arm", loc="left", fontsize=9, color=INK)
    # ---- b: paired contrasts
    ax = axes[r, 1]
    xl = (-3.5, 3.5)
    styles = (("gate1", "all", "o", True, 0.2, "Gate 1 sets (primary)"),
              ("topN", "all", "o", False, 0.0, f"top-N by s (N = BMI set size)"),
              ("gate1", "library_common", "D", False, -0.2, "Gate 1, shared libraries only"))
    for j, s in enumerate(C.SCVI):
        y0 = len(C.SCVI) - 1 - j
        for var, sup, mk, filled, dy, lab in styles:
            row = con[(con.condition == cond) & (con.variant == var) & (con.pool == "own") & (con.support == sup) &
                      (con.scvi_seed == s)].iloc[0]
            if not row.estimable:
                ax.text(xl[0] + 0.1, y0 + dy, "not estimable (0 MET-labelled members)", va="center", fontsize=6.5, color=INK2)
            else:
                interval(ax, y0 + dy, row.delta, row.delta_lo, row.delta_hi, INK if var == "gate1" and sup == "all" else INK2,
                         xl, marker=mk, filled=filled, label=lab if j == 0 else None)
            src.append({"panel": "b", "condition": cond, "arm": s, "variant": f"{var}|{sup}", "n": f"{row.n_bmi}/{row.n_scvi}",
                        "est": row.delta, "lo": row.delta_lo, "hi": row.delta_hi})
    v = con[(con.condition == cond) & (con.variant == "gate1") & (con.pool == "own") & (con.support == "all")].verdict_condition.iloc[0]
    ax.set_yticks(range(len(C.SCVI)))
    ax.set_yticklabels([f"BMI − {ARM_LAB[s]}" for s in C.SCVI[::-1]])
    ax.set_xlim(*xl)
    ax.set_ylim(-0.5, len(C.SCVI) - 0.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("Δ log-OR, paired bootstrap 95% CI")
    ax.set_title(f"{'b' if r == 0 else 'e'}  primary verdict: {v}", loc="left", fontsize=9, color=INK)
    if r == 0:
        ax.legend(handles=[Line2D([], [], color=INK, lw=2, marker="o", ms=6, mfc=INK, mec=INK, label="Gate 1 sets (primary)"),
                           Line2D([], [], color=INK2, lw=2, marker="o", ms=6, mfc="white", mec=INK2, label="top-N by s (secondary)"),
                           Line2D([], [], color=INK2, lw=2, marker="D", ms=5, mfc="white", mec=INK2,
                                  label="Gate 1, shared libraries only (sensitivity)")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5, frameon=False, ncol=1)
    # ---- c: day distribution of MET-labelled matched members (interface-test sets)
    ax = axes[r, 2]
    for a in C.ARMS:
        d = days[(days.condition == cond) & (days.variant == "gate1") & (days.arm == a)].sort_values("day")
        if d.empty:
            continue
        frac = d.n_MET_matched / d.n_MET_matched.sum()
        ax.plot(d.day, frac, color=BMI if a == "bmi" else SCVI, ls="-" if a == "bmi" else LS[a], lw=2 if a == "bmi" else 1.5,
                marker="o", ms=3.5, label=f"{ARM_LAB[a]} (n={int(d.n_MET_matched.sum())})")
        for dd, ff, nn in zip(d.day, frac, d.n_MET_matched):
            src.append({"panel": "c", "condition": cond, "arm": a, "variant": "gate1", "day": dd, "n": nn, "est": ff})
    ax.set_xlabel("day")
    ax.set_ylabel("share of matched MET-labelled members")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.set_title(f"{'c' if r == 0 else 'f'}  where the Gate 1 members sit", loc="left", fontsize=9, color=INK)
fig.tight_layout(h_pad=2.6, w_pad=1.2)
for ext in ("png", "pdf"):
    fig.savefig(C.OUT / f"fig_fate_bmi_vs_scvi.{ext}", dpi=200, facecolor="white")
pd.DataFrame(src).to_csv(C.OUT / "figure_source.csv", index=False)
C.log("figure", "done")
