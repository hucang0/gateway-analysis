#!/usr/bin/env python
"""Fate advantage vs day-structured nulls, figure: per condition, null distributions (d, a, c) of the A1 log-OR,
real values marked. out/figure_source/strip_values.csv is a source of Extended Data Fig. 3 (drawn by
supplement/figures/figS2_specificity_nulls.py); the figure written here is a standalone check of the same values.
Panel titles and the legend name the count-split set (real_v2) after its training-fold latent and the full-depth set
(real_frozen) after the stored latent X_bmi_joint of the original embedding; the set sizes in the legend are fixed
text.

    nice python -B figure_daynull.py

Reads out/per_set.csv, out/comparison.csv. Writes out/fig_fate_vs_daynull.{png,pdf} and
out/figure_source/{strip_values,real_values,panel_annotations}.csv.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

STEP = P.out("fate_vs_daynull")
OUT = STEP / "out"
FIG = OUT / "figure_source"
FIG.mkdir(parents=True, exist_ok=True)

CONDS = (("serum", "Serum"), ("2i", "2i/LIF"))
ROWS = (("met_mh_log_or", "met_na", "MET-labelled members only\n(primary statistic)"),
        ("full_mh_log_or", "full_na", "All members\n(secondary)"),
        ("own_mh_log_or", "own_na", "Own-label controls\n(exploratory)"))
FAMS = (("d", "(d) within-day\nlabel permutation"), ("a", "(a) pseudo-\nboundaries"), ("c", "(c) remote\nsets"))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NULL_C = "#8a8984"
REAL_V2, REAL_FR = "#2a78d6", "#eb6834"

per = pd.read_csv(OUT / "per_set.csv", keep_default_na=False, na_values=[""])
per = per[per.exclusion == "members"]
comp = pd.read_csv(OUT / "comparison.csv", keep_default_na=False, na_values=["nan", "NaN"])

strip_rows, real_rows, ann_rows = [], [], []
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(len(ROWS), len(CONDS), figsize=(7.4, 9.0), sharex=False)
rng = np.random.default_rng(0)  # jitter, display only
for ri, (col, nacol, rlab) in enumerate(ROWS):
    for ci, (cond, clab) in enumerate(CONDS):
        ax = axes[ri, ci]
        sub = per[per.condition == cond]
        # per-set NA reasons are read as NaN when empty, so isna() marks the evaluable values
        reals = {f: sub.loc[sub.family == f, col].astype(float).iloc[0] if sub.loc[sub.family == f, nacol].isna().iloc[0]
                 else np.nan for f in ("real_v2", "real_frozen")}
        fin, xlabels = [], []
        for f, _ in FAMS:
            s = sub[sub.family == f]
            ok = s[nacol].isna()
            v = s.loc[ok, col].astype(float).to_numpy()
            fin += list(v[np.isfinite(v)])
        fin += [x for x in reals.values() if np.isfinite(x)]
        lo_, hi_ = (min(fin), max(fin)) if fin else (-1.0, 1.0)
        pad = 0.08 * (hi_ - lo_ if hi_ > lo_ else 1.0)
        ylo, yhi = lo_ - 2.5 * pad, hi_ + 2.5 * pad
        top_inf, bot_inf = hi_ + 1.5 * pad, lo_ - 1.5 * pad
        for xi, (f, flab) in enumerate(FAMS):
            s = sub[sub.family == f]
            ok = s[nacol].isna().to_numpy()
            v = s[col].astype(float).to_numpy()
            n_all, n_ok = len(s), int(ok.sum())
            vv = v[ok]
            jit = rng.uniform(-0.28, 0.28, vv.size)
            # infinite log-ORs (zero numerator or denominator of the Mantel-Haenszel estimate) are drawn as triangles at
            # the panel edge
            y = np.where(np.isposinf(vv), top_inf, np.where(np.isneginf(vv), bot_inf, vv))
            fin_m = np.isfinite(vv)
            ax.scatter(xi + jit[fin_m], y[fin_m], s=9 if n_ok > 200 else 14, color=NULL_C, alpha=0.45 if n_ok > 200 else 0.8,
                       linewidths=0, zorder=2)
            for msk, mk in ((np.isposinf(vv), "^"), (np.isneginf(vv), "v")):
                if msk.any():
                    ax.scatter(xi + jit[msk], y[msk], s=16, marker=mk, facecolors="none", edgecolors=NULL_C,
                               linewidths=0.7, zorder=2)
            if n_ok:
                q = comp[(comp.condition == cond) & (comp.statistic == col) & (comp.real_set == "real_v2") &
                         (comp.null_family == f)].iloc[0]
                q95 = float(q.null_q95)
                if np.isfinite(q95):
                    ax.plot([xi - 0.36, xi + 0.36], [q95, q95], color=INK2, lw=1.0, zorder=3)
            xlabels.append(f"{flab}\n{n_ok}/{n_all} non-NA")
            if n_ok == 0:
                ax.text(xi, (lo_ + hi_) / 2, "all NA\n(<10 matched)", ha="center", va="center", fontsize=6.5, color=INK2)
            for sid, val, isok, na in zip(s.set_id, v, ok, s[nacol].fillna("")):
                strip_rows.append({"statistic": col, "condition": cond, "family": f, "set_id": int(sid),
                                   "value": val if isok else np.nan, "na_reason": na, "plotted_y": (
                                       top_inf if np.isposinf(val) else bot_inf if np.isneginf(val) else val) if isok else np.nan})
            for rs in ("real_v2", "real_frozen"):
                q = comp[(comp.condition == cond) & (comp.statistic == col) & (comp.real_set == rs) & (comp.null_family == f)].iloc[0]
                ann_rows.append({"statistic": col, "condition": cond, "null_family": f, "real_set": rs,
                                 "real_value": q.real_value, "n_null": int(q.n_null), "n_null_nonNA": int(q.n_null_nonNA),
                                 "null_q95": q.null_q95, "p_empirical": q.p_empirical, "status": q.status})
        for rs, c_, ls in (("real_v2", REAL_V2, "-"), ("real_frozen", REAL_FR, "--")):
            x = reals[rs]
            if np.isfinite(x):
                ax.axhline(x, color=c_, lw=1.6, ls=ls, zorder=4)
            real_rows.append({"statistic": col, "condition": cond, "real_set": rs, "value": x})
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(ylo, yhi)
        ax.axhline(0, color=GRID, lw=0.8, zorder=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels(xlabels, fontsize=6.5)
        ax.tick_params(axis="x", labelbottom=True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if ci == 0:
            ax.set_ylabel(f"{rlab}\nlog-OR, top-decile F_iPSC", fontsize=7.5)
        q = comp[(comp.condition == cond) & (comp.statistic == col) & (comp.real_set == "real_v2") & (comp.null_family == "d")].iloc[0]
        qf = comp[(comp.condition == cond) & (comp.statistic == col) & (comp.real_set == "real_frozen") & (comp.null_family == "d")].iloc[0]
        dtxt = (f"{int(q.n_null_ge_real)}/{int(q.n_null_nonNA)} (d) nulls \u2265 real, p = {q.p_empirical:.3f}" if q.n_null_nonNA > 0
                else "vs (d): not evaluable (0 non-NA nulls)")
        ax.set_title(f"real: training-fold {q.real_value:.2f}, frozen {qf.real_value:.2f}; {dtxt}", fontsize=6.5, color=INK,
                     loc="left")
handles = [Line2D([], [], color=REAL_V2, lw=1.6, ls="-", label="real set, training-fold latent (81 / 423 cells; primary)"),
           Line2D([], [], color=REAL_FR, lw=1.6, ls="--", label="real set, frozen latent (66 / 243 cells)"),
           Line2D([], [], color=NULL_C, marker="o", ls="", ms=4, label="null set (one point each; n non-NA / n below)"),
           Line2D([], [], color=INK2, lw=1.0, label="95th percentile of the null (non-NA sets)"),
           Line2D([], [], color=NULL_C, marker="^", mfc="none", ls="", ms=4, label="+\u221e / \u2212\u221e (\u25b2 / \u25bc), plotted at the panel edge")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 0.97), h_pad=1.6)
for ci, (_, clab) in enumerate(CONDS):
    bb = axes[0, ci].get_position()
    fig.text((bb.x0 + bb.x1) / 2, 0.985, clab, ha="center", va="top", fontsize=10, fontweight="bold", color=INK)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_fate_vs_daynull.{ext}", dpi=200)
pd.DataFrame(strip_rows).to_csv(FIG / "strip_values.csv", index=False)
pd.DataFrame(real_rows).to_csv(FIG / "real_values.csv", index=False)
pd.DataFrame(ann_rows).to_csv(FIG / "panel_annotations.csv", index=False)
print("figure written")
