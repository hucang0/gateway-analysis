"""Extended Data Fig. 10 (file name figS7): all-atlas comparison of standard scVI and BMI-scVI (Supplementary
Note 3).

Stored inputs only; paths relative to work_dir:
(a)-(f) WOT fate panels (serum a-c, 2i/LIF d-f), from representations/fate_by_representation/:
  (a,d) log-OR of top-decile F_iPSC, MET-labelled gateway cells vs same-library matched MET   fate_by_representation/out/figure_source.csv
  (b,e) paired differences BMI-scVI minus each scVI seed                                        fate_by_representation/out/figure_source.csv
  (c,f) day distribution of matched MET-labelled interface-test members                         fate_by_representation/out/day_distribution.csv
(g)-(l) all-atlas comparison (full-depth BMI-scVI vs scVI seeds 0-2), from representations/scvi_vs_bmiscvi/:
  (g) contact ratio per boundary and three-level call                                           scvi_vs_bmiscvi/per_boundary.csv
  (h) agreement of the interface test and localization calls                                    scvi_vs_bmiscvi/agreement_summary.csv
  (i) gateway-set Jaccard, BMI-scVI vs scVI and scVI seed vs seed                               scvi_vs_bmiscvi/jaccard_long.csv
  (j) WOT gateway-set sizes                                                                     scvi_vs_bmiscvi/per_boundary.csv
  (k) gastrulation held-out replication with either representation                              scvi_vs_bmiscvi/gate2/gastrulation_replication_bmi_vs_scvi.csv
  (l) recovery of BMI-scVI-selected bell genes with scVI-selected cells                         scvi_vs_bmiscvi/gate2/list_comparison.csv
The table of panel (k) joins the scVI and BMI-scVI replication runs; the join step was not scripted
(analysis/README.md, "Not included"). In the stored tables variant "gate1" is the gateway set of the interface
test and "topN" the size-matched set of the top N cells by smoothed gateway score.
A few caption values are written to the panel sources as fixed text from the run summaries of the analyses (the
geometric-mean contact-ratio ratio in (g), the serum Jaccard in (l) and the top-N sizes in (a,d)).

Writes <figures_dir>/supp/figS7_scvi_vs_bmiscvi.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S7_panel_sources.csv.
Run: python analysis/supplement/figures/figS7_scvi_vs_bmiscvi.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import ast
import csv

import numpy as np
import pandas as pd

from supp_style import *  # noqa: F401,F403

# F_iPSC set as in the main figures: Arial, italic F, subscript iPSC at >= 6 pt (0.93 x a 6.5-pt label);
# mathtext needs Arial installed
import matplotlib as _mpl  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.93
_mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                      "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial"})
FIPSC = r"$\mathit{F}_{\mathrm{iPSC}}$"

P4B = P.out("fate_by_representation") / "out"
P4 = P.out("scvi_vs_bmiscvi")
R4B = "fate_by_representation/out/"
R4 = "scvi_vs_bmiscvi/"
ARMS = [("bmi", "BMI-scVI"), ("scVI_seed0", "scVI seed 0"), ("scVI_seed1", "scVI seed 1"), ("scVI_seed2", "scVI seed 2")]
# method identity colours (style.M_*); scVI seeds share the scVI colour (told apart by rows / line style)
ACOL = {"bmi": M_BMI, "scVI_seed0": M_SCVI, "scVI_seed1": M_SCVI, "scVI_seed2": M_SCVI}
rows_src = []


def src(panel, quantity, value, file, field, note=""):
    rows_src.append(dict(figure="S7", panel=panel, quantity=quantity,
                         value=(f"{value:.4f}" if isinstance(value, (float, np.floating)) else value),
                         source_file=file, source_field=field, note=note))


def label(ax, s, x=0.0, y=1.02, ha="left", **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS, color=INK, ha=ha, va="bottom", **kw)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ci_line(ax, y, lo, hi, est, color, xlim, marker="o", filled=True, s=12, lw=0.8):
    """Estimate with a CI line clipped to xlim; an arrow marks a limit that is infinite or beyond the axis."""
    a, b = (xlim[0] if not np.isfinite(lo) else lo), (xlim[1] if not np.isfinite(hi) else hi)
    ax.plot([max(a, xlim[0]), min(b, xlim[1])], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=2)
    if not np.isfinite(hi) or hi > xlim[1]:
        ax.annotate("", xy=(xlim[1], y), xytext=(xlim[1] - 0.04 * (xlim[1] - xlim[0]), y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=5), zorder=2)
    if not np.isfinite(lo) or lo < xlim[0]:
        ax.annotate("", xy=(xlim[0], y), xytext=(xlim[0] + 0.04 * (xlim[1] - xlim[0]), y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=5), zorder=2)
    ax.scatter([est], [y], s=s, marker=marker, color=color if filled else SURF, edgecolor=color, linewidth=0.8,
               zorder=3)


# ---------------------------------------------------------------- (a,d)
def panel_lor(fig, cond, y0, let):
    """(a, d) Mantel-Haenszel log-OR of top-decile F_iPSC, MET-labelled members vs same-library matched MET cells,
    for BMI-scVI and scVI seeds 0-2: gateway set (filled) and size-matched top-N set (open)."""
    letter(fig, 0, y0 - 6, let)
    fsrc = pd.read_csv(P4B / "figure_source.csv")
    f = fsrc[(fsrc.panel == "a") & (fsrc.condition == cond)]
    ax = ax_mm(fig, 22, y0, 42, 26)
    xlim = (0, 4.5)
    for i, (arm, name) in enumerate(ARMS):
        for var, dy, filled in [("gate1", 0.17, True), ("topN", -0.17, False)]:
            r = f[(f.arm == arm) & (f.variant == var)].iloc[0]
            y = -i + dy
            if not np.isfinite(r.est):
                ax.text(0.15, y, "no MET-labeled member", fontsize=FS_SMALL, color=INK2, va="center")
                src(let, f"{cond} {arm} {var}: log-OR not estimable", "n = 0", R4B + "figure_source.csv",
                    f"panel=a, condition={cond}, arm={arm}, variant={var}")
                continue
            ci_line(ax, y, r.lo, r.hi, r.est, ACOL[arm], xlim, filled=filled, s=11)   # n: caption
            src(let, f"{cond} {arm} {var}: MH log-OR [bootstrap 95% CI], n matched MET-labeled members",
                f"{r.est:.2f} [{r.lo:.2f}, {r.hi:.2f}]; n = {int(r.n)}", R4B + "figure_source.csv",
                f"panel=a, condition={cond}, arm={arm}, variant={var}; est, lo, hi, n")
    ax.axvline(0, color=INK2, lw=0.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(-len(ARMS) + 0.5, 0.55)
    ax.set_yticks([-i for i in range(len(ARMS))])
    ax.set_yticklabels([n for _, n in ARMS])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xgrid(ax)
    ax.set_xticks([0, 1, 2, 3, 4])
    label(ax, f"{'Serum' if cond == 'serum' else '2i/LIF'}: top-decile " + FIPSC, x=0.5, ha="center")
    ax.set_xlabel("log OR vs matched MET", labelpad=1)


# ---------------------------------------------------------------- (b,e)
def panel_diff(fig, cond, y0, let):
    """(b, e) Paired bootstrap contrasts BMI-scVI minus each scVI seed: gateway sets (filled circles), top-N sets
    (open circles), gateway sets restricted to libraries shared by both arms (open diamonds)."""
    letter(fig, 69, y0 - 6, let)
    fsrc = pd.read_csv(P4B / "figure_source.csv")
    f = fsrc[(fsrc.panel == "b") & (fsrc.condition == cond)]
    ax = ax_mm(fig, 97, y0, 34, 26)
    xlim = (-3.5, 3.5)
    seeds = ARMS[1:]
    for i, (arm, name) in enumerate(seeds):
        for var, dy, mk, filled in [("gate1|all", 0.25, "o", True), ("topN|all", 0.0, "o", False),
                                    ("gate1|library_common", -0.25, "D", False)]:
            r = f[(f.arm == arm) & (f.variant == var)].iloc[0]
            y = -i + dy
            if not np.isfinite(r.est):
                if var == "gate1|all":
                    ax.text(-3.3, y, "not estimable", fontsize=FS_SMALL, color=INK2, va="center")
                src(let, f"{cond} BMI-scVI minus {arm}, {var}: not estimable", f"n = {r.n}", R4B + "figure_source.csv",
                    f"panel=b, condition={cond}, arm={arm}, variant={var}")
                continue
            ci_line(ax, y, r.lo, r.hi, r.est, INK, xlim, marker=mk, filled=filled, s=10 if mk == "o" else 8)
            src(let, f"{cond} BMI-scVI minus {arm}, {var}: delta log-OR [paired bootstrap 95% CI] (n BMI/scVI)",
                f"{r.est:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] ({r.n})", R4B + "figure_source.csv",
                f"panel=b, condition={cond}, arm={arm}, variant={var}; est, lo, hi")
    ax.axvline(0, color=INK2, lw=0.5)
    ax.set_xlim(*xlim)
    ax.set_ylim(-len(seeds) + 0.5, 0.6)
    ax.set_yticks([-i for i in range(len(seeds))])
    ax.set_yticklabels([f"minus seed {a[-1]}" for a, _ in seeds])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xgrid(ax)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    label(ax, "BMI-scVI minus scVI", x=0.5, ha="center")
    ax.set_xlabel("Δ log OR", labelpad=1)


# ---------------------------------------------------------------- (c,f)
def panel_days(fig, cond, y0, let):
    """(c, f) Day distribution of the matched MET-labelled gateway-set members per representation (shaded: days
    10-10.5)."""
    letter(fig, 136, y0 - 6, let)
    d = pd.read_csv(P4B / "day_distribution.csv")
    d = d[(d.condition == cond) & (d.variant == "gate1")]
    ax = ax_mm(fig, 145, y0, 33, 26)
    ax.axvspan(9.875, 10.625, color=NEUTRAL, lw=0, zorder=0)
    styles = {"scVI_seed0": (0, (3, 1.5)), "scVI_seed1": (0, (1, 1.2)), "scVI_seed2": (0, (4, 1, 1, 1))}
    for arm, name in ARMS:
        a = d[d.arm == arm].sort_values("day")
        if a.empty:
            continue
        n = a.n_MET_matched.sum()
        share = a.n_MET_matched / n
        ax.plot(a.day, share, color=ACOL[arm], lw=1.1 if arm == "bmi" else 0.7, ls="-" if arm == "bmi" else styles[arm],
                marker="o", ms=1.6, zorder=3 if arm == "bmi" else 2)
        s1010 = a[a.day.isin([10.0, 10.5])].n_MET_matched.sum() / n
        early = a[a.day < 9.5].n_MET_matched.sum() / n
        src(let, f"{cond} {arm}: matched MET-labeled Gate 1 members (n); share at days 10-10.5; share before day 9.5",
            f"{n}; {s1010:.2f}; {early:.2f}", R4B + "day_distribution.csv",
            f"condition={cond}, variant=gate1, arm={arm}; n_MET_matched by day")
    ax.set_xlim(4.5, 14)
    ax.set_xticks([5, 7, 9, 11, 13])
    ax.set_ylim(0, None)
    ygrid(ax)
    ax.set_xlabel("Day", labelpad=1)
    ax.set_ylabel("Share of members", labelpad=1)
    label(ax, "Matched MET-labeled members", x=0.5, ha="center")


def legend_af(fig, y):
    """Legend strip shared by panels (a)-(f)."""
    lg = ax_mm(fig, 2, y, 176, 3.5)
    lg.axis("off")
    items = [("o", True, INK, "Gateway set"), ("o", False, INK, "top N by smoothed score"),
             ("D", False, INK, "Gateway set, shared libraries")]
    x = 0.0
    for mk, filled, c, t in items:
        lg.scatter([x + 0.008], [0.5], s=9, marker=mk, color=c if filled else SURF, edgecolor=c, lw=0.8)
        lg.text(x + 0.018, 0.5, t, fontsize=FS_SMALL, va="center", color=INK)
        x += 0.03 + 0.0058 * len(t)
    lg.plot([x, x + 0.025], [0.5, 0.5], color=M_BMI, lw=1.1)
    lg.text(x + 0.03, 0.5, "BMI-scVI", fontsize=FS_SMALL, va="center", color=INK)
    x += 0.09
    lg.plot([x, x + 0.025], [0.5, 0.5], color=M_SCVI, lw=0.8, ls=(0, (3, 1.5)))
    lg.text(x + 0.03, 0.5, "scVI seeds 0, 1, 2", fontsize=FS_SMALL, va="center", color=INK)
    x += 0.145
    lg.add_patch(__import__("matplotlib").patches.Rectangle((x, 0.15), 0.02, 0.7, color=NEUTRAL, lw=0))
    lg.text(x + 0.025, 0.5, "days 10–10.5", fontsize=FS_SMALL, va="center", color=INK)
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)


# ---------------------------------------------------------------- (g)
CALL_COL = {"interface": BLUE, "broad overlap zone": INK2, "no interface": OTHER}


def panel_g(fig, y0):
    """(g) Contact ratio per boundary, BMI-scVI (x) vs mean of the scVI seeds (y; line = seed range); colour =
    three-level call under BMI-scVI, open when the scVI majority call differs."""
    letter(fig, 0, y0 - 6, "g")
    p = pd.read_csv(P4 / "per_boundary.csv")
    ax = ax_mm(fig, 12, y0, 28, 26)
    lim = (0.006, 5)
    ax.plot(lim, lim, color=BASE, lw=0.6, zorder=1)
    for _, r in p.iterrows():
        sc = np.array([r.s0_ratio, r.s1_ratio, r.s2_ratio])
        gm = float(np.mean(sc))
        ax.plot([r.bmi_ratio] * 2, [sc.min(), sc.max()], color=INK2, lw=0.5, zorder=2)
        agree = bool(r.call3_robust)
        c = CALL_COL[r.bmi_call3]
        ax.scatter([r.bmi_ratio], [gm], s=11, color=c if agree else SURF, edgecolor=c if r.bmi_call3 != "no interface"
                   else MUTED, lw=0.8, zorder=3)
        src("g", f"{r.dataset} {r.pair}: contact ratio BMI-scVI; scVI seeds 0/1/2; BMI call; scVI majority call",
            f"{r.bmi_ratio:.3f}; {r.s0_ratio:.3f}/{r.s1_ratio:.3f}/{r.s2_ratio:.3f}; {r.bmi_call3}; "
            f"{r.scvi_majority_call3}", R4 + "per_boundary.csv",
            "bmi_ratio, s0_ratio, s1_ratio, s2_ratio, bmi_call3, scvi_majority_call3, call3_robust")
    n_larger = int((p[["s0_ratio", "s1_ratio", "s2_ratio"]].mean(1) > p.bmi_ratio).sum())
    assert n_larger == 24
    src("g", "boundaries with larger scVI contact ratio (mean of seeds)", f"{n_larger}/27", R4 + "per_boundary.csv",
        "count of mean(s0_ratio, s1_ratio, s2_ratio) > bmi_ratio")
    src("g", "geometric mean of per-boundary scVI/BMI contact-ratio ratios [95% CI]", "1.50 [1.26, 1.78]",
        "scvi_vs_bmiscvi (run summary)", "gateway cells: scVI/BMI-scVI contact-ratio ratios")
    for ds, txt, dx, dy in [("wot_serum", "WOT serum", 1.3, 1.9), ("wot_2i", "WOT 2i/LIF", 1.35, 0.62)]:
        r = p[p.dataset == ds].iloc[0]
        ax.text(r.bmi_ratio * dx, np.mean([r.s0_ratio, r.s1_ratio, r.s2_ratio]) * dy, txt, fontsize=FS_SMALL,
                color=INK2, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xticks([0.01, 0.1, 1])
    ax.set_xticklabels(["0.01", "0.1", "1"])
    ax.set_yticks([0.01, 0.1, 1])
    ax.set_yticklabels(["0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_xlabel("BMI-scVI contact ratio", labelpad=1)
    ax.set_ylabel("scVI contact ratio", labelpad=1)
    label(ax, "27 boundaries", x=0.5, ha="center")


# ---------------------------------------------------------------- (h)
def panel_h(fig, y0):
    """(h) Share of boundaries where the scVI majority call equals the BMI-scVI call (interface test; localization
    under the primary rule and at fixed resolutions 0.5 and 2.0), stored Wilson 95% CIs."""
    letter(fig, 45, y0 - 6, "h")
    a = pd.read_csv(P4 / "agreement_summary.csv")
    want = [("Gate 1 call robust (scVI majority = BMI), 27 boundaries", "Interface call"),
            ("three-level call robust, 23 family boundaries", "Localization"),
            ("three-level call robust at fixed resolution 0.5, family boundaries", "Loc., res. 0.5"),
            ("three-level call robust at fixed resolution 2.0, family boundaries", "Loc., res. 2.0")]
    ax = ax_mm(fig, 67, y0, 20, 26)
    for i, (m, name) in enumerate(want):
        r = a[a.metric == m].iloc[0]
        lo, hi = ast.literal_eval(r.ci)
        ax.barh(-i, r.frac, height=0.6, color=OTHER, zorder=2)   # agreement: neutral (not one method); k/n: caption
        ax.plot([lo, hi], [-i, -i], color=INK, lw=0.8, zorder=3)
        src("h", f"agreement: {name} (k/n, fraction [Wilson 95% CI])", f"{int(r.k)}/{int(r.n)} = {r.frac:.2f} "
            f"[{lo:.2f}, {hi:.2f}]", R4 + "agreement_summary.csv", f"metric = '{m}'")
    ax.set_yticks([-i for i in range(len(want))])
    ax.set_yticklabels([n for _, n in want])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1])
    ax.set_ylim(-len(want) + 0.5, 0.5)
    ax.spines["left"].set_visible(False)
    xgrid(ax)
    ax.set_xlabel("Same call (scVI majority)", labelpad=1)
    label(ax, "Agreement", x=0.5, ha="center")


# ---------------------------------------------------------------- (i)
def panel_i(fig, y0):
    """(i) Gateway-set Jaccard, BMI-scVI vs each scVI seed and scVI seed vs seed (pairs with both sets non-empty;
    black = WOT)."""
    letter(fig, 96, y0 - 6, "i")
    j = pd.read_csv(P4 / "jaccard_long.csv")
    g = j[(j.kind == "gateway") & (j.n1 > 0) & (j.n2 > 0)]
    groups = [(g[g.rep1 == "bmi"], "BMI vs\nscVI"), (g[g.rep1 != "bmi"], "scVI vs\nscVI")]
    ax = ax_mm(fig, 106, y0, 18, 26)
    rng = np.random.default_rng(1)
    for i, (d, name) in enumerate(groups):
        wot = d.dataset.str.startswith("wot")
        xx = i + rng.uniform(-0.2, 0.2, len(d))
        ax.scatter(xx[~wot.values], d.jaccard[~wot.values], s=3, color=MUTED, lw=0, zorder=3)
        ax.scatter(xx[wot.values], d.jaccard[wot.values], s=6, color=INK, lw=0, zorder=4)
        med = d.jaccard.median()
        q1, q3 = d.jaccard.quantile([0.25, 0.75])
        ax.plot([i - 0.32, i + 0.32], [med, med], color=INK, lw=1.0, zorder=5)
        src("i", f"gateway Jaccard, {name.replace(chr(10), ' ')}: n pairs, median (IQR)",
            f"{len(d)}; {med:.2f} ({q1:.2f}-{q3:.2f})", R4 + "jaccard_long.csv",
            "kind=gateway, both sets non-empty; rep1 = bmi vs scVI-seed pairs")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([n for _, n in groups])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ygrid(ax)
    ax.set_ylabel("Gateway-set Jaccard", labelpad=1)
    ax.scatter([0.58], [1.06], s=6, color=INK, lw=0, transform=ax.transAxes, clip_on=False)
    ax.text(0.64, 1.06, "WOT", transform=ax.transAxes, ha="left", va="center", fontsize=FS_SMALL, color=INK)


# ---------------------------------------------------------------- (j)
def panel_j(fig, y0):
    """(j) WOT MET-iPSC full-depth gateway-set sizes, BMI-scVI and scVI seeds 0-2 (s0-s2)."""
    letter(fig, 128, y0 - 6, "j")
    p = pd.read_csv(P4 / "per_boundary.csv")
    ax = ax_mm(fig, 140, y0, 38, 26)
    for i, (ds, name) in enumerate([("wot_serum", "Serum"), ("wot_2i", "2i/LIF")]):
        r = p[p.dataset == ds].iloc[0]
        vals = [("bmi", r.bmi_n_gateway), ("s0", r.s0_n_gateway), ("s1", r.s1_n_gateway), ("s2", r.s2_n_gateway)]
        for k, (arm, v) in enumerate(vals):
            x = i * 5.2 + k
            ax.bar(x, v, width=0.75, color=M_BMI if arm == "bmi" else M_SCVI, zorder=2)
            if arm == "bmi":   # only the BMI-scVI set sizes as direct labels; the scVI sizes are in the caption
                ax.text(x, v * 1.12, f"{int(v):,}", ha="center", va="bottom", fontsize=FS_SMALL, color=INK)
            src("j", f"WOT {name} gateway cells (frozen full-depth set), {arm}", int(v), R4 + "per_boundary.csv",
                f"dataset={ds}; {'bmi' if arm == 'bmi' else arm}_n_gateway")
        ax.text(i * 5.2 + 1.5, 0.97, name, ha="center", va="top", fontsize=FS, color=INK,
                transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_ylim(5, 6e4)
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels(["10", "100", "1,000"])
    ax.minorticks_off()
    xt = [i * 5.2 + k for i in range(2) for k in range(4)]
    ax.set_xticks(xt)
    ax.set_xticklabels(["BMI", "s0", "s1", "s2"] * 2)
    ax.tick_params(axis="x", length=0)
    ygrid(ax)
    ax.set_ylabel("Gateway cells", labelpad=1)
    label(ax, "WOT MET–iPSC gateway sets", x=0.5, ha="center")


# ---------------------------------------------------------------- (k)
def panel_k(fig, y0):
    """(k) Share of discovery bell genes replicated in the held-out embryo pools with BMI-scVI- or scVI-selected
    cells (Wilson 95% CIs; tick = 99th percentile of 1,000 expression-matched gene sets)."""
    letter(fig, 0, y0 - 6, "k")
    g = pd.read_csv(P4 / "gate2/gastrulation_replication_bmi_vs_scvi.csv")
    names = {"HAE_MIX": "Haem.–mixed meso.", "PAR_SOM": "Paraxial–somitic", "FMH_NC": "FMH–neural crest",
             "APS_DE": "APS–def. endoderm"}
    ax = ax_mm(fig, 30, y0, 54, 22)
    for i, b in enumerate(["HAE_MIX", "PAR_SOM", "FMH_NC", "APS_DE"]):
        r = g[g.boundary == b].iloc[0]
        for arm, dy, c in [("bmi", 0.17, M_BMI), ("scvi", -0.17, M_SCVI)]:
            k, n = map(int, r[arm].split("/"))
            lo, hi = ast.literal_eval(r[f"{arm}_ci"])
            y = -i + dy
            ax.plot([lo, hi], [y, y], color=c, lw=0.8, zorder=2)
            ax.scatter([k / n], [y], s=11, color=c, lw=0, zorder=3)
            # null 99th percentile: neutral tick on the arm's row (k/n in the caption)
            ax.plot([r[f"{arm}_null_q99"]] * 2, [y - 0.13, y + 0.13], color=INK2, lw=1.2, alpha=0.6, zorder=2)
            src("k", f"gastrulation {b}, {arm}: confirmed/frozen bell genes, rate [Wilson 95% CI]; null q99",
                f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]; {r[f'{arm}_null_q99']:.2f}",
                R4 + "gate2/gastrulation_replication_bmi_vs_scvi.csv", f"boundary={b}; {arm}, {arm}_ci, {arm}_null_q99")
        src("k", f"gastrulation {b}: scVI minus BMI-scVI rate [Newcombe 95% CI]",
            f"{r['diff']:+.2f} [{r.diff_lo:+.2f}, {r.diff_hi:+.2f}]", R4 + "gate2/gastrulation_replication_bmi_vs_scvi.csv",
            f"boundary={b}; diff, diff_lo, diff_hi")
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1])
    ax.set_ylim(-3.5, 0.5)
    ax.set_yticks([0, -1, -2, -3])
    ax.set_yticklabels([names[b] for b in ["HAE_MIX", "PAR_SOM", "FMH_NC", "APS_DE"]])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xgrid(ax)
    ax.set_xlabel("Bell genes replicated in held-out embryo pools", labelpad=1)
    label(ax, "Gastrulation held-out replication", x=0.5, ha="center")


# ---------------------------------------------------------------- (l)
def panel_l(fig, y0):
    """(l) Share of BMI-scVI bell genes recovered with scVI-selected cells in the same unit (circle: scVI seed 42,
    Wilson 95% CI; triangles: seeds 0-2; grey bar: min-max recovery between scVI seeds)."""
    letter(fig, 96, y0 - 6, "l")
    lc = pd.read_csv(P4 / "gate2/list_comparison.csv")
    rowsdef = [("wot_serum_train", "MET|IPS", "WOT serum (count split)"),
               ("pancreas_train", "Pre-endocrine|Alpha", "Pre-endocrine–Alpha (split)"),
               ("pancreas_train", "Pre-endocrine|Beta", "Pre-endocrine–Beta (split)"),
               ("gastrulation_disc", "Haematoendothelial progenitors|Mixed mesoderm", "Haem.–mixed meso. (disc.)")]
    ax = ax_mm(fig, 136, y0, 38, 22)
    for i, (unit, pair, name) in enumerate(rowsdef):
        d = lc[(lc.unit == unit) & (lc.pair == pair)]
        r = d[(d.comparison == "BMI vs scVI") & (d.seed.astype(str) == "42")].iloc[0]
        k, n = int(r.n_bell_both), int(r.n_bell_ref)
        lo, hi = wilson(k, n)
        ax.plot([lo, hi], [-i, -i], color=M_SCVI, lw=0.8, zorder=2)
        ax.scatter([k / n], [-i], s=12, color=M_SCVI, lw=0, zorder=4)   # k/n in the caption
        src("l", f"{unit} {pair}: BMI-scVI bell genes recovered with scVI seed 42 cells [Wilson 95% CI]; "
            f"sign agreement (genes called in either run) [CI]; bell-valley switches",
            f"{k}/{n} [{lo:.2f}, {hi:.2f}]; {int(r.sign_agree)}/{int(r.n_union_called_tested_both)} = "
            f"{r.sign_agree_frac:.2f} {r.sign_agree_ci}; {int(r.n_opposite_calls)}",
            R4 + "gate2/list_comparison.csv", f"unit={unit}, pair={pair}, comparison='BMI vs scVI', seed=42")
        sec = d[(d.comparison == "BMI vs scVI") & (d.seed.astype(str) != "42")]
        ax.scatter(sec.bell_frac_ref_in_other, np.full(len(sec), -i - 0.22), s=5, marker="v", color=M_SCVI,
                   lw=0, alpha=0.7, zorder=3)
        ss = d[d.comparison == "scVI seed vs seed"]
        if len(ss):
            ax.plot([ss.bell_frac_ref_in_other.min(), ss.bell_frac_ref_in_other.max()], [-i + 0.25, -i + 0.25],
                    color=MUTED, lw=1.6, solid_capstyle="butt", zorder=2)
            src("l", f"{unit} {pair}: recovery between scVI seeds (min-max)",
                f"{ss.bell_frac_ref_in_other.min():.2f}-{ss.bell_frac_ref_in_other.max():.2f}",
                R4 + "gate2/list_comparison.csv", "comparison='scVI seed vs seed'; bell_frac_ref_in_other")
        if len(sec):
            src("l", f"{unit} {pair}: recovery with scVI seeds 0/1/2", "/".join(f"{v:.2f}" for v in
                                                                              sec.bell_frac_ref_in_other),
                R4 + "gate2/list_comparison.csv", "comparison='BMI vs scVI', seeds 0,1,2; bell_frac_ref_in_other")
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1])
    ax.set_ylim(-3.5, 0.5)
    ax.set_yticks([0, -1, -2, -3])
    ax.set_yticklabels([n for _, _, n in rowsdef])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xgrid(ax)
    ax.set_xlabel("BMI-scVI bell genes recovered", labelpad=1)
    label(ax, "Same-unit lists, scVI-selected cells", x=0.5, ha="center")


def legend_gl(fig, y):
    """Legend strips shared by panels (g)-(l)."""
    lg = ax_mm(fig, 2, y, 176, 3.5)
    lg.axis("off")
    lg.text(0.0, 0.5, "(g)", fontsize=FS_SMALL, va="center", color=INK2)
    x = 0.025
    for c, t, filled in [(BLUE, "interface", True), (INK2, "broad overlap zone", True), (MUTED, "no interface", True),
                         (INK2, "open, call differs with scVI", False)]:
        lg.scatter([x + 0.006], [0.5], s=9, color=c if filled else SURF, edgecolor=c, lw=0.8)
        lg.text(x + 0.014, 0.5, t, fontsize=FS_SMALL, va="center", color=INK)
        x += 0.03 + 0.0056 * len(t)
    lg.text(x + 0.03, 0.5, "(k,l)", fontsize=FS_SMALL, va="center", color=INK2)
    x += 0.06
    lg.scatter([x + 0.006], [0.5], s=9, color=M_BMI, lw=0)
    lg.text(x + 0.014, 0.5, "BMI-scVI", fontsize=FS_SMALL, va="center", color=INK)
    x += 0.07
    lg.scatter([x + 0.006], [0.5], s=9, color=M_SCVI, lw=0)
    lg.text(x + 0.014, 0.5, "scVI (l: seed 42)", fontsize=FS_SMALL, va="center", color=INK)
    x += 0.1
    lg.scatter([x + 0.006], [0.5], s=6, marker="v", color=M_SCVI, lw=0)
    lg.text(x + 0.014, 0.5, "seeds 0–2", fontsize=FS_SMALL, va="center", color=INK)
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg2 = ax_mm(fig, 2, y + 3.6, 176, 3.5)
    lg2.axis("off")
    x = 0.33
    lg2.plot([x, x + 0.02], [0.5, 0.5], color=MUTED, lw=1.6)
    lg2.text(x + 0.025, 0.5, "recovery between scVI seeds (min–max)", fontsize=FS_SMALL, va="center", color=INK)
    x += 0.27
    lg2.plot([x + 0.006, x + 0.006], [0.15, 0.85], color=INK2, lw=1.2, alpha=0.6)
    lg2.text(x + 0.014, 0.5, "expression-matched gene sets, 99th percentile", fontsize=FS_SMALL, va="center", color=INK)
    lg2.set_xlim(0, 1)
    lg2.set_ylim(0, 1)


def main():
    """Draw all panels, save the figure and write the panel sources."""
    fig = figure(175)
    for cond, y0, lets in [("serum", 7, "abc"), ("2i", 47, "def")]:
        panel_lor(fig, cond, y0, lets[0])
        panel_diff(fig, cond, y0, lets[1])
        panel_days(fig, cond, y0, lets[2])
    legend_af(fig, 80.5)
    panel_g(fig, 94)
    panel_h(fig, 94)
    panel_i(fig, 94)
    panel_j(fig, 94)
    panel_k(fig, 136.5)
    panel_l(fig, 136.5)
    legend_gl(fig, 167.2)
    save(fig, "figS7_scvi_vs_bmiscvi")
    src("l (caption)", "WOT serum: Jaccard of count-split gateway sets, BMI-scVI (81 cells) vs scVI seed 42 (84 cells)",
        "0.13", "scvi_vs_bmiscvi (run summary)", "WOT serum gene lists and Gate 1 table, seed 42")
    src("a,d (caption)", "N of the size-matched sets (BMI-scVI Gate 1 set size)", "66 serum; 243 2i/LIF",
        "fate_by_representation (run summary)", "size-matched sets (secondary)")
    with (PANEL_SOURCES / "S7_panel_sources.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_src[0]))
        w.writeheader()
        w.writerows(rows_src)
    print(len(rows_src), "panel-source rows")


if __name__ == "__main__":
    main()
