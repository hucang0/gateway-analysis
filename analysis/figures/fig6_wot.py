"""Fig. 5: independent evidence for the WOT gateway population.

Inputs under <work_dir>:
(a) same-library fate, full-depth sets               wot_sameday/out/figure_source/main_panels_matched_subsets.csv
                                                      + out/a1_fipsc.csv (MH log-OR, bootstrap CI)
(b) held-out pluripotency score, count-split sets    same figure-source table (panel b rows) + out/a2_pluripotency.csv
(c) 5-fold cross-validated classifier (nested), count-split sets
                                                      heldout/wot_classifier/out/nested_{serum,2i}.json and .jsonl
                                                      (real boundary and 100 null sets)
(d) original top-percentile sets vs 1:5 day+lineage-matched controls
                                                      transport_maps/results/matched_controls_serum_hist.csv,
                                                      matched_controls_2i_new.csv (row "1:5 random")
Outputs: <figures_dir>/fig6_wot_evidence.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig6_values.csv. Run: python analysis/figures/fig6_wot.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import json

import numpy as np
import pandas as pd

import style as S

# F_iPSC set as in the other WOT figures: Arial, italic F, subscript iPSC at >= 6 pt (0.93 x a 6.5-pt label;
# SHRINK_FACTOR is a private matplotlib setting)
import matplotlib as _mpl  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.93
_mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                      "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial"})
FIPSC = r"$\mathit{F}_{\mathrm{iPSC}}$"

W12 = P.out("wot_sameday") / "out"
NC = P.out("heldout/wot_classifier") / "out"
L04 = P.out("transport_maps") / "results"
COND = [("serum", "Serum"), ("2i", "2i/LIF")]
COL = {"gateway": S.BLUE, "MET": S.ORANGE}


def strips(ax, groups, rng, ylim, yref=None):
    """groups: list of (x, values, role). Jittered points + median and IQR."""
    for x, v, role in groups:
        v = v[np.isfinite(v)]
        j = x + rng.uniform(-0.26, 0.26, v.size)
        gw = role == "gateway"
        ax.scatter(j, v, s=2.2 if gw else 1.4, color=COL[role], alpha=0.75 if gw else 0.4, lw=0, rasterized=True,
                   zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([x - 0.34, x + 0.34], [med, med], color=S.INK, lw=1.0, zorder=4)
        ax.plot([x, x], [q1, q3], color=S.INK, lw=0.6, zorder=4)
    if yref is not None:
        ax.axhline(yref, color=S.INK2, lw=0.5, zorder=1)
    ax.set_ylim(*ylim)
    S.ygrid(ax)


def forest(ax, rows, xlabel, xlim, zero=0.0, color=S.INK):
    """rows: list of (label, est, lo, hi). Single series -> one colour (ink, or the method colour)."""
    for i, (lab, est, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        hi_d = min(hi, xlim[1])
        heavy = color != S.INK   # a light method colour gets a heavier mark for print
        ax.plot([lo, hi_d], [y, y], color=color, lw=1.2 if heavy else 0.9, solid_capstyle="butt")
        ax.scatter([est], [y], s=20 if heavy else 12, color=color, zorder=3, edgecolor=S.SURF, linewidth=0.8)
    ax.axvline(zero, color=S.BASE, lw=0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.xgrid(ax)


def main():
    """Draw panels a-d and write the panel source table."""
    rng = np.random.default_rng(0)  # jitter only
    fig = S.figure(138)
    src_rows = []

    # ---------------- (a) same-library fate -----------------------------------------------------------
    # strips: F_iPSC percentile within day of the gateway cells with a same-library MET match and of their MET
    # controls; inset: Mantel-Haenszel log OR (gateway vs MET) with bootstrap CI
    m = pd.read_csv(W12 / "figure_source/main_panels_matched_subsets.csv")
    a1 = pd.read_csv(W12 / "a1_fipsc.csv")
    a1 = a1[(a1.set == "primary") & (a1.pool == "MET") & (a1.reference == "nonIPS_pos") & (a1.role == "criterion")]
    S.letter(fig, 0, 1.5, "a")
    fig.text(6 * S.MM / fig.get_size_inches()[0], 1 - 2.1 / 138, "Same-library fate",
             fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
    axA = S.ax_mm(fig, 13, 13, 47, 35)
    xs, labs = [], []
    for k, (c, cl) in enumerate(COND):
        sub = m[(m.condition == c) & (m.panel == "a_F_iPSC_primary_set")]
        g = sub[sub.strip == "gateway_MET_matched"].F_pct_within_day.to_numpy(float)
        ctl = sub[sub.strip == "MET_control"].F_pct_within_day.to_numpy(float)
        x0 = k * 2.6
        strips(axA, [(x0, g, "gateway"), (x0 + 1, ctl, "MET")], rng, (-3, 112), yref=90)
        r = a1[a1.condition == c].iloc[0]
        assert len(g) == int(r.n_sets)
        xs += [x0, x0 + 1]
        labs += ["Gateway", "MET"]
        axA.text(x0 + 0.5, 108, cl, ha="center", va="bottom", fontsize=S.FS, color=S.INK, fontweight="bold",
                 clip_on=False)
        src_rows.append(dict(panel="a", condition=c, set="frozen full-depth", gateway_matched=len(g),
                             gateway_total=int(r.n_gateway), control_draws=len(ctl), pct_top_gateway=r.pct_top_gateway,
                             pct_top_controls=r.pct_top_controls, mh_log_or=r.mh_log_or, lo=r.mh_log_or_lo,
                             hi=r.mh_log_or_hi, source="wot_sameday/out/a1_fipsc.csv"))
    axA.set_xticks(xs, labs, fontsize=S.FS_SMALL)
    axA.tick_params(axis="x", length=0, pad=2)
    axA.set_xlim(-0.6, 4.2)
    axA.set_ylim(-3, 104)
    axA.set_ylabel(FIPSC + " percentile within day")
    axA.set_yticks([0, 25, 50, 75, 90, 100])

    axA2 = S.ax_mm(fig, 70, 17, 20, 17)
    rows = []
    for c, cl in COND:
        r = a1[a1.condition == c].iloc[0]
        rows.append((cl, r.mh_log_or, r.mh_log_or_lo, r.mh_log_or_hi))
    forest(axA2, rows, "MH log OR\n(gateway vs MET)", (0, 5.6))
    axA2.set_xticks([0, 2, 4])

    # ---------------- (b) pluripotency, held-out counts ------------------------------------------------
    a2 = pd.read_csv(W12 / "a2_pluripotency.csv")
    a2 = a2[(a2.set == "countsplit") & (a2.pool == "MET") & (a2.role == "criterion")]
    S.letter(fig, 95, 1.5, "b")
    fig.text(101 / 180, 1 - 2.1 / 138, "Held-out pluripotency score",
             fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
    axB = S.ax_mm(fig, 108, 12, 70, 36)
    xs, labs = [], []
    for k, (c, cl) in enumerate(COND):
        sub = m[(m.condition == c) & (m.panel == "b_pluripotency_countsplit_set_heldout_fold")]
        g = sub[sub.strip == "gateway_MET_matched"].pluri_test.to_numpy(float)
        ctl = sub[sub.strip == "MET_control"].pluri_test.to_numpy(float)
        x0 = k * 2.8
        strips(axB, [(x0, g, "gateway"), (x0 + 1, ctl, "MET")], rng, (-0.08, 1.02))
        r = a2[a2.condition == c].iloc[0]
        assert len(g) == int(r.n_sets)
        xs += [x0, x0 + 1]
        labs += ["Gateway", "MET"]
        axB.text(x0 + 0.5, -0.19, cl, ha="center", va="top", fontsize=S.FS, color=S.INK, fontweight="bold",
                 clip_on=False)
        src_rows.append(dict(panel="b", condition=c, set="count-split (training fold)", gateway_matched=len(g),
                             gateway_total=int(r.n_gateway), control_draws=len(ctl), delta=r.mean_diff,
                             lo=r.mean_diff_lo, hi=r.mean_diff_hi, source="wot_sameday/out/a2_pluripotency.csv"))
    axB.set_xticks(xs, labs, fontsize=S.FS_SMALL)
    axB.tick_params(axis="x", length=0, pad=2)
    axB.set_xlim(-0.6, 4.4)
    axB.set_ylabel("WOT pluripotency score\n(test-fold counts)")

    # ---------------- (c) nested classifier ---------------------------------------------------------------
    # histogram of the 100 null sets, observed value (blue) and null 95th percentile (grey line); fixed x ranges
    S.letter(fig, 0, 66, "c")
    fig.text(6 / 180, 1 - 66.6 / 138, "Held-out 5-fold CV classifier", fontsize=S.FS, fontweight="bold", color=S.INK,
             va="top")
    for k, (c, cl) in enumerate(COND):
        js = json.load(open(NC / f"nested_{c}.json"))
        L = [json.loads(l) for l in open(NC / f"nested_{c}.jsonl")]
        nul = [l for l in L if l["key"] != "real"]
        real = [l for l in L if l["key"] == "real"][0]
        assert len(nul) == js["n_null"] == 100 and abs(real["auroc"] - js["real"]["auroc"]) < 1e-12
        for j, (met, lab, q95key) in enumerate((("auroc", "AUROC", "null_auroc_q95"),
                                                ("auprc", "AUPRC", "null_auprc_q95"))):
            ax = S.ax_mm(fig, 13 + k * 52, 76 + j * 27, 42, 17)
            v = np.array([l[met] for l in nul])
            rv = js["real"][met]
            lo_edge = 0.4 if met == "auroc" else 0.0
            hi_edge = 1.0 if met == "auroc" else (0.42 if c == "2i" else 0.16)
            bins = np.linspace(lo_edge, hi_edge, 31)
            ax.hist(v, bins=bins, color=S.OTHER, edgecolor=S.SURF, linewidth=0.4, zorder=2)
            q95 = js[q95key]
            ax.axvline(q95, color=S.INK2, lw=0.6, zorder=3)
            ymax = ax.get_ylim()[1]
            ax.set_ylim(0, ymax * 1.25)
            ax.plot([rv, rv], [0, ymax * 1.0], color=S.BLUE, lw=1.4, zorder=4, solid_capstyle="butt")
            ax.scatter([rv], [ymax * 1.0], s=14, color=S.BLUE, zorder=5, edgecolor=S.SURF, linewidth=0.8)
            pk = "p_auroc" if met == "auroc" else "p_auprc"
            ax.set_xlim(lo_edge, hi_edge)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xlabel(f"{lab}" + (" (pooled out-of-fold)" if j == 0 else ""), labelpad=1)
            if j == 0:
                ax.set_title(cl, fontsize=S.FS, color=S.INK, loc="left", pad=2, fontweight="bold")
            src_rows.append(dict(panel="c", condition=c, set="count-split (training fold)", metric=met, real=rv,
                                 null_q95=q95, null_median=js[f"null_{met}_median"], p=js[pk], n_null=len(nul),
                                 n_pos=real["n_pos"], n=real["n"], prevalence=real["prevalence"],
                                 source=f"heldout/wot_classifier/out/nested_{c}.json(l)"))
    # legend for (c)
    lax = S.ax_mm(fig, 13, 127.5, 100, 4)
    lax.axis("off")
    lax.add_patch(plt_rect(0, 0.25, 0.022, 0.5, S.OTHER))
    lax.text(0.03, 0.5, "size-matched pseudo-boundaries", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lax.plot([0.36, 0.39], [0.5, 0.5], color=S.BLUE, lw=1.4)
    lax.text(0.40, 0.5, "observed boundary", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lax.plot([0.62, 0.62], [0.15, 0.85], color=S.INK2, lw=0.6)
    lax.text(0.635, 0.5, "null q95", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lax.set_xlim(0, 1)
    lax.set_ylim(0, 1)

    # ---------------- (d) original top-percentile sets vs matched controls ----------------------------------
    # mean difference in F_iPSC (gateway minus 1:5 day+lineage-matched controls) with bootstrap CI, per million
    S.letter(fig, 118, 66, "d")
    fig.text(124 / 180, 1 - 66.6 / 138, "Top-percentile gateway sets", fontsize=S.FS, fontweight="bold",
             color=S.INK, va="top")
    rows = []
    for c, cl, f, n in (("serum", "Serum", "matched_controls_serum_hist.csv", 83),
                        ("2i", "2i/LIF", "matched_controls_2i_new.csv", 85)):
        t = pd.read_csv(L04 / f)
        r = t[t.label == "1:5 random"].iloc[0]
        assert int(r.n_gw) == n
        sc = 1e6  # display unit: per million
        rows.append((cl, r.mean_diff * sc, r.boot_lo * sc, r.boot_hi * sc))
        src_rows.append(dict(panel="d", condition=c, set="original percentile-selected",
                             gateway_total=n, mean_diff=r.mean_diff, lo=r.boot_lo, hi=r.boot_hi,
                             wilcoxon_p=r.wilcoxon_p, maps=("stored serum maps" if c == "serum" else
                                                            "recomputed 2i/LIF maps"),
                             source=f"transport_maps/results/{f} (1:5 random)"))
    axD = S.ax_mm(fig, 136, 80, 41, 24)
    forest(axD, rows, "Δ " + FIPSC + " (per million)", (0, 50), color=S.M_ORIGINAL)
    axD.set_xticks([0, 20, 40])

    # legend for (a,b)
    lg = S.ax_mm(fig, 13, 57.5, 165, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 165)
    lg.set_ylim(0, 1)
    items = [("gateway", "gateway cells"), ("MET", "same-library MET controls")]
    for xx, (role, lab) in zip((0, 22), items):
        lg.scatter([xx + 1], [0.5], s=10, color=COL[role], lw=0)
        lg.text(xx + 2.5, 0.5, lab, fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.plot([56, 59.5], [0.5, 0.5], color=S.INK, lw=1.0)
    lg.text(60.5, 0.5, "median and IQR", fontsize=S.FS_SMALL, va="center", color=S.INK)

    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src_rows).to_csv(S.SRC / "fig6_values.csv", index=False)
    print(S.save(fig, "fig6_wot_evidence"))


def plt_rect(x, y, w, h, c):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), w, h, fc=c, ec="none")


if __name__ == "__main__":
    main()
