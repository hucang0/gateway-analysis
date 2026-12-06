"""Extended Data Fig. 11 (file name figS8): WOT gateway cells against co-sampled controls (transition-window
program, matching balance, fate sensitivity) and the matched-control analysis of the top-percentile sets.

Stored inputs only (no model is refitted); paths relative to work_dir:
  (a) labels/gate2/wot_MET_IPS__none__table.csv  serum count-split set, held-out counts, sequencing channel as
      batch (the 43 bell genes of Fig. 4a; robustness/labels/gate2.py); heldout/wot/out/
      v2_serum_genes_glmgampoi_tmm_groups.csv.gz  same cells, genes and test part with sequencing library
      (day x channel) as batch. lfc = log2(flank / gateway); drawn as log2(gateway / flank) = -lfc.
  (b) wot_sameday/out/matching_balance.csv  (standardized mean differences before / after matching)
  (c) wot_sameday/out/a1_fipsc.csv, a1_adjusted_model.csv, by_label_descriptive.csv;
      fate_vs_daynull/out/per_set.csv (number of MET-labelled members of the full-depth set)
  (d) transport_maps/results/matched_controls_serum_hist.csv (stored serum maps),
      matched_controls_2i_new.csv (recomputed 2i/LIF maps)
In the stored tables set "primary" is the full-depth gateway set, "countsplit" the count-split set and
"historical" the top-percentile set; family "real_frozen" in per_set.csv is the full-depth set.

Writes <figures_dir>/supp/figS8_wot_sameday.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S8_panel_sources.csv.
Run: python analysis/supplement/figures/figS8_wot_sameday.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd

from supp_style import *  # noqa: F401,F403
import matplotlib._mathtext as _mathtext  # noqa: E402

_mathtext.SHRINK_FACTOR = 0.93
import matplotlib as _mpl  # noqa: E402
_mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                      "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial"})  # F_iPSC set in Arial as in the main figures; subscripts at >= 6 pt from a 6.5-pt label (mathtext needs Arial installed)

T23 = P.out("labels") / "gate2/wot_MET_IPS__none__table.csv"
T14 = P.out("heldout/wot") / "out/v2_serum_genes_glmgampoi_tmm_groups.csv.gz"
BAL = P.out("wot_sameday") / "out/matching_balance.csv"
A1 = P.out("wot_sameday") / "out/a1_fipsc.csv"
ADJ = P.out("wot_sameday") / "out/a1_adjusted_model.csv"
LAB = P.out("wot_sameday") / "out/by_label_descriptive.csv"
MCS = P.out("transport_maps") / "results/matched_controls_serum_hist.csv"
MCI = P.out("transport_maps") / "results/matched_controls_2i_new.csv"
REL = lambda p: str(p).replace(str(P.WORK) + "/", "")  # noqa: E731
COND = {"serum": "serum", "2i": "2i/LIF"}
H = 166.0
PERSET = P.out("fate_vs_daynull") / "out/per_set.csv"
AX_X = {"serum": 62.0, "2i": 123.0}  # forest axes (c, d); no value columns
AX_W = 52.0

src = []


def add(panel, quantity, value, source, field, note=""):
    src.append(dict(figure="S8", panel=panel, quantity=quantity, value=value, source_file=REL(source),
                    source_field=field, note=note))


def tx(fig, x, y, s, **kw):
    kw.setdefault("fontsize", FS_SMALL)
    kw.setdefault("color", INK)
    fig.text(x / WIDTH_MM, 1 - y / H, s, **kw)


def fmt(v):
    if np.isposinf(v):
        return "∞"
    if np.isneginf(v):
        return "−∞"
    return f"{v:.2f}".replace("-", "−")


# --------------------------------------------------------------------------------------------------------------
def panel_a(fig):
    """(a) log2 fold change (gateway / flank) of the 43 serum bell genes with sequencing channel as batch ("time
    course") and with sequencing library as batch ("same library"), against MET and against iPSC; black = genes
    also called with library as batch; bars = medians."""
    t = pd.read_csv(T23)
    assert int(t.bell.sum()) == 43 and len(t) == 11384
    bell = t[t.bell].set_index("gene")
    lib = pd.read_csv(T14).set_index("gene")
    lb = lib.loc[bell.index]
    called = list(lib[lib.bell].index)
    assert set(called) <= set(bell.index)
    x0, y0, w, h = 13.0, 10.0, 52.0, 44.0
    ax = ax_mm(fig, x0, y0, w, h)
    lim = (-2.5, 6.0)
    pos = {"A_ch": 0, "A_lib": 1, "B_ch": 2.5, "B_lib": 3.5}
    for contrast, (pc, pl) in (("A", ("A_ch", "A_lib")), ("B", ("B_ch", "B_lib"))):
        yc = -bell[f"lfc_{contrast}"].to_numpy(float)
        yl = -lb[f"lfc_{contrast}"].to_numpy(float)
        for g, a, b in zip(bell.index, yc, yl):
            hi = g in called
            a_, b_ = np.clip([a, b], *lim)
            ax.plot([pos[pc], pos[pl]], [a_, b_], color=INK if hi else OTHER, lw=0.8 if hi else 0.45,
                    zorder=3 if hi else 2, alpha=1 if hi else 0.9)
            for xx, v, vc in ((pos[pc], a, a_), (pos[pl], b, b_)):
                mk = "^" if v > lim[1] else "o"
                ax.scatter([xx], [vc], s=8 if hi else 4, marker=mk, color=INK if hi else MUTED, lw=0,
                           zorder=4 if hi else 2, clip_on=False)
        for xx, vals, nm, srcf, fld in ((pos[pc], yc, "channel", T23, f"lfc_{contrast}"),
                                        (pos[pl], yl, "library", T14, f"lfc_{contrast}")):
            m = float(np.median(vals))
            ax.plot([xx - 0.3, xx + 0.3], [m, m], color=ORANGE if contrast == "A" else AQUA, lw=1.6, zorder=5,
                    solid_capstyle="butt")
            add("a", f"median log2(gateway/{'MET' if contrast == 'A' else 'iPSC'}) of the 43 bell genes, {nm} batch",
                round(m, 2), srcf, f"-median({fld}) over the 43 bell genes of {REL(T23)}",
                "labels (run summary): lfc_A -2.39 vs -0.13; lfc_B -2.26 vs -2.14")
    for g in called:
        add("a", f"bell gene also called with library batch: {g}", f"q_bell {lib.loc[g, 'q_bell']:.3g}", T14, "bell, q_bell")
    # labels for the three genes called in both models (library side)
    for g in called:
        v = float(np.clip(-lb.loc[g, "lfc_A"], *lim))
        ax.text(pos["A_lib"] + 0.12, v, g, fontsize=FS_SMALL, color=INK, va="center", style="italic")
    ax.axhline(0, color=MUTED, lw=0.5, zorder=1)
    ax.set_xlim(-0.4, 4.0)
    ax.set_ylim(*lim)
    ax.set_xticks([0, 1, 2.5, 3.5])
    ax.set_xticklabels(["time\ncourse", "same\nlibrary", "time\ncourse", "same\nlibrary"])
    ax.text(0.5, -3.95, "vs MET", ha="center", fontsize=FS_SMALL, color=INK2)
    ax.text(3.0, -3.95, "vs iPSC", ha="center", fontsize=FS_SMALL, color=INK2)
    ax.set_ylabel("log$_2$ fold change, gateway / flank", labelpad=1)
    ygrid(ax)
    letter(fig, 0, 1.0, "a")
    tx(fig, 4.0, 2.2, "Serum epithelial program", fontsize=FS, va="top")


# --------------------------------------------------------------------------------------------------------------
def panel_b(fig):
    """(b) Standardized mean differences (gateway - MET) of log depth, S and G2/M scores before (open) and after
    matching on phase and depth decile (black) or on continuous S, G2/M and depth (grey)."""
    b = pd.read_csv(BAL)
    x0, y0, w = 118.0, 10.0, 58.0
    rows = []
    for cond in ("serum", "2i"):
        for cov, lab in (("logL", "log depth"), ("S", "S score"), ("G2M", "G2/M score")):
            rows.append((cond, cov, lab))
    rh = 4.2
    ax = ax_mm(fig, x0, y0, w, rh * len(rows))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    for i, (cond, cov, lab) in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=NEUTRAL, lw=0, zorder=0)
        tx(fig, x0 - 1.0, y0 + rh * (i + 0.5), lab, va="center", ha="right")
        for st, depth, col, off in (("phase + depth decile", "L", INK, -0.16),
                                    ("continuous S, G2M, depth (post hoc)", "L|posthoc_nn", MUTED, 0.16)):
            r = b[(b.condition == cond) & (b.pool == "MET") & (b.set == "primary") & (b.depth == depth)]
            if len(r) != 1:
                raise SystemExit(f"balance row not unique: {cond} {st} {len(r)}")
            r = r.iloc[0]
            v0, v1 = r[f"smd_{cov}_before"], r[f"smd_{cov}_after"]
            ax.annotate("", xy=(v1, i + off), xytext=(v0, i + off),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=2))
            ax.scatter([v0], [i + off], s=9, facecolor=SURF, edgecolor=col, lw=0.7, zorder=3)
            ax.scatter([v1], [i + off], s=9, color=col, lw=0, zorder=3)
            add("b", f"{cond} frozen full-depth set, MET pool, {st}: SMD {cov} before -> after; matched/n",
                f"{v0:.2f} -> {v1:.2f}; {int(r.n_matched)}/{int(r.n_gateway)}", BAL,
                f"smd_{cov}_before, smd_{cov}_after (set=primary, pool=MET, depth={depth})")
    for i0, cond in ((0, "serum"), (3, "2i")):
        tx(fig, x0 - 18.0, y0 + rh * (i0 + 0.5), COND[cond], va="center", fontweight="bold")
    ax.axvline(0, color=MUTED, lw=0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Standardized difference, gateway − MET", labelpad=1)
    letter(fig, 92.0, 1.0, "b")
    tx(fig, 96.0, 2.2, "Covariate balance after matching", fontsize=FS, va="top")
    ly = y0 + rh * len(rows) + 9.5
    axl = ax_mm(fig, 96.0, ly, 82, 7)
    axl.axis("off")
    axl.set_xlim(0, 82)
    axl.set_ylim(7, 0)
    axl.scatter([1], [1.5], s=9, facecolor=SURF, edgecolor=INK, lw=0.7, clip_on=False)
    axl.text(3, 1.5, "before matching", fontsize=FS_SMALL, va="center")
    axl.scatter([30], [1.5], s=9, color=INK, lw=0, clip_on=False)
    axl.text(32, 1.5, "after: phase + depth decile", fontsize=FS_SMALL, va="center")
    axl.scatter([30], [5.5], s=9, color=MUTED, lw=0, clip_on=False)
    axl.text(32, 5.5, "after: continuous S, G2/M, depth", fontsize=FS_SMALL, va="center")


# --------------------------------------------------------------------------------------------------------------
def panel_c(fig, ytop):
    """(c) Mantel-Haenszel log-OR of top-decile F_iPSC for the primary matching and its sensitivity variants
    (serum and 2i/LIF side by side); primary estimate printed, the rest in the panel sources."""
    a1 = pd.read_csv(A1)
    adj = pd.read_csv(ADJ)
    lab = pd.read_csv(LAB)

    def a1row(cond, set_, pool, ref, role):
        r = a1[(a1.condition == cond) & (a1.set == set_) & (a1.pool == pool) & (a1.reference == ref) & (a1.role == role)]
        assert len(r) == 1, (cond, set_, pool, ref, role)
        r = r.iloc[0]
        return r.mh_log_or, r.mh_log_or_lo, r.mh_log_or_hi, f"{int(r.n_sets)}/{int(r.n_gateway)}", A1, \
            f"mh_log_or(_lo,_hi), n_sets/n_gateway (set={set_}, pool={pool}, reference={ref}, role={role})"

    def adjrow(cond):
        r = adj[adj.condition == cond].iloc[0]
        return r.log_or_gateway, r.wald_lo, r.wald_hi, f"{int(r.n_gateway_used)}/{int(r.n_gateway_in)}", ADJ, \
            "log_or_gateway, wald_lo, wald_hi, n_gateway_used/n_gateway_in"

    ps = pd.read_csv(PERSET)

    def labrow(cond):
        r = lab[(lab.condition == cond) & (lab.test == "A1_F_iPSC") & (lab.gateway_label == "MET") & (lab.pool == "MET")]
        r = r.iloc[0]
        nm = int(ps[(ps.condition == cond) & (ps.family == "real_frozen") & (ps.exclusion == "members")].n_MET_members.iloc[0])
        add("c", f"{cond}: MET-labeled members of the frozen full-depth set", nm, PERSET,
            "n_MET_members (family real_frozen, exclusion members)")
        return r.mh_log_or, r.mh_log_or_lo, r.mh_log_or_hi, f"{int(r.n_sets)}/{nm}", LAB, \
            "mh_log_or(_lo,_hi), n_sets (test=A1_F_iPSC, gateway_label=MET, pool=MET)"

    rows = [
        ("Phase + depth decile (primary)", lambda c: a1row(c, "primary", "MET", "nonIPS_pos", "criterion")),
        ("Continuous S, G2/M, depth",
         lambda c: a1row(c, "primary", "MET", "nonIPS_pos", "posthoc_nn_S_G2M_logL")),
        ("Logistic (library fixed effects)", adjrow),
        ("MET-labeled gateway only", labrow),
        ("Count-split set", lambda c: a1row(c, "countsplit", "MET", "nonIPS_pos", "sensitivity")),
        ("Top-percentile set", lambda c: a1row(c, "historical", "MET", "nonIPS_pos", "sensitivity")),
        ("Top decile (all day cells)", lambda c: a1row(c, "primary", "MET", "all_cells_day", "sensitivity")),
        ("vs same-library iPSC", lambda c: a1row(c, "primary", "IPS", "nonIPS_pos", "descriptive_IPS")),
    ]
    rh = 3.8
    lab_x = 1.0
    xl = (-4.0, 6.0)
    axes = {}
    for k, cond in enumerate(("serum", "2i")):
        x0 = AX_X[cond]
        ax = ax_mm(fig, x0, ytop, AX_W, rh * len(rows))
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(*xl)
        for i, (lb, fn) in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=NEUTRAL, lw=0, zorder=0)
            est, lo, hi, ntxt, sf, fld = fn(cond)
            # primary row gateway blue; top-percentile set in the fixed-percentile baseline colour
            col = INK2 if i == len(rows) - 1 else (GATEWAY if i == 0 else M_ORIGINAL if lb.startswith("Top-percentile")
                                                   else INK)
            lo_d, hi_d = max(lo, xl[0]), min(hi, xl[1])
            ax.plot([lo_d, hi_d], [i, i], color=col, lw=0.8, zorder=2)
            if np.isposinf(hi) or hi > xl[1]:
                ax.scatter([xl[1]], [i], marker=">", s=9, color=col, lw=0, zorder=3, clip_on=False)
            if np.isneginf(lo) or lo < xl[0]:
                ax.scatter([xl[0]], [i], marker="<", s=9, color=col, lw=0, zorder=3, clip_on=False)
            ax.scatter([est], [i], s=13, marker="D" if i == 0 else "o", color=col, lw=0, zorder=4)
            if i == 0:   # the primary estimate is the panel's message number; the rest is in the caption
                ax.text(hi_d + 0.25, i, fmt(est), fontsize=FS_SMALL, va="center", ha="left")
            if k == 0:
                tx(fig, lab_x, ytop + rh * (i + 0.5), lb, va="center")
            add("c", f"{cond}: {lb}: log-OR [95% CI]; matched/n", f"{est:.3f} [{lo:.3f}, {hi:.3f}]; {ntxt}", sf, fld)
        ax.axvline(0, color=MUTED, lw=0.5, zorder=1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([-4, -2, 0, 2, 4, 6])
        ax.set_xticklabels(["−4", "−2", "0", "2", "4", "6"])
        ax.set_xlabel("log-OR, top-decile $\\mathit{F}_{\\mathrm{iPSC}}$", labelpad=1)
        ax.set_title(COND[cond], fontsize=FS, loc="left", pad=2, color=INK, fontweight="bold")
        axes[cond] = ax
    letter(fig, 0, ytop - 7.0, "c")
    tx(fig, 4.0, ytop - 5.8, "Gateway cells vs matched controls", fontsize=FS, va="top")


# --------------------------------------------------------------------------------------------------------------
def panel_d(fig, ytop):
    """(d) Conditional logistic log-OR of the top-percentile sets against 1:1, 1:5 and 1:10 matched controls
    (day and lineage label: filled circles; latent neighbourhood: open squares)."""
    ms = pd.read_csv(MCS)
    mi = pd.read_csv(MCI)
    order = ["1:1 random", "1:5 random", "1:10 random", "1:1 neigh", "1:5 neigh", "1:10 neigh"]
    nice = {"random": "day and lineage label", "neigh": "latent neighborhood"}
    rh = 3.8
    xl = (-1.0, 19.0)
    for k, (cond, t, sf) in enumerate((("serum", ms, MCS), ("2i", mi, MCI))):
        x0 = AX_X[cond]
        t = t.set_index("label")
        ax = ax_mm(fig, x0, ytop, AX_W, rh * len(order))
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(*xl)
        for i, lb in enumerate(order):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=NEUTRAL, lw=0, zorder=0)
            r = t.loc[lb]
            nb = "neigh" in lb
            col = M_ORIGINAL   # original percentile-selected sets; strategy by marker (filled / open)
            ax.plot([r.log_or_ci_lo, r.log_or_ci_hi], [i, i], color=col, lw=0.8, zorder=2)
            ax.scatter([r.log_or], [i], s=12, marker="s" if nb else "o", facecolor=SURF if nb else col,
                       edgecolor=col, lw=0.7, zorder=3)
            if k == 0:
                ratio, kind = lb.split(" ")
                tx(fig, 1.0, ytop + rh * (i + 0.5), f"{ratio}, {nice[kind]}", va="center")
            add("d", f"{cond}: {lb}: conditional log-OR [bootstrap 95% CI]; n gateway",
                f"{r.log_or:.3f} [{r.log_or_ci_lo:.3f}, {r.log_or_ci_hi:.3f}]; {int(r.n_gw)}", sf,
                f"log_or, log_or_ci_lo, log_or_ci_hi, n_gw (label={lb})",
                "600 bootstrap resamples (analysis/exp/wot/scripts/render_wot_matched_control_local.py N_BOOT)")
        ax.axvline(0, color=MUTED, lw=0.5, zorder=1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xlabel("Conditional log-OR", labelpad=1)
        ax.set_title(COND[cond], fontsize=FS, loc="left", pad=2, color=INK, fontweight="bold")
        add("d", f"{cond}: strategies with CI above 0", int((t.log_or_ci_lo > 0).sum()), sf, "log_or_ci_lo > 0")
    letter(fig, 0, ytop - 7.0, "d")
    tx(fig, 4.0, ytop - 5.8, "Top-percentile sets vs matched controls", fontsize=FS, va="top")


def main():
    fig = figure(H)
    panel_a(fig)
    panel_b(fig)
    yc = 80.0
    panel_c(fig, yc)
    panel_d(fig, yc + 8 * 3.8 + 22.0)
    pd.DataFrame(src).to_csv(PANEL_SOURCES / "S8_panel_sources.csv", index=False)
    print(save(fig, "figS8_wot_sameday"))


if __name__ == "__main__":
    main()
