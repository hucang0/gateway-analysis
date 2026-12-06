"""Extended Data Fig. 3 (file name figS2): specificity nulls on real data.

Stored inputs only (no null is rerun); paths are relative to work_dir:
  (a) balanced coherence J_AB of label nulls
      gate1_calibration/real_pairs.csv                                      WOT serum published / shuffled MET+iPSC labels
      nulls/gastrulation/out/run_offset_tmm_groups/phi_real/null_d_permutation.csv   within-stage permutations
      nulls/wot/out/v2_{serum,2i}_d_gate1.csv                              within-day permutations (training-part latent)
      window_shuffle/out/runs.csv                                           co-existence-window shuffles (full-depth latent)
  (b) gateway-set sizes: window_shuffle/out/runs.csv; nulls/wot/out/v2_{cond}_d_gate1.csv
  (c) false-program rates (counts and stored Wilson 95% CIs)
      nulls/gastrulation/false_program_rates.csv               (nulls_and_fate/gastrulation_nulls/summarize.py)
      nulls/wot/false_program_rates_tmm_groups.csv             (nulls_and_fate/wot_nulls/summarize.py)
  (d) same-library fate (MET-only Mantel-Haenszel log-OR): fate_vs_daynull/out/figure_source/strip_values.csv,
      fate_vs_daynull/out/per_set.csv (real sets, CI), fate_vs_daynull/out/comparison.csv
Display only: jittered strips of stored per-set values; the counts and CIs drawn are the stored ones.
Arm names in the stored tables: "B0h" = fixed-percentile baseline, "v2" = two-stage workflow (gateway analysis),
"v2 Gate 2 alone" and the WOT "v2" arm on remote sets = program test applied directly (no interface test).

Writes <figures_dir>/supp/figS2_specificity_nulls.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S2_panel_sources.csv.
Run: python analysis/supplement/figures/figS2_specificity_nulls.py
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
                      "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial"})  # F_iPSC and J_AB set in Arial as in the main figures; subscripts at >= 6 pt from a 6.5-pt label (mathtext needs Arial installed)

REAL = P.out("gate1_calibration") / "real_pairs.csv"
GD = P.out("nulls/gastrulation") / "out/run_offset_tmm_groups/phi_real/null_d_permutation.csv"
WD = {c: P.out("nulls/wot") / f"out/v2_{c}_d_gate1.csv" for c in ("serum", "2i")}
# WDT (program-test results of the within-day permutations) is defined but not read by any panel
WDT = {c: P.out("nulls/wot") / f"out/v2_{c}_d_tmm_groups.csv" for c in ("serum", "2i")}
WIN = P.out("window_shuffle") / "out/runs.csv"
GFP = P.out("nulls/gastrulation") / "false_program_rates.csv"
WFP = P.out("nulls/wot") / "false_program_rates_tmm_groups.csv"
STRIP = P.out("fate_vs_daynull") / "out/figure_source/strip_values.csv"
PERSET = P.out("fate_vs_daynull") / "out/per_set.csv"
COMPAR = P.out("fate_vs_daynull") / "out/comparison.csv"
REL = lambda p: str(p).replace(str(P.WORK) + "/", "")  # noqa: E731
COND = {"serum": "serum", "2i": "2i/LIF"}
# method colours (style.py M_*): original percentile pipeline magenta, two-stage workflow gateway blue;
# Program test applied directly, open ink circle. Reference lines in ink (orange is the PCA colour).
ORIG_C, TWO_C, G2_C = M_ORIGINAL, M_BMI, INK
H = 133.0

src = []


def add(panel, quantity, value, source, field, note=""):
    src.append(dict(figure="S2", panel=panel, quantity=quantity, value=value, source_file=REL(source),
                    source_field=field, note=note))


def tx(fig, x, y, s, **kw):
    kw.setdefault("fontsize", FS_SMALL)
    kw.setdefault("color", INK)
    fig.text(x / WIDTH_MM, 1 - y / H, s, **kw)


def jitter(n, w=0.28, seed=0):
    return np.random.default_rng(int(seed)).uniform(-w, w, n)


def stripe_axes(fig, x0, y0, w, rh, n):
    """Axes for n rows of height rh mm (row 0 at the top), every other row shaded, no y axis."""
    ax = ax_mm(fig, x0, y0, w, rh * n)
    ax.set_ylim(n - 0.5, -0.5)
    for i in range(n):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=NEUTRAL, lw=0, zorder=0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    return ax


# --------------------------------------------------------------------------------------------------------------
def panel_a(fig, y0):
    """(a) Balanced coherence J_AB of the published WOT serum labels and of each label null (dashed line, 0.5).

    Returns the bottom of the panel in mm."""
    real = pd.read_csv(REAL)
    gd = pd.read_csv(GD)
    win = pd.read_csv(WIN)
    rows = []  # (label, values, kind, pass_text)
    r_pub = real[real.pair == "MET|IPS"].iloc[0]
    r_shf = real[real.pair.str.startswith("MET|IPS shuffled")].iloc[0]
    rows.append(("WOT serum: published", [r_pub.coh_J], "real", "pass"))
    rows.append(("WOT serum: global shuffle", [r_shf.coh_J], "null", "0/1"))
    add("a", "WOT serum published labels J (frozen)", round(r_pub.coh_J, 4), REAL, "coh_J (pair MET|IPS)")
    add("a", "WOT serum shuffled MET+IPS J", f"{r_shf.coh_J:.2e}", REAL, "coh_J (MET|IPS shuffled seed 0)",
        f"99th pct of permutation null {r_shf.coh_J_null_q:.4f}")
    rows.append(("Gastrulation: within-stage", list(gd.disc_J), "null",
                 f"{int(gd.gate1_disc_passed.sum())}/{len(gd)}"))
    add("a", "gastrulation within-stage permutations: Gate 1 passed / n", f"{int(gd.gate1_disc_passed.sum())}/{len(gd)}",
        GD, "gate1_disc_passed")
    for b, g in gd.groupby("boundary"):
        add("a", f"gastrulation within-stage permutation J range ({b})", f"{g.disc_J.min():.3f} to {g.disc_J.max():.3f}",
            GD, "disc_J", "25 permutations")
    for c in ("serum", "2i"):
        d = pd.read_csv(WD[c])
        rows.append((f"WOT {COND[c]}: within-day (all)", list(d.coh_J), "null",
                     f"{int(d.passed.sum())}/{len(d)}"))
        add("a", f"WOT {c} within-day permutation: coherence passed / Gate 1 passed / n",
            f"{int(d.coherence_pass.sum())}/{int(d.passed.sum())}/{len(d)}", WD[c], "coherence_pass, passed",
            "serum: the failing permutation kept no component")
        add("a", f"WOT {c} within-day permutation J range", f"{d.coh_J.min():.3f}-{d.coh_J.max():.3f}", WD[c], "coh_J")
    vlab = {"P": "window days", "S1": "all co-existence days",
            "S2": "within co-existence day"}
    for v in ("P", "S1", "S2"):
        for c, cc in (("serum", "wot_serum"), ("2i", "wot_2i")):
            g = win[(win.condition == cc) & (win.variant == v)]
            rows.append((f"WOT {COND[c]}: {vlab[v]}", list(g.coh_J), "null", f"{int(g.passed.sum())}/{len(g)}"))
            add("a", f"WOT {c} window shuffle {v}: Gate 1 passed / n; J range", f"{int(g.passed.sum())}/{len(g)}; "
                f"{g.coh_J.min():.3f}-{g.coh_J.max():.3f}", WIN, "passed, coh_J")

    x0, w, rh = 61.0, 27.0, 3.3
    ax = stripe_axes(fig, x0, y0, w, rh, len(rows))
    ax.set_xlim(-0.08, 1.04)
    for i, (lab, vals, kind, ptxt) in enumerate(rows):
        v = np.asarray(vals, float)
        if kind == "real":
            ax.scatter(v, [i], s=16, marker="D", color=GATEWAY, lw=0, zorder=3)
        else:
            ax.scatter(v, i + jitter(len(v), 0.22, seed=i), s=4, color=INK2, lw=0, alpha=0.8, zorder=3)
        tx(fig, 1.0, y0 + rh * (i + 0.5), lab, va="center")
    ax.axvline(0.5, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Balanced coherence $J_{AB}$", labelpad=1)
    letter(fig, 0, y0 - 7.3, "a")
    tx(fig, 4.0, y0 - 6.2, "Coherence check under label nulls", fontsize=FS, va="top")
    return y0 + rh * len(rows)


# --------------------------------------------------------------------------------------------------------------
def panel_b(fig, y0):
    """(b) Gateway-set sizes of the WOT label randomizations that pass the interface test (grey) against the
    published-label set (blue line): full-depth set for the window shuffles, count-split set (81 serum, 423
    2i/LIF cells) for the within-day permutations of all labels. Returns the bottom of the panel in mm."""
    win = pd.read_csv(WIN)
    rows = []
    lab = {"P": "MET/iPSC, window days", "S1": "MET/iPSC, all co-existence days",
           "S2": "MET/iPSC, within each day", "D": "all labels, within day"}
    for c, cc in (("serum", "wot_serum"), ("2i", "wot_2i")):
        for v in ("P", "S1", "S2", "D"):
            if v == "D":
                d = pd.read_csv(WD[c])
                vals = d[d.passed].n_gateway.to_numpy(float)
                ref = {"serum": 81, "2i": 423}[c]
                add("b", f"WOT {c} within-day permutations: gateway cells of passing sets (min-max)",
                    f"{int(vals.min())}-{int(vals.max())}", WD[c], "n_gateway (passed)",
                    f"training-fold latent; published-label count-split set {ref} (heldout)")
            else:
                g = win[(win.condition == cc) & (win.variant == v)]
                vals = g[g.passed].n_gateway.to_numpy(float)
                ref = int(win[(win.condition == cc) & (win.variant == "reference")].n_gateway.iloc[0])
                gc = g.n_contact.to_numpy(float)
                rc = int(win[(win.condition == cc) & (win.variant == "reference")].n_contact.iloc[0])
                add("b", f"WOT {c} shuffle {v}: gateway cells median (min-max)",
                    f"{np.median(vals):g} ({int(vals.min())}-{int(vals.max())})", WIN, "n_gateway")
                add("b", f"WOT {c} shuffle {v}: smallest shuffled contact set vs published", f"{int(gc.min())} vs {rc}",
                    WIN, "n_contact", "published labels smallest in all 20")
                add("b", f"WOT {c} shuffle {v}: median gateway / published", f"{np.median(vals) / ref:.1f}", WIN,
                    "n_gateway / reference n_gateway")
            rows.append((lab[v], vals, ref))
    x0, w, rh = 140.0, 37.0, 3.3
    ax = stripe_axes(fig, x0, y0, w, rh, len(rows))
    ax.set_xscale("log")
    ax.set_xlim(6, 6000)
    for i, (lb, vals, ref) in enumerate(rows):
        ax.scatter(vals, i + jitter(len(vals), 0.22, seed=100 + i), s=4, color=INK2, lw=0, alpha=0.85, zorder=3)
        ax.plot([ref, ref], [i - 0.42, i + 0.42], color=GATEWAY, lw=1.3, zorder=4, solid_capstyle="butt")
        tx(fig, x0 - 1.0, y0 + rh * (i + 0.5), lb, va="center", ha="right")
    for i0, c in ((0, "serum"), (4, "2i")):
        tx(fig, 104.0, y0 + rh * (i0 + 0.5), COND[c], va="center", fontweight="bold")
    ax.set_xticks([10, 100, 1000])
    ax.set_xticklabels(["10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Gateway cells", labelpad=1)
    letter(fig, 101.0, y0 - 7.3, "b")
    tx(fig, 105.0, y0 - 6.2, "Gateway-set size under WOT label randomization", fontsize=FS, va="top")
    return y0 + rh * len(rows)


# --------------------------------------------------------------------------------------------------------------
def panel_c(fig, ytop):
    """(c) Share of null datasets with a called program for the fixed-percentile baseline, the two-stage workflow
    and the program test applied directly to remote sets (stored counts and Wilson 95% CIs)."""
    g = pd.read_csv(GFP)
    w = pd.read_csv(WFP)

    def gr(null, arm):
        r = g[(g.null == null) & (g.arm == arm)].iloc[0]
        return int(r.n_program), int(r.n), float(r.ci_lo), float(r.ci_hi), GFP, f"null={null}, arm={arm}"

    def wr(cond, null, arm):
        r = w[(w.condition == cond) & (w.null == null) & (w.arm == arm)].iloc[0]
        return int(r.n_program), int(r.n_analyses), float(r.ci95_lo), float(r.ci95_hi), WFP, \
            f"condition={cond}, null={null}, arm={arm}"

    # rows: (label, fixed-percentile baseline, two-stage workflow, program test alone, mark). "*": leave-one-out
    # calibrated across the 999 pseudo-boundaries; "†": serum non-adjacent pair whose 5-cell set passes the
    # boundary-level score test with no glmGamPoi call (caption). For WOT remote sets the interface test finds
    # no interface, so the two-stage slot reads "none (no interface)" and the stored "v2" arm is the program
    # test applied directly.
    blocks = [("Gastrulation (4 boundaries)", [
        ("Pseudo-boundaries", gr("a_pseudo", "B0h (pooled)"), gr("a_pseudo", "v2 (pooled)"), None, "*"),
        ("Non-adjacent pairs", gr("b_nonadjacent", "B0h"), gr("b_nonadjacent", "v2"), None, ""),
        ("Remote sets", gr("c_remote", "B0h"), gr("c_remote", "v2"), gr("c_remote", "v2 Gate 2 alone (diagnostic)"), ""),
        ("Within-stage permutations", gr("d_permutation", "B0h"), gr("d_permutation", "v2"), None, ""),
    ])]
    for cond in ("serum", "2i"):
        blocks.append((f"WOT {COND[cond]} (count split)", [
            ("Pseudo-boundaries", wr(cond, "a pseudo-boundary", "B0h"),
             wr(cond, "a pseudo-boundary (leave-one-out)", "v2"), None, "*"),
            ("Non-adjacent pairs", wr(cond, "b non-adjacent pairs", "B0h"), wr(cond, "b non-adjacent pairs", "v2"),
             None, "†" if cond == "serum" else ""),
            ("Remote sets", wr(cond, "c remote sets", "B0h"), "excluded", wr(cond, "c remote sets", "v2"), ""),
            ("Within-day permutations", wr(cond, "d label permutation", "B0h"),
             wr(cond, "d label permutation", "v2"), None, ""),
        ]))
    x0, w_ax, rh = 37.0, 72.0, 3.55
    nrow = sum(1 + len(b[1]) for b in blocks)
    ax = ax_mm(fig, x0, ytop, w_ax, rh * nrow)
    ax.set_ylim(nrow - 0.5, -0.5)
    ax.set_xlim(-0.02, 1.02)
    xc1 = xc2 = xc3 = None   # no count columns (counts in the caption and panel sources)
    i = 0
    for title, rows in blocks:
        tx(fig, 1.0, ytop + rh * (i + 0.5), title, va="center", fontweight="bold")
        i += 1
        for lab, orig, two, g2, mark in rows:
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=NEUTRAL, lw=0, zorder=0)
            tx(fig, 3.0, ytop + rh * (i + 0.5), lab + (mark if isinstance(mark, str) else ""), va="center")
            for res, col, mk, fc, off, xc, arm in ((orig, ORIG_C, "s", ORIG_C, -0.22, xc1, "original"),
                                                   (two, TWO_C, "o", TWO_C, 0.0, xc2, "two-stage"),
                                                   (g2, G2_C, "o", SURF, 0.22, xc3, "Program test alone")):
                if res is None:
                    continue
                if res == "excluded":
                    ax.text(0.08, i + off, "none (no interface)", fontsize=FS_SMALL, color=INK2, va="center")
                    continue
                k, n, lo, hi, sf, field = res
                ax.plot([lo, hi], [i + off] * 2, color=col, lw=0.7, zorder=2)
                ax.scatter([k / n], [i + off], s=10, marker=mk, facecolor=fc, edgecolor=col, lw=0.7, zorder=3)
                add("c", f"{title} | {lab} | {arm}", f"{k}/{n} [{lo:.3f}, {hi:.3f}]", sf, field,
                    "Wilson 95% CI as stored")
            i += 1
    ax.axvline(0.05, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Datasets with a program", labelpad=1)
    letter(fig, 0, ytop - 7.3, "c")
    tx(fig, 4.0, ytop - 6.2, "False programs on real-data nulls", fontsize=FS, va="top")
    ly = ytop + rh * nrow + 6.5
    ax2 = ax_mm(fig, 1, ly, 118, 4)
    ax2.axis("off")
    ax2.set_xlim(0, 118)
    ax2.set_ylim(4, 0)
    for xx, mk, fc, ec, t in ((1, "s", ORIG_C, ORIG_C, "fixed-percentile baseline"),
                              (40, "o", TWO_C, TWO_C, "two-stage workflow"),
                              (70, "o", SURF, G2_C, "Program test applied directly")):
        ax2.scatter([xx], [2], s=10, marker=mk, facecolor=fc, edgecolor=ec, lw=0.7, clip_on=False)
        ax2.text(xx + 2, 2, t, fontsize=FS_SMALL, va="center", color=INK)


# --------------------------------------------------------------------------------------------------------------
def panel_d(fig, ytop):
    """(d) Same-library top-decile F_iPSC log-OR of MET-labelled members vs matched MET cells: count-split gateway
    set (blue, bootstrap CI; dashed line repeated on the null rows) against evaluable null sets (grey dots;
    triangles at the left edge, -inf)."""
    s = pd.read_csv(STRIP)
    s = s[s.statistic == "met_mh_log_or"]
    ps = pd.read_csv(PERSET)
    cmp_ = pd.read_csv(COMPAR)
    x0, w, rh = 140.0, 27.0, 4.2
    rows = []
    for c in ("serum", "2i"):
        rr = ps[(ps.condition == c) & (ps.family == "real_v2") & (ps.exclusion == "members")].iloc[0]
        rows.append((c, "hdr", COND[c], None, rr))
        rows.append((c, "real", "gateway cells", None, rr))
        for fam, lab in (("d", "within-day perm."), ("a", "pseudo-boundaries"), ("c", "remote sets")):
            v = s[(s.condition == c) & (s.family == fam)].value.to_numpy(float)
            rows.append((c, fam, lab, v, rr))
    ax = ax_mm(fig, x0, ytop, w, rh * len(rows))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for i, r in enumerate(rows):
        if r[1] != "hdr" and (i % 5) % 2 == 1:
            ax.axhspan(i - 0.5, i + 0.5, color=NEUTRAL, lw=0, zorder=0)
    xl = (-3.2, 4.6)
    ax.set_xlim(*xl)
    for i, (c, fam, lab, v, rr) in enumerate(rows):
        if fam == "hdr":
            tx(fig, 118.0, ytop + rh * (i + 0.5), lab, va="center", fontweight="bold")
            continue
        tx(fig, x0 - 1.0, ytop + rh * (i + 0.5), lab, va="center", ha="right")
        est, lo, hi = rr.met_mh_log_or, rr.met_mh_log_or_lo, rr.met_mh_log_or_hi
        if fam == "real":
            hi_draw = min(hi, xl[1]) if np.isfinite(hi) else xl[1] - 0.05
            ax.plot([lo, hi_draw], [i, i], color=GATEWAY, lw=0.9, zorder=3)
            if not np.isfinite(hi):
                ax.scatter([xl[1] - 0.05], [i], marker=">", s=10, color=GATEWAY, lw=0, zorder=4, clip_on=False)
            ax.scatter([est], [i], s=14, marker="D", color=GATEWAY, lw=0, zorder=4)
            add("d", f"{c} count-split gateway set, MET members: log-OR [95% CI]; matched / MET members",
                f"{est:.2f} [{lo:.2f}, {hi:.2f}]; {int(rr.met_n_matched)}/{int(rr.n_MET_members)}", PERSET,
                "met_mh_log_or(_lo,_hi), met_n_matched, n_MET_members (family real_v2, exclusion members)")
            continue
        ax.plot([est, est], [i - 0.45, i + 0.45], color=GATEWAY, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
        fin = v[np.isfinite(v)]
        ninf = int(np.sum(np.isneginf(v)))
        nn = int(np.sum(~np.isnan(v)))
        if len(fin):
            ax.scatter(fin, i + jitter(len(fin), 0.25, seed=200 + i), s=3, color=INK2, lw=0, alpha=0.6, zorder=2)
        if ninf:
            ax.scatter([xl[0] + 0.08] * ninf, i + jitter(ninf, 0.25, seed=300 + i), s=7, marker="<", color=INK2, lw=0,
                       zorder=2, clip_on=False)
        if nn == 0:
            ax.text(-0.9, i, "not evaluable", fontsize=FS_SMALL, color=INK2, va="center", ha="center")
        cm = cmp_[(cmp_.condition == c) & (cmp_.statistic == "met_mh_log_or") & (cmp_.real_set == "real_v2")
                  & (cmp_.null_family == fam)].iloc[0]
        add("d", f"{c} null {fam}: evaluable sets / sets; median; max; q95; nulls >= real; p",
            f"{nn}/{len(v)}; {cm.null_median}; {cm.null_max}; {cm.null_q95}; {int(cm.n_null_ge_real)}; "
            f"{cm.p_empirical:.4f}", COMPAR,
            "n_null_nonNA, null_median, null_max, null_q95, n_null_ge_real, p_empirical",
            f"{ninf} at -inf drawn at left edge; NA = fewer than 10 matched MET members")
    ax.axvline(0, color=MUTED, lw=0.5, zorder=1)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_xticklabels(["−2", "0", "2", "4"])
    ax.set_xlabel("log-OR, top-decile $\\mathit{F}_{\\mathrm{iPSC}}$\n(MET members vs same-library MET)", labelpad=1)
    letter(fig, 114.0, ytop - 7.3, "d")
    tx(fig, 118.0, ytop - 6.2, "Same-day fate, real vs null sets", fontsize=FS, va="top")


def main():
    fig = figure(H)
    y_a = panel_a(fig, 11.0)
    y_b = panel_b(fig, 11.0)
    ytop = max(y_a, y_b) + 16.0
    panel_c(fig, ytop)
    panel_d(fig, ytop)
    pd.DataFrame(src).to_csv(PANEL_SOURCES / "S2_panel_sources.csv", index=False)
    print(save(fig, "figS2_specificity_nulls"))


if __name__ == "__main__":
    main()
