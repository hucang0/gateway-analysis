"""Extended Data Fig. 4 (file name figS3): head-to-head synthetic benchmark with known truth, every arm, variant
and setting.

Reads only stored outputs of the benchmark, work_dir/benchmark/ (written by benchmark/evaluate.py):
  sim_metrics.csv (per replicate), sim_summary.csv (means over 20 replicates), paired_differences.csv (paired t and
  Newcombe paired CIs).
Wilson 95% CIs in panel (c) are computed on the stored false-program counts (program x 20).
Arm codes of the benchmark: B1/B2/B3 = gateway analysis on PCA / scVI / BMI-scVI (count split), V2full_* = its
gateway score on the full-count PCA / BMI-scVI representation (cell ranking only), T1* = CellRank (conn. = connectivity kernel, pt = pseudotime kernel; matched = set of
contact-set size |C|, fixed = top 50; _tr / _full = training part / full counts), G1native / G1heldout =
Slingshot + tradeSeq on full / held-out counts, B0h / B0p = fixed-percentile baseline on BMI-scVI / PCA.
Configs: P1_nT10/30/100 = 10, 30, 100 transition cells among 5,000; S2 = smooth continuum.
Claims in paired_differences.csv: C1 = interface-cell AUPRC (C1-s0 unsmoothed score, C1-fulldepth full counts),
C2 / C2-trough = peak- / trough-gene recall at the 5% realized-FDP ceiling, C3 = false programs on S2; "T1-best" and
"G1-best" are the best CellRank and tradeSeq variant of each comparison.

Writes <figures_dir>/supp/figS3_benchmark.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S3_panel_sources.csv.
Run: python analysis/supplement/figures/figS3_benchmark.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from supp_style import *  # noqa: E402,F401,F403

D = P.out("benchmark")
REL = "benchmark/"
src = []


def rec(panel, quantity, value, f, field, note=""):
    src.append(dict(figure="S3", panel=panel, quantity=quantity, value=value, source_file=REL + f,
                    source_field=field, note=note))


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


met = pd.read_csv(D / "sim_metrics.csv")
summ = pd.read_csv(D / "sim_summary.csv")
pdif = pd.read_csv(D / "paired_differences.csv")


def mean(cfg, arm, metric):
    r = summ[(summ.config == cfg) & (summ.arm == arm) & (summ.metric == metric)]
    return float(r["mean"].iloc[0]) if len(r) else np.nan


# rows coloured by method identity (style.M_*); variants of one method share its colour and are told
# apart by their row labels. Gateway-analysis rows take the colour of their representation.
ROWS = [  # arm, label, colour, marker
    ("B3", "Gateway (BMI-scVI)", M_BMI, "D"),
    ("B1", "Gateway (PCA)", M_PCA, "o"),
    ("B2", "Gateway (scVI)", M_SCVI, "s"),
    ("T1conn_matched", "CellRank conn. (|C|)", M_CELLRANK, "o"),
    ("T1conn_fixed", "CellRank conn. (top 50)", M_CELLRANK, "o"),
    ("T1pt_matched", "CellRank pt. (|C|)", M_CELLRANK, "o"),
    ("T1pt_fixed", "CellRank pt. (top 50)", M_CELLRANK, "o"),
    ("G1native", "tradeSeq (full counts)", M_SLINGSHOT, "o"),
    ("G1heldout", "tradeSeq (count split)", M_SLINGSHOT, "o"),
    ("B0h", "Percentile baseline (BMI-scVI)*", M_ORIGINAL, "o"),
    ("B0p", "Percentile baseline (PCA)*", M_ORIGINAL, "o"),
]
NR = len(ROWS)

H = 166
fig = figure(H)


def txt(x, y, s, **kw):
    W, Hh = fig.get_size_inches() / MM
    kw.setdefault("fontsize", FS)
    fig.text(x / W, 1 - y / Hh, s, va="top", **kw)


Y1, H1 = 12, 46          # row 1 axes top and height (mm)


def row_y(i):           # data y of row i (top row = NR-1)
    return NR - 1 - i


def setup_rows(ax):
    ax.set_ylim(-0.6, NR - 0.4)
    ax.set_yticks([])
    for y in np.arange(NR - 1) + 0.5:
        ax.axhline(y, color=GRID, lw=0.35, zorder=0)
    for y in (NR - 3.5, NR - 9.5):   # group separators
        ax.axhline(y, color=BASE, lw=0.6, zorder=0)


# row labels
for i, (arm, lab, col, mk) in enumerate(ROWS):
    yy = Y1 + (NR - 0.4 - row_y(i)) / (NR + 0.2) * H1 - 1.25
    txt(41, yy, lab, ha="right", fontsize=FS_SMALL, color=INK if arm in ("B3", "B1", "B2") else INK2)

# ------------------------------------------------------------------ (a) recall at the common 5% realized-FDP ceiling
letter(fig, 0, 1, "a")
txt(6, 1.3, "Peak-gene recall, 5% FDP ceiling", fontweight="bold")
ax = ax_mm(fig, 43, Y1, 57, H1)
setup_rows(ax)
rng = np.random.default_rng(1)
# dots: the 20 datasets at 100 transition cells; bar: their mean
for i, (arm, lab, col, mk) in enumerate(ROWS):
    y = row_y(i)
    v = met[(met.config == "P1_nT100") & (met.arm == arm) & (met.metric == "recall_peak_efdr")].value.values
    assert len(v) == 20
    ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=2.8, color=col, lw=0, zorder=3)
    ax.plot([v.mean()] * 2, [y - 0.36, y + 0.36], color=INK, lw=1.2, zorder=4)
    for c, cfg in enumerate(["P1_nT10", "P1_nT30", "P1_nT100"]):
        mv = mean(cfg, arm, "recall_peak_efdr")   # means at 10/30/100: panel sources and caption, not drawn
        rec("a", f"peak-gene recall at empirical FDR <= 5%, {lab}, {cfg}", f"{mv:.3f}", "sim_summary.csv",
            f"config={cfg}, arm={arm}, metric=recall_peak_efdr (mean of 20)")
ax.set_xlim(-0.02, 0.9)
ax.set_xticks([0, 0.25, 0.5, 0.75])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75"])
ax.set_xlabel("Recall, 100 transition cells")
xgrid(ax)

# ------------------------------------------------------------------ (b) operating point at each method's own rule
letter(fig, 104, 1, "b")
txt(110, 1.3, "At each method's own calling rule", fontweight="bold")
axr = ax_mm(fig, 108, Y1, 20, H1)
axf = ax_mm(fig, 131, Y1, 20, H1)
for a_ in (axr, axf):
    setup_rows(a_)
for i, (arm, lab, col, mk) in enumerate(ROWS):
    y = row_y(i)
    r_ = mean("P1_nT100", arm, "nominal_peak_recall")
    f_ = mean("P1_nT100", arm, "nominal_peak_fdp")
    nc = mean("P1_nT100", arm, "nominal_peak_ncalls")
    axr.barh(y, r_, height=0.55, color=col, lw=0)
    axf.barh(y, f_, height=0.55, color=col, lw=0)
    rec("b", f"nominal peak recall / FDP / calls, {lab}, n_T 100", f"{r_:.3f} / {f_:.3f} / {nc:.2f}",
        "sim_summary.csv", f"config=P1_nT100, arm={arm}, metric=nominal_peak_recall, nominal_peak_fdp, "
                           f"nominal_peak_ncalls")
for cfg in ["P1_nT10", "P1_nT30"]:
    for arm in ["B0h", "B0p", "G1native", "B3", "T1conn_matched"]:
        rec("b", f"nominal peak FDP / recall, {arm}, {cfg}",
            f"{mean(cfg, arm, 'nominal_peak_fdp'):.3f} / {mean(cfg, arm, 'nominal_peak_recall'):.3f}",
            "sim_summary.csv", f"config={cfg}, arm={arm}, metric=nominal_peak_fdp, nominal_peak_recall")
axr.set_xlim(0, 0.62)
axr.set_xticks([0, 0.25, 0.5])
axr.set_xticklabels(["0", "0.25", "0.5"])
axr.set_xlabel("Recall")
axf.set_xlim(0, 0.5)
axf.axvline(0.05, color=MUTED, lw=0.6, ls=(0, (3, 2)))
axf.set_xticks([0, 0.25, 0.5])
axf.set_xticklabels(["0", "0.25", "0.5"])
axf.set_xlabel("Realized FDP")
for a_ in (axr, axf):
    xgrid(a_)

# ------------------------------------------------------------------ (c) false programs on smooth continua
letter(fig, 151, 1, "c")
txt(156, 1.3, "Smooth continuum", fontweight="bold")
ax = ax_mm(fig, 156, Y1, 15, H1)
setup_rows(ax)
for i, (arm, lab, col, mk) in enumerate(ROWS):
    y = row_y(i)
    k = int(round(mean("S2", arm, "program") * 20))
    lo, hi = wilson(k, 20)
    ax.barh(y, k / 20, height=0.55, color=col, lw=0)
    ax.plot([lo, hi], [y, y], color=INK, lw=0.6)
    if arm in ("B3", "B0h"):   # the two counts that carry the message (0/20 vs 16/20); the rest in the caption
        ax.text(hi + 0.05, y, f"{k}/20", fontsize=FS_SMALL, color=INK, va="center", ha="left", clip_on=False)
    rec("c", f"programs reported on S2, {lab}", f"{k}/20 (Wilson {lo:.3f}-{hi:.3f})", "sim_summary.csv",
        f"config=S2, arm={arm}, metric=program (mean x 20)", "Wilson CI computed on the stored count")
    if arm in ("T1conn_matched", "T1conn_fixed", "T1pt_matched", "T1pt_fixed", "G1native", "G1heldout", "B0h", "B0p"):
        r = pdif[(pdif.claim == "C3") & (pdif.v2_arm == "B3") & (pdif.comparator == arm)].iloc[0]
        rec("c", f"S2 false-program rate, {lab} minus gateway analysis (BMI-scVI)",
            f"{r.diff_mean:+.2f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]", "paired_differences.csv",
            f"claim=C3, config=S2, v2_arm=B3, comparator={arm} ({r.ci_method})")
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1])
ax.set_xticklabels(["0", "0.5", "1"])
ax.set_xlabel("False-program rate")
xgrid(ax)

# ------------------------------------------------------------------ (d) paired differences by n_T
Y2 = 69
letter(fig, 0, Y2, "d")
txt(6, Y2 + 0.3, "Gateway analysis minus best comparator variant", fontweight="bold")
# rows: (claim, comparator, row label) of the paired differences; one axes per number of transition cells
COMPS = [("C2", "T1-best", "Peak recall vs CellRank"), ("C2", "G1-best", "Peak recall vs tradeSeq"),
         ("C2-trough", "T1-best", "Trough recall vs CellRank"), ("C1", "T1-best", "Interface AUPRC vs CellRank"),
         ("C1-s0", "T1-best", "AUPRC, unsmoothed score"), ("C1-fulldepth", "T1-best-full", "AUPRC, full depth")]
# (arm, full-count arm used for C1-fulldepth, label, colour, marker, fill); scVI has no full-count arm
REP = [("B3", "V2full_bmi", "BMI-scVI", M_BMI, "D", "fill"), ("B1", "V2full_pca", "PCA", M_PCA, "o", "open"),
       ("B2", None, "scVI", M_SCVI, "s", "fill")]
nc = len(COMPS)
for k, (cfg, ttl) in enumerate([("P1_nT10", "10 transition cells"), ("P1_nT30", "30"), ("P1_nT100", "100")]):
    ax = ax_mm(fig, 40 + k * 26, Y2 + 9, 22, 31)
    for i, (claim, comp, lab) in enumerate(COMPS):
        y = nc - 1 - i
        for j, (arm, armfull, alab, col, mk, fs) in enumerate(REP):
            a = armfull if claim == "C1-fulldepth" else arm
            if a is None:
                continue
            r = pdif[(pdif.claim == claim) & (pdif.config == cfg) & (pdif.v2_arm == a) & (pdif.comparator == comp)]
            if r.empty:
                continue
            r = r.iloc[0]
            yy = y + 0.25 - 0.25 * j
            ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=col, lw=0.7)
            ax.plot(r.diff_mean, yy, mk, ms=2.6, mec=col, mfc="white" if fs == "open" else col, mew=0.7)
            rec("d", f"{lab}, {alab}, {cfg}", f"{r.diff_mean:+.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] "
                f"({r.mean_v2:.3f} vs {r.mean_comparator:.3f})", "paired_differences.csv",
                f"claim={claim}, config={cfg}, v2_arm={a}, comparator={comp} ({r.ci_method})")
        if k == 0:
            ax.text(-0.04, y, lab, ha="right", va="center", fontsize=FS_SMALL, transform=ax.get_yaxis_transform())
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_ylim(-0.6, nc - 0.4)
    ax.set_yticks([])
    for y in np.arange(nc - 1) + 0.5:
        ax.axhline(y, color=GRID, lw=0.35)
    ax.set_xlim(-0.3, 0.55)
    ax.set_xticks([-0.25, 0, 0.25, 0.5])
    ax.set_xticklabels(["−0.25", "0", "0.25", "0.5"])
    ax.set_title(ttl, pad=2)
    xgrid(ax)
    if k == 1:
        ax.set_xlabel("Paired difference")
from matplotlib.lines import Line2D  # noqa: E402
hd = [Line2D([], [], color=c, marker=m, mfc="white" if f == "open" else c, mec=c, ms=2.8, lw=0.7, label=l)
      for _, _, l, c, m, f in REP]
fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(40 / 180, 1 - (Y2 + 47.5) / H), ncol=3, frameon=False,
           fontsize=FS_SMALL, columnspacing=1.0)

# ------------------------------------------------------------------ (e) interface-cell AUPRC, every score
letter(fig, 120, Y2, "e")
txt(126, Y2 + 0.3, "Interface-cell AUPRC", fontweight="bold")
SC = [("B3", "auprc_s", "Gateway s (BMI-scVI)"), ("B1", "auprc_s", "Gateway s (PCA)"),
      ("B2", "auprc_s", "Gateway s (scVI)"), ("B3", "auprc_s0", "Unsmoothed (BMI-scVI)"),
      ("B1", "auprc_s0", "Unsmoothed (PCA)"), ("B2", "auprc_s0", "Unsmoothed (scVI)"),
      ("V2full_bmi", "auprc_s", "Full-depth s (BMI-scVI)"), ("V2full_pca", "auprc_s", "Full-depth s (PCA)"),
      ("T1conn_tr", "auprc", "CellRank conn. (split)"), ("T1conn_full", "auprc", "CellRank conn. (full)"),
      ("T1pt_tr", "auprc", "CellRank pt. (split)"), ("T1pt_full", "auprc", "CellRank pt. (full)"),
      ("G1native", "auprc_cell", "Slingshot (full)"), ("G1heldout", "auprc_cell", "Slingshot (split)")]
ax = ax_mm(fig, 157, Y2 + 9, 22, 43)
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(len(SC) - 0.5, -0.5)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
# neutral one-hue ramp for magnitude: blue is the BMI-scVI identity colour elsewhere in this figure
cmap = LinearSegmentedColormap.from_list("seq_neutral", [NEUTRAL, "#c3c2b7", MUTED])
for i, (arm, m, lab) in enumerate(SC):
    for c, cfg in enumerate(["P1_nT10", "P1_nT30", "P1_nT100"]):
        v = mean(cfg, arm, m)
        ax.add_patch(plt.Rectangle((c - 0.5, i - 0.5), 1, 1, fc=cmap(0.05 + 0.75 * v), ec="white", lw=0.6))
        ax.text(c, i, f"{v:.2f}", ha="center", va="center", fontsize=FS_SMALL, color=INK)
        rec("e", f"interface AUPRC, {lab}, {cfg}", f"{v:.3f}", "sim_summary.csv",
            f"config={cfg}, arm={arm}, metric={m} (mean of 20)")
    ax.text(-0.62, i, lab, ha="right", va="center", fontsize=FS_SMALL, color=INK)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["10", "30", "100"], fontsize=FS_SMALL)
ax.xaxis.tick_top()
ax.set_yticks([])
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
txt(168, Y2 + 4.6, "transition cells", ha="center", fontsize=FS_SMALL, color=INK2)

# ------------------------------------------------------------------ (f) Interface-test detection and set size (training part)
Y3 = 123
letter(fig, 0, Y3, "f")
txt(6, Y3 + 0.3, "Interface test on the training part", fontweight="bold")
ax = ax_mm(fig, 14, Y3 + 8, 34, 26)
x = np.arange(3)
for j, (arm, armfull, alab, col, mk, fs) in enumerate(REP):
    det = [mean(c, arm, "gate1_pass") for c in ["P1_nT10", "P1_nT30", "P1_nT100"]]
    ax.plot(x + (j - 1) * 0.08, det, color=col, marker=mk, ms=2.6, mfc="white" if fs == "open" else col, mec=col,
            lw=0.8)
    for c, cfg in enumerate(["P1_nT10", "P1_nT30", "P1_nT100", "S2"]):
        rec("f", f"Gate 1 pass / mean gateway cells, {alab}, {cfg}",
            f"{int(round(mean(cfg, arm, 'gate1_pass') * 20))}/20; {mean(cfg, arm, 'n_gateway'):.2f}",
            "sim_summary.csv", f"config={cfg}, arm={arm}, metric=gate1_pass, n_gateway")
ax.set_xticks(x)
ax.set_xticklabels(["10", "30", "100"])
ax.set_xlim(-0.3, 2.3)
ax.set_ylim(-0.04, 1.06)
ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("Transition cells per 5,000")
ax.set_ylabel("Interface detection")
ygrid(ax)

# ------------------------------------------------------------------ (g) nominal FDP by n_T
letter(fig, 58, Y3, "g")
txt(64, Y3 + 0.3, "Realized FDP of nominal calls", fontweight="bold")
ax = ax_mm(fig, 70, Y3 + 8, 40, 26)
GL = [("B3", "Gateway analysis, BMI-scVI", M_BMI, "D", "-"),
      ("T1conn_matched", "CellRank, contact-set size", M_CELLRANK, "o", "-"),
      ("G1native", "Slingshot + tradeSeq, full counts", M_SLINGSHOT, "s", (0, (2, 1.2))),
      ("B0h", "Percentile baseline, BMI-scVI*", M_ORIGINAL, "^", "-"),
      ("B0p", "Percentile baseline, PCA*", M_ORIGINAL, "v", (0, (2, 1.2)))]
for arm, lab, col, mk, ls in GL:
    f_ = [mean(c, arm, "nominal_peak_fdp") for c in ["P1_nT10", "P1_nT30", "P1_nT100"]]
    ax.plot(x, f_, color=col, marker=mk, ms=2.8, lw=1.0, ls=ls, mfc=col, mec=col, label=lab)
ax.axhline(0.05, color=MUTED, lw=0.6, ls=(0, (3, 2)))
ax.set_xticks(x)
ax.set_xticklabels(["10", "30", "100"])
ax.set_xlim(-0.3, 2.3)
ax.set_ylim(-0.02, 0.6)
ax.set_yticks([0, 0.05, 0.25, 0.5])
ax.set_yticklabels(["0", "0.05", "0.25", "0.5"])
ax.set_xlabel("Transition cells per 5,000")
ax.set_ylabel("Mean FDP")
ygrid(ax)
ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.02), frameon=False, fontsize=FS_SMALL, handlelength=1.6,
          labelspacing=0.35)

out = save(fig, "figS3_benchmark")
pd.DataFrame(src).to_csv(PANEL_SOURCES / "S3_panel_sources.csv", index=False)
print(out)
