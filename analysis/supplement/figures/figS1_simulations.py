"""Extended Data Fig. 2 (file name figS1): calibration and operating range of gateway analysis in simulations.

Reads only stored outputs of the simulation study, work_dir/simulations/ (tables written by
simulations/aggregate.py and simulations/figures.py):
  summary_nulls.csv                  (a) null scenarios: interface-test pass rate and false-program rate per
                                     representation; (c) count-split arm on the smooth continuum S2
  summary_S1.csv                     (b, c) transient program S1: detection, peak-gene recall, empirical FDR
  summary_S7.csv                     (d) displaced pulse with corrupted bridge labels
  summary_S8_hub.csv                 (e) three- and four-fate hubs
  summary_dyngen.csv                 (f) dyngen speed sweep
  summary_gillespie.csv              (g) exact stochastic (Gillespie) kinetics
  figures/fig_gillespie_source.csv   (g) monotone-gene calls by half-life tercile (panel sources only)
  results_replicates.csv             (g) composition of the programs called without a pulse (panel sources only)
Every CI drawn is the stored one (Wilson for rates, bootstrap for recall and FDR). The per-tercile Wilson upper
bounds of panel (g) are computed here on the stored counts and go to the panel sources only; the figure shows the
pooled monotone-gene count.

Writes <figures_dir>/supp/figS1_simulations.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S1_panel_sources.csv.
Run: python analysis/supplement/figures/figS1_simulations.py (no arguments; seconds).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from supp_style import *  # noqa: E402,F401,F403
from matplotlib.lines import Line2D  # noqa: E402

D = P.out("simulations")
REL = "simulations/"
src = []


def rec(panel, quantity, value, f, field, note=""):
    src.append(dict(figure="S1", panel=panel, quantity=quantity, value=value, source_file=REL + f,
                    source_field=field, note=note))


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# one colour per representation (style.py M_*); PCA settings (amplitude, capture) as an ordinal ramp of the
# PCA hue that starts at the base orange (a lighter step collapses with scVI aqua under protanopia: CVD dE 1.8)
ARM = {"pca": ("PCA", "o", M_PCA, "none"), "scvi": ("scVI", "s", M_SCVI, M_SCVI), "bmi": ("BMI-scVI", "D", M_BMI, M_BMI)}
PCA_RAMP = ["#eb6834", "#b04516", "#873511"]   # validated as an ordinal ramp

nulls = pd.read_csv(D / "summary_nulls.csv")
s1 = pd.read_csv(D / "summary_S1.csv")
s7 = pd.read_csv(D / "summary_S7.csv")
s8 = pd.read_csv(D / "summary_S8_hub.csv")
dyn = pd.read_csv(D / "summary_dyngen.csv")
gil = pd.read_csv(D / "summary_gillespie.csv")
gter = pd.read_csv(D / "figures/fig_gillespie_source.csv")

H = 170
fig = figure(H)


def txt(x, y, s, **kw):
    """Text with its top-left corner at (x, y) mm from the top-left corner of the figure (default colour INK)."""
    W, Hh = fig.get_size_inches() / MM
    kw.setdefault("fontsize", FS)
    kw.setdefault("color", INK)
    fig.text(x / W, 1 - y / Hh, s, va="top", **kw)


# ------------------------------------------------------------------ (a) null scenarios: interface test and two-stage outcome
letter(fig, 0, 1, "a")
txt(6, 1.3, "Null scenarios, by representation", fontweight="bold")
# (config, label variant, row label); configs as named in simulations/pipeline.py (S2 smooth continuum, S3 doublets,
# S4 homogeneous population, S5a/S5b interface with a stress module / side population). EDnull_nT100 is the
# abundant-flank null and REVnull_nT100 the abundant-bridge null (100 transition cells, bridge program removed).
# Left axes: interface-test pass rate (stored Wilson CI fi_lo/fi_hi); right axes: false-program rate of the
# two-stage workflow (fp_lo/fp_hi).
rows = [("S2", "gen", "Smooth continuum"), ("S3", "random", "Doublets, random labels"),
        ("S3", "position", "Doublets, position labels"), ("S4", "2means", "Homogeneous, 2-means"),
        ("S4", "shuffled", "Homogeneous, shuffled"), ("S4", "hyperplane", "Homogeneous, hyperplane"),
        ("S5a", "gen", "Interface + stress module"), ("S5b", "gen", "Interface + side population"),
        ("EDnull_nT100", "gen", "Abundant-flank null (100 cells)"), ("REVnull_nT100", "gen", "Abundant-bridge null (100 cells)")]
ax = ax_mm(fig, 48, 11, 52, 42)
nr = len(rows)
for i, (cfg, var, lab) in enumerate(rows):
    y = nr - 1 - i
    for j, arm in enumerate(["pca", "scvi", "bmi"]):
        r = nulls[(nulls.config == cfg) & (nulls.variant == var) & (nulls.arm == arm)]
        if r.empty:
            continue
        r = r.iloc[0]
        name, mk, col, fc = ARM[arm]
        yy = y + 0.22 - 0.22 * j
        ax.plot([r.fi_lo, r.fi_hi], [yy, yy], color=col, lw=0.7)
        ax.plot(r.false_interface_rate, yy, mk, ms=3.2, mec=col, mfc=fc if fc != "none" else "white", mew=0.7)
        rec("a", f"Gate 1 interfaces reported, {lab}, {name}", f"{int(r.gate1_pass)}/{int(r.n_reps)}",
            "summary_nulls.csv", f"config={cfg}, variant={var}, arm={arm}: gate1_pass/n_reps (fi_lo, fi_hi Wilson)")
        rec("a", f"programs reported, {lab}, {name}", f"{int(r.false_programs)}/{int(r.n_reps)}",
            "summary_nulls.csv", f"config={cfg}, variant={var}, arm={arm}: false_programs/n_reps")
    ax.text(-0.03, y, lab, ha="right", va="center", fontsize=FS, transform=ax.get_yaxis_transform())
ax.set_ylim(-0.6, nr - 0.4)
ax.set_yticks([])
ax.set_xlim(-0.02, 1.02)
ax.set_xticks([0, 0.5, 1])
ax.set_xlabel("Interface-test pass rate")
xgrid(ax)
for y in np.arange(nr - 1) + 0.5:
    ax.axhline(y, color=GRID, lw=0.4)
# the stored program rates (Wilson 95% CIs, fp_lo/fp_hi) are drawn instead of a 30-cell count table, on the
# same rows; exact counts are in the caption and in the panel sources.
axp = ax_mm(fig, 112, 11, 50, 42)
for i, (cfg, var, lab) in enumerate(rows):
    y = nr - 1 - i
    for j, arm in enumerate(["pca", "scvi", "bmi"]):
        r = nulls[(nulls.config == cfg) & (nulls.variant == var) & (nulls.arm == arm)]
        if r.empty:
            continue
        r = r.iloc[0]
        name, mk, col, fc = ARM[arm]
        yy = y + 0.22 - 0.22 * j
        axp.plot([r.fp_lo, r.fp_hi], [yy, yy], color=col, lw=0.7)
        axp.plot(r.false_program_rate, yy, mk, ms=3.2, mec=col, mfc=fc if fc != "none" else "white", mew=0.7)
        rec("a", f"program rate, {lab}, {name}", f"{r.false_program_rate:.3f} [{r.fp_lo:.3f}, {r.fp_hi:.3f}]",
            "summary_nulls.csv", f"config={cfg}, variant={var}, arm={arm}: false_program_rate (fp_lo, fp_hi Wilson)")
axp.axvline(0.05, color=INK2, lw=0.6, ls=(0, (3, 2)))
axp.set_ylim(-0.6, nr - 0.4)
axp.set_yticks([])
axp.set_xlim(-0.005, 0.2)
axp.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
axp.set_xticklabels(["0", "0.05", "0.1", "0.15", "0.2"])
axp.set_xlabel("Program rate, two-stage workflow")
xgrid(axp)
for y in np.arange(nr - 1) + 0.5:
    axp.axhline(y, color=GRID, lw=0.4)
handles = [Line2D([], [], color=ARM[a][2], marker=ARM[a][1], ms=3.2, mfc=ARM[a][3] if ARM[a][3] != "none" else "white",
                  mew=0.7, lw=0.7, label=ARM[a][0]) for a in ["pca", "scvi", "bmi"]]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(112 / 180, 1 - 4.0 / H), ncol=3, frameon=False,
           fontsize=FS_SMALL, columnspacing=1.2, handlelength=1.6)

# ------------------------------------------------------------------ (b) transient program S1, N = 5,000, full capture
letter(fig, 0, 62, "b")
txt(6, 62.3, "Transient program, full capture", fontweight="bold")
NT = [3, 10, 30, 100, 300]
amp_col = {0.5: PCA_RAMP[0], 1.0: PCA_RAMP[1], 1.5: PCA_RAMP[2]}
specs = [("detection", "det_lo", "det_hi", "Interface detection"), ("peak_recall", "recall_lo", "recall_hi",
                                                                    "Peak-gene recall"),
         ("emp_fdr", "fdr_lo", "fdr_hi", "Empirical FDR")]
base = s1[(s1.N == 5000) & (s1.capture == 1.0)]
for k, (m, lo, hi, lab) in enumerate(specs):
    ax = ax_mm(fig, 12 + k * 31, 70, 24, 24)
    for amp in [0.5, 1.0, 1.5]:
        d = base[(base.arm == "pca") & (base.amplitude == amp)].sort_values("n_T")
        ax.errorbar(d.n_T, d[m], yerr=[d[m] - d[lo], d[hi] - d[m]], color=amp_col[amp], marker="o", ms=2.4,
                    mfc="white", mew=0.7, lw=0.8, elinewidth=0.6, capsize=0)
        for _, r in d.iterrows():
            rec("b", f"{lab}, PCA, amplitude {amp}, n_T {int(r.n_T)}",
                f"{r[m]:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]", "summary_S1.csv",
                f"config={r.config}, arm=pca: {m} ({lo}, {hi}); n_reps={int(r.n_reps)}")
    d = base[base.arm == "scvi"].sort_values("n_T")
    ax.errorbar(d.n_T * 1.08, d[m], yerr=[d[m] - d[lo], d[hi] - d[m]], color=M_SCVI, marker="s", ms=2.4, lw=0.8,
                ls=(0, (2, 1.2)), elinewidth=0.6, capsize=0)
    for _, r in d.iterrows():
        rec("b", f"{lab}, scVI, amplitude 1.0, n_T {int(r.n_T)}", f"{r[m]:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]",
            "summary_S1.csv", f"config={r.config}, arm=scvi: {m} ({lo}, {hi}); n_reps={int(r.n_reps)}")
    ax.set_xscale("log")
    ax.set_xticks(NT)
    ax.set_xticklabels([str(n) for n in NT])
    ax.minorticks_off()
    ax.set_xlim(2.3, 400)
    if m == "emp_fdr":
        ax.set_ylim(-0.003, 0.08)
        ax.axhline(0.05, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_yticks([0, 0.025, 0.05, 0.075])
        ax.set_yticklabels(["0", "2.5%", "5%", "7.5%"])
    else:
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0, 0.5, 1])
    ax.set_title(lab, pad=2)
    ax.set_xlabel("Transition cells")
    ygrid(ax)
handles = [Line2D([], [], color=amp_col[a], marker="o", mfc="white", ms=2.6, lw=0.8, label=f"PCA, amplitude {a}")
           for a in [0.5, 1.0, 1.5]] + [Line2D([], [], color=M_SCVI, marker="s", ms=2.6, lw=0.8, ls=(0, (2, 1.2)),
                                              label="scVI, amplitude 1.0")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(10 / 180, 1 - 102.5 / H), ncol=2, frameon=False,
           fontsize=FS_SMALL, columnspacing=1.2)

# ------------------------------------------------------------------ (c) reduced capture, N = 20,000, count split
letter(fig, 102, 62, "c")
txt(108, 62.3, "Capture, N and count split", fontweight="bold")
cap_col = {0.25: PCA_RAMP[0], 0.5: PCA_RAMP[1], 1.0: PCA_RAMP[2]}
axd = ax_mm(fig, 116, 70, 26, 24)
axr = ax_mm(fig, 152, 70, 26, 24)
for N, ls, mk in [(5000, "-", "o"), (20000, (0, (2, 1.2)), "^")]:
    for cap in [1.0, 0.5, 0.25]:
        d = s1[(s1.arm == "pca") & (s1.N == N) & (s1.capture == cap) & (s1.amplitude == 1.0) & (s1.n_T >= 30)]
        d = d.sort_values("n_T")
        off = 1.0 if N == 5000 else 1.07
        for ax, m, lo, hi in [(axd, "detection", "det_lo", "det_hi"), (axr, "peak_recall", "recall_lo", "recall_hi")]:
            ax.errorbar(d.n_T * off, d[m], yerr=[d[m] - d[lo], d[hi] - d[m]], color=cap_col[cap], marker=mk, ms=2.3,
                        mfc="white", mew=0.7, lw=0.8, ls=ls, elinewidth=0.6, capsize=0)
        for _, r in d.iterrows():
            rec("c", f"detection, N {N}, capture {cap:g}, n_T {int(r.n_T)}",
                f"{r.detection:.3f} [{r.det_lo:.3f}, {r.det_hi:.3f}]", "summary_S1.csv",
                f"config={r.config}, arm=pca: detection; n_reps={int(r.n_reps)}")
            rec("c", f"peak-gene recall, N {N}, capture {cap:g}, n_T {int(r.n_T)}",
                f"{r.peak_recall:.3f} [{r.recall_lo:.3f}, {r.recall_hi:.3f}]; FDR {r.emp_fdr:.3f}", "summary_S1.csv",
                f"config={r.config}, arm=pca: peak_recall (recall_lo, recall_hi), emp_fdr")
# count-split arm (stars): PCA on the training part, genes tested on the test part (N = 5,000)
d = s1[s1.arm == "pca_split"].sort_values("n_T")
for ax, m, lo, hi in [(axd, "detection", "det_lo", "det_hi"), (axr, "peak_recall", "recall_lo", "recall_hi")]:
    ax.errorbar(d.n_T * 0.93, d[m], yerr=[d[m] - d[lo], d[hi] - d[m]], color=INK, marker="*", ms=4.0, lw=0,
                elinewidth=0.6, capsize=0)
for _, r in d.iterrows():
    rec("c", f"count split (training-fold PCA, test-fold genes), n_T {int(r.n_T)}",
        f"detection {r.detection:.3f}; recall {r.peak_recall:.3f} [{r.recall_lo:.3f}, {r.recall_hi:.3f}]; "
        f"FDR {r.emp_fdr:.3f} [{r.fdr_lo:.3f}, {r.fdr_hi:.3f}]", "summary_S1.csv",
        f"config={r.config}, arm=pca_split; n_reps={int(r.n_reps)}")
cs2 = nulls[(nulls.config == "S2") & (nulls.arm == "pca_split")].iloc[0]
rec("c", "count split, S2 programs reported", f"{int(cs2.false_programs)}/{int(cs2.n_reps)}", "summary_nulls.csv",
    "config=S2, arm=pca_split: false_programs/n_reps")
for ax, lab in [(axd, "Interface detection"), (axr, "Peak-gene recall")]:
    ax.set_xscale("log")
    ax.set_xticks([30, 100, 300])
    ax.set_xticklabels(["30", "100", "300"])
    ax.minorticks_off()
    ax.set_xlim(22, 400)
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_title(lab, pad=2)
    ax.set_xlabel("Transition cells")
    ygrid(ax)
handles = [Line2D([], [], color=cap_col[c], lw=0.8, label=f"capture {int(c * 100)}%") for c in [1.0, 0.5, 0.25]]
handles += [Line2D([], [], color=INK2, marker="o", mfc="white", ms=2.6, lw=0.8, label="N 5,000"),
            Line2D([], [], color=INK2, marker="^", mfc="white", ms=2.6, lw=0.8, ls=(0, (2, 1.2)), label="N 20,000"),
            Line2D([], [], color=INK, marker="*", ms=4, lw=0, label="count split, N 5,000")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(100 / 180, 1 - 102.5 / H), ncol=3, frameon=False,
           fontsize=FS_SMALL, columnspacing=0.9, handlelength=1.6)

# ------------------------------------------------------------------ (d) S7 displaced pulse x corrupted labels
Y3 = 113
letter(fig, 0, Y3, "d")
txt(6, Y3 + 0.3, "Displaced pulse, corrupted labels", fontweight="bold")
# top axes: interface detection; bottom axes: peak-gene recall (bootstrap CI), one line per pulse centre
cen_col = {0.35: MUTED, 0.5: INK, 0.65: INK2}
cen_mk = {0.35: "v", 0.5: "o", 0.65: "^"}
axd = ax_mm(fig, 13, Y3 + 8, 30, 12)
axr = ax_mm(fig, 13, Y3 + 23, 30, 19)
for c in [0.35, 0.5, 0.65]:
    d = s7[s7.pulse_center == c].sort_values("label_noise")
    x = d.label_noise * 100 + (c - 0.5) * 2.0
    axd.plot(x, d.detection, color=cen_col[c], marker=cen_mk[c], ms=2.6, lw=0.8, mfc="white", mew=0.7)
    axr.errorbar(x, d.peak_recall, yerr=[d.peak_recall - d.recall_lo, d.recall_hi - d.peak_recall],
                 color=cen_col[c], marker=cen_mk[c], ms=2.6, mfc="white", mew=0.7, lw=0.8, elinewidth=0.6, capsize=0,
                 label=f"center {c}")
    for _, r in d.iterrows():
        rec("d", f"S7 centre {c}, corruption {r.label_noise:.0%}",
            f"detection {r.detection:.3f}; recall {r.peak_recall:.3f} [{r.recall_lo:.3f}, {r.recall_hi:.3f}]; "
            f"FDR {r.emp_fdr:.3f}; n {int(r.n_reps)}", "summary_S7.csv", f"config={r.config}")
for ax in (axd, axr):
    ax.set_xticks([0, 5, 10, 20])
    ax.set_xlim(-2, 22)
    ygrid(ax)
axd.set_ylim(0.7, 1.03)
axd.set_yticks([0.75, 1.0])
axd.set_xticklabels([])
axd.set_ylabel("Detection")
axr.set_ylim(0.3, 0.8)
axr.set_yticks([0.3, 0.5, 0.7])
axr.set_ylabel("Peak-gene recall")
axr.set_xlabel("Corrupted bridge labels (%)")
axr.legend(loc="upper left", bbox_to_anchor=(-0.36, -0.40), ncol=3, frameon=False, fontsize=FS_SMALL,
           handlelength=1.2, columnspacing=0.7)

# ------------------------------------------------------------------ (e) S8 multi-fate hubs
letter(fig, 51, Y3, "e")
txt(57, Y3 + 0.3, "Multi-fate hubs", fontweight="bold")
ax = ax_mm(fig, 62, Y3 + 9, 20, 33)
# bar: lowest transition-cell recall over the state pairs of the hub (bootstrap CI); circle: mean over pairs;
# text: replicates with recall >= 0.8
for i, (cfg, lab) in enumerate([("S8_f3", "3 fates"), ("S8_f4", "4 fates")]):
    r = s8[s8.config == cfg].iloc[0]
    ax.bar(i, r.hub_recall_mean_min, width=0.6, color=OTHER, lw=0)
    ax.plot([i, i], [r.hub_lo, r.hub_hi], color=INK, lw=0.7)
    ax.plot(i, r.hub_recall_mean_over_pairs, "o", ms=2.6, mfc="white", mec=INK, mew=0.7)
    ax.text(i, 1.0, f"{int(r.reps_ge_0p8)}/{int(r.n_reps)}\n≥ 0.8", ha="center", va="bottom", fontsize=FS_SMALL, linespacing=1.1)
    rec("e", f"hub recall, minimum over pairs, {lab}",
        f"{r.hub_recall_mean_min:.3f} [{r.hub_lo:.3f}, {r.hub_hi:.3f}]; mean over pairs "
        f"{r.hub_recall_mean_over_pairs:.3f}; replicates >= 0.8: {int(r.reps_ge_0p8)}/{int(r.n_reps)}; "
        f"pairs detected {r.pairs_detected:.3f}; pairs flagged {r.frac_pairs_flagged:.3f}",
        "summary_S8_hub.csv", f"config={cfg}")
ax.axhline(0.8, color=MUTED, lw=0.6, ls=(0, (3, 2)))
ax.set_xticks([0, 1])
ax.set_xticklabels(["3 fates", "4 fates"])
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(0, 1.25)
ax.set_yticks([0, 0.4, 0.8])
ax.set_ylabel("Hub recall of transition cells")
ygrid(ax)

# ------------------------------------------------------------------ (f) dyngen
letter(fig, 88, Y3, "f")
txt(94, Y3 + 0.3, "dyngen: transition speed", fontweight="bold")
axd = ax_mm(fig, 100, Y3 + 8, 27, 12)
axr = ax_mm(fig, 100, Y3 + 23, 27, 19)
# top axes: interface detection; bottom axes: program detection (stored Wilson CI prog_lo/prog_hi). The x tick
# labels give the kinetic rate multiplier s and, in brackets, the share of states on the transition edge.
ncol = {1000: "#7a7974", 3000: INK}
sp = {0.5: 0, 1.0: 1, 2.0: 2}
for N in [1000, 3000]:
    d = dyn[dyn.N == N].sort_values("speed")
    x = d.speed.map(sp) + (0.06 if N == 3000 else -0.06)
    axd.plot(x, d.detection, color=ncol[N], marker="o", ms=2.2, lw=0.8, mfc="white", mew=0.7)
    axr.errorbar(x, d.program_detection, yerr=[d.program_detection - d.prog_lo, d.prog_hi - d.program_detection],
                 color=ncol[N], marker="o", ms=2.2, mfc="white", mew=0.7, lw=0.8, elinewidth=0.6, capsize=0,
                 label=f"N = {N:,}")
    for _, r in d.iterrows():
        rec("f", f"dyngen speed {r.speed}, N {N}",
            f"share of states on transition edge {r.frac_states_BC_edge:.3f}; Gate 1 detection {r.detection:.2f} "
            f"({int(round(r.detection * r.n_reps))}/{int(r.n_reps)}); program {r.program_detection:.2f} "
            f"[{r.prog_lo:.3f}, {r.prog_hi:.3f}]", "summary_dyngen.csv", f"config={r.config}")
det_total = int(round((dyn.detection * dyn.n_reps).sum()))
rec("f", "dyngen interfaces located, all 120 datasets", f"{det_total}/{int(dyn.n_reps.sum())}", "summary_dyngen.csv",
    "sum(detection x n_reps)")
share = dyn.groupby("speed").frac_states_BC_edge.first()
for ax in (axd, axr):
    ax.set_xticks([0, 1, 2])
    ax.set_xlim(-0.35, 2.35)
    ygrid(ax)
axd.set_xticklabels([])
axd.set_ylim(0.7, 1.03)
axd.set_yticks([0.75, 1.0])
axd.set_ylabel("Detection")
axr.set_xticklabels([f"{s:g}\n({share[s] * 100:.0f}%)" for s in [0.5, 1.0, 2.0]])
axr.set_ylim(0, 0.8)
axr.set_yticks([0, 0.25, 0.5, 0.75])
axr.set_ylabel("Program detected")
axr.set_xlabel("Speed s (cells in transition)", labelpad=1)
h_, l_ = axr.get_legend_handles_labels()
axd.legend(h_, l_, loc="lower left", ncol=2, frameon=False, fontsize=FS_SMALL, handlelength=1.4,
           columnspacing=0.8, borderaxespad=0.1)

# ------------------------------------------------------------------ (g) exact stochastic (Gillespie) simulations
letter(fig, 133, Y3, "g")
txt(139, Y3 + 0.3, "Exact stochastic kinetics", fontweight="bold")
ax = ax_mm(fig, 157, Y3 + 8, 19, 17)
# share of datasets with a program for pulsed (IFFL) and monotone regulation, with cell labels taken from the
# split time or from the reference centroid (stored Wilson CI prog_lo/prog_hi)
order = [("G_iffl", "time"), ("G_iffl", "centroid"), ("G_mono", "time"), ("G_mono", "centroid")]
labs = ["pulse, time", "pulse, centroid", "monotone, time", "monotone, centroid"]
for i, (cfg, var) in enumerate(order):
    r = gil[(gil.config == cfg) & (gil.variant == var)].iloc[0]
    y = 3 - i
    ax.barh(y, r.program_rate, height=0.6, color=OTHER, lw=0)
    ax.plot([r.prog_lo, r.prog_hi], [y, y], color=INK, lw=0.7)
    rec("g", f"programs reported, {labs[i]} labels", f"{int(r.program)}/{int(r.n_reps)} "
        f"[{r.prog_lo:.3f}, {r.prog_hi:.3f}]; pulse-gene recall {r.iffl_recall}", "summary_gillespie.csv",
        f"config={cfg}, variant={var}: program, prog_lo, prog_hi, iffl_recall")
ax.set_yticks(range(4))
ax.set_yticklabels(labs[::-1])
ax.set_xlim(0, 1.1)
ax.set_xticks([0, 0.5, 1])
ax.set_xlabel("Program reported")
xgrid(ax)
# monotone-gene calls by half-life tercile: panel sources only (the list `lines` is assembled but not drawn;
# the figure shows the pooled count below)
terc = gter[gter.config.isin(["G_mono", "G_iffl"])].groupby("half_life_tercile")[["calls", "tests"]].sum()
lines = ["Monotone-gene bell/valley calls:"]
for t, lab in zip([1, 2, 3], ["1–2.2 h", "2.2–4.6 h", "4.6–10 h"]):
    k, n = int(terc.loc[t, "calls"]), int(terc.loc[t, "tests"])
    lo, hi = wilson(k, n)
    lines.append(f"half-life {lab}: {k}/{n:,}")
    rec("g", f"monotone-gene bell/valley calls, half-life tercile {lab}", f"{k}/{n} (Wilson upper {hi:.5f})",
        "figures/fig_gillespie_source.csv", f"half_life_tercile={t}: sum of calls, tests over 4 runs",
        "Wilson CI computed on the stored counts")
tot_k = int(gil.mono_calls.sum())
tot_n = int(gil.mono_tests.sum())
lo, hi = wilson(tot_k, tot_n)
lines.append(f"all: {tot_k}/{tot_n:,} (≤ {hi * 100:.3f}%)")
rec("g", "monotone-gene calls, pooled", f"{tot_k}/{tot_n} (Wilson upper {hi:.5f})", "summary_gillespie.csv",
    "sum(mono_calls), sum(mono_tests)", "Wilson upper bound 0.016% as reported")
txt(139, Y3 + 38, f"Monotone: {tot_k} / {tot_n:,} calls", fontsize=FS_SMALL, color=INK2)

# composition of the programs reported without a pulse (per-replicate table)
rr = pd.read_csv(D / "results_replicates.csv", low_memory=False)
gm = rr[(rr.config == "G_mono") & (rr.program == True)]  # noqa: E712
mono_cols = [c for c in rr.columns if c.startswith("score_calls_mono_")]
for _, r in gm.iterrows():
    rec("g", f"no-pulse program, seed {int(r.seed)}, {r.variant} labels",
        f"background genes {int(r.score_calls_background)}; monotone genes {int(r[mono_cols].sum())}; "
        f"glmGamPoi calls {int(r.glm_n_bell + r.glm_n_valley)}; p {r.p_boundary}", "results_replicates.csv",
        "config=G_mono, program=True: score_calls_background, score_calls_mono_*, glm_n_bell+glm_n_valley")

out = save(fig, "figS1_simulations")
pd.DataFrame(src).to_csv(PANEL_SOURCES / "S1_panel_sources.csv", index=False)
print(out)
