"""Extended Data Fig. 16 (file name figS11): sensitivity of the interface test and of the held-out gene calls to the
annotation and to the interface-test parameters k and m, at the four focal boundaries.

Stored inputs only; paths relative to work_dir:
  labels/summary_gate1.csv       (a) label perturbations through the interface test on the full-depth and the
                                 count-split training-part representations; Jaccard with percentile-bootstrap CIs
                                 (robustness/labels/summarize.py)
  labels/summary_gate2.csv       (b) held-out bell-gene recall on the count-split test part
  labels/gate1_frozen_runs.csv   boundary-zone sizes (panel sources only)
  parameters/sweep_summary.csv   (c) k x m sweep: interface-test decision, gateway cells, calls T
                                 (robustness/parameters/summarize_sweep.py)
Representation names in the stored tables: "frozen X_bmi_joint" = full-depth BMI-scVI latent, "training fold
Z_train" = latent trained on the count-split training part. Perturbation codes: flip = random A<->B swap in the
boundary zone, ranked_flip = swap of the cells with the highest gateway score, majority = 30-NN majority vote,
leiden_r* = Leiden clusters at that resolution.
The published-label set sizes in B (full-depth / training part) are fixed numbers written to the panel sources;
a few caption statements are written there as fixed text from the run summaries.

Writes <figures_dir>/supp/figS11_labels_params.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S11_panel_sources.csv.
Run: python analysis/supplement/figures/figS11_labels_params.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from supp_style import *  # noqa: F401,F403,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

LAB_DIR = "labels"
PAR_DIR = "parameters"
G1 = pd.read_csv(P.out(LAB_DIR) / "summary_gate1.csv")
G2 = pd.read_csv(P.out(LAB_DIR) / "summary_gate2.csv")
SW = pd.read_csv(P.out(PAR_DIR) / "sweep_summary.csv")

rows_src = []


def src(panel, quantity, value, source_file, field, note=""):
    rows_src.append(dict(figure="S11", panel=panel, quantity=quantity, value=value, source_file=source_file,
                         source_field=field, note=note))


# focal boundaries: (key in the stored tables, dataset, boundary, published-label gateway cells on the full-depth
# and on the training-part representation)
B = [("wot_MET_IPS", "WOT serum", "MET–iPSC", 66, 81),
     ("panc_PE_Alpha", "Pancreas E15.5", "Pre-endocrine–Alpha", 159, 211),
     ("panc_PE_Beta", "Pancreas E15.5", "Pre-endocrine–Beta", 162, 168),
     ("gast_APS_DE", "Gastrulation", "APS–DE", 1005, 1226)]
# boundaries marked "†" (some perturbations fail the interface test); only the keys are used
SENS = {"wot_MET_IPS": "annotation-sensitive\n(full-depth)", "gast_APS_DE": "annotation-sensitive\n(training part)"}

FIG_H = 155
fig = figure(FIG_H)
X0 = [17, 58, 99, 140]
WD = 37

# ------------------------------------------------------------ (a) Interface-test Jaccard under label perturbations
# x position of each (perturbation, level); points: full-depth (filled circles) and training-part (open squares)
# representation; the number of passing runs is printed in the grey strip when not all runs pass
XA = {("flip", 0.05): 0, ("flip", 0.10): 1, ("flip", 0.20): 2,
      ("ranked_flip", 0.05): 3.5, ("ranked_flip", 0.10): 4.5, ("ranked_flip", 0.20): 5.5,
      ("majority", 0.05): 7, ("majority", 0.10): 8, ("majority", 0.20): 9,
      ("leiden_r0.5", 0.5): 10.5, ("leiden_r1", 1.0): 11.5, ("leiden_r2", 2.0): 12.5}
XAL = ["5", "10", "20", "5", "10", "20", "5", "10", "20", "0.5", "1", "2"]
GRP = [(1, "rand."), (4.5, "top"), (8, "maj."), (11.5, "Leiden")]
letter(fig, 0, 2, "a")
for j, (bk, dlab, blab, n0, n0t) in enumerate(B):
    ax = ax_mm(fig, X0[j], 14, WD, 30)
    for rep, mk, dx, fill in (("frozen X_bmi_joint", "o", -0.17, True), ("training fold Z_train", "s", 0.17, False)):
        sub = G1[(G1.rep == rep) & (G1.boundary == bk)]
        for _, r in sub.iterrows():
            key = (r.perturbation, round(float(r.level), 2))
            if key not in XA:
                continue
            x = XA[key] + dx
            y = float(r.jaccard_mean)
            if not np.isnan(r.jaccard_ci_lo):
                ax.plot([x, x], [r.jaccard_ci_lo, r.jaccard_ci_hi], color=BLUE, lw=0.6, zorder=2)
            ax.plot([x], [y], marker=mk, ms=2.6, mfc=BLUE if fill else SURF, mec=BLUE, mew=0.7, ls="", zorder=3)
            npass, nrun = (int(v) for v in r.gate1_pass.split("/"))
            if npass < nrun:
                ax.text(x - dx, -0.10 if fill else -0.25, f"{npass}", ha="center", va="center", fontsize=FS_SMALL,
                        color=INK2)
            ci = "" if np.isnan(r.jaccard_ci_lo) else f" [{r.jaccard_ci_lo:.2f}, {r.jaccard_ci_hi:.2f}]"
            src("a", f"{dlab} {blab}, {rep}, {r.perturbation} {r.level}: Jaccard{ci}; Gate 1 passes; mean gateway cells",
                f"{y:.2f}{ci}; {r.gate1_pass}; {r.n_gateway_mean:.0f}", f"{LAB_DIR}/summary_gate1.csv",
                f"rep={rep}; boundary={bk}; perturbation={r.perturbation}; level={r.level}; jaccard_mean, "
                "jaccard_ci_lo, jaccard_ci_hi, gate1_pass, n_gateway_mean")
    ax.set_xlim(-0.7, 13.2)
    ax.set_ylim(-0.36, 1.05)
    ax.axhspan(-0.36, -0.02, color=NEUTRAL, lw=0, zorder=0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks(list(XA.values()))
    ax.set_xticklabels(XAL, fontsize=5.1)
    ax.tick_params(axis="x", length=1.5, pad=1)
    for xv in (2.75, 6.25, 9.75):
        ax.axvline(xv, color=GRID, lw=0.5, zorder=0)
    ax.axhline(0, color=GRID, lw=0.5, zorder=0)
    for xg, g in GRP:
        ax.text(xg, -0.13, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.4, color=INK2)
    if j == 0:
        ax.set_ylabel("Jaccard with published-label set")
        ax.set_yticks([-0.25, -0.10, 0, 0.5, 1.0])
        ax.set_yticklabels(["training", "full-depth", "0", "0.5", "1.0"])
        ax.get_yticklabels()[0].set_color(INK2)
        ax.get_yticklabels()[1].set_color(INK2)
    else:
        ax.set_yticklabels([])
    ax.set_title(f"{dlab}\n{blab}{' †' if bk in SENS else ''}", fontsize=FS, color=INK, loc="left", pad=2)

# ------------------------------------------------------------ (b) held-out bell-gene recall
letter(fig, 0, 52, "b")
# recall of the published-label bell genes after random relabeling (5-20%) or Leiden relabeling at resolution 1.0
XB = {("flip", 0.05): 0, ("flip", 0.10): 1, ("flip", 0.20): 2, ("leiden_r1", 1.0): 3.4}
G2map = {"wot_MET_IPS": "wot_MET_IPS", "panc_PE_Alpha": "panc_PE_Alpha", "panc_PE_Beta": "panc_PE_Beta",
         "gast_APS_DE": "gast_APS_DE"}
NB = {}
for j, (bk, dlab, blab, n0, n0t) in enumerate(B):
    ax = ax_mm(fig, X0[j], 63, WD, 24)
    sub = G2[G2.boundary == G2map[bk]]
    nb0 = int(sub.n_bell0.iloc[0])
    NB[bk] = nb0
    for _, r in sub.iterrows():
        key = (r.perturbation, round(float(r.level), 2))
        if key not in XB:
            continue
        x = XB[key]
        y = float(r.bell_recall_mean)
        if not np.isnan(r.bell_recall_ci_lo):
            ax.plot([x, x], [r.bell_recall_ci_lo, r.bell_recall_ci_hi], color=INK, lw=0.6, zorder=2)
        ax.plot([x], [y], marker="s", ms=2.8, mfc=INK, mec=INK, ls="", zorder=3)
        ci = "" if np.isnan(r.bell_recall_ci_lo) else f" [{r.bell_recall_ci_lo:.2f}, {r.bell_recall_ci_hi:.2f}]"
        src("b", f"{dlab} {blab}, {r.perturbation} {r.level}: bell recall{ci} of {nb0}; Gate 1 passes (training part)",
            f"{y:.2f}{ci}; {r.gate1_pass_train}", f"{LAB_DIR}/summary_gate2.csv",
            f"boundary={bk}; perturbation={r.perturbation}; level={r.level}; bell_recall_mean, bell_recall_ci_lo, "
            "bell_recall_ci_hi, n_bell0, gate1_pass_train")
    ax.set_xlim(-0.6, 4.0)
    ax.set_ylim(-0.05, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks(list(XB.values()))
    ax.set_xticklabels(["5", "10", "20", "Leiden"])
    ax.axvline(2.7, color=GRID, lw=0.5, zorder=0)
    ax.text(1.0, -0.2, "random relabeling (%)", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=FS_SMALL, color=INK2)
    ygrid(ax)
    if j == 0:
        ax.set_ylabel("Bell genes recovered")
    else:
        ax.set_yticklabels([])
    ax.set_title(f"{dlab} {blab}", fontsize=FS, color=INK, loc="left", pad=2)

# ------------------------------------------------------------ (c) k x m sweep
letter(fig, 0, 99, "c")
for j, (bk, dlab, blab, n0, n0t) in enumerate(B):
    ax = ax_mm(fig, X0[j] + 3, 108, WD - 3, 28)
    sub = SW[SW.boundary == bk]
    # cell colour: passed on both representations / on one / on neither; the locked setting (k = 30, m = 3) is
    # outlined and shows gateway cells (full-depth / training part) and the test-part call count T
    for _, r in sub.iterrows():
        ci = [15, 30, 50].index(int(r.k))
        mi = [2, 3, 4].index(int(r.m))
        yy = 2 - ci
        fz, tr = bool(r.frozen_passed), bool(r.train_passed)
        col = BLUE if (fz and tr) else (SEQ_BLUE_STEPS[3] if (fz or tr) else NEUTRAL)  # step 250: ordinal light end >= 2:1
        ax.add_patch(plt.Rectangle((mi - 0.47, yy - 0.45), 0.94, 0.9, facecolor=col,
                                   edgecolor=INK if (r.k == 30 and r.m == 3) else "none", lw=0.9, zorder=1))
        tc = SURF if (fz and tr) else INK
        gtxt = f"{int(r.frozen_n_gateway) if fz else '–'}/{int(r.train_n_gateway) if tr else '–'}"
        ttxt = f"T = {int(r['T'])}" if tr else ""
        if r.k == 30 and r.m == 3:   # locked setting: the one labelled cell
            ax.text(mi, yy + 0.17 if tr else yy, gtxt, ha="center", va="center", fontsize=FS_SMALL, color=tc)
            ax.text(mi, yy - 0.2, ttxt, ha="center", va="center", fontsize=FS_SMALL, color=tc)
        src("c", f"{dlab} {blab} k={int(r.k)} m={int(r.m)}: Gate 1 frozen/training; gateway cells frozen/training; "
            "T (bell/valley)", f"{'pass' if fz else 'fail'}/{'pass' if tr else 'fail'}; {gtxt}; "
            f"{int(r['T'])} ({int(r.n_bell)}/{int(r.n_valley)})", f"{PAR_DIR}/sweep_summary.csv",
            f"boundary={bk}; k={int(r.k)}; m={int(r.m)}; frozen_passed, train_passed, frozen_n_gateway, "
            "train_n_gateway, T, n_bell, n_valley")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 2.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["m = 2", "m = 3", "m = 4"])
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["k = 15", "k = 30", "k = 50"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.set_ticks_position("top")
    ax.set_title(f"{dlab} {blab}", fontsize=FS, color=INK, loc="left", pad=11)

leg = [Line2D([], [], marker="o", ls="", ms=2.6, mfc=BLUE, mec=BLUE, label="full-depth representation (a)"),
       Line2D([], [], marker="s", ls="", ms=2.6, mfc=SURF, mec=BLUE, mew=0.7,
              label="training-part representation (a)"),
       Patch(facecolor=BLUE, label="Interface test passed in both representations (c)"),
       Patch(facecolor=SEQ_BLUE_STEPS[3], label="passed in one (c)"),
       Patch(facecolor=NEUTRAL, label="failed in both (c)"),
       Patch(facecolor=SURF, edgecolor=INK, lw=0.9, label="locked setting k = 30, m = 3 (c)")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(12 / 180, 1 - 141 / FIG_H), ncol=3, frameon=False,
           fontsize=FS_SMALL, columnspacing=1.2, handletextpad=0.4)

FR = pd.read_csv(P.out(LAB_DIR) / "gate1_frozen_runs.csv")
for bk, dlab, blab, n0, n0t in B:
    nom = int(FR[(FR.boundary == bk)].n_omega.iloc[0])
    src("a", f"{dlab} {blab}: boundary-zone cells on the frozen representation", str(nom), f"{LAB_DIR}/gate1_frozen_runs.csv",
        f"boundary={bk}; n_omega")
    src("a", f"{dlab} {blab}: published-label gateway cells, frozen / training part", f"{n0} / {n0t}",
        f"{LAB_DIR}/summary_gate1.csv", "perturbation=none; n_gateway_mean (frozen X_bmi_joint / training fold Z_train)")
src("a", "cause of WOT failures: ordering (assortativity) check; APS-DE failures: coherence J below 0.5",
    "WOT p 0.03-0.05 vs alpha 0.01; APS-DE J 0.36-0.49 (training part), 0.488-0.499 (frozen, 20%)",
    f"{LAB_DIR} (run summary)", "why Gate 1 fails when it does")
src("b", "WOT published-label bell genes come from a channel-adjusted model (43 bell, 34 valley)", "43 / 34",
    f"{LAB_DIR} (run summary)", "WOT published-label gene calls (channel-adjusted model)")
src("c", "every sweep failure comes from the ordering (assortativity) check", "AUROC 0.59-0.80, p 0.03-0.12",
    f"{PAR_DIR} (run summary)", "sweep, Gate 1")
save(fig, "figS11_labels_params")
out = PANEL_SOURCES / "S11_panel_sources.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["figure", "panel", "quantity", "value", "source_file", "source_field", "note"])
    w.writeheader()
    w.writerows(rows_src)
print("wrote", out, len(rows_src), "rows")
