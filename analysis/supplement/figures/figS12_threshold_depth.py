"""Extended Data Fig. 17 (file name figS12): BMI graph stability across ON/OFF thresholds tau_UMI and sequencing
depths.

Stored inputs only (no graph is rebuilt and no model retrained here); paths relative to work_dir:
  graph_comparison/complement_edges.csv, audit/<atlas>_edge_phi.npz, graphs/<atlas>_bmi_tau2.npz
      (a) phi of every neighbour slot of the six atlas graphs; retained edges = weight > 0
      (representations/graph_comparison/audit_measure.py, run_real.py)
  threshold_depth/complement_edges.csv   (b, c) the 25 threshold / depth graphs (robustness/threshold_depth/)
  threshold_depth/gate1_metrics.csv      (d-f) interface test, Jaccard with the full-depth set, contact ratio
  threshold_depth/gene_metrics.csv       (e) count-split gene tests on the pancreas training part
  threshold_depth/gate1_component_diagnostics.csv (f) WOT ordering (assortativity) test p
Arm codes: tau1/tau2/tau3 = tau_UMI 1-3 at full depth; ds75/ds50/ds25 = counts downsampled to 75/50/25%;
base_s2/base_s3 = tau_UMI = 2 retrained with seeds 2 and 3 (with tau2 they give the retraining band);
rawumi_tau2 / tau2_p100_raw = graph built on the recovered raw WOT UMIs; "reference" = the full-depth model.
The asserts fix the reported edge totals (17,845,511 retained edges, none with phi < 0) and the 24 reversal tests.
A few caption statements are written to the panel sources as fixed text from the run summaries.

Writes <figures_dir>/supp/figS12_threshold_depth.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S12_panel_sources.csv.
Run: python analysis/supplement/figures/figS12_threshold_depth.py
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

GRAPHS = "graph_comparison"
THR = "threshold_depth"
CE17 = pd.read_csv(P.out(GRAPHS) / "complement_edges.csv")
CE26 = pd.read_csv(P.out(THR) / "complement_edges.csv")
G1 = pd.read_csv(P.out(THR) / "gate1_metrics.csv")
GM = pd.read_csv(P.out(THR) / "gene_metrics.csv")
DG = pd.read_csv(P.out(THR) / "gate1_component_diagnostics.csv")

rows_src = []


def src(panel, quantity, value, source_file, field, note=""):
    rows_src.append(dict(figure="S12", panel=panel, quantity=quantity, value=value, source_file=source_file,
                         source_field=field, note=note))


FIG_H = 163
fig = figure(FIG_H)

# ---------------------------------------------------------------- (a) phi of retained edges, six atlas graphs
ATL = [("wot_serum", "WOT serum"), ("wot_2i", "WOT 2i/LIF"), ("gastrulation", "Gastrulation"),
       ("pancreas", "Pancreas E15.5"), ("pancreas_e14", "Pancreas E14.5"), ("kidney", "Kidney")]
axa = ax_mm(fig, 24, 8, 44, 34)
letter(fig, 0, 2, "a")
tot_edges, tot_neg = 0, 0
for i, (key, lab) in enumerate(ATL):
    phi = np.load(P.out(GRAPHS) / f"audit/{key}_edge_phi.npz")["phi"]
    w = np.load(P.out(GRAPHS) / f"graphs/{key}_bmi_tau2.npz")["w"]
    assert phi.shape == w.shape
    act = phi[w > 0].astype(float)
    r = CE17[CE17.atlas == key].iloc[0]
    assert len(act) == int(r.n_edges_active), (key, len(act), r.n_edges_active)
    assert abs(act.min() - r.min_phi_active) < 1e-6 and int((act < 0).sum()) == int(r.n_edges_phi_neg_active) == 0
    q01, q25, q50, q75, q99 = np.quantile(act, [0.01, 0.25, 0.5, 0.75, 0.99])
    yi = len(ATL) - 1 - i
    axa.plot([q01, q99], [yi, yi], color=INK2, lw=0.6, zorder=1)
    axa.add_patch(plt.Rectangle((q25, yi - 0.28), q75 - q25, 0.56, facecolor=OTHER, edgecolor=INK2, lw=0.5, zorder=2))
    axa.plot([q50, q50], [yi - 0.28, yi + 0.28], color=INK, lw=0.9, zorder=3)
    axa.plot([act.min()], [yi], marker="x", ms=3.2, mew=0.8, color=INK, zorder=4)
    tot_edges += len(act)
    tot_neg += int((act < 0).sum())
    for nm, v in (("phi 1st percentile", q01), ("phi lower quartile", q25), ("phi median", q50),
                  ("phi upper quartile", q75), ("phi 99th percentile", q99)):
        src("a", f"{lab}: {nm} of retained edges", f"{v:.3f}", f"{GRAPHS}/audit/{key}_edge_phi.npz; "
            f"{GRAPHS}/graphs/{key}_bmi_tau2.npz", "phi[w > 0]", "display quantile of stored per-edge values")
    src("a", f"{lab}: minimum phi of retained edges", f"{r.min_phi_active:.4f}", f"{GRAPHS}/complement_edges.csv",
        f"atlas={key}; min_phi_active")
    src("a", f"{lab}: retained edges / edges with phi < 0", f"{int(r.n_edges_active)} / {int(r.n_edges_phi_neg_active)}",
        f"{GRAPHS}/complement_edges.csv", "n_edges_active; n_edges_phi_neg_active")
    src("a", f"{lab}: fraction of retained genes ON (tau_UMI = 2)", f"{r.binary_density:.4f}",
        f"{GRAPHS}/complement_edges.csv", "binary_density")
assert tot_edges == 17845511 and tot_neg == 0
src("a", "all six atlas graphs: retained edges, edges with phi < 0", f"{tot_edges}; {tot_neg}",
    f"{GRAPHS}/complement_edges.csv", "sum n_edges_active; sum n_edges_phi_neg_active")
axa.axvline(0, color=INK2, lw=0.6, ls=(0, (2, 2)))
axa.set_xlim(-0.08, 0.58)
axa.set_ylim(-0.6, len(ATL) - 0.4)
axa.set_yticks(range(len(ATL)))
axa.set_yticklabels([lab for _, lab in ATL][::-1])
axa.tick_params(axis="y", length=0)
axa.spines["left"].set_visible(False)
axa.set_xlabel("φ of retained edges")
xgrid(axa)

# ---------------------------------------------------------------- (b, c) threshold / depth graph variants
DES = [("pancreas_full", "Pancreas E15.5", "o"), ("pancreas_split", "Pancreas, training fold", "s"),
       ("gastrulation", "Gastrulation", "^"), ("wot_serum", "WOT serum", "D")]
XG = {"tau1_p100": 0, "tau2_p100": 1, "tau3_p100": 2, "tau2_p75": 3.4, "tau2_p50": 4.4, "tau2_p25": 5.4,
      "tau2_p100_raw": 6.8}
XGL = ["1", "2", "3", "75", "50", "25", "raw"]
axb = ax_mm(fig, 84, 8, 40, 30)
axc = ax_mm(fig, 138, 8, 40, 30)
letter(fig, 76, 2, "b")
letter(fig, 130, 2, "c")
offs = {"pancreas_full": -0.21, "pancreas_split": -0.07, "gastrulation": 0.07, "wot_serum": 0.21}
for d, lab, mk in DES:
    sub = CE26[CE26.design == d]
    for _, r in sub.iterrows():
        x = XG[r.graph] + offs[d]
        axb.plot([x], [100 * r.binary_density], marker=mk, ms=2.8, mfc=INK2, mec=INK2, ls="", zorder=3)
        axc.plot([x], [r.min_phi_active], marker=mk, ms=2.8, mfc=INK2, mec=INK2, ls="", zorder=3)
        src("b", f"{lab} graph {r.graph}: fraction of retained genes ON", f"{r.binary_density:.4f}",
            f"{THR}/complement_edges.csv", f"design={d}; graph={r.graph}; binary_density")
        src("c", f"{lab} graph {r.graph}: minimum phi / edges with phi < 0 of {int(r.n_edges_active)}",
            f"{r.min_phi_active:.4f} / {int(r.n_edges_phi_neg_active)}", f"{THR}/complement_edges.csv",
            f"design={d}; graph={r.graph}; min_phi_active; n_edges_phi_neg_active")
assert int(CE26.n_edges_phi_neg_active.sum()) == 0 and len(CE26) == 25
for ax in (axb, axc):
    ax.set_xticks([XG[k] for k in XG])
    ax.set_xticklabels(XGL)
    ax.set_xlim(-0.6, 7.4)
    ax.axvline(2.7, color=GRID, lw=0.6)
    ax.axvline(6.1, color=GRID, lw=0.6)
    ygrid(ax)
    ax.text(1.0, -0.13, "τ (UMIs)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS_SMALL,
            color=INK2)
    ax.text(4.4, -0.13, "depth (%)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS_SMALL,
            color=INK2)
    ax.text(6.8, -0.13, "UMI", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS_SMALL,
            color=INK2)
axb.set_yscale("log")
axb.set_ylim(0.8, 25)
axb.set_yticks([1, 2, 5, 10, 20])
axb.set_yticklabels(["1", "2", "5", "10", "20"])
axb.set_ylabel("Genes ON per cell (%)")
axc.set_ylim(0, 0.25)
axc.axhline(0, color=INK2, lw=0.6, ls=(0, (2, 2)))
axc.set_ylabel("Minimum φ of retained edges")
leg_d = [Line2D([], [], marker=mk, ls="", ms=2.8, mfc=INK2, mec=INK2, label=lab) for _, lab, mk in DES]
fig.legend(handles=leg_d, loc="upper left", bbox_to_anchor=(82 / 180, 1 - 46.0 / FIG_H), ncol=4, frameon=False,
           fontsize=FS_SMALL, columnspacing=1.0, handletextpad=0.3)

# ---------------------------------------------------------------- (d) Jaccard with the full-depth set, full data
X_ARMS = ["tau1", "tau2", "tau3", "ds75", "ds50", "ds25"]
X_POS = np.array([0, 1, 2, 3.4, 4.4, 5.4])
X_LAB = ["1", "2", "3", "75", "50", "25"]
BAND = ["tau2", "base_s2", "base_s3"]
FULL = [("pancreas_full", "Ngn3 high EP|Pre-endocrine", "Pancreas E15.5", "Ngn3 high EP–Pre-endocrine"),
        ("pancreas_full", "Pre-endocrine|Alpha", "Pancreas E15.5", "Pre-endocrine–Alpha"),
        ("pancreas_full", "Pre-endocrine|Beta", "Pancreas E15.5", "Pre-endocrine–Beta"),
        ("gastrulation", "Haematoendothelial progenitors|Mixed mesoderm", "Gastrulation",
         "Haemato-endo.–Mixed meso."),
        ("wot_serum", "MET|IPS", "WOT serum", "MET–iPSC")]
CS = INK2  # contact-set series


def frame(ax, first, ylab):
    """Shared x axis (tau_UMI arms, then depth arms), y range 0-1 and grid for panels (d) and (e)."""
    ax.set_xlim(-0.6, 5.9)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks(X_POS)
    ax.set_xticklabels(X_LAB)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    if first:
        ax.set_ylabel(ylab)
    else:
        ax.set_yticklabels([])
    ax.axvline(2.7, color=GRID, lw=0.6, zorder=0)
    ygrid(ax)
    ax.text(1.0, -0.17, "τ (UMIs)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS_SMALL,
            color=INK2)
    ax.text(4.4, -0.17, "depth (%)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=FS_SMALL,
            color=INK2)


def series(ax, d, col, color, mk, dx, passed_col="passed", hollow_if_fail=True):
    """One marker per arm of X_ARMS at value d[col] (missing = 0); hollow when d[passed_col] is false."""
    for x, arm in zip(X_POS, X_ARMS):
        r = d[d.arm == arm]
        if not len(r):
            continue
        r = r.iloc[0]
        y = 0.0 if pd.isna(r[col]) else float(r[col])
        ok = bool(r[passed_col]) if (passed_col in r and hollow_if_fail) else True
        ax.plot([x + dx], [y], marker=mk, ms=3.0, mfc=color if ok else SURF, mec=color, mew=0.8, ls="", zorder=4)


def band(ax, d, col, color, filled):
    """Range of d[col] over the three tau_UMI = 2 retrainings (BAND): shaded band or two dashed lines; returns it."""
    b = d[d.arm.isin(BAND)][col].astype(float).fillna(0.0)
    lo, hi = b.min(), b.max()
    if filled:
        ax.axhspan(lo, max(hi, lo + 0.008), color=color, alpha=0.18, lw=0, zorder=1)
    else:
        for yv in (lo, hi):
            ax.axhline(yv, color=color, lw=0.6, ls=(0, (3, 2)), zorder=2)
    return lo, hi


letter(fig, 0, 54, "d")
for j, (d, b, dlab, blab) in enumerate(FULL):
    ax = ax_mm(fig, 14 + j * 33.2, 62, 29, 30)
    sub = G1[(G1.design == d) & (G1.boundary == b)]
    lo, hi = band(ax, sub, "J_gw_ref", BLUE, True)
    loC, hiC = band(ax, sub, "J_C_ref", CS, False)
    series(ax, sub.assign(passed=True), "J_C_ref", CS, "D", 0.14)
    series(ax, sub, "J_gw_ref", BLUE, "o", -0.14)
    frame(ax, j == 0, "Jaccard with full-depth set")
    ax.set_title(f"{dlab}\n{blab}", fontsize=FS, color=INK, loc="left", pad=2)
    src("d", f"{dlab} {blab}: retraining band (tau_UMI = 2, three seeds), gateway set", f"{lo:.2f}–{hi:.2f}",
        f"{THR}/gate1_metrics.csv", "J_gw_ref over arms tau2, base_s2, base_s3")
    src("d", f"{dlab} {blab}: retraining band, contact set", f"{loC:.2f}–{hiC:.2f}", f"{THR}/gate1_metrics.csv",
        "J_C_ref over arms tau2, base_s2, base_s3")
    for _, r in sub.iterrows():
        if r.arm in X_ARMS:
            src("d", f"{dlab} {blab} arm {r.arm}: gateway-set / contact-set Jaccard; Gate 1; localized; |G|",
                f"{r.J_gw_ref:.3f} / {r.J_C_ref:.3f}; {'pass' if r.passed else 'fail'}; "
                f"{'below null q05' if r.below_null_q05 else 'not below'}; {int(r.n_gateway)}",
                f"{THR}/gate1_metrics.csv", f"design={d}; boundary={b}; arm={r.arm}; J_gw_ref; J_C_ref; passed; "
                "below_null_q05; n_gateway")

# ---------------------------------------------------------------- (e) pancreas training fold
letter(fig, 0, 102, "e")
fig.text(6.0 / (fig.get_size_inches()[0] / MM), 1 - 103.5 / (fig.get_size_inches()[1] / MM), "Pancreas count-split training part", fontsize=FS, fontweight="bold", color=INK, va="center")
SPL = [("Ngn3 high EP|Pre-endocrine", "Ngn3 high EP–Pre-endocrine"), ("Pre-endocrine|Alpha", "Pre-endocrine–Alpha"),
       ("Pre-endocrine|Beta", "Pre-endocrine–Beta")]
for j, (b, blab) in enumerate(SPL):
    ax = ax_mm(fig, 14 + j * 33.2, 110, 29, 30)
    sub = G1[(G1.design == "pancreas_split") & (G1.boundary == b)]
    lo, hi = band(ax, sub, "J_gw_ref", BLUE, True)
    g = GM[GM.boundary == b].copy()
    g["passed"] = g["n_gateway"] > 0
    loR, hiR = band(ax, g, "bell_recall", INK2, False)
    series(ax, g, "bell_recall", INK2, "s", 0.14)
    # localization lost (contact ratio not below null 5th percentile): hollow gateway marker with ring
    for x, arm in zip(X_POS, X_ARMS):
        r = sub[sub.arm == arm].iloc[0]
        ax.plot([x - 0.14], [r.J_gw_ref], marker="o", ms=3.0, mfc=BLUE if r.below_null_q05 else SURF, mec=BLUE,
                mew=0.8, ls="", zorder=4)
    frame(ax, j == 0, "Overlap with τ = 2 reference")
    ax.set_title(blab.replace("Pre-endocrine", "Pre-endo"), fontsize=FS, color=INK, loc="left", pad=2)
    src("e", f"training fold {blab}: retraining band, gateway set", f"{lo:.2f}–{hi:.2f}", f"{THR}/gate1_metrics.csv",
        "design=pancreas_split; J_gw_ref over tau2, base_s2, base_s3")
    src("e", f"training fold {blab}: retraining band, bell recall", f"{loR:.2f}–{hiR:.2f}", f"{THR}/gene_metrics.csv",
        "bell_recall over tau2, base_s2, base_s3")
    for _, r in sub.iterrows():
        if r.arm in X_ARMS:
            src("e", f"training fold {blab} arm {r.arm}: gateway Jaccard; localized; |G|",
                f"{r.J_gw_ref:.3f}; {'below null q05' if r.below_null_q05 else 'NOT below null q05'}; {int(r.n_gateway)}",
                f"{THR}/gate1_metrics.csv", f"design=pancreas_split; boundary={b}; arm={r.arm}")
    for _, r in g.iterrows():
        if r.arm in X_ARMS:
            src("e", f"training fold {blab} arm {r.arm}: bell recall; bell/valley calls; reversals",
                f"{r.bell_recall:.2f}; {int(r.n_bell)}/{int(r.n_valley)}; {int(r.direction_reversals)}",
                f"{THR}/gene_metrics.csv", f"boundary={b}; arm={r.arm}; bell_recall; n_bell; n_valley; "
                "direction_reversals")
rev = GM[GM.arm.isin(X_ARMS + ["base_s2", "base_s3"])]
assert len(rev) == 24 and int(rev.direction_reversals.sum()) == 0
src("e", "bell-valley reversals over arm x boundary tests", f"{int(rev.direction_reversals.sum())} of {len(rev)}",
    f"{THR}/gene_metrics.csv", "direction_reversals, arms tau1-3, base_s2, base_s3, ds75-25")

# ---------------------------------------------------------------- (f) WOT serum MET-iPSC
letter(fig, 113, 102, "f")
WARMS = [("reference", "full-depth (primary)"), ("tau2", "τ 2, seed 1"), ("base_s2", "τ 2, seed 2"),
         ("base_s3", "τ 2, seed 3"), ("tau1", "τ 1"), ("tau3", "τ 3"), ("ds75", "75% depth"),
         ("ds50", "50% depth"), ("ds25", "25% depth"), ("rawumi_tau2", "raw-UMI graph")]
wg = G1[G1.design == "wot_serum"]
axf1 = ax_mm(fig, 136, 110, 19, 33)
axf2 = ax_mm(fig, 159, 110, 19, 33)
nW = len(WARMS)
for i, (arm, lab) in enumerate(WARMS):
    yi = nW - 1 - i
    r = wg[wg.arm == arm].iloc[0]
    dg = DG[DG.arm == arm].iloc[0]
    ok = bool(r.passed)
    axf1.plot([r.contact_ratio], [yi], marker="o", ms=3.0, mfc=BLUE, mec=BLUE, ls="", zorder=3)
    axf2.plot([dg.assort_p], [yi], marker="o", ms=3.0, mfc=BLUE if ok else SURF, mec=BLUE, mew=0.8, ls="", zorder=3)
    W, Hf = fig.get_size_inches() / MM
    fig.text(134.5 / W, 1 - (110 + (i + 0.5) * 33 / nW) / Hf, lab, fontsize=FS_SMALL, color=INK, ha="right",
             va="center")
    src("f", f"WOT serum {arm}: contact ratio; null 5th percentile; contact cells",
        f"{r.contact_ratio:.4f}; {r.null_q05_frozen:.3f}; {int(r.n_contact)}", f"{THR}/gate1_metrics.csv",
        f"design=wot_serum; arm={arm}; contact_ratio; null_q05_frozen; n_contact")
    src("f", f"WOT serum {arm}: assortativity p; Gate 1", f"{dg.assort_p:.4f}; {'pass' if ok else 'fail'}",
        f"{THR}/gate1_component_diagnostics.csv; {THR}/gate1_metrics.csv", f"arm={arm}; assort_p; passed")
nullq = float(wg.null_q05_frozen.iloc[0])
axf1.axvline(nullq, color=INK2, lw=0.6, ls=(0, (3, 2)))
axf1.text(nullq * 0.88, 0.0, "null 5th percentile", ha="right", va="bottom", rotation=90, fontsize=FS_SMALL,
          color=INK2)
axf1.set_xscale("log")
axf1.set_xlim(0.01, 0.4)
axf1.set_xticks([0.01, 0.1])
axf1.set_xticklabels(["0.01", "0.1"])
axf1.set_xlabel("Contact ratio")
axf2.axvline(0.01, color=INK2, lw=0.6, ls=(0, (3, 2)))
axf2.text(0.0108, nW - 0.45, "α = 0.01", ha="left", va="bottom", clip_on=False, fontsize=FS_SMALL, color=INK2)
axf2.set_xscale("log")
axf2.set_xlim(0.001, 0.1)
axf2.set_xticks([0.001, 0.01, 0.1])
axf2.set_xticklabels(["0.001", "0.01", "0.1"])
axf2.set_xlabel("Ordering test p")
for ax in (axf1, axf2):
    ax.set_ylim(-0.6, nW - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    xgrid(ax)
axf1.set_title("WOT serum MET–iPSC", fontsize=FS, color=INK, loc="left", pad=3, x=-0.0)
cr = wg[wg.arm != "reference"].contact_ratio
src("f", "WOT serum contact ratio range over all arms (incl. frozen)", f"{wg.contact_ratio.min():.3f}–{wg.contact_ratio.max():.3f}",
    f"{THR}/gate1_metrics.csv", "contact_ratio, design=wot_serum")

# ---------------------------------------------------------------- legend
leg = [Line2D([], [], marker="o", ls="", ms=3.0, mfc=BLUE, mec=BLUE, label="gateway set"),
       Line2D([], [], marker="o", ls="", ms=3.0, mfc=SURF, mec=BLUE, mew=0.8,
              label="not passed (d, f) or not localized (e)"),
       Line2D([], [], marker="D", ls="", ms=3.0, mfc=CS, mec=CS, label="contact set (d)"),
       Line2D([], [], marker="s", ls="", ms=3.0, mfc=INK2, mec=INK2, label="bell genes recalled (e)"),
       Patch(facecolor=BLUE, alpha=0.18, label="τ = 2 retraining range (band, dashed)"),
       Line2D([], [], marker="x", ls="", ms=3.2, mew=0.8, color=INK, label="minimum φ (a)")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(12 / 180, 1 - 152 / FIG_H), ncol=3, frameon=False,
           fontsize=FS_SMALL, columnspacing=1.2, handletextpad=0.4)

src("d", "depth arms below the retraining band (gateway set), pancreas and gastrulation", "11 of 12 (gastrulation 50% within)",
    f"{THR}/band_summary.csv; {THR} (run summary)", "ds75/ds50/ds25 _gw_within; readout rules of the threshold analysis")
src("e", "training-part downsampling relative to the original depth", "50% ~ 25%, 25% ~ 12.5%", f"{THR} (run summary)",
    "training-part downsampling")
src("f", "WOT inputs are rounded CP10k; thinning raises the ON fraction", "6.3% -> 9.4% at 25%", f"{THR} (run summary)",
    "WOT exception")
save(fig, "figS12_threshold_depth")
out = PANEL_SOURCES / "S12_panel_sources.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["figure", "panel", "quantity", "value", "source_file", "source_field", "note"])
    w.writeheader()
    w.writerows(rows_src)
print("wrote", out, len(rows_src), "rows")
