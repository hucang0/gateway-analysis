"""Fig. 2: calibration and head-to-head benchmark on simulations with known truth (output fig2_simulations_v2).

(a) Calibration on simulations
    left:  interface detection rate (stored Wilson 95% CI) against the number of transition cells per 5,000 cells
           (transient program S1, N = 5,000, full capture, amplitude 1.0; PCA and scVI arms)
           <work_dir>/simulations/summary_S1.csv
    right: false-program rate (stored Wilson 95% CI) of the two-stage workflow on each null scenario, by
           representation; vertical line at the nominal 5%           <work_dir>/simulations/summary_nulls.csv
(b) Head-to-head benchmark at 100 transition cells per 5,000 (20 paired datasets per arm)
           <work_dir>/benchmark/sim_metrics.csv, sim_summary.csv, paired_differences.csv
    Arms: gateway analysis (benchmark arm B3, BMI-scVI), CellRank (connectivity kernel: T1conn_matched, the set
    matched to the contact-set size, for recall; T1conn_tr for AUPRC) and Slingshot + tradeSeq (G1native).
    left:   peak-gene recall at 5% realized false-discovery proportion, with the paired-t difference to CellRank
    middle: interface-cell AUPRC on the training fold
    right:  false-program rate on smooth continua (S2)
Null-scenario codes of the simulation study (simulations/pipeline.py) and the row labels drawn for them:
S2 smooth continuum; S3 doublets (random or position labels); S4 homogeneous population (2-means, shuffled or
hyperplane labels); S5a interface with a stress module; S5b interface with a side population; EDnull_nT100 /
REVnull_nT100 the abundant-flank / abundant-bridge regimes of the graph comparison (Extended Data Fig. 5) with the
bridge program removed (100 transition cells, PCA arm only).

The graph comparison is Extended Data Fig. 5 (supplement/figures/figS4_graph_comparison.py). fig2_simulations.py and
fig1_overview.panel_d / panel_e draw an alternative layout (with a fixed-percentile baseline in panel a); the suffix _v2
tells the two layouts apart (fig2_simulations_v2 is the paper's Fig. 2).
Outputs: <figures_dir>/fig2_simulations_v2.{pdf,png}; panel source <work_dir>/figures/panel_sources/fig2sim_v2_values.csv
(one row per plotted value; sub-panels a.1, a.2, b.1-b.3).
Run: python analysis/figures/fig2_simulations_v2.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import style as S  # noqa: E402

SIM = P.out("simulations")
BENCH = P.out("benchmark")

H = 97.0
Y_A, Y_B = 1.5, 60.0      # top of panels a and b (mm)

# representation -> (label, marker, edge colour, face colour)
REP_STYLE = {
    "pca": ("PCA", "o", S.M_PCA, S.SURF),
    "scvi": ("scVI", "s", S.M_SCVI, S.M_SCVI),
    "bmi": ("BMI-scVI", "D", S.M_BMI, S.M_BMI),
}
# benchmark arms of panel b, in row order: (arm code, label, colour)
ARMS = [
    ("B3", "Gateway analysis", S.M_BMI),
    ("T1", "CellRank", S.M_CELLRANK),
    ("G1", "Slingshot + tradeSeq", S.M_SLINGSHOT),
]
# null scenarios of panel a (right), in row order: (config, label variant, row label)
NULL_ROWS = [
    ("S2", "gen", "Smooth continuum"),
    ("S3", "random", "Doublets, random labels"),
    ("S3", "position", "Doublets, position labels"),
    ("S4", "2means", "Homogeneous, 2-means labels"),
    ("S4", "shuffled", "Homogeneous, shuffled labels"),
    ("S4", "hyperplane", "Homogeneous, hyperplane"),
    ("S5a", "gen", "Interface, stress module"),
    ("S5b", "gen", "Interface, side population"),
    ("EDnull_nT100", "gen", "Abundant-flank null (100 cells)"),
    ("REVnull_nT100", "gen", "Abundant-bridge null (100 cells)"),
]


def text_fig(fig, x_mm, y_mm, s, **kw):
    """Text with its top-left corner at (x_mm, y_mm) from the top-left corner of the figure."""
    h = fig.get_size_inches()[1] / S.MM
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    kw.setdefault("va", "top")
    fig.text(x_mm / S.WIDTH_MM, 1 - y_mm / h, s, **kw)


def hrow_dots(ax, vals, rng):
    """One row per arm of ARMS: jittered per-dataset values (dots) and their mean (vertical bar), x range 0-1."""
    for i, (v, (_, _, col)) in enumerate(zip(vals, ARMS)):
        y = i + rng.uniform(-0.2, 0.2, len(v))
        ax.scatter(v, y, s=5, color=col, alpha=0.9, lw=0, zorder=2)
        ax.plot([v.mean()] * 2, [i - 0.36, i + 0.36], color=S.INK, lw=1.3, zorder=3, solid_capstyle="butt")
    ax.set_ylim(2.55, -0.55)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
    S.xgrid(ax)


def panel_a(fig, y0, src):
    """Calibration on simulations: detection against transition cells (left), false programs on nulls (right)."""
    S.letter(fig, 0, y0, "a")
    text_fig(fig, 6, y0 + 0.6, "Calibration on simulations", fontweight="bold")

    # a.1 interface detection against the number of transition cells
    s1 = pd.read_csv(SIM / "summary_S1.csv")
    s1 = s1[s1.config.str.startswith("S1_N5000_c1_") & (s1.amplitude == 1.0) & s1.arm.isin(["pca", "scvi"])]
    ax = S.ax_mm(fig, 11, y0 + 13.5, 34, 33)
    handles = []
    for arm, dx in (("pca", 0.96), ("scvi", 1.04)):   # small horizontal offsets keep the two CIs apart
        t = s1[s1.arm == arm].sort_values("n_T")
        lab, mk, ec, fc = REP_STYLE[arm]
        x = t.n_T.to_numpy(float) * dx
        ax.plot(x, t.detection, color=ec, lw=0.9, zorder=2)
        ax.vlines(x, t.det_lo, t.det_hi, color=ec, lw=0.6, zorder=2)
        h = ax.scatter(x, t.detection, marker=mk, s=14, facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=3, label=lab)
        handles.append(h)
        for _, r in t.iterrows():
            src.append(dict(panel="a.1", arm=arm, n_T=r.n_T, n_reps=r.n_reps, detection=r.detection, lo=r.det_lo,
                            hi=r.det_hi, source="simulations/summary_S1.csv (" + r.config + ")"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=2, fontsize=S.FS_SMALL,
              handletextpad=0.1, borderaxespad=0.1, columnspacing=0.8)
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    ax.minorticks_off()
    ax.set_xlim(2.2, 420)
    ax.set_ylim(-0.04, 1.06)
    ax.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_xlabel("Transition cells per 5,000", labelpad=1.5)
    ax.set_ylabel("Interface detection")
    S.ygrid(ax)

    # a.2 false-program rate per null scenario and representation
    nl = pd.read_csv(SIM / "summary_nulls.csv")
    ax = S.ax_mm(fig, 88, y0 + 10, 84, 41)
    nrow = len(NULL_ROWS)
    ax.set_ylim(nrow - 0.5, -0.5)
    offs = {"pca": -0.25, "scvi": 0.0, "bmi": 0.25}
    leg = []
    for arm in ("pca", "scvi", "bmi"):
        lab, mk, ec, fc = REP_STYLE[arm]
        leg.append(ax.scatter([], [], marker=mk, s=11, facecolor=fc, edgecolor=ec, linewidth=0.8, label=lab))
    ax.legend(handles=leg, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=S.FS_SMALL,
              handletextpad=0.1, borderaxespad=0.3, columnspacing=1.0)
    for i, (cfg, var, lab) in enumerate(NULL_ROWS):
        ax.text(-0.015, i, lab, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK,
                transform=ax.get_yaxis_transform())
        for arm in ("pca", "scvi", "bmi"):
            q = nl[(nl.config == cfg) & (nl.variant == var) & (nl.arm == arm)]
            if q.empty:     # EDnull / REVnull were run with the PCA arm only
                continue
            r = q.iloc[0]
            _, mk, ec, fc = REP_STYLE[arm]
            y = i + offs[arm]
            ax.plot([r.fp_lo, r.fp_hi], [y, y], color=ec, lw=0.7, zorder=2, solid_capstyle="butt")
            ax.scatter([r.false_program_rate], [y], marker=mk, s=9, facecolor=fc, edgecolor=ec, linewidth=0.7,
                       zorder=3, clip_on=False)
            src.append(dict(panel="a.2", scenario=cfg, variant=var, label=lab, arm=arm, k=int(r.false_programs),
                            n=int(r.n_reps), rate=r.false_program_rate, lo=r.fp_lo, hi=r.fp_hi,
                            source="simulations/summary_nulls.csv"))
        if i < nrow - 1:
            ax.axhline(i + 0.5, color=S.GRID, lw=0.4, zorder=0)
    ax.axvline(0.05, color=S.INK2, lw=0.6, zorder=1)
    ax.text(0.053, -0.82, "nominal 5%", fontsize=S.FS_SMALL, color=S.INK2, va="center", ha="left", clip_on=False)
    ax.set_xlim(-0.006, 0.2)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2], ["0", "0.05", "0.10", "0.15", "0.20"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("False-program rate", labelpad=1)
    ax.set_title("False programs on null scenarios", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=9)


def panel_b(fig, y0, src):
    """Head-to-head benchmark: recall (left), interface-cell AUPRC (middle), smooth-continuum false programs (right)."""
    S.letter(fig, 0, y0, "b")
    text_fig(fig, 6, y0 + 0.6, "Head-to-head benchmark", fontweight="bold")
    sm = pd.read_csv(BENCH / "sim_metrics.csv")
    pdiff = pd.read_csv(BENCH / "paired_differences.csv")
    ss = pd.read_csv(BENCH / "sim_summary.csv")
    rng = np.random.default_rng(1)  # vertical jitter only

    def vals(arm, metric, cfg="P1_nT100"):
        q = sm[(sm.config == cfg) & (sm.arm == arm) & (sm.metric == metric)].sort_values("r")
        assert len(q) == 20, (arm, metric, len(q))
        return q.value.to_numpy(float)

    def pd_row(claim, comp):
        return pdiff[(pdiff.claim == claim) & (pdiff.config == ("S2" if claim == "C3" else "P1_nT100")) &
                     (pdiff.v2_arm == "B3") & (pdiff.comparator_variant == comp)].iloc[0]

    top, h = y0 + 10.5, 15.0
    # b.1 peak-gene recall (main readout); the difference shown is gateway analysis minus CellRank
    v = [vals("B3", "recall_peak_efdr"), vals("T1conn_matched", "recall_peak_efdr"), vals("G1native", "recall_peak_efdr")]
    assert np.allclose([x.mean() for x in v], [0.541, 0.462, 0.073], atol=5e-4)
    ax1 = S.ax_mm(fig, 33, top, 44, h)
    hrow_dots(ax1, v, rng)
    ax1.set_xlabel("Recall at 5% realized FDP", labelpad=1)
    ax1.set_title("Peak-gene recall", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    d1 = pd_row("C2", "T1conn_matched")
    ax1.text(0.73, 1, f"Δ {d1.diff_mean:+.2f} [{d1.ci_lo:.2f}, {d1.ci_hi:.2f}]", va="center", ha="left",
             fontsize=S.FS_SMALL, color=S.INK, clip_on=False, zorder=4)
    for d in (d1, pd_row("C2", "G1native")):
        src.append(dict(panel="b.1", comparator=d.comparator_variant, mean_v2=d.mean_v2, mean_comp=d.mean_comparator,
                        diff=d.diff_mean, lo=d.ci_lo, hi=d.ci_hi, ci="paired t, n = 20",
                        source="benchmark/paired_differences.csv (C2); sim_metrics.csv (recall_peak_efdr)"))

    # b.2 interface-cell AUPRC
    v = [vals("B3", "auprc_s"), vals("T1conn_tr", "auprc"), vals("G1native", "auprc_cell")]
    ax2 = S.ax_mm(fig, 100, top, 42, h)
    hrow_dots(ax2, v, rng)
    ax2.set_xlabel("Interface-cell AUPRC\n(training fold)", labelpad=1)
    ax2.set_title("Interface cells", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    for d in (pd_row("C1", "T1conn_tr"), pd_row("C1", "G1native_cell")):
        src.append(dict(panel="b.2", comparator=d.comparator_variant, mean_v2=d.mean_v2, mean_comp=d.mean_comparator,
                        diff=d.diff_mean, lo=d.ci_lo, hi=d.ci_hi, ci="paired t, n = 20",
                        source="benchmark/paired_differences.csv (C1); sim_metrics.csv"))

    # b.3 false programs on smooth continua (S2)
    ax3 = S.ax_mm(fig, 155, top, 20, h)
    ks = []
    for arm in ("B3", "T1conn_matched", "G1native"):
        r = ss[(ss.config == "S2") & (ss.metric == "program") & (ss.arm == arm)].iloc[0]
        ks.append((int(round(r["mean"] * r["count"])), int(r["count"])))
    assert ks == [(0, 20), (1, 20), (0, 20)]
    for i, ((k, n), (arm, _, col)) in enumerate(zip(ks, ARMS)):
        ax3.barh(i, k / n, height=0.5, color=col, zorder=2)
        ax3.text(k / n + 0.015, i, f"{k}/{n}", va="center", fontsize=S.FS_SMALL, color=S.INK)
        src.append(dict(panel="b.3", arm=["B3", "T1conn_matched", "G1native"][i], k=k, n=n,
                        source="benchmark/sim_summary.csv (S2, program)"))
    ax3.set_ylim(2.55, -0.55)
    ax3.set_yticks([])
    ax3.spines["left"].set_visible(False)
    ax3.set_xlim(0, 0.2)
    ax3.set_xticks([0, 0.1, 0.2], ["0", "0.1", "0.2"])
    ax3.set_xlabel("False-program rate", labelpad=1)
    ax3.set_title("Smooth continuum", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
    S.xgrid(ax3)

    # arm labels, shared by the three rows, left of b.1
    for i, (_, lab, _) in enumerate(ARMS):
        yf = fig.transFigure.inverted().transform(ax1.transData.transform((0, i)))[1]
        fig.text(31.5 / S.WIDTH_MM, yf, lab, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK)


def main():
    """Draw Fig. 2a, b and write the panel source table."""
    src = []
    fig = S.figure(H)
    panel_a(fig, Y_A, src)
    panel_b(fig, Y_B, src)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig2sim_v2_values.csv", index=False)
    print(S.save(fig, "fig2_simulations_v2"))


if __name__ == "__main__":
    main()
