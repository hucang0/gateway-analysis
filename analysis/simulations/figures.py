"""Simulation figures (static PNG + PDF), each with its source CSV in <work>/simulations/figures/
(figures/fig_gillespie_source.csv is read by supplement/figures/figS1_simulations.py, Extended Data Fig. 2).

Inputs: the summary_*.csv tables of aggregate.py. Usage: python figures.py
Colours: three categorical colours for arms, a blue sequential ramp for surfaces, light background
#fcfcfb, text #0b0b0b / #52514e. One axis per panel; legends for >= 2 series.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("simulations")
FIG = STEP / "figures"
FIG.mkdir(exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ARM_COL = {"pca": "#2a78d6", "scvi": "#eb6834", "bmi": "#1baf7a", "pca_split": "#6250d6"}
ARM_LAB = {"pca": "PCA + v2", "scvi": "scVI + v2", "bmi": "BMI-scVI + v2", "pca_split": "PCA + v2 (count split)"}
SEQ = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name, src: pd.DataFrame):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    src.to_csv(FIG / f"{name}_source.csv", index=False)
    plt.close(fig)


NULL_ORDER = [("S2", "gen", "S2 smooth continuum"), ("S3", "random", "S3 doublets, random labels"),
              ("S3", "position", "S3 doublets, position labels (known limit)"), ("S4", "2means", "S4 homogeneous, 2-means labels"),
              ("S4", "shuffled", "S4 homogeneous, shuffled labels"), ("S4", "hyperplane", "S4 homogeneous, hyperplane labels"),
              ("S5a", "gen", "S5a stable stress module"), ("S5b", "gen", "S5b stable side population"),
              ("EDnull_nT100", "gen", "ED-null (n_T 100)"), ("REVnull_nT100", "gen", "REV-null (n_T 100)"),
              ("EDnull_nT30", "gen", "ED-null (n_T 30)"), ("REVnull_nT30", "gen", "REV-null (n_T 30)")]


def fig_nulls():
    """False-interface and false-program rates (Wilson CIs) of the null configs per arm."""
    S = pd.read_csv(STEP / "summary_nulls.csv")
    rows = [(c, v, lab) for c, v, lab in NULL_ORDER if ((S.config == c) & (S.variant == v)).any()]
    arms = [a for a in ("pca", "scvi", "bmi", "pca_split") if (S.arm == a).any()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(rows) * max(1, len(arms)) / 1.6 + 1.2), sharey=True)
    h = 0.8 / len(arms)
    src = []
    for ax, (col, lo, hi, title) in zip(axes, (("false_interface_rate", "fi_lo", "fi_hi", "Gate 1 passes (interface reported)"),
                                               ("false_program_rate", "fp_lo", "fp_hi", "False program (boundary-level, α = 0.05)"))):
        for j, a in enumerate(arms):
            for i, (c, v, lab) in enumerate(rows):
                r = S[(S.config == c) & (S.variant == v) & (S.arm == a)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = i + (j - (len(arms) - 1) / 2) * h
                ax.barh(y, r[col], height=h * 0.85, color=ARM_COL[a], label=ARM_LAB[a] if i == 0 else None)
                ax.errorbar(r[col], y, xerr=[[max(0.0, r[col] - r[lo])], [max(0.0, r[hi] - r[col])]], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
                if ax is axes[1]:
                    ax.text(max(r[hi], r[col]) + 0.01, y, f"{int(r['false_programs'])}/{int(r['n_reps'])}", va="center", fontsize=7, color=INK2)
                    src.append(dict(scenario=lab, config=c, variant=v, arm=a, n=int(r.n_reps), gate1_pass=int(r.gate1_pass),
                                    false_interface_rate=r.false_interface_rate, fi_lo=r.fi_lo, fi_hi=r.fi_hi,
                                    false_programs=int(r.false_programs), false_program_rate=r.false_program_rate, fp_lo=r.fp_lo, fp_hi=r.fp_hi))
        if ax is axes[1]:
            ax.axvline(0.05, color=INK2, lw=1, ls="--")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("fraction of replicates (Wilson 95% CI)")
        ax.set_ylim(len(rows) - 0.4, -0.7)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([lab for _, _, lab in rows])
    if len(arms) > 1:
        axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.0, -0.12), ncol=len(arms), fontsize=8)
    else:
        axes[0].text(0.0, 1.06, ARM_LAB[arms[0]], transform=axes[0].transAxes, fontsize=8, color=INK2)
    axes[1].set_xlim(0, 0.45)
    axes[1].text(0.055, -0.55, "5%", color=INK2, fontsize=7, ha="left")
    _save(fig, "fig_false_programs", pd.DataFrame(src))


def _heat(ax, M, xs, ys, title, fmt="{:.2f}"):
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, origin="lower", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7, color="#fcfcfb" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs)
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels(ys)
    ax.set_title(title, fontsize=8, loc="left")
    return im


def fig_surfaces():
    """S1 family: interface detection, program detection, peak-gene recall and empirical FDR over n_T and
    amplitude, one column per arm, N and capture."""
    S = pd.read_csv(STEP / "summary_S1.csv")
    nTs = [3, 10, 30, 100, 300]
    amps = [0.5, 1.0, 1.5]
    panels = []
    for arm in ("pca", "scvi", "bmi"):
        for N in (5000, 20000):
            for cap in (1.0, 0.5, 0.25):
                g = S[(S.arm == arm) & (S.N == N) & (np.isclose(S.capture, cap))]
                if len(g) >= 3:
                    panels.append((arm, N, cap, g))
    metrics = [("detection", "Interface detection"), ("program_detection", "program detected (p ≤ 0.05)"),
               ("peak_recall", "peak-gene recall"), ("emp_fdr", "empirical FDR")]
    fig, axes = plt.subplots(len(metrics), len(panels), figsize=(2.4 * len(panels) + 1.2, 2.3 * len(metrics)), squeeze=False,
                             constrained_layout=True)
    src = []
    for j, (arm, N, cap, g) in enumerate(panels):
        for i, (m, mlab) in enumerate(metrics):
            M = np.full((len(amps), len(nTs)), np.nan)
            for _, r in g.iterrows():
                if r.n_T in nTs and r.amplitude in amps:
                    M[amps.index(r.amplitude), nTs.index(int(r.n_T))] = r[m]
            im = _heat(axes[i, j], M, nTs, amps, f"{ARM_LAB[arm]}, N {N:,}, capture {int(cap * 100)}%\n{mlab}" if i == 0 else mlab)
            if j == 0:
                axes[i, j].set_ylabel("amplitude (log)")
            if i == len(metrics) - 1:
                axes[i, j].set_xlabel("transition cells n_T")
        for _, r in g.iterrows():
            src.append({k: r[k] for k in ("arm", "N", "capture", "n_T", "amplitude", "n_reps", "detection", "det_lo", "det_hi",
                                          "program_detection", "peak_recall", "recall_lo", "recall_hi", "emp_fdr", "fdr_lo", "fdr_hi",
                                          "gw_precision", "gw_recall", "auprc_s0")})
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.4, label="rate / recall (0–1)")
    fig.suptitle("S1 recall surfaces (blank cells: not run; reduced grid)", fontsize=9, x=0.01, ha="left", color=INK2)
    _save(fig, "fig_recall_surfaces", pd.DataFrame(src))


def fig_s7():
    """Detection under a displaced pulse centre and label noise (S7 family)."""
    S = pd.read_csv(STEP / "summary_S7.csv")
    if S.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    cols = {0.35: "#2a78d6", 0.5: "#eb6834", 0.65: "#1baf7a"}
    for ax, (m, lo, hi, lab) in zip(axes, (("detection", "det_lo", "det_hi", "Interface detection"), ("gw_recall", None, None, "gateway-cell recall"),
                                         ("peak_recall", "recall_lo", "recall_hi", "peak-gene recall"))):
        for c, g in S.groupby("pulse_center"):
            g = g.sort_values("label_noise")
            ax.plot(g.label_noise * 100, g[m], "-o", color=cols.get(c, INK2), lw=2, ms=4, label=f"pulse centre {c}")
            if lo:
                ax.fill_between(g.label_noise * 100, g[lo], g[hi], color=cols.get(c, INK2), alpha=0.15, lw=0)
        ax.set_title(lab, fontsize=9, loc="left")
        ax.set_xlabel("bridge labels corrupted (%)")
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=7)
    _save(fig, "fig_S7_displacement_corruption", S)


def fig_gillespie():
    """Gillespie results: bell/valley calls per monotone gene by mRNA half-life tercile, and detection of the
    IFFL pulse per label variant."""
    S = pd.read_csv(STEP / "summary_gillespie.csv")
    if S.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    src = []
    xs = np.arange(3)
    combos = [(c, v) for c in ("G_mono", "G_iffl") for v in ("time", "centroid") if ((S.config == c) & (S.variant == v)).any()]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
    w = 0.8 / max(1, len(combos))
    from aggregate import wilson

    for k, (c, v) in enumerate(combos):
        r = S[(S.config == c) & (S.variant == v)].iloc[0]
        rates = [r[f"mono_rate_t{t}"] for t in (1, 2, 3)]
        cis = [wilson(int(r[f"mono_calls_t{t}"]), int(r[f"mono_tests_t{t}"])) for t in (1, 2, 3)]
        axes[0].bar(xs + (k - (len(combos) - 1) / 2) * w, rates, width=w * 0.9, color=colors[k], label=f"{c}, {v} labels")
        axes[0].errorbar(xs + (k - (len(combos) - 1) / 2) * w, rates, yerr=[[max(0.0, a - lo) for a, (lo, hi) in zip(rates, cis)], [max(0.0, hi - a) for a, (lo, hi) in zip(rates, cis)]],
                         fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        for t in (1, 2, 3):
            src.append(dict(config=c, variant=v, half_life_tercile=t, calls=r[f"mono_calls_t{t}"], tests=r[f"mono_tests_t{t}"], rate=r[f"mono_rate_t{t}"]))
            axes[0].text(t - 1 + (k - (len(combos) - 1) / 2) * w, max(rates[t - 1], cis[t - 1][1]) + 0.002,
                         f"{int(r[f'mono_calls_t{t}'])}/{int(r[f'mono_tests_t{t}'])}", ha="center", va="bottom", fontsize=5.5, color=INK2, rotation=90)
    axes[0].axhline(0.05, color=INK2, ls="--", lw=1)
    axes[0].text(2.45, 0.051, "5%", fontsize=7, color=INK2, va="bottom")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(["1–2.2 h", "2.2–4.6 h", "4.6–10 h"])
    axes[0].set_xlabel("mRNA half-life tercile (monotone genes)")
    axes[0].set_title("bell/valley calls per monotone gene-test", fontsize=9, loc="left")
    axes[0].legend(frameon=False, fontsize=7)
    I = S[S.config == "G_iffl"]
    for k, (_, r) in enumerate(I.iterrows()):
        axes[1].bar([k * 2], [r.program_rate], width=0.7, color="#2a78d6", label="program detected (p ≤ 0.05)" if k == 0 else None)
        axes[1].bar([k * 2 + 0.8], [r.iffl_recall], width=0.7, color="#eb6834", label="pulse-gene recall (glmGamPoi)" if k == 0 else None)
        axes[1].text(k * 2, r.program_rate + 0.01, f"{int(r.program)}/{int(r.n_reps)}", ha="center", fontsize=7, color=INK2)
        axes[1].text(k * 2 + 0.8, r.iffl_recall + 0.01, f"{r.iffl_recall:.2f}", ha="center", fontsize=7, color=INK2)
    axes[1].set_xticks([k * 2 + 0.4 for k in range(len(I))])
    axes[1].set_xticklabels([f"{v} labels" for v in I.variant])
    axes[1].set_ylim(0, 1.12)
    axes[1].legend(frameon=False, fontsize=7, loc="lower center")
    axes[1].set_title("IFFL pulse (G_iffl)", fontsize=9, loc="left")
    _save(fig, "fig_gillespie", pd.DataFrame(src))


def fig_dyngen():
    """dyngen results: detection by transition speed and number of cells."""
    S = pd.read_csv(STEP / "summary_dyngen.csv")
    if S.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    cols = {1000: "#2a78d6", 3000: "#eb6834"}
    for ax, (m, lo, hi, lab) in zip(axes, (("detection", "det_lo", "det_hi", "Interface detection"), ("program_detection", "prog_lo", "prog_hi", "program detected"))):
        for N, g in S.groupby("N"):
            g = g.sort_values("speed")
            ax.errorbar(g.speed, g[m], yerr=[(g[m] - g[lo]).clip(lower=0), (g[hi] - g[m]).clip(lower=0)], fmt="-o", color=cols.get(N, INK2), lw=2, ms=4, capsize=2, label=f"N = {N:,}")
            for _, r in g.iterrows():
                ax.annotate(f"{r.n_interface_cells:.0f}", (r.speed, r[m]), textcoords="offset points",
                            xytext=(6, 6 if N == 3000 else -12), fontsize=6.5, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2])
        ax.set_xticklabels(["0.5 (slow)", "1", "2 (fast)"])
        ax.set_xlabel("transition speed s (dwell ∝ 1/s)")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{lab} (numbers: mean interface cells sampled)", fontsize=8.5, loc="left")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    _save(fig, "fig_dyngen_dwell", S)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for f in (fig_nulls, fig_surfaces, fig_s7, fig_gillespie, fig_dyngen):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
