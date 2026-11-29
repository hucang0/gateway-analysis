"""Supplementary Fig. S4: matched graph-model comparison in simulations (the stand-alone Extended Data Fig. 2 of an
earlier draft, figures/ed_graph_comparison.py, was withdrawn).

Reads only stored outputs of the graph comparison (graph_comparison/):
  measured_levels_summary.csv (levels measured at the 27 boundaries), sim_auprc.csv (per-replicate AUPRC of the
  unsmoothed score), sim_paired_differences.csv (paired t 95% CIs), lambda_search.csv, v2gates/sim_gate_summary.csv,
  v2gates/real_gate1.csv.
Writes <figures>/supp/figS4_graph_comparison.{pdf,png} and panel_sources/S4_panel_sources.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from supp_style import *  # noqa: E402,F401,F403

D = P.out("graph_comparison")
REL = "graph_comparison/"
src = []


def rec(panel, quantity, value, f, field, note=""):
    src.append(dict(figure="S4", panel=panel, quantity=quantity, value=value, source_file=REL + f,
                    source_field=field, note=note))


lev = pd.read_csv(D / "measured_levels_summary.csv")
auprc = pd.read_csv(D / "sim_auprc.csv")
pdiff = pd.read_csv(D / "sim_paired_differences.csv")
lam = pd.read_csv(D / "lambda_search.csv")
g1s = pd.read_csv(D / "v2gates/sim_gate_summary.csv")
g1r = pd.read_csv(D / "v2gates/real_gate1.csv")

ARMS = ["PCA", "scVI", "MSE", "Pearson", "BMI", "BMI_tau1"]
LAB = {"PCA": "PCA", "scVI": "scVI", "MSE": "MSE\ngraph", "Pearson": "Pearson\ngraph", "BMI": "BMI\nτ 2",
       "BMI_tau1": "BMI\nτ 1"}
LAB1 = {"PCA": "PCA", "scVI": "scVI", "MSE": "MSE graph", "Pearson": "Pearson graph", "BMI": "BMI-scVI (τ 2)",
        "BMI_tau1": "BMI-scVI (τ 1)"}
# one colour per representation, identical in every method-coloured figure (style.py M_*)
COL = {"PCA": M_PCA, "scVI": M_SCVI, "MSE": M_MSE, "Pearson": M_PEARSON, "BMI": M_BMI, "BMI_tau1": M_BMI_T1}
REG = [("P1", "Low-copy markers and bridge (P1)"), ("ED", "High-copy flank markers (ED)"),
       ("REV", "High-copy bridge (REV)")]

H = 168
fig = figure(H)


def txt(x, y, s, **kw):
    W, Hh = fig.get_size_inches() / MM
    kw.setdefault("fontsize", FS)
    fig.text(x / W, 1 - y / Hh, s, va="top", **kw)


# ------------------------------------------------------------------ (a) measured levels at the 27 boundaries
letter(fig, 0, 1, "a")
txt(6, 1.3, "Measured levels, 27 boundaries", fontweight="bold")
groups = [("bridge_tf_receptor", "gateway level (mean UMI/cell in gateway set)", "Bridge regulators, gateway"),
          ("bridge_tf_receptor", "flank level ((A+B)/2)", "Bridge regulators, flanks"),
          ("flank_marker", "own-flank level", "Flank markers, own flank"),
          ("flank_marker", "gateway level", "Flank markers, gateway"),
          ("flank_marker", "other-flank level", "Flank markers, other flank"),
          ("background", "mean UMI/cell, genes detected in 1-75%", "Background genes, all cells")]
ax = ax_mm(fig, 34, 9, 24, 40)
pooled = lev[lev.atlas == "pooled"]
for i, (g, q, lab) in enumerate(groups):
    r = pooled[(pooled.group == g) & (pooled.quantity == q)].iloc[0]
    y = len(groups) - 1 - i
    emph = lab in ("Bridge regulators, gateway", "Flank markers, own flank")
    ax.add_patch(plt.Rectangle((r.q1, y - 0.28), r.q3 - r.q1, 0.56, fc=NEUTRAL, ec=MUTED, lw=0.6))
    ax.plot([r["median"]] * 2, [y - 0.28, y + 0.28], color=INK, lw=1.0)
    ax.text(0.019, y, lab, ha="right", va="center", fontsize=FS)
    if emph:   # only the two medians compared in the text are labelled
        ax.text(r.q3 * 1.25, y, f"{r['median']:.2f}", va="center", fontsize=FS_SMALL, color=INK2)
    rec("a", f"{lab}: median [Q1, Q3], n", f"{r['median']:.3f} [{r.q1:.3f}, {r.q3:.3f}], n = {int(r.n)}",
        "measured_levels_summary.csv", f"atlas=pooled, group={g}, quantity={q}")
ax.set_xscale("log")
ax.set_xlim(0.025, 40)
ax.set_xticks([0.1, 1, 10])
ax.set_xticklabels(["0.1", "1", "10"])
ax.minorticks_off()
ax.set_ylim(-0.6, len(groups) - 0.4)
ax.set_yticks([])
ax.set_xlabel("Mean UMIs per cell")
xgrid(ax)

# ------------------------------------------------------------------ (b) paired differences, BMI-scVI minus each arm
letter(fig, 64, 1, "b")
txt(70, 1.3, "BMI-scVI (τ 2) minus each alternative", fontweight="bold")
comps = ["scVI", "PCA", "MSE", "Pearson", "BMI_tau1"]
x0s = [93, 122, 151]
for k, (reg, title) in enumerate(REG):
    ax = ax_mm(fig, x0s[k], 12, 26, 33)
    sub = pdiff[(pdiff.regime == reg) & (pdiff.set == "secondary_reps0-9") & (pdiff.arm == "BMI")]
    for i, c in enumerate(comps):
        r = sub[sub.vs == c].iloc[0]
        y = len(comps) - 1 - i
        sig = (r.ci_lo > 0) or (r.ci_hi < 0)
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=COL[c], lw=0.9)
        ax.plot(r.mean_diff, y, "o", ms=3.2, mfc=COL[c] if sig else "white", mec=COL[c], mew=0.9, zorder=3)
        rec("b", f"{reg}: BMI-scVI (tau 2) minus {LAB1[c]}",
            f"{r.mean_diff:+.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]; {int(r.n_pos)}/{int(r.n)} replicates positive",
            "sim_paired_differences.csv", f"regime={reg}, set=secondary_reps0-9, arm=BMI, vs={c}")
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_ylim(-0.6, len(comps) - 0.4)
    ax.set_xlim(-0.17, 0.33)
    ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3])
    ax.set_xticklabels(["−0.1", "0", "0.1", "0.2", "0.3"])
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([LAB1[c] for c in comps[::-1]] if k == 0 else [])
    ax.set_title(reg, pad=2)
    xgrid(ax)
    if k == 1:
        ax.set_xlabel("Paired difference in AUPRC")

# ------------------------------------------------------------------ (c) per-replicate AUPRC, every arm
Y2 = 57
letter(fig, 0, Y2, "c")
txt(6, Y2 + 0.3, "Contact-score AUPRC, every arm", fontweight="bold")
rng = np.random.default_rng(0)
for k, (reg, title) in enumerate(REG):
    ax = ax_mm(fig, 12 + k * 57, Y2 + 10, 50, 30)
    for j, a in enumerate(ARMS):
        v = auprc[(auprc.regime == reg) & (auprc.arm == a)].sort_values("rep")
        assert len(v) == 10, (reg, a, len(v))
        jit = rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(j + jit, v.auprc, s=5, color=COL[a], lw=0, zorder=3)
        ax.plot([j - 0.3, j + 0.3], [v.auprc.mean()] * 2, color=INK, lw=1.4, zorder=4)
        rec("c", f"{reg}: mean AUPRC, {LAB1[a]}", f"{v.auprc.mean():.3f} (n = {len(v)})", "sim_auprc.csv",
            f"regime={reg}, arm={a}: mean of auprc over rep 0-9", "per-replicate values plotted as dots")
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([LAB[a] for a in ARMS], fontsize=FS_SMALL)
    ax.set_xlim(-0.6, len(ARMS) - 0.4)
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    if k == 0:
        ax.set_ylabel("AUPRC")
    ax.set_title(title, pad=2)
    ygrid(ax)

# ------------------------------------------------------------------ (d) lambda selection
Y3 = 113
letter(fig, 0, Y3, "d")
txt(6, Y3 + 0.3, "Selected λ and Δ reconstruction", fontweight="bold")
dsets = [("P1", "P1"), ("ED", "ED"), ("REV", "REV"), ("gastrulation_aps_de", "Gastr.\nAPS–DE"),
         ("wot_serum", "WOT\nserum")]
garms = ["BMI", "BMI_tau1", "MSE", "Pearson"]
ax = ax_mm(fig, 22, Y3 + 13, 42, 26)
ax.set_xlim(-0.5, len(dsets) - 0.5)
ax.set_ylim(-0.5, len(garms) - 0.5)
for j, (ds, dl) in enumerate(dsets):
    for i, a in enumerate(garms):
        y = len(garms) - 1 - i
        r = lam[(lam.dataset == ds) & (lam.arm == a) & (lam.selected)]
        if r.empty:
            ax.text(j, y, "–", ha="center", va="center", fontsize=FS_SMALL, color=MUTED)
            continue
        r = r.iloc[0]
        ax.text(j, y + 0.13, f"{int(r.lam):,}", ha="center", va="center", fontsize=FS_SMALL, color=INK)
        ax.text(j, y - 0.23, f"{r.dR * 100:+.2f}%".replace("-", "−"), ha="center", va="center", fontsize=FS_SMALL, color=INK2)
        grid_vals = lam[(lam.dataset == ds) & (lam.arm == a)].sort_values("lam")
        rec("d", f"selected lambda, {dl.replace(chr(10), ' ')}, {LAB1[a]}",
            f"{int(r.lam)}; dR {r.dR:.5f}; P {r.P:.5f} (scVI P0 {r.P_scVI:.5f})", "lambda_search.csv",
            f"dataset={ds}, arm={a}, selected=True",
            "grid " + "/".join(str(int(x)) for x in grid_vals.lam) + "; P " + "/".join(f"{x:.4f}" for x in grid_vals.P))
ax.set_xticks(range(len(dsets)))
ax.set_xticklabels([d[1] for d in dsets], fontsize=FS_SMALL)
ax.xaxis.tick_top()
ax.set_yticks(range(len(garms)))
ax.set_yticklabels([LAB1[a] for a in garms[::-1]], fontsize=FS_SMALL)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
for y in np.arange(len(garms) - 1) + 0.5:
    ax.axhline(y, color=GRID, lw=0.4)

# ------------------------------------------------------------------ (e) locked interface test on the simulated latents
letter(fig, 68, Y3, "e")
txt(74, Y3 + 0.3, "Locked interface test, same latents", fontweight="bold")
ax = ax_mm(fig, 80, Y3 + 9, 46, 34)
w = 0.13
for k, (reg, title) in enumerate(REG):
    for j, a in enumerate(ARMS):
        r = g1s[(g1s.regime == reg) & (g1s.arm == a)].iloc[0]
        x = k + (j - 2.5) * w
        ax.bar(x, r.f1_mean, width=w * 0.9, color=COL[a], lw=0)
        rec("e", f"{reg}: Gate 1 detected / F1 / median gateway size, {LAB1[a]}",
            f"{int(r.detected)}/{int(r.n)}; F1 {r.f1_mean:.3f}; median size {r.n_gateway_median}; precision "
            f"{r.precision_mean if pd.notna(r.precision_mean) else 'NA'}; recall {r.recall_mean:.3f}",
            "v2gates/sim_gate_summary.csv", f"regime={reg}, arm={a}")
ax.set_xticks(range(3))
ax.set_xticklabels([r[0] for r in REG])
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0, 1.0)
ax.set_yticks([0, 0.25, 0.5, 0.75])
ax.set_ylabel("Gateway-cell F1 (mean)")
ygrid(ax)
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[a]) for a in ARMS]
ax.legend(handles, [LAB1[a].replace("BMI-scVI ", "BMI ") for a in ARMS], loc="upper left", frameon=False,
          fontsize=FS_SMALL, ncol=2, handlelength=0.8, borderaxespad=0.1, columnspacing=0.8)

# ------------------------------------------------------------------ (f) real data: interface test per training seed
letter(fig, 132, Y3, "f")
txt(138, Y3 + 0.3, "Real data: gateway cells per seed", fontweight="bold")
rarms = ["PCA", "scVI", "MSE", "Pearson", "BMI"]
y = Y3 + 6.0
for ds, dl in [("wot_serum", "WOT serum, MET–iPSC"), ("gastrulation_aps_de", "Gastrulation, APS–DE subset")]:
    txt(138, y, dl, fontsize=FS_SMALL, color=INK, fontweight="bold")
    y += 3.6
    for a in rarms:
        d = g1r[(g1r.dataset == ds) & (g1r.arm == a)].sort_values("seed")
        s_ = ", ".join(str(int(n)) if p else "0" for n, p in zip(d.n_gateway, d.passed))
        txt(140, y, LAB1[a], fontsize=FS_SMALL, color=INK)
        txt(178, y, s_, ha="right", fontsize=FS_SMALL, color=INK)
        rec("f", f"{ds}: Gate 1 gateway cells per seed, {LAB1[a]}", s_ + f" (passed {int(d.passed.sum())}/{len(d)})",
            "v2gates/real_gate1.csv", f"dataset={ds}, arm={a}: n_gateway, passed by seed",
            "J by seed " + "/".join(f"{x:.2f}" for x in d.coh_J))
        y += 3.2
    y += 1.2

out = save(fig, "figS4_graph_comparison")
pd.DataFrame(src).to_csv(PANEL_SOURCES / "S4_panel_sources.csv", index=False)
print(out)
