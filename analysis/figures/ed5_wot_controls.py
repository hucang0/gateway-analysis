"""Matched-control stress tests of the original WOT gateway sets (panels a-c; output ed5_wot_controls). An additional
figure for an analysis described in the text; not a figure of the paper. The ed<n> prefix of the file name is not an
Extended Data number of the paper (analysis/README.md maps the scripts to the paper).

"derived/" below is <work_dir>/original_analysis/wot/results/derived/ (written by
original_analysis/wot/render_wot_weighted_mixtures.py); "transport_maps/" is under <work_dir>.
(a) serum, 1:5 latent-neighbourhood matched controls, F_iPSC (stored serum maps):
    derived/ed16_matched_control_neighborhood_serum.csv (per pair); summary (Wilcoxon p,
    mean difference, bootstrap CI) from transport_maps/results/matched_controls_serum_hist.csv
    (row "1:5 neigh"); the per-pair mean difference equals that row exactly.
(b) 2i/LIF, same matching, F_iPSC on the recomputed 2i/LIF maps (transport_maps):
    transport_maps/results/matched_1to5_neigh_pairs_2i_new.csv (per pair; same gateway cells and
    controls as the original table) and matched_controls_2i_new.csv (row "1:5 neigh").
(c) gateway-minus-control signature rank scores, same pairs: derived/
    ed16_signature_matched_control_pairs.csv (per pair) and ed16_signature_matched_control_summary.csv
    (mean difference, two-sided Wilcoxon signed-rank p). Signature scores do not depend on the transport maps.
Outputs: <figures_dir>/ed5_wot_controls.{pdf,png}; <work_dir>/figures/panel_sources/ed5_values.csv.
Run: python analysis/figures/ed5_wot_controls.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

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

V1D = P.out("original_analysis/wot") / "results/derived"
R04 = P.out("transport_maps") / "results"
CTRL = "#8f8e88"
SIG_ORDER = ["MET-gate", "generic stress", "apoptosis/senescence"]


def fmt_p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m}e−{abs(int(e))}"
    return f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def paired_panel(ax, pairs, summ, title):
    """F_iPSC (per million) of each gateway cell and the mean of its five matched controls, joined per pair, with
    medians; the title gives the stored mean paired difference and Wilcoxon p."""
    sc = 1e6
    g = pairs.gw_p_ipsc.to_numpy(float) * sc
    c = pairs.mean_ctrl_p.to_numpy(float) * sc
    for gi, ci in zip(g, c):
        ax.plot([0, 1], [gi, ci], color=S.GRID, lw=0.45, zorder=1)
    ax.scatter(np.zeros_like(g), g, s=6, color=S.GATEWAY, lw=0, zorder=3, alpha=0.9)
    ax.scatter(np.ones_like(c), c, s=6, color=CTRL, lw=0, zorder=3, alpha=0.9)
    for x, v in ((0, g), (1, c)):
        ax.plot([x - 0.18, x + 0.18], [np.median(v)] * 2, color=S.INK, lw=1.2, zorder=4)
    ax.set_xlim(-0.45, 1.45)
    ax.set_xticks([0, 1], ["Gateway", "Mean of 5\ncontrols"])  # n is in the caption
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(FIPSC + "\n(per million)", labelpad=1)
    ax.set_ylim(bottom=0)
    S.ygrid(ax)
    # the bootstrap CI is in the caption; the mean paired difference and p stay as the panel's message
    ax.set_title(f"{title}\nΔ {summ.mean_diff * sc:.1f}; p = {fmt_p(summ.wilcoxon_p)}", fontsize=S.FS_SMALL,
                 color=S.INK, loc="left", pad=2, linespacing=1.1)


def main():
    """Draw panels a-c (asserting the per-pair means against the stored summaries) and write the panel source."""
    H = 65.0
    fig = S.figure(H)
    src = []
    s_pairs = pd.read_csv(V1D / "ed16_matched_control_neighborhood_serum.csv")
    s_sum = pd.read_csv(R04 / "matched_controls_serum_hist.csv").set_index("label").loc["1:5 neigh"]
    i_pairs = pd.read_csv(R04 / "matched_1to5_neigh_pairs_2i_new.csv")
    i_sum = pd.read_csv(R04 / "matched_controls_2i_new.csv").set_index("label").loc["1:5 neigh"]
    assert len(s_pairs) == 83 and len(i_pairs) == 85
    assert abs((s_pairs.gw_p_ipsc - s_pairs.mean_ctrl_p).mean() - s_sum.mean_diff) < 1e-12
    assert abs((i_pairs.gw_p_ipsc - i_pairs.mean_ctrl_p).mean() - i_sum.mean_diff) < 1e-12
    for letter, x, pairs, summ, title, cond, srcf in (
            ("a", 0, s_pairs, s_sum, "Serum", "serum",
             "analysis/exp/wot/results/derived/ed16_matched_control_neighborhood_serum.csv; "
             "transport_maps/results/matched_controls_serum_hist.csv (1:5 neigh)"),
            ("b", 48, i_pairs, i_sum, "2i/LIF, recomputed maps", "2i",
             "transport_maps/results/matched_1to5_neigh_pairs_2i_new.csv; "
             "matched_controls_2i_new.csv (1:5 neigh)")):
        S.letter(fig, x, 1.5, letter)
        ax = S.ax_mm(fig, x + 14, 15, 32, 40)
        paired_panel(ax, pairs, summ, title)
        src.append(dict(panel=letter, condition=cond, set="original percentile-selected", n_pairs=len(pairs),
                        mean_diff=summ.mean_diff, boot_lo=summ.boot_lo, boot_hi=summ.boot_hi,
                        wilcoxon_p=summ.wilcoxon_p, median_gateway=pairs.gw_p_ipsc.median(),
                        median_controls=pairs.mean_ctrl_p.median(), source=srcf))

    # (c) signature shifts
    S.letter(fig, 98, 1.5, "c")
    fig.text(104 / 180, 1 - 2.1 / H, "Signature shifts, matched pairs", fontsize=S.FS, fontweight="bold",
             color=S.INK, va="top")
    pr = pd.read_csv(V1D / "ed16_signature_matched_control_pairs.csv")
    sm = pd.read_csv(V1D / "ed16_signature_matched_control_summary.csv")
    ax = S.ax_mm(fig, 128, 15, 26, 40)
    rng = np.random.default_rng(0)  # jitter only
    rows = [(sig, cond) for sig in SIG_ORDER for cond in ("serum", "2i")]
    ys = []
    y = 0.0
    for k, (sig, cond) in enumerate(rows):
        if k and k % 2 == 0:
            y += 0.6
        ys.append(y)
        d = pr[(pr.condition == cond) & (pr.signature == sig)].delta_gateway_minus_control.to_numpy(float)
        r = sm[(sm.condition == cond) & (sm.signature == sig)].iloc[0]
        assert abs(d.mean() - r.delta_gateway_minus_control) < 1e-12
        ax.scatter(d, y + rng.uniform(-0.22, 0.22, len(d)), s=2.5, color=CTRL, alpha=0.7, lw=0, zorder=2)
        ax.plot([r.delta_gateway_minus_control] * 2, [y - 0.34, y + 0.34], color=S.INK, lw=1.3, zorder=3)
        # no per-row mean shifts drawn (bar position; values in the caption); p kept as the significance mark
        ax.text(1.04, y, f"p = {fmt_p(r.p_value)}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=S.FS_SMALL, color=S.INK, clip_on=False)
        ax.text(-0.04, y, ("Serum" if cond == "serum" else "2i/LIF"), transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK)
        if cond == "serum":
            genes = r.genes_used.replace(";", ", ")
            ax.text(-0.04, y - 0.62, f"{sig}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=S.FS_SMALL, color=S.INK, fontweight="bold")
        src.append(dict(panel="c", condition=cond, signature=sig, genes=r.genes_used, n_pairs=len(d),
                        mean_delta=r.delta_gateway_minus_control, median_delta=r.median_delta, p=r.p_value,
                        source="analysis/exp/wot/results/derived/ed16_signature_matched_control_{pairs,summary}.csv"))
        y += 1.0
    ax.axvline(0, color=S.INK2, lw=0.6, zorder=1)
    ax.set_ylim(ys[-1] + 0.6, -1.05)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
    ax.set_xlabel("Gateway − control\n(signature rank score)", labelpad=1)
    S.xgrid(ax)
    # no footnotes (gene lists and estimator definitions are in the caption)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed5_values.csv", index=False)
    print(S.save(fig, "ed5_wot_controls"))


if __name__ == "__main__":
    main()
