"""Extended Data Fig. 15: kidney gateway cells (original percentile-selected PTS3-NewPT1 set, IRI cells) versus
time-matched PTS3 controls. Redrawn from the stored tables of the original analysis; panel (d) restricted to genes
replicated in held-out animals.
Output <figures_dir>/ed9_kidney_timematched.{pdf,png} (the file name keeps the number it was written under); panel
source <work_dir>/figures/panel_sources/ed9_values.csv. Run: python analysis/figures/ed9_kidney_timematched.py (or run.py).

Sources (<work_dir>/original_analysis/kidney/results/derived/, written by
original_analysis/kidney/kidney_time_matched.py):
  (a) kidney_time_matched_pairs.csv          gateway cells per time point and match level (1:5 controls)
  (b) kidney_time_matched_per_gateway.csv    gateway value and mean of its 5 controls (n_counts, n_genes, pct_mito)
  (c) kidney_time_matched_module_summary.csv mean paired delta, bootstrap 95% CI, one-sided Wilcoxon p
  (d) kidney_time_matched_gene_summary.csv   same per gene (log1p CP10k), restricted to the genes that are
      replicated bell genes at PTS3|NewPT1 in <work_dir>/heldout/atlases/kidney/
      kidney_frozen_genes_confirmation_strict.csv (column confirmed_allK; Jun and Havcr1, asserted)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd

import style as S

DER = P.out("original_analysis/kidney") / "results/derived"
CONF = P.out("heldout/atlases") / "kidney/kidney_frozen_genes_confirmation_strict.csv"
IRI_T = ["4h", "12h", "2d", "14d", "6w"]
H_FIG = 92.0


def text_fig(fig, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS)
    kw.setdefault("color", S.INK)
    fig.text(x / S.WIDTH_MM, 1 - y / H_FIG, s, va="top", **kw)


def forest(ax, rows, xlim, xlabel):
    """Forest rows (label, estimate, lo, hi, text): filled marker = 95% CI excludes 0; single-word capitalized labels
    (gene names) in italics."""
    for i, (lab, est, lo, hi, txt) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=S.INK, lw=0.9, solid_capstyle="butt", zorder=2)
        excl = lo > 0 or hi < 0
        ax.scatter([est], [i], s=16, facecolor=S.GATEWAY if excl else S.SURF, edgecolor=S.GATEWAY, linewidth=0.9,
                   zorder=3)
        ax.text(-0.03, i, lab, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK,
                transform=ax.get_yaxis_transform(), style="italic" if lab[:1].isupper() and " " not in lab else "normal")
    ax.axvline(0, color=S.INK2, lw=0.5, zorder=1)
    ax.set_ylim(len(rows) - 0.4, -0.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, labelpad=1)
    S.xgrid(ax)


def main():
    """Draw panels a-d and write the panel source table."""
    src = []
    pairs = pd.read_csv(DER / "kidney_time_matched_pairs.csv")
    per = pd.read_csv(DER / "kidney_time_matched_per_gateway.csv")
    mod = pd.read_csv(DER / "kidney_time_matched_module_summary.csv")
    gen = pd.read_csv(DER / "kidney_time_matched_gene_summary.csv")
    conf = pd.read_csv(CONF)
    conf = conf[(conf.pair == "PTS3|NewPT1") & (conf.direction == "bell") & conf.confirmed_allK.astype(bool)]
    assert pairs.gateway_id.nunique() == len(per) == 63
    fig = S.figure(H_FIG)

    # (a) sampling design
    S.letter(fig, 0, 1.5, "a")
    text_fig(fig, 6, 2.1, "Sampling design", fontweight="bold")
    lvl = pairs.groupby("gateway_id").agg(tp=("timepoint", "first"),
                                          exact=("match_level", lambda v: bool((v == "sample_timepoint").all())))
    ax = S.ax_mm(fig, 12, 11, 34, 30)
    for i, t in enumerate(IRI_T):
        sub = lvl[lvl.tp == t]
        ne, nf = int(sub.exact.sum()), int((~sub.exact).sum())
        ax.bar(i, ne, width=0.55, color=S.GATEWAY, zorder=2)
        if nf:
            ax.bar(i, nf, bottom=ne, width=0.55, color=S.LIGHTBLUE, zorder=2)
        src.append(dict(panel="a", timepoint=t, n_gateway_exact=ne, n_gateway_fallback=nf,
                        source="analysis/exp/kidney/results/derived/kidney_time_matched_pairs.csv"))
    ax.set_xticks(range(len(IRI_T)), IRI_T)
    ax.set_ylim(0, 45)
    ax.set_ylabel("Gateway cells")
    S.ygrid(ax)
    n_fb = int((~lvl.exact).sum())
    assert n_fb == 0  # all 63 matched within sample and time point (stated in the caption)

    # (b) QC shifts
    S.letter(fig, 82, 1.5, "b")
    text_fig(fig, 88, 2.1, "QC against matched controls", fontweight="bold")
    rng = np.random.default_rng(0)  # jitter only
    mets = [("n_counts", "Library size, log10 UMI", np.log10, "log10"), ("n_genes", "Detected genes, log10", np.log10, "log10"),
            ("pct_mito", "Mitochondrial reads, %", lambda x: 100 * x, "%")]
    for k, (m, title, f, unit) in enumerate(mets):
        ax = S.ax_mm(fig, 96 + k * 29, 11, 22, 30)
        g = f(per[f"gateway_{m}"].to_numpy(float))
        c = f(per[f"control_{m}"].to_numpy(float))
        for x, v, col in ((0, g, S.GATEWAY), (1, c, S.BG_CELLS)):
            ax.scatter(x + rng.uniform(-0.2, 0.2, len(v)), v, s=4, color=col if x == 0 else "#9a9993", alpha=0.8,
                       lw=0, zorder=2)
            med = float(np.median(v))
            ax.plot([x - 0.3, x + 0.3], [med, med], color=S.INK, lw=1.1, zorder=3, solid_capstyle="butt")
        ax.set_xticks([0, 1], ["gateway", "controls"], fontsize=S.FS_SMALL)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, 1.55)
        ax.set_title(f"{title}", fontsize=S.FS_SMALL, color=S.INK, pad=2)
        S.ygrid(ax)
        src.append(dict(panel="b", metric=m, display=unit, median_gateway=float(np.median(g)),
                        median_controls=float(np.median(c)), n=len(g),
                        source="analysis/exp/kidney/results/derived/kidney_time_matched_per_gateway.csv"))

    # (c) module scores
    S.letter(fig, 0, 50.0, "c")
    text_fig(fig, 6, 50.6, "Curated module scores", fontweight="bold")
    ax = S.ax_mm(fig, 30, 60, 50, 18)
    rows = []
    for _, r in mod.iterrows():
        rows.append((r.module, r.mean_delta, r.ci_lo, r.ci_hi, f"{r.mean_delta:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"))
        src.append(dict(panel="c", module=r.module, mean_delta=r.mean_delta, lo=r.ci_lo, hi=r.ci_hi,
                        p_one_sided_wilcoxon=r.p_value,
                        source="analysis/exp/kidney/results/derived/kidney_time_matched_module_summary.csv"))
    forest(ax, rows, (-0.3, 1.9), "Gateway − matched controls (mean score)")

    # (d) replicated genes only
    S.letter(fig, 92, 50.0, "d")
    text_fig(fig, 98, 50.6, "Genes replicated in held-out animals", fontweight="bold")
    keep = [gname for gname in gen.gene if gname in set(conf.gene)]
    assert set(keep) == {"Jun", "Havcr1"}, keep
    dropped = [gname for gname in gen.gene if gname not in set(keep)]
    ax = S.ax_mm(fig, 112, 60, 50, 12)
    rows = []
    for gname in ["Jun", "Havcr1"]:
        r = gen[gen.gene == gname].iloc[0]
        q = conf[conf.gene == gname].q_conf_allK.iloc[0]
        rows.append((gname, r.mean_delta, r.ci_lo, r.ci_hi, f"{r.mean_delta:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]".replace("-", "−")))
        src.append(dict(panel="d", gene=gname, mean_delta=r.mean_delta, lo=r.ci_lo, hi=r.ci_hi,
                        p_one_sided_wilcoxon=r.p_value, heldout_q_conf_allK=q,
                        source="analysis/exp/kidney/results/derived/kidney_time_matched_gene_summary.csv; "
                               "heldout/atlases/kidney/kidney_frozen_genes_confirmation_strict.csv"))
    forest(ax, rows, (-0.4, 1.9), "Gateway − matched controls\n(log1p CP10k)")
    # legend (c, d): filled / open marker = 95% CI excludes / includes 0
    lg = S.ax_mm(fig, 6, 86.0, 80, 3.5)
    lg.axis("off")
    lg.set_xlim(0, 80)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=16, facecolor=S.GATEWAY, edgecolor=S.GATEWAY, linewidth=0.9)
    lg.text(2.6, 0.5, "95% CI excludes 0", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([26], [0.5], s=16, facecolor=S.SURF, edgecolor=S.GATEWAY, linewidth=0.9)
    lg.text(27.6, 0.5, "includes 0", fontsize=S.FS_SMALL, va="center", color=S.INK)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed9_values.csv", index=False)
    print("dropped from (d):", dropped)   # run log: genes of the stored gene summary that are not drawn
    print(S.save(fig, "ed9_kidney_timematched"))


if __name__ == "__main__":
    main()
