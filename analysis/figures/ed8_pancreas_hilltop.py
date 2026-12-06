"""Hilltop lineage-bias correlations across percentile thresholds (original percentile sets; one panel; output
ed8_pancreas_hilltop). The values are reported in the pancreas Results; this figure is not a figure of the paper. The
ed<n> prefix of the file name is not an Extended Data number of the paper.

Source: <work_dir>/original_analysis/pancreas/results/derived/pancreas/hilltop_threshold_robustness.csv (Spearman rho
of Arx, Pdx1, Gch1 with fate bias among cells of the alpha-exit or beta-exit set at the 93rd-97th percentiles).
The hilltop-versus-Pre-endocrine volcano of the original analysis (Mann-Whitney on cells selected on the same data;
derived/pancreas/hilltop_vs_preend_de.csv) is a same-data gene test and is not drawn.
Outputs: <figures_dir>/ed8_pancreas_hilltop.{pdf,png}; <work_dir>/figures/panel_sources/ed8_values.csv.
Run: python analysis/figures/ed8_pancreas_hilltop.py (or run.py).
"""
from __future__ import annotations

import pandas as pd

import pancreas_common as P
import style as S

H = 47.5
GENES = [("Arx", P.ALPHA_C, "alpha determinant"), ("Pdx1", P.BETA_C, "beta-skewed"), ("Gch1", "#898781", "near-neutral")]


def main():
    """Draw rho against the percentile threshold for Arx, Pdx1 and Gch1 (band: |rho| < 0.1)."""
    d = pd.read_csv(P.V1_DER / "hilltop_threshold_robustness.csv")
    src = []
    fig = S.figure(H)
    S.letter(fig, 0, 1.5, "a")
    fig.text(6 / 180, 1 - 2.1 / H, "Spearman rho across thresholds", fontsize=S.FS,
             fontweight="bold", color=S.INK, va="top")
    for k, (gene, col, cat) in enumerate(GENES):
        x0 = 14 + k * 57
        ax = S.ax_mm(fig, x0, 12, 44, 27)
        sub = d[d.gene == gene].sort_values("percentile")
        ax.axhspan(-0.1, 0.1, color="#efeee9", zorder=0, lw=0)
        ax.axhline(0, color=S.BASE, lw=0.5, zorder=1)
        ax.plot(sub.percentile, sub.rho, color=col, lw=1.0, zorder=2)
        ax.scatter(sub.percentile, sub.rho, s=14, color=col, edgecolor=S.SURF, lw=0.8, zorder=3)
        for _, r in sub.iterrows():
            src.append(dict(panel="a", gene=gene, percentile=int(r.percentile), rho=r.rho, p=r.p_value,
                            source="analysis/exp/pancreas/results/derived/pancreas/hilltop_threshold_robustness.csv"))
        lo, hi = sub.rho.min(), sub.rho.max()
        nd = 3 if gene == "Gch1" else 2
        rng_txt = f"rho {lo:+.{nd}f} to {hi:+.{nd}f}".replace("-", "−")
        ax.text(0.97, 0.30 if gene == "Pdx1" else 0.70, rng_txt, transform=ax.transAxes, fontsize=S.FS_SMALL,
                va="center", ha="right", color=S.INK)
        ax.set_ylim(-0.8, 0.8)
        ax.set_yticks([-0.6, -0.3, 0, 0.3, 0.6])
        ax.set_xticks(sub.percentile)
        ax.set_xlim(92.6, 97.4)
        ax.set_xlabel("Percentile threshold")
        if k == 0:
            ax.set_ylabel("Spearman rho")
        ax.set_title(f"{gene} ({cat})", fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2, fontstyle="normal")
        S.ygrid(ax)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed8_values.csv", index=False)
    print(S.save(fig, "ed8_pancreas_hilltop"))


if __name__ == "__main__":
    main()
