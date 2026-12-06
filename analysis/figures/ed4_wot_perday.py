"""Per-day WOT enrichment of the original percentile-selected gateway sets (panels a, b; output ed4_wot_perday). An
additional figure for an analysis described in the text; not a figure of the paper. The ed<n> prefix of the file name is not
an Extended Data number of the paper (analysis/README.md maps the scripts to the paper); the "edfig6" in the input
names is the name of the transport-map outputs.

Drawn from the stored tables below, all under <work_dir>/transport_maps/results/ (written by
nulls_and_fate/transport_maps/s4_claims.py), plus the joined per-cell tables of the original analysis in
<original_root>/analysis/exp/wot/results/derived/local_validation/ (recount of cells per day).
Outputs: <figures_dir>/ed4_wot_perday.{pdf,png}; <work_dir>/figures/panel_sources/ed4_values.csv.
Run: python analysis/figures/ed4_wot_perday.py (or run.py).

Sources (stored outputs only; nothing is recomputed for plotting):
  (a) serum, transport maps of the original analysis (unchanged):
      transport_maps/results/edfig6_per_day_serum_hist.csv
      (equal, to 1e-12, to the archived analysis/exp/wot/results/derived/local_validation/ed_wotVgateway_serum.csv)
  (b) 2i/LIF, recomputed transport maps (transport_maps):
      transport_maps/results/edfig6_per_day_2i_new.csv
  pooled Mantel-Haenszel OR [95% CI] and the decile cutoff: transport_maps/results/claims_detail.json
      (keys serum_hist / 2i_new, claim C5: 26.4 [9.9, 70.6] serum, 45.8 [7.9, 266] 2i/LIF recomputed)

Statistic (archived functions of render_ed_wotVgateway.py, as called by the transport-map claims script, stat_C5):
  - "top decile": F_iPSC >= the 90th percentile of the positive F_iPSC values of non-iPSC cells on days 8-18, ONE cutoff
    per condition, pooled over days (not a within-day percentile); serum 1.729e-6, 2i/LIF recomputed 7.935e-6.
  - per day: gateway cells versus non-gateway MET cells of the same day, days with >= 3 of each; 2 x 2 table (a, b, c, d);
    OR and Woolf 95% CI with 0.5 added to every cell (Haldane-Anscombe); two-sided Fisher exact p.
  - pooled: Mantel-Haenszel OR on the uncorrected tables, Robins-Breslow-Greenland 95% CI.
The script re-derives every plotted per-day OR/CI and both pooled values from the stored (a, b, c, d) and asserts that they
equal the stored numbers; it also recounts gateway and MET cells per day from the stored joined tables (counts do not
depend on the maps).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import json

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import style as S

R04 = P.out("transport_maps") / "results"
LV = P.original("analysis/exp/wot/results/derived/local_validation")
H = 66.0
AX_X, AX_W = 13.0, 57.0          # axis left edge (mm from the panel origin) and width
# text columns (mm from the panel origin). No per-day count and percentage columns and no footnote (counts and
# percentages are in panel_sources/ed4_values.csv; definitions are in the caption).
COL = {"day": 10.0, "mark": 71.5, "pooled": 71.5}
AX_Y = 11.0
XLIM = (0.1, 1e4)
PANELS = [("a", "serum", "serum_hist", "edfig6_per_day_serum_hist.csv", "Serum, published maps",
           (26.4, 9.9, 70.6), 83),
          ("b", "2i", "2i_new", "edfig6_per_day_2i_new.csv", "2i/LIF, recomputed maps",
           (45.8, 7.9, 266.0), 85)]


def mark(p):
    """Significance mark of a Fisher p value (*** < 0.001, ** < 0.01, * < 0.05, ns)."""
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"


def haldane_woolf(a, b, c, d):
    """Odds ratio with 0.5 added to every cell (Haldane-Anscombe) and its Woolf 95% CI."""
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    lo = np.log(aa * dd / (bb * cc))
    se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    return np.exp(lo), np.exp(lo - 1.96 * se), np.exp(lo + 1.96 * se)


def mantel_haenszel(df):
    """Copy of render_ed_wotVgateway.mantel_haenszel (used only to check the stored pooled values)."""
    R = S_ = P = Q = Qd = 0.0
    for a, b, c, d in df[["a", "b", "c", "d"]].to_numpy(float):
        n = a + b + c + d
        R += a * d / n
        S_ += b * c / n
        P += (a + d) * a * d / n ** 2
        Q += ((a + d) * b * c + (b + c) * a * d) / n ** 2
        Qd += (b + c) * b * c / n ** 2
    orr = R / S_
    se = np.sqrt(P / (2 * R ** 2) + Q / (2 * R * S_) + Qd / (2 * S_ ** 2))
    return orr, np.exp(np.log(orr) - 1.96 * se), np.exp(np.log(orr) + 1.96 * se)


def rich(fig, x_mm, y_mm, parts, ha="left", color=S.INK):
    """One line of text from pieces (text, size_pt, italic, baseline shift in pt; negative = down), so that a subscript
    can be set at >= 6 pt (a mathtext subscript would shrink to 0.7 x). y_mm is the baseline, from the top."""
    W, Hh = fig.get_size_inches() / S.MM
    r = fig.canvas.get_renderer()
    ts = [fig.text(0, 0, s, fontsize=sz, style="italic" if it else "normal", color=color, va="baseline", ha="left")
          for s, sz, it, _ in parts]
    ws = [t.get_window_extent(r).width / fig.dpi * 25.4 for t in ts]
    x = x_mm - (sum(ws) / 2 if ha == "center" else 0.0)
    for t, w, (_, _, _, dy) in zip(ts, ws, parts):
        t.set_position((x / W, 1 - (y_mm - dy * 25.4 / 72) / Hh))
        x += w
    assert x < W - 3.0, f"line ends at {x:.1f} mm: {''.join(p[0] for p in parts)[:60]}"
    return x


def F_IPSC():
    """F (italic, 6.5 pt) with subscript iPSC (6 pt, baseline 1.8 pt lower)."""
    return [("F", S.FS, True, 0.0), ("iPSC", S.FS_SMALL, False, -1.8)]


def main():
    """Re-derive and assert every plotted value from the stored 2 x 2 tables, then draw the two forest plots."""
    detail = json.load(open(R04 / "claims_detail.json"))
    fig = S.figure(H)
    src = []
    for letter, cond, key, fn, title, rounded, n_set in PANELS:
        df = pd.read_csv(R04 / fn)
        c5 = detail[key]["C5"]
        # --- checks against the stored values -------------------------------------------------------------------
        for _, r in df.iterrows():
            orr, lo, hi = haldane_woolf(r.a, r.b, r.c, r.d)
            assert np.allclose([orr, lo, hi], [r.OR, r.ci_lo, r.ci_hi], rtol=1e-10), (cond, r.day)
            assert abs(fisher_exact([[r.a, r.b], [r.c, r.d]])[1] - r.p) < 1e-12
            assert r.a + r.b == r.n_gw and r.c + r.d == r.n_ctrl
        assert len(df) == c5["n_days"] and int((df.p < 0.05).sum()) == c5["n_days_p05"]
        mh = mantel_haenszel(df)
        assert np.allclose(mh, [c5["mh_or"], *c5["mh_ci"]], rtol=1e-10), (cond, mh)
        assert np.allclose(np.round([mh[0], mh[1], mh[2] if mh[2] < 100 else round(mh[2])], 1), rounded), (cond, mh)
        j = pd.read_csv(LV / f"{cond}_joined_validation.csv.gz", usecols=["day", "major", "is_gateway"])
        gw = j.is_gateway.astype(bool).to_numpy()
        met = (~gw) & (j.major.astype(str) == "MET").to_numpy()
        assert gw.sum() == n_set
        for _, r in df.iterrows():
            assert (gw & (j.day == r.day)).sum() == r.n_gw and (met & (j.day == r.day)).sum() == r.n_ctrl
        if cond == "2i":  # check that the 2i/LIF table holds the values on the recomputed maps
            assert abs(df.set_index("day").loc[10.0, "OR"] - 4.807) < 1e-3
        assert df.ci_lo.min() > XLIM[0] and df.ci_hi.max() < XLIM[1]
        # --- panel ---------------------------------------------------------------------------------------------
        x0 = 0.0 if letter == "a" else 90.0
        S.letter(fig, x0, 1.5, letter)
        fig.text((x0 + 6) / 180, 1 - 2.1 / H, title, fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
        ax = S.ax_mm(fig, x0 + AX_X, AX_Y, AX_W, 44)
        fx = {k: (v - AX_X) / AX_W for k, v in COL.items()}  # column positions in axes fraction
        n = len(df)
        ys = np.arange(n)[::-1] + 1.6
        for y, (_, r) in zip(ys, df.iterrows()):
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=S.GATEWAY, lw=0.9, solid_capstyle="butt", zorder=2)
            ax.scatter([r.OR], [y], s=13, color=S.GATEWAY, edgecolor=S.SURF, linewidth=0.6, zorder=3)
            ax.text(fx["day"], y, f"{r.day:.1f}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=S.FS_SMALL, color=S.INK)
            ax.text(fx["mark"], y, mark(r.p), transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=S.FS_SMALL, color=S.INK)
            src.append(dict(panel=letter, condition=cond, maps="original (stored)" if cond == "serum" else "recomputed",
                            row="day", day=r.day, n_gateway=int(r.n_gw), n_met=int(r.n_ctrl), a=int(r.a), b=int(r.b),
                            c=int(r.c), d=int(r.d), pct_gateway_top=r.pct_gw, pct_met_top=r.pct_ctrl, OR=r.OR,
                            ci_lo=r.ci_lo, ci_hi=r.ci_hi, fisher_p=r.p, mark=mark(r.p), cutoff_p90=c5["cutoff_p90"],
                            estimator="Haldane-Anscombe OR (+0.5), Woolf 95% CI; two-sided Fisher exact p",
                            source=f"transport_maps/results/{fn}"))
        yp = 0.0
        dh = 0.36
        ax.fill([mh[1], mh[0], mh[2], mh[0]], [yp, yp + dh, yp, yp - dh], color=S.INK, lw=0, zorder=3)
        ax.text(fx["day"], yp, "Pooled", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=S.FS_SMALL, color=S.INK, fontweight="bold")
        ax.text(fx["pooled"], yp, f"{mh[0]:.1f} [{mh[1]:.1f}, {mh[2]:.0f}]" if mh[2] >= 100 else
                f"{mh[0]:.1f} [{mh[1]:.1f}, {mh[2]:.1f}]", transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=S.FS_SMALL, color=S.INK, fontweight="bold")
        src.append(dict(panel=letter, condition=cond, maps="original (stored)" if cond == "serum" else "recomputed",
                        row="pooled", n_gateway=int(df.n_gw.sum()), n_met=int(df.n_ctrl.sum()), OR=mh[0], ci_lo=mh[1],
                        ci_hi=mh[2], cutoff_p90=c5["cutoff_p90"],
                        estimator="Mantel-Haenszel OR (uncorrected tables), Robins-Breslow-Greenland 95% CI",
                        source="transport_maps/results/claims_detail.json (" + key + ", C5)"))
        # column heads
        top = n + 1.6 - 0.25
        for xx, s, ha in ((fx["day"], "Day", "right"),):
            ax.text(xx, 1.0, s, transform=ax.transAxes, ha=ha, va="bottom", fontsize=S.FS_SMALL,
                    color=S.INK2, fontweight="bold")
        ax.axvline(1, color=S.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(*XLIM)
        ax.set_xticks([0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"])
        ax.minorticks_off()
        ax.set_ylim(-0.75, top + 0.45)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        S.xgrid(ax)
        rich(fig, x0 + AX_X + AX_W / 2, AX_Y + 44 + 7.6, [("Odds ratio, top decile of ", S.FS, False, 0.0)] + F_IPSC(),
             ha="center")
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed4_values.csv", index=False)
    print(S.save(fig, "ed4_wot_perday"))


if __name__ == "__main__":
    main()
