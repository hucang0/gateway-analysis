"""Extended Data Fig. 9 (file name figS6): localization test for the 23 boundaries that pass the interface test,
with its sensitivity to the subcluster resolution of the relabeling null.

Stored inputs only (no recomputation), written by nulls_and_fate/atlas_nulls/localization.py:
  work_dir/nulls/atlases/localization/localization.csv              (primary rule)
  work_dir/nulls/atlases/localization/localization_sensitivity.csv  (fixed resolutions 0.5, 2.0)
(a) contact ratio |C|/min(n_A, n_B) of each boundary against the 5th-95th percentiles and median of the
    subcluster-relabeling null; filled = localized interface (BH q <= 0.05), open = broad overlap zone;
    "‡" = third-state flag.
(b) localization call at resolution 0.5, under the primary rule and at resolution 2.0 (blue = localized), with the
    number of localized boundaries under each column. The asserts fix the reported counts (8 of 23 localized;
    1, 8 and 15 across the three resolutions).

Writes <figures_dir>/supp/figS6_localization.{pdf,png} and
<work_dir>/supplement/figures/panel_sources/S6_panel_sources.csv.
Run: python analysis/supplement/figures/figS6_localization.py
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

LOCDIR = "nulls/atlases/localization"
L = pd.read_csv(P.out(LOCDIR) / "localization.csv")
S = pd.read_csv(P.out(LOCDIR) / "localization_sensitivity.csv")
assert len(L) == 23 and int(L.localized.sum()) == 8

ORDER = [
    ("wot_serum", "MET|IPS", "WOT serum", "MET–iPSC"),
    ("wot_2i", "MET|IPS", "WOT 2i/LIF", "MET–iPSC"),
    ("gastrulation", "Anterior Primitive Streak|Def. endoderm", "Gastrulation", "APS–DE"),
    ("gastrulation", "Paraxial mesoderm|Somitic mesoderm", "Gastrulation", "Paraxial–Somitic mesoderm"),
    ("gastrulation", "Forebrain-Midbrain-Hindbrain|Neural crest", "Gastrulation", "FMH–NC"),
    ("gastrulation", "Haematoendothelial progenitors|Mixed mesoderm", "Gastrulation", "Haemato-endothelial–Mixed meso."),
    ("pancreas", "Ngn3 low EP|Ngn3 high EP", "Pancreas E15.5", "Ngn3 low EP–Ngn3 high EP"),
    ("pancreas", "Ngn3 high EP|Pre-endocrine", "Pancreas E15.5", "Ngn3 high EP–Pre-endocrine"),
    ("pancreas", "Pre-endocrine|Alpha", "Pancreas E15.5", "Pre-endocrine–Alpha"),
    ("pancreas", "Pre-endocrine|Beta", "Pancreas E15.5", "Pre-endocrine–Beta"),
    ("pancreas", "Pre-endocrine|Epsilon", "Pancreas E15.5", "Pre-endocrine–Epsilon"),
    ("pancreas", "Alpha|Epsilon", "Pancreas E15.5", "Alpha–Epsilon"),
    ("pancreas", "Alpha|Beta", "Pancreas E15.5", "Alpha–Beta"),
    ("pancreas_e14", "Ngn3 high EP|Pre-endocrine", "Pancreas E14.5", "Ngn3 high EP–Pre-endocrine"),
    ("pancreas_e14", "Pre-endocrine|Alpha", "Pancreas E14.5", "Pre-endocrine–Alpha"),
    ("pancreas_e14", "Pre-endocrine|Beta", "Pancreas E14.5", "Pre-endocrine–Beta"),
    ("kidney", "PTS3|NewPT1", "Kidney", "PTS3–NewPT1"),
    ("kidney", "PTS2|PTS1", "Kidney", "PTS2–PTS1"),
    ("kidney", "PTS2|NewPT1", "Kidney", "PTS2–NewPT1"),
    ("kidney", "PTS1|NewPT1", "Kidney", "PTS1–NewPT1"),
    ("kidney", "PTS2|NewPT2", "Kidney", "PTS2–NewPT2"),
    ("kidney", "PC1|PC2", "Kidney", "PC1–PC2"),
    ("kidney", "DCT|DCT-CNT", "Kidney", "DCT–DCT-CNT"),
]
assert len(ORDER) == 23

rows_src = []


def src(panel, quantity, value, source_file, field, note=""):
    rows_src.append(dict(figure="S6", panel=panel, quantity=quantity, value=value, source_file=source_file,
                         source_field=field, note=note))


FIG_H = 136   # no footnote (in the caption)
fig = figure(FIG_H)
n = len(ORDER)
row_h = 4.6
top = 12.0
H = n * row_h
# panel a: contact ratio vs null (log x)
axa = ax_mm(fig, 60, top, 68, H)
# panel b: q at three resolutions
axb = ax_mm(fig, 136, top, 42, H)
letter(fig, 0, 2, "a")
letter(fig, 131, 2, "b")

y = np.arange(n)[::-1]
prev_ds = None
for i, (ds, pair, dlab, plab) in enumerate(ORDER):
    r = L[(L.dataset == ds) & (L.pair == pair)].iloc[0]
    yi = y[i]
    # null: 5th-95th percentile bar, median tick
    axa.plot([r.null_q05, r.null_q95], [yi, yi], color=OTHER, lw=2.6, solid_capstyle="butt", zorder=1)
    axa.plot([r.null_q50], [yi], marker="|", ms=5.5, mew=1.0, color=INK2, zorder=2)
    loc = bool(r.localized)
    axa.plot([r.contact_ratio], [yi], marker="o", ms=3.6, mfc=BLUE if loc else SURF, mec=BLUE if loc else INK2,
             mew=0.8, zorder=3)
    flag = "  ‡" if bool(r.third_state_flag) else ""
    # row labels (in figure mm coordinates to the left of panel a)
    ymm = top + (n - 1 - yi) * row_h + row_h / 2
    W, Hf = fig.get_size_inches() / MM
    if ds != prev_ds:
        fig.text(1.0 / W, 1 - ymm / Hf, dlab, fontsize=FS, color=INK, va="center", ha="left", fontweight="bold")
        prev_ds = ds
    fig.text(58.5 / W, 1 - ymm / Hf, plab + flag, fontsize=FS, color=INK, va="center", ha="right")
    for q, nm in ((r.contact_ratio, "contact ratio"), (r.null_q05, "null 5th percentile"),
                  (r.null_q50, "null median"), (r.null_q95, "null 95th percentile")):
        src("a", f"{dlab} {plab}: {nm}", f"{q:.4f}", f"{LOCDIR}/localization.csv", f"dataset={ds}; pair={pair}; "
            + {"contact ratio": "contact_ratio", "null 5th percentile": "null_q05", "null median": "null_q50",
               "null 95th percentile": "null_q95"}[nm])
    src("a", f"{dlab} {plab}: localized (primary rule)", str(loc), f"{LOCDIR}/localization.csv", "localized; p_BH")
    # panel b: three resolutions
    cols = []
    s05 = S[(S.dataset == ds) & (S.pair == pair) & (S.resolution == 0.5)].iloc[0]
    s20 = S[(S.dataset == ds) & (S.pair == pair) & (S.resolution == 2.0)].iloc[0]
    for xi, (pbh, locd, res, nsub, fname, fld) in enumerate([
            (s05.p_BH, s05.localized, 0.5, s05.n_subclusters, "localization_sensitivity.csv", "resolution=0.5"),
            (r.p_BH, r.localized, r.resolution, r.n_subclusters, "localization.csv", "primary rule"),
            (s20.p_BH, s20.localized, 2.0, s20.n_subclusters, "localization_sensitivity.csv", "resolution=2.0")]):
        axb.add_patch(plt.Rectangle((xi - 0.36, yi - 0.36), 0.72, 0.72, facecolor=BLUE if locd else NEUTRAL,
                                    edgecolor="none", zorder=1))
        txt = ("<0.01" if pbh < 0.01 else "1" if pbh >= 0.995 else f"{pbh:.3f}" if pbh < 0.1 else f"{pbh:.2f}")
        # per-cell q values not printed (`txt` is unused; call pattern only; q values in the panel sources and,
        # for the primary rule, in result table R3)
        src("b", f"{dlab} {plab}: BH-adjusted p at {fld} (resolution {res}, {int(nsub)} subclusters)",
            f"{pbh:.4f}", f"{LOCDIR}/{fname}", f"dataset={ds}; pair={pair}; {fld}; p_BH, localized={bool(locd)}")
    # primary resolution per boundary: in the caption and panel sources (not printed)
    src("b", f"{dlab} {plab}: resolution used by the primary rule (subclusters)",
        f"{r.resolution} ({int(r.n_subclusters)})", f"{LOCDIR}/localization.csv", "resolution; n_subclusters")

# group separators between WOT (rows 0-1), gastrulation (2-5), pancreas E15.5 (6-12), E14.5 (13-15) and kidney
seps = [1.5, 5.5, 12.5, 15.5]
for s in seps:
    yy = n - 1 - s
    axa.axhline(yy, color=GRID, lw=0.5, zorder=0)
    axb.axhline(yy, color=GRID, lw=0.5, zorder=0)
    W, Hf = fig.get_size_inches() / MM

axa.set_xscale("log")
axa.set_xlim(0.006, 3.0)
axa.set_ylim(-0.6, n - 0.4)
axa.set_yticks([])
axa.spines["left"].set_visible(False)
axa.set_xticks([0.01, 0.03, 0.1, 0.3, 1, 3])
axa.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
axa.set_xlabel("Contact ratio")
xgrid(axa)

axb.set_xlim(-0.5, 2.5)
axb.set_ylim(-0.6, n - 0.4)
axb.set_yticks([])
axb.set_xticks([0, 1, 2])
axb.set_xticklabels(["0.5", "primary\nrule", "2.0"])
axb.tick_params(axis="x", length=0)
axb.xaxis.set_ticks_position("top")
axb.xaxis.set_label_position("top")
axb.set_xlabel("Subcluster resolution", labelpad=2)
for s in ("left", "bottom", "top", "right"):
    axb.spines[s].set_visible(False)

# totals under panel b
tot = [int(S[S.resolution == 0.5].localized.sum()), int(L.localized.sum()), int(S[S.resolution == 2.0].localized.sum())]
for xi, t in enumerate(tot):
    axb.text(xi, -1.35, f"{t} of 23", ha="center", va="center", fontsize=FS, color=INK, fontweight="bold",
             clip_on=False)
src("b", "localized boundaries at resolution 0.5 / primary rule / 2.0", f"{tot[0]}/23; {tot[1]}/23; {tot[2]}/23",
    f"{LOCDIR}/localization.csv; {LOCDIR}/localization_sensitivity.csv", "sum(localized) per resolution")
assert tot == [1, 8, 15], tot

# legend under panel a
leg = [Line2D([], [], marker="o", ls="", ms=3.6, mfc=BLUE, mec=BLUE, label="localized interface"),
       Line2D([], [], marker="o", ls="", ms=3.6, mfc=SURF, mec=INK2, mew=0.8, label="broad overlap zone"),
       Line2D([], [], color=OTHER, lw=2.6, label="null, 5th–95th percentile"),
       Line2D([], [], marker="|", ls="", ms=5.5, mew=1.0, color=INK2, label="null median")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(2 / 180, 1 - (top + H + 8.5) / FIG_H), ncol=2,
           frameon=False, fontsize=FS_SMALL, columnspacing=1.4)

# WOT fold-below-null values used in the caption (ratio of stored values)
for ds in ("wot_serum", "wot_2i"):
    r = L[(L.dataset == ds)].iloc[0]
    src("a", f"{ds} null median / contact ratio", f"{r.null_q50 / r.contact_ratio:.1f}", f"{LOCDIR}/localization.csv",
        "null_q50 / contact_ratio", "display ratio of two stored values")
    src("a", f"{ds} null 5th percentile / contact ratio", f"{r.null_q05 / r.contact_ratio:.1f}",
        f"{LOCDIR}/localization.csv", "null_q05 / contact_ratio", "display ratio of two stored values")
    src("a", f"{ds} contact set size", str(int(r.n_contact)), f"{LOCDIR}/localization.csv", "n_contact")

r05 = S[(S.dataset == "wot_serum") & (S.resolution == 0.5)].iloc[0]
src("b", "WOT serum at resolution 0.5: unadjusted p; BH q", f"{r05.p:.3f}; {r05.p_BH:.3f}",
    f"{LOCDIR}/localization_sensitivity.csv", "dataset=wot_serum; resolution=0.5; p; p_BH")
save(fig, "figS6_localization")
out = PANEL_SOURCES / "S6_panel_sources.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["figure", "panel", "quantity", "value", "source_file", "source_field", "note"])
    w.writeheader()
    w.writerows(rows_src)
print("wrote", out, len(rows_src), "rows")
