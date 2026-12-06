"""Fig. 7: listed regulators replicated at gastrulation boundaries in held-out embryo pools.

(a-c) discovery genes of the discovery pools, discovery effect sizes against each flank, with known regulators
      highlighted and the held-out replication state marked (inputs under <work_dir>):
        all genes tested in discovery   heldout/gastrulation/out/run_offset_tmm_groups/discovery/de_<B>.csv.gz
        discovery genes                 .../frozen_genes.csv
        replication (q < 0.1, BH over the K discovery genes) .../confirmation/confirmed_<B>.csv
(d)   cross-boundary dot plot of the replicated regulators (listed and other known): held-out effect size at the
      binding flank (confirmed_<B>.csv, lfc_A_conf / lfc_B_conf).
Regulator classes (source of truth: part E of result table R2, built by supplement/tables/build_tables.py; this script
reads it as <work_dir>/supplement/tables/R2_E_curated_regulators.csv, columns "In the literature-compiled list",
"Discovery gene in discovery pools" and "Replicated in held-out pools (q < 0.1)"):
  listed regulator        = one of the 49 boundary-regulator entries (47 genes) of the literature-compiled list
                            (CURATED_FACTOR_CLASSES of the original analysis, <original_root>/analysis/exp/
                            gastrulation/scripts/_shared.py; its gate/basin classes are not used).
  other known regulator   = named in the Fig. 7 caption or the Results but NOT on the list: Aldh1a2, Cer1, Fgf18,
                            Ripply2 (paraxial-somitic) and Edn3, Nog, Wnt3a (neural crest). All seven are discovery
                            genes and replicate; they are not on the literature-compiled list, so the panel counts use
                            listed genes only.
  Drawn as: listed = circle (filled, replicated; open, not replicated), bold label if replicated; other known = square,
  gray fill with ink edge, regular-weight ink label. Same marker and label rule in (d).
The panel source keeps the column `curated` (= listed or other known; read by supplement/tables/build_tables.py) and
adds `listed` and `regulator_class`.
lfc_A, lfc_B are log2(flank / gateway); drawn as log2(gateway / flank) = -lfc.
This script reads the builder's table, so build_tables.py runs first; the builder cross-checks part E against this
script's panel source (fig8_values.csv) when that file exists (analysis/README.md, "Order").
Outputs: <figures_dir>/fig8_gastrulation_regulators.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig8_values.csv. Run: python analysis/figures/fig8_gastrulation_regulators.py (or run.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import ast

import numpy as np
import pandas as pd

import style as S

R = P.out("heldout/gastrulation") / "out/run_offset_tmm_groups"
SHARED = P.original("analysis/exp/gastrulation/scripts/_shared.py")
S5E = P.out("supplement/tables") / "R2_E_curated_regulators.csv"
LISTCOL = "In the literature-compiled list"
BOUNDARIES = [("APS_DE", "aps_to_de", "Anterior primitive streak", "definitive endoderm", "APS–DE"),
              ("PAR_SOM", "paraxial_to_somitic", "Paraxial mesoderm", "somitic mesoderm", "Paraxial–somitic"),
              ("FMH_NC", "brain_to_neural_crest", "Fore/mid/hindbrain", "neural crest", "Neural crest")]
S5E_NAME = {"APS_DE": "Anterior Primitive Streak–Def. endoderm", "PAR_SOM": "Paraxial mesoderm–Somitic mesoderm",
            "FMH_NC": "Forebrain-Midbrain-Hindbrain–Neural crest"}
FLANK_SHORT = {"APS_DE": ("APS", "DE"), "PAR_SOM": ("paraxial", "somitic"), "FMH_NC": ("FMH", "neural crest")}
# regulators named in the Fig. 7 caption and in the regulator paragraph of the Results; used only to check S5_E
NAMED = {"PAR_SOM": ["Tcf15", "Meox1", "Foxc2", "Dmrt2", "Ripply2", "Pax3", "Fgf18", "Cer1", "Aldh1a2", "Ccnd2"],
         "FMH_NC": ["Wnt1", "Msx1", "Sox9", "Pax3", "Nog", "Wnt3a", "Edn3"], "APS_DE": []}
OTHER_EXPECTED = {"APS_DE": set(), "PAR_SOM": {"Aldh1a2", "Cer1", "Fgf18", "Ripply2"}, "FMH_NC": {"Edn3", "Nog", "Wnt3a"}}
OTHER_FACE = S.INK2      # other known regulator: square, gray fill, ink edge


def v1_curated():
    """CURATED_FACTOR_CLASSES (the literature-compiled list; v1 = original analysis) parsed from the archived
    _shared.py with ast.literal_eval, without importing that module."""
    src = SHARED.read_text()
    key = "CURATED_FACTOR_CLASSES: dict[str, dict[str, str]] = "
    i = src.index(key) + len(key)
    j = src.index("\n}\n", i) + 2
    return ast.literal_eval(src[i:j])


def load():
    """Per boundary: discovery gene test, replication table, discovery genes and the listed / other regulators, after
    checking the regulator table against the original list, the named regulators and the held-out files."""
    cur = v1_curated()
    s5 = pd.read_csv(S5E)
    assert (s5[LISTCOL] == "yes").sum() == 49 and s5.loc[s5[LISTCOL] == "yes", "Regulator"].nunique() == 47
    fz = pd.read_csv(R / "frozen_genes.csv")
    out = {}
    for b, v1key, a, bb, short in BOUNDARIES:
        de = pd.read_csv(R / f"discovery/de_{b}.csv.gz")
        conf = pd.read_csv(R / f"confirmation/confirmed_{b}.csv").set_index("gene")
        fr = fz[fz.boundary == b].set_index("gene")
        t = s5[s5.Boundary == S5E_NAME[b]].set_index("Regulator")
        listed = set(t.index[t[LISTCOL] == "yes"])
        other = set(t.index[t[LISTCOL] == "no"])
        # the regulator table agrees with the original list, the named regulators and the held-out discovery and
        # replication files
        assert listed == set(cur.get(v1key, {})), b
        assert listed | other == set(cur.get(v1key, {})) | set(NAMED[b]) and other == OTHER_EXPECTED[b], b
        for g, r in t.iterrows():
            frozen = g in fr.index
            assert r["Discovery gene in discovery pools"] == (fr.loc[g, "direction"] if frozen else "no"), (b, g)
            if frozen:
                assert (r["Replicated in held-out pools (q < 0.1)"] == "yes") == bool(conf.loc[g, "confirmed"]), (b, g)
        assert all(g in fr.index and bool(conf.loc[g, "confirmed"]) for g in other), b
        out[b] = dict(de=de, conf=conf, frozen=fr, listed=sorted(listed), other=sorted(other),
                      curated=sorted(listed | other))
    return out


def panel_scatter(fig, ax, b, D, src):
    """One of panels a-c: all genes tested in discovery (grey), discovery genes (filled if replicated) and regulators
    (circles: listed; squares: other known). Returns the regulator and bell-gene counts of the boundary."""
    de, conf, fr, listed, other = D["de"], D["conf"], D["frozen"], D["listed"], D["other"]
    xa, xb = -de.lfc_A.to_numpy(float), -de.lfc_B.to_numpy(float)
    fx, fy = -fr.lfc_A.to_numpy(float), -fr.lfc_B.to_numpy(float)
    ok = (np.abs(fx) < 9.99) & (np.abs(fy) < 9.99)          # +-10 = glmGamPoi clamp; drawn at the axis edge
    lo = min(-2.2, np.nanmin(np.r_[fx[ok], fy[ok]]) - 0.5)
    hi = max(3.0, np.nanmax(np.r_[fx[ok], fy[ok]]) + 0.5)
    inside = (xa > lo) & (xa < hi) & (xb > lo) & (xb < hi)
    pad = 0.025 * (hi - lo)
    clipped = ~((fx > lo + pad) & (fx < hi - pad) & (fy > lo + pad) & (fy < hi - pad))
    fx = np.clip(fx, lo + pad, hi - pad)
    fy = np.clip(fy, lo + pad, hi - pad)
    D["n_clipped"] = int(clipped.sum())
    ax.scatter(xa[inside], xb[inside], s=0.6, color=S.BG_CELLS, alpha=0.5, lw=0, rasterized=True, zorder=1)
    is_conf = conf.reindex(fr.index).confirmed.astype(bool).to_numpy()
    list_mask = fr.index.isin(listed)
    oth_mask = fr.index.isin(other)
    reg_mask = list_mask | oth_mask
    assert not (list_mask & oth_mask).any()
    # discovery genes that are not regulators
    m = ~reg_mask
    for mk, sel in (("o", ~clipped), ("D", clipped)):
        ax.scatter(fx[m & is_conf & sel], fy[m & is_conf & sel], s=6, marker=mk, color=S.INK2, lw=0, zorder=2)
        ax.scatter(fx[m & ~is_conf & sel], fy[m & ~is_conf & sel], s=6, marker=mk, facecolor=S.SURF,
                   edgecolor=S.INK2, lw=0.5, zorder=2)
    assert not (reg_mask & clipped).any()
    # regulators among the discovery genes
    labs = []
    idx = list(fr.index)
    for g in fr.index[reg_mask]:
        ii = idx.index(g)
        x, y = fx[ii], fy[ii]
        c = bool(conf.loc[g, "confirmed"])
        if g in listed:
            ax.scatter([x], [y], s=20, facecolor=S.INK if c else S.SURF, edgecolor=S.INK, lw=0.8, zorder=4)
            labs.append((g, x, y, c))
        else:
            ax.scatter([x], [y], s=17, marker="s", facecolor=OTHER_FACE, edgecolor=S.INK, lw=0.8, zorder=4)
            labs.append((g, x, y, "other"))
    if b == "APS_DE":  # no regulator among the discovery genes here: label the four discovery genes instead
        assert not reg_mask.any()
        for g in fr.index:
            ii = idx.index(g)
            labs.append((g, fx[ii], fy[ii], None))
    place_labels(ax, labs, lo, hi, columns=(b != "APS_DE"))
    for v in (0.5,):
        ax.axvline(v, color=S.GRID, lw=0.5, zorder=0)
        ax.axhline(v, color=S.GRID, lw=0.5, zorder=0)
    for v in (-0.5,):
        ax.axvline(v, color=S.GRID, lw=0.5, zorder=0)
        ax.axhline(v, color=S.GRID, lw=0.5, zorder=0)
    ax.axvline(0, color=S.BASE, lw=0.5, zorder=0)
    ax.axhline(0, color=S.BASE, lw=0.5, zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    fa, fb = FLANK_SHORT[b]
    ax.set_xlabel(f"log2 (gateway / {fa}), discovery", labelpad=1)
    ax.set_ylabel(f"log2 (gateway / {fb}), discovery", labelpad=1)
    for g in fr.index:
        cls = "listed regulator" if g in listed else "other known regulator (not on the list)" if g in other else ""
        src.append(dict(panel="a-c", boundary=b, gene=g, direction=fr.loc[g, "direction"],
                        log2_gw_over_A_disc=-fr.loc[g, "lfc_A"], log2_gw_over_B_disc=-fr.loc[g, "lfc_B"],
                        q_disc=fr.loc[g, "q"], confirmed=bool(conf.loc[g, "confirmed"]),
                        q_conf=conf.loc[g, "q_conf"], curated=g in listed or g in other, listed=g in listed,
                        regulator_class=cls,
                        source="heldout/gastrulation/out/run_offset_tmm_groups/frozen_genes.csv; "
                               f"confirmation/confirmed_{b}.csv; supplement/tables/R2_E_curated_regulators.csv"))
    return dict(n_list=int(list_mask.sum()), n_list_conf=int((list_mask & is_conf).sum()),
                n_other=int(oth_mask.sum()), n_other_conf=int((oth_mask & is_conf).sum()),
                n_bell_conf=int(is_conf[fr.direction.to_numpy() == "bell"].sum()),
                n_bell=int((fr.direction == "bell").sum()),
                list_not_conf=sorted(fr.index[list_mask & ~is_conf]))


def label_style(c):
    """c: True = listed, replicated (bold ink); False = listed, not replicated (regular gray);
    'other' = other known regulator (regular ink); None = plain discovery-gene label (regular ink)."""
    return dict(fontweight="bold" if c is True else "normal", color=S.INK2 if c is False else S.INK)


def place_labels(ax, labs, lo, hi, columns=False):
    """Labels in two side columns with leader lines (columns=True), or greedy placement around each point."""
    if columns and len(labs) > 5:
        span = hi - lo
        step = 0.052 * span
        xc = np.median([l[1] for l in labs])
        for side in ("L", "R"):
            sub = sorted([l for l in labs if (l[1] <= xc) == (side == "L")], key=lambda t: -t[2])
            if not sub:
                continue
            ys = [hi - 0.04 * span]
            for _ in sub[1:]:
                ys.append(ys[-1] - step)
            x_lab = lo + 0.03 * span if side == "L" else hi - 0.03 * span
            for (g, x, y, c), yl in zip(sub, ys):
                ax.annotate(g, (x, y), (x_lab, yl), fontsize=S.FS_SMALL, style="italic", **label_style(c),
                            ha="left" if side == "L" else "right", va="center", zorder=5,
                            arrowprops=dict(arrowstyle="-", lw=0.35, color=S.MUTED, shrinkA=1, shrinkB=2.5))
        return
    span = hi - lo
    w_per_char, h = 0.034 * span, 0.06 * span
    placed = []
    offs = [(0.04, 0.04), (0.04, -0.07), (-0.04, 0.04), (-0.04, -0.07), (0.07, 0.11), (-0.07, 0.11),
            (0.07, -0.14), (-0.07, -0.14), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.16), (0.0, -0.18)]
    for g, x, y, c in sorted(labs, key=lambda t: -t[2]):
        w = w_per_char * len(g)
        for dx, dy in offs:
            ox, oy = x + dx * span, y + dy * span
            left = ox if dx >= 0 else ox - w
            box = (left, oy - h / 2, left + w, oy + h / 2)
            if box[0] < lo or box[2] > hi or box[1] < lo or box[3] > hi:
                continue
            if all(box[2] < p[0] or box[0] > p[2] or box[3] < p[1] or box[1] > p[3] for p in placed):
                placed.append(box)
                ax.annotate(g, (x, y), (ox, oy), fontsize=S.FS_SMALL, style="italic", **label_style(c),
                            ha="left" if dx >= 0 else "right", va="center", zorder=5,
                            arrowprops=dict(arrowstyle="-", lw=0.4, color=S.MUTED, shrinkA=0, shrinkB=2))
                break


def legend_row(fig, y_mm, items):
    """One legend row at y_mm: items are (marker, face, edge, size, label, width in mm)."""
    lg = S.ax_mm(fig, 12, y_mm, 166, 3.6)
    lg.axis("off")
    lg.set_xlim(0, 166)
    lg.set_ylim(0, 1)
    xx = 0
    for mk, fc, ec, sz, lab, w in items:
        lg.scatter([xx + 1], [0.5], s=sz, marker=mk, facecolor=fc, edgecolor=ec, lw=0.8 if sz > 6 else 0.5)
        lg.text(xx + 2.6, 0.5, lab, fontsize=S.FS_SMALL, va="center", color=S.INK)
        xx += w


def main():
    """Draw panels a-d, check the regulator counts quoted in the text and write the panel source table."""
    D = load()
    src = []
    H = 121.0  # no notes or label key
    fig = S.figure(H)
    xs = [12, 72, 132]
    w = 46
    counts = {}
    for k, ((b, _, a, bb, short), x0, let) in enumerate(zip(BOUNDARIES, xs, "abc")):
        S.letter(fig, x0 - 11.5, 1.5, let)
        fig.text((x0 - 5.5) / 180, 1 - 2.1 / H, {"APS_DE": "Anterior primitive streak–definitive endoderm",
                                                   "PAR_SOM": "Paraxial–somitic mesoderm",
                                                   "FMH_NC": "Fore/mid/hindbrain–neural crest"}[b],
                 fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
        ax = S.ax_mm(fig, x0, 9.5, w, w)
        c = panel_scatter(fig, ax, b, D[b], src)
        counts[b] = c
        assert c["n_other"] == c["n_other_conf"] == len(OTHER_EXPECTED[b])
        note = (f"{c['n_list_conf']} of {c['n_list']} listed regulators replicated" if c["n_list"]
                else "no listed regulator in discovery")
        D[b]["note"] = note
        fig.text((x0 - 5.5) / 180, 1 - 5.4 / H, note, fontsize=S.FS_SMALL, color=S.INK2, va="top", linespacing=1.1)
    assert (counts["PAR_SOM"]["n_list_conf"], counts["PAR_SOM"]["n_list"]) == (8, 9)
    assert (counts["FMH_NC"]["n_list_conf"], counts["FMH_NC"]["n_list"]) == (4, 5)
    assert counts["APS_DE"]["n_list"] == 0
    # legend for a-c (two rows)
    legend_row(fig, 64.5, [("o", S.INK, S.INK, 20, "listed regulator, replicated", 36),
                           ("o", S.SURF, S.INK, 20, "listed regulator, not replicated", 42),
                           ("s", OTHER_FACE, S.INK, 17, "other known regulator, replicated", 55)])
    legend_row(fig, 68.9, [("o", S.INK2, S.INK2, 6, "other discovery gene, replicated", 36),
                           ("o", S.SURF, S.INK2, 6, "other discovery gene, not replicated", 42),
                           ("o", S.BG_CELLS, S.BG_CELLS, 2, "all genes tested in discovery", 55)])

    # (d) cross-boundary dot plot of replicated regulators -------------------------------------------------
    yd = -1.0   # shift of panel d below the two-row legend
    S.letter(fig, 0.5, 76.5 + yd, "d")
    fig.text(6 / 180, 1 - (77.1 + yd) / H, "Replicated regulators across boundaries",
             fontsize=S.FS, fontweight="bold", color=S.INK, va="top")
    genes = []
    for b, *_ in BOUNDARIES:
        fr, conf, cur = D[b]["frozen"], D[b]["conf"], D[b]["curated"]
        for g in fr.index:
            if g in cur and bool(conf.loc[g, "confirmed"]) and g not in genes:
                genes.append(g)
    # order: by the first boundary at which the gene replicates, then by held-out effect (binding flank)

    def eff(b, g):
        c = D[b]["conf"].loc[g]
        e = np.array([-c.lfc_A_conf, -c.lfc_B_conf])
        return float(e.min()) if c.direction == "bell" else float(e.max())

    order = []
    for b, *_ in BOUNDARIES:
        gs = [g for g in genes if g in D[b]["frozen"].index and bool(D[b]["conf"].loc[g, "confirmed"]) and g not in order]
        gs.sort(key=lambda g: -abs(eff(b, g)))
        order += gs
    # a gene is "listed" in (d) if it is listed at every boundary where it is drawn (true for all 18 here)
    listed_any = {g for b, *_ in BOUNDARIES for g in D[b]["listed"]}
    other_any = {g for b, *_ in BOUNDARIES for g in D[b]["other"]}
    assert not (listed_any & other_any) and set(order) <= (listed_any | other_any)
    ax = S.ax_mm(fig, 32, 82.5 + yd, 128, 20)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(2.6, -0.6)
    smax = 2.6
    for j, g in enumerate(order):
        for i, (b, *_r) in enumerate(BOUNDARIES):
            fr, conf = D[b]["frozen"], D[b]["conf"]
            if g not in fr.index:
                ax.text(j, i, "–", ha="center", va="center", fontsize=S.FS_SMALL, color=S.MUTED)
                continue
            e = eff(b, g)
            c = bool(conf.loc[g, "confirmed"])
            size = 6 + 70 * min(abs(e), smax) / smax
            is_other = g in D[b]["other"]
            assert is_other or g in D[b]["listed"], (b, g)
            if is_other:
                ax.scatter([j], [i], s=size * np.pi / 4, marker="s", facecolor=OTHER_FACE, edgecolor=S.INK, lw=0.8,
                           zorder=3)
            else:
                mk = "o" if conf.loc[g, "direction"] == "bell" else "v"
                ax.scatter([j], [i], s=size, marker=mk, facecolor=S.INK if c else S.SURF, edgecolor=S.INK, lw=0.8,
                           zorder=3)
            src.append(dict(panel="d", boundary=b, gene=g, direction=conf.loc[g, "direction"],
                            heldout_min_log2_gw_over_flank=e, confirmed=c, q_conf=conf.loc[g, "q_conf"],
                            listed=not is_other,
                            regulator_class="other known regulator (not on the list)" if is_other else "listed regulator",
                            source=f"heldout/gastrulation/out/run_offset_tmm_groups/confirmation/confirmed_{b}.csv"))
    ax.set_xticks(range(len(order)), order, rotation=55, ha="right", fontsize=S.FS_SMALL, style="italic")
    for tl in ax.get_xticklabels():
        tl.set_fontweight("bold" if tl.get_text() in listed_any else "normal")  # same label rule as (a-c)
        tl.set_color(S.INK)
    ax.set_yticks(range(3), [b[4] for b in BOUNDARIES], fontsize=S.FS_SMALL)
    ax.tick_params(length=0)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    for i in range(3):
        ax.axhline(i, color=S.GRID, lw=0.4, zorder=0)
    # size and marker legend
    lg2 = S.ax_mm(fig, 12, 114.5 + yd, 166, 4)
    lg2.axis("off")
    lg2.set_xlim(0, 166)
    lg2.set_ylim(0, 1)
    lg2.text(0, 0.5, "Held-out log2 fold change:", fontsize=S.FS_SMALL,
             va="center", color=S.INK)
    xx = 31
    for v in (0.5, 1.0, 2.0):
        lg2.scatter([xx], [0.5], s=6 + 70 * v / smax, facecolor=S.INK, edgecolor=S.INK, lw=0.8)
        lg2.text(xx + 2.2, 0.5, f"{v:g}", fontsize=S.FS_SMALL, va="center", color=S.INK)
        xx += 8
    lg2.scatter([xx + 1], [0.5], s=26, marker="o", facecolor=S.SURF, edgecolor=S.INK, lw=0.8)
    lg2.text(xx + 3.2, 0.5, "listed, bell", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg2.scatter([xx + 18], [0.5], s=26, marker="v", facecolor=S.SURF, edgecolor=S.INK, lw=0.8)
    lg2.text(xx + 20.2, 0.5, "listed, valley", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg2.scatter([xx + 37], [0.5], s=22, marker="s", facecolor=OTHER_FACE, edgecolor=S.INK, lw=0.8)
    lg2.text(xx + 39.2, 0.5, "other known, bell", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg2.text(xx + 59, 0.5, "–  not in discovery", fontsize=S.FS_SMALL, va="center", color=S.INK2)

    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig8_values.csv", index=False)
    # run log: counts per boundary, the note under each panel title and the gene order of (d)
    print({b: {k: v for k, v in c.items()} for b, c in counts.items()})
    print({b: D[b]["note"].replace("\n", " | ") for b in D})
    print(order)
    print(S.save(fig, "fig8_gastrulation_regulators"))


if __name__ == "__main__":
    main()
