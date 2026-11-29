"""Fig. 11: evidence profile for the 27 boundaries (categorical matrix, no composite score).

Source: evidence_table/master_table.csv (columns documented in master_table_columns.csv).
Every cell value is a stored master-table value; the only operations are formatting, row ordering and counting.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import re

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

import style as S

MT = P.out("evidence_table") / "master_table.csv"

CAT_ORDER = ["localized interface", "broad overlap zone", "no interface"]
CAT_TITLE = {"localized interface": "Localized interfaces", "broad overlap zone": "Broad overlap zones",
             "no interface": "No interface"}
ATLAS_ORDER = ["WOT serum", "WOT 2i", "Gastrulation", "Pancreas E15.5", "Pancreas E14.5", "Kidney"]
ATLAS_LABEL = {"WOT serum": "WOT serum", "WOT 2i": "WOT 2i/LIF", "Gastrulation": "Gastrulation",
               "Pancreas E15.5": "Panc. E15.5", "Pancreas E14.5": "Panc. E14.5", "Kidney": "Kidney"}
# shortened so the pancreas labels do not run into the interface-test column (hi/lo, Ngn3 high/low)
PAIR_LABEL = {"Ngn3 low EP–Ngn3 high EP": "EP lo–EP hi", "Ngn3 high EP–Pre-endo": "EP hi–Pre-endo",
              "Ductal–Ngn3 low EP": "Ductal–EP lo"}

# cell states -> (face, text colour, glyph, hatch)
ST = {
    "met": (S.BLUE, "#ffffff", "✓", None),
    "partial": (S.LIGHTBLUE, S.INK, "○", None),
    "notmet": (S.NEUTRAL, S.INK, "✗", None),
    "nt": (S.NEUTRAL, S.INK2, "", "//////"),
    "na": (None, S.MUTED, "", None),
}


def fnum(x, small=0.1):
    return f"{x:.3f}" if x < small else f"{x:.2f}"


def fint(x):
    return f"{int(round(x)):,}"


def unit_cells(detail):
    m = re.search(r"([\d,]+) gateway cells", str(detail))
    return int(m.group(1).replace(",", "")) if m else None


UNIT_SHORT = {"E14.5": "E14.5", "E15.5": "E15.5", "confirmation pools": "pools", "confirmation animals": "animals",
              "WOT 2i": "2i/LIF", "WOT serum": "serum"}


def build_rows(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["cat_i"] = d.category.map({c: i for i, c in enumerate(CAT_ORDER)})
    d["atlas_i"] = d.atlas.map({a: i for i, a in enumerate(ATLAS_ORDER)})
    d["row_i"] = np.arange(len(d))
    d = d.sort_values(["cat_i", "atlas_i", "row_i"]).reset_index(drop=True)
    recs = []
    for _, r in d.iterrows():
        rec = {"atlas": r.atlas, "pair": PAIR_LABEL.get(r.pair_short, r.pair_short).replace("IPS", "iPSC"),
               "category": r.category}
        g1 = bool(r.g1_pass)
        # Interface test
        rec["g1"] = ("met" if g1 else "notmet", f"{fint(r.g1_n_gateway)} · {r.g1_J:.2f}")
        # third-state flags: F full data, S selection set, C confirmation set (None = not applicable)
        def fl(v):
            if pd.isna(v):
                return None
            return bool(v) if not isinstance(v, str) else v == "True"
        rec["flags"] = (fl(r.g1_third_state) if g1 else None, fl(r.bt_flag_selection_set) if g1 else None,
                        fl(r.bt_flag_confirmation_set) if g1 else None)
        # localization
        if g1:
            loc = str(r.loc_localized) == "True"
            rec["loc"] = ("met" if loc else "notmet", f"{fnum(r.loc_contact_ratio)} · {fnum(r.loc_p_BH)}")
        else:
            rec["loc"] = ("na", "–")
        # recurrence in an independent unit
        if r.e3_result == "pass":
            rec["recur"] = ("met", f"{UNIT_SHORT[r.e3_unit]} · {fint(unit_cells(r.e3_detail))}")
        elif g1:
            rec["recur"] = ("nt", "no unit")
        else:
            rec["recur"] = ("na", "–")
        # held-out expression above both flanks (scorecard E4a call; value from the ho_* block)
        call = r.sc_heldout_genes
        if call == "not testable":
            rec["ho"] = ("na", "–")
        else:
            dagger = ""
            if r.atlas == "WOT serum":
                txt = f"{int(r.ho_split_bell)} split"
            elif pd.notna(r.ho_frozen_bell) and pd.notna(r.ho_confirmed_bell):
                txt = f"{int(r.ho_confirmed_bell)}/{int(r.ho_frozen_bell)}"
                if str(r.ho_pass_P) == "False":
                    dagger = "†"
            elif pd.notna(r.ho_frozen_bell) and r.ho_frozen_bell == 0:
                txt = "0 discovery"
            elif pd.notna(r.ho_split_bell):
                txt = f"{int(r.ho_split_bell)} split"
            else:
                txt = "no discovery"
            n_pos = (r.ho_confirmed_bell if (pd.notna(r.ho_confirmed_bell) and r.atlas != "WOT serum")
                     else (r.ho_split_bell if pd.notna(r.ho_split_bell) else 0))
            assert (call == "pass") == (n_pos >= 1), (r.atlas, r.pair_short, call, n_pos)
            rec["ho"] = ("met" if call == "pass" else "notmet", txt + dagger)
        # boundary-level test, family BH over 23 (named program = q <= 0.05 and >= 1 glmGamPoi call)
        if str(r.bt_in_family) != "True":
            rec["bt"] = ("na", "–")
        elif not str(r.bt_bh_status).startswith("tested"):
            rec["bt"] = ("nt", "n.t. (p = 1)")
        elif str(r.bt_named_program) == "True":
            rec["bt"] = ("met", f"named · q {r.bt_q_BH23:.3f}")
        elif str(r.bt_sig_BH23) == "True":
            rec["bt"] = ("partial", f"q {r.bt_q_BH23:.3f} · 0 calls")
        else:
            rec["bt"] = ("notmet", f"q {fnum(r.bt_q_BH23)}")
        # doublet upper limit (outward-rounded one-sided 95% bound)
        rec["dbl"] = None if (pd.isna(r.dbl_fU) or not g1) else float(r.dbl_fU)
        rec["dbl_ok"] = str(r.dbl_validated) == "True"
        # WOT fate (A1, frozen full-depth set) and nested classifier (count-split set)
        if r.atlas.startswith("WOT"):
            rec["fate"] = ("met" if r.wot_A1_lo > 0 else "notmet",
                           f"{r.wot_A1_logOR:.2f} [{r.wot_A1_lo:.2f}, {r.wot_A1_hi:.2f}]")
            rec["clf"] = ("met" if r.wot_nclf_auroc > r.wot_nclf_null_auroc_q95 else "notmet",
                          f"{r.wot_nclf_auroc:.3f}")
        else:
            rec["fate"] = ("na", "–")
            rec["clf"] = ("na", "–")
        recs.append(rec)
    return pd.DataFrame(recs)


def tallies(d: pd.DataFrame):
    fam = d[d.bt_in_family.astype(str) == "True"]
    t = {
        "g1": int(d.g1_pass.astype(bool).sum()),
        "loc": int((fam.loc_localized.astype(str) == "True").sum()),
        "e3_pass": int((d.e3_result == "pass").sum()),
        "e3_testable": int(d.e3_result.isin(["pass", "fail"]).sum()),
        "ho": int((fam.sc_heldout_genes == "pass").sum()),
        "named": int((fam.bt_named_program.astype(str) == "True").sum()),
        "sig": int((fam.bt_sig_BH23.astype(str) == "True").sum()),
        "dbl_max": float(fam.dbl_fU.max()),
        "n_fam": len(fam),
    }
    # numbers quoted in the Section 2.8 text and in the brief
    assert len(d) == 27 and t["n_fam"] == 23 and t["g1"] == 23
    assert t["loc"] == 8 and t["e3_pass"] == 19 and t["e3_testable"] == 19
    assert t["ho"] == 20 and t["named"] == 5 and t["sig"] == 6 and abs(t["dbl_max"] - 0.09) < 1e-9
    return t


def cell(ax, x, y, w, h, state, text, fs=S.FS_SMALL):
    face, tc, glyph, hatch = ST[state]
    if face is not None:
        ax.add_patch(FancyBboxPatch((x + 0.25, y + 0.3), w - 0.5, h - 0.6,
                                    boxstyle="round,pad=0,rounding_size=0.45", fc=face,
                                    ec=("#a9a8a2" if hatch else "none"), lw=0, hatch=hatch, zorder=1))
    if glyph:
        ax.text(x + 1.3, y + h / 2, glyph, ha="center", va="center", fontsize=fs, color=tc, zorder=3,
                fontfamily=["DejaVu Sans"])
        ax.text(x + 2.4, y + h / 2, text, ha="left", va="center", fontsize=fs, color=tc, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, zorder=3)


def flag_cell(ax, x, y, w, h, flags):
    for i, f in enumerate(flags):
        cx = x + w * (i + 0.5) / 3
        if f is None:
            ax.text(cx, y + h / 2, "–", ha="center", va="center", fontsize=S.FS_SMALL, color=S.MUTED)
        else:
            sz = 1.5
            ax.add_patch(Rectangle((cx - sz / 2, y + h / 2 - sz / 2), sz, sz, fc=S.INK if f else "none",
                                   ec=S.INK if f else S.INK2, lw=0.5, zorder=3))


def dbl_cell(ax, x, y, w, h, v, ok):
    if v is None or pd.isna(v):
        ax.text(x + w / 2, y + h / 2, "–", ha="center", va="center", fontsize=S.FS_SMALL, color=S.MUTED)
        return
    x0, bw = x + 0.6, w * 0.52            # bar track: 0 to 10 %
    ax.add_patch(Rectangle((x0, y + h / 2 - 0.55), bw, 1.1, fc=S.NEUTRAL, ec="none", zorder=1))
    # neutral bar, so that blue in this figure means only "criterion met"
    ax.add_patch(Rectangle((x0, y + h / 2 - 0.55), bw * v / 0.10, 1.1, fc=S.MUTED, ec="none", zorder=2))
    ax.text(x0 + bw + 0.8, y + h / 2, f"{v * 100:.0f}%" + ("" if ok else "*"), ha="left", va="center",
            fontsize=S.FS_SMALL, color=S.INK)


COLS = [  # key, width (mm), header lines (bold), sub-header
    ("g1", 16.0, ["Interface", "test"], "cells · J"),
    ("flags", 8.5, ["Third-", "state"], "F  S  C"),
    ("loc", 16.0, ["", "Localization"], "ratio · q"),
    ("recur", 19.0, ["Recurrence,", "other unit"], "unit · cells"),
    ("ho", 14.5, ["Held-out,", "above flanks"], "bell genes"),
    ("bt", 19.0, ["", "Boundary test"], "program · q"),
    ("dbl", 13.5, ["A+B", "doublets"], "upper limit"),
    ("fate", 19.0, ["WOT", "same-day fate"], "log OR [95% CI]"),
    ("clf", 12.0, ["WOT", "classifier"], "AUROC"),
]


def main():
    d = pd.read_csv(MT)
    t = tallies(d)
    R = build_rows(d)
    S.SRC.mkdir(parents=True, exist_ok=True)
    out = R.copy()
    for k in ("g1", "loc", "recur", "ho", "bt", "fate", "clf"):
        out[k + "_state"] = out[k].map(lambda v: v[0])
        out[k + "_value"] = out[k].map(lambda v: v[1])
        del out[k]
    out["flags_F_S_C"] = out.pop("flags").map(lambda f: "/".join("na" if v is None else str(v) for v in f))
    out.to_csv(S.SRC / "fig12_cells.csv", index=False)

    row_h, head_h, grp_h = 4.1, 11.5, 4.6
    x_atlas, w_atlas, w_pair = 0.5, 13.5, 23.5
    x0 = x_atlas + w_atlas + w_pair
    widths = [c[1] for c in COLS]
    xs = list(x0 + np.concatenate([[0], np.cumsum(widths)[:-1]]))
    total_w = x0 + sum(widths)
    n_grp = 3
    body_h = len(R) * row_h + n_grp * grp_h
    foot_h, leg_h = 7.0, 4.0
    H = head_h + body_h + foot_h + leg_h + 1.5
    fig = S.figure(H)
    ax = S.ax_mm(fig, 0, 0, S.WIDTH_MM, H)
    ax.set_xlim(0, S.WIDTH_MM)
    ax.set_ylim(H, 0)
    ax.axis("off")
    assert total_w <= S.WIDTH_MM - 0.5, total_w

    # headers
    ax.text(x_atlas, head_h - 1.4, "Atlas", fontsize=S.FS, color=S.INK, fontweight="bold", va="bottom")
    ax.text(x_atlas + w_atlas, head_h - 1.4, "Boundary (A–B)", fontsize=S.FS, color=S.INK,
            fontweight="bold", va="bottom")
    for (k, w, h1, h2), x in zip(COLS, xs):
        for j, line in enumerate(h1):
            ax.text(x + w / 2, head_h - 7.6 + 2.9 * j, line, ha="center", va="bottom", fontsize=S.FS_SMALL,
                    color=S.INK, fontweight="bold")
        ax.text(x + w / 2, head_h - 1.4, h2, ha="center", va="bottom", fontsize=S.FS_SMALL, color=S.INK2)
    ax.plot([x_atlas, total_w], [head_h - 0.3] * 2, color=S.BASE, lw=0.5)

    y = head_h
    for cat in CAT_ORDER:
        sub = R[R.category == cat]
        ax.text(x_atlas, y + grp_h / 2 + 0.3, f"{CAT_TITLE[cat]} ({len(sub)})", fontsize=S.FS, color=S.INK2,
                fontweight="bold", va="center")
        y += grp_h
        prev_atlas = None
        for _, r in sub.iterrows():
            if r.atlas != prev_atlas:
                ax.text(x_atlas, y + row_h / 2, ATLAS_LABEL[r.atlas], fontsize=S.FS_SMALL, color=S.INK,
                        va="center")
                if prev_atlas is not None:
                    ax.plot([x_atlas, total_w], [y, y], color=S.GRID, lw=0.4, zorder=0)
            prev_atlas = r.atlas
            ax.text(x_atlas + w_atlas, y + row_h / 2, r.pair, fontsize=S.FS_SMALL, color=S.INK, va="center")
            for (k, w, _, _), x in zip(COLS, xs):
                if k == "flags":
                    flag_cell(ax, x, y, w, row_h, r["flags"])
                elif k == "dbl":
                    dbl_cell(ax, x, y, w, row_h, r.dbl, r.dbl_ok)
                else:
                    cell(ax, x, y, w, row_h, *r[k])
            y += row_h
        ax.plot([x_atlas, total_w], [y + 0.2, y + 0.2], color=S.BASE, lw=0.5)

    # column tallies (counts of stored calls; family of 23 boundaries that pass the interface test)
    foot = {"g1": (f"{t['g1']}/27", "pass"), "loc": (f"{t['loc']}/{t['n_fam']}", "localized"),
            "recur": (f"{t['e3_pass']}/{t['e3_testable']}", "of testable"),
            "ho": (f"{t['ho']}/{t['n_fam']}", "≥ 1 gene"),
            "bt": (f"{t['named']} named", f"{t['sig']} with q ≤ 0.05"),
            "dbl": (f"≤ {t['dbl_max'] * 100:.0f}%", f"{t['n_fam']}/{t['n_fam']} sets"),
            "fate": ("2/2", "CI above 0"), "clf": ("2/2", "> null q95")}
    for (k, w, _, _), x in zip(COLS, xs):
        if k in foot:
            ax.text(x + w / 2, y + 2.1, foot[k][0], ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK,
                    fontweight="bold")
            ax.text(x + w / 2, y + 4.7, foot[k][1], ha="center", va="center", fontsize=S.FS_SMALL, color=S.INK2)

    # legend
    ly = y + foot_h + 1.6
    items = [("met", "criterion met"), ("notmet", "not met"), ("partial", "q ≤ 0.05, no held-out gene call"),
             ("nt", "not testable")]
    lx = x_atlas
    for st, lab in items:
        cell(ax, lx, ly - 2.0, 6.0, 4.0, st, "")
        ax.text(lx + 6.6, ly, lab, fontsize=S.FS_SMALL, color=S.INK, va="center")
        lx += 7.0 + {"met": 15.5, "notmet": 9.5, "partial": 37.0, "nt": 14.0}[st]
    # flags legend
    for i, (f, lab) in enumerate([(True, "third-state flag"), (False, "no flag")]):
        sz, cx = 1.5, lx + i * 24.0 + 1.0
        ax.add_patch(Rectangle((cx - sz / 2, ly - sz / 2), sz, sz, fc=S.INK if f else "none",
                               ec=S.INK if f else S.INK2, lw=0.5))
        ax.text(cx + 1.6, ly, lab, fontsize=S.FS_SMALL, color=S.INK, va="center")

    print(S.save(fig, "fig12_evidence_profile"))
    print("height_mm", round(H, 1), "table width", round(total_w, 1))


if __name__ == "__main__":
    main()
