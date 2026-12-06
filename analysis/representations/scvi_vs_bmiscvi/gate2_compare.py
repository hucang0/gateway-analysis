#!/usr/bin/env python
"""Held-out gene comparison: bell/valley lists with scVI-selected cells vs the BMI-selected lists of the held-out
analyses (same unit/fold, same gene-test code, same offset; Supplementary Note 3, Extended Data Fig. 10 l,
figS7_scvi_vs_bmiscvi.py). Writes gate2/list_comparison.csv.

    python gate2_compare.py      (after gate2_test.py for the three units)

Each scVI seed is compared with the BMI-selected list of gate2_test.py; the held-out analysis's own BMI list is
compared with it as a cross-check that both runs give the same calls. Reading of the recovery of BMI bell genes:
"reproduced" if at least half of them are called with scVI cells and at least 90% of the genes called in either list
have the same LFC signs against both flanks, "partly reproduced" if at least 20% are recovered, else "not reproduced".
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

E.set_threads(1)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

WOTH = P.out("heldout/wot")
PAN = P.out("nulls/atlases") / "pancreas/pancreas"
GAS = P.out("heldout/gastrulation")
T = E.STEP / "gate2" / "test"
SEEDS = [42, 0, 1, 2]


def tag(a, b):
    return f"{a}__{b}".replace(" ", "_")


def gas_run_tag(m):
    return "offset_logL_superseded" if m == "logL" else "offset_" + "".join(c if c.isalnum() else "_" for c in m)[:60]


def ptag(pair):
    return pair.replace("|", "__").replace(" ", "_")


def specs():
    """(unit, pair, BMI-selected table of gate2_test.py, {seed: scVI-selected table}, the held-out analysis's own BMI list
    (cross-check))."""
    out = []
    units = {"wot_serum_train": ["MET|IPS"], "pancreas_train": ["Pre-endocrine|Alpha", "Pre-endocrine|Beta"],
             "gastrulation_disc": ["Haematoendothelial progenitors|Mixed mesoderm", "Anterior Primitive Streak|Def. endoderm",
                                   "Paraxial mesoderm|Somitic mesoderm", "Forebrain-Midbrain-Hindbrain|Neural crest"]}
    gkeys = {"Haematoendothelial progenitors|Mixed mesoderm": "HAE_MIX", "Anterior Primitive Streak|Def. endoderm": "APS_DE",
             "Paraxial mesoderm|Somitic mesoderm": "PAR_SOM", "Forebrain-Midbrain-Hindbrain|Neural crest": "FMH_NC"}
    for unit, pairs in units.items():
        for pair in pairs:
            mine = T / unit / f"BMI__{ptag(pair)}__called.csv.gz"
            sc = {s: T / unit / f"scVI_seed{s}__{ptag(pair)}__called.csv.gz" for s in SEEDS}
            if unit == "wot_serum_train":
                own_list = WOTH / "out/v2_serum_genes_glmgampoi_tmm_groups.csv.gz"
            elif unit == "pancreas_train":
                own_list = PAN / f"gate2_tmm_groups/testfold_genetest_{ptag(pair)}.csv.gz"
            else:
                own_list = GAS / f"out/run_{gas_run_tag('tmm_groups')}/discovery/de_{gkeys[pair]}.csv.gz"
            out.append((unit, pair, mine, sc, own_list))
    return out


def compare(A: pd.DataFrame, Bt: pd.DataFrame, nameA: str, nameB: str) -> dict:
    """A = reference list (BMI or seed i), B = other list (gene-test tables with gene, bell, valley, lfc_A, lfc_B).

    Overlap of bell and valley lists in both directions (Wilson intervals) and Jaccard; sign agreement of lfc_A and
    lfc_B over the genes called in either list and tested in both; opposite calls; Spearman correlation of the LFCs
    over all genes tested in both."""
    r = {"ref": nameA, "other": nameB}
    for d in ("bell", "valley"):
        a = set(A.loc[A[d], "gene"])
        b = set(Bt.loc[Bt[d], "gene"])
        i = len(a & b)
        r[f"n_{d}_ref"], r[f"n_{d}_other"], r[f"n_{d}_both"] = len(a), len(b), i
        r[f"{d}_frac_ref_in_other"] = i / len(a) if a else np.nan
        r[f"{d}_frac_ref_in_other_ci"] = E.wilson(i, len(a))
        r[f"{d}_frac_other_in_ref"] = i / len(b) if b else np.nan
        r[f"{d}_frac_other_in_ref_ci"] = E.wilson(i, len(b))
        r[f"{d}_jaccard"] = i / len(a | b) if (a | b) else np.nan
    m = A.merge(Bt, on="gene", suffixes=("_r", "_o"))
    called = (m.bell_r | m.valley_r | m.bell_o | m.valley_o)
    mc = m[called]
    agree = (np.sign(mc.lfc_A_r) == np.sign(mc.lfc_A_o)) & (np.sign(mc.lfc_B_r) == np.sign(mc.lfc_B_o))
    r["n_union_called_tested_both"] = int(len(mc))
    r["sign_agree"] = int(agree.sum())
    r["sign_agree_frac"] = float(agree.mean()) if len(mc) else np.nan
    r["sign_agree_ci"] = E.wilson(int(agree.sum()), int(len(mc)))
    # opposite-direction calls (bell in one, valley in the other)
    r["n_opposite_calls"] = int(((m.bell_r & m.valley_o) | (m.valley_r & m.bell_o)).sum())
    r["n_tested_both"] = int(len(m))
    for c in ("lfc_A", "lfc_B"):
        ok = np.isfinite(m[f"{c}_r"]) & np.isfinite(m[f"{c}_o"])
        r[f"spearman_{c}"] = float(stats.spearmanr(m.loc[ok, f"{c}_r"], m.loc[ok, f"{c}_o"]).statistic) if ok.sum() > 2 else np.nan
    return r


def reading(frac, sign):
    """Verbal reading of the bell-gene recovery (thresholds in the module docstring)."""
    if not np.isfinite(frac):
        return "no BMI bell list"
    if frac >= 0.5 and sign >= 0.9:
        return "reproduced"
    if frac >= 0.2:
        return "partly reproduced"
    return "not reproduced"


def main():
    """Compare all available tables of the three units and write gate2/list_comparison.csv."""
    rows = []
    for unit, pair, bmi_path, sc, own_list in specs():
        if not bmi_path.exists():
            E.log(f"BMI-selected table missing: {bmi_path}")
            continue
        Bm = pd.read_csv(bmi_path)
        if own_list.exists():
            r = {"unit": unit, "pair": pair, "comparison": "cross-check: held-out analysis's own BMI list vs this analysis's BMI run", "seed": "",
                 **compare(pd.read_csv(own_list), Bm, "BMI_heldout_analysis", "BMI_this_analysis")}
            rows.append(r)
        tabs = {s: pd.read_csv(p) for s, p in sc.items() if p.exists()}
        for s, t in tabs.items():
            r = {"unit": unit, "pair": pair, "comparison": "BMI vs scVI", "seed": s, **compare(Bm, t, "BMI", f"scVI_seed{s}")}
            r["reading"] = reading(r["bell_frac_ref_in_other"], r["sign_agree_frac"])
            r["primary"] = s == 42
            rows.append(r)
        for s1, s2 in itertools.combinations(sorted(tabs), 2):
            rows.append({"unit": unit, "pair": pair, "comparison": "scVI seed vs seed", "seed": f"{s1}-{s2}",
                         **compare(tabs[s1], tabs[s2], f"scVI_seed{s1}", f"scVI_seed{s2}")})
        meta = json.loads((T / unit / "run_meta.json").read_text()) if (T / unit / "run_meta.json").exists() else {}
        for s in SEEDS:
            m = meta.get(f"scVI_seed{s}__{pair}", {})
            if m.get("n_gateway", None) == 0:
                rows.append({"unit": unit, "pair": pair, "comparison": "BMI vs scVI", "seed": s, "reading": "not reproduced (scVI Gate 1 failed)",
                             "primary": s == 42, "n_bell_ref": int(Bm.bell.sum()), "n_bell_other": 0})
    R = pd.DataFrame(rows)
    R.to_csv(E.STEP / "gate2" / "list_comparison.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        cols = [c for c in ["unit", "pair", "comparison", "seed", "n_bell_ref", "n_bell_other", "n_bell_both", "bell_frac_ref_in_other",
                            "bell_frac_other_in_ref", "n_valley_ref", "n_valley_other", "n_valley_both", "sign_agree_frac", "spearman_lfc_A", "reading"] if c in R]
        print(R[cols].to_string())


if __name__ == "__main__":
    main()
