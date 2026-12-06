#!/usr/bin/env python
"""Kidney tradeSeq interior peaks vs the strict-design gene lists of the program test (the gene overlap of
s4_gene_overlap.py, repeated for kidney on the strict-design lists; Extended Data Fig. 14).

Reads only stored outputs (no refit):
  * tradeSeq:  comparators/tradeseq/kidney__<A>__<B>/tradeseq_genes.csv
  * strict discovery lists (discovery animals, discovery-only representation):
        heldout/atlases/kidney/strict/gate2_tmm_groups/frozen_<A>__<B>.csv
  * held-out replication of those genes (replication animals):
        heldout/atlases/kidney/kidney_frozen_genes_confirmation_strict.csv
    (column confirmed_allK: one-sided IUT in the discovery direction, BH over the K discovery genes, q < 0.1)
  * tested universe of the program test (reverse direction): strict/gate2_tmm_groups/disc_genetest_<A>__<B>.csv.gz

Writes comparators/gene_overlap_strict/overlap_kidney_strict.csv, config.yaml, manifest.json.

    python overlap_kidney_strict.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

OUT = P.out("comparators") / "gene_overlap_strict"
TS = P.out("comparators") / "tradeseq"
K = P.out("heldout/atlases") / "kidney"
STRICT = K / "strict/gate2_tmm_groups"
CONF = K / "kidney_frozen_genes_confirmation_strict.csv"
B27 = P.out("gate1_calibration") / "boundaries27.csv"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    for base in (P.WORK, P.REPO):
        try:
            return str(p.relative_to(base))
        except ValueError:
            pass
    return str(p)


def main():
    b27 = pd.read_csv(B27)
    kid = b27[(b27.dataset == "kidney") & b27.passed.astype(bool)]
    pairs = [(r.a, r.b) for r in kid.itertuples()]
    assert len(pairs) == 7, pairs
    conf = pd.read_csv(CONF)
    inputs, rows = [B27, CONF], []
    for a, b in pairs:
        pair, stem = f"{a}|{b}", f"{a}__{b}"
        tag = f"kidney__{stem}"
        tsf = TS / tag / "tradeseq_genes.csv"
        T = pd.read_csv(tsf)
        inputs.append(tsf)
        ts_tested = set(T.gene.astype(str))
        Tg = T.set_index(T.gene.astype(str))
        frozen_f = STRICT / f"frozen_{stem}.csv"
        disc_f = STRICT / f"disc_genetest_{stem}.csv.gz"
        if frozen_f.exists():
            inputs += [frozen_f, disc_f]
            fz = pd.read_csv(frozen_f)
            v2_universe = set(pd.read_csv(disc_f, usecols=["gene"]).gene.astype(str))
            note = ""
        else:
            fz = pd.DataFrame(columns=["gene", "direction"])
            v2_universe = set()
            note = "no strict list: Gate 1 failed in the discovery animals"
        if frozen_f.exists() and fz.empty:
            note = "strict discovery gene test made no bell/valley call (no frozen list)"
        cf = conf[conf.pair == pair].set_index("gene")
        for kind, tcol, loc_col, pre, sgn in (("bell", "interior_peak", "peak_interior", "peak", 1), ("valley", "interior_trough", "trough_interior", "trough", -1)):
            Tcalls = set(T.gene[T[tcol].astype(bool)].astype(str))
            frozen_genes = set(fz.gene[fz.direction == kind].astype(str))
            confirmed = {g for g in frozen_genes if g in cf.index and bool(cf.loc[g, "confirmed_allK"])}
            for list_name, V in (("held-out confirmed (strict)", confirmed), ("frozen discovery (strict)", frozen_genes)):
                Vt = V & ts_tested
                hit = Vt & Tcalls
                p, lo, hi = wilson(len(hit), len(Vt))
                Tc_u = Tcalls & v2_universe
                k_rev = len(Tc_u & V)
                p2, lo2, hi2 = wilson(k_rev, len(Tc_u))
                sub = Tg.loc[sorted(Vt)] if Vt else Tg.iloc[0:0]
                rows.append({
                    "dataset": "kidney", "pair": pair, "tag": tag, "kind": kind,
                    "tradeseq_call": tcol, "v2_list": list_name, "primary": list_name.startswith("held-out"),
                    "n_v2": len(V), "n_v2_tested_by_tradeseq": len(Vt), "n_v2_not_tested_by_tradeseq": len(V - ts_tested),
                    "n_v2_called_by_tradeseq": len(hit), "frac_v2_called": p, "frac_v2_called_lo": lo, "frac_v2_called_hi": hi,
                    # diagnostics on the list genes tested by tradeSeq (no significance requirement)
                    "n_v2_extremum_in_interior": int(sub[loc_col].astype(bool).sum()),
                    "n_v2_assoc_q05": int((sub.assoc_q < 0.05).sum()),
                    # same extremum, effect part of the call only (|log2FC| >= 0.5 vs both ends), and significance part only
                    "n_v2_interior_effect_ok": int((sub[loc_col].astype(bool) & (sgn * sub[f"{pre}_log2FC_vs_start"] >= 0.5)
                                                    & (sgn * sub[f"{pre}_log2FC_vs_end"] >= 0.5)).sum()),
                    "n_v2_extremum_q05": int((sub[f"{pre}_q"] < 0.05).sum()),
                    "n_tradeseq_calls": len(Tcalls), "n_tradeseq_calls_in_v2_universe": len(Tc_u),
                    "n_tradeseq_calls_in_v2": k_rev, "frac_tradeseq_in_v2": p2, "frac_tradeseq_in_v2_lo": lo2, "frac_tradeseq_in_v2_hi": hi2,
                    "n_tradeseq_genes_tested": len(ts_tested), "n_v2_universe": len(v2_universe),
                    "genes_v2": ";".join(sorted(V)), "genes_shared": ";".join(sorted(hit)),
                    "genes_v2_not_tested_by_tradeseq": ";".join(sorted(V - ts_tested)),
                    "tradeseq_calls": ";".join(sorted(Tcalls)),
                    "status": "ok" if V else "no v2 genes", "note": note,
                })
    R = pd.DataFrame(rows)
    # pooled rows (gene-boundary pairs; genes recur across PT pairs, so these are not independent)
    for (kind, lst), g in R.groupby(["kind", "v2_list"], sort=False):
        k, n = int(g.n_v2_called_by_tradeseq.sum()), int(g.n_v2_tested_by_tradeseq.sum())
        p, lo, hi = wilson(k, n)
        R = pd.concat([R, pd.DataFrame([{
            "dataset": "kidney", "pair": "pooled (7 boundaries)", "tag": "kidney__pooled", "kind": kind,
            "tradeseq_call": g.tradeseq_call.iloc[0], "v2_list": lst, "primary": bool(g.primary.iloc[0]),
            "n_v2": int(g.n_v2.sum()), "n_v2_tested_by_tradeseq": n, "n_v2_not_tested_by_tradeseq": int(g.n_v2_not_tested_by_tradeseq.sum()),
            "n_v2_called_by_tradeseq": k, "frac_v2_called": p, "frac_v2_called_lo": lo, "frac_v2_called_hi": hi,
            "n_v2_extremum_in_interior": int(g.n_v2_extremum_in_interior.sum()), "n_v2_assoc_q05": int(g.n_v2_assoc_q05.sum()),
            "n_v2_interior_effect_ok": int(g.n_v2_interior_effect_ok.sum()), "n_v2_extremum_q05": int(g.n_v2_extremum_q05.sum()),
            "n_tradeseq_calls": int(g.n_tradeseq_calls.sum()), "n_tradeseq_calls_in_v2_universe": int(g.n_tradeseq_calls_in_v2_universe.sum()),
            "n_tradeseq_calls_in_v2": int(g.n_tradeseq_calls_in_v2.sum()),
            "status": "pooled", "note": "gene-boundary pairs summed; genes recur across PT pairs (not independent)",
        }])], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "overlap_kidney_strict.csv", index=False)

    pd.set_option("display.width", 250)
    print(R[["pair", "kind", "v2_list", "n_v2", "n_v2_tested_by_tradeseq", "n_v2_called_by_tradeseq", "frac_v2_called",
             "frac_v2_called_lo", "frac_v2_called_hi", "n_v2_extremum_in_interior", "n_v2_interior_effect_ok", "n_v2_extremum_q05", "n_v2_assoc_q05", "n_tradeseq_calls",
             "n_tradeseq_calls_in_v2"]].to_string())

    code = Path(__file__).resolve()
    import yaml

    cfg = {
        "step": "comparators: kidney overlap on the final strict-design gene lists",
        "replaces_for_kidney": "comparators/gene_overlap/overlap.csv kidney primary rows (exploratory frozen-embedding discovery lists)",
        "tradeseq": "stored comparator outputs, not refitted (Slingshot A->B on PCA(10) of A∪B cells of the full atlas, random 1,000-cell subsample, seed 42)",
        "tradeseq_calls": {"bell": "interior_peak (peak in grid 6:95, peak_q < 0.05, log2FC >= 0.5 vs both ends)",
                           "valley": "interior_trough (symmetric)"},
        "v2_lists": {
            "primary": "held-out confirmed (strict): frozen strict discovery genes with confirmed_allK == True in the confirmation animals",
            "secondary": "frozen discovery (strict): all bell/valley calls of the strict discovery gene test",
        },
        "v2_universe_for_reverse_fraction": "genes tested in the strict discovery gene test (disc_genetest_<pair>.csv.gz)",
        "ci": "Wilson 95%",
        "information_flow": [
            {"step": "strict frozen lists", "reads": "discovery unit (discovery animals; discovery-only representation)"},
            {"step": "held-out confirmation", "reads": "confirmation unit (confirmation animals)"},
            {"step": "tradeSeq comparator", "reads": "full (all animals; subsample of A∪B cells); descriptive only, selects nothing"},
            {"step": "this overlap", "reads": "stored gene tables only"},
        ],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    }
    yaml.safe_dump(cfg, open(OUT / "config.yaml", "w"), sort_keys=False, allow_unicode=True)
    man = {"inputs": {rel(p): sha(p) for p in inputs}, "code": {rel(code): sha(code)},
           "outputs": {rel(OUT / "overlap_kidney_strict.csv"): sha(OUT / "overlap_kidney_strict.csv")}}
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
