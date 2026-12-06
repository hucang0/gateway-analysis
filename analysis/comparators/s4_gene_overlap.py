"""Overlap between tradeSeq interior peaks/troughs and the bell/valley gene lists of the program test
(Extended Data Fig. 14). In column names, "v2" denotes these lists.

It reads whichever gene tables exist and reports what is missing; the result therefore depends on which
analyses have been run. Usage: python s4_gene_overlap.py (GENE_OVERLAP_SRC = comma-separated folders
replaces the default search roots).

Sources searched (outputs of other analyses, read-only):
  * held-out lists: heldout/{atlases,gastrulation,wot}/**
  * gene tables:    nulls/{atlases,gastrulation,wot}/**
A table is used if it has a gene column (gene/genes/symbol/gene_name) and a bell call column.
Dataset and pair come from columns (dataset, pair or a/b) or, failing that, from the file path
(boundary tag, "A|B", "A_B" or "A__B" with the exact label names). Held-out replication is
taken from a boolean column named like confirmed/replicated/heldout_* when present (rows with a
bell call that replicates); otherwise the table's own bell column is used and the list is
labelled with its source type. Unparsed files are listed in gene_overlap/inventory.csv.

Per boundary x list: |V| (bell genes), |V ∩ tested by tradeSeq|, fraction of those called
interior peaks by tradeSeq (Wilson 95% CI), and the reverse: fraction of tradeSeq interior peaks
that are in V (among peaks tested by the program test when its tested universe is known). Valley vs
interior trough the same way. Writes gene_overlap/overlap.csv and gene_overlap/inventory.csv.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
from common import STEP, log, passing_boundaries, safe  # noqa: E402

import os  # noqa: E402

SRC = ([Path(x) for x in os.environ["GENE_OVERLAP_SRC"].split(",")] if os.environ.get("GENE_OVERLAP_SRC")
       else [P.out("heldout") / d for d in ("atlases", "gastrulation", "wot")] + [P.out("nulls") / d for d in ("atlases", "gastrulation", "wot")])
GENE_COLS = ["gene", "genes", "symbol", "gene_name", "gene_symbol"]
BELL_COLS = ["bell", "is_bell", "bell_call", "call_bell"]
VALLEY_COLS = ["valley", "is_valley", "valley_call", "call_valley"]
CONF_PAT = re.compile(r"(confirm|replicat|heldout|held_out|holdout)", re.I)
TESTED_PAT = re.compile(r"(tested|frozen|in_test|k_tested)", re.I)


def rel(p):
    try:
        return str(p.relative_to(P.WORK))
    except ValueError:
        return str(p)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def read_table(p: Path):
    """Read a CSV/TSV/parquet table; None if the format is unknown or the file cannot be read."""
    try:
        if p.suffix == ".parquet":
            return pd.read_parquet(p)
        if p.suffix in (".tsv", ".txt"):
            return pd.read_csv(p, sep="\t")
        if p.name.endswith(".csv") or p.name.endswith(".csv.gz"):
            return pd.read_csv(p)
    except Exception:
        return None
    return None


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    if s.dtype.kind in "if":
        return s.fillna(0) != 0
    return s.astype(str).str.lower().isin(["true", "1", "yes", "bell", "valley", "y"])


def match_boundary(path: Path, df: pd.DataFrame | None, B: pd.DataFrame):
    """Return list of (tag, sub-dataframe) for boundaries this table covers."""
    out = []
    ALIAS = {"APS_DE": "Anterior Primitive Streak|Def. endoderm", "PAR_SOM": "Paraxial mesoderm|Somitic mesoderm",
             "FMH_NC": "Forebrain-Midbrain-Hindbrain|Neural crest", "HAE_MIX": "Haematoendothelial progenitors|Mixed mesoderm"}
    if df is not None and "pair" not in df.columns and "boundary" in df.columns and "gastrulation" in str(path):
        df = df.assign(pair=df["boundary"].map(ALIAS).fillna(df["boundary"]), dataset="gastrulation")
    if df is not None and "pair" in df.columns:
        for (ds_val, pair), sub in df.groupby([df["dataset"] if "dataset" in df.columns else pd.Series([None] * len(df), index=df.index), "pair"], dropna=False):
            cand = B[B.pair.astype(str) == str(pair)]
            if ds_val is not None and not (isinstance(ds_val, float) and np.isnan(ds_val)):
                cand = cand[cand.dataset.astype(str) == str(ds_val)]
            elif len(cand) > 1:
                cand = cand[[d in str(path) for d in cand.dataset]]
            if len(cand) == 1:
                out.append((cand.iloc[0]["tag"], sub))
        return out
    s = str(path)
    fname = path.name
    ALIAS = {"APS_DE": "Anterior Primitive Streak|Def. endoderm", "PAR_SOM": "Paraxial mesoderm|Somitic mesoderm",
             "FMH_NC": "Forebrain-Midbrain-Hindbrain|Neural crest", "HAE_MIX": "Haematoendothelial progenitors|Mixed mesoderm"}
    if "gastrulation" in s:
        for k, pair in ALIAS.items():
            if k in fname:
                hit = B[(B.dataset == "gastrulation") & (B.pair == pair)]
                if len(hit):
                    return [(hit.iloc[0]["tag"], df)]
    if "/wot/" in s:
        for cond in ("serum", "2i"):
            if f"_{cond}_" in f"_{fname}" or f"_{cond}." in fname or f"{cond}_" in fname:
                hit = B[B.dataset == f"wot_{cond}"]
                return [(hit.iloc[0]["tag"], df)] if len(hit) else []
        return []
    for _, r in B.iterrows():
        keys = [r["tag"], f"{r['a']}|{r['b']}", f"{safe(r['a'])}__{safe(r['b'])}", f"{safe(r['a'])}_{safe(r['b'])}",
                f"{r['a']}_{r['b']}".replace(" ", "_")]
        if any(k in s for k in keys) and (r["dataset"] in s or r["dataset"].split("_")[0] in s or "wot" in r["dataset"] and r["dataset"].split("_")[1] in s):
            out.append((r["tag"], df))
    # same pair matched in several datasets (e.g. pancreas vs pancreas_e14): keep the exact dataset-name match
    if len(out) > 1 and "e15_to_e14" in s:
        return out  # E15.5 discovery genes tested in E14.5: compare with both tradeSeq runs of the pair
    if len(out) > 1:
        tb = B.set_index("tag")
        comps = s.split("/")
        inpath = [(t, d) for t, d in out if tb.loc[t, "dataset"] in comps]
        if inpath:
            best = max(len(tb.loc[t, "dataset"]) for t, _ in inpath)
            inpath = [(t, d) for t, d in inpath if len(tb.loc[t, "dataset"]) == best]
        exact = inpath
        pairs = {(tb.loc[t, "a"], tb.loc[t, "b"]) for t, _ in out}
        if exact and len(pairs) == 1:
            out = exact[:1]
        elif len(pairs) == 1:
            out = sorted(out, key=lambda x: len(tb.loc[x[0], "dataset"]))[:1]
    return out


def list_type(p, has_conf, src_type):
    t = _list_type(p, has_conf, src_type)
    return t + (" [score test]" if "score" in p.name else "")


def _list_type(p, has_conf, src_type):
    n = p.name
    if "/confirmation/" in str(p) and not has_conf:
        return "confirmation-unit gene test"
    if "/discovery/" in str(p):
        return "discovery gene test"
    if "testfold" in n:
        return "count-split test-fold calls"
    if n.startswith("e14_genetest"):
        return "E14.5 gene test (frozen E15.5 genes)"
    if n.startswith("e15_genetest"):
        return "discovery gene test"
    if has_conf:
        return "held-out confirmed (" + ("E15.5 -> E14.5" if "e15_to_e14" in str(p) else "confirmation unit") + ")"
    if "frozen" in n:
        return "frozen discovery list"
    if "disc" in n:
        return "discovery gene test"
    if "/wot/" in str(p) and "genes" in n:
        return "count-split test-fold calls"
    return "held-out table" if src_type == "heldout" else "boundary gene table"


def discover(B):
    """Scan the source folders for usable gene tables and assign them to passing boundaries.
    Returns (list of gene-list records, inventory rows of every file seen)."""
    inv, lists = [], []
    for root in SRC:
        if not root.exists():
            inv.append({"path": str(root), "status": "folder missing"})
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or not re.search(r"\.(csv|csv\.gz|tsv|parquet)$", p.name):
                continue
            if re.search(r"(gate2_logL|superseded|/scratch/|/null_sets/|/logs/)", str(p)) or re.search(r"(^b0h|_pair_|foldcorr|neighbor_overlap)", p.name):
                inv.append({"path": rel(p), "status": "skipped (superseded/scratch/null sets/B0h historical pipeline/non-adjacent pairs)"})
                continue
            df = read_table(p)
            if df is None or df.empty:
                continue
            cols = {c.lower(): c for c in df.columns}
            gcol = next((cols[c] for c in GENE_COLS if c in cols), None)
            bcol = next((cols[c] for c in BELL_COLS if c in cols), None)
            vcol = next((cols[c] for c in VALLEY_COLS if c in cols), None)
            dcol = cols.get("direction") or cols.get("call") or cols.get("type")
            if gcol is None or (bcol is None and dcol is None):
                inv.append({"path": rel(p), "status": "no gene/call columns", "columns": ";".join(map(str, df.columns[:20]))})
                continue
            ccol = next((c for c in df.columns if CONF_PAT.search(str(c)) and df[c].dropna().astype(str).str.lower().isin(["true", "false", "1", "0", "1.0", "0.0"]).all()), None)
            tcol = next((c for c in df.columns if TESTED_PAT.search(str(c)) and c != ccol), None)
            matches = match_boundary(p, df, B)
            if not matches:
                inv.append({"path": rel(p), "status": "boundary not identified", "columns": ";".join(map(str, df.columns[:20]))})
                continue
            src_type = "heldout" if P.out("heldout") in p.parents else "gene_table"
            for tag, sub in matches:
                if bcol is not None:
                    bell = as_bool(sub[bcol])
                    valley = as_bool(sub[vcol]) if vcol is not None else pd.Series(False, index=sub.index)
                else:
                    d = sub[dcol].astype(str).str.lower()
                    bell, valley = d.eq("bell"), d.eq("valley")
                conf = as_bool(sub[ccol]) if ccol is not None else None
                genes = sub[gcol].astype(str)
                if tcol is not None:
                    tested = set(genes[as_bool(sub[tcol])])
                elif ccol is None and bool((bell | valley).all()):
                    tested = None  # table lists calls only: v2 tested universe unknown
                else:
                    tested = set(genes)
                lists.append({"tag": tag, "source": src_type, "path": rel(p), "confirmation_column": ccol or "",
                              "list_type": list_type(p, conf is not None, src_type),
                              "bell": set(genes[bell & (conf if conf is not None else True)]),
                              "valley": set(genes[valley & (conf if conf is not None else True)]),
                              "v2_tested": tested})
                inv.append({"path": rel(p), "status": f"used for {tag}", "columns": ";".join(map(str, df.columns[:20]))})
    return lists, pd.DataFrame(inv)


def main():
    B = passing_boundaries()
    lists, inv = discover(B)
    (STEP / "gene_overlap").mkdir(exist_ok=True)
    rows = []
    for L in lists:
        tdir = STEP / "tradeseq" / L["tag"]
        f = tdir / "tradeseq_genes.csv"
        if not f.exists():
            rows.append({"tag": L["tag"], "source": L["source"], "path": L["path"], "status": "tradeSeq result missing"})
            continue
        T = pd.read_csv(f)
        tested = set(T.gene.astype(str))
        for kind, tcol in (("bell", "interior_peak"), ("valley", "interior_trough")):
            V = L[kind]
            Tcalls = set(T.gene[T[tcol].astype(bool)].astype(str))
            Vt = V & tested
            k = len(Vt & Tcalls)
            p, lo, hi = wilson(k, len(Vt))
            Tc_in_v2 = Tcalls & L["v2_tested"] if L["v2_tested"] is not None else Tcalls
            k_rev = len(Tc_in_v2 & V)
            p2, lo2, hi2 = wilson(k_rev, len(Tc_in_v2))
            rows.append({"tag": L["tag"], "source": L["source"], "list_type": L["list_type"], "path": L["path"], "kind": kind,
                         "n_v2": len(V), "n_v2_tested_by_tradeseq": len(Vt), "n_v2_not_tested_by_tradeseq": len(V - tested),
                         f"n_v2_called_by_tradeseq": k, "frac_v2_called": p, "frac_v2_called_lo": lo, "frac_v2_called_hi": hi,
                         "n_tradeseq_calls": len(Tcalls), "n_tradeseq_calls_in_v2_universe": len(Tc_in_v2), "v2_universe_known": L["v2_tested"] is not None, "n_tradeseq_calls_in_v2": k_rev,
                         "frac_tradeseq_in_v2": p2, "frac_tradeseq_in_v2_lo": lo2, "frac_tradeseq_in_v2_hi": hi2,
                         "genes_shared": ";".join(sorted(Vt & Tcalls)[:50]), "status": "ok"})
    R = pd.DataFrame(rows)
    if len(R) and "list_type" in R:
        # primary list per boundary: held-out replicated > count-split test fold > replication-unit test > discovery list
        # (glmGamPoi path before the score-test path); the others stay in overlap.csv as alternatives
        def prio(t):
            t = str(t)
            base = (0 if t.startswith("held-out confirmed") else 1 if t.startswith("count-split test-fold") else
                    2 if t.startswith("confirmation-unit") else 3 if t.startswith("E14.5 gene test") else
                    4 if t.startswith("frozen discovery") else 5)
            return base * 2 + (1 if "score test" in t else 0)
        R["priority"] = R.list_type.map(prio)
        R["primary"] = False
        ok = R.status.eq("ok")
        for (tag, kind), sub in R[ok].groupby(["tag", "kind"]):
            R.loc[sub.sort_values(["priority", "path"]).index[0], "primary"] = True
    R.to_csv(STEP / "gene_overlap" / "overlap.csv", index=False)
    inv.to_csv(STEP / "gene_overlap" / "inventory.csv", index=False)
    have = set(R.tag) if len(R) else set()
    missing = [t for t in B.tag if t not in have]
    pd.DataFrame({"tag": missing}).to_csv(STEP / "gene_overlap" / "missing_lists.csv", index=False)
    log(f"lists parsed: {len(lists)}; boundaries with overlap rows: {len(have)}; missing: {len(missing)}")
    if len(R):
        print(R.drop(columns=["genes_shared"]).to_string())


if __name__ == "__main__":
    main()
