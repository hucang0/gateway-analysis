"""Enrichment pipeline (Methods, "Pathway and Gene Ontology enrichment"; result table R6; Fig. 4b):
pinned mouse libraries, tested-gene background, hypergeometric + BH.

Rerunnable. Every run rescans the held-out folders for gene tables of the program test:

    python enrich.py                 # scan + run + comparison with Fig. 5d of the original analysis
    python enrich.py --list-only     # show what would be tested

A "gene table" is any CSV (optionally .gz) with columns gene, bell, valley, as written by
``_lib.core.de.gene_test`` (one row per tested gene). The background of each list is
the set of rows of its own table (genes that passed the group-blind detection filter of that
boundary's program test). Lists are restricted to that background. Tables without these columns are not
used (no substitute background). Null/pseudo-boundary tables are skipped by file name.

No gene list is sent to any web service; the pinned libraries are read from genesets/ inside the output folder
(Enrichr KEGG_2019_Mouse text export; MSigDB 2026.2.Mm mh.all, m2.cp.reactome, m5.go.bp symbols; MGI MRK_List2.rpt).
Outputs in <work>/enrichment/: enrichment_all.csv.gz, enrichment_summary.csv (read by
supplement/tables/build_tables.py), symbol_mapping_*.csv, fig5d_comparison.csv, run_info.json.
Test: one-sided hypergeometric P(X >= k), BH within each list x library; sets with 10-500 background genes;
lists with fewer than 5 genes in the background are not tested.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

GS = P.out("enrichment") / "genesets"
OUT = P.out("enrichment")

LIBRARIES = {
    "KEGG_2019_Mouse": "KEGG_2019_Mouse.gmt.txt",
    "MSigDB_MH_hallmark": "mh.all.v2026.2.Mm.symbols.gmt",
    "MSigDB_M2_Reactome": "m2.cp.reactome.v2026.2.Mm.symbols.gmt",
    "MSigDB_M5_GOBP": "m5.go.bp.v2026.2.Mm.symbols.gmt",
}
MIN_SET, MAX_SET, MIN_LIST, FDR = 10, 500, 5, 0.05
SCAN_DIRS = ["heldout/atlases", "heldout/gastrulation", "heldout/wot", "nulls/atlases", "nulls/gastrulation", "nulls/wot"]
EXTRA_TABLES = [P.out("labels") / "gate2"]  # unperturbed count-split tables of the label analysis (*__none__*.csv)
# SKIP_PAT is matched against the path BELOW the scan root (with a leading "/"), so a scan-root folder name such as
# "nulls" does not skip that whole folder; null-set files/folders (nullT_*, null_sets/, ...) are skipped. "scoretest":
# score-fallback tables named testfold_scoretest_*. "power_fulldepth": the WOT full-depth power table is same-data
# (exploratory) and not part of result table R6.
SKIP_PAT = re.compile(r"(null|pseudo|remote|perm|shuffl|nonadj|non_adj|random|b0h|b0p|historical|superseded|logl|/score_|_score_|score_test|scoretest|power_fulldepth)", re.I)


# ------------------------------------------------------------------ symbols
class MGIMapper:
    """Map symbols to current MGI symbols (exact, case-insensitive, then unique synonym)."""

    def __init__(self, path: Path = GS / "MRK_List2.rpt"):
        df = pd.read_csv(path, sep="\t", dtype=str, quoting=3).fillna("")
        df = df[(df["Marker Type"] == "Gene") & (df["Status"] == "O")]
        self.current = set(df["Marker Symbol"])
        self.upper = {}
        for s in self.current:
            self.upper.setdefault(s.upper(), set()).add(s)
        self.syn = {}
        for sym, syns in zip(df["Marker Symbol"], df["Marker Synonyms (pipe-separated)"]):
            for x in syns.split("|"):
                x = x.strip()
                if x:
                    self.syn.setdefault(x.upper(), set()).add(sym)
        self.stats = {}

    def map(self, s: str) -> tuple[str, str]:
        """Current MGI symbol of ``s`` and how it was found: "current", "case", "synonym" or "unmapped"
        (then ``s`` itself). Ambiguous case or synonym matches are left unmapped."""
        if s in self.current:
            return s, "current"
        u = s.upper()
        c = self.upper.get(u)
        if c and len(c) == 1:
            return next(iter(c)), "case"
        c = self.syn.get(u)
        if c and len(c) == 1:
            return next(iter(c)), "synonym"
        return s, "unmapped"

    def map_many(self, genes) -> tuple[list, dict]:
        out, st = [], {"current": 0, "case": 0, "synonym": 0, "unmapped": 0}
        for g in genes:
            m, how = self.map(str(g))
            out.append(m)
            st[how] += 1
        return out, st


def read_gmt(path: Path, mapper: MGIMapper) -> tuple[dict, dict]:
    """Read a GMT library with member symbols mapped to current MGI symbols (Enrichr weights after a
    comma are dropped). Returns (set name -> set of symbols, mapping counts)."""
    sets, st = {}, {"current": 0, "case": 0, "synonym": 0, "unmapped": 0}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) < 3:
            continue
        genes = [g.split(",")[0].strip() for g in f[2:] if g.strip()]
        mapped, s = mapper.map_many(genes)
        for kk in st:
            st[kk] += s[kk]
        sets[f[0]] = set(mapped)
    return sets, st


# ------------------------------------------------------------------ test
def bh(p):
    """Benjamini-Hochberg q values of a p-value array."""
    p = np.asarray(p, float)
    m = p.size
    if m == 0:
        return p
    o = np.argsort(p)
    r = p[o] * m / np.arange(1, m + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(m)
    q[o] = np.minimum(r, 1)
    return q


def hypergeom_enrich(genes: set, background: set, sets: dict) -> pd.DataFrame:
    """Hypergeometric enrichment of ``genes`` within ``background`` for every set with MIN_SET-MAX_SET
    background genes: N background, K set, n list, k overlap; p = P(X >= k); BH over the tested sets."""
    L = genes & background
    N, n = len(background), len(L)
    rows = []
    for name, S in sets.items():
        Sb = S & background
        K = len(Sb)
        if K < MIN_SET or K > MAX_SET:
            continue
        ov = L & Sb
        k = len(ov)
        p = float(hypergeom.sf(k - 1, N, K, n)) if k > 0 else 1.0
        rows.append({"term": name, "N": N, "K": K, "n": n, "k": k, "expected": n * K / N, "fold": (k / (n * K / N)) if K and n else np.nan, "p": p, "genes": ";".join(sorted(ov))})
    df = pd.DataFrame(rows)
    if len(df):
        df["q"] = bh(df["p"].to_numpy())
        df = df.sort_values(["p", "term"]).reset_index(drop=True)
    return df


# ------------------------------------------------------------------ discovery
def _read_table(p: Path) -> pd.DataFrame | None:
    try:
        head = pd.read_csv(p, nrows=2)
    except Exception:
        return None
    cols = set(head.columns)
    if not {"gene", "bell", "valley"} <= cols:
        return None
    return pd.read_csv(p)


def discover() -> list[dict]:
    """Gene tables (columns gene, bell, valley) under the scan folders and the label-analysis folder,
    excluding null/pseudo-boundary and other non-reported tables (SKIP_PAT)."""
    found = []
    roots = [P.out(d) for d in SCAN_DIRS] + EXTRA_TABLES
    for r in roots:
        if not r.exists():
            continue
        for p in sorted(list(r.rglob("*.csv")) + list(r.rglob("*.csv.gz"))):
            rel = p.relative_to(P.WORK)
            if SKIP_PAT.search("/" + str(p.relative_to(r))):  # below the scan root
                continue
            if r in EXTRA_TABLES and "__none__" not in p.name:
                continue
            t = _read_table(p)
            if t is None:
                continue
            found.append({"path": p, "rel": str(rel), "table": t})
    return found


def design_tag(rel: str) -> str:
    # design label from the file path: count-split test fold, replication unit (only the discovery genes are
    # held out) or discovery unit (the discovery list itself; not held out)
    r = rel.lower()
    if r.startswith("labels/"):
        return "count split, test fold (label analysis, unperturbed)"
    if re.search(r"split|testfold|test_fold", r):
        return "count split, test fold"
    if re.search(r"conf|/e14_|2i_full|full_depth_2i", r):
        return "confirmation unit (only frozen genes are held out)"
    if re.search(r"discover|e15_|/disc", r):
        return "discovery unit (frozen list; not itself held out)"
    return "unclassified"


def to_bool(x):
    return x.astype(str).str.lower().isin(["true", "1", "yes"])


# ------------------------------------------------------------------ Fig. 5d of the original analysis
DISEASE_TERMS = [  # filter of the original analysis (archive: analysis/exp/wot/scripts/render_fig6_wot.py), for the comparison only
    'hepatitis', 'cancer', 'carcinoma', 'leukemia', 'lymphoma', 'melanoma', 'infection', 'influenza', 'herpes', 'HIV', 'diabetes', 'alzheimer',
    'parkinson', 'measles', 'pertussis', 'legionellosis', 'salmonella', 'shigellosis', 'yersinia', 'tuberculosis', 'malaria', 'toxoplasm',
    'leishmaniasis', 'chagas', 'amoebiasis', 'prion', 'vibrio', 'HPV', 'HTLV', 'Epstein', 'kaposi', 'viral myocarditis', 'pathogenic',
    'Staphylococcus', 'bacterial invasion', 'autoimmune', 'rheumatoid', 'lupus', 'asthma', 'graft', 'allograft', 'AGE-RAGE', 'atherosclerosis',
    'alcoholic', 'non-alcoholic', 'amyotrophic', 'Huntington', 'glioma', 'gastric', 'pancreatic', 'colorectal', 'bladder', 'prostate', 'renal',
    'thyroid', 'endometrial', 'cushing', 'coronavirus', 'COVID', 'transendothelial migration', 'disease', 'neurodegeneration']


def historical_fig5d() -> pd.DataFrame:
    """Top-10 non-disease KEGG_2021_Human terms of the bell lists per condition, as in Fig. 5d of the original analysis."""
    rows = []
    for cond in ("serum", "2i"):
        df = pd.read_csv(P.original("data/enrichment/KEGG_2021_Human") / f"enrichment_bell_{cond}.csv").drop_duplicates("Term")
        keep = ~df["Term"].apply(lambda t: any(d.lower() in t.lower() for d in DISEASE_TERMS))
        top = df[keep].sort_values("P-value").head(10)
        for r, (_, x) in enumerate(top.iterrows(), 1):
            rows.append({"condition": cond, "rank_fig5d": r, "term": x["Term"], "overlap": x["Overlap"], "P_raw": x["P-value"], "P_adj_enrichr": x["Adjusted P-value"]})
    return pd.DataFrame(rows)


def norm_term(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--diagnostic-v1", action="store_true", help="diagnostic: also run the historical v1 WOT lists (not reported)")
    a = ap.parse_args()
    found = discover()
    print(f"[enrich] {len(found)} gene tables found")
    for f in found:
        t = f["table"]
        print(f"  {f['rel']}: tested={len(t)} bell={int(to_bool(t['bell']).sum())} valley={int(to_bool(t['valley']).sum())}")
    if a.list_only:
        return
    OUT.mkdir(exist_ok=True)
    mapper = MGIMapper()
    libs, libstats = {}, {}
    for name, fn in LIBRARIES.items():
        libs[name], libstats[name] = read_gmt(GS / fn, mapper)
    summary, all_rows, mapstats = [], [], []
    jobs = []
    for f in found:
        t = f["table"]
        jobs.append((f["rel"], t["gene"].astype(str).tolist(), {"bell": t.loc[to_bool(t["bell"]), "gene"].astype(str).tolist(), "valley": t.loc[to_bool(t["valley"]), "gene"].astype(str).tolist()}))
    if a.diagnostic_v1:
        for cond in ("wot_serum", "wot_2i"):
            d = P.original("results/recomputed") / cond / "MET_IPS"
            bg = pd.read_csv(d / "all_genes_de.csv")["gene"].astype(str).tolist()
            lists = {gt: pd.read_csv(d / f"{gt}_genes.csv")["gene"].astype(str).tolist() for gt in ("bell", "valley")}
            jobs.append((f"DIAGNOSTIC_v1_historical/{cond}/MET_IPS", bg, lists))
    for rel, bg_raw, lists in jobs:
        bg_m, st = mapper.map_many(bg_raw)
        mapstats.append({"source": rel, **{f"bg_{k}": v for k, v in st.items()}, "bg_n": len(bg_raw)})
        bmap = dict(zip(bg_raw, bg_m))
        background = set(bg_m)
        for gt, genes in lists.items():
            gl = {bmap.get(g, mapper.map(g)[0]) for g in genes}
            gl_in = gl & background
            base = {"source": rel, "design": design_tag(rel), "list": gt, "n_list": len(genes), "n_list_in_bg": len(gl_in), "N_background": len(background)}
            if len(gl_in) < MIN_LIST:
                summary.append({**base, "library": "all", "status": f"too small (< {MIN_LIST})"})
                continue
            for lib, sets in libs.items():
                res = hypergeom_enrich(gl_in, background, sets)
                if len(res):
                    res.insert(0, "library", lib)
                    res.insert(0, "list", gt)
                    res.insert(0, "source", rel)
                    all_rows.append(res)
                sig = res[res["q"] < FDR] if len(res) else res
                summary.append({**base, "library": lib, "status": "tested", "n_sets_tested": len(res), "n_sig_q05": len(sig),
                                "top_terms": " | ".join(f"{r.term} (k={r.k}, q={r.q:.2g})" for r in res.head(5).itertuples()) if len(res) else ""})
    R = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    R.to_csv(OUT / "enrichment_all.csv.gz", index=False)
    pd.DataFrame(summary).to_csv(OUT / "enrichment_summary.csv", index=False)
    pd.DataFrame(mapstats).to_csv(OUT / "symbol_mapping_background.csv", index=False)
    pd.DataFrame([{"library": k, "n_sets": len(libs[k]), **v} for k, v in libstats.items()]).to_csv(OUT / "symbol_mapping_libraries.csv", index=False)
    # comparison with Fig. 5d of the original analysis: its top-10 bell terms vs KEGG_2019_Mouse results of every WOT source
    H = historical_fig5d()
    comp = []
    for _, h in H.iterrows():
        row = h.to_dict()
        if len(R):
            sub = R[(R["library"] == "KEGG_2019_Mouse") & (R["list"] == "bell")]
            for src, s in sub.groupby("source"):
                if "wot" not in src.lower():
                    continue
                m = s[s["term"].map(norm_term) == norm_term(h["term"])]
                tag = src
                row[f"{tag}::k"] = int(m["k"].iloc[0]) if len(m) else np.nan
                row[f"{tag}::q"] = float(m["q"].iloc[0]) if len(m) else np.nan
        comp.append(row)
    pd.DataFrame(comp).to_csv(OUT / "fig5d_comparison.csv", index=False)
    json.dump({"libraries": LIBRARIES, "min_set": MIN_SET, "max_set": MAX_SET, "min_list": MIN_LIST, "fdr": FDR, "scan_dirs": SCAN_DIRS,
               "sources": [j[0] for j in jobs]}, open(OUT / "run_info.json", "w"), indent=2)
    print(pd.DataFrame(summary).to_string()[:6000])


if __name__ == "__main__":
    main()
