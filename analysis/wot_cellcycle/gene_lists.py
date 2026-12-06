#!/usr/bin/env python3
"""Cell-cycle gene lists for WOT: Tirosh mouse orthologs (S and G2/M scores) and the GO:0007049 closure.

Reference files (in ``<data_dir>/raw/cellcycle_refs/``):
  tirosh_human_seurat_cc.genes.csv  Seurat 5.3.0 `cc.genes` (Tirosh et al. 2016; 43 S + 54 G2M)
  HOM_MouseHumanSequence.rpt        MGI human-mouse homology report (downloaded 11 Nov 2026)
  MRK_List2.rpt                     MGI marker list with synonyms (downloaded 11 Nov 2026)
  go-basic.obo                      GO release 2026-08-05
  MOUSE-mod.gaf.gz                  GO release 2026-08-05, MGI mouse annotations
GO closure: GO:0007049 plus all descendants over is_a and part_of (true-path rule);
annotations with a NOT qualifier are excluded; all evidence codes are kept.

Writes <work>/wot_cellcycle/out/genelist_tirosh_mouse.csv, genelist_wot_annotation.csv.gz and
genelist_summary.json (S and G2/M gene lists read by the WOT analyses). Usage: python gene_lists.py
"""
from __future__ import annotations
import gzip, json, sys
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

REFS = P.DATA / "raw" / "cellcycle_refs"
OUT = P.out("wot_cellcycle") / "out"
EMB = {
    "serum": P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/outputs/wot_serum/trained/embeddings.h5ad"),
    "2i": P.original("original/binary_mi_2026_gone/github/wot_gateway_demo copy/outputs/wot_2i/trained/embeddings.h5ad"),
}
GO_ROOT = "GO:0007049"
# Seurat `cc.genes` uses 2015 human symbols; the MGI homology report uses current HGNC symbols.
# Current symbols as in Seurat `cc.genes.updated.2019`.
HUMAN_ALIAS = {"MLF1IP": "CENPU", "FAM64A": "PIMREG", "HN1": "JPT1"}


def wot_genes() -> list[str]:
    names = {}
    for cond, p in EMB.items():
        with h5py.File(p, "r") as f:
            names[cond] = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var/index"][:]]
    assert names["serum"] == names["2i"], "serum and 2i gene orders differ"
    return names["serum"]


def mgi_synonym_map(wot: list[str]) -> dict[str, str]:
    """Map each WOT symbol to a current official MGI symbol (itself, or via a unique synonym)."""
    mrk = pd.read_csv(REFS / "MRK_List2.rpt", sep="\t", dtype=str).fillna("")
    mrk = mrk[mrk["Status"] == "O"]
    official = set(mrk["Marker Symbol"])
    syn2off = defaultdict(set)
    for sym, syns in zip(mrk["Marker Symbol"], mrk["Marker Synonyms (pipe-separated)"]):
        for s in syns.split("|"):
            if s:
                syn2off[s].add(sym)
    out = {}
    for w in wot:
        if w in official:
            out[w] = w
        elif len(syn2off.get(w, ())) == 1:
            out[w] = next(iter(syn2off[w]))
    return out


def tirosh_mouse(wot: list[str], wot2cur: dict[str, str]) -> pd.DataFrame:
    """Map the human Tirosh S/G2M genes to WOT symbols through the MGI homology report (current human symbols
    via HUMAN_ALIAS); human symbols without a homology row fall back to case conversion. One row per human gene."""
    hum = pd.read_csv(REFS / "tirosh_human_seurat_cc.genes.csv")
    hom = pd.read_csv(REFS / "HOM_MouseHumanSequence.rpt", sep="\t", dtype=str)
    hom_h = hom[hom["NCBI Taxon ID"] == "9606"][["DB Class Key", "Symbol"]]
    hom_m = hom[hom["NCBI Taxon ID"] == "10090"][["DB Class Key", "Symbol"]]
    cur2wot = defaultdict(list)
    for w, c in wot2cur.items():
        cur2wot[c].append(w)
    rows = []
    for g, ph in zip(hum["gene"], hum["phase"]):
        keys = hom_h.loc[hom_h["Symbol"] == HUMAN_ALIAS.get(g, g), "DB Class Key"].tolist()
        mice = sorted(set(hom_m.loc[hom_m["DB Class Key"].isin(keys), "Symbol"]))
        wots = sorted({w for m in mice for w in cur2wot.get(m, [])})
        route = "MGI homology" if mice else "none"
        if not mice:  # human symbol not in the homology report under this name
            cap = g[0] + g[1:].lower()
            if cap in wot2cur:
                wots, route = [cap], "case conversion (no MGI homology row)"
        rows.append({"human": g, "human_current": HUMAN_ALIAS.get(g, g), "phase": ph, "mouse_mgi_current": ";".join(mice),
                     "wot_symbol": ";".join(wots), "route": route,
                     "renamed_in_wot": any(w not in mice for w in wots)})
    return pd.DataFrame(rows)


def go_closure() -> tuple[set[str], set[str]]:
    """Descendants of GO:0007049 over is_a and part_of, and (sensitivity) also over the regulates relations;
    obsolete terms removed. Returns (terms, terms with regulates, term id -> name)."""
    parents = defaultdict(set)   # child -> parents via is_a / part_of
    parents_reg = defaultdict(set)
    names, obsolete, cur = {}, set(), None
    with open(REFS / "go-basic.obo") as fh:
        in_term = False
        for line in fh:
            line = line.rstrip("\n")
            if line == "[Term]":
                in_term, cur = True, None; continue
            if line.startswith("[") and line != "[Term]":
                in_term = False; continue
            if not in_term:
                continue
            if line.startswith("id: "):
                cur = line[4:]
            elif line.startswith("name: "):
                names[cur] = line[6:]
            elif line.startswith("is_obsolete: true"):
                obsolete.add(cur)
            elif line.startswith("is_a: "):
                parents[cur].add(line[6:16])
            elif line.startswith("relationship: part_of "):
                parents[cur].add(line.split()[2])
            elif line.startswith("relationship: ") and "regulates" in line.split()[1]:
                parents_reg[cur].add(line.split()[2])
    children = defaultdict(set)
    for c, ps in parents.items():
        for p in ps:
            children[p].add(c)
    desc, stack = {GO_ROOT}, [GO_ROOT]
    while stack:
        t = stack.pop()
        for c in children.get(t, ()):
            if c not in desc:
                desc.add(c); stack.append(c)
    # sensitivity closure that also follows (positively_/negatively_)regulates
    children2 = defaultdict(set)
    for d in (parents, parents_reg):
        for c, ps in d.items():
            for p in ps:
                children2[p].add(c)
    desc2, stack = {GO_ROOT}, [GO_ROOT]
    while stack:
        t = stack.pop()
        for c in children2.get(t, ()):
            if c not in desc2:
                desc2.add(c); stack.append(c)
    return desc - obsolete, desc2 - obsolete, names


def go_genes(terms: set[str]) -> set[str]:
    """MGI symbols with a biological-process annotation to any of ``terms`` (NOT-qualified annotations excluded)."""
    genes = set()
    with gzip.open(REFS / "MOUSE-mod.gaf.gz", "rt") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 13 or p[8] != "P" or "NOT" in p[3]:
                continue
            if p[4] in terms:
                genes.add(p[2])
    return genes


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wot = wot_genes()
    wot2cur = mgi_synonym_map(wot)
    tir = tirosh_mouse(wot, wot2cur)
    tir.to_csv(OUT / "genelist_tirosh_mouse.csv", index=False)
    terms, terms_reg, names = go_closure()
    go_cur = go_genes(terms)
    go_cur_reg = go_genes(terms_reg)
    wot_go = sorted(w for w in wot if wot2cur.get(w) in go_cur)
    wot_go_reg = sorted(w for w in wot if wot2cur.get(w) in go_cur_reg)
    tir_s = sorted({w for s in tir.loc[tir.phase == "S", "wot_symbol"] for w in s.split(";") if w})
    tir_g = sorted({w for s in tir.loc[tir.phase == "G2M", "wot_symbol"] for w in s.split(";") if w})
    cc = sorted(set(tir_s) | set(tir_g) | set(wot_go))
    pd.DataFrame({"gene": wot, "mgi_current": [wot2cur.get(w, "") for w in wot],
                  "tirosh_S": [w in tir_s for w in wot], "tirosh_G2M": [w in tir_g for w in wot],
                  "go0007049": [w in set(wot_go) for w in wot],
                  "go0007049_with_regulates": [w in set(wot_go_reg) for w in wot],
                  "cell_cycle_union": [w in set(cc) for w in wot]}).to_csv(OUT / "genelist_wot_annotation.csv.gz", index=False)
    summary = {
        "n_wot_genes": len(wot), "n_wot_mapped_to_current_mgi": len(wot2cur),
        "tirosh_human": int(len(tir)), "tirosh_S_in_wot": len(tir_s), "tirosh_G2M_in_wot": len(tir_g),
        "tirosh_unmapped": tir.loc[tir.wot_symbol == "", "human"].tolist(),
        "tirosh_renamed": tir.loc[tir.renamed_in_wot, ["human", "mouse_mgi_current", "wot_symbol"]].to_dict("records"),
        "go_root": GO_ROOT, "go_root_name": names.get(GO_ROOT), "go_terms_isa_partof": len(terms),
        "go_terms_with_regulates": len(terms_reg), "go_genes_mgi_isa_partof": len(go_cur),
        "go_genes_in_wot_isa_partof": len(wot_go), "go_genes_in_wot_with_regulates": len(wot_go_reg),
        "cell_cycle_union_in_wot": len(cc),
        "S_genes": tir_s, "G2M_genes": tir_g,
    }
    (OUT / "genelist_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("S_genes", "G2M_genes")}, indent=2))


if __name__ == "__main__":
    main()
