#!/usr/bin/env python
"""Held-out gene comparison, gene-test part: program test on the split designs of the held-out analyses, with cells selected by
BMI-scVI (that analysis's gateway set on the unit) and by scVI (this analysis), through one identical call:
    de.gene_test(counts_all_genes, genes, groups, covars, DEConfig(), offset="tmm_groups")
(offset from config/offset_choice.yaml). Groups and covariates follow the design of each held-out analysis
(Supplementary Note 3; Extended Data Fig. 10 l).

Counts tested: WOT serum and pancreas E15.5, the test fold of the count split (cells selected on the training fold);
gastrulation, the discovery unit itself at full depth, as in heldout/gastrulation/discovery.py: these are the
discovery genes, which gastr_confirm.py tests in the replication unit.

  python gate2_test.py wot_serum_train   [--seeds 42 0 1 2]
  python gate2_test.py pancreas_train    [--seeds 42 0 1 2]
  python gate2_test.py gastrulation_disc [--seeds 42 0 1 2]

Outputs in gate2/test/<unit>/: <rep>__<pairtag>__called.csv.gz with rep in {BMI, scVI_seed<s>}, run_meta.json, and for
gastrulation <rep>__<pairtag>__genestats.csv.gz (input of the matched null of gastr_confirm.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import scvilib as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("unit", choices=["wot_serum_train", "pancreas_train", "gastrulation_disc"])
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2])
ap.add_argument("--reps", nargs="*", default=None, help="subset of reps to run (BMI, scVI_seed42, ...)")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--pairs", nargs="*", default=None, help="subset of pairs (A|B), in the order given")
args = ap.parse_args()
E.set_threads(args.threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import data, de  # noqa: E402

WOTH = P.out("heldout/wot")
PAN = P.out("nulls/atlases") / "pancreas/pancreas"
GAS = P.out("heldout/gastrulation")
SEL = E.STEP / "gate2" / "select"
OUT = E.STEP / "gate2" / "test" / args.unit
OUT.mkdir(parents=True, exist_ok=True)
OFFSET_YAML = P.CONFIG / "offset_choice.yaml"
OFFSET = yaml.safe_load(OFFSET_YAML.read_text())["offset"]
assert OFFSET == "tmm_groups", OFFSET
CFG = de.DEConfig()
GAS_KEYS = {("Anterior Primitive Streak", "Def. endoderm"): "APS_DE", ("Paraxial mesoderm", "Somitic mesoderm"): "PAR_SOM",
            ("Forebrain-Midbrain-Hindbrain", "Neural crest"): "FMH_NC", ("Haematoendothelial progenitors", "Mixed mesoderm"): "HAE_MIX"}


def ptag(pair):
    return pair.replace("|", "__").replace(" ", "_")


def gas_make_groups(n, gateway, contact, labels, a, b, max_flank=5000, seed=42):
    """gastlib.make_groups of the gastrulation held-out analysis (verbatim logic): flanks = A/B cells outside the contact set C."""
    lab = np.asarray(labels).astype(str)
    g = np.full(n, "", dtype=object)
    in_c = np.zeros(n, dtype=bool)
    in_c[np.asarray(contact, dtype=np.int64)] = True
    in_c[np.asarray(gateway, dtype=np.int64)] = True
    rng = np.random.default_rng(seed)
    for lv, name in ((a, "A_flank"), (b, "B_flank")):
        idx = np.flatnonzero((lab == lv) & ~in_c)
        if idx.size > max_flank:
            idx = np.sort(rng.choice(idx, size=max_flank, replace=False))
        g[idx] = name
    g[np.asarray(gateway, dtype=np.int64)] = "gateway"
    return g.astype(str)


def load_unit(unit):
    """Returns dict with labels, pairs, counts loader (rows -> CSR all genes), genes, covariate builder, group builder,
    BMI selection (gateway, contact) per pair, and a design note. WOT and pancreas define the flanks as A/B cells
    outside the gateway set (de.make_groups); gastrulation as A/B cells outside the contact set (gas_make_groups)."""
    if unit == "wot_serum_train":
        sys.path.insert(0, str(P.ANALYSIS / "heldout/wot"))
        import wotlib as W

        tab = W.cells("serum")
        lab = tab["wot_fine"].to_numpy().astype(str)
        # S/G2M scores from the training fold, library size of the test fold: as in heldout/wot/v2core.py
        cc = pd.read_parquet(WOTH / "out/train_serum/cellcycle_train.parquet")
        S, G2M = cc["S"].to_numpy(), cc["G2M"].to_numpy()
        Ltest = pd.read_parquet(WOTH / "out/train_serum/fold_libsizes.parquet")["L_test"].to_numpy()
        batch = tab["library"].to_numpy().astype(str)
        store = W.fold_store("serum", "test")

        def counts(rows):
            return store.rows(rows)

        def covars(rows, X):
            return pd.DataFrame({"log_L": np.log(np.maximum(Ltest[rows].astype(np.float64), 1.0)), "S": S[rows], "G2M": G2M[rows], "batch": batch[rows]})

        def groups(gw, ct, a, b):
            return de.make_groups(len(lab), gw, lab, a, b, max_flank=5000, seed=42)

        def bmi(pair):
            return np.load(WOTH / "out/v2_serum_gateway_cells.npy"), np.load(WOTH / "out/v2_serum_contact_cells.npy")
        return dict(labels=lab, pairs=["MET|IPS"], counts=counts, genes=W.genes(), covars=covars, groups=groups, bmi=bmi,
                    design="NB count split within serum; selection on training fold, test fold counts; covariates S/G2M (training fold), batch = library")
    if unit == "pancreas_train":
        emb = str(E.embedding("pancreas"))
        lab = data.read_obs_column(emb, "clusters").astype(str)
        var = data.read_var_names(emb).astype(str)
        Xte = sparse.load_npz(PAN / "fold_test.npz").tocsr()
        cov = pd.read_csv(PAN / "covariates_test.csv.gz").drop(columns=["lib_train"])

        def counts(rows):
            return Xte[rows]

        def covars(rows, X):
            return cov.iloc[rows].reset_index(drop=True)

        def groups(gw, ct, a, b):
            return de.make_groups(len(lab), gw, lab, a, b, max_flank=5000, seed=42)

        def bmi(pair):
            a, b = pair.split("|")
            return np.load(PAN / f"gateway_{a}__{b}.npy".replace(" ", "_")), None
        return dict(labels=lab, pairs=["Pre-endocrine|Alpha", "Pre-endocrine|Beta"], counts=counts, genes=var, covars=covars, groups=groups, bmi=bmi,
                    design="NB count split within E15.5; selection on training fold, test fold counts; covariates S/G2M (training fold), no batch")
    # gastrulation discovery
    sys.path.insert(0, str(P.ANALYSIS / "heldout/gastrulation"))
    import gastlib as G

    rows_d = np.load(GAS / "models/Z_D/rows.npy")
    cov = G.load_covariates("discovery")
    assert np.array_equal(cov["row"].to_numpy(), rows_d)
    lab = cov["label"].to_numpy().astype(str)
    cf = G.covars_frame(cov)
    Xd = G.read_counts(rows_d)

    def counts(rows):
        return Xd[rows]

    def covars(rows, X):
        return cf.iloc[rows].reset_index(drop=True)

    def groups(gw, ct, a, b):
        return gas_make_groups(len(lab), gw, ct, lab, a, b)

    def bmi(pair):
        a, b = pair.split("|")
        # any run_* folder holds the same discovery sets (selection does not depend on the offset)
        cands = sorted((GAS / "out").glob(f"run_*/discovery/sets_{GAS_KEYS[(a, b)]}.npz"))
        z = np.load(cands[-1])
        return z["gateway_local"], z["contact_local"]
    return dict(labels=lab, pairs=[f"{a}|{b}" for a, b in GAS_KEYS], counts=counts, genes=G.var_names(), covars=covars, groups=groups, bmi=bmi,
                design="embryo-pool split; discovery unit (full depth); covariates S/G2M (discovery), batch = sample; flanks outside C", Xd=Xd)


def gene_stats(X, cols):
    """discovery.gene_stats of the gastrulation held-out analysis on the fitted cells: depth-normalized mean and
    detection rate per gene (cols), the matching variables of the expression-matched null of the replication step."""
    Xs = X[:, cols]
    L = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    Xn = sparse.diags(np.median(L) / L) @ Xs
    return pd.DataFrame({"mean": np.asarray(Xn.mean(axis=0)).ravel(), "detect": np.asarray((Xs > 0).mean(axis=0)).ravel()})


def main():
    """Program test for every representation (BMI, scVI seeds) and pair of the unit; skips finished tables."""
    U = load_unit(args.unit)
    genes = np.asarray(U["genes"]).astype(str)
    reps = ["BMI"] + [f"scVI_seed{s}" for s in args.seeds]
    if args.reps:
        reps = [r for r in reps if r in args.reps]
    metaf = OUT / "run_meta.json"
    meta = json.loads(metaf.read_text()) if metaf.exists() else {}
    meta.update({"offset": OFFSET, "offset_yaml_sha256": E.sha256(OFFSET_YAML), "call": 'de.gene_test(counts_all_genes, genes, groups, covars, DEConfig(), offset="tmm_groups")',
                 "design": U["design"]})
    for rep in reps:
        if rep == "BMI":
            sel = {p: U["bmi"](p) for p in U["pairs"]}
        else:
            z = SEL / f"{args.unit}__{rep}.npz"
            if not z.exists():
                E.log(f"{rep}: no selection file, skipped")
                continue
            zz = np.load(z)
            sel = {p: (zz[f"{p}::gateway"], zz[f"{p}::contact"]) for p in U["pairs"]}
        for pair in (args.pairs or U["pairs"]):
            f = OUT / f"{rep}__{ptag(pair)}__called.csv.gz"
            if f.exists():
                continue
            gw, ct = sel[pair]
            gw = np.asarray(gw, dtype=np.int64)
            if gw.size == 0:
                meta[f"{rep}__{pair}"] = {"n_gateway": 0, "note": "Gate 1 failed on the selection unit -> no test"}
                E.log(f"{rep} {pair}: no gateway cells -> no test")
                continue
            a, b = pair.split("|")
            grp = U["groups"](gw, ct if ct is not None else gw, a, b)
            rows = np.flatnonzero(grp != "")
            X = U["counts"](rows).tocsr()
            cov = U["covars"](rows, X)
            t0 = time.time()
            called = de.gene_test(X, genes, grp[rows], cov, CFG, offset=OFFSET)
            called.to_csv(f, index=False)
            g = grp[rows]
            meta[f"{rep}__{pair}"] = {"n_gateway": int((g == "gateway").sum()), "n_A_flank": int((g == "A_flank").sum()),
                                     "n_B_flank": int((g == "B_flank").sum()), "K_tested": int(len(called)), "n_bell": int(called.bell.sum()),
                                     "n_valley": int(called.valley.sum()), "covariates_used": str(called.attrs.get("covariates_used")),
                                     "seconds": round(time.time() - t0, 1)}
            if args.unit == "gastrulation_disc":
                pos = pd.Series(np.arange(len(genes)), index=genes)
                st = gene_stats(X, pos.loc[called["gene"].to_numpy()].to_numpy())
                st.insert(0, "gene", called["gene"].to_numpy())
                # column "frozen" marks the discovery genes (bell or valley calls), excluded from the null pool
                st["frozen"] = (called.bell | called.valley).to_numpy()
                st.to_csv(OUT / f"{rep}__{ptag(pair)}__genestats.csv.gz", index=False)
            E.log(f"{rep} {pair}: {meta[f'{rep}__{pair}']}")
            metaf.write_text(json.dumps(meta, indent=2, default=str))
    metaf.write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
