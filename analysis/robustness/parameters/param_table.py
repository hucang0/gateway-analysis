"""Parameter table of the gateway workflow, generated from the configuration files (source of result table R4,
part B, and of the representation settings in R4 and Table 1; assembled by supplement/tables/build_tables.py).

    python param_table.py

Sources (read, never edited): config/gate1_locked.yaml; config/split_choice.yaml; config/offset_choice.yaml;
defaults of the analysis library ``_lib.core`` by introspection; fixed workflow constants; per-atlas
training_summary.json of the original BMI-scVI models (archive); training-part retrains of the label-sensitivity
analysis (labels/fold/*/train_info.json); config/datasets.json for the per-atlas settings of the original
top-percentile procedure (fate_k, percentile).

Outputs (work_dir/parameters): param_table.csv/.tex (the workflow of the paper), param_table_v1.csv/.tex (settings of
the original procedure per atlas, for contrast). In the output, "Gate 1" is the interface test, "v2" in the
``where_set`` column names the analysis library ``_lib.core`` and "v1" the original procedure.

build_tables.py selects rows of param_table.csv by position (indices 0-29 and 162-167). These positions hold only if
all six archive training_summary.json files exist and labels/fold/ holds exactly one train_info.json (gastrulation),
as in the paper's run.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("parameters")

from _lib.core import coherence, de, doublets, nulls, score, split  # noqa: E402

LOCKED = "locked on development data"
PRE = "specified before analysis"
DEF = "default"
HIST = "historical, carried over"
rows = []


# how_chosen values: LOCKED = fixed on development simulations, PRE = specified before analysis, DEF = software
# default, HIST = setting of the original models carried over
def add(group, name, value, where, how, scope="all", note=""):
    rows.append({"group": group, "parameter": name, "value": value, "scope": scope, "where_set": where, "how_chosen": how, "note": note})


def defaults(fn):
    """Keyword defaults of a library function (introspection, so the table follows the code)."""
    return {k: v.default for k, v in inspect.signature(fn).parameters.items() if v.default is not inspect._empty}


def main():
    """Collect all parameter rows and write the two tables."""
    # ---- Interface test (locked) ----
    g1p = P.CONFIG / "gate1_locked.yaml"
    L = yaml.safe_load(open(g1p))
    g = L["gate1"]
    w = "config/gate1_locked.yaml:gate1"
    add("Gate 1", "k (neighbours, Euclidean, self excluded)", g["k"], w + ".k", PRE, note="same k for every atlas")
    add("Gate 1", "m (contact: min(c_A, c_B) >= m)", g["m"], w + ".m", LOCKED, note="grid m in {3,4,5,6,8}; Gate 1 calibration round 2")
    add("Gate 1", "J_min (balanced coherence)", g["J_min"], w + ".J_min", LOCKED, note="grid {0.5,0.6,0.7,0.8}")
    add("Gate 1", "rho_min", g["rho_min"], w + ".rho_min", LOCKED, note="grid {0.6,0.7,0.8}")
    add("Gate 1", "n_min (component size)", g["n_min"], w + ".n_min", LOCKED, note="grid {5,10,20}")
    add("Gate 1", "pANN doublet filter threshold", "none" if g["pann_max"] is None else g["pann_max"], w + ".pann_max", LOCKED, note="no threshold met the calibration criterion without deleting transition cells")
    add("Gate 1", "component assortativity alpha", g["assort_alpha"], w + ".assort_alpha", LOCKED, note="round 2; one-sided Mann-Whitney along the A-B axis")
    add("Gate 1", "third-state flag fraction", g["third_frac"], w + ".third_frac", PRE, note="20%")
    add("Gate 1", "coherence permutations / quantile", f"{g['n_perm']} / {g['perm_quantile']}", w + ".n_perm, .perm_quantile", PRE)
    add("Gate 1", "coherence permutation seed", 0, "gate1_calibration (seed=0)", PRE)
    d = defaults(score.ppr_rank)
    add("Gate 1", "PPR smoothing alpha / steps (ranking and display only)", f"{d['alpha']} / {d['steps']}", "v2 score.ppr_rank", DEF, note="never selects cells")
    # ---- count split ----
    scp = P.CONFIG / "split_choice.yaml"
    if scp.exists():
        S = yaml.safe_load(open(scp))
        add("Count split", "epsilon (training-fold share)", S["split"]["epsilon_train"], "config/split_choice.yaml:split.epsilon_train", LOCKED, note="development simulations, grid {0.5,0.6,0.7}; " + S.get("chosen_by", ""))
        add("Count split", "tau_UMI (BMI ON threshold, x >= tau_UMI) on split data", S["split"]["tau_umi"], "config/split_choice.yaml:split.tau_umi", LOCKED, note="grid {1,2}; vendored tau_absolute = tau_UMI - 1")
    else:
        add("Count split", "epsilon / tau_UMI", "pending (split_choice.yaml not written)", "config/split_choice.yaml", LOCKED)
    d = defaults(split.estimate_theta)
    add("Count split", "theta_g estimator", f"MoM under mu=L p_g, LOWESS frac {d['frac']} on log mean (min mean {d['min_mean']}), clip [{d['theta_min']}, {d['theta_max']:g}]", "v2 split.estimate_theta", DEF, note="on the full counts (countsplit requirement); validated against R countsplit")
    add("Count split", "split family", "NB (beta-binomial on non-zero entries); binomial thinning not used", "v2 split.nb_countsplit", PRE)
    # ---- Program test ----
    c = de.DEConfig()
    add("Program test", "lfc threshold (log2, both flanks)", c.lfc_thr, "v2 de.DEConfig.lfc_thr", PRE)
    add("Program test", "gene-level FDR (BH within boundary)", c.fdr, "v2 de.DEConfig.fdr", PRE)
    add("Program test", "BH families", c.direction_correction + " (bell and valley separately)", "v2 de.DEConfig.direction_correction", PRE)
    add("Program test", "gene filter (detected in >= max(min_cells, frac*n) fitted cells; group-blind)", f"max({c.min_cells}, {c.min_detect_frac}·n)", "v2 de.DEConfig.min_cells/min_detect_frac", DEF)
    add("Program test", "covariates", ", ".join(c.covariates) + " (+ offset, see next row)", "v2 de.DEConfig.covariates", PRE, note="absent/constant covariates and absent batch levels dropped")
    ofp = P.CONFIG / "offset_choice.yaml"
    if ofp.exists():
        O = yaml.safe_load(open(ofp)) or {}
        val = O.get("offset", O.get("choice", O))
        add("Program test", "offset (composition-robust)", json.dumps(val, default=str) if not isinstance(val, (str, int, float)) else val, "config/offset_choice.yaml",
            LOCKED, note=("log total counts + log TMM factor of the cell's group (gateway, A-flank, B-flank pseudo-bulks); " if val == "tmm_groups" else "")
            + f"chosen on development simulation seeds ({O.get('development_seeds', '')}) by {O.get('rule', 'empirical FDR on development simulations')}; "
            + "; ".join(f"{e['method']}: empirical FDR {e.get('FDR_combined')}" for e in O.get("evidence", [])))
    else:
        add("Program test", "offset (composition-robust)", "pending (offset_choice.yaml not written); replaces log L", "config/offset_choice.yaml", LOCKED)
    add("Program test", "model / test", "glmGamPoi glm_gp (offset per offset_choice.yaml) + test_de explicit contrasts (QL F); one-sided from lfc sign; IUT", "v2 de_glmgampoi.R", PRE)
    d = defaults(de.make_groups)
    add("Program test", "flank cap / subsample seed", f"{d['max_flank']} / {d['seed']}", "v2 de.make_groups", PRE, note="5,000 each, seed 42")
    add("Program test", "boundary statistic", "T = bell + valley calls", "v2 de.boundary_T", PRE)
    add("Program test", "null budget n_null", "max(999, ceil(2m/alpha)) = 999 for m = 23", "v2 de.null_budget", PRE, note="alpha = 0.05; BH across the 23 Gate 1-passing boundaries")
    d = defaults(nulls.hyperplane_pseudo_boundaries)
    add("Program test", "pseudo-boundary split quantile / depth tolerance", f"{d['q_range']} / ±{d['tol']:.0%}", "v2 nulls.hyperplane_pseudo_boundaries", PRE)
    add("Program test", "boundary p fallback", "score statistic with phi, gamma fixed from the real fit (same for observed and nulls)", "v2 de.score_test", PRE, note="glmGamPoi budget infeasible")
    d = defaults(coherence.coherence_test)
    add("Coherence", "matched null gene sets", d["n_null"], "v2 coherence.coherence_test", PRE, note="matched on mean and detection deciles")
    d = defaults(doublets.pann_for_pair)
    add("Doublets", "simulated doublet ratio / k / cap", f"{d['ratio']} / {d['k']} / {d['max_n']}", "v2 doublets.pann_for_pair; gate1_locked.yaml:doublet_filter", DEF, note="diagnostic only (no filter in the locked Gate 1)")
    add("Held-out tests", "replication: FDR over the K frozen genes / matched null percentile", "BH q < 0.1 / 99th percentile", "held-out analyses (heldout/)", PRE)
    # ---- BMI-scVI and BMI graph, per atlas (original models of the archive) ----
    ds = json.load(open(P.CONFIG / "datasets.json"))
    hist_keys = [("n_latent", "latent dimensions"), ("n_hidden", "hidden units"), ("n_layers", "layers"), ("epochs", "max epochs"), ("batch_size", "minibatch size"),
                 ("learning_rate", "learning rate"), ("early_stopping_patience", "early-stopping patience"), ("random_seed", "seed"), ("lambda_bmi", "lambda_BMI"),
                 ("softmax_temp", "softmax temperature"), ("softmax_alpha", "softmax alpha"), ("batch_key", "batch key"), ("n_neighbors", "BMI graph neighbours"),
                 ("gene_det_lo", "BMI gene detection lower"), ("gene_det_hi", "BMI gene detection upper"), ("bmi_null_percentile", "BMI null edge percentile"),
                 ("bmi_null_n_permutations", "BMI null permutations")]
    for dd in ds:
        ts = P.original(dd["embedding"]).parent / "training_summary.json"
        if not ts.exists():
            continue
        T = json.load(open(ts))
        cfg = T["config"]
        where = str(ts.relative_to(P.ORIGINAL_ROOT))
        for k, lab in hist_keys:
            add("BMI-scVI (frozen embedding)", lab, cfg.get(k), f"{where}:config.{k}", HIST, scope=dd["name"])
        add("BMI-scVI (frozen embedding)", "BMI graph tau_UMI (ON if x >= tau_UMI)", int(cfg["bmi_tau_absolute"]) + 1, f"{where}:config.bmi_tau_absolute (+1)", HIST, scope=dd["name"],
            note=("full-depth input; WOT input counts are rint(expm1) of log1p(CP10k), so the threshold is on rounded CP10k units, not UMIs" if dd["name"].startswith("wot") else "full-depth UMI counts"))
        add("BMI-scVI (frozen embedding)", "VAE input genes (HVG)", T.get("n_genes_hvg"), f"{where}:n_genes_hvg", HIST, scope=dd["name"], note="WOT: tutorial feature set; others: seurat_v3")
    # ---- training-part retrains (robustness/labels/train_fold.py) ----
    for ti in sorted((P.out("labels") / "fold").glob("*/train_info.json")):
        I = json.load(open(ti))
        where = str(ti.relative_to(P.WORK))
        dsn = I["dataset"]
        add("BMI-scVI (training-fold retrain)", "split seed", I.get("split_seed"), where, PRE, scope=dsn)
        add("BMI-scVI (training-fold retrain)", "HVGs (seurat_v3 on training fold)", I.get("n_hvg"), where, PRE, scope=dsn, note="historical count")
        add("BMI-scVI (training-fold retrain)", "BMI graph tau_UMI", I.get("tau_umi"), where, LOCKED, scope=dsn, note="from split_choice.yaml")
        for k, v in (I.get("bmi_scvi") or {}).items():
            add("BMI-scVI (training-fold retrain)", k, v, where, HIST, scope=dsn)
    # ---- label-sensitivity, sweep and enrichment parameters ----
    add("Label sensitivity", "boundary zone Omega", "A u B cells with s0 > 0 (k = 30)", "robustness/labels", PRE)
    add("Label sensitivity", "relabel fractions / seeds", "5, 10, 20% of |Omega| / 10 seeds", "robustness/labels", PRE)
    add("Label sensitivity", "Leiden resolution / neighbours", "1.0 (0.5, 2.0 sensitivity) / 30", "robustness/labels", PRE)
    add("Sensitivity sweep", "k x m grid", "{15, 30, 50} x {2, 3, 4}", "robustness/parameters", PRE)
    add("Enrichment", "libraries", "KEGG_2019_Mouse; MSigDB 2026.2.Mm MH, M2 CP:Reactome, M5 GO:BP", "enrichment/genesets", PRE)
    add("Enrichment", "background / test / size filter / FDR", "tested genes of the boundary / hypergeometric upper tail / 10-500 / BH 0.05 within library", "enrichment/enrich.py", PRE)
    df = pd.DataFrame(rows)
    STEP.mkdir(parents=True, exist_ok=True)
    df.to_csv(STEP / "param_table.csv", index=False)
    with open(STEP / "param_table.tex", "w") as f:
        f.write(df[["group", "parameter", "value", "scope", "how_chosen"]].rename(columns=str.capitalize).to_latex(
            index=False, longtable=True, escape=True, caption="Parameters of the gateway workflow, generated from the configuration files.", label="tab:params"))
    # ---- settings of the top-percentile procedure of the original analysis, per atlas ----
    v1 = []
    for dd in ds:
        ts = P.original(dd["embedding"]).parent / "training_summary.json"
        T = json.load(open(ts)) if ts.exists() else {"config": {}}
        cfg = T["config"]
        overrides = sorted({p.get("fate_k") for p in dd["pairs"] if p.get("fate_k")})
        v1.append({"atlas": dd["name"], "fate_k": dd["fate_k"], "per_pair_fate_k": ",".join(map(str, overrides)) or "", "percentile": dd["percentile"],
                   "historical_n_gateway": ",".join(sorted({str(p["expected_summary"]["n_gateway"]) for p in dd["pairs"]})),
                   "vae_genes": T.get("n_genes_hvg"), "lambda_bmi": cfg.get("lambda_bmi"), "hidden_layers": f"{cfg.get('n_hidden')}/{cfg.get('n_layers')}",
                   "batch_size": cfg.get("batch_size"), "patience": cfg.get("early_stopping_patience"), "batch_key": cfg.get("batch_key"),
                   "note": dd.get("parameter_note", "")})
    V = pd.DataFrame(v1)
    V.to_csv(STEP / "param_table_v1.csv", index=False)
    with open(STEP / "param_table_v1.tex", "w") as f:
        f.write(V.drop(columns=["note"]).to_latex(index=False, escape=True, caption="Per-atlas settings of the top-percentile procedure, for contrast. The gateway workflow replaces fate\\_k and the percentile by one locked interface test (k = 30) for all atlases.", label="tab:params_v1"))
    print(df.to_string()[:8000])
    print(V.to_string())


if __name__ == "__main__":
    main()
