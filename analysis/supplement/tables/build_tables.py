"""Assemble the result tables R1-R7 from stored outputs (no new analysis). The workbook is shipped as
results/tables/result_tables.xlsx; the paper refers to these tables as being in the code repository.

Tables are numbered in the paper's order of first citation: R1 PBMC thinning benchmark, R2 held-out gene programs
(complete lists), R3 evidence profile of the 27 boundaries (the values behind Fig. 11), R4 datasets, annotations and
parameters (the full version of Table 1), R5 information flow, R6 enrichment, R7 WOT same-day fate by representation.
Cross-references between tables in the legends ("Table R1", ...) use the same numbering; figure references
use the numbering of the paper. The script builds the tables in the order R4, R5, R1, R3, R2, R6, R7 (each section
below starts with a banner naming its table) and sorts them by number before writing.

Inputs (all under the work folder, ``P.out(<name>)`` = ``work_dir/<name>`` of analysis/paths.yaml, unless stated):
  R1  pbmc_markers/{summary_by_arm,paired_differences_T1T2}.csv          representations/pbmc_markers/
      pbmc_neighbourhoods/{metrics_summary_by_level,paired_differences}.csv   demos/01_pbmc_thinning.py (part 1),
                                                                               original run names (analysis/README.md)
      pbmc_neighbourhoods/fire_{per_replicate,paired_differences}.csv     representations/pbmc_fire/fire_bonus.py
  R2  heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/replication_*  nulls_and_fate/atlas_nulls/pancreas_rep.py
      heldout/atlases/kidney/{replication_kidney_strict,
        kidney_frozen_genes_confirmation_strict}.csv                      nulls_and_fate/atlas_nulls/kidney_tables.py
      nulls/atlases/pancreas/...                                          nulls_and_fate/atlas_nulls/pancreas_split.py
      heldout/gastrulation/out/run_offset_tmm_groups/...                  heldout/gastrulation/
      heldout/wot/out/...                                                 heldout/wot/
      heldout/wot_classifier/out/d1_<condition>.json                      heldout/wot_classifier/nested.py
      labels/gate2/wot_MET_IPS__none__table.csv                           robustness/labels/gate2.py
      figures/panel_sources/fig8_values.csv (cross-check of Part E)       figures/fig8_gastrulation_regulators.py
      original_root/analysis/exp/gastrulation/scripts/_shared.py          archive: literature-compiled regulator list
  R3  evidence_table/master_table.csv                                     evidence_table/build_table.py
  R4  inputs/inventory.json (curated input inventory), parameters/param_table{,_v1}.csv
      (robustness/parameters/param_table.py), config/pbmc.yaml and data/sources.json of the repository
  R5  labels/infoflow_table.csv (curated information-flow record; see analysis/README.md, "Not included")
  R6  enrichment/enrichment_{summary.csv,all.csv.gz}                      enrichment/enrich.py
  R7  fate_by_representation/out/*.csv                                    representations/fate_by_representation/analyze.py

Outputs (<work>/supplement/tables/): one CSV per table part, ``R<n>_<part key>.csv`` (for example
R2_E_curated_regulators.csv), and the workbook result_tables.xlsx (a README sheet with the legend and every column
definition, then one sheet per table with its parts stacked).

Run:  python analysis/supplement/tables/build_tables.py   (seconds; after evidence_table/build_table.py). The Part E
cross-check of Table R2 reads the Fig. 7 panel source written by figures/fig8_gastrulation_regulators.py, which in
turn reads Part E of Table R2 (analysis/README.md, "Order"): one of the two outputs must exist before the other runs.

Operations: selection, renaming, joining, sign flip of stored log2 fold changes (flank/gateway -> gateway/flank),
means over stored per-replicate values (FiRE only), shares of stored day counts (Table R7), rounding for display.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

OUT = P.out("supplement/tables")
OUT.mkdir(parents=True, exist_ok=True)
XLSX = OUT / "result_tables.xlsx"

# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------


def sig4(x):
    """Round a float to 4 significant digits for display; ints and text pass through; inf -> text."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "Inf" if x > 0 else "-Inf"
        if float(x).is_integer() and abs(x) < 1e12:
            return int(x)
        return float(f"{x:.4g}")
    return x


def yn(v):
    """Booleans and 'True'/'False' strings -> 'yes'/'no'; missing -> None; other strings unchanged."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, str):
        if v in ("True", "true"):
            return "yes"
        if v in ("False", "false"):
            return "no"
        return v
    return "yes" if bool(v) else "no"


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Display form of a table part: ``sig4`` on every cell, NaN -> None (empty cell in the CSV and workbook)."""
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].map(sig4).astype(object)
    return df.where(pd.notna(df), None)


def neg(x):
    """Sign flip of a stored log2 fold change (stored as flank over gateway; shown as gateway over flank)."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else -float(x)


PART = dict  # keys: key, title, df, cols (dict col -> definition), note

# One entry per result table: id ("R1".."R7"), title, legend (README sheet and row 2 of the table's sheet) and parts.
# Each part is a dict with key (CSV name suffix), title, df (the rows) and cols (column -> definition, README sheet).
TABLES: list[dict] = []

# ================================================================================================================
# Datasets, annotations and parameters (Result table R4)
# Part A: one row per dataset. Cell, gene and label counts come from the curated input inventory
# (inputs/inventory.json); BMI-scVI and BMI-graph settings from parameters/param_table.csv (rows of group
# "BMI-scVI (frozen embedding)", read by p() below; param_table.py copies them from the training_summary.json of each
# archived model); accessions from data/sources.json. Study, count layers, label source and independent units are
# fixed text (ds_meta). The PBMC row takes its model and BMI settings from config/pbmc.yaml; its other values are
# fixed text.
# Part B: workflow settings, picked by row position from param_table.csv (PB below) and relabelled.
# Part C: fixed-percentile baseline settings per dataset (parameters/param_table_v1.csv).
# ================================================================================================================
inv = json.load(open(P.out("inputs") / "inventory.json"))
pt = pd.read_csv(P.out("parameters") / "param_table.csv")
pv1 = pd.read_csv(P.out("parameters") / "param_table_v1.csv")
pbmc_cfg = yaml.safe_load(open(P.CONFIG / "pbmc.yaml"))
src = json.load(open(P.REPO / "data/sources.json"))["datasets"]


def p(scope, name):
    """Value of one per-dataset BMI-scVI setting (scope = dataset name) from param_table.csv; exactly one row."""
    r = pt[(pt.scope == scope) & (pt.parameter == name) & (pt.group == "BMI-scVI (frozen embedding)")]
    assert len(r) == 1, (scope, name)
    return r.value.iloc[0]


ds_meta = {
    "pancreas": dict(
        name="Pancreas E15.5", study="Bastidas-Ponce et al. 2019, Development", acc=src["pancreas_e15"]["accession"],
        train="spliced UMI counts", test="spliced UMI counts (as for training)",
        label_src="Published cluster labels distributed with the atlas (scVelo copy)",
        units="one sample; the E14.5 cohort of the same study is the replication unit"),
    "pancreas_e14": dict(
        name="Pancreas E14.5", study="Bastidas-Ponce et al. 2019, Development", acc=src["pancreas_e14"]["accession"],
        train="spliced + unspliced UMI counts", test="spliced + unspliced UMI counts (as for training)",
        label_src="Published fine labels of the combined E14.5/E15.5 atlas (column clusters_fig6_broad_final), "
                  "E14.5 endocrine-lineage cells; cells labelled Fev+ are named Pre-endocrine",
        units="one sample (independent cohort; replication unit for E15.5)"),
    "gastrulation": dict(
        name="Gastrulation E6.5-E8.5", study="Pijuan-Sala et al. 2019, Nature", acc=src["gastrulation"]["accession"],
        train="spliced UMI counts", test="spliced UMI counts (as for training)",
        label_src="Published cell-type annotation (column celltype; '/' written as '-')",
        units="34 10x samples from 24 independent embryo pools, 9 stages, 3 sequencing batches"),
    "kidney": dict(
        name="Kidney ischemia-reperfusion injury", study="Kirita et al. 2020, PNAS", acc=src["kidney"]["accession"],
        train="UMI counts (single-nucleus)", test="UMI counts (as for training)",
        label_src="Published annotation (metadata column celltype)",
        units="24 libraries from 18 animals (3 per time point; sham, 4 h, 12 h, 2 d, 14 d, 6 w)"),
    "wot_serum": dict(
        name="WOT reprogramming, serum", study="Schiebinger et al. 2019, Cell", acc=src["wot"]["accession"],
        train="counts per 10,000 rounded to integers (WOT tutorial matrix)",
        test="raw UMI counts recovered from the tutorial log-normalized matrix",
        label_src="Fine cell sets distributed with the WOT tutorial (cell_sets.gmt); multiple memberships joined",
        units="78 libraries (2 per day, days 0-18)"),
    "wot_2i": dict(
        name="WOT reprogramming, 2i/LIF", study="Schiebinger et al. 2019, Cell", acc=src["wot"]["accession"],
        train="counts per 10,000 rounded to integers (WOT tutorial matrix)",
        test="raw UMI counts recovered from the tutorial log-normalized matrix",
        label_src="Fine cell sets distributed with the WOT tutorial (cell_sets.gmt); multiple memberships joined",
        units="78 libraries (2 per day, days 0-18)"),
}

# Part A rows. WOT label strings are the joined cell-set memberships, so their count is given as text.
rows = []
for sc, m in ds_meta.items():
    v = inv[sc]
    labels = v.get("clusters_values") or v.get("labels")
    if sc.startswith("wot"):
        n_unl = labels.get("", 0)
        lab_n = f"{len([k for k in labels if k])} distinct cell-set strings; {n_unl:,} cells without a fine cell set"
    else:
        lab_n = len(labels)
    hvg = int(p(sc, "VAE input genes (HVG)"))
    rows.append({
        "Dataset": m["name"], "Source study": m["study"], "Accession": m["acc"],
        "Cells": int(v["n_cells"]), "Genes": int(v["X"]["shape"][1]),
        "Counts used to train the representation": m["train"], "Counts used for gene tests": m["test"],
        "Cell-state label column": v["label_column"], "Distinct labels": lab_n,
        "Label source": m["label_src"], "Independent units": m["units"],
        "lambda_BMI": float(p(sc, "lambda_BMI")), "Hidden units": int(p(sc, "hidden units")),
        "Hidden layers": int(p(sc, "layers")), "Latent dimensions": int(p(sc, "latent dimensions")),
        "Model input genes (HVGs)": hvg,
        "HVG source": "WOT tutorial feature set" if sc.startswith("wot") else "seurat_v3 highly variable genes",
        "Minibatch size": int(p(sc, "minibatch size")), "Maximum epochs": int(p(sc, "max epochs")),
        "Early-stopping patience (epochs)": int(p(sc, "early-stopping patience")),
        "Learning rate": float(p(sc, "learning rate")), "Training seed": int(p(sc, "seed")),
        "Batch key": (p(sc, "batch key") if isinstance(p(sc, "batch key"), str) else "none"),
        "BMI graph neighbours": int(p(sc, "BMI graph neighbours")),
        "BMI graph gene detection range": f"{float(p(sc, 'BMI gene detection lower')):.0%}-"
                                          f"{float(p(sc, 'BMI gene detection upper')):.0%} of cells",
        "BMI graph null": f"{float(p(sc, 'BMI null edge percentile')):g}th percentile of "
                          f"{int(p(sc, 'BMI null permutations'))} permutations",
        "BMI graph ON threshold (count >=)": (f"{int(p(sc, 'BMI graph tau_UMI (ON if x >= tau_UMI)'))} (rounded counts per 10,000)"
                                              if sc.startswith("wot") else int(p(sc, "BMI graph tau_UMI (ON if x >= tau_UMI)"))),
        "How the settings were chosen": "fixed per dataset prior to held-out evaluation (per-dataset penalty sweep for lambda_BMI)",
    })
# PBMC row: cell, gene and label counts are fixed values of the PBMC input (not in the inventory)
mc, bc = pbmc_cfg["model"], pbmc_cfg["bmi"]
rows.append({
    "Dataset": "PBMC (thinning benchmark)", "Source study": "10x Genomics public PBMC data",
    "Accession": src["pbmc"]["accession"], "Cells": 11990, "Genes": 3346,
    "Counts used to train the representation": "UMI counts of the 2,000 HVGs",
    "Counts used for gene tests": "log-normalized expression of all 3,346 genes (marker task)",
    "Cell-state label column": "cell_type", "Distinct labels": 9,
    "Label source": "Published annotations from the scVI data repository",
    "Independent units": "2 public samples (PBMC 4k and 8k); half split before thinning in the downstream task",
    "lambda_BMI": float(bc["lambda_bmi"]), "Hidden units": int(mc["n_hidden"]), "Hidden layers": int(mc["n_layers"]),
    "Latent dimensions": int(mc["n_latent"]), "Model input genes (HVGs)": 2000,
    "HVG source": "scanpy (flavor seurat); downstream task: selected on the thinned training half of each draw",
    "Minibatch size": int(mc["batch_size"]), "Maximum epochs": int(mc["epochs"]),
    "Early-stopping patience (epochs)": "not recorded", "Learning rate": "not recorded",
    "Training seed": "5 seeds per retention level (0-4)", "Batch key": "not recorded",
    "BMI graph neighbours": "dense: every pair above the null threshold",
    "BMI graph gene detection range": "not recorded",
    "BMI graph null": f"{bc['null_percentile']:g}th percentile of {bc['null_n_perm']} permutations",
    "BMI graph ON threshold (count >=)": f"{bc['bin_pct']:g}th percentile of positive counts",
    "How the settings were chosen": "lambda_BMI at the elbow of the penalty sweep; other settings from the configuration",
})
s1a = pd.DataFrame(rows)
for c in ("Distinct labels",):
    s1a[c] = s1a[c].astype(object)

S1A_COLS = {
    "Dataset": "Dataset (condition) analysed.",
    "Source study": "Study that generated and annotated the data.",
    "Accession": "Public accession of the data and annotations.",
    "Cells": "Cells (nuclei for kidney) in the analysed matrix.",
    "Genes": "Genes in the analysed count matrix.",
    "Counts used to train the representation": "Count layer given to BMI-scVI.",
    "Counts used for gene tests": "Count layer used for the negative-binomial gene tests.",
    "Cell-state label column": "Annotation column used as the cell states A and B.",
    "Distinct labels": "Number of distinct annotated states in that column.",
    "Label source": "Origin of the cell-state annotation (published with each dataset; not re-derived).",
    "Independent units": "Biological or technical units available for held-out designs.",
    "lambda_BMI": "Weight of the BMI regularization term.",
    "Hidden units": "Width of the encoder and decoder hidden layers (network size).",
    "Hidden layers": "Number of hidden layers (network size).",
    "Latent dimensions": "Dimension of the latent space used for the neighbour graph.",
    "Model input genes (HVGs)": "Highly variable genes given to the model.",
    "HVG source": "How the model input genes were chosen.",
    "Minibatch size": "Training minibatch size (cells).",
    "Maximum epochs": "Maximum training epochs.",
    "Early-stopping patience (epochs)": "Epochs without improvement before training stops.",
    "Learning rate": "Optimizer learning rate.",
    "Training seed": "Random seed(s) of model training.",
    "Batch key": "Batch covariate given to the model (none = no batch covariate).",
    "BMI graph neighbours": "Partners per cell in the binary-mutual-information (BMI) graph.",
    "BMI graph gene detection range": "Genes entering the BMI graph: detected (ON) in this share of cells.",
    "BMI graph null": "Permutation null used to keep BMI edges.",
    "BMI graph ON threshold (count >=)": "A gene is ON in a cell when its count is at least this value (UMI counts unless stated).",
    "How the settings were chosen": "Provenance of the representation settings.",
}

# Part B: workflow parameters. PB indexes rows of param_table.csv by position, so it depends on the row order written
# by robustness/parameters/param_table.py: rows 0-29 are the interface test, count split, program test, coherence,
# doublet and replication settings; rows 162-167 the label-sensitivity, sweep and enrichment settings (after the
# per-dataset BMI-scVI rows and the training-part retrain rows). A value given in PB replaces the stored value; HOW
# maps param_table's how_chosen codes to the wording of the table.
HOW = {"specified before analysis": "specified before analysis", "locked on development data": "fixed on development simulations",
       "default": "software default", "historical, carried over": "fixed per dataset prior to held-out evaluation"}
PB = [  # (row index in param_table, group, parameter label, value override or None, note)
    (0, "Interface test", "Neighbours k (Euclidean; self excluded)", None, "same k for every dataset and simulation"),
    (1, "Interface test", "Contact threshold m (min(c_A, c_B) >= m)", None, "grid m in {3, 4, 5, 6, 8}"),
    (2, "Interface test", "Balanced coherence threshold J_min", None, "grid {0.5, 0.6, 0.7, 0.8}"),
    (3, "Interface test", "Same-label share threshold rho_min", None, "grid {0.6, 0.7, 0.8}"),
    (4, "Interface test", "Minimum component size n_min", None, "grid {5, 10, 20}"),
    (5, "Interface test", "Doublet-score (pANN) filter", None,
     "no threshold controlled false interfaces without deleting transition cells"),
    (6, "Interface test", "Ordering (assortativity) test level alpha", None, "one-sided Mann-Whitney test along the A-B axis"),
    (7, "Interface test", "Third-state flag (share of a third label in a component)", None, None),
    (8, "Interface test", "Coherence permutations / quantile", None, None),
    (9, "Interface test", "Coherence permutation seed", None, None),
    (10, "Interface test", "Smoothed score (personalized PageRank) alpha / steps", None,
     "ranking and display only; never selects cells"),
    (11, "Count split", "Training share epsilon", None,
     "grid {0.5, 0.6, 0.7}; maximal peak-gene recall in simulations"),
    (12, "Count split", "BMI graph ON threshold on split data (UMI >=)", None, "grid {1, 2}"),
    (13, "Count split", "Overdispersion estimator for the split", None,
     "estimated on the full counts, as count splitting requires"),
    (14, "Count split", "Split family", None, None),
    (15, "Program test", "log2 fold-change threshold against each flank", None, None),
    (16, "Program test", "Gene-level FDR (Benjamini-Hochberg within boundary)", None, None),
    (17, "Program test", "Benjamini-Hochberg families", "bell and valley genes separately", None),
    (18, "Program test", "Gene filter (detected in at least this many fitted cells; group-blind)", None, None),
    (19, "Program test", "Covariates", "S score, G2M score, batch (plus offset)",
     "absent or constant covariates and absent batch levels dropped"),
    (20, "Program test", "Offset",
     "log library size + log TMM factor of the cell's group (gateway, A-flank and B-flank pseudo-bulks)",
     "chosen on development simulations by empirical FDR: log library size 0.077, poscounts 0.048, "
     "deconvolution 0.037, flank-marker exclusion 0.040, group TMM 0.038"),
    (21, "Program test", "Model / test",
     "glmGamPoi negative-binomial GLM; explicit contrasts with quasi-likelihood F tests; one-sided from the "
     "fold-change sign; intersection-union test over both flanks", None),
    (22, "Program test", "Flank cap / subsample seed", "5,000 cells per flank / 42", None),
    (23, "Program test", "Boundary statistic T", "number of bell plus valley calls", None),
    (24, "Program test", "Null pseudo-boundaries per boundary", "999 (= max(999, ceil(2m/alpha)) for m = 23)",
     "alpha = 0.05; Benjamini-Hochberg across the 23 boundaries that pass the interface test"),
    (25, "Program test", "Pseudo-boundary split quantiles / depth tolerance", None, None),
    (26, "Program test", "Boundary statistic computation",
     "score statistic with overdispersion and covariate effects fixed from the real fit (same for observed and "
     "null sets)", "one glmGamPoi fit per null set was not feasible"),
    (27, "Coherence", "Matched null gene sets", None, "matched on mean-expression and detection deciles"),
    (28, "Doublet model", "Simulated doublet ratio / neighbours / cap", None, "diagnostic only; no filter"),
    (29, "Held-out replication", "FDR over the discovery genes / matched-null percentile", None, None),
    (162, "Label sensitivity", "Boundary zone", "A and B cells with s0 > 0 (k = 30)", None),
    (163, "Label sensitivity", "Relabelled fractions / seeds", "5, 10 and 20% of the boundary zone / 10 seeds", None),
    (164, "Label sensitivity", "Leiden resolution / neighbours", None, None),
    (165, "Sensitivity sweep", "k x m grid", None, None),
    (166, "Enrichment", "Libraries",
     "KEGG 2019 Mouse; MSigDB 2026.2 mouse hallmark, Reactome (CP) and GO biological process", None),
    (167, "Enrichment", "Background / test / gene-set size / FDR",
     "genes tested at the boundary / hypergeometric upper tail / 10-500 genes / Benjamini-Hochberg 0.05 within "
     "library and list; lists of fewer than 5 genes not tested", None),
]
rows = []
for i, g, lab, val, note in PB:
    r = pt.loc[i]
    value = val if val is not None else str(r.value)
    value = value.replace("MoM under mu=L p_g", "method of moments under mu = L p_g").replace("LOWESS frac", "LOWESS fraction")
    rows.append({"Group": g, "Parameter": lab, "Value": value, "Applies to": "all datasets and simulations",
                 "How chosen": HOW[r.how_chosen], "Note": note})
rows.append({"Group": "Retrained representations", "Parameter": "Settings of models retrained for held-out designs",
             "Value": "architecture and training settings of the dataset's model above; HVGs and the BMI graph "
                      "recomputed on the training data only",
             "Applies to": "count-split training parts, discovery units, gene-excluded replication units",
             "How chosen": "fixed per dataset prior to held-out evaluation",
             "Note": "WOT training-part models were fitted on raw UMI counts"})
s1b = pd.DataFrame(rows)
S1B_COLS = {"Group": "Workflow stage.", "Parameter": "Setting.", "Value": "Value used.",
            "Applies to": "Analyses that use the setting.",
            "How chosen": "fixed on development simulations (before any real-data analysis); specified before "
                          "analysis; software default; or fixed per dataset prior to held-out evaluation.",
            "Note": "Grid searched or other detail."}

# Part C: settings of the fixed-percentile baseline (the top-percentile procedure), one row per dataset; the two notes are
# fixed text giving the per-pair neighbour counts of the kidney and gastrulation baselines
NAME = {"pancreas": "Pancreas E15.5", "pancreas_e14": "Pancreas E14.5", "gastrulation": "Gastrulation",
        "kidney": "Kidney", "wot_serum": "WOT serum", "wot_2i": "WOT 2i/LIF"}
rows = []
for _, r in pv1.iterrows():
    note = None
    if r.atlas == "kidney":
        note = "fixed-percentile baseline uses k = 50"
    if r.atlas == "gastrulation":
        note = "k = 50 at the three focal boundaries, k = 30 at the other three"
    rows.append({"Dataset": NAME[r.atlas], "Fate-pull neighbours k": int(r.fate_k),
                 "Percentile threshold of the gateway score": float(r.percentile),
                 "Gateway cells per boundary (fixed-percentile)": int(r.historical_n_gateway), "Note": note})
s1c = pd.DataFrame(rows)
S1C_COLS = {"Dataset": "Dataset.", "Fate-pull neighbours k": "Neighbours used for the fate-pull score in the fixed-percentile "
            "baseline.", "Percentile threshold of the gateway score": "Cells above this percentile of the score were "
            "called gateway cells in the fixed-percentile baseline.", "Gateway cells per boundary (fixed-percentile)":
            "Resulting fixed number of gateway cells per boundary.", "Note": "Detail."}

TABLES.append(dict(
    id="R4", title="Datasets, cell-state annotations and parameters",
    legend="Part A: each dataset with its source, the origin of its cell-state annotation and the BMI-scVI settings "
           "of its representation (lambda_BMI, network size, number of highly variable genes and the remaining "
           "training settings). Annotations are those published with each dataset. Part B: settings of the "
           "two-stage workflow, with how each was chosen. Part C: operating points of the fixed-percentile "
           "baseline (for comparison).",
    parts=[dict(key="A_datasets", title="Part A. Datasets, annotation source and BMI-scVI settings", df=s1a, cols=S1A_COLS),
           dict(key="B_workflow_parameters", title="Part B. Workflow parameters", df=s1b, cols=S1B_COLS),
           dict(key="C_percentile_baseline", title="Part C. Operating points of the fixed-percentile baseline (for comparison)",
                df=s1c, cols=S1C_COLS)]))

# ================================================================================================================
# Information flow (Result table R5)
# One row per analysis of the paper, from the curated information-flow record labels/infoflow_table.csv (one row per
# step and analysis of the run records, with the counts used at each stage and the outcome of the automatic check).
# A2 selects and names the rows that are shown (each A2 key must match exactly one record row; asserted below);
# EXCLUDED_S2 lists record rows that are not analyses of the paper. TOK, DESIGN and VERD translate the record's
# tokens into table wording; NOTE2 adds a note per row; FIX2 fills cells that the run configurations did not record.
# ================================================================================================================
inf = pd.read_csv(P.out("labels") / "infoflow_table.csv")
A2 = {  # (step, analysis, config contains) -> (label, datasets)
    ("split_settings", "split_choice", ""): ("Count-split settings (training share, BMI threshold) chosen on simulations", "Simulations"),
    ("transport_maps", "transport_maps", ""): ("WOT 2i/LIF transport maps recomputed from expression and sampling time", "WOT 2i/LIF"),
    ("gate1_calibration", "lock_on_simulations", ""): ("Interface-test thresholds fixed on development simulations", "Simulations"),
    ("gate1_calibration", "real_pairs_and_27_boundaries", ""): ("Interface test at the 27 atlas boundaries (full-depth sets)", "All atlases"),
    ("wot_cellcycle", "diagnostic_gene_tests", ""): ("WOT cell-cycle composition and diagnostic gene tests on the full-depth sets", "WOT"),
    ("wot_sameday", "main", ""): ("WOT same-day fate and held-out pluripotency against matched controls", "WOT"),
    ("nulls", "kidney", ""): ("Boundary-level test and null sets, kidney (held-out animals)", "Kidney"),
    ("nulls", "pancreas_count_split", ""): ("Boundary-level test and null sets, pancreas (count split)", "Pancreas E15.5, E14.5"),
    ("nulls", "e15_to_e14", ""): ("Null sets for the pancreas E15.5 to E14.5 replication", "Pancreas E15.5, E14.5"),
    ("nulls", "main", "gastrulation"): ("Boundary-level test and specificity nulls, gastrulation (held-out embryo pools)", "Gastrulation"),
    ("nulls", "main", "wot"): ("Boundary-level test and specificity nulls, WOT (count split)", "WOT"),
    ("window_shuffle", "main", ""): ("WOT label shuffle within the co-existence window", "WOT"),
    ("heldout", "kidney", ""): ("Discovery-gene replication, kidney (discovery vs held-out animals)", "Kidney"),
    ("heldout", "pancreas_count_split", ""): ("Count-split gene tests, pancreas", "Pancreas E15.5, E14.5"),
    ("heldout", "e15_to_e14", ""): ("Discovery-gene replication, pancreas E15.5 to E14.5", "Pancreas E15.5, E14.5"),
    ("heldout", "main", "gastrulation"): ("Discovery-gene replication and coherence, gastrulation (discovery vs held-out embryo pools)", "Gastrulation"),
    ("heldout", "main", "wot"): ("Count-split gene tests and coherence, WOT", "WOT"),
    ("heldout/wot_classifier", "main", ""): ("WOT held-out 5-fold CV classifier (gateway vs flank cells)", "WOT"),
    ("pbmc_neighbourhoods", "representation_benchmark", ""): ("PBMC neighbourhood metrics and FiRE (thinned CD8 T cells)", "PBMC"),
    ("benchmark", "B1_B2_B3", ""): ("Benchmark: gateway workflow (PCA, scVI or BMI-scVI) with the held-out gene test", "Simulations"),
    ("benchmark", "T1_gene_tests", ""): ("Benchmark: CellRank restricted to the two states; its cells tested with the same held-out gene test", "Simulations"),
    ("benchmark", "T1_full_C1_secondary", ""): ("Benchmark: CellRank on full counts (interface ranking, secondary)", "Simulations"),
    ("benchmark", "G1_heldout", ""): ("Benchmark: Slingshot + tradeSeq on held-out counts", "Simulations"),
    ("benchmark", "G1_native", ""): ("Benchmark: Slingshot + tradeSeq on full counts", "Simulations"),
    ("benchmark", "B0h_B0p", ""): ("Benchmark: fixed-percentile baseline (percentile selection, same-data test) on BMI-scVI or PCA", "Simulations"),
    ("benchmark", "WOT_v2_set", ""): ("WOT descriptive comparison: gateway set", "WOT serum"),
    ("benchmark", "WOT_T1", ""): ("WOT descriptive comparison: CellRank", "WOT serum"),
    ("benchmark", "WOT_G1", ""): ("WOT descriptive comparison: Slingshot + tradeSeq", "WOT serum"),
    ("graph_comparison", "—", ""): ("Graph comparison (simulations; real-data diagnostics)", "Simulations; atlases"),
    ("simulations", "main", ""): ("Simulation calibration and detection", "Simulations"),
    ("comparators", "main", "comparators/config"): ("CellRank and tradeSeq on the atlases", "All atlases"),
    ("comparators", "main", "gene_overlap_strict"): ("tradeSeq interior peaks against held-out kidney bell genes", "Kidney"),
    ("labels", "gate1_label_sensitivity_frozen", ""): ("Label sensitivity, interface test (full-depth representation)", "WOT serum, pancreas E15.5, gastrulation"),
    ("labels", "gate2_label_sensitivity_countsplit", ""): ("Label sensitivity, gene test (count split)", "WOT serum, pancreas E15.5, gastrulation"),
    ("scvi_vs_bmiscvi", "main", ""): ("scVI vs BMI-scVI at every atlas boundary (interface test, localization, gene lists)", "All atlases"),
    ("fate_by_representation", "main", ""): ("WOT same-day fate by representation (Table R7)", "WOT"),
    ("pbmc_markers", "main", ""): ("PBMC downstream tasks (genes selected on the thinned training half)", "PBMC"),
    ("threshold_depth", "pancreas_full", ""): ("Threshold and depth sensitivity (full data)", "Pancreas E15.5"),
    ("threshold_depth", "gastrulation", ""): ("Threshold and depth sensitivity (full data)", "Gastrulation"),
    ("threshold_depth", "wot_serum", ""): ("Threshold and depth sensitivity (full data)", "WOT serum"),
    ("threshold_depth", "pancreas_split", ""): ("Threshold sensitivity, gene recall (count split)", "Pancreas E15.5"),
    ("parameters", "sweep_program_countsplit", ""): ("Neighbourhood size x contact threshold sweep (count split)", "WOT serum, pancreas E15.5, gastrulation"),
    ("parameters", "enrichment", ""): ("Pathway enrichment of gene lists (Table R6)", "All atlases"),
    ("depth", "main", ""): ("Recurrence in an independent unit and depth diagnostics", "All atlases"),
    ("doublets", "limits", ""): ("Summed-doublet model (upper limits)", "All atlases"),
    ("fate_vs_daynull", "main", ""): ("WOT fate enrichment against day-structured null sets", "WOT"),
    ("historical (preprint)", "preprint_B0h", ""): ("Fixed-percentile baseline (percentile-selected sets, same-data tests)", "All atlases"),
}
EXCLUDED_S2 = {("inputs", "inventory"), ("environment", "—"), ("journal_format", "—"), ("text", "text"),
               ("pbmc_markers_allcell_hvg", "main"), ("pbmc_graphs_allcell_hvg", "main"), ("doublets", "signature_transfer"),
               ("evidence_table", "main"), ("manuscript", "—")}
TOK = {"full": "all cells", "train fold": "count-split training part", "test fold": "count-split test part",
       "discovery": "discovery unit", "confirmation": "replication unit",
       "frozen (full)": "full-depth representation", "development": "development simulations",
       "labels only": "labels only", "—": "not used", "?": "not recorded", "not recorded": "not recorded"}
DESIGN = {"none": "no held-out design", "simulation": "simulated data", "count_split": "count split",
          "biological_split": "held-out biological unit", "count_split + biological": "count split and held-out biological unit",
          "same_data": "same counts for selection and testing", "no held-out counts": "no held-out counts",
          "not recorded": "not recorded"}
VERD = {"[V] ok": "no held-out count enters any selection step",
        "[V] VIOLATION (null side only)": "held-out counts enter the selection of null sets only (not gene-disjoint); "
                                          "selection of the real boundary is not affected",
        "none": "not applicable (no held-out test)", "same_data": "not applicable (same-data design)",
        "no held-out counts": "not applicable (no held-out counts)", "simulation": "not applicable (simulated data)",
        "not recorded": "not recorded in the run configuration"}


def tok(v):
    """Translate a ';'-separated list of record tokens with TOK (unknown tokens kept, duplicates dropped)."""
    if pd.isna(v):
        return "not used"
    parts = [t.strip() for t in str(v).split(";")]
    out = []
    for t in parts:
        out.append(TOK.get(t, t))
    return "; ".join(dict.fromkeys(out))


NOTE2 = {
    ("nulls", "pancreas_count_split", ""): "null cells are chosen on the training-part representation and library sizes; overdispersion and covariate effects fitted on the observed boundary's test part are used identically for observed and null sets",
    ("heldout", "pancreas_count_split", ""): "null cells are chosen on the training-part representation and library sizes; overdispersion and covariate effects fitted on the observed boundary's test part are used identically for observed and null sets",
    ("nulls", "kidney", ""): "null sets are selected in the discovery-only representation with replication cells projected; the null sets' own genes are not removed",
    ("heldout", "kidney", ""): "null sets are selected in the discovery-only representation with replication cells projected; the null sets' own genes are not removed",
    ("nulls", "main", "gastrulation"): "null sets in the held-out pools are selected on the gene-excluded representation without removing each null set's own discovery genes (retraining per null set was not feasible)",
    ("nulls", "main", "wot"): "2i/LIF cells are selected on a representation trained without the tested genes; the fixed-percentile baseline arm uses the same counts by definition",
    ("heldout", "main", "wot"): "2i/LIF cells are selected on a representation trained without the tested genes; the fixed-percentile baseline arm uses the same counts by definition",
    ("heldout", "main", "gastrulation"): "cell-cycle scores computed within each half",
    ("wot_sameday", "main", ""): "the fixed-percentile baseline sets, included for comparison, use the same counts by definition",
    ("window_shuffle", "main", ""): "Interface test only; no gene test",
    ("scvi_vs_bmiscvi", "main", ""): "full-data representation comparison without a gene test; the gene tests select on the count-split training part or the discovery unit; F_iPSC comes from expression transport maps",
    ("fate_by_representation", "main", ""): "outcome F_iPSC from expression transport maps, independent of either representation",
    ("threshold_depth", "pancreas_full", ""): "no gene test",
    ("threshold_depth", "gastrulation", ""): "no gene test",
    ("threshold_depth", "wot_serum", ""): "no gene test",
    ("comparators", "main", "gene_overlap_strict"): "compares stored gene tables only",
    ("depth", "main", ""): "assembles recurrence, depth and gene-test results whose information flow is listed in their own rows",
    ("graph_comparison", "—", ""): "information flow not recorded in the run configuration",
}
FIX2 = {
    ("nulls", "main", "wot"): {"Cell selection": "count-split training part; replication unit (representation without the tested genes)"},
    ("heldout", "main", "wot"): {"Cell selection": "count-split training part; replication unit (representation without the tested genes)"},
    ("window_shuffle", "main", ""): {"Gene testing": "not used"},
    ("threshold_depth", "pancreas_full", ""): {"Gene selection": "not used"},
    ("threshold_depth", "gastrulation", ""): {"Gene selection": "not used"},
    ("threshold_depth", "wot_serum", ""): {"Gene selection": "not used"},
    ("threshold_depth", "pancreas_split", ""): {"Cell selection": "count-split training part"},
    # the run configurations did not record the graph and representation-training steps of these designs;
    # the values below follow the scripts (atlas_nulls/kidney.py, pancreas_split.py, pancreas_rep.py;
    # gastrulation_nulls/nulllib.py)
    ("nulls", "kidney", ""): {"Graph": "discovery unit"},
    ("heldout", "kidney", ""): {"Graph": "discovery unit"},
    ("nulls", "pancreas_count_split", ""): {"Graph": "count-split training part", "Representation training": "count-split training part",
                                            "Cell selection": "count-split training part"},
    ("heldout", "pancreas_count_split", ""): {"Graph": "count-split training part", "Representation training": "count-split training part",
                                              "Cell selection": "count-split training part"},
    ("nulls", "e15_to_e14", ""): {"Graph": "replication unit", "Representation training": "replication unit",
                                  "Held-out counts in selection": "no count of a tested gene enters any selection step (gene-disjoint)"},
    ("heldout", "e15_to_e14", ""): {"Graph": "replication unit", "Representation training": "replication unit",
                                    "Held-out counts in selection": "no count of a tested gene enters any selection step (gene-disjoint)"},
    ("nulls", "main", "gastrulation"): {"HVG selection": "discovery unit", "Graph": "discovery unit",
                                        "Representation training": "discovery unit"},
}
E15_E14_NOTE = ("E14.5 counts of the genes other than the E15.5 discovery genes are used for HVG selection, the BMI graph, "
                "representation training and cell selection; E14.5 counts of the excluded discovery genes are used only "
                "for the gene test")
NOTE2[("nulls", "e15_to_e14", "")] = E15_E14_NOTE
NOTE2[("heldout", "e15_to_e14", "")] = E15_E14_NOTE
# A record row is matched to an A2 key on step and analysis and, where the key gives one, on a substring of its
# run configuration path (to tell the WOT and gastrulation rows of the same step apart)
rows, used = [], set()
for _, r in inf.iterrows():
    key2 = (r.step, r.analysis)
    if key2 in EXCLUDED_S2:
        continue
    hit = [k for k in A2 if k[0] == r.step and k[1] == r.analysis and (k[2] == "" or k[2] in str(r.config))]
    if not hit:
        continue
    assert len(hit) == 1, (r.step, r.analysis, r.config, hit)
    used.add(hit[0])
    lab, dsn = A2[hit[0]]
    rows.append({"Analysis": lab, "Data": dsn, "Held-out design": DESIGN[r.design],
                 "Annotation": tok(r.annotation), "HVG selection": tok(r.hvg_selection), "Graph": tok(r.graph),
                 "Representation training": tok(r.training), "Threshold tuning": tok(r.tuning),
                 "Cell selection": tok(r.cell_selection), "Gene selection": tok(r.gene_selection),
                 "Gene testing": tok(r.gene_testing), "Held-out counts in selection": VERD[r.verdict],
                 "Note": NOTE2.get(hit[0])})
    rows[-1].update(FIX2.get(hit[0], {}))
assert used == set(A2), set(A2) - used
s2 = pd.DataFrame(rows)
S2_COLS = {
    "Analysis": "Analysis reported in the paper.", "Data": "Dataset(s).",
    "Held-out design": "count split (selection on the training part, tests on the test part); held-out biological "
                       "unit (embryo pools, animals, stage or condition); both; same counts; or none.",
    "Annotation": "Counts from which the cell-state labels were derived (published labels use all cells).",
    "HVG selection": "Counts used to select highly variable genes.", "Graph": "Counts used to build the BMI graph.",
    "Representation training": "Counts used to train the representation.",
    "Threshold tuning": "Data on which thresholds were fixed.", "Cell selection": "Counts used to select gateway or contact cells.",
    "Gene selection": "Counts used to select or rank genes.", "Gene testing": "Counts used for the gene test.",
    "Held-out counts in selection": "Outcome of the information-flow check generated from the run configurations.",
    "Note": "Detail of how a step reads the counts.",
}
TABLES.append(dict(
    id="R5", title="Information flow of every analysis",
    legend="For each analysis, the counts used at each step: annotation, highly variable genes, graph, representation "
           "training, threshold tuning, cell selection, gene selection and gene testing, generated from the run "
           "configuration of every analysis. 'not used' means the step does not occur in that analysis. The "
           "published annotations used all cells of each dataset. The last columns give the outcome of an automatic "
           "check that no held-out count enters a selection step; in three null-set selections (kidney boundary-level "
           "test, kidney replication, gastrulation boundary-level test) replication-unit counts that are not "
           "gene-disjoint enter the selection of the null sets only.",
    parts=[dict(key="A_information_flow", title="Information flow", df=s2, cols=S2_COLS)]))

# ================================================================================================================
# PBMC (Result table R1)
# Parts A-B: downstream task (cluster recovery and held-out markers) per representation and paired differences,
#   from pbmc_markers/summary_by_arm.csv and paired_differences_T1T2.csv (representations/pbmc_markers/).
# Parts C-D: neighbourhood metrics per representation and paired differences, from
#   pbmc_neighbourhoods/metrics_summary_by_level.csv and paired_differences.csv (demos/01_pbmc_thinning.py, part 1).
# Parts E-F: FiRE per input (means of the stored per-replicate values) and paired differences, from
#   pbmc_neighbourhoods/fire_per_replicate.csv and fire_paired_differences.csv (representations/pbmc_fire/).
# Part G: one fixed row stating that no CellSIUS result exists for the downstream task.
# ================================================================================================================
ARM = {"bmi": "BMI-scVI", "scvi": "scVI", "pca10": "PCA (10 components)", "mse_dm": "MSE graph (degree-matched)",
       "pearson_dm": "Pearson graph (degree-matched)", "mse_k32": "MSE graph (32 nearest neighbours)",
       "pearson_k32": "Pearson graph (32 nearest neighbours)", "pca50": "PCA (50 components, refit)",
       "pca_inh": "PCA (50 components, unrefit input)"}
METRIC = {"T1_f1": "Matched-cluster F1", "T1_precision": "Matched-cluster precision", "T1_recall": "Matched-cluster recall",
          "T2_marker_f1": "Held-out marker F1 (top 50)", "T2_overlap": "Held-out marker overlap (of 50)",
          "n_clusters": "Number of clusters", "matched_size": "Matched cluster size (cells)"}
# Part A: rows sorted by retention (high to low), resolution, then the arm order of ARM
sb = pd.read_csv(P.out("pbmc_markers") / "summary_by_arm.csv")
sb["arm_i"] = sb.arm.map(list(ARM).index)
sb = sb.sort_values(["retention", "resolution", "arm_i"], ascending=[False, True, True])
s3a = pd.DataFrame({
    "CD8 retained (%)": (sb.retention * 100).round(0).astype(int), "Leiden resolution": sb.resolution,
    "Representation": sb.arm.map(ARM), "Replicates": sb.n,
    "Matched-cluster F1": sb.T1_f1, "Matched-cluster F1 SD": sb.T1_f1_sd,
    "Matched-cluster precision": sb.T1_precision, "Matched-cluster recall": sb.T1_recall,
    "Matched cluster size (cells)": sb.matched_size, "Clusters": sb.n_clusters,
    "Held-out marker F1": sb.T2_marker_f1, "Held-out marker F1 SD": sb.T2_marker_f1_sd,
    "Held-out marker overlap (of 50)": sb.T2_overlap})
S3A_COLS = {"CD8 retained (%)": "Share of CD8 T cells kept in the thinned training half.",
            "Leiden resolution": "Clustering resolution (1.0 primary; 0.5 and 1.5 sensitivity).",
            "Representation": "Model or embedding; graph arms are BMI-scVI with the BMI matrix replaced.",
            "Replicates": "5 thinning draws x 5 training seeds.",
            "Matched-cluster F1": "Mean F1 of the CD8-matched cluster against the CD8 labels (thinned half).",
            "Matched-cluster F1 SD": "Standard deviation over replicates.",
            "Matched-cluster precision": "Mean precision of the matched cluster.",
            "Matched-cluster recall": "Mean recall of the matched cluster.",
            "Matched cluster size (cells)": "Mean size of the matched cluster.", "Clusters": "Mean number of clusters.",
            "Held-out marker F1": "Mean overlap of the matched cluster's top-50 markers with the top-50 CD8 markers of "
                                  "the untouched half, divided by 50.",
            "Held-out marker F1 SD": "Standard deviation over replicates.",
            "Held-out marker overlap (of 50)": "Mean number of shared markers."}

# Part B: paired differences a - b of the downstream readouts
pdif = pd.read_csv(P.out("pbmc_markers") / "paired_differences_T1T2.csv")


def call_txt(c, a, b):
    """Wording of a stored call (favors_a, favors_b, equivalent, not_resolved) with the arm names a and b."""
    return {"favors_a": f"{a} higher", "favors_b": f"{b} higher", "equivalent": "equivalent (within +/-0.05)",
            "not_resolved": "not resolved"}.get(c) if isinstance(c, str) else None


pdif = pdif.sort_values(["retention", "resolution", "comparison", "metric"], ascending=[False, True, True, True])
s3b = pd.DataFrame({
    "CD8 retained (%)": (pdif.retention * 100).round(0).astype(int), "Leiden resolution": pdif.resolution,
    "Representation a": pdif.arm_a.map(ARM), "Representation b": pdif.arm_b.map(ARM), "Metric": pdif.metric.map(METRIC),
    "Replicates": pdif.n, "Mean a": pdif.mean_a, "Mean b": pdif.mean_b, "Difference a - b": pdif.mean_diff,
    "95% CI low (paired bootstrap)": pdif.boot_lo, "95% CI high (paired bootstrap)": pdif.boot_hi,
    "95% CI low (draw-level bootstrap)": pdif.cluster_boot_lo, "95% CI high (draw-level bootstrap)": pdif.cluster_boot_hi,
    "Replicates a > b": pdif.n_pos, "Replicates a = b": pdif.n_zero, "Replicates a < b": pdif.n_neg,
    "Call": [call_txt(c, ARM[a], ARM[b]) for c, a, b in zip(pdif.call, pdif.arm_a, pdif.arm_b)],
    "Call (draw-level bootstrap)": [call_txt(c, ARM[a], ARM[b]) for c, a, b in zip(pdif.call_cluster, pdif.arm_a, pdif.arm_b)]})
S3B_COLS = {"Representation a": "First arm of the paired difference.", "Representation b": "Second arm.",
            "Metric": "Readout (see Part A).", "Difference a - b": "Mean paired difference over replicates.",
            "95% CI low (paired bootstrap)": "Paired percentile bootstrap over replicates (B = 20,000); primary interval.",
            "95% CI high (paired bootstrap)": "As above.",
            "95% CI low (draw-level bootstrap)": "Bootstrap over thinning draws (robustness check).",
            "95% CI high (draw-level bootstrap)": "As above.",
            "Replicates a > b": "Replicates with a positive difference.", "Replicates a = b": "Ties.",
            "Replicates a < b": "Replicates with a negative difference.",
            "Call": "Higher arm when the primary CI excludes 0; equivalent when it lies within +/-0.05 (graph "
                    "comparisons); otherwise not resolved. Empty for descriptive readouts.",
            "Call (draw-level bootstrap)": "Same rule with the draw-level interval.",
            "CD8 retained (%)": "As in Part A.", "Leiden resolution": "As in Part A.", "Replicates": "Paired replicates.",
            "Mean a": "Mean of arm a.", "Mean b": "Mean of arm b."}

# Part C: neighbourhood metrics of the demo's part 1 (metric codes of the stored files -> column names)
NB = {"M1_recall_k15": "kNN recall, k = 15", "M1_recall_k30": "kNN recall, k = 30",
      "M1v_vote_recall_k15": "Vote recall, k = 15", "M1v_vote_recall_k30": "Vote recall, k = 30",
      "M2_contam_k15": "Contamination, k = 15", "M2_contam_k30": "Contamination, k = 30",
      "M2b_contam_frac_k15": "Contaminated fraction, k = 15", "M2b_contam_frac_k30": "Contaminated fraction, k = 30",
      "M3_prauc_logit": "PR-AUC, held-out logistic regression", "M3k_prauc_knn": "PR-AUC, kNN score"}
ms = pd.read_csv(P.out("pbmc_neighbourhoods") / "metrics_summary_by_level.csv")
ms["mi"] = ms.method.map(["bmi", "scvi", "pca10", "pca50", "pca_inh"].index)
ms = ms.sort_values(["retention", "mi"], ascending=[False, True])
s3c = pd.DataFrame({"CD8 retained (%)": (ms.retention * 100).round(0).astype(int), "Representation": ms.method.map(ARM),
                    "CD8 cells": ms.n_rare.astype(int), "Cells": ms.n_cells.astype(int), "CD8 prevalence": ms.prevalence,
                    "Chance recall": ms.chance_recall, **{NB[k]: ms[k] for k in NB}})
S3C_COLS = {"CD8 cells": "CD8 T cells after thinning.", "Cells": "All cells after thinning.",
            "CD8 prevalence": "CD8 share of cells (chance level of PR-AUC).",
            "Chance recall": "(n_CD8 - 1)/(N - 1), the chance level of kNN recall.",
            "kNN recall, k = 15": "Mean over CD8 cells of the CD8 share among their k nearest neighbours (10-dimensional space; mean of 5 training seeds).",
            "kNN recall, k = 30": "As above, k = 30.", "Vote recall, k = 15": "Share of CD8 cells whose k-NN majority is CD8.",
            "Vote recall, k = 30": "As above, k = 30.",
            "Contamination, k = 15": "Non-CD8 to CD8 kNN edges divided by k x n_CD8 (lower is better).",
            "Contamination, k = 30": "As above, k = 30.",
            "Contaminated fraction, k = 15": "Share of non-CD8 cells with at least one CD8 neighbour.",
            "Contaminated fraction, k = 30": "As above, k = 30.",
            "PR-AUC, held-out logistic regression": "Average precision of out-of-fold P(CD8), 5-fold logistic regression.",
            "PR-AUC, kNN score": "Average precision of the leave-one-out kNN score (k = 15).",
            "CD8 retained (%)": "Share of CD8 T cells kept.", "Representation": "Embedding (10 dimensions unless stated)."}
# Part D: paired differences over training seeds; the stored comparison "a-b" gives the two arms
pd15 = pd.read_csv(P.out("pbmc_neighbourhoods") / "paired_differences.csv").sort_values(["retention", "comparison", "metric"], ascending=[False, True, True])
s3d = pd.DataFrame({"CD8 retained (%)": (pd15.retention * 100).round(0).astype(int),
                    "Representation a": pd15.comparison.str.split("-").str[0].map(ARM),
                    "Representation b": pd15.comparison.str.split("-").str[1].map(ARM),
                    "Metric": pd15.metric.map(NB), "Better direction": pd15.better, "Seeds": pd15.n,
                    "Mean a": pd15.mean_a, "Mean b": pd15.mean_b, "Difference a - b": pd15.mean_diff,
                    "95% CI low (paired bootstrap)": pd15.boot_lo, "95% CI high (paired bootstrap)": pd15.boot_hi,
                    "95% CI low (t)": pd15.t_lo, "95% CI high (t)": pd15.t_hi, "Seeds favouring a": pd15.n_seeds_favor_a})
S3D_COLS = {"Better direction": "Whether higher or lower values are better for the metric.",
            "Seeds": "Training seeds (one thinning draw per level).",
            "95% CI low (paired bootstrap)": "Paired percentile bootstrap over seeds (B = 20,000).",
            "95% CI high (paired bootstrap)": "As above.", "95% CI low (t)": "t interval, 4 degrees of freedom.",
            "95% CI high (t)": "As above.", "Seeds favouring a": "Seeds in which a is better.",
            "Difference a - b": "Mean paired difference.", "Metric": "As in Part C."}
# Part E: FiRE, means over the stored replicates (the only averaging done in this script)
fr = pd.read_csv(P.out("pbmc_neighbourhoods") / "fire_per_replicate.csv")
FARM = {"fire_expr": "FiRE on expression", "fire_bmi": "FiRE on BMI-scVI", "fire_scvi": "FiRE on scVI", "fire_pca10": "FiRE on PCA (10 components)"}
g = fr.groupby(["retention", "arm"], as_index=False).agg(n=("seed", "size"), prauc=("F_PRAUC", "mean"),
                                                          f1=("F_IQR_F1", "mean"), called=("F_IQR_n_called", "mean"),
                                                          prev=("prevalence", "first"))
g["ai"] = g.arm.map(list(FARM).index)
g = g.sort_values(["retention", "ai"], ascending=[False, True])
s3e = pd.DataFrame({"CD8 retained (%)": (g.retention * 100).round(0).astype(int), "Input": g.arm.map(FARM),
                    "Seeds": g.n, "CD8 prevalence": g.prev, "PR-AUC (mean)": g.prauc,
                    "Cells called (IQR rule, mean)": g.called, "F1 of called cells (IQR rule, mean)": g.f1})
S3E_COLS = {"Input": "Data given to FiRE (default parameters).", "Seeds": "Replicates averaged.",
            "PR-AUC (mean)": "Mean over replicates of the average precision of the FiRE score for CD8 cells (derived: mean of stored per-replicate values).",
            "Cells called (IQR rule, mean)": "Mean number of cells called rare by FiRE's IQR rule (derived mean).",
            "F1 of called cells (IQR rule, mean)": "Mean F1 of the called cells against the CD8 labels (derived mean).",
            "CD8 prevalence": "CD8 share of cells."}
# Part F: FiRE paired differences. The stored file compares FiRE on BMI-scVI with each other input, so "a" is always
# BMI-scVI (columns mean_bmi, n_seeds_bmi_higher)
ff = pd.read_csv(P.out("pbmc_neighbourhoods") / "fire_paired_differences.csv").sort_values(["retention", "comparison", "metric"], ascending=[False, True, True])
s3f = pd.DataFrame({"CD8 retained (%)": (ff.retention * 100).round(0).astype(int),
                    "Input a": ff.comparison.str.split("-").str[0].map(FARM), "Input b": ff.comparison.str.split("-").str[1].map(FARM),
                    "Metric": ff.metric.map({"F_PRAUC": "PR-AUC", "F_IQR_F1": "F1 of called cells (IQR rule)"}),
                    "Mean a": ff.mean_bmi, "Mean b": ff.mean_other, "Difference a - b": ff.mean_diff,
                    "95% CI low (paired bootstrap)": ff.boot_lo, "95% CI high (paired bootstrap)": ff.boot_hi,
                    "Seeds with a higher": ff.n_seeds_bmi_higher})
S3F_COLS = {"Input a": "FiRE input a.", "Input b": "FiRE input b.", "Seeds with a higher": "Replicates in which a is higher."}
# Part G: fixed text
s3g = pd.DataFrame([{"Detector": "CellSIUS (subpopulation detector run on each representation's clusters)",
                     "Status": "not available",
                     "Note": "No CellSIUS result exists for the downstream task as reported here (genes selected on "
                             "the thinned training half of each draw)."}])
S3G_COLS = {"Detector": "Method.", "Status": "Availability.", "Note": "Detail."}
TABLES.append(dict(
    id="R1", title="PBMC thinning benchmark: all representations, retention levels and resolutions",
    legend="CD8 T cells were thinned in one half of the PBMC cells (5 thinning draws x 5 training seeds per level). "
           "Parts A-B: downstream task with highly variable genes selected on the thinned training half of each "
           "draw: CD8-matched cluster recovery and held-out marker recovery for every representation, including MSE "
           "and Pearson graphs at matched degree and with 32 nearest neighbours, at Leiden resolutions 0.5, 1.0 "
           "(primary) and 1.5, with paired differences. Parts C-D: neighbourhood metrics in each 10-dimensional space "
           "(5 training seeds, one draw per level; genes selected once on all cells, as this benchmark has no "
           "held-out half). Parts E-F: the rare-cell detector FiRE. Part G: CellSIUS.",
    parts=[dict(key="A_downstream_by_arm", title="Part A. Downstream task: values per representation", df=s3a, cols=S3A_COLS),
           dict(key="B_downstream_paired", title="Part B. Downstream task: paired differences", df=s3b, cols=S3B_COLS),
           dict(key="C_neighbourhood_by_method", title="Part C. Neighbourhood metrics per representation", df=s3c, cols=S3C_COLS),
           dict(key="D_neighbourhood_paired", title="Part D. Neighbourhood metrics: paired differences", df=s3d, cols=S3D_COLS),
           dict(key="E_fire_by_input", title="Part E. FiRE: values per input", df=s3e, cols=S3E_COLS),
           dict(key="F_fire_paired", title="Part F. FiRE: paired differences", df=s3f, cols=S3F_COLS),
           dict(key="G_cellsius", title="Part G. CellSIUS", df=s3g, cols=S3G_COLS)]))

# ================================================================================================================
# Master boundary table (Fig. 11 values; Result table R3)
# One row per annotated boundary, selected and renamed from evidence_table/master_table.csv (written by
# evidence_table/build_table.py; that script's master_table_columns.csv names the source file of every column).
# Column groups and their master_table prefixes: identity and interface test (g1_*), third-state flags of the sets
# used for selection and replication (bt_flag_*), localization (loc_*), recurrence in an independent unit (e3_*,
# parsed from the scorecard text), held-out genes (ho_*), the held-out bell-gene call (sc_heldout_genes),
# boundary-level test with the BH over the 23 boundaries (bt_*), doublet model (dbl_*), WOT same-day fate (wot_A1_*)
# and the WOT classifier with every step inside the cross-validation (wot_nclf_*).
# Rows follow Fig. 11: category, then atlas, then the order of the 27 boundaries in gate1_calibration.
# ================================================================================================================
mt = pd.read_csv(P.out("evidence_table") / "master_table.csv")
CAT_ORDER = ["localized interface", "broad overlap zone", "no interface"]
ATL_ORDER = ["WOT serum", "WOT 2i", "Gastrulation", "Pancreas E15.5", "Pancreas E14.5", "Kidney"]
mt["ci"] = mt.category.map(CAT_ORDER.index)
mt["ai"] = mt.atlas.map(ATL_ORDER.index)
mt["ri"] = np.arange(len(mt))
mt = mt.sort_values(["ci", "ai", "ri"]).reset_index(drop=True)
ATL_LABEL = {"WOT serum": "WOT serum", "WOT 2i": "WOT 2i/LIF", "Gastrulation": "Gastrulation",
             "Pancreas E15.5": "Pancreas E15.5", "Pancreas E14.5": "Pancreas E14.5", "Kidney": "Kidney"}


def blabel(a, b):
    """Boundary label 'A–B' in Fig. 11 naming (the WOT state IPS is written iPSC)."""
    return f"{a}–{b}".replace("IPS", "iPSC")


# Held-out design text per atlas (the "Held-out design" column); E15.5 boundaries outside the E15.5 -> E14.5
# replication have only the count split
HO_DESIGN = {
    "Pancreas E15.5": "discovery genes from E15.5 (full depth) replicated at E14.5 in gateway cells reselected on a "
                      "representation retrained without them; count split within E15.5 also tested",
    "Pancreas E15.5 (no E14.5 pair)": "count split within E15.5 (selection on the training part, tests on the test part)",
    "Pancreas E14.5": "replication unit for the E15.5 discovery genes; count split within E14.5 also tested",
    "Gastrulation": "embryo-pool split within stage: discovery genes from 14 discovery pools, replicated in 10 held-out pools "
                    "(gene-excluded replication set)",
    "Kidney": "animal split within time point: discovery genes from replicates 2-3, replicated in the replicate-1 animals "
              "(gene-excluded replication set)",
    "WOT serum": "count split within condition", "WOT 2i": "count split within condition",
}
UNIT = {"E14.5": "Pancreas E14.5", "E15.5": "Pancreas E15.5", "confirmation pools": "held-out embryo pools",
        "confirmation animals": "held-out animals", "WOT 2i": "WOT 2i/LIF", "WOT serum": "WOT serum",
        "no independent unit": "none available"}
BH_STATUS = {"tested (999 nulls)": "tested (999 null sets)"}
rows = []
for _, r in mt.iterrows():
    g1 = bool(r.g1_pass)
    fam = str(r.bt_in_family) == "True"
    # gateway cells and J_AB in the independent unit, parsed from the scorecard text (first match: for pancreas the
    # full-gene set of the other stage, not the gene-excluded replication set quoted after it)
    det = str(r.e3_detail) if pd.notna(r.e3_detail) else ""
    mm = re.search(r"([\d,]+) gateway cells, J=([\d.]+)", det)
    hk = r.atlas
    if r.atlas == "Pancreas E15.5" and pd.isna(r.ho_frozen_bell):
        hk = "Pancreas E15.5 (no E14.5 pair)"
    # discovery/replication columns are left empty for WOT: its held-out genes are the count-split calls (the
    # serum -> 2i/LIF replication stored in the master table is not reported here)
    is_wot_serum = r.atlas == "WOT serum"
    frozen_ok = (not is_wot_serum) and r.atlas != "WOT 2i"
    # entry into the boundary-level FDR family: the master table's status text, reworded
    bh = r.bt_bh_status if pd.notna(r.bt_bh_status) else None
    if bh is not None:
        bh = BH_STATUS.get(bh, bh)
        if bh.startswith("untestable"):
            bh = ("not testable (the interface test fails in the discovery animals); entered at p = 1" if r.pair_short == "PTS2–NewPT1"
                  else "not testable (no depth-matched null set could be drawn); entered at p = 1")
        bh = bh.replace("resolution-limited (n_null = 10): enters primary BH with p = 1",
                        "resolution-limited (10 depth-matched null sets); entered at p = 1")
    rows.append({
        "Category": r.category, "Atlas": ATL_LABEL[r.atlas], "Boundary": blabel(r.pair_short.split("–")[0], "–".join(r.pair_short.split("–")[1:])),
        "State A": r.a, "State B": r.b, "Cells A": r.n_A, "Cells B": r.n_B,
        "Interface test passes": yn(r.g1_pass), "Balanced coherence J_AB": r.g1_J, "Contact set |C|": r.g1_n_contact,
        "Gateway cells (full-depth set)": r.g1_n_gateway,
        "Third-state flag, full data (F)": yn(r.g1_third_state) if g1 else None,
        "Third-state flag, selection set (S)": yn(r.bt_flag_selection_set) if g1 else None,
        "Third-state flag, replication-unit set (C)": yn(r.bt_flag_confirmation_set) if g1 else None,
        "Contact ratio |C|/min(n_A, n_B)": r.loc_contact_ratio if g1 else None,
        "Localization p": r.loc_p if g1 else None, "Localization q": r.loc_p_BH if g1 else None,
        "Localized (q <= 0.05)": yn(r.loc_localized) if g1 else None,
        "Independent unit": UNIT.get(r.e3_unit, r.e3_unit) if g1 else None,
        "Interface test in independent unit": (r.e3_result if g1 else None),
        "Gateway cells in independent unit": int(mm.group(1).replace(",", "")) if mm else None,
        "J_AB in independent unit": float(mm.group(2)) if mm else None,
        "Held-out design": HO_DESIGN[hk] if g1 else None,
        "Count-split bell calls": r.ho_split_bell, "Count-split valley calls": r.ho_split_valley,
        "Discovery bell genes": r.ho_frozen_bell if frozen_ok else None,
        "Discovery valley genes": r.ho_frozen_valley if frozen_ok else None,
        "Replicated bell genes": r.ho_confirmed_bell if frozen_ok else None,
        "Replicated valley genes": r.ho_confirmed_valley if frozen_ok else None,
        "Bell replication rate": r.ho_rate_bell if frozen_ok else None,
        "Bell rate 95% CI low (Wilson)": r.ho_rate_bell_lo if frozen_ok else None,
        "Bell rate 95% CI high (Wilson)": r.ho_rate_bell_hi if frozen_ok else None,
        "Matched-null 99th percentile (bell)": r.ho_null_q99_bell if frozen_ok else None,
        "p vs matched null (bell)": r.ho_p_vs_null_bell if frozen_ok else None,
        "Bell rate above matched-null 99th percentile": yn(r.ho_pass_P) if (frozen_ok and pd.notna(r.ho_rate_bell)) else None,
        "Held-out bell gene above both flanks": (None if r.sc_heldout_genes == "not testable" else r.sc_heldout_genes.replace("pass", "yes").replace("fail", "no")),
        "In the boundary-test family (m = 23)": yn(fam),
        "Boundary statistic T (observed)": r.bt_T_obs if fam else None,
        "Held-out gene calls (glmGamPoi)": r.bt_T_glm if fam else None,
        "Null sets drawn": r.bt_n_null if fam else None,
        "Boundary p (raw)": r.bt_p_raw if fam else None,
        "Null T 95th percentile": r.bt_null_q95 if fam else None,
        "Entry into the FDR family": bh,
        "p entered": r.bt_p_for_BH if fam else None,
        "Boundary q (BH, m = 23)": r.bt_q_BH23 if fam else None,
        "q <= 0.05": yn(r.bt_sig_BH23) if fam else None,
        "Boundary q (BH over the 20 testable members)": r.bt_q_BH20_sens if fam else None,
        "Named program": yn(r.bt_named_program) if fam else None,
        "Doublet model: cells fitted": r.dbl_n_set if g1 else None,
        "Doublet model: ML A+B doublet fraction": r.dbl_f_hat if g1 else None,
        "Doublet upper limit (one-sided 95%)": r.dbl_fU if g1 else None,
        "Doublet limit coverage, minimum over spike-ins": r.dbl_cov_min if g1 else None,
        "Coverage check met (limit rounded outward)": yn(r.dbl_validated) if g1 else None,
        "Coverage check met (limit at the inward grid point)": yn(r.dbl_validated_inward) if g1 else None,
        "WOT same-day fate log OR": r.wot_A1_logOR, "WOT fate log OR 95% CI low": r.wot_A1_lo,
        "WOT fate log OR 95% CI high": r.wot_A1_hi,
        "WOT held-out classifier AUROC": r.wot_nclf_auroc, "WOT held-out classifier AUPRC": r.wot_nclf_auprc,
        "WOT classifier null AUROC 95th percentile": r.wot_nclf_null_auroc_q95, "WOT classifier p": r.wot_nclf_p,
    })
s4 = pd.DataFrame(rows)
S4_COLS = {
    "Category": "localized interface (interface test passes and localization q <= 0.05); broad overlap zone (interface test passes, not localized); no interface (interface test fails).",
    "Atlas": "Dataset.", "Boundary": "Annotated pair A-B (Fig. 11 naming).", "State A": "Label of state A in the annotation.",
    "State B": "Label of state B.", "Cells A": "Cells labelled A.", "Cells B": "Cells labelled B.",
    "Interface test passes": "Interface test with the fixed thresholds of Table R4 on the full-depth representation.",
    "Balanced coherence J_AB": "rho_A + rho_B - 1.", "Contact set |C|": "Cells with at least m neighbours from each state.",
    "Gateway cells (full-depth set)": "Cells in contact components surviving the interface test.",
    "Third-state flag, full data (F)": "More than 20% of a component carries a third label (full-depth set).",
    "Third-state flag, selection set (S)": "Same flag for the set used for selection (count-split training part or discovery unit).",
    "Third-state flag, replication-unit set (C)": "Same flag for the replication-unit set (held-out unit designs).",
    "Contact ratio |C|/min(n_A, n_B)": "Contact-set size relative to the smaller state.",
    "Localization p": "Lower-tail permutation p against 999 subcluster relabelings.",
    "Localization q": "Benjamini-Hochberg over the 23 boundaries that pass the interface test.",
    "Localized (q <= 0.05)": "Localization call.",
    "Independent unit": "Independent biological unit in which the interface test was rerun.",
    "Interface test in independent unit": "pass; or not testable (no independent unit).",
    "Gateway cells in independent unit": "Gateway cells in that unit: WOT, the full-depth set of the other condition; pancreas, "
                                         "the full-depth set of the other stage (full-gene representation); gastrulation and "
                                         "kidney, the gene-excluded replication set in the held-out pools or animals.",
    "J_AB in independent unit": "Balanced coherence in that unit.",
    "Held-out design": "How genes were selected and tested on held-out counts.",
    "Count-split bell calls": "Bell genes called on the test part of a count split (glmGamPoi).",
    "Count-split valley calls": "Valley genes called on the test part.",
    "Discovery bell genes": "Bell genes called in the discovery unit (K).", "Discovery valley genes": "Valley genes called in the discovery unit.",
    "Replicated bell genes": "Discovery bell genes replicated in the replication unit (one-sided, BH over the discovery list, q < 0.1).",
    "Replicated valley genes": "Discovery valley genes replicated.",
    "Bell replication rate": "Replicated / discovery bell genes.",
    "Bell rate 95% CI low (Wilson)": "Wilson interval treating genes as independent.", "Bell rate 95% CI high (Wilson)": "As above.",
    "Matched-null 99th percentile (bell)": "99th percentile of the rate for 1,000 expression-matched gene sets tested the same way.",
    "p vs matched null (bell)": "Empirical p of the rate against the matched null.",
    "Bell rate above matched-null 99th percentile": "Fig. 11 dagger when 'no'.",
    "Held-out bell gene above both flanks": "At least one bell gene on held-out counts (replicated discovery gene or count-split call).",
    "In the boundary-test family (m = 23)": "Boundary passes the interface test and enters the family-wide FDR control.",
    "Boundary statistic T (observed)": "Bell + valley calls by the score statistic (count split) or replicated discovery genes (held-out unit), computed identically for the null sets.",
    "Held-out gene calls (glmGamPoi)": "Bell + valley calls by glmGamPoi on held-out counts (count split) or glmGamPoi-replicated discovery genes (held-out unit).",
    "Null sets drawn": "Depth-matched pseudo-boundaries passed through the same pipeline.",
    "Boundary p (raw)": "(1 + #null T >= observed T)/(1 + null sets).", "Null T 95th percentile": "Of the null sets.",
    "Entry into the FDR family": "How the boundary enters the Benjamini-Hochberg procedure.",
    "p entered": "p used in the procedure (members without a valid null budget enter at p = 1).",
    "Boundary q (BH, m = 23)": "Benjamini-Hochberg q across the 23 boundaries (primary).",
    "q <= 0.05": "Significant boundary-level program.",
    "Boundary q (BH over the 20 testable members)": "Sensitivity analysis without the three members entered at p = 1.",
    "Named program": "q <= 0.05 and at least one held-out glmGamPoi gene call.",
    "Doublet model: cells fitted": "Gateway cells fitted by the summed-doublet model.",
    "Doublet model: ML A+B doublet fraction": "Maximum-likelihood fraction compatible with summed A+B doublets.",
    "Doublet upper limit (one-sided 95%)": "Upper limit on the summed A+B doublet fraction (0.01 grid, rounded outward).",
    "Doublet limit coverage, minimum over spike-ins": "Minimum coverage of the limit over doublet spike-ins of 0, 5, 10 and 20%.",
    "Coverage check met (limit rounded outward)": "Coverage at least 0.90 at every spike-in level (reported limit).",
    "Coverage check met (limit at the inward grid point)": "Same check for the limit taken at the inward grid point.",
    "WOT same-day fate log OR": "Mantel-Haenszel log odds ratio of top-decile F_iPSC within day, gateway cells vs same-library MET cells matched on phase and depth (full-depth set).",
    "WOT fate log OR 95% CI low": "Day-stratified bootstrap.", "WOT fate log OR 95% CI high": "As above.",
    "WOT held-out classifier AUROC": "20-gene classifier with every step fitted inside the 5-fold cross-validation training folds; features from the count-split test part.",
    "WOT held-out classifier AUPRC": "Area under the precision-recall curve.",
    "WOT classifier null AUROC 95th percentile": "Of 100 size-matched pseudo-boundary sets run through the same procedure.",
    "WOT classifier p": "(1 + #null >= observed)/101.",
}
TABLES.append(dict(
    id="R3", title="Evidence profile for the 27 boundaries",
    legend="One row per annotated boundary; the values behind Fig. 11. Rows are ordered as in Fig. 11 (8 localized "
           "interfaces, 15 broad overlap zones, 4 pairs with no interface). The boundary-level test controls the "
           "false discovery rate across the 23 boundaries that pass the interface test; three kidney members could not be tested "
           "against a full null budget and enter at p = 1. For pancreas E14.5 the discovery and replicated genes are the "
           "E15.5 discovery bell genes replicated at E14.5 (same values as the E15.5 rows). The pancreas recurrence counts "
           "(gateway cells in the independent unit) are on the full-gene E14.5 representation; the gene-excluded E14.5 "
           "replication sets used for the gene tests have 224, 180 and 219 cells at hub entry, the alpha exit and the beta "
           "exit (data/frozen/README.md). For WOT, the held-out genes are the "
           "count-split calls (gene lists in Table R2). Empty cells: not applicable.",
    parts=[dict(key="A_boundaries", title="Boundaries", df=s4, cols=S4_COLS)]))

# ================================================================================================================
# Held-out gene lists (Result table R2)
# Part A: replication of discovery lists in an independent unit (pancreas E15.5 -> E14.5, gastrulation embryo pools,
#   kidney animals), one row per boundary and list (bell, valley, all).
# Part B: count-split call counts (WOT library and sequencing-channel models, pancreas E15.5 and E14.5).
# Part C: coherence of held-out lists (gastrulation discovery lists in the replication pools; serum lists in 2i/LIF).
# Part D: NumPy negative-binomial GLM of the WOT classifier against glmGamPoi on the same cells.
# Part E: curated regulators at the three focal gastrulation boundaries.
# Part F: every gene called or tested, with effect sizes and replication.
# Part F's gene list is assembled before Part E because Part F carries a curated-regulator flag from Part E's list.
# ================================================================================================================
GAST = {"APS_DE": ("Anterior Primitive Streak", "Def. endoderm"), "PAR_SOM": ("Paraxial mesoderm", "Somitic mesoderm"),
        "FMH_NC": ("Forebrain-Midbrain-Hindbrain", "Neural crest"), "HAE_MIX": ("Haematoendothelial progenitors", "Mixed mesoderm")}
G1 = "glmGamPoi; gateway vs each flank"

# ---- Part A: replication summaries (short column keys here, renamed to the table's column names below)
# pancreas E15.5 discovery genes replicated at E14.5 (nulls_and_fate/atlas_nulls/pancreas_rep.py)
rows = []
pr = pd.read_csv(P.out("heldout/atlases") / "pancreas_e15_to_e14/gate2_tmm_groups/replication_e15_to_e14.csv")
for _, r in pr.iterrows():
    a, b = r.pair.split("|")
    rows.append(dict(Atlas="Pancreas E15.5 to E14.5", Boundary=f"{a}–{b}", Discovery="E15.5 (full depth)", Confirmation="E14.5 (gene-excluded replication set)",
                     Genes=r.family, K=r.K, Kt=r.K_testable, conf=r.confirmed, rate=r.rate, lo=r.ci_lo, hi=r.ci_hi,
                     nm=r.null_mean, q99=r.null_q99, pn=r.p_vs_null, above=r.above_null_q99, flag=None, note=None))
# gastrulation (heldout/gastrulation/): one stored row per boundary with bell, valley and all-gene columns; the
# matched null is stored for bell and all genes only, and "above the null" is computed here as rate > null q99
gr = pd.read_csv(P.out("heldout/gastrulation") / "out/run_offset_tmm_groups/replication.csv")
for _, r in gr.iterrows():
    a, b = GAST[r.boundary]
    base = dict(Atlas="Gastrulation", Boundary=f"{a}–{b}", Discovery="14 discovery embryo pools",
                Confirmation="10 held-out embryo pools (gene-excluded replication set)", flag=None, note=None)
    rows.append({**base, "Genes": "bell", "K": r.K_bell, "Kt": None, "conf": r.confirmed_bell, "rate": r.rate_bell,
                 "lo": r.rate_bell_lo, "hi": r.rate_bell_hi, "nm": r.null_bell_mean, "q99": r.null_bell_q99,
                 "pn": r.null_bell_p, "above": r.rate_bell > r.null_bell_q99})
    if r.K_valley > 0:
        rows.append({**base, "Genes": "valley", "K": r.K_valley, "Kt": None, "conf": r.confirmed_valley, "rate": r.rate_valley,
                     "lo": None, "hi": None, "nm": None, "q99": None, "pn": None, "above": None})
    rows.append({**base, "Genes": "all", "K": r.K, "Kt": r.frozen_tested_in_conf, "conf": r.confirmed_bell + r.confirmed_valley,
                 "rate": r.rate_all, "lo": r.rate_all_lo, "hi": r.rate_all_hi, "nm": r.null_all_mean, "q99": r.null_all_q99,
                 "pn": r.null_all_p, "above": r.rate_all > r.null_all_q99})
# kidney (nulls_and_fate/atlas_nulls/kidney_tables.py): empty bell/valley lists are dropped, the "all" row is kept;
# PTS2–NewPT1 has no discovery list and is added as a fixed row (interface test fails in the discovery animals)
kr = pd.read_csv(P.out("heldout/atlases") / "kidney/replication_kidney_strict.csv")
for _, r in kr.iterrows():
    a, b = r.pair.split("|")
    if r.K == 0 and r.family != "all":
        continue
    rows.append(dict(Atlas="Kidney", Boundary=f"{a}–{b}", Discovery="replicates 2-3 of each time point (12 animals)",
                     Confirmation="replicate-1 animals (6; gene-excluded replication set)", Genes=r.family, K=r.K,
                     Kt=r.K_testable, conf=r.confirmed, rate=r.rate, lo=r.ci_lo, hi=r.ci_hi, nm=r.null_mean, q99=r.null_q99,
                     pn=r.p_vs_null, above=r.above_null_q99, flag=r.third_state_flag,
                     note="no glmGamPoi bell or valley call in the discovery animals" if r.K == 0 else None))
rows.append(dict(Atlas="Kidney", Boundary="PTS2–NewPT1", Discovery="replicates 2-3 of each time point (12 animals)",
                 Confirmation="replicate-1 animals (6)", Genes="all", K=None, Kt=None, conf=None, rate=None, lo=None, hi=None,
                 nm=None, q99=None, pn=None, above=None, flag=True,
                 note="no discovery list: the interface test fails in the discovery animals (J_AB = 0.482)"))
s5a = pd.DataFrame(rows)
s5a["above"] = s5a["above"].map(lambda v: yn(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else None)
s5a["flag"] = s5a["flag"].map(lambda v: yn(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else None)
s5a = s5a.rename(columns={"Discovery": "Discovery unit", "Confirmation": "Replication unit", "Genes": "Discovery list",
                          "K": "Discovery genes (K)", "Kt": "Discovery genes testable in replication unit",
                          "conf": "Replicated (q < 0.1)", "rate": "Replication rate", "lo": "95% CI low (Wilson)",
                          "hi": "95% CI high (Wilson)", "nm": "Matched-null mean rate", "q99": "Matched-null 99th percentile",
                          "pn": "p vs matched null", "above": "Rate above matched-null 99th percentile",
                          "flag": "Third-state flag (full data)", "note": "Note"})
S5A_COLS = {"Discovery list": "bell, valley, or all discovery genes of the boundary.",
            "Discovery genes (K)": "Genes called in the discovery unit (glmGamPoi calls).",
            "Discovery genes testable in replication unit": "Discovery genes passing the detection filter in the replication unit (untested genes count as not replicated).",
            "Replicated (q < 0.1)": "One-sided test in the discovery direction against both flanks, Benjamini-Hochberg over the discovery list.",
            "Replication rate": "Replicated / K.", "95% CI low (Wilson)": "Wilson interval (genes treated as independent).",
            "95% CI high (Wilson)": "As above.", "Matched-null mean rate": "Mean rate of 1,000 expression-matched gene sets tested the same way.",
            "Matched-null 99th percentile": "99th percentile of the matched-null rates.", "p vs matched null": "Empirical p.",
            "Rate above matched-null 99th percentile": "Replication criterion.", "Third-state flag (full data)": "Kidney only (see Table R3 for all boundaries).",
            "Discovery unit": "Where discovery genes were called.", "Replication unit": "Where discovery genes were tested."}

# ---- Part B: count-split summaries. WOT: call counts from the stored gene tables (heldout/wot/, batch = library;
# robustness/labels/gate2.py, batch = sequencing channel as in Fig. 4a); the training-part set sizes 81 (serum) and
# 423 (2i/LIF) are fixed values. Pancreas: testfold_genetest_summary.csv (nulls_and_fate/atlas_nulls/pancreas_split.py).
rows = []
for cond, lab, f in (("serum", "WOT serum", "v2_serum_genes_glmgampoi_tmm_groups.csv.gz"),
                     ("2i", "WOT 2i/LIF", "v2_2i_genes_glmgampoi_tmm_groups.csv.gz")):
    d = pd.read_csv(P.out("heldout/wot") / "out" / f)
    rows.append({"Atlas": lab, "Boundary": "MET–iPSC", "Batch covariate": "library (day x medium x channel)",
                 "Gateway cells (training part)": 81 if cond == "serum" else 423, "Genes tested": len(d),
                 "Bell calls": int(d.bell.sum()), "Valley calls": int(d.valley.sum())})
d = pd.read_csv(P.out("labels") / "gate2/wot_MET_IPS__none__table.csv")
rows.append({"Atlas": "WOT serum", "Boundary": "MET–iPSC", "Batch covariate": "sequencing channel (C1/C2); Fig. 4a",
             "Gateway cells (training part)": 81, "Genes tested": len(d), "Bell calls": int(d.bell.sum()),
             "Valley calls": int(d.valley.sum())})
for ds, lab in (("pancreas", "Pancreas E15.5"), ("pancreas_e14", "Pancreas E14.5")):
    s = pd.read_csv(P.out("nulls/atlases") / f"pancreas/{ds}/gate2_tmm_groups/testfold_genetest_summary.csv")
    for _, r in s.iterrows():
        a, b = r.pair.split("|")
        rows.append({"Atlas": lab, "Boundary": f"{a}–{b}", "Batch covariate": "none (single sample)",
                     "Gateway cells (training part)": r.n_gateway, "Genes tested": r.n_tested,
                     "Bell calls": r.n_bell, "Valley calls": r.n_valley})
s5b = pd.DataFrame(rows)
S5B_COLS = {"Batch covariate": "Batch term of the gene-test model (with S and G2M scores and the group TMM offset).",
            "Gateway cells (training part)": "Gateway set selected on the training part of the count split.",
            "Genes tested": "Genes passing the detection filter on the test part.",
            "Bell calls": "Higher in gateway cells than in both flanks (q < 0.05, |log2 FC| >= 0.5 against each flank).",
            "Valley calls": "Lower in gateway cells than in both flanks."}

# ---- Part C: coherence. Gastrulation from coherence.csv (heldout/gastrulation/); WOT from the 2i/LIF coherence.json
# of heldout/wot/run_ii.py, whose keys are "<route>|<offset>|<list>|<with/without>_covariates" (non-dict entries are
# run metadata). The offset is taken from the key: run_ii.py passes the chosen offset to the residual model in the
# log_L covariate column, so the "offset" field stored inside each entry reads logL for both keys.
rows = []
co = pd.read_csv(P.out("heldout/gastrulation") / "out/run_offset_tmm_groups/coherence.csv")
for _, r in co.iterrows():
    a, b = GAST[r.boundary]
    rows.append({"Atlas": "Gastrulation", "Boundary": f"{a}–{b}", "Gene list": f"discovery {r.list} genes",
                 "Cells": "held-out gateway cells (replication pools)", "Gateway cells": r.n_cells,
                 "Genes": r.n_genes, "Genes tested": r.n_genes_tested, "Covariates": "S, G2M, sample" if r.with_covariates else "none",
                 "Offset": "deconvolution size factors", "Observed mean residual correlation": r.observed,
                 "Null mean": r.null_mean, "Null 95th percentile": r.null_q95, "p (1,000 matched gene sets)": r.p})
cj = json.load(open(P.out("heldout/wot") / "out/ii_tmm_groups/coherence.json"))
for k, v in cj.items():
    if not isinstance(v, dict):
        continue
    _, off, lst, cov = k.split("|")
    rows.append({"Atlas": "WOT 2i/LIF", "Boundary": "MET–iPSC", "Gene list": f"{lst} genes called on the serum count split",
                 "Cells": "2i/LIF gateway cells (selected on a representation retrained without the serum genes)",
                 "Gateway cells": v["n_cells"], "Genes": v["n_frozen"], "Genes tested": v["n_frozen_tested"],
                 "Covariates": "S, G2M, library" if cov == "with_covariates" else "none",
                 "Offset": "deconvolution size factors" if off == "deconvolution" else "log library size",
                 "Observed mean residual correlation": v["observed"], "Null mean": None,
                 "Null 95th percentile": v["null_q95"], "p (1,000 matched gene sets)": v["p"]})
s5c = pd.DataFrame(rows)
S5C_COLS = {"Gene list": "Genes whose co-variation was tested.", "Cells": "Cells in which co-variation was measured.",
            "Observed mean residual correlation": "Mean pairwise correlation of negative-binomial Pearson residuals.",
            "Null mean": "Mean over 1,000 gene sets matched on mean-expression and detection deciles.",
            "Null 95th percentile": "Of the matched gene sets.", "p (1,000 matched gene sets)": "One-sided empirical p (minimum 0.001).",
            "Offset": "Normalization offset of the residual model.", "Covariates": "Covariates of the residual model."}

# ---- Part D: NumPy NB GLM vs glmGamPoi, one row per WOT condition (d1_<condition>.json of
# heldout/wot_classifier/nested.py)
rows = []
for cond, lab in (("serum", "WOT serum"), ("2i", "WOT 2i/LIF")):
    d = json.load(open(P.out("heldout/wot_classifier") / f"out/d1_{cond}.json"))
    rows.append({"Condition": lab, "Cells": "all fitted cells of the count-split test part", "Genes": d["n_genes"],
                 "Genes with mean >= 0.1 UMI": d["n_genes_mean_ge_0.1"],
                 "Overdispersion Spearman (genes >= 0.1 UMI)": d["phi_spearman_mean_ge_0.1"],
                 "Overdispersion Spearman (all genes)": d["phi_spearman_all"],
                 "Median |log ratio| of overdispersion (genes >= 0.1 UMI)": d["phi_median_abs_log_ratio_mean_ge_0.1"],
                 "S effect Pearson (genes >= 0.1 UMI)": d["gamma_S_pearson_mean_ge_0.1"],
                 "G2M effect Pearson (genes >= 0.1 UMI)": d["gamma_G2M_pearson_mean_ge_0.1"],
                 "Batch effects Pearson (genes >= 0.1 UMI)": d["gamma_batch_pearson_mean_ge_0.1_finite"],
                 "Score test -log10 p vs A flank, Spearman (all genes)": d["score_p_A_spearman_neglog10"],
                 "Score test -log10 p vs B flank, Spearman (all genes)": d["score_p_B_spearman_neglog10"],
                 "Score test -log10 p vs B flank, Spearman (genes >= 0.1 UMI)": d["score_p_B_spearman_neglog10_mean_ge_0.1"],
                 "Top-10 bell genes shared": d["top10_p_bell_overlap"], "Top-50 bell genes shared": d["top50_p_bell_overlap"],
                 "Top-10 valley genes shared": d["top10_p_valley_overlap"], "Top-50 valley genes shared": d["top50_p_valley_overlap"],
                 "Score-test bell calls (glmGamPoi / NumPy)": f"{d['n_bell_glmGamPoi']} / {d['n_bell_numpy']}",
                 "Score-test valley calls (glmGamPoi / NumPy)": f"{d['n_valley_glmGamPoi']} / {d['n_valley_numpy']}",
                 "Acceptance criteria met": f"{sum(d['acceptance'].values())} of {len(d['acceptance'])}"})
s5d = pd.DataFrame(rows)
S5D_COLS = {"Acceptance criteria met": "Criteria fixed before the classifier runs: overdispersion Spearman >= 0.95; S and G2M effect r >= 0.9; score-test -log10 p Spearman >= 0.98 against each flank (serum misses the last, 0.971, because of genes below 0.1 UMI).",
            "Overdispersion Spearman (genes >= 0.1 UMI)": "Rank agreement of the NumPy and glmGamPoi overdispersion estimates on the same cells and model."}

# ---- Part F (gene lists) built before Part E so that curated flags can be joined
# GL collects one dict per gene and list: sel_* = test in which the gene was called (count-split test part or
# discovery unit); conf_*, p_conf, q_dir, q_all, confirmed = test in the replication unit (held-out designs only).
GL = []


def add_rows(df, **const):
    """Append every row of ``df`` to GL with the constant columns ``const`` (not called below)."""
    for _, r in df.iterrows():
        GL.append({**const, **r.to_dict()})


# WOT count-split lists (library) and the channel-adjusted serum list
for cond, lab, f, bc in (("serum", "WOT serum", P.out("heldout/wot") / "out/v2_serum_genes_glmgampoi_tmm_groups.csv.gz", "library"),
                         ("2i", "WOT 2i/LIF", P.out("heldout/wot") / "out/v2_2i_genes_glmgampoi_tmm_groups.csv.gz", "library"),
                         ("serum", "WOT serum", P.out("labels") / "gate2/wot_MET_IPS__none__table.csv", "channel")):
    d = pd.read_csv(f)
    d = d[d.bell | d.valley]
    for _, r in d.iterrows():
        dirn = "bell" if r.bell else "valley"
        GL.append({"Atlas": lab, "Boundary": "MET–iPSC",
                   "Design": "count split, test part; batch = " + ("library" if bc == "library" else "sequencing channel (Fig. 4a)"),
                   "Direction": dirn, "Gene": r.gene, "sel_lfcA": r.lfc_A, "sel_lfcB": r.lfc_B,
                   "sel_q": r.q_bell if dirn == "bell" else r.q_valley})
# pancreas count-split lists (calls of both stages in one stored file)
pc = pd.read_csv(P.out("nulls/atlases") / "pancreas/gene_calls_testfold_tmm_groups.csv")
for _, r in pc.iterrows():
    a, b = r.pair.split("|")
    GL.append({"Atlas": "Pancreas E15.5" if r.dataset == "pancreas" else "Pancreas E14.5", "Boundary": f"{a}–{b}",
               "Design": "count split, test part", "Direction": r.direction, "Gene": r.gene,
               "sel_lfcA": r.lfc_A, "sel_lfcB": r.lfc_B, "sel_q": r.q})
# pancreas E15.5 discovery genes replicated at E14.5, one file per boundary (replication_<A>__<B>_genes.csv, spaces in
# state names written as "_"); the same-direction and all-gene BH calls must agree (asserted)
for f in sorted((P.out("heldout/atlases") / "pancreas_e15_to_e14/gate2_tmm_groups").glob("replication_*_genes.csv")):
    pair = f.name[len("replication_"):-len("_genes.csv")]
    a, b = pair.split("__")
    a, b = a.replace("_", " "), b.replace("_", " ")
    d = pd.read_csv(f)
    agree = (d.confirmed_family.astype(bool) == d.confirmed_allK.astype(bool)).all()
    assert agree, f
    for _, r in d.iterrows():
        GL.append({"Atlas": "Pancreas E15.5 to E14.5", "Boundary": f"{a}–{b}", "Design": "discovery at E15.5, replicated at E14.5",
                   "Direction": r.direction, "Gene": r.gene, "sel_lfcA": r.lfc_A, "sel_lfcB": r.lfc_B, "sel_q": r.q,
                   "tested": pd.notna(r.p_conf) and not (pd.isna(r.lfc_A_conf) and r.p_conf == 1.0),
                   "conf_lfcA": r.lfc_A_conf, "conf_lfcB": r.lfc_B_conf, "p_conf": r.p_conf,
                   "q_dir": r.q_conf_family, "q_all": r.q_conf_allK, "confirmed": bool(r.confirmed_family)})
# gastrulation: discovery genes (frozen_genes.csv) joined with their replication test (confirmed_<boundary>.csv);
# replication uses BH over all discovery genes of the boundary only
gz = pd.read_csv(P.out("heldout/gastrulation") / "out/run_offset_tmm_groups/frozen_genes.csv")
for bnd, sub in gz.groupby("boundary", sort=False):
    a, b = GAST[bnd]
    cf = pd.read_csv(P.out("heldout/gastrulation") / f"out/run_offset_tmm_groups/confirmation/confirmed_{bnd}.csv").set_index("gene")
    for _, r in sub.iterrows():
        c = cf.loc[r.gene]
        GL.append({"Atlas": "Gastrulation", "Boundary": f"{a}–{b}", "Design": "discovery in discovery pools, replicated in held-out pools",
                   "Direction": r.direction, "Gene": r.gene, "sel_lfcA": r.lfc_A, "sel_lfcB": r.lfc_B, "sel_q": r.q,
                   "tested": bool(c.tested_conf), "conf_lfcA": c.lfc_A_conf, "conf_lfcB": c.lfc_B_conf, "p_conf": c.p_conf,
                   "q_dir": None, "q_all": c.q_conf, "confirmed": bool(c.confirmed), "_bkey": bnd})
# kidney: discovery genes with their replication test in the held-out animals (same-direction and all-gene calls
# must agree, asserted)
kz = pd.read_csv(P.out("heldout/atlases") / "kidney/kidney_frozen_genes_confirmation_strict.csv")
assert (kz.confirmed_family.astype(bool) == kz.confirmed_allK.astype(bool)).all()
for _, r in kz.iterrows():
    a, b = r.pair.split("|")
    GL.append({"Atlas": "Kidney", "Boundary": f"{a}–{b}", "Design": "discovery in discovery animals, replicated in held-out animals",
               "Direction": r.direction, "Gene": r.gene, "sel_lfcA": r.lfc_A, "sel_lfcB": r.lfc_B, "sel_q": r.q,
               "tested": pd.notna(r.lfc_A_conf), "conf_lfcA": r.lfc_A_conf, "conf_lfcB": r.lfc_B_conf, "p_conf": r.p_conf,
               "q_dir": r.q_conf_family, "q_all": r.q_conf_allK, "confirmed": bool(r.confirmed_family)})

# ---- Part E: curated regulators (Fig. 7 set) and the 49 literature-compiled entries
# The literature-compiled list is the dict CURATED_FACTOR_CLASSES in the archived gastrulation helper module
# (read as text and parsed with ast.literal_eval, so the module is not imported); V1KEY maps the boundary codes to its
# keys. NAMED lists the regulators named in the Fig. 7 caption or the Results. The regulator set of the boundary is the
# union of both.
shared = (P.original("analysis/exp/gastrulation/scripts/_shared.py")).read_text()
key = "CURATED_FACTOR_CLASSES: dict[str, dict[str, str]] = "
i0 = shared.index(key) + len(key)
cur = ast.literal_eval(shared[i0:shared.index("\n}\n", i0) + 2])
V1KEY = {"APS_DE": "aps_to_de", "PAR_SOM": "paraxial_to_somitic", "FMH_NC": "brain_to_neural_crest"}
NAMED = {"PAR_SOM": ["Tcf15", "Meox1", "Foxc2", "Dmrt2", "Ripply2", "Pax3", "Fgf18", "Cer1", "Aldh1a2", "Ccnd2"],
         "FMH_NC": ["Wnt1", "Msx1", "Sox9", "Pax3", "Nog", "Wnt3a", "Edn3"], "APS_DE": []}
F8 = P.out("figures") / "panel_sources/fig8_values.csv"  # written by figures/fig8_gastrulation_regulators.py, which reads Part E
f8c = None
if F8.exists():
    f8 = pd.read_csv(F8)
    f8c = f8[(f8.panel == "a-c") & (f8.curated.astype(str) == "True")]
rows = []
n_lit = 0
for bk in ("APS_DE", "PAR_SOM", "FMH_NC"):
    a, b = GAST[bk]
    lit = set(cur.get(V1KEY[bk], {}))
    n_lit += len(lit)
    allg = sorted(lit | set(NAMED[bk]))
    fz = gz[gz.boundary == bk].set_index("gene")
    cf = pd.read_csv(P.out("heldout/gastrulation") / f"out/run_offset_tmm_groups/confirmation/confirmed_{bk}.csv").set_index("gene")
    for gname in allg:
        frozen = gname in fz.index
        rows.append({"Boundary": f"{a}–{b}", "Regulator": gname,
                     "In the literature-compiled list": yn(gname in lit),
                     "Named in Fig. 7 or the Results": yn(gname in NAMED[bk]),
                     "Discovery gene in discovery pools": fz.loc[gname, "direction"] if frozen else "no",
                     "Replicated in held-out pools (q < 0.1)": (yn(bool(cf.loc[gname, "confirmed"])) if frozen else None),
                     "Replication q": (cf.loc[gname, "q_conf"] if frozen else None)})
s5e = pd.DataFrame(rows)
# cross-check with the Fig. 7 source table (fig8_values.csv, written by fig8_gastrulation_regulators.py)
mine = {(bk, gname) for bk in ("APS_DE", "PAR_SOM", "FMH_NC") for gname in (set(cur.get(V1KEY[bk], {})) | set(NAMED[bk]))
        if gname in set(gz[gz.boundary == bk].gene)}
if f8c is not None:  # skipped on a first run, before the Fig. 7 script has written its panel source
    fig8_set = set(zip(f8c.boundary, f8c.gene))
    assert mine == fig8_set, (mine ^ fig8_set)
S5E_COLS = {"Regulator": "Curated regulator of the boundary.",
            "In the literature-compiled list": "Among the 49 boundary-regulator entries compiled from the literature for the three focal boundaries.",
            "Named in Fig. 7 or the Results": "Named in the Fig. 7 caption or the regulator paragraph of the Results.",
            "Discovery gene in discovery pools": "bell, valley, or no (not in discovery list).",
            "Replicated in held-out pools (q < 0.1)": "Replicated in the held-out pools (empty when not in discovery list).",
            "Replication q": "Benjamini-Hochberg q over the discovery list of the boundary."}

# Part F table: curated flag (gastrulation focal boundaries only), order by atlas, boundary, design, direction and
# selection q; log2 fold changes are sign-flipped to gateway over flank
gl = pd.DataFrame(GL)
cur_pairs = {(GAST[bk][0] + "–" + GAST[bk][1], gname) for bk in ("APS_DE", "PAR_SOM", "FMH_NC")
             for gname in (set(cur.get(V1KEY[bk], {})) | set(NAMED[bk]))}
gl["curated"] = [("yes" if (r.Atlas == "Gastrulation" and (r.Boundary, r.Gene) in cur_pairs) else
                  ("no" if r.Atlas == "Gastrulation" and r.Boundary != "Haematoendothelial progenitors–Mixed mesoderm" else None))
                 for r in gl.itertuples()]
ATL_I = {"WOT serum": 0, "WOT 2i/LIF": 1, "Gastrulation": 2, "Pancreas E15.5 to E14.5": 3, "Pancreas E15.5": 4, "Pancreas E14.5": 5, "Kidney": 6}
gl["_ai"] = gl.Atlas.map(ATL_I)
gl["_di"] = gl.Direction.map({"bell": 0, "valley": 1})
gl["_qs"] = gl.sel_q
gl = gl.sort_values(["_ai", "Boundary", "Design", "_di", "_qs"]).reset_index(drop=True)
s5f = pd.DataFrame({
    "Atlas": gl.Atlas, "Boundary": gl.Boundary, "Design": gl.Design, "Direction": gl.Direction, "Gene": gl.Gene,
    "Selection log2 FC vs A": gl.sel_lfcA.map(neg), "Selection log2 FC vs B": gl.sel_lfcB.map(neg), "Selection q": gl.sel_q,
    "Tested in replication unit": gl.get("tested").map(lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else yn(bool(v))),
    "Replication log2 FC vs A": gl.get("conf_lfcA").map(neg), "Replication log2 FC vs B": gl.get("conf_lfcB").map(neg),
    "Replication p (one-sided)": gl.get("p_conf"),
    "Replication q (same-direction list)": gl.get("q_dir"), "Replication q (all discovery genes)": gl.get("q_all"),
    "Replicated (q < 0.1)": gl.get("confirmed").map(lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else yn(bool(v))),
    "Curated regulator": gl.curated})
S5F_COLS = {
    "Design": "count split, test part (WOT, pancreas): genes called on held-out counts of the same cells; discovery ... replicated ...: genes called in a discovery unit and tested in an independent unit on a gene-excluded replication set.",
    "Direction": "bell (higher in gateway cells than in both flanks) or valley (lower than both).",
    "Selection log2 FC vs A": "log2 fold change, gateway over flank A, in the test where the gene was called (count-split test part or discovery unit). Values of +/-10 are the model's bound.",
    "Selection log2 FC vs B": "As above, against flank B.",
    "Selection q": "Benjamini-Hochberg q of the intersection-union test within the boundary (call: q < 0.05 and |log2 FC| >= 0.5 against each flank).",
    "Tested in replication unit": "Gene passed the detection filter in the replication unit (untested genes count as not replicated).",
    "Replication log2 FC vs A": "log2 fold change, gateway over flank A, in the replication unit.",
    "Replication log2 FC vs B": "As above, against flank B.",
    "Replication p (one-sided)": "Intersection-union p in the discovery direction (1 for untested genes).",
    "Replication q (same-direction list)": "Benjamini-Hochberg over the discovery genes of the same direction (pancreas, kidney).",
    "Replication q (all discovery genes)": "Benjamini-Hochberg over all discovery genes of the boundary.",
    "Replicated (q < 0.1)": "Pancreas and kidney: same-direction q (identical calls with the all-gene q); gastrulation: all-gene q.",
    "Curated regulator": "Gastrulation: gene is among the curated regulators of Part E (empty for other boundaries).",
}
TABLES.append(dict(
    id="R2", title="Held-out gene programs: complete lists, replication, coherence and estimator check",
    legend="Part A: replication of discovery gene lists in an independent unit for every pancreas, gastrulation and "
           "kidney boundary, including boundaries without a replicated program or without a discovery list. Part B: "
           "count-split calls for WOT and pancreas. Part C: co-variation of held-out lists within gateway cells "
           "against 1,000 expression-matched gene sets. Part D: the NumPy negative-binomial GLM used inside the "
           "held-out classifier folds, checked against glmGamPoi on all cells. Part E: curated regulators at the "
           "gastrulation focal boundaries. Part F: every gene called or tested, with its effect sizes and replication. "
           "Fold changes are log2 gateway over flank (positive: higher in gateway cells).",
    parts=[dict(key="A_replication_summary", title="Part A. Replication of discovery lists in an independent unit", df=s5a, cols=S5A_COLS),
           dict(key="B_count_split_summary", title="Part B. Count-split calls", df=s5b, cols=S5B_COLS),
           dict(key="C_coherence", title="Part C. Coherence of held-out lists", df=s5c, cols=S5C_COLS),
           dict(key="D_estimator_check", title="Part D. NumPy negative-binomial GLM vs glmGamPoi (all fitted cells)", df=s5d, cols=S5D_COLS),
           dict(key="E_curated_regulators", title="Part E. Curated regulators at the gastrulation focal boundaries", df=s5e, cols=S5E_COLS),
           dict(key="F_gene_lists", title="Part F. Gene lists", df=s5f, cols=S5F_COLS)]))

# ================================================================================================================
# Enrichment (Result table R6)
# From enrichment/enrichment_summary.csv (one row per source table, list and library) and enrichment_all.csv.gz (every
# term test), both written by enrichment/enrich.py. A source is the gene table whose bell or valley list was tested;
# src_meta maps it to (atlas, boundary, design) and drops sources that are not reported (non-strict kidney tables,
# label-sensitivity tables other than the WOT channel-adjusted list, the serum -> 2i/LIF replication table, the WOT
# Neural|IPS table and earlier diagnostics).
# Part A: one row per kept source and list with the number of terms at q < 0.05 per library.
# Part B: every term at q < 0.05 of the kept sources.
# ================================================================================================================
es = pd.read_csv(P.out("enrichment") / "enrichment_summary.csv")
ea = pd.read_csv(P.out("enrichment") / "enrichment_all.csv.gz")
LIB = {"KEGG_2019_Mouse": "KEGG 2019 Mouse", "MSigDB_MH_hallmark": "MSigDB mouse hallmark",
       "MSigDB_M2_Reactome": "MSigDB mouse Reactome", "MSigDB_M5_GOBP": "MSigDB mouse GO biological process"}


def src_meta(s):
    """Map a stored source to (atlas, boundary, design) or None when excluded."""
    if s.startswith("DIAGNOSTIC_v1") or "/kidney/gate2_tmm_groups/" in s or "Neural_IPS" in s:
        return None
    if s.startswith("labels/") and "wot_MET_IPS" not in s:
        return None
    if "ii_tmm_groups/genes_2i_fulldepth" in s:
        return None
    name = s.split("/")[-1].replace(".csv.gz", "").replace(".csv", "")
    if "/kidney/strict/" in s:
        kind, pair = name.split("_genetest_")
        a, b = pair.split("__")
        return ("Kidney", f"{a}–{b}", "replication unit (held-out animals; all genes tested, only discovery genes held out)"
                if kind == "conf" else "discovery unit (discovery list)")
    if "pancreas_e15_to_e14" in s:
        kind, pair = name.split("_genetest_")
        a, b = [x.replace("_", " ") for x in pair.split("__")]
        return (("Pancreas E14.5", f"{a}–{b}", "replication unit (E14.5; all genes tested, only discovery genes held out)")
                if kind == "e14" else ("Pancreas E15.5", f"{a}–{b}", "discovery unit (discovery list)"))
    if "/gastrulation/" in s:
        bk = name.replace("de_", "")
        a, b = GAST[bk]
        return ("Gastrulation", f"{a}–{b}", "replication unit (held-out pools; all genes tested, only discovery genes held out)"
                if "/confirmation/" in s else "discovery unit (discovery list)")
    if "v2_serum_genes" in s:
        return ("WOT serum", "MET–iPSC", "count split, test part; batch = library")
    if "v2_2i_genes" in s:
        return ("WOT 2i/LIF", "MET–iPSC", "count split, test part; batch = library")
    if "wot_MET_IPS" in s:
        return ("WOT serum", "MET–iPSC", "count split, test part; batch = sequencing channel (Fig. 4a,b)")
    if "testfold_genetest" in s:
        pair = name.replace("testfold_genetest_", "")
        a, b = [x.replace("_", " ") for x in pair.split("__")]
        return ("Pancreas E14.5" if "/pancreas_e14/" in s else "Pancreas E15.5", f"{a}–{b}", "count split, test part")
    raise ValueError(s)


es["meta"] = es.source.map(src_meta)
kept = es[es.meta.notna()].copy()
n_src_all, n_src_kept = es.source.nunique(), kept.source.nunique()
rows = []
for (sname, lst), sub in kept.groupby(["source", "list"], sort=False):
    atl, bnd, des = sub.meta.iloc[0]
    rec = {"Atlas": atl, "Boundary": bnd, "Design": des, "List": lst, "Genes in list": int(sub.n_list.iloc[0]),
           "List genes in background": int(sub.n_list_in_bg.iloc[0]), "Background genes": int(sub.N_background.iloc[0])}
    if (sub.status == "tested").any():
        rec["Status"] = "tested"
        tot = 0
        for lk, ll in LIB.items():
            v = sub[sub.library == lk].n_sig_q05
            n = int(v.iloc[0]) if len(v) else 0
            rec[f"Terms q < 0.05: {ll}"] = n
            tot += n
        rec["Terms q < 0.05: all libraries"] = tot
    else:
        rec["Status"] = "not tested (fewer than 5 genes)"
    rows.append(rec)
s6a = pd.DataFrame(rows)
s6a["_ai"] = s6a.Atlas.map({"WOT serum": 0, "WOT 2i/LIF": 1, "Gastrulation": 2, "Pancreas E15.5": 3, "Pancreas E14.5": 4, "Kidney": 5})
s6a = s6a.sort_values(["_ai", "Boundary", "Design", "List"]).drop(columns="_ai").reset_index(drop=True)
sig = ea[(ea.q < 0.05) & ea.source.isin(kept.source.unique())].copy()
sig["meta"] = sig.source.map(src_meta)
sig["_ai"] = sig.meta.map(lambda m: {"WOT serum": 0, "WOT 2i/LIF": 1, "Gastrulation": 2, "Pancreas E15.5": 3, "Pancreas E14.5": 4, "Kidney": 5}[m[0]])
sig["_li"] = sig.library.map(list(LIB).index)
sig["Boundary"] = sig.meta.map(lambda m: m[1])
sig["Design"] = sig.meta.map(lambda m: m[2])
sig = sig.sort_values(["_ai", "Boundary", "Design", "list", "_li", "q", "p"])
s6b = pd.DataFrame({"Atlas": sig.meta.map(lambda m: m[0]), "Boundary": sig.Boundary, "Design": sig.Design, "List": sig.list,
                    "Library": sig.library.map(LIB), "Term": sig.term, "Background genes (N)": sig.N,
                    "Term genes in background (K)": sig.K, "List genes in background (n)": sig.n, "Overlap (k)": sig.k,
                    "Expected overlap": sig.expected, "Fold enrichment": sig.fold, "p": sig.p, "q": sig.q,
                    "Overlap genes": sig.genes.str.replace(";", ", ")})
S6A_COLS = {"Design": "count split, test part: list called on held-out counts; discovery unit: discovery list (selected and tested in the discovery unit); replication unit: all genes tested in the independent unit, where only the discovery genes are held out.",
            "List": "bell or valley genes.", "Genes in list": "Genes in the list.",
            "List genes in background": "List genes mapped to current mouse gene symbols in the background.",
            "Background genes": "Genes tested at the boundary in the same test (the enrichment background).",
            "Status": "Lists of fewer than 5 genes were not tested.",
            "Terms q < 0.05: all libraries": "Sum over the four libraries (Benjamini-Hochberg within library and list)."}
for ll in LIB.values():
    S6A_COLS[f"Terms q < 0.05: {ll}"] = f"Terms at q < 0.05 in {ll}."
S6B_COLS = {"Library": "Gene-set library.", "Term": "Gene set.", "Background genes (N)": "Background size.",
            "Term genes in background (K)": "Gene-set members in the background (sets of 10-500 genes tested).",
            "List genes in background (n)": "List size within the background.", "Overlap (k)": "List genes in the set.",
            "Expected overlap": "n K / N.", "Fold enrichment": "k / expected.", "p": "One-sided hypergeometric p, P(X >= k).",
            "q": "Benjamini-Hochberg within library and list.", "Overlap genes": "List genes in the set."}
TABLES.append(dict(
    id="R6", title="Pathway and Gene Ontology enrichment of the gene lists",
    legend="Enrichment of bell and valley lists with a one-sided hypergeometric test against the genes tested at the "
           "same boundary, using reference mouse libraries (KEGG 2019 Mouse; MSigDB 2026.2 mouse hallmark, Reactome and "
           "GO biological process), gene sets of 10-500 background genes and Benjamini-Hochberg adjustment within "
           "each library and list. Lists of fewer than five genes were not tested. Part A: every list. Part B: every "
           "term at q < 0.05. The design column states which genes are held out.",
    parts=[dict(key="A_lists", title="Part A. Lists tested", df=s6a, cols=S6A_COLS),
           dict(key="B_significant_terms", title="Part B. Terms at q < 0.05", df=s6b, cols=S6B_COLS)]))

# ================================================================================================================
# WOT same-day fate by representation (Result table R7)
# All parts from fate_by_representation/out/ (representations/fate_by_representation/analyze.py):
# Part A: set_sizes.csv, with the day shares of matched MET-labelled members derived here from day_distribution.csv.
# Part B: a1_met_only_by_arm.csv (Mantel-Haenszel log odds ratio per representation, set and control pool).
# Part C: contrasts.csv (BMI-scVI minus each scVI seed). Part D: seed_stability.csv (set overlap).
# ================================================================================================================
O = P.out("fate_by_representation") / "out"
REP = {"bmi": "BMI-scVI", "scVI_seed0": "scVI (seed 0)", "scVI_seed1": "scVI (seed 1)", "scVI_seed2": "scVI (seed 2)"}
VAR = {"gate1": "Gateway set", "topN": "size-matched set (top N by ranking score)"}
POOL = {"own": "own control pool", "common": "common control pool"}
SUP = {"all": "all libraries", "library_common": "shared libraries"}
CND = {"serum": "serum", "2i": "2i/LIF"}
ss = pd.read_csv(O / "set_sizes.csv")
dd = pd.read_csv(O / "day_distribution.csv")
# Part A
rows = []
for _, r in ss.iterrows():
    sub = dd[(dd.condition == r.condition) & (dd.variant == r.variant) & (dd.arm == r.arm)]
    tot = sub.n_MET_matched.sum()
    rows.append({"Condition": CND[r.condition], "Set": VAR[r.variant], "Representation": REP[r.arm],
                 "Cells in set": r.n_members, "Cells excluded from the control pool": r.n_excluded_from_pool,
                 "MET-labelled": r.n_MET, "IPS-labelled": r.n_IPS, "Unlabelled": r.n_unlabelled, "Other labels": r.n_other_label,
                 "Matched MET-labelled members": int(tot),
                 "Share of matched members before day 9.5": (sub[sub.day < 9.5].n_MET_matched.sum() / tot) if tot else None,
                 "Share of matched members at days 10-10.5": (sub[sub.day.isin([10.0, 10.5])].n_MET_matched.sum() / tot) if tot else None})
s7a = pd.DataFrame(rows)
S7A_COLS = {"Set": "Gateway set (primary) or the top N cells by the ranking score, N = the BMI-scVI set size.",
            "Cells excluded from the control pool": "Contact set (interface test) or the top-N set, removed from the control pool.",
            "Matched MET-labelled members": "MET-labelled members with at least one matched control.",
            "Share of matched members before day 9.5": "Derived from the stored per-day counts.",
            "Share of matched members at days 10-10.5": "Derived from the stored per-day counts."}
# Part B
a1 = pd.read_csv(O / "a1_met_only_by_arm.csv")
s7b = pd.DataFrame({"Condition": a1.condition.map(CND), "Set": a1.variant.map(VAR), "Control pool": a1.pool.map(POOL),
                    "Representation": a1.arm.map(REP), "Cells in set": a1.n_members, "Matched MET-labelled members": a1.n_sets,
                    "Members in top decile (%)": a1.pct_top_gateway, "Controls in top decile (%)": a1.pct_top_controls,
                    "Log odds ratio (Mantel-Haenszel)": a1.mh_log_or, "95% CI low": a1.mh_log_or_lo, "95% CI high": a1.mh_log_or_hi,
                    "Bootstrap replicates unbounded (share)": a1.boot_frac_inf,
                    "Mean within-day F_iPSC percentile, members": a1.mean_pct_gateway,
                    "Mean within-day F_iPSC percentile, controls": a1.mean_pct_controls,
                    "Percentile gain": a1.mean_pct_diff, "Percentile gain 95% CI low": a1.mean_pct_diff_lo,
                    "Percentile gain 95% CI high": a1.mean_pct_diff_hi})
s7b["Note"] = [("not estimable: no MET-labelled member" if n == 0 else None) for n in s7b["Matched MET-labelled members"]]
S7B_COLS = {"Control pool": "own: each representation's contact or top-N set excluded; common: the union of all arms' sets excluded.",
            "Members in top decile (%)": "MET-labelled members with F_iPSC in the top decile of the day's non-iPSC cells with F_iPSC > 0.",
            "Controls in top decile (%)": "Same for matched controls (up to 5 MET cells per member: same library and phase, depth decile within 2).",
            "Log odds ratio (Mantel-Haenszel)": "Over matched sets.", "95% CI low": "Day-stratified bootstrap (B = 2,000); Inf = unbounded.",
            "95% CI high": "As above.", "Bootstrap replicates unbounded (share)": "Share of bootstrap replicates with an infinite estimate.",
            "Percentile gain": "Mean within-day F_iPSC percentile of members minus that of their controls."}
# Part C: any stored note marks a contrast that could not be estimated (no MET-labelled matched member)
ct = pd.read_csv(O / "contrasts.csv")
s7c = pd.DataFrame({"Condition": ct.condition.map(CND), "Set": ct.variant.map(VAR), "Control pool": ct.pool.map(POOL),
                    "Libraries": ct.support.map(SUP), "scVI seed": ct.scvi_seed.map(REP),
                    "Matched members, BMI-scVI": ct.n_bmi, "Matched members, scVI": ct.n_scvi,
                    "Log OR, BMI-scVI": ct.lor_bmi, "Log OR, scVI": ct.lor_scvi, "Difference (BMI-scVI - scVI)": ct.delta,
                    "95% CI low": ct.delta_lo, "95% CI high": ct.delta_hi,
                    "Bootstrap replicates with difference > 0 (share)": ct.frac_delta_gt0,
                    "Percentile-gain difference": ct.delta_dpct, "Percentile-gain difference 95% CI low": ct.dpct_lo,
                    "Percentile-gain difference 95% CI high": ct.dpct_hi,
                    "Reading for the condition": ct.verdict_condition.map({"BMI ahead": "BMI-scVI ahead of every estimable seed",
                                                                          "not resolved": "not resolved"}),
                    "Note": ct.note.map(lambda v: "not estimable: no MET-labelled matched member" if isinstance(v, str) else None)})
S7C_COLS = {"Libraries": "all libraries, or only libraries holding members of both sets.",
            "Difference (BMI-scVI - scVI)": "Difference in log odds ratios.",
            "95% CI low": "Paired bootstrap resampling, within day, the union of both arms' members (B = 2,000); Inf = unbounded.",
            "95% CI high": "As above.",
            "Reading for the condition": "BMI-scVI ahead when the CI excludes 0 against every estimable scVI seed (at least 2) in that row block.",
            "Percentile-gain difference": "Secondary contrast on the mean within-day percentile gain."}
# Part D
sj = pd.read_csv(O / "seed_stability.csv")
s7d = pd.DataFrame({"Condition": sj.condition.map(CND), "Set": sj.variant.map(VAR), "Representation a": sj.arm_a.map(REP),
                    "Representation b": sj.arm_b.map(REP), "Jaccard (all members)": sj.jaccard_all,
                    "Jaccard (MET-labelled members)": sj.jaccard_MET, "Shared cells": sj.n_shared})
S7D_COLS = {"Jaccard (all members)": "Jaccard index of the two sets.", "Shared cells": "Cells in both sets."}
TABLES.append(dict(
    id="R7", title="WOT same-day fate by representation: BMI-scVI vs scVI",
    legend="MET-labelled gateway cells from BMI-scVI and from scVI (lambda_BMI = 0; seeds 0-2; same input, "
           "architecture and training schedule) were compared with MET cells of the same library matched for "
           "cell-cycle phase and sequencing depth; outcome, top-decile F_iPSC within day. Part A: set sizes, labels "
           "and day composition. Part B: enrichment per representation. Part C: every contrast (gateway and "
           "size-matched sets; own and common control pools; all and shared libraries). Part D: overlap between sets.",
    parts=[dict(key="A_sets", title="Part A. Sets", df=s7a, cols=S7A_COLS),
           dict(key="B_per_representation", title="Part B. Fate enrichment per representation", df=s7b, cols=S7B_COLS),
           dict(key="C_contrasts", title="Part C. Contrasts", df=s7c, cols=S7C_COLS),
           dict(key="D_overlap", title="Part D. Set overlap", df=s7d, cols=S7D_COLS)]))

# ================================================================================================================
# write CSVs and workbook
# Every part is passed through tidy() (four significant digits, yes/no, empty cells) and written as
# R<n>_<part key>.csv. Workbook: a README sheet (conventions, then per table its legend and, per part, every column
# with its definition from the part's cols dict), then one sheet per table: title (row 1), legend (row 2), an index
# of the parts with their start rows when there are several, and the parts stacked (bold title, header row, rows).
# ================================================================================================================
TABLES.sort(key=lambda t: int(t["id"][1:]))
for t in TABLES:
    for prt in t["parts"]:
        prt["df"] = tidy(prt["df"])
        prt["df"].to_csv(OUT / f"{t['id']}_{prt['key']}.csv", index=False)

wb = Workbook()
ws = wb.active
ws.title = "README"
B = Font(bold=True)
H = Font(bold=True, size=13)
FILL = PatternFill("solid", fgColor="DDE6F0")
WR = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 46
ws.column_dimensions["B"].width = 120
r0 = 1
ws.cell(r0, 1, "Result tables R1-R7").font = H
r0 += 2
gen = [("Conventions", "One sheet per table; tables with several parts stack them on the sheet, each with its own "
                       "title and header row (the table builder, analysis/supplement/tables/build_tables.py, also writes each "
                       "part as a CSV file from the stored analysis outputs). Empty cells: not applicable. "
                       "Non-integer values are rounded to four significant digits. 'Inf' marks an unbounded "
                       "confidence limit. log2 fold changes are gateway over flank (positive: higher in gateway "
                       "cells). Bell genes are higher in gateway cells than in both flanking states; valley genes are "
                       "lower than both."),
       ("Derived values", "Values are taken from the stored outputs of each analysis. Derived columns use only simple "
                          "arithmetic on stored values: sign change of stored log2 fold changes (stored as flank over "
                          "gateway), FiRE means over replicates (Table R1, Part E), and day shares of matched members "
                          "(Table R7, Part A).")]
for k, v in gen:
    ws.cell(r0, 1, k).font = B
    c = ws.cell(r0, 2, v)
    c.alignment = WR
    r0 += 1
r0 += 1
for t in TABLES:
    ws.cell(r0, 1, f"Table {t['id']}. {t['title']}").font = H
    r0 += 1
    ws.cell(r0, 1, "Legend").font = B
    ws.cell(r0, 2, t["legend"]).alignment = WR
    r0 += 1
    for prt in t["parts"]:
        ws.cell(r0, 1, prt["title"]).font = B
        ws.cell(r0, 1).fill = FILL
        ws.cell(r0, 2, f"{len(prt['df'])} rows x {prt['df'].shape[1]} columns; CSV written by the builder: {t['id']}_{prt['key']}.csv").fill = FILL
        r0 += 1
        for col in prt["df"].columns:
            ws.cell(r0, 1, col).alignment = WR
            ws.cell(r0, 2, prt["cols"].get(col, "")).alignment = WR
            r0 += 1
    r0 += 1

# one sheet per table; the part index rows are reserved first and filled once each part's start row is known
for t in TABLES:
    sh = wb.create_sheet(t["id"])
    sh.cell(1, 1, f"Table {t['id']}. {t['title']}").font = H
    sh.cell(2, 1, t["legend"]).alignment = Alignment(wrap_text=False, vertical="top")
    r = 4
    if len(t["parts"]) > 1:
        sh.cell(r, 1, "Parts on this sheet:").font = B
        r += 1
        idx_rows = {}
        for prt in t["parts"]:
            idx_rows[prt["key"]] = r
            r += 1
        r += 1
    widths = {}
    for prt in t["parts"]:
        if len(t["parts"]) > 1:
            sh.cell(idx_rows[prt["key"]], 1, f"{prt['title']} (row {r})")
        sh.cell(r, 1, prt["title"]).font = B
        r += 1
        df = prt["df"]
        for j, col in enumerate(df.columns, 1):
            c = sh.cell(r, j, col)
            c.font = B
            c.fill = FILL
            c.alignment = Alignment(wrap_text=True, vertical="top")
            widths[j] = max(widths.get(j, 10), min(40, len(str(col)) * 0.6 + 4))
        r += 1
        for row in df.itertuples(index=False):
            for j, v in enumerate(row, 1):
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    continue
                sh.cell(r, j, v)
                widths[j] = max(widths.get(j, 10), min(40, len(str(v)) + 2))
            r += 1
        r += 1
    for j, w in widths.items():
        sh.column_dimensions[get_column_letter(j)].width = w

XLSX.parent.mkdir(parents=True, exist_ok=True)
wb.save(XLSX)

summary = {t["id"]: [(prt["key"], prt["df"].shape) for prt in t["parts"]] for t in TABLES}
print(json.dumps(summary, indent=1, default=str))
print("enrichment sources kept", n_src_kept, "of", n_src_all, "; literature-compiled regulator entries", n_lit)
