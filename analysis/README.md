# Analysis scripts as run

This folder holds the scripts that produced the results and figures of the paper that the `gateway`
package and the `demos/` do not cover: the simulation studies (negative-binomial, dyngen and exact
stochastic simulations), the head-to-head benchmark, the reference-method runs (CellRank,
Slingshot/tradeSeq, Palantir, FiRE), the representation comparisons (graph comparison, scVI versus
BMI-scVI on all atlases, PBMC marker task), the label, parameter, threshold and depth sensitivity
analyses, the specificity nulls and boundary-level tests on real data, the WOT same-day and transport-map
analyses, the doublet limits, the enrichment, the evidence table, and the scripts that draw the main,
Extended Data and supplementary figures and build the supplementary tables.

**These are the scripts as they were run, with paths parameterized.** The only changes from the run
versions are: absolute paths replaced by the keys of `paths.yaml`, comments, docstrings, printed strings,
file names and a few identifiers reworded (figure references follow the paper's numbering), and imports
pointed at `_lib/` (below). The analysis logic is unchanged. They are provided so that every reported
number can be traced to code; they are not a maintained interface.
**The supported, tested entry points remain the `gateway` package and the `demos/`**, which
re-implement the main workflow for every dataset (see `../VERIFICATION.md` for what was rerun).

## Setup

```bash
conda env create -f environment.yml && conda activate gateway   # repository root
pip install -e .                                                 # the gateway package (some scripts use it)
```

Additional tools used by some analyses: CellRank 2.0.7, scVelo, Palantir, wot 1.0.8 (WOT maps),
FiRE, and in R dyngen 1.1.1, slingshot 2.10.0, tradeSeq 1.16.0 (listed per analysis below). BMI-scVI
and scVI training ran on one CUDA GPU; R (glmGamPoi) runs through `Rscript`.

Scripts can be started from any folder (`python analysis/<folder>/<script>.py ...`). Each script finds
`_lib/` by itself and reads its locations from `paths.yaml`:

| Key | Meaning | Default |
|---|---|---|
| `work_dir` | outputs of these scripts; analysis `<name>` writes to `work_dir/<name>` and later scripts read from there | `../outputs/analysis` |
| `original_root` | archive of the original (preprint) analysis: `original/` (count matrices with published labels, trained BMI-scVI models and their embeddings with the frozen latents `X_bmi_joint`, original gateway sets, WOT transport maps), `analysis/` (derived tables of the original figures), `reports/`, `data/`, `results/`; not distributed with the repository | `../original_analysis` |
| `data_dir` | public data from `data/download.py` and `data/prepare_*.py` | `../data` |
| `figures_dir` | rendered figures (`supp/` for supplementary figures) | `../outputs/figures` |
| `artwork_dir` | original artwork: the Fig. 1a, b painting `fig_principle.png`, read by `figures/fig1ab_met_fix.py` | `../outputs/artwork` |
| `scratch_dir` | temporary files and numba caches | system temporary folder |
| `python`, `rscript` | interpreter for driver scripts; `Rscript` (also `GATEWAY_RSCRIPT`) | current interpreter; `Rscript` on `PATH` |

Every key can be overridden by an environment variable `GATEWAY_<KEY>` (for example
`GATEWAY_WORK_DIR=/scratch/gw`), and `GATEWAY_ANALYSIS_PATHS` selects another yaml file.
`config/` holds the dataset definitions of the original analysis (`datasets.json`; its paths are
relative to `original_root`), the locked interface-test profile, the count-split and program-test offset choices, and
the PBMC model settings.

`_lib/` is the library version these analyses ran with: `core` (interface test, count split, program test with
glmGamPoi, nulls, doublets, coherence, simulation generator, representations, h5ad readers),
`bmi_model` (BMI-scVI model class and sparse BMI graph), `train` (training recipe of the original atlas
models) and `original_procedure` (the preprint procedure, used as a comparison arm). The public
`gateway` package is a cleaned re-implementation of `core` with a different interface; only the GPU
kernels of the BMI graph are shared (`_lib/bmi_model/bmi_cuda.py` imports `gateway._bmi_cuda`, which is
the same code).

`original_analysis/` holds the code of the original (preprint) analysis behind the earlier results that the paper
shows again: `pbmc/render_bv_lambda_sweep.py` (λ_BMI sweep, ED Fig. 2; Supplementary Note 8), `pancreas/` (hilltop
tables and hilltop classifier, Fig. 9a–h and ED Figs. 9 and 10; driver `build_pancreas_derived_tables.py`), `wot/`
(scVI comparison, technical covariates and matched-control stress tests, ED Figs. 4, 5 and 7) and
`kidney/kidney_time_matched.py` (time-matched controls, ED Fig. 11). The functions that compute these tables are kept
unchanged; the parts the paper does not use (other tables, the earlier figure rendering) are left out. The scripts
read the archive under `original_root` and write to `work_dir/original_analysis/<dataset>/`, where the figure
scripts read them.

## Inputs

Three kinds of inputs appear in the table below.

* **archive**: files of the original analysis under `original_root` (count matrices with published
  labels, frozen BMI-scVI embeddings, original gateway sets, the WOT tutorial input and transport maps,
  derived tables of the original figures; `wot_project/` holds the WOT trajectory inputs and growth prior
  used for the transport maps). The archive is not part of this repository; model folders
  in it are expected under the neutral name `models/bmi_scvi/`.
* **public**: files fetched by hand into `data_dir` (named in the docstring of the script that reads them):
  the cell-cycle reference files (`raw/cellcycle_refs/`) and FiRE's `utils/preprocess.py` (commit 5e08283, GPL-3.0, not redistributed here; set
  `FIRE_PREPROCESS`). The pinned gene-set libraries of the enrichment go to
  `work_dir/enrichment/genesets/` and the transcription-factor/receptor lists of the graph comparison to
  `work_dir/graph_comparison/refs/`. The GEO (GSE140802) and figshare (25503773) files of the lineage-tracing
  test are passed to `lineage_feasibility/run.py` as arguments.
* **`<name>`**: outputs of another analysis in this folder (`work_dir/<name>`).

## Order

Each analysis writes to `work_dir/<name>`; later analyses read from there. Run them in this order
(analyses on the same line are independent of each other):

1. `gate1_calibration` (its `boundaries27.csv` lists the 27 boundaries used everywhere) · `wot_cellcycle`
   (WOT raw UMIs, S/G2M scores) · `nulls_and_fate/transport_maps` · `representations/graph_comparison`
   (writes `sim_levels.yaml`, which the simulations read) · `lineage_feasibility` · `original_analysis/` (pbmc,
   pancreas, wot, kidney; archive only)
2. `simulations` · `benchmark` · `heldout/wot` · `heldout/gastrulation` · `nulls_and_fate/atlas_nulls`
   (localization of the 23 boundaries; pancreas and kidney held-out tests, written to `heldout/atlases`)
3. `nulls_and_fate/wot_nulls` (after `heldout/wot`) · `nulls_and_fate/gastrulation_nulls` (after
   `heldout/gastrulation`) · `nulls_and_fate/window_shuffle` · `comparators`
4. `nulls_and_fate/wot_sameday` · `heldout/wot_classifier` · `robustness/labels` ·
   `robustness/threshold_depth` · `representations/scvi_vs_bmiscvi` · `representations/pbmc_markers`
   (first `split_truth.py`) · `representations/pbmc_fire`
5. `nulls_and_fate/fate_vs_daynull` · `representations/fate_by_representation` · `robustness/parameters` ·
   `doublets` (first `depth.py`) · `enrichment`
6. `evidence_table/scorecard.py`, then `evidence_table/build_table.py`
7. `supplement/tables/build_tables.py`, then `figures/run.py` and the `supplement/figures/figS*.py`
   scripts (Fig. 7 reads the curated-regulator part of Supplementary Table S2, and the table builder
   cross-checks Fig. 7's panel source; one of the two must exist first).

The order of the scripts inside each folder is given in its driver (`run.py`) or in the module
docstrings. Runtimes below are those of the original runs on a 32-core workstation with one CUDA GPU,
often shared with other jobs.

## Paper items and scripts

Folder names are relative to `analysis/`. Where a result is also produced by a demo, the demo is the
supported way to rerun it.

### Main figures

Each row gives the analysis that produced the plotted values (→) and the figure script with the function that draws
the figure; `main()` is the script's entry point, and `module.function` names panel code that lives in another
module of `figures/`. Output file names keep the names the scripts were written under (for example,
`fig4_wot_interface` is Fig. 3).

| Item | Script(s) | Inputs | Runtime |
|---|---|---|---|
| Fig. 1 | `figures/fig1ab_met_fix.py` `main()` (painting of a, b with the MET label fix; run first), `figures/fig1_principle_workflow_v2.py` `main()` (c: `fig1_overview.schematic_c`) | `artwork_dir/fig_principle.png` | < 1 min |
| Fig. 2a | `simulations/` → `figures/fig2_simulations_v2.py` `main()` (`fig1_overview.panel_d`) | `graph_comparison` | ~22 h on 32 cores + GPU (scVI/BMI-scVI arms) |
| Fig. 2b | `benchmark/` → `figures/fig2_simulations_v2.py` `main()` (`fig1_overview.panel_e`) | simulated | ~18 h; BMI-scVI ~5 min per dataset (GPU), tradeSeq ~6 min per dataset |
| Fig. 3 | `figures/fig4_wot_interface.py` `main()` | `wot_sameday`, `nulls/atlases`, archive (WOT embeddings) | < 1 min |
| Fig. 4 | `figures/fig5_wot_program.py` `main()` | `labels` (channel-adjusted gene table), `heldout/wot`, `enrichment` | < 1 min |
| Fig. 5a,b | `nulls_and_fate/wot_sameday/` → `figures/fig6_wot.py` `main()` | `heldout/wot`, `comparators`, `wot_cellcycle`, `transport_maps`, archive | ~9 min, CPU |
| Fig. 5c | `heldout/wot_classifier/nested.py` → `figures/fig6_wot.py` `main()` | `heldout/wot`, `nulls/wot`, `wot_cellcycle` | 3–17 min per null set × 100 per condition, 6 workers |
| Fig. 5d | `nulls_and_fate/transport_maps/s4_claims.py` → `figures/fig6_wot.py` `main()` | archive, `transport_maps` | ~10 min |
| Fig. 6 | `heldout/gastrulation/` → `figures/fig7_gastrulation.py` `main()` | archive, `comparators`, `evidence_table` | ~3 h, GPU |
| Fig. 7 | `heldout/gastrulation/` → `figures/fig8_gastrulation_regulators.py` `main()` | archive, `supplement/tables` | (as Fig. 6) |
| Fig. 8 | `nulls_and_fate/atlas_nulls/pancreas_rep.py` → `figures/fig9_pancreas.py` `main()` | archive, `comparators`, `heldout/atlases` | ~40 min |
| Fig. 9a–h | `original_analysis/pancreas/build_pancreas_derived_tables.py` → `figures/fig10_pancreas_hilltop.py` `fig_af()` (a–f) and `fig_gi()` (g, h; the continued page) | archive, `original_analysis/pancreas` | < 1 min (figure) |
| Fig. 9i | `nulls_and_fate/atlas_nulls/pancreas_rep.py` → `figures/fig10j_crossstage.py` `main()` | `heldout/atlases` | (as Fig. 8) |
| Fig. 10 | `nulls_and_fate/atlas_nulls/kidney.py`, `kidney_tables.py` → `figures/fig11_kidney.py` `main()` | archive, `comparators`, `heldout/atlases`, `evidence_table` | ~8 h |
| Fig. 11 | `evidence_table/scorecard.py` (recurrence in an independent unit, held-out bell genes), `evidence_table/build_table.py` → `figures/fig12_evidence.py` `main()` | outputs of all analyses | seconds |

### Extended Data figures

| Item | Script(s) | Inputs |
|---|---|---|
| ED Fig. 1 | `figures/ed_bmi_pipeline.py` `main()` (`fig1_principle_workflow.panel_c`, with `block_matrix` and `mi_bits` from `fig2_bmi_pipeline.py`) | none (schematic) |
| ED Fig. 2 | `original_analysis/pbmc/render_bv_lambda_sweep.py` (computes the sweep and draws the figure; `--plot-only` redraws it from the cached table) | archive (thinned PBMC data and dense BMI matrices of the original PBMC analysis); 96 fits on one CUDA GPU |
| ED Fig. 3 | `figures/fig3_pbmc.py` `main()` draws it; `figures/ed_pbmc_thinning.py` copies the output to its Extended Data file name | `pbmc_neighbourhoods` (neighbourhood metrics and latents from `demos/01_pbmc_thinning.py`; see "PBMC neighbourhood numbers"), `pbmc_markers` |
| ED Fig. 4 | `original_analysis/wot/render_wot_matched_scvi.py` → `figures/ed2_wot_scvi.py` `main()` | archive (embeddings, original gateway sets), `original_analysis/wot` |
| ED Fig. 5 | `original_analysis/wot/render_ed_confound.py` → `figures/ed3_wot_covariates.py` `main()` | archive (embeddings, original gateway sets), `original_analysis/wot` |
| ED Fig. 6 | `nulls_and_fate/transport_maps/` → `figures/ed4_wot_perday.py` `main()` | archive, `transport_maps` |
| ED Fig. 7 | `original_analysis/wot/render_wot_weighted_mixtures.py` (a, c) and `nulls_and_fate/transport_maps/s4_claims.py` (b; summary of a) → `figures/ed5_wot_controls.py` `main()` | archive, `transport_maps`, `original_analysis/wot` |
| ED Fig. 8 | `comparators/s5_wot_rebuild.py` → `figures/ed6_wot_cellrank.py` `main()` | archive, `transport_maps`; Palantir ~25 min per condition |
| ED Fig. 9 | `original_analysis/pancreas/build_pancreas_derived_tables.py` → `figures/ed7_pancreas_hilltop_permutation.py` `main()` | archive, `original_analysis/pancreas` |
| ED Fig. 10 | `original_analysis/pancreas/build_pancreas_derived_tables.py` → `figures/ed8_pancreas_hilltop.py` `main()` | archive, `original_analysis/pancreas` |
| ED Fig. 11 | `original_analysis/kidney/kidney_time_matched.py` → `figures/ed9_kidney_timematched.py` `main()` | archive, `original_analysis/kidney`, `heldout/atlases` |

All figure scripts together take ~2.5 min on a CPU (`figures/run.py` renders all main and ED figures except ED Fig. 2,
which `original_analysis/pbmc/render_bv_lambda_sweep.py --plot-only` draws).
`figures/fig1_principle_workflow.py` and `figures/fig2_simulations.py` also draw earlier layouts of Figs. 1 and 2; `figures/ed_graph_comparison.py` draws the standalone graph-comparison layout (now Supplementary Fig. S4). `fig1_overview.py` and `fig2_bmi_pipeline.py` are panel libraries; run on their own they draw development figures that are not in the paper.

### Supplementary figures and tables

| Item | Analysis script(s) | Rendering script |
|---|---|---|
| Fig. S1 simulations | `simulations/` (negative-binomial, dyngen, Gillespie) | `supplement/figures/figS1_simulations.py` |
| Fig. S2 specificity nulls | `gate1_calibration/run_real.py`, `nulls_and_fate/{gastrulation_nulls,wot_nulls,window_shuffle,fate_vs_daynull}/` | `figS2_specificity_nulls.py` |
| Fig. S3 benchmark | `benchmark/` | `figS3_benchmark.py` |
| Fig. S4 graph comparison | `representations/graph_comparison/` | `figS4_graph_comparison.py` |
| Fig. S5 PBMC metric panel | `representations/pbmc_markers/`, `representations/pbmc_fire/`; neighbourhood metrics from `demos/01_pbmc_thinning.py` (`pbmc_neighbourhoods`) | `figS5_pbmc_metrics.py` |
| Fig. S6 localization | `nulls_and_fate/atlas_nulls/localization.py` | `figS6_localization.py` |
| Fig. S7 scVI vs BMI-scVI | `representations/scvi_vs_bmiscvi/`, `representations/fate_by_representation/` | `figS7_scvi_vs_bmiscvi.py` |
| Fig. S8 WOT same-day | `nulls_and_fate/wot_sameday/`, `fate_vs_daynull/`, `transport_maps/`, `robustness/labels/gate2.py` | `figS8_wot_sameday.py` |
| Fig. S9 doublet limits, depth | `doublets/` | `figS9_doublet_depth.py` |
| Fig. S10 comparators | `comparators/`, `benchmark/run_wot.py` | `figS10_comparators.py` |
| Fig. S11 labels, parameters | `robustness/labels/`, `robustness/parameters/` | `figS11_labels_params.py` |
| Fig. S12 threshold, depth | `robustness/threshold_depth/`, `representations/graph_comparison/audit_measure.py` | `figS12_threshold_depth.py` |
| Tables S1–S7 | as for the corresponding figures and Methods sections; Table S3 from `evidence_table` (`scorecard.py`, `build_table.py`), Table S4 from `robustness/parameters/param_table.py`, Table S6 from `enrichment`, Table S7 from `fate_by_representation` | `supplement/tables/build_tables.py` |

Every supplementary figure takes a few seconds; the rendering scripts are numbered as the paper, and each writes
`figS<n>_<name>.{pdf,png}` and `S<n>_panel_sources.csv`. `supplement/figures/build_supplement.py` assembles the
PDF from LaTeX captions that are not shipped, pairing `figS<n>_*.pdf` with caption `S<n>.tex`. `build_tables.py`
writes one CSV per table part and the workbook; its CSV file prefixes, sheet names and table cross-references keep
the numbering used when the tables were built: `S3_*` is Supplementary Table S1, `S5_*` is S2, `S4_*` is S3, `S1_*`
is S4 and `S2_*` is S5 (`S6_*` and `S7_*` are unchanged).

### Methods and Supplementary Notes

| Methods subsection / Note | Script(s) |
|---|---|
| Data provenance and transport maps | `nulls_and_fate/transport_maps/` (2i/LIF maps recomputed with wot 1.0.8, serum re-solve check, F_iPSC; ~3.5 h for 38 maps at 12 threads), `wot_cellcycle/prepare.py` (raw UMI recovery) |
| Simulations | `simulations/` (dyngen: `install_dyngen*.R`, `run_dyngen.sh`; ~7 CPU-hours) |
| BMI computation | `_lib/bmi_model/bmi_sparse.py`; edge audit `representations/graph_comparison/audit_measure.py`; threshold and depth `robustness/threshold_depth/` (10 min–1.8 h per design, GPU) |
| BMI-scVI and scVI training | `_lib/train.py`, `_lib/bmi_model/model.py`; scVI on all atlases `representations/scvi_vs_bmiscvi/train_full.py` |
| Comparison of neighbor graphs | `representations/graph_comparison/`; PBMC graph arms `representations/pbmc_markers/` (~55 min, 5 GPU workers) |
| Interface test | `_lib/core/score.py`; calibration `gate1_calibration/run.py` (~1.5 h); localization `nulls_and_fate/atlas_nulls/localization.py` (~1.3 h) |
| Count splitting and held-out designs | `_lib/core/split.py`, `_lib/core/coherence.py`; `heldout/wot/` (~1 h training, ~4 h program test, ~6 h replication and coherence per run), `heldout/gastrulation/`, `nulls_and_fate/atlas_nulls/pancreas_rep.py`, `kidney.py` |
| Program test | `_lib/core/de.py`, `_lib/core/de_glmgampoi.R` |
| Boundary-level test and specificity nulls | `nulls_and_fate/gastrulation_nulls/` (~8.5 h, 6 workers), `nulls_and_fate/wot_nulls/` (original procedure ~5 h, two-stage-workflow nulls 1–7 h per null type and condition), `nulls_and_fate/atlas_nulls/` (pancreas split ~2 h per dataset); adjustment across the 23 boundaries in `evidence_table/build_table.py` |
| Summed-doublet model and depth diagnostics | `doublets/` (~15 min, CPU) |
| Label and parameter sensitivity | `robustness/labels/` (0.8–4.6 h per atlas), `robustness/parameters/` |
| WOT same-day comparisons | `nulls_and_fate/wot_sameday/`, `nulls_and_fate/fate_vs_daynull/` (~1 min), `nulls_and_fate/transport_maps/s4_claims.py`; original matched-control analysis also `original_analysis/wot/render_wot_weighted_mixtures.py`; kidney time-matched controls `original_analysis/kidney/kidney_time_matched.py` |
| Classifiers | `heldout/wot_classifier/` (WOT); pancreas hilltop classifier in `original_analysis/pancreas/pancreas_figures.py` |
| Hilltop analyses | `original_analysis/pancreas/` (tables; driver `build_pancreas_derived_tables.py`) |
| Reference methods; benchmark | `comparators/` (CellRank 6–65 min per atlas; tradeSeq ~13 h in total), `representations/pbmc_fire/` (FiRE, < 1 min), `benchmark/` |
| PBMC benchmark | `demos/01_pbmc_thinning.py` (neighbourhood metrics), `representations/pbmc_markers/` (marker task and graph arms as run) |
| Regulator classification in gastrulation | curated list in `figures/fig8_gastrulation_regulators.py` and `supplement/tables/build_tables.py` |
| Technical confound analysis | `original_analysis/wot/render_ed_confound.py` (WOT original gateway sets) |
| Curated stress and apoptosis/senescence gene sets | `original_analysis/wot/render_wot_weighted_mixtures.py` (WOT), `original_analysis/kidney/kidney_time_matched.py` (kidney) |
| Pathway and Gene Ontology enrichment | `enrichment/enrich.py` (< 1 min) |
| Supplementary Note 1 | `gate1_calibration/`, `simulations/`, `nulls_and_fate/window_shuffle/` (~2 min) |
| Supplementary Note 2 | `lineage_feasibility/run.py` (< 1 min) |
| Supplementary Note 3 | `simulations/gillespie.py` (with `pipeline.py`) |
| Supplementary Note 4 | `representations/scvi_vs_bmiscvi/` (about one day; WOT gene tests 2–13 h per arm), `representations/fate_by_representation/` (~2 min) |
| Supplementary Note 5 | `comparators/s5_wot_rebuild.py`, `comparators/s2_cellrank.py`, `benchmark/run_wot.py` (~1.5 h) |
| Supplementary Note 6 | `_lib/core/score.py` (`ppr_rank`) |
| Supplementary Note 8 | `original_analysis/pbmc/render_bv_lambda_sweep.py` (ED Fig. 2) |

## Not included

* **PBMC neighbourhood numbers** (ED Fig. 3, Fig. S5, Table S1: kNN recall, contamination, distance
  ratios, neighbour composition, classifier PR-AUC) come from `demos/01_pbmc_thinning.py` (part 1), which
  is not repeated here. The figure and table scripts read them under the file names of the original run
  (`pbmc_neighbourhoods/`: `metrics_summary_by_level.csv`, `paired_differences.csv`,
  `rho_distance_ratio.csv.gz`, `neighbor_composition_k30.csv`, `latents/`), which differ from the demo's
  output names.
* **Curated documentation tables with no script**: Table S5 (information flow: for each analysis, the
  data used for the representation, cell selection and testing) and the input inventory behind Table S4
  (`inputs/inventory.json`: cells, genes, label columns and count layers of each input) are curated
  documentation tables assembled from the run records of the analyses; no script for them is part of this
  repository. `build_tables.py` reads them as inputs (`labels/infoflow_table.csv`, `inputs/inventory.json`).
* **Gastrulation replication with scVI-selected cells** (Fig. S7, Supplementary Note 4): its two halves
  are computed by `representations/scvi_vs_bmiscvi/gastr_confirm.py` (scVI, `replication_scvi_seed42.csv`)
  and `heldout/gastrulation/` (BMI-scVI, `replication.csv`); the step that joined them into
  `scvi_vs_bmiscvi/gate2/gastrulation_replication_bmi_vs_scvi.csv` (rates, Wilson and Newcombe intervals)
  was not scripted.
* **Evidence-table inputs of unreported analyses**: `evidence_table/build_table.py` also reads outputs of
  analyses that the paper does not report (velocity occupancy, a signature transfer test, an earlier
  non-nested classifier) and the run summaries of several analyses for consistency checks, so it documents
  how the table was assembled but does not rerun from this folder alone; on the stored outputs it
  reproduces the stored table. Likewise `representations/fate_by_representation/comparability.py` reads the input record of
  `scvi_vs_bmiscvi` (`manifest.json`), `representations/pbmc_markers/stats.py` compares with the earlier
  all-cell-HVG graph run (`pbmc_graphs_allcell_hvg/`), and `graph_comparison/merge_lambda.py` parses the
  saved output of `run_real.py` (`logs/real_<dataset>.log`).
* Process-management scripts (queues, supervisors), manifest writers, run-summary writers, one-off
  diagnostics and engineering checks of the original runs, and withdrawn or superseded analyses.
