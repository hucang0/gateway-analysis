# Gateway analysis

Code for all datasets and simulations of *Gateway analysis reveals transient molecular programs at
cell-fate transitions* (Cang and Sun).

Code names and paper terms: `gateway/gate1.py` = interface test, `gateway/localization.py` = localization test,
`gateway/gate2.py` = program test, `gateway/nulls.py` = boundary-level test and specificity nulls; CLI stage
names, output file names and summary keys keep the code names (`gate1`, `gate2`).

## What gateway analysis is

Single-cell atlases still struggle to resolve the transient states that accompany cell-fate change:
the rare interface cells are outnumbered by the stable populations on either side. Gateway analysis
is a two-stage workflow for a specified pair of annotated states A and B. The **interface test** asks whether the
two states meet at an interface: for each cell it counts the A- and B-labelled cells among its k = 30
nearest neighbours in a representation; both labels must be spatially coherent (balanced coherence
J_AB above a fixed threshold and its label-permutation null), and the contact set — cells of any label
with at least three neighbours from each state — is split into connected components that are kept if
their A and B members are ordered along the A–B axis (when assessable). Gateway cells are the cells of the kept
components; there may be none. A localization test then separates thin interfaces from broad overlap
zones.

The **program test** asks whether the interface carries its own program, using counts not used to select the
cells: a held-out biological unit (embryo pools, animals or a second developmental stage) or the test
part of a negative-binomial count split. Each gene is tested against both flanking states with a
negative-binomial model (intersection–union test), giving bell genes (gateway above both flanks) and
valley genes (below both), and the number of calls is compared with depth-matched pseudo-boundaries,
with the false discovery rate controlled across all boundaries tested. The workflow runs on any
representation; the package also provides **BMI-scVI**, which regularizes scVI with a fixed binary
co-detection (binary mutual information, BMI) graph and gives more compact interface sets.

## Install

```bash
conda env create -f environment.yml      # Python 3.10, scanpy, scvi-tools, R 4.3 with glmGamPoi, scran, edgeR
conda activate gateway
pip install -e .                         # installs the `gateway` package
pytest                                   # small synthetic tests (R-dependent tests skip without R)
```

The program test calls R (`glmGamPoi`) through `Rscript`; set `GATEWAY_RSCRIPT=/path/to/Rscript` if it is not on
`PATH`. BMI-scVI training for the atlases is GPU-backed (CUDA); the BMI graph uses CuPy on the GPU when
available and falls back to NumPy on CPU. The quick start and the tests run on a laptop CPU.

## Quick start

```bash
python demos/00_quickstart_simulation.py --out-dir outputs/00_quickstart          # an interface: program named
python demos/00_quickstart_simulation.py --out-dir outputs/00_quickstart --null   # smooth continuum: no program
```

In Python:

```python
from gateway import gate1, gate2, split, embed, workflow, simulate

sim = simulate.simulate("S1", n_T=100, seed=101)                 # 5,000 cells, 100 transition cells
X_train, X_test = split.nb_countsplit(sim.counts, eps=0.5, seed=1)
Z = embed.PCAEmbedding(10).fit(X_train).Z_                       # any representation of the training part
res = workflow.run_pair(Z, sim.labels, "A", "B", X_test, sim.genes["gene"].to_numpy(), n_null=199)
res["gate1"].n_gateway, res["called"].query("bell").gene.tolist(), res["boundary"]["p_boundary"]
```

The locked defaults (interface test: k = 30, m = 3, J_min = 0.5, ρ_min = 0.6, n_min = 5, α = 0.01, third state
20%, 200 permutations at the 0.99 quantile; program test: glmGamPoi with the `tmm_groups` offset, BH, |log2 FC|
≥ 0.5; count split ε = 0.5; BMI τ_UMI = 2; 999 depth-matched pseudo-boundaries) are in
[`gateway/config/locked_profile.yaml`](gateway/config/locked_profile.yaml).

## Package layout

| Module | Content |
|---|---|
| `gateway.gate1` | neighbour counts, balanced coherence, contact set, components, A–B ordering, third-state flag, display score |
| `gateway.localization` | contact ratio against Leiden-subcluster relabelings (interface vs broad overlap zone) |
| `gateway.split` | negative-binomial count splitting, regularized overdispersion |
| `gateway.gate2` (+ `r/glmgampoi.R`) | glmGamPoi gene test, intersection–union test, BH, boundary statistic, fixed-overdispersion score test |
| `gateway.nulls` | depth-matched pseudo-boundaries, boundary-level test, BH across boundaries, remote sets, label permutations |
| `gateway.label_sensitivity` | label perturbations of the paper (flips, neighbour-majority relabeling, Leiden re-clustering) rerun through the interface test, for any representation and annotation |
| `gateway.heldout` | discovery-gene replication in a held-out unit, expression-matched gene null, program coherence |
| `gateway.doublets` | summed A+B doublet model (upper limit of the doublet fraction of a gateway set) |
| `gateway.simulate` | negative-binomial generator, scenarios S1–S8 |
| `gateway.graphs`, `gateway.bmi_scvi` | BMI graph (GPU/CPU) and BMI-scVI (model, training recipe, encoder) |
| `gateway.fate`, `gateway.classifier`, `gateway.nbglm` | transport-map fate, same-library matched comparison, 5-fold cross-validated classifier |
| `gateway.embed`, `gateway.cellcycle`, `gateway.io` | PCA/scVI baselines, S and G2/M scores, h5ad readers |

## Data

`python data/download.py --list` shows the public inputs (accessions, URLs, SHA-256 in
[`data/sources.json`](data/sources.json)); `python data/download.py <dataset>` downloads and verifies
them into `data/raw/`, and `data/prepare_<dataset>.py` builds the analysis inputs in `data/prepared/`.
The combined E14.5/E15.5 pancreas file (1.2 GB) is downloaded from this repository's GitHub Release
[`v1.0.0`](https://github.com/hucang0/gateway-analysis/releases/tag/v1.0.0). See
[`data/README.md`](data/README.md).

The trained BMI-scVI latents on which the paper's real-data results were computed, and the gateway
and contact sets of every boundary, are part of the repository:
[`data/frozen/`](data/frozen/README.md) (53 MB; one `<atlas>.npz` per atlas or condition with cell
barcodes and float32 latents, and `gateway_sets.tsv.gz`). With them the demos reproduce the paper's
sets and counts without retraining BMI-scVI.

The complete result tables that the paper refers to (per-boundary gene lists, the evidence profile behind Fig. 11,
the PBMC thinning benchmark, enrichment, information flow, and the full version of Table 1) are in
[`results/tables/result_tables.xlsx`](results/tables/result_tables.xlsx) (tables R1–R7; [`analysis/README.md`](analysis/README.md#result-tables) lists their sources).
The synthetic comparator benchmark (Fig. 2b, Extended Data Fig. 4) is run by [`analysis/benchmark/`](analysis/benchmark/).

## Demos

Every demo takes `--data-dir` and `--out-dir`, writes a summary JSON (`summary*.json`), and has a `--quick` mode where
a full run takes hours. Demos 02 and 04 use the shipped latents in `data/frozen/` by default (options such as
`--frozen-latent`, `--train-latent` and `--e15-latent` override them, `--retrain-split`, `--retrain-e15` and
`--retrain-e14` train instead, `--no-frozen` ignores the folder); demos 03 and 05 train their representations
unless `--frozen-latents` is given and use the shipped latents in `--quick`.

| Dataset | Script | Expected key outputs (paper) | Runtime / hardware |
|---|---|---|---|
| Simulation (one interface) | `demos/00_quickstart_simulation.py` | interface found, gateway cells are transition cells, bell/valley calls with a low false-discovery proportion, program named; `--null` (smooth continuum): no program | 1.5 min / 20 s on a laptop CPU, R required |
| PBMC thinning | `demos/01_pbmc_thinning.py` | CD8 kNN recall at 10% retention 0.74 (BMI-scVI), 0.48 (scVI), 0.66 (PCA); held-out marker F1, BMI-scVI − scVI +0.11 (10%) and +0.16 (5%); vs PCA not resolved | full ~2 h on one GPU; `--quick` ~5 min |
| WOT reprogramming (serum, 2i/LIF) | `demos/02_wot_reprogramming.py` | full-depth MET\|iPSC sets of 66 / 243 cells; count-split sets of 81 / 423; serum held-out calls 3 bell + 4 valley; same-library F_iPSC log-OR 2.71 / 1.90; 5-fold cross-validated classifier AUROC 0.86 / 0.87 | full, per condition: no training with the shipped latents (`--retrain-split`: ~10 min of BMI-scVI training on one GPU, 32 GB RAM), ~1 h of glmGamPoi program-test fits with 2 R sessions and ~10–15 CPU hours of classifier nulls; `--quick` ~1–2 h on 2 cores (glmGamPoi with ~78 library levels dominates), ~20 GB RAM |
| Gastrulation embryo pools | `demos/03_gastrulation_embryo_pools.py` | 14 discovery / 10 replication pools, 159 discovery genes; bell genes replicated in held-out pools 87/119 (paraxial–somitic), 9/10 (neural crest), 3/4, 2/4 | ~30 min on one GPU with 1 thread + 2 R sessions, 11 GB RAM; `--frozen-latents`: no training, no GPU (`--boundary-test`: many CPU hours); `--quick` seconds to minutes |
| Pancreas E15.5 → E14.5 | `demos/04_pancreas_cross_stage.py` | E15.5 gateway cells 86 / 159 / 162 (hub entry, alpha and beta exits); bell genes replicated at E14.5 12/16, 34/45, 3/3 | 3 min with 2 threads + 2 R sessions, 4 GB RAM, no GPU (shipped latents); `--retrain-e14` / `--retrain-e15`: 4–5 min on one GPU |
| Kidney injury, held-out animals | `demos/05_kidney_animals.py` | discovery gateway cells 2,161 / 5,356 / none / 2,578 / 2,992 / 1,683 / 1,001 (analysis record; not reported in the paper); 61 discovery genes; bell genes replicated 22/25, 8/9, 22/22 (PC1\|PC2 1/3) | ~1.5 h on one GPU with 1 thread + 2 R sessions (glmGamPoi fits dominate), 21 GB RAM; `--frozen-latents`: no training, no GPU (`--boundary-test`: many CPU hours); `--quick` seconds to minutes |
| Simulation benchmarks | `demos/06_simulation_benchmarks.py` | null scenarios S2–S5: program in ≤ 4.5% of datasets; S1 with ≥ 100 transition cells: detected in every dataset, 72–99% peak-gene recall; 30 cells: 13–27% detected | default (reduced replicates, 125 datasets) 2 h 41 min on 3 cores; `--quick` 4 min; `--full`: days on 8 cores |

What was run to check these demos, and what was not, is listed in [`VERIFICATION.md`](VERIFICATION.md).

The scripts behind the paper's other results and figures (simulation studies, benchmark, reference methods, robustness analyses, real-data nulls, figure and table scripts) are in [`analysis/`](analysis/README.md), as they were run, with paths parameterized.

## How to cite

Cang H, Sun S. Gateway analysis reveals transient molecular programs at cell-fate transitions.
bioRxiv (2026), https://doi.org/10.64898/2026.03.12.711328 (manuscript under revision).
Code, trained latents and cell sets:
<https://github.com/hucang0/gateway-analysis>.

## License

MIT (see `LICENSE`).
