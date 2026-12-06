# Verification

What was run before release, with commands, runtimes and key outputs, and what was not run.

Setup: Linux workstation with one CUDA GPU (96 GB; every run used < 20 GB), each run limited to 1–2
CPU threads plus at most 2 R sessions; Python 3.10.19, R 4.3.3, glmGamPoi 1.14.0, scvi-tools 1.3.3,
torch 2.9.1 (`environment.yml`). `$DATA` and `$OUT` stand for local scratch folders. On this machine
the real-data inputs were the prepared files of the original analyses (counts, published labels and,
where stated, the trained BMI-scVI latents), linked into `$DATA/prepared/`; each prepare script was run
separately and its output compared with those files. The shipped latents and cell sets are now shipped
in `data/frozen/`; the section [Shipped latents and cell sets](#shipped-latents-and-cell-sets) describes
how they were exported and checked, and the runs marked "repository files only" used a copy of the
repository with nothing but its tracked files plus the prepared inputs built from the public downloads.

## Unit tests

```bash
GATEWAY_RSCRIPT=$(which Rscript) pytest -q          # 43 passed in 9-28 s
GATEWAY_RSCRIPT=/nonexistent pytest -q -rs          # 41 passed, 2 skipped (glmGamPoi wrapper: "R with glmGamPoi not available")
```

Synthetic tests of the interface test (locked profile values, interface on a bridge, shuffled labels fail
coherence, disconnected states have no contact, third-state flag, localization), count splitting
(parts add up, uncorrelated on homogeneous NB data, binomial thinning is not), the program test (IUT/BH/lfc
rules, TMM factors, score test and the glmGamPoi wrapper recover planted bell/valley genes; batch labels written with leading
zeros keep their batch term), nulls
(pseudo-boundary depth matching, p-value, p = 1 for a missing budget, permutations, remote sets),
held-out replication (coherence p undefined with fewer than two varying discovery genes), the summed-doublet model, the simulator, the dense PBMC BMI variant, the label
perturbations (`gateway.label_sensitivity`), and the fate/classifier helpers. `tests/test_frozen.py` checks the shipped files in `data/frozen/` (SHA-256 against
`data/sources.json`, latent shapes and dtype, the paper's set sizes, every set inside its own unit and
inside its contact set).

## Downloads and preparation

```bash
python data/download.py pancreas_e15 kidney pbmc --data-dir $DATA     # 27 s; "all files verified"
python data/download.py wot --data-dir $DATA                          # Google Drive archive via gdown (1.6 GB, ~1 min); 10 extracted files verified, archive SHA-256 recorded
python data/download.py --verify-only pancreas_e14 --data-dir $DATA   # file of the original analysis (the release asset): ok
python data/download.py --verify-only frozen                          # the 7 files in data/frozen/: ok
python data/prepare_pancreas.py --data-dir $DATA                       # 3 s
```

* The downloaded files matched every SHA-256 in `data/sources.json` (pancreas E15.5, the 7 GEO kidney
  files, the 4 PBMC files, the 10 files of the WOT tutorial archive).
* `prepare_pancreas.py`: both outputs identical to the inputs of the original analysis (counts, cell
  and gene order, labels; maximum absolute difference 0).
* `prepare_kidney.py` (from the GEO files): 126,578 × 27,133, cell order, `cell_type` and counts
  identical to the original input.
* `prepare_gastrulation.py`: counts, cell order and labels identical to the original input. It was
  run on a copy of the figshare file whose size and MD5 match those published by figshare (downloaded
  in a browser); its SHA-256 is recorded in `data/sources.json`. This run found that the
  public file stores categorical columns in the anndata < 0.8 layout (`obs/__categories`), which
  `gateway.io.read_obs_column` now decodes (test `tests/test_io.py`); the prepared file is identical in
  counts, cells, genes and all label columns to the one used for Demo 03.
* `prepare_wot.py` (41 s, both conditions): barcodes, days, labels, libraries, totals and full-depth
  S/G2M/phase identical to the original inputs; maximum deviation from an integer in the raw-UMI
  recovery 2.6e-3 (serum) and 4.9e-4 (2i/LIF).
* `prepare_pbmc.py` (20 s): 11,990 × 3,346; cells, labels, batch, genes and counts identical to the
  original input; the 2,000 all-cell HVGs equal the original genes.

## Shipped latents and cell sets

`data/frozen/` (52.6 MB, 7 files, each below 16 MB; listed with SHA-256 in `data/sources.json`) was
exported from the outputs of the original analysis: `obsm['X_bmi_joint']` of the six trained embeddings
(pancreas E15.5 and E14.5, gastrulation, kidney, WOT serum and 2i/LIF), the WOT count-split
training-part latents, and the discovery and gene-excluded latents of the held-out designs (pancreas
E14.5, gastrulation, kidney). The sources and their SHA-256 are in `data/frozen/README.md`; for 10 of
the 13 source arrays the original analysis had recorded the same SHA-256 when it computed the paper's
numbers. All sources were float32 and were copied without change; their cell barcodes equal those of
the prepared inputs built from the public downloads, in the same order.

The gateway and contact sets in `gateway_sets.tsv.gz` were recomputed with this repository's
`gateway.gate1` (locked profile, seed 0) from the exported files and compared with the sets saved by
the original analysis:

| Sets | Boundaries | Result |
|---|---|---|
| full-depth (`X_bmi_joint`) | 27 (23 with an interface) | gateway and contact sets identical cell for cell; pass/fail, contact and gateway counts as in the paper |
| WOT count split (`X_train`) | 2 | 81 / 423 gateway cells; gateway and contact sets identical |
| gastrulation discovery / gene-excluded replication | 4 + 4 | 589, 343, 243, 165 / 483, 271, 92, 270; gateway and contact sets identical |
| kidney discovery / gene-excluded replication | 7 + 7 | 2,161 ... 1,001 / 2,300 ... 1,610; gateway sets identical |
| pancreas E14.5 gene-excluded replication | 3 | 224, 180, 219, as recorded by the original analysis |

The demos then reproduced the paper's results from these files with nothing but the repository and
the prepared inputs (demos 02 and 04 below; demos 03 and 05 with `--frozen-latents`).

## Demo 00: quick start (simulation, CPU)

```bash
python demos/00_quickstart_simulation.py --out-dir $OUT/00           # 91 s wall, 1.5 GB RAM
python demos/00_quickstart_simulation.py --out-dir $OUT/00 --null    # 19 s wall
```

* S1 (100 transition cells among 5,000): interface found (J_AB = 0.995), 38 gateway cells, all of them
  true transition cells; localization p = 0.004; test part: 27 bell + 7 valley genes, peak-gene recall
  0.52, false-discovery proportion 0.059; boundary-level T = 38, p = 0.005 (199 pseudo-boundaries);
  **program named**.
* S2 (smooth continuum): interface test and localization test pass (1,255 cells; a continuum split into
  two labels meets at the split by construction), 0 gene calls, boundary p = 1; **no program**.

## Demo 01: PBMC thinning (full run)

```bash
python demos/01_pbmc_thinning.py --data-dir $DATA --out-dir $OUT/01 --quick    # 4 min, < 2 GB GPU
python demos/01_pbmc_thinning.py --data-dir $DATA --out-dir $OUT/01            # 1 h 52 min, one GPU, 2 threads
```

| Quantity | This run | Paper |
|---|---|---|
| CD8 kNN recall (k = 30), 10% retention, BMI-scVI / scVI / PCA (5 seeds) | 0.739 / 0.477 / 0.660 | 0.74 / 0.48 / 0.66 |
| Marker F1, BMI-scVI − scVI, 10% (25 replicates) | +0.108 [0.057, 0.162] | +0.11 [0.06, 0.16] |
| Marker F1, BMI-scVI − scVI, 5% | +0.164 [0.097, 0.229] | +0.16 [0.10, 0.23] |
| Marker F1, BMI-scVI − PCA, 10% / 5% | −0.019 [−0.050, 0.013] / −0.012 [−0.052, 0.024] | −0.02 [−0.05, 0.01] / −0.01 [−0.05, 0.02] |

The quick run (10%, one draw, seed 0) reproduced the archived seed-0 replicate to four decimals.

## Demo 02: WOT reprogramming (quick runs)

```bash
python data/prepare_wot.py --data-dir $DATA --threads 2
python demos/02_wot_reprogramming.py --data-dir $DATA --out-dir $OUT/02 --quick --condition serum   # stages gate1, split, fate, classifier
python demos/02_wot_reprogramming.py ... --stages gate2 boundary --r-workers 2 --r-chunks 6       # glmGamPoi program test: 1 h 03 min
python demos/02_wot_reprogramming.py ... --condition 2i --stages gate1 split fate                 # 2 min
python demos/02_wot_reprogramming.py ... --stages classifier --quick-classifier-null 2            # 8 min
```

The full-depth latent and the training-part latent were those of the original analysis, now
shipped as `X_bmi_joint` and `X_train` in `data/frozen/wot_<cond>.npz` and read by default (these runs
passed them with `--frozen-latent` / `--train-latent`; the training-part latent skips the GPU
retraining).

Repository files only (shipped latents, no latent options; prepared inputs from `prepare_wot.py`):

```bash
python demos/02_wot_reprogramming.py --data-dir $DATA --out-dir $OUT/02s --quick --condition serum --stages gate1 split   # 1 min 16 s, 13.5 GB RAM
python demos/02_wot_reprogramming.py --data-dir $DATA --out-dir $OUT/02i --quick --condition 2i --stages gate1 split      # 1 min 27 s, 13.3 GB RAM
```

Full-depth MET|IPS sets of 66 (serum; contact 68, J = 0.995) and 243 cells (2i/LIF); count-split
sets of 81 (39 IPS-, 31 MET-, 8 epithelial-labelled) and 423 cells (contact 424, third-state flag);
localization (199 relabelings) p = 0.005 in both, contact ratio 0.0185 / 0.0094; identical to the runs
with the latent options.

| Quantity | This run | Paper |
|---|---|---|
| Full-depth MET\|iPSC set, serum / 2i/LIF | 66 / 243 cells | 66 / 243 |
| Contact ratio, serum / 2i/LIF | 0.0185 / 0.0094 | 0.018 / 0.009 |
| Count-split set, serum / 2i/LIF | 81 / 423 cells | 81 / 423 |
| Program test on the test part, serum (glmGamPoi) | bell *Fthl17a, Car2, Phlda2*; valley *Msrb1, Gsto1, Tubb2b, Id2* | 3 bell (*Phlda2, Car2, Fthl17a*) + 4 valley |
| Same-library F_iPSC, serum | 56/66 matched; 92.9% vs 40.6%; log-OR 2.705 [1.884, 4.833] | 93% vs 41%; 2.71 [1.88, 4.83] |
| Same-library F_iPSC, 2i/LIF | 198/243 matched; 85.4% vs 52.5%; log-OR 1.904 [1.512, 2.396] | 85% vs 53%; 1.90 [1.51, 2.40] |
| Pluripotency score difference, serum / 2i/LIF | 0.151 [0.125, 0.178] / 0.185 [0.167, 0.203] | 0.15 / 0.19 |
| Nested classifier, serum | AUROC 0.861, AUPRC 0.094 | 0.86 / 0.09 |

Boundary-level test (serum, 20 pseudo-boundaries): observed T = 17 and the first 10 null T identical
to the original analysis; the quick p (1/21) cannot resolve the paper's p = 0.025 (999 nulls).

Retraining check (full-mode stages `gate1 split`, no cached training-part latent; BMI-scVI retrained
on the training part of the count split with the atlas profile, lambda_BMI = 8,000):

```bash
python demos/02_wot_reprogramming.py --data-dir $DATA --out-dir $OUT/02r --condition serum --stages gate1 split \
    --frozen-latent serum=<frozen h5ad>        # 11 min 22 s wall (training 9.5 min on one GPU), peak RAM 31.5 GB
python demos/02_wot_reprogramming.py ... --condition 2i ...   # 9 min 20 s, peak RAM 31.7 GB
```

The retrained training-part representations reproduced the count-split sets exactly: 81 cells in
serum (39 iPSC-, 31 MET-, 8 epithelial-labelled, ...) and 423 cells in 2i/LIF (flagged as contact
through a third state), with the full-depth sets of 66 and 243 cells and localization
p = 0.004 and 0.001 (199 relabelings).

## Demo 03: gastrulation embryo pools

```bash
python data/prepare_gastrulation.py --source <local scVelo gastrulation.h5ad> --data-dir $DATA --check <original input>
python demos/03_gastrulation_embryo_pools.py --data-dir $DATA --out-dir $OUT/03 --stage all --threads 1 --workers 2
```

End-to-end run (`--stage all`, no cached latents: the discovery representation and the
gene-excluded replication representation were both trained by the demo): 27 min 51 s wall, one GPU,
1 thread + 2 R sessions, peak RAM 10.9 GB. Before that, each stage was also run separately with the
latents of the original analysis (identical results; the retrained latents were bit-identical to them,
projections within 9e-8).

| Quantity | This run | Paper |
|---|---|---|
| Embryo-pool split | 14 discovery pools (42,476 cells), 10 replication pools (46,791 cells) | 14 / 42,476 and 10 / 46,791 |
| Discovery gateway cells (APS\|DE, PAR\|SOM, FMH\|NC, HAE\|MIX) | 589, 343, 243, 165 | — |
| Discovery bell + valley genes | 4 + 0, 119 + 22, 10 + 1, 4 + 0; union 159 | 159 discovery genes |
| Replication gateway cells | 483, 271, 92, 270 | — |
| **Bell genes replicated in held-out pools** | **2/4 (not above the matched null), 87/119, 9/10, 3/4** | **2 of 4 (not above null), 87 of 119, 9 of 10, 3 of 4** |
| Valley genes replicated | 18/22 (PAR\|SOM), 1/1 (FMH\|NC) | 18 of 22, 1 of 1 |
| Listed regulators replicated (49-entry list of the Methods), paraxial-somitic | 8 of the 9 discovery genes: Tcf15, Meox1, Foxc2, Dmrt2, Pax3, Meox2, Tbx18; Ccnd2 (valley); Foxc1 not replicated | 8 of 9, same genes |
| Listed regulators replicated, neural crest | 4 of the 5 discovery genes: Wnt1, Msx1, Sox9, Pax3; Dlx5 not replicated | 4 of 5, same genes |
| Other known regulators replicated (not on the list, not counted) | Ripply2, Fgf18, Cer1, Aldh1a2 (paraxial-somitic); Nog, Wnt3a, Edn3 (neural crest) | same genes |
| Program coherence in held-out gateway cells (bell; with covariates) | p = 0.029, 0.001, 0.001, 0.016 | — |

Boundary-level test: only smoke-tested (`--stage boundary --n-null 3`); the observed T (1, 119, 8, 4)
equals that of the original analysis.

Shipped latents (repository files only, input rebuilt from the figshare file):

```bash
python demos/03_gastrulation_embryo_pools.py --data-dir $DATA --out-dir $OUT/03f --stage all --frozen-latents --threads 1 --workers 2
# 32 min 53 s wall on a heavily loaded machine, no GPU, peak RAM 5.2 GB
```

Both representations were read from `data/frozen/gastrulation.npz` (the gene-excluded one after checking
that its 159 excluded genes equal the run's discovery-gene union). Every number of the table was reproduced:
discovery gateway cells 589, 343, 243, 165; discovery 4 + 0, 119 + 22, 10 + 1, 4 + 0 (159 genes);
replication gateway cells 483, 271, 92, 270; bell genes replicated 2/4, 87/119, 9/10, 3/4, valley 18/22
and 1/1; the same curated regulators; coherence p = 0.029, 0.001, 0.001, 0.016.

## Demo 04: pancreas E15.5 → E14.5 (full runs)

```bash
# (a) original prepared inputs with the trained E15.5 latent in obsm['X_bmi_joint']
python demos/04_pancreas_cross_stage.py --data-dir $DATA_ORIG --out-dir $OUT/04a --threads 2 --workers 2   # 3 min 17 s
# (b) inputs rebuilt from the public downloads, trained E15.5 latent passed as a file
python demos/04_pancreas_cross_stage.py --data-dir $DATA --e15-latent e15_latent.npz --out-dir $OUT/04b    # 3 min 56 s
# (c) inputs rebuilt from the public downloads, E15.5 BMI-scVI retrained (no shipped latent)
python demos/04_pancreas_cross_stage.py --data-dir $DATA --retrain-e15 --out-dir $OUT/04c                   # 4 min 56 s
# (d) repository files only: inputs rebuilt from the public downloads, no options (shipped
#     data/frozen/pancreas_e15.npz and the shipped gene-excluded E14.5 latent)
python demos/04_pancreas_cross_stage.py --data-dir $DATA --out-dir $OUT/04d --threads 2 --workers 2        # 3 min 05 s
# (e) as (d), gene-excluded E14.5 representation retrained (one GPU)
python demos/04_pancreas_cross_stage.py --data-dir $DATA --out-dir $OUT/04e --retrain-e14                   # 12 min on a heavily loaded machine
```

2 CPU threads, 2 R sessions, peak RAM 3.6 GB; one GPU for the E14.5 training of runs (a)-(c) and (e),
none in run (d). All five runs gave identical results (runs d and e: same `confirmation_e15_to_e14.csv`
and `confirmation_genes.csv` as run a):

| Quantity | This run | Paper |
|---|---|---|
| E15.5 interface test, Ductal \| Ngn3 low EP | no interface | no interface |
| E15.5 gateway cells: hub entry / alpha exit / beta exit / Alpha–Epsilon / Alpha–Beta | 86 / 159 / 162 / 98 / 171 | 86 / 159 / 162 / 98 / 171 |
| Discovery E15.5 lists (bell + valley) at the three shared boundaries | 16 + 7, 45 + 21, 3 + 2; union 91 genes, 88 present at E14.5 | 16 bell and 7 valley (hub entry), 45 bell (alpha exit), 3 bell (beta exit) |
| E14.5 gene-excluded gateway sets | 224, 180, 219 cells (Jaccard with a full-gene E14.5 latent 0.68, 0.66, 0.65) | — |
| **Bell genes replicated at E14.5** | **12/16, 34/45, 3/3** | **12/16, 34/45, 3/3** |
| Matched-gene null, 99th percentile | 0.19, 0.089, 0.33 (mean 0.030 at hub entry) | 19% and 9% (mean 3% at hub entry) |
| Valley genes replicated | 5/7, 14/21, 2/2 | 5 of 7 (hub entry) |
| Replicated hub-entry bell genes | *Cck, Tox3, Spint1, Gspt1, Klhdc2, Sms, Jund, Tmem184c, 1110012L19Rik, Cyth2, Tes, Ctsf* | including *Cck* |
| Replicated alpha-exit bell genes (selection) | *Gch1, Glud1, Arx, Id2, Entpd3, Lrpprc*, ... (34) | *Gch1, Glud1, Arx, Id2, Entpd3* |
| Replicated beta-exit bell genes | *Pam, Id2, Lrpprc* | *Pam, Id2, Lrpprc* |

BMI-scVI training (E15.5 in run c, E14.5 gene-excluded in runs a-c and e; 400 epochs, seed 42) was
deterministic on this GPU and library versions: the retrained gene-excluded E14.5 latent is
bit-identical to the one of the original analysis that is shipped in `data/frozen/pancreas_e14.npz`.
On other hardware a retrained latent can differ slightly and change set sizes and gene lists; the
default run (d) does not retrain (`--retrain-e14` does).

## Demo 05: kidney, held-out animals

```bash
python data/prepare_kidney.py --data-dir $DATA --check <original input>     # ~5 min, from the GEO files
python demos/05_kidney_animals.py --data-dir $DATA --out-dir $OUT/05 --stage all --threads 1 --workers 2
```

End-to-end run (`--stage all`, both representations trained by the demo on the discovery animals):
1 h 25 min wall, one GPU, 1 thread + 2 R sessions, peak RAM 20.8 GB. Each stage was also run
separately with the latents of the original analysis (identical results; the retrained latents were
bit-identical, projected cells within 2.4e-7).

| Quantity | This run | Paper |
|---|---|---|
| Discovery gateway cells: PTS3\|NewPT1, PTS2\|PTS1, PTS2\|NewPT1, PTS1\|NewPT1, PTS2\|NewPT2, PC1\|PC2, DCT\|DCT-CNT | 2,161; 5,356; no interface (J = 0.482); 2,578; 2,992; 1,683; 1,001 | not reported in the paper; same as the analysis record |
| Discovery bell + valley genes | 25 + 4, 9, –, 22 + 5, 1, 3, 0; union 61 | 61 discovery genes |
| Replication gateway cells (held-out animals) | 2,300; 9,605; 7,154; 2,987; 4,990; 2,020; 1,610 | — |
| **Bell genes replicated** | **22/25 (PTS3\|NewPT1), 8/9 (PTS2\|PTS1), 22/22 (PTS1\|NewPT1)**, all above the matched-gene 99th percentile; PTS2\|NewPT2 1/1 and PC1\|PC2 1/3, not above | 22/25, 8/9, 22/22; PC1\|PC2 not replicated |

Boundary-level test: only smoke-tested (`--stage boundary --n-null 3`); the observed T
(16, 1, 0, 2, 0, 0, 0) equals that of the original analysis.

Shipped latents (repository files only, input rebuilt from the GEO files): the latents of the original
analysis used for the stage-wise runs above are those in `data/frozen/kidney.npz`.

```bash
python demos/05_kidney_animals.py --data-dir $DATA --out-dir $OUT/05f --stage discovery --gate1-only --frozen-latents   # 2 s
```

gave the discovery gateway cells of the table (2,161; 5,356; none; 2,578; 2,992; 1,683; 1,001). The
replication representation, loaded by the demo's own code from the shipped `gene_excluded` latent (its 61
excluded genes equal the discovery-gene union of the full run), gave the replication gateway cells 2,300;
9,605; 7,154; 2,987; 4,990; 2,020; 1,610. The glmGamPoi stages were not repeated with `--frozen-latents`;
with these latents they are the stage-wise runs above.

## Demo 06: simulation benchmarks

```bash
python demos/06_simulation_benchmarks.py --quick --out-dir $OUT/06q --workers 2 --threads 1   # 3 min 53 s (2 min 40 s with 3 workers)
```

Quick run (PCA, independent-redraw test counts, 99 pseudo-boundaries): no program in any of the 18
null datasets/labelings (S2, S3 random and position labels, S4 2-means / shuffled / hyperplane, S5a,
S5b; interface test rejected shuffled labels and S3 random labels); S1 with 30 transition cells: no interface;
S1 with 100 transition cells: interface detected, every gateway cell a transition cell, peak-gene
recall 0.76, false-discovery proportion 0.04, boundary p = 0.01, program named.

Default mode (reduced replicates: 10 datasets per null scenario, 5 per S1 setting; PCA; 999
pseudo-boundaries with stopping after 50 exceedances):

```bash
python demos/06_simulation_benchmarks.py --out-dir $OUT/06 --workers 3 --threads 1   # 2 h 41 min wall
```

| Setting | Interface-test detection | Program reported | Gateway cells that are transition cells | Peak-gene recall | False-discovery proportion |
|---|---|---|---|---|---|
| S2 continuum | 10/10 (broad contact) | 0/10 | — | — | — |
| S3 random / position labels | 0/10 / 10/10 | 0/10 / 0/10 | — | — | — |
| S4 2-means / shuffled / hyperplane | 10/10 / 0/10 / 7/10 | 0/10 each | — | — | — |
| S5a stress module / S5b side population | 10/10 / 10/10 | 0/10 / 0/10 | 1.00 / 1.00 | — | — |
| S1, n_T = 3 or 10 (all amplitudes) | 0/5 | 0/5 | — | 0 | — |
| S1, n_T = 30, amplitude 0.5 / 1.0 / 1.5 | 2/5 / 0/5 / 1/5 | 1/5 / 0/5 / 1/5 | 1.00 | 0.01 / 0 / 0.14 | 0.00 / – / 0.04 |
| S1, n_T = 100, amplitude 0.5 / 1.0 / 1.5 | 5/5 each | 5/5 each | 1.00 | 0.18 / 0.69 / 0.91 | 0.027 / 0.029 / 0.030 |
| S1, n_T = 300, amplitude 0.5 / 1.0 / 1.5 | 5/5 each | 5/5 each | 1.00 | 0.42 / 0.88 / 0.98 | 0.015 / 0.017 / 0.008 |

Paper (PCA, 200 datasets per null scenario, 30 per S1 setting): a program in at most 4.5% of
datasets in every null scenario; with 100 or more transition cells detection in every dataset,
every gateway cell a transition cell, 72–99% of peak genes recovered at an empirical false-discovery
rate of 1.1–2.7%; 30 transition cells detected in 13–27% of datasets, 10 or fewer in none. The reduced
run shows the same pattern (no program in any null dataset; detection from n_T = 30 on; every gateway
cell a transition cell). Peak-gene recall at n_T >= 100 ranged from 0.18 (amplitude 0.5) to 0.98
(n_T = 300, amplitude 1.5); at n_T = 100 and amplitude 1.0 it was 0.69, just below the paper's 72–99%
(5 replicates here); false-discovery proportions were 0.8–3.0%.

The extended scenarios were smoke-tested on one dataset each (19 pseudo-boundaries): S8 with three
fates, every progenitor–fate pair detected with gateway cells all hub cells (peak recall 0.82);
S7 with the pulse at 0.35 and 10% corrupted bridge labels, detected (peak recall 0.46).

## Fresh checkout

A copy of the repository in a new folder, with a new environment created from `environment.yml`
(same machine, local package cache):

```bash
conda env create -p $ENV -f environment.yml && conda activate $ENV     # 2 min
pip install -e .
pytest -q -rs                                                          # 35 passed in 7 s (run before tests/test_io.py, tests/test_frozen.py and tests/test_label_sensitivity.py were added; 43 now)
python demos/00_quickstart_simulation.py --out-dir $OUT/00              # 86 s; identical output to Demo 00
python demos/00_quickstart_simulation.py --out-dir $OUT/00 --null       # 17 s; no program
```

## Final check of the release folder

A fresh copy of the complete folder, installed into an environment built from `environment.yml`:
39 tests passed (38 passed, 1 skipped without R; the two label-sensitivity tests were added later, see below); every `.py` file, including `analysis/`, byte-compiles;
every demo and data script prints `--help`; `download.py --verify-only frozen` verifies all shipped files.
Demo 00 and demo 06 `--quick` gave the values above. For demo 04, the E15.5 file was downloaded from its
public URL and the combined E14.5/E15.5 file (the release asset) was placed manually and verified by
checksum; with the shipped latents and no other options the run took 173 s and replicated 12/16, 34/45
and 3/3 bell genes at E14.5.

## Clean environment

A copy of the tracked files (`git archive`), installed with `pip install -e .` into a new conda environment
built from `environment.yml` (Python 3.10.22), and run with an empty home folder and nothing on the PATH but
the environment and the system folders (`env -i HOME=<empty folder> PATH=<env>/bin:/usr/bin:/bin`), so that
no user configuration, package cache or other installation could be used; 2 threads, one GPU.

* Tests: 41 passed (R and glmGamPoi of the environment); with the corrections below, 43 passed, and 41 passed
  and 2 skipped with `GATEWAY_RSCRIPT=/nonexistent`.
* Downloads: `data/download.py` fetched every dataset from its public source, including the gastrulation file
  from figshare and the combined E14.5/E15.5 pancreas file from the release asset, and verified every
  checksum (one GEO file timed out once; a second call fetched it). `--verify-only frozen` verified the
  shipped files.
* Preparation: every `data/prepare_*.py` ran on the downloads (kidney 4 min, the others under 1 min).
* Demos, with no option other than `--quick` and the default input folder:

| Demo | Wall time | Result |
|---|---|---|
| 00 | 1 min 32 s | values of Demo 00 (no program with `--null`) |
| 01 `--quick` (BMI-scVI and scVI trained on the GPU) | 2 min 46 s | CD8 kNN recall (k = 30) 0.660 / 0.512 / 0.755 (PCA / scVI / BMI-scVI): the archived seed-0 replicate to six decimals |
| 02 `--quick` (serum) | 61 min | full-depth set 66 cells, count-split set 81; 3 bell + 4 valley genes; boundary T = 17, p = 1/21; pluripotency score difference 0.151 [0.125, 0.178]; AUROC 0.861, AUPRC 0.094 |
| 03 `--quick` | 14 min | every value of the Demo 03 table; coherence p from 200 permutations (0.030, 0.005, 0.005, 0.015) |
| 04 | 2 min 29 s | replicated 12/16, 34/45 and 3/3 bell genes at E14.5 |
| 05 `--quick` | 51 min | gateway cells of the Demo 05 table; replicated 22/25, 8/9, 22/22, 1/1, 1/3 |
| 06 `--quick` | 3 min 6 s | values of the Demo 06 quick run |

These runs used the release code before the corrections below; demos 00 and 04 were rerun with the corrected
code and gave identical outputs. The scripts in `analysis/` byte-compile in this environment, and of the 43
with a command-line interface, 42 print `--help` with no inputs present (`heldout/wot_classifier/nested.py`
reads its gene lists on import, after `heldout/wot_cellcycle` has written them).

## Label sensitivity on a new dataset

`gateway.label_sensitivity` packages the label perturbations of `analysis/robustness/labels/` (uniform flips,
neighbour-majority relabeling and ranked flips of 5%, 10% and 20% of the boundary zone, ten seeds each, and
Leiden re-clustering of A u B at resolutions 0.5, 1 and 2) for any representation and annotation. Run on the
shipped E15.5 pancreas latent (`data/frozen/pancreas_e15.npz`) with the published labels at
Pre-endocrine|Alpha (`boundary_index=1`, the driver's seed scheme), it reproduced all 103 runs of the paper's
analysis exactly (gateway cells and Jaccard index with the unperturbed set; 7 s on CPU).

## Information-flow table

Result table R5 (information flow) follows the scripts for the pancreas and kidney designs and the
gastrulation null sets: the pancreas count split builds the BMI graph, trains the representation and selects
cells on the training part only (`atlas_nulls/pancreas_split.py`); the E15.5 to E14.5 replication uses E14.5
counts of the genes other than the discovery genes for HVG selection, the BMI graph, training and cell selection,
and the E14.5 counts of the discovery genes only for the gene test (`atlas_nulls/pancreas_rep.py`); the kidney
BMI graph and the gastrulation gene-excluded representation are built on the discovery unit
(`atlas_nulls/kidney.py`, `gastrulation_nulls/nulllib.py`). The R3 legend states that the pancreas recurrence
counts are on the full-gene E14.5 representation (the gene-excluded E14.5 replication sets have 224, 180 and
219 cells), and the README sheet states that the per-part CSV files are written by the table builder; `build_tables.py`
writes all three.

## Code corrections

Found while checking the release in the clean environment; none changes a number of the paper.

* `gateway/r/glmgampoi.R`: batch labels are read as text. Labels written with leading zeros (`01`, `02`)
  were read as numbers, so the fitted coefficient names (`batch2`) no longer matched the labels (`02`) and
  the score test, which applies the fitted coefficients in Python, left the batch term out. The batch labels
  of the paper's datasets give identical fits before and after
  (`tests/test_gate2.py::test_glmgampoi_batch_labels_that_look_numeric`).
* `gateway/heldout.py`, `coherence_test`: p is NaN when the observed coherence is undefined (fewer than two
  discovery genes vary in the held-out gateway cells); before, such a case returned the smallest possible p.
  The coherence values of the paper are all defined.
* `demos/04_pancreas_cross_stage.py`: a boundary without E15.5 gateway cells (possible with a retrained
  E15.5 representation) is reported and skipped instead of stopping the run.
* `demos/02_wot_reprogramming.py`: R is required only when the glmGamPoi engine is used.
* `environment.yml`: `pyarrow`, `scikit-misc` and `tabulate` are listed (used by scripts in `analysis/`, not by
  the package or the demos).
* `analysis/`: the step that collects the pancreas count-split calls into
  `gene_calls_testfold_<offset>.csv` was missing and is now `atlas_nulls/pancreas_calls.py` (rerun on the stored
  test-part tables: the same 122 calls and values); `figures/fig8_gastrulation_regulators.py` reads part E of
  result table R2 under its current file and column names; `supplement/tables/build_tables.py` skips its
  cross-check with the Fig. 7 source table when that table has not been drawn yet.

## Figure scripts

The scripts of Fig. 1 (`figures/fig1_principle_workflow_v2.py`), Fig. 2 (`figures/fig2_simulations_v2.py`), Fig. 11
(`figures/fig12_evidence.py`), Extended Data Fig. 2 (`supplement/figures/figS1_simulations.py`) and Extended Data
Fig. 5 (`supplement/figures/figS4_graph_comparison.py`) were rerun on the stored inputs of the original analysis,
in the analysis environment and in the clean environment: all five outputs are pixel-identical to the paper's figures
(both rasterised at 300 dpi). For the other figures, see "Not run".

## Content scan

All files were scanned for absolute paths, user and machine names, e-mail addresses, the `@`
character and a list of internal project terms, including the string arrays inside the `.npz` files
and the decompressed cell-set table. The only hits are Python decorators (`@dataclass`,
`@classmethod`, `@property`, `@lru_cache`, `@pytest.fixture`), the matrix-product operator and the
repository's public GitHub address. The repository holds 336 files (as tracked by git), 56 MB in total, of which
`data/frozen/` (the shipped latents and cell sets) is 52.6 MB and `analysis/` (266 files) 2.7 MB.

## Not run

Run partially or not at all:

* **Boundary-level tests at the full budget.** The real-data boundary-level tests (999 depth-matched
  pseudo-boundaries per boundary) and the Benjamini–Hochberg adjustment across the 23 boundaries that
  pass the interface test were not rerun; only the observed statistics and a few null draws were checked against
  the original analysis (WOT serum 20 nulls; gastrulation and kidney 3). The same holds for the
  localization q-values across the 23 boundaries (single-boundary p only).
* **WOT:** 2i/LIF program test, boundary test and classifier; the 100 classifier null sets (2 run for
  serum); transport-map computation (`--compute-tmaps`, needs `wot`); F_iPSC was pulled back from the
  maps of the original analysis.
* **Simulations:** `--full` replicate counts, the scVI and BMI-scVI arms, the count-split design
  (`--design split`) and the extended settings (S7 and S8 were smoke-tested on one dataset each).
* **Environment:** the full demo runs above used the existing analysis environment (same versions as
  `environment.yml`); the quick runs were repeated in a new environment (see
  [Clean environment](#clean-environment)) on the same machine. A different machine or operating system
  was not tested. BMI-scVI training was run on GPU only.
* **Downloads:** every source was downloaded once, in the clean-environment check, including the
  gastrulation file from figshare and the combined E14.5/E15.5 pancreas file, the asset of the GitHub
  Release `v1.0.0`. figshare has refused scripted downloads at other times; a file that cannot be fetched is
  reported with its URL for a manual download, and a later call verifies it.

Analyses of the paper without a demo here: dyngen and multi-timescale stochastic simulations; the
endpoint-dominance simulations and MSE/Pearson graph arms of the graph comparison; the
reference-method benchmarks (CellRank, Slingshot/tradeSeq, Palantir, FiRE); the scVI versus BMI-scVI
comparison on all atlases; label, parameter, threshold and depth sensitivity; the summed-doublet
limits of the 23 gateway sets (the model is in `gateway.doublets` and is tested on synthetic data);
remote-set, non-adjacent-pair and label-permutation nulls on real data (helpers in `gateway.nulls`);
enrichment; figure and table scripts. The scripts that produced them are in `analysis/` as they were
run, with paths moved to `analysis/paths.yaml`, internal wording removed and imports pointed at the
library version they ran with (`analysis/_lib/`); see `analysis/README.md`. They are not part of the
tested code: all 240 Python files byte-compile and the scripts with a command-line interface print
`--help` (see [Clean environment](#clean-environment)); model fits, gene tests and null draws were not rerun except as listed here. Aggregation,
reporting and drawing steps were rerun on the stored inputs and outputs of the original runs and reproduced them
(main, Extended Data and supplementary figures pixel-identical except the gene-label placement of Fig. 8, the pancreas figure drawn by `figures/fig9_pancreas.py`;
supplementary table CSVs; the boundary table behind Fig. 11; the doublet-limit report; label,
parameter, comparator and enrichment summaries), as were the WOT window shuffles, the day-structured
fate nulls, and the 2i/LIF transport-map statistics. The scripts of the original analysis that compute the tables behind ED Figs. 6, 12 and 15, Fig. 9a–h and the additional WOT and hilltop figure scripts listed
in `analysis/README.md` are in `analysis/original_analysis/{pbmc,pancreas,wot,kidney}/`; they read the archive of the
original analysis (not distributed) and write the tables that the scripts in `analysis/figures/` draw (ED Fig. 6 is drawn by `analysis/figures/ed_lambda_sweep.py` from the sweep table that
`render_bv_lambda_sweep.py` writes). Not separately scripted in the repository: the
run that wrote the PBMC neighbourhood files read by ED Figs. 7 and 8 (re-implemented in Demo 01) and the bookkeeping that compiled result table R5 (information flow).
