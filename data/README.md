# Data

The repository ships the trained BMI-scVI latents of the paper and the gateway and contact sets of
every boundary in [`frozen/`](frozen/README.md) (53 MB). All count data are public: `download.py`
fetches them and checks every file against the SHA-256 recorded in [`sources.json`](sources.json), and
the `prepare_<dataset>.py` scripts build the analysis inputs. The one input without a public download
location, the combined E14.5/E15.5 pancreas file (1.2 GB), is an asset of this repository's GitHub
Release `v1.0.0`.

```bash
python data/download.py --list                 # datasets, accessions, descriptions
python data/download.py pancreas_e15 pancreas_e14 kidney   # download + verify into data/raw/<dataset>/
python data/download.py --verify-only all       # re-check files already in place (including data/frozen/)
python data/prepare_pancreas.py --data-dir data # -> data/prepared/pancreas_e15.h5ad, pancreas_e14.h5ad
```

| Dataset | Source / accession | Files | Prepared input(s) | Used by |
|---|---|---|---|---|
| `pancreas_e15` | Bastidas-Ponce et al. 2019; GEO GSE132188 (scVelo distribution) | `endocrinogenesis_day15.h5ad` | `prepared/pancreas_e15.h5ad` (spliced counts, 3,696 cells) | demo 04 |
| `pancreas_e14` | Bastidas-Ponce et al. 2019; GEO GSE132188 (file of the original analysis, GitHub Release asset of this repository) | `pancreas_1415.h5ad` (E14.5 + E15.5, spliced/unspliced) | `prepared/pancreas_e14.h5ad` (spliced + unspliced, 5,385 E14.5 endocrine-lineage cells) | demo 04 |
| `kidney` | Kirita et al. 2020; GEO GSE139107 | 6 DGE matrices + metadata | `prepared/kidney.h5ad` | demo 05 |
| `gastrulation` | Pijuan-Sala et al. 2019; ArrayExpress E-MTAB-6967 (scVelo distribution, figshare) | `gastrulation.h5ad` (spliced/unspliced) | `prepared/gastrulation.h5ad` (spliced counts, embryo pools) | demo 03 |
| `wot` | Schiebinger et al. 2019; GEO GSE122662 (WOT tutorial bundle) | expression matrix, days, cell sets, cell ids, gene sets | `prepared/wot_*` (raw UMIs recovered from the tutorial matrix) | demo 02 |
| `pbmc` | 10x Genomics PBMC 8k + 4k; scVI annotations | 2 matrix tarballs + gene info + metadata | `prepared/pbmc.h5ad` | demo 01 |
| `frozen` | this repository (`data/frozen/`) | 6 latent files (`<atlas>.npz`) + `gateway_sets.tsv.gz` | used as shipped | demos 02–05 |

Conventions of the prepared files: `layers['counts']` holds integer counts (CSR) over all genes,
`obs` holds the published cell-state labels (`clusters`, `celltype_gateway`, `cell_type`, ...) and
the unit metadata (sample, stage, embryo pool, animal, day, library). Gene tests always use these raw
counts; for WOT the raw UMIs are recovered from the tutorial's log-normalized matrix (back-transform,
divide by each cell's smallest nonzero value, round).

Trained representations. The real-data results of the paper use the BMI-scVI latents trained in the
original analysis. They are shipped in [`frozen/`](frozen/README.md): one `<atlas>.npz` per atlas or
condition (cell barcodes in `obs_names` and float32 latents: the full-depth latent
`X_bmi_joint`, the WOT count-split training-part latent `X_train`, and the discovery and gene-excluded
latents of the held-out designs), and `gateway_sets.tsv.gz` with the gateway and contact sets of every
boundary. Demos 02 and 04 use them by default; demos 03 and 05 train their representations unless
`--frozen-latents` is given (or `--quick`). Retraining with the same recipe can give a slightly
different latent on other hardware or library versions, so gateway sets and gene lists can then differ
in detail. A latent of your own can be passed with the demos' `--*-latent` options (`.npz`, `.npy` or an
h5ad with `obsm['X_bmi_joint']`).

Notes
* `pancreas_e14`: the combined E14.5/E15.5 file is downloaded from the GitHub Release `v1.0.0` of this
  repository
  (<https://github.com/hucang0/gateway-analysis/releases/download/v1.0.0/pancreas_1415.h5ad>; owner,
  repository and tag are also recorded in the `release` field of `sources.json`). The checksum is
  verified as for every other file.
* `frozen`: shipped with the repository; `download.py --verify-only frozen` checks the files in
  `data/frozen/` against their SHA-256.
* `gastrulation`: figshare refuses scripted downloads at times; if `download.py` fails, download the file
  in a browser into `data/raw/gastrulation/`. Its size, the MD5 published by figshare and the SHA-256 in
  `sources.json` are checked.
* WOT: the tutorial bundle is a Google Drive archive (`gdown` is used if installed); the archive and
  the extracted files are checked against their SHA-256. WOT transport maps are recomputed with `wot` 1.0.8 as described in
  the Methods (local PCA with 30 components, epsilon 0.05, lambda1 1, lambda2 50, three growth
  iterations, tutorial growth prior).
* Some hosts (e.g. figshare) can refuse scripted downloads; `download.py` then prints the URL to fetch
  manually into `data/raw/<dataset>/`.
