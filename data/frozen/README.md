# Frozen representations and cell sets

The real-data results of the paper were computed on BMI-scVI latents trained once in the original
analysis. Retraining with the same recipe can give a slightly different latent on other hardware or
library versions, and then slightly different gateway sets and gene lists. This folder ships those
latents and the gateway and contact sets of every boundary, so that the demos reproduce the paper's
numbers exactly without training. All files are registered with their SHA-256 in
[`../sources.json`](../sources.json) (entry `frozen`); `python data/download.py --verify-only frozen`
checks them.

| File | Size | Content |
|---|---|---|
| `pancreas_e15.npz` | 0.16 MB | E15.5, 3,696 cells: `X_bmi_joint` |
| `pancreas_e14.npz` | 0.44 MB | E14.5, 5,385 cells: `X_bmi_joint`, `gene_excluded`, `gene_excluded_genes` (91) |
| `gastrulation.npz` | 8.6 MB | 89,267 cells: `X_bmi_joint`, `discovery`, `gene_excluded`, `is_discovery`, `gene_excluded_genes` (159) |
| `kidney.npz` | 15.1 MB | 126,578 nuclei: `X_bmi_joint`, `discovery`, `gene_excluded`, `is_discovery`, `gene_excluded_genes` (61) |
| `wot_serum.npz` | 13.4 MB | 165,892 cells: `X_bmi_joint`, `X_train` |
| `wot_2i.npz` | 13.5 MB | 168,631 cells: `X_bmi_joint`, `X_train` |
| `gateway_sets.tsv.gz` | 1.3 MB | 233,618 rows: gateway and contact sets of every boundary |
| total | 52.6 MB | |

PBMC is not included: demo 01 trains its representations per thinning replicate.

## Latents (`<atlas>.npz`)

Every file holds `obs_names`, the cell barcodes in the order of the prepared input
(`data/prepared/<atlas>.h5ad` from `data/prepare_<dataset>.py`), and float32 latents with 10 dimensions
and one row per cell. Rows that a representation does not cover are NaN.

| Array | Representation | Used by |
|---|---|---|
| `X_bmi_joint` | frozen full-depth BMI-scVI latent of all cells and genes (the 27 boundaries of the paper) | demo 02 (frozen full-depth set), demo 04 (E15.5 discovery; E14.5 full-gene comparison) |
| `X_train` | BMI-scVI trained on the training part of the negative-binomial count split (ε = 0.5, the demo's split seeds; λ_BMI = 8,000, 1,479 HVGs, seed 42) | demo 02 (count-split set) |
| `discovery` | BMI-scVI trained on the discovery unit only (gastrulation: 14 discovery embryo pools; kidney: 12 discovery animals, confirmation nuclei projected with its encoder; the gastrulation file has no projection of the confirmation pools, which no step uses) | demos 03 and 05 (discovery sets, frozen gene lists; kidney boundary-level null) |
| `gene_excluded` | BMI-scVI retrained without the genes frozen at discovery (`gene_excluded_genes`): pancreas on E14.5; gastrulation and kidney on the discovery unit, with the confirmation unit projected | demos 03, 04, 05 (gene-excluded confirmation sets) |
| `is_discovery` | discovery-unit membership (embryo pools, animals) | demos 03 and 05 (checked against the demo's split) |

```python
import numpy as np, pandas as pd
z = np.load("data/frozen/wot_serum.npz")
cells, Z = z["obs_names"], z["X_bmi_joint"]          # Z: (165892, 10) float32
sets = pd.read_csv("data/frozen/gateway_sets.tsv.gz", sep="\t")
gw = sets.query("atlas == 'wot_serum' and set_type == 'frozen_full_depth'")["cell"]   # 66 cells
```

How the demos use them: demos 02 and 04 read these files by default (`--frozen-latent`,
`--train-latent`, `--e15-latent` override them; `--retrain-split`, `--retrain-e15`, `--retrain-e14`
train instead; `--no-frozen` ignores the folder). Demos 03 and 05 train their two representations by
default and use these files with `--frozen-latents` (and in `--quick`). A shipped `gene_excluded`
latent is used only when the genes frozen in the run are exactly its `gene_excluded_genes`.

## Cell sets (`gateway_sets.tsv.gz`)

Tab-separated, gzip-compressed, columns `atlas`, `boundary`, `set_type`, `cell` (one row per cell and
set). `atlas` is the file stem above, `boundary` is `A|B` with the labels of the prepared input
(`clusters`, `celltype_gateway`, `cell_type`, `wot_fine`), and `cell` a barcode of `obs_names`.

| `set_type` | Representation | Boundaries |
|---|---|---|
| `frozen_full_depth` | `X_bmi_joint` | the 27 boundaries of the paper (23 with gateway cells) |
| `count_split` | `X_train` | WOT serum and 2i/LIF MET\|IPS |
| `discovery` | `discovery`, discovery unit | gastrulation (4), kidney (7) |
| `gene_excluded_confirmation` | `gene_excluded`, confirmation unit (E14.5, held-out pools, held-out animals) | pancreas E14.5 (3), gastrulation (4), kidney (7) |
| `contact_<type>` | same representation | the contact set (cells with at least 3 neighbours of each state among k = 30) of each of the above |

Gateway cells are the cells of the contact components kept by the interface test (locked profile); a boundary
without an interface has a contact set and no gateway cells. Set sizes:

| Atlas | Boundary | Frozen full-depth (contact) | Count split | Discovery | Gene-excluded confirmation |
|---|---|---|---|---|---|
| pancreas_e15 | Ductal\|Ngn3 low EP | none (783) | | | |
| | Ngn3 low EP\|Ngn3 high EP | 101 (101) | | | |
| | Ngn3 high EP\|Pre-endocrine | 86 (86) | | | |
| | Pre-endocrine\|Alpha | 159 (159) | | | |
| | Pre-endocrine\|Beta | 162 (162) | | | |
| | Pre-endocrine\|Epsilon | 75 (75) | | | |
| | Alpha\|Epsilon | 98 (98) | | | |
| | Alpha\|Beta | 171 (171) | | | |
| pancreas_e14 | Ngn3 high EP\|Pre-endocrine | 230 (230) | | | 224 |
| | Pre-endocrine\|Alpha | 171 (171) | | | 180 |
| | Pre-endocrine\|Beta | 227 (227) | | | 219 |
| gastrulation | Anterior Primitive Streak\|Def. endoderm | 1,005 (1,006) | | 589 | 483 |
| | Paraxial mesoderm\|Somitic mesoderm | 608 (609) | | 343 | 271 |
| | Forebrain-Midbrain-Hindbrain\|Neural crest | 294 (294) | | 243 | 92 |
| | Intermediate mesoderm\|Somitic mesoderm | none (3,371) | | | |
| | Forebrain-Midbrain-Hindbrain\|Rostral neurectoderm | none (6,891) | | | |
| | Haematoendothelial progenitors\|Mixed mesoderm | 439 (439) | | 165 | 270 |
| kidney | PTS3\|NewPT1 | 4,200 (4,206) | | 2,161 | 2,300 |
| | PTS2\|PTS1 | 14,794 (14,802) | | 5,356 | 9,605 |
| | PTS2\|NewPT1 | 12,579 (12,583) | | none (6,079 contact) | 7,154 |
| | NewPT1\|NewPT2 | none (9,664) | | | |
| | PTS1\|NewPT1 | 5,373 (5,378) | | 2,578 | 2,987 |
| | PTS2\|NewPT2 | 6,143 (6,150) | | 2,992 | 4,990 |
| | PC1\|PC2 | 3,583 (3,583) | | 1,683 | 2,020 |
| | DCT\|DCT-CNT | 2,552 (2,552) | | 1,001 | 1,610 |
| wot_serum | MET\|IPS | 66 (68) | 81 | | |
| wot_2i | MET\|IPS | 243 (243) | 423 | | |

## Provenance

Each array was copied without change (all sources are float32) from the output of the original
analysis that produced the paper's numbers. The SHA-256 of each source file is listed; for the files
marked with *, the original analysis recorded the same SHA-256 when it computed the paper's results.

| Array | Source in the original analysis | Source SHA-256 |
|---|---|---|
| `pancreas_e15` `X_bmi_joint` | `obsm['X_bmi_joint']` of the trained E15.5 embedding (`embeddings.h5ad`) | `6e4a0adf59165f01e6918a2721c2300d4b4b4d9fb31812db73c1e7535b5ac9f8` * |
| `pancreas_e14` `X_bmi_joint` | `obsm['X_bmi_joint']` of the trained E14.5 embedding | `f6dc99c8044cffbbd24bdc9502f76b0e3dae49c0db510ec1e4a44836fd61d68c` * |
| `pancreas_e14` `gene_excluded` | E14.5 latent retrained without the 91 frozen E15.5 genes (2,000 HVGs, λ_BMI = 1,000, seed 42; `Z`, `U` of the saved npz) | `96e1d696e89a00674c4e9c097dded19deeaabb96fa7a49cb111d5fe9bfc3ff1c` |
| `gastrulation` `X_bmi_joint` | `obsm['X_bmi_joint']` of the trained gastrulation embedding | `b9c399f4dbe002666194c605fd4d0601b5ea41ed67c5d123a9da613d7ed89520` * |
| `gastrulation` `discovery` | discovery-pool latent (`Z_train.npy`; row indices `rows.npy`, `a7a2c3f9…`) | `a7152823159a6c6455bb91ead458b92616b8027c06e093bbe664be95c56c0bf5` * |
| `gastrulation` `gene_excluded` | gene-excluded latent of the discovery pools (`Z_train.npy`) and the projected confirmation pools (`Z_conf.npy`); excluded genes = union of the frozen lists | `c55a682e1bf02572526ebc4a212c7273274ecebae819599680e569ef0671ff39` *, `e54d7b2a8ea25a004e53c8eb5ace9ed50630ddfe26965844ce461f94b67b1eb8` * |
| `kidney` `X_bmi_joint` | `obsm['X_bmi_joint']` of the trained kidney embedding | `277554799cbe21e9c2eb19967e8c26834e293451003cd27dba1cdc68af892919` * |
| `kidney` `discovery` | discovery-animal latent with projected confirmation nuclei (`Z_disc`, `Z_conf_proj`) | `91ad2879cc355c04b77847e01a035648621b64f69909c299e2794a64a3c0c5a9` |
| `kidney` `gene_excluded` | gene-excluded latent of the discovery animals with projected confirmation nuclei (`Z_disc`, `Z_conf`, `U`) | `145f7705b67883fa9342e3358fd1bb3b4eb6be0087735825094827b203a2160d` |
| `wot_serum` `X_bmi_joint` | `obsm['X_bmi_joint']` of the trained serum embedding | `7203091969ea92a36a26ff28ac204f34e84110373a93cde6e194d1612c26d8e8` * |
| `wot_serum` `X_train` | training-part latent of the serum count split (`latent.npy`) | `21de337dd422f84da1b67ff7cd8bd094071808d2041b6fb1a43128338eed6533` * |
| `wot_2i` `X_bmi_joint` | `obsm['X_bmi_joint']` of the trained 2i/LIF embedding | `02cf7de13f95a344d5ce8ee118e6704ba0d8b1fad78c60d5edb86363d45dc27f` * |
| `wot_2i` `X_train` | training-part latent of the 2i/LIF count split (`latent.npy`) | `0cf710d86c1ed9cf6ce0574d39c2263b7fff4497011ae12912c5813e97253dc0` * |

The cell barcodes of every source equal those of the prepared inputs built from the public downloads
(same cells in the same order). The cell sets were recomputed with this repository's `gateway.gate1`
(locked profile, seed 0) from the exported float32 latents and compared with the sets saved by the
original analysis:

* frozen full-depth, 27 boundaries: gateway and contact sets identical cell for cell (pass/fail,
  |C| and gateway counts as in the paper);
* WOT count split: 81 (serum) and 423 (2i/LIF) gateway cells, gateway and contact sets identical;
* gastrulation discovery and gene-excluded confirmation, 4 boundaries each: gateway and contact sets
  identical;
* kidney discovery and gene-excluded confirmation, 7 boundaries each: gateway sets identical;
* pancreas E14.5 gene-excluded: 224, 180 and 219 gateway cells, as recorded by the original analysis;
  the latent is bit-identical to the one demo 04 retrains on the verification machine.

The demos then reproduce the paper's held-out results from these files (see
[`../../VERIFICATION.md`](../../VERIFICATION.md)): pancreas bell genes confirmed at E14.5 12/16, 34/45,
3/3; WOT frozen full-depth sets of 66 and 243 cells and count-split sets of 81 and 423 cells.
