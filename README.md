# WOT Gateway Notebook Demo

This directory is a minimal notebook-first demo of gateway analysis on the
Waddington-OT mouse reprogramming atlas.

The main entrypoint is [`GatwaWay_scAttnVI.ipynb`](./GatwaWay_scAttnVI.ipynb).
It covers:

1. downloading the public WOT tutorial input bundle,
2. preparing per-condition inputs,
3. training scAttnVI embeddings,
4. plotting scAttnVI UMAPs,
5. calling gateway cells for the `MET -> IPS` boundary,
6. plotting bell and valley genes.

This stripped version does not include the older CLI report pipeline or bundled
`P(iPSC)` validation tables.

The remaining notebook and Python helpers keep the WOT manuscript defaults from
`bmi_concept_pbmc_wot.pdf`: `n_latent = 10`, `n_hidden = 256`,
`n_layers = 4`, `batch_size = 4096`, `epochs = 400`, `learning_rate = 1e-3`,
BMI graph `k = 32`, `lambda_BMI = 8000`, gateway fate-pull `k = 30`,
diffusion `k = 30`, `alpha = 0.5`, `T = 3`, and a `99.95th` percentile
gateway cutoff. The notebook keeps a separate smoke-test override block, but
the default path is manuscript-aligned.

## Environment

```bash
mamba env create -f environment.yml
mamba activate wot-gateway-demo
```

If you want the BMI graph to use the CUDA path, install a `cupy` build that
matches your local CUDA runtime. It is not pinned in `requirements.txt`
because the correct wheel depends on the target machine.

## Minimal repo contents

- `GatwaWay_scAttnVI.ipynb`
- `wot_gateway_demo/download.py`
- `wot_gateway_demo/prepare.py`
- `wot_gateway_demo/train.py`
- `wot_gateway_demo/gateway.py`
- `wot_gateway_demo/constants.py`
- `wot_gateway_demo/scattnvi_vendor/`

## Downloaded raw files

The notebook expects the public WOT tutorial bundle to contain:

- `ExprMatrix.h5ad`
- `ExprMatrix.var.genes.h5ad`
- `2i_cell_ids.txt`
- `serum_cell_ids.txt`
- `cell_days.txt`
- `major_cell_sets.gmt`
- `cell_sets.gmt`

## Expected outcome

On the full dataset, the expected qualitative result is:

- a compact `MET -> IPS` gateway population in both serum and `2i/LIF`,
- top bell genes enriched for transient epithelial and reprogramming markers
  such as `Cldn6`, `Cldn7`, `Sfn`, `Krt8`, and `Krt18`.

For quick local testing, switch the notebook to `SMOKE_TEST = True`.
