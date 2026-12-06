"""Default settings of the BMI-scVI training recipe of the original atlas models (``train.py``)."""

from __future__ import annotations

DEFAULT_TRAINING = {
    "n_latent": 10,
    "n_hidden": 256,
    "n_layers": 4,
    "epochs": 400,
    "batch_size": 4096,
    "learning_rate": 1e-3,
    "early_stopping": True,
    "early_stopping_patience": 30,
    "random_seed": 42,
    "n_neighbors": 32,
    "gene_det_lo": 0.01,
    "gene_det_hi": 0.75,
    "bmi_tau_absolute": 1,
    "bmi_null_percentile": 25.0,
    "bmi_null_n_permutations": 50,
    "lambda_bmi": 8000.0,
    "softmax_temp": 0.25,
    "softmax_alpha": 1.0,
    "umap_n_neighbors": 30,
    "umap_min_dist": 0.3,
}
