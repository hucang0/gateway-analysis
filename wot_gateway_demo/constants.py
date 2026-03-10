from __future__ import annotations

RAW_BUNDLE_DRIVE_ID = "1E494DhIx5RLy0qv_6eWa9426Bfmq28po"

REQUIRED_RAW_FILES = [
    "ExprMatrix.h5ad",
    "ExprMatrix.var.genes.h5ad",
    "2i_cell_ids.txt",
    "serum_cell_ids.txt",
    "cell_days.txt",
    "major_cell_sets.gmt",
    "cell_sets.gmt",
]

CONDS = {
    "serum": {
        "dataset_name": "wot_serum",
        "display": "Serum",
        "percentile": 99.95,
        "expected_gateway": 83,
    },
    "2i": {
        "dataset_name": "wot_2i",
        "display": "2i/LIF",
        "percentile": 99.95,
        "expected_gateway": 85,
    },
}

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

SMOKE_TEST_TRAINING = {
    "epochs": 2,
    "batch_size": 512,
    "bmi_null_n_permutations": 5,
    "n_neighbors": 16,
    "lambda_bmi": 2000.0,
    "umap_n_neighbors": 15,
}

SMOKE_TEST_CELLS_PER_CONDITION = 4000

CELLTYPE_COLORS = {
    "": "#BDBDBD",
    "nan": "#BDBDBD",
    "IPS": "#2E7D32",
    "Stromal": "#BF360C",
    "Epithelial": "#F57F17",
    "Trophoblast": "#6A1B9A",
    "Neural": "#00838F",
    "MET": "#A65628",
}

ORIGIN_COLORS = {
    "MET": "#E88D67",
    "Epithelial": "#F57F17",
    "Trophoblast": "#6A1B9A",
    "Neural": "#00838F",
    "Stromal": "#BF360C",
}

GATEWAY_COLOR = "#1F77B4"
