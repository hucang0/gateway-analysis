"""Label sensitivity, step 2 of 4 (reused split): take the count split and training-part latent of an existing
held-out analysis instead of making a new split (run order in common.py).

    python adopt_fold.py pancreas|wot_serum [--check | --latent-only]

pancreas reuses the count split of nulls_and_fate/atlas_nulls/pancreas_split.py (work_dir/nulls/atlases/pancreas/pancreas);
wot_serum reuses that of heldout/wot/split_train.py (work_dir/heldout/wot). Both must have run first.

Writes work_dir/labels/fold/<dataset>/Z_train.npy and SOURCE.json (pointers to the test part, library sizes and
S/G2M scores of the source, with checksums; nothing large is copied). gate2.py reads SOURCE.json to find the test part.
--check only reports whether the needed files exist (exit code 3 if any is missing); --latent-only writes
Z_train.npy without SOURCE.json (enough for ``gate2.py --gate1-only``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SRC = {
    "pancreas": {
        "source_dir": "nulls/atlases/pancreas/pancreas",
        "latent": ("train_latent.npz", "Z"),
        "test_fold": {"kind": "npz", "path": "fold_test.npz"},
        "covariates": {"path": "covariates_test.csv.gz", "log_L": "log_L", "S": "S", "G2M": "G2M"},
        "split_info": "split_info.json",
        "train_info": "train_info.json",
        "batch": None,
    },
    "wot_serum": {
        "source_dir": "heldout/wot",
        "latent": ("out/train_serum/latent.npy", None),
        "test_fold": {"kind": "csrstore", "path": "scratch/split_serum_test"},
        "libsizes": {"path": "out/train_serum/fold_libsizes.parquet", "column": "L_test"},
        "cc": {"path": "out/train_serum/cellcycle_train.parquet"},
        "cells": {"path": "scratch/cells_serum.parquet", "label": "wot_fine", "batch": "library"},
        "split_info": "out/train_serum/split_check.json",
        "train_info": "out/train_serum/training_summary.json",
        "genes": "scratch/genes.npy",
        "batch": "library",
    },
}


def needed(ds):
    """Source folder of ``ds`` and, for every file this step relies on, whether it exists."""
    s = SRC[ds]
    base = P.WORK / s["source_dir"]
    files = [s["latent"][0], s["test_fold"]["path"], s["split_info"], s["train_info"]]
    for k in ("covariates", "libsizes", "cc", "cells"):
        if k in s:
            files.append(s[k]["path"])
    return base, {f: (base / f).exists() for f in files}


def main():
    """Check the source files, write Z_train.npy and SOURCE.json for the dataset named on the command line."""
    ds = sys.argv[1]
    base, have = needed(ds)
    print(json.dumps(have, indent=1))
    latent_only = "--latent-only" in sys.argv
    if latent_only:
        if not have[SRC[ds]["latent"][0]]:
            sys.exit(3)
    elif "--check" in sys.argv or not all(have.values()):
        sys.exit(0 if all(have.values()) else 3)
    s = SRC[ds]
    out = C.STEP_LABELS / "fold" / ds
    out.mkdir(parents=True, exist_ok=True)
    f, key = s["latent"]
    Z = np.load(base / f, allow_pickle=True)
    Z = Z[key] if key else Z
    _, labels = C.load_frozen(ds)
    if ds == "wot_serum":
        cells = pd.read_parquet(base / s["cells"]["path"])
        lab_w = cells["wot_fine"].fillna("").astype(str).replace({"None": "", "nan": ""}).to_numpy()
        # same cells in the same order as the archive embedding (labels agree for > 99.9% of cells)
        assert len(cells) == labels.size and (lab_w == labels).mean() > 0.999, "cell order mismatch"
        genes = np.load(base / s["genes"], allow_pickle=True).astype(str)
        assert np.array_equal(genes, C.data.read_var_names(str(C.emb_path(ds))).astype(str)), "gene order mismatch"
    assert Z.shape[0] == labels.size
    np.save(out / "Z_train.npy", np.asarray(Z, dtype=np.float32))
    src = {"reused_from": s["source_dir"], **{k: v for k, v in s.items() if k != "source_dir"},
           "sha256": {f: C.sha256(base / f) for f, ok in have.items() if ok and (base / f).is_file()},
           "split_info": json.load(open(base / s["split_info"])) if have[s["split_info"]] else None,
           "train_info": json.load(open(base / s["train_info"])) if have[s["train_info"]] else None}
    if not latent_only:
        json.dump(src, open(out / "SOURCE.json", "w"), indent=2, default=str)
    print(f"adopted {ds} from {s['source_dir']}: Z {Z.shape}")


if __name__ == "__main__":
    main()
