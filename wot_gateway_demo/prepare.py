from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .constants import CONDS, SMOKE_TEST_CELLS_PER_CONDITION
from .download import assert_required_raw_files


def log1p_to_counts(adata: ad.AnnData) -> ad.AnnData:
    """Convert log1p-count matrix back to integer-valued counts."""
    X = adata.X
    if sparse.issparse(X):
        Xc = X.copy()
        Xc.data = np.expm1(Xc.data)
        Xc.data[Xc.data < 0] = 0
        Xc.data = np.rint(Xc.data)
        adata.layers["counts"] = Xc.astype(np.float32)
        adata.X = adata.layers["counts"]
    else:
        Xc = np.expm1(np.asarray(X))
        Xc[Xc < 0] = 0
        Xc = np.rint(Xc)
        adata.layers["counts"] = Xc.astype(np.float32)
        adata.X = adata.layers["counts"]
    return adata


def load_gmt(gmt_path: Path) -> pd.Series:
    cell_to_sets = defaultdict(list)
    with gmt_path.open() as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            set_name = parts[0]
            for cell_id in parts[2:]:
                cell_to_sets[cell_id].append(set_name)
    return pd.Series(cell_to_sets)


def normalize_label(x: object) -> str:
    if isinstance(x, list):
        return ";".join(x)
    if pd.isna(x):
        return ""
    return str(x)


def simplify_major(x: object) -> str:
    if isinstance(x, list):
        return x[0] if x else ""
    if pd.isna(x):
        return ""
    return str(x).split(";")[0]


def load_ids(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def _stratified_subset_indices(
    labels: pd.Series,
    n_target: int,
    seed: int = 42,
) -> np.ndarray:
    if len(labels) <= n_target:
        return np.arange(len(labels))

    rng = np.random.default_rng(seed)
    counts = labels.value_counts(dropna=False)
    allocations = {}
    remaining = n_target
    for key, count in counts.items():
        alloc = max(1, int(round(n_target * count / len(labels))))
        alloc = min(alloc, int(count))
        allocations[key] = alloc
        remaining -= alloc

    if remaining > 0:
        for key in counts.index:
            room = int(counts[key]) - allocations[key]
            if room <= 0:
                continue
            take = min(room, remaining)
            allocations[key] += take
            remaining -= take
            if remaining == 0:
                break

    if remaining < 0:
        for key in counts.index:
            while allocations[key] > 1 and remaining < 0:
                allocations[key] -= 1
                remaining += 1
            if remaining == 0:
                break

    chosen: list[int] = []
    label_array = labels.astype(str).to_numpy()
    for key in counts.index:
        idx = np.where(label_array == str(key))[0]
        take = allocations[key]
        if take >= len(idx):
            chosen.extend(idx.tolist())
        else:
            chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    return np.array(sorted(chosen))


def prepare_wot_inputs(
    raw_root: Path,
    prepared_root: Path,
    smoke_test: bool = False,
    force: bool = False,
) -> dict[str, dict[str, Path]]:
    prepared_root.mkdir(parents=True, exist_ok=True)
    raw_files = assert_required_raw_files(raw_root)

    expected_outputs = {
        cond: {
            "traj_full": prepared_root / f"traj_full_{cond}.h5ad",
            "traj_hvg": prepared_root / f"traj_hvg_{cond}.h5ad",
        }
        for cond in CONDS
    }
    if not force and all(path.exists() for files in expected_outputs.values() for path in files.values()):
        print("[prepare] Reusing existing prepared h5ad files.")
        return expected_outputs

    print(f"[prepare] Loading full matrix: {raw_files['ExprMatrix.h5ad']}")
    ad_full = ad.read_h5ad(raw_files["ExprMatrix.h5ad"])
    print(f"[prepare] Loading HVG matrix: {raw_files['ExprMatrix.var.genes.h5ad']}")
    ad_hvg = ad.read_h5ad(raw_files["ExprMatrix.var.genes.h5ad"])

    if not np.array_equal(ad_full.obs_names, ad_hvg.obs_names):
        raise ValueError("Full and HVG WOT matrices do not share the same cell order.")

    print("[prepare] Converting log1p matrices back to counts...")
    ad_full = log1p_to_counts(ad_full)
    ad_hvg = log1p_to_counts(ad_hvg)
    ad_hvg.raw = ad_hvg

    day_df = pd.read_csv(
        raw_files["cell_days.txt"],
        sep=r"\s+",
        header=None,
        names=["cell_id", "day"],
    )
    day_map = dict(zip(day_df["cell_id"], day_df["day"]))
    ad_full.obs["day"] = pd.to_numeric(ad_full.obs_names.map(day_map), errors="coerce")
    ad_full.obs["is_trajectory"] = ad_full.obs["day"].notna()
    ad_hvg.obs["day"] = ad_full.obs["day"]
    ad_hvg.obs["is_trajectory"] = ad_full.obs["is_trajectory"]

    ids_2i = load_ids(raw_files["2i_cell_ids.txt"])
    ids_serum = load_ids(raw_files["serum_cell_ids.txt"])
    in_2i = ad_full.obs_names.isin(ids_2i)
    in_serum = ad_full.obs_names.isin(ids_serum)

    condition = []
    for is_twoi, is_ser in zip(in_2i, in_serum):
        if is_twoi and is_ser:
            condition.append("both")
        elif is_twoi:
            condition.append("2i")
        elif is_ser:
            condition.append("serum")
        else:
            condition.append("none")

    for obj in [ad_full, ad_hvg]:
        obj.obs["condition"] = condition
        obj.obs["in_2i_list"] = in_2i
        obj.obs["in_serum_list"] = in_serum

    major_map = load_gmt(raw_files["major_cell_sets.gmt"])
    fine_map = load_gmt(raw_files["cell_sets.gmt"])

    major = major_map.reindex(ad_full.obs_names, fill_value=np.nan)
    fine = fine_map.reindex(ad_full.obs_names, fill_value=np.nan)

    ad_full.obs["wot_major"] = major.apply(normalize_label)
    ad_full.obs["wot_major_simple"] = major.apply(simplify_major)
    ad_full.obs["wot_fine"] = fine.apply(normalize_label)

    ad_hvg.obs["wot_major"] = ad_full.obs["wot_major"]
    ad_hvg.obs["wot_major_simple"] = ad_full.obs["wot_major_simple"]
    ad_hvg.obs["wot_fine"] = ad_full.obs["wot_fine"]

    ad_full.obs["is_ips"] = (ad_full.obs["wot_major_simple"] == "IPS") | ad_full.obs["day"].isna()
    ad_hvg.obs["is_ips"] = ad_full.obs["is_ips"]

    for cond in CONDS:
        sample_mask = ad_full.obs["condition"].isin([cond, "both"])
        traj_mask = ad_full.obs["is_trajectory"] & sample_mask
        traj_full = ad_full[traj_mask].copy()
        traj_hvg = ad_hvg[traj_mask].copy()

        if smoke_test:
            labels = traj_full.obs["wot_major_simple"].replace("", "Unassigned")
            keep = _stratified_subset_indices(
                labels=labels,
                n_target=SMOKE_TEST_CELLS_PER_CONDITION,
                seed=42,
            )
            traj_full = traj_full[keep].copy()
            traj_hvg = traj_hvg[keep].copy()

        out_full = expected_outputs[cond]["traj_full"]
        out_hvg = expected_outputs[cond]["traj_hvg"]
        print(
            f"[prepare] Writing {cond}: {traj_full.n_obs:,} cells, "
            f"{traj_full.n_vars:,} full genes / {traj_hvg.n_vars:,} HVGs"
        )
        traj_full.write_h5ad(out_full)
        traj_hvg.write_h5ad(out_hvg)

    return expected_outputs
