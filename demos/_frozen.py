"""Trained BMI-scVI latents shipped in ``data/frozen/`` (helper of demos 02-05).

Each ``data/frozen/<atlas>.npz`` holds ``obs_names`` (cell barcodes in the order of the prepared
input) and one or more float32 latents with one row per cell (see ``data/frozen/README.md``):
``X_bmi_joint`` (full-depth latent), ``X_train`` (WOT count-split training part), ``discovery`` and
``gene_excluded`` (held-out designs; rows not covered by a representation are NaN), plus
``gene_excluded_genes`` (the excluded discovery genes) and ``is_discovery`` (discovery-unit
membership) where they apply. Rows are always matched to the input by cell barcode, so a file can be
used with an input whose cells are in another order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FROZEN_DIR = Path(__file__).resolve().parents[1] / "data" / "frozen"


def frozen_file(atlas: str, frozen_dir=None, disabled: bool = False) -> Path | None:
    """Path of ``<frozen_dir>/<atlas>.npz`` (default: the repository's ``data/frozen``), or None."""
    if disabled:
        return None
    p = Path(frozen_dir or FROZEN_DIR) / f"{atlas}.npz"
    return p if p.exists() else None


def has_key(path: Path, key: str) -> bool:
    with np.load(path) as z:
        return key in z.files


def read_array(path: Path, key: str) -> np.ndarray:
    with np.load(path) as z:
        return z[key]


def _align(names_file: np.ndarray, obs_names, what: str) -> np.ndarray | None:
    """Row index into the file for each cell of ``obs_names`` (None if the order is already identical)."""
    obs_names = np.asarray(obs_names).astype(str)
    if np.array_equal(names_file, obs_names):
        return None
    pos = {c: i for i, c in enumerate(names_file)}
    missing = [c for c in obs_names if c not in pos]
    if missing:
        raise ValueError(f"{what}: {len(missing)} cells of the input are not in the file (e.g. {missing[0]})")
    return np.array([pos[c] for c in obs_names], dtype=np.int64)


def read_frozen(path: Path, key: str, obs_names=None) -> np.ndarray:
    """Latent ``key`` of a shipped file as float32, rows in the order of ``obs_names`` (if given)."""
    path = Path(path)
    with np.load(path) as z:
        if key not in z.files:
            raise KeyError(f"{path.name} has no latent '{key}' (has: {', '.join(z.files)})")
        Z = np.asarray(z[key], dtype=np.float32)
        names = z["obs_names"].astype(str) if "obs_names" in z.files else None
    if obs_names is not None:
        if names is None:
            if Z.shape[0] != len(obs_names):
                raise ValueError(f"{path.name}: {Z.shape[0]} rows, expected {len(obs_names)}")
        else:
            ix = _align(names, obs_names, path.name)
            if ix is not None:
                Z = Z[ix]
    return Z


def read_latent(path, obs_names, key: str = "X_bmi_joint", obsm_key: str = "X_bmi_joint") -> np.ndarray:
    """A latent given on the command line: ``.npy`` (rows in input order), ``.npz`` (array ``Z``, or a
    file in the ``data/frozen`` format with ``obs_names`` and ``key``) or ``.h5ad`` (``obsm[obsm_key]``,
    rows matched to the input by cell name)."""
    from gateway import io

    path = Path(path)
    if path.suffix == ".npy":
        Z = np.load(path)
    elif path.suffix == ".npz":
        with np.load(path) as z:
            has_names = "obs_names" in z.files
            Z = z["Z"] if "Z" in z.files else None
        if Z is None or has_names:
            return read_frozen(path, key if Z is None else "Z", obs_names)
    else:
        ix = _align(io.read_obs_names(path).astype(str), obs_names, path.name)
        Z = io.read_obsm(path, obsm_key)
        if ix is not None:
            Z = Z[ix]
    if Z.shape[0] != len(obs_names):
        raise ValueError(f"{path.name}: {Z.shape[0]} rows, expected {len(obs_names)}")
    return np.asarray(Z, dtype=np.float32)


def heldout_representation(path: Path, kind: str, obs_names, disc_idx, conf_idx, U=None):
    """Discovery (``kind='discovery'``) or gene-excluded (``'gene_excluded'``) representation of a held-out
    design from a shipped file, in the dict format of demos 03/05 (``disc_idx``, ``conf_idx``, ``Z_disc``,
    ``Z_conf`` and, for the gene-excluded latent, ``U``). Returns (dict, description) or (None, reason) if
    the file does not fit this run: other cells, another discovery/replication split, or another set of
    excluded genes (``U``, the discovery genes of this run). ``conf_idx`` indexes the replication unit."""
    with np.load(path) as z:
        if kind not in z.files:
            return None, f"{path.name} has no '{kind}' latent"
        if "is_discovery" in z.files:
            isd = z["is_discovery"].astype(bool)
        else:
            isd = None
        U_file = z["gene_excluded_genes"].astype(str) if "gene_excluded_genes" in z.files else None
        names = z["obs_names"].astype(str)
    try:
        ix = _align(names, obs_names, path.name)
    except ValueError as exc:
        return None, str(exc)
    if isd is not None:
        isd = isd if ix is None else isd[ix]
        if not np.array_equal(np.flatnonzero(isd), np.asarray(disc_idx)):
            return None, f"{path.name}: discovery cells differ from this run's split"
    if kind == "gene_excluded" and U is not None:
        if U_file is None or set(U_file) != set(map(str, U)):
            n = 0 if U_file is None else len(U_file)
            return None, f"{path.name}: excludes a different gene set ({n} genes) than the {len(U)} genes frozen in this run"
    Z = read_frozen(path, kind, obs_names)
    out = {"disc_idx": np.asarray(disc_idx), "conf_idx": np.asarray(conf_idx), "Z_disc": Z[disc_idx], "Z_conf": Z[conf_idx]}
    if not np.isfinite(out["Z_disc"]).all():
        return None, f"{path.name}: '{kind}' does not cover all discovery cells"
    if kind == "gene_excluded":
        if not np.isfinite(out["Z_conf"]).all():
            return None, f"{path.name}: '{kind}' does not cover all confirmation cells"
        out["U"] = U_file
    return out, f"{path.name} ({kind})"
