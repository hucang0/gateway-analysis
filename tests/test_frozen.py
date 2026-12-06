"""The trained BMI-scVI latents and cell sets shipped in data/frozen/: checksums against
data/sources.json, array layout, expected set sizes, and consistency of gateway sets with their
contact sets and held-out units. Skipped when data/frozen/ is absent."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "frozen"
ENTRY = json.loads((ROOT / "data" / "sources.json").read_text())["datasets"]["frozen"]

pytestmark = pytest.mark.skipif(not (FROZEN / "gateway_sets.tsv.gz").exists(), reason="data/frozen is not present")

#: atlas -> (cells, latents)
LATENTS = {
    "pancreas_e15": (3696, ["X_bmi_joint"]),
    "pancreas_e14": (5385, ["X_bmi_joint", "gene_excluded"]),
    "gastrulation": (89267, ["X_bmi_joint", "discovery", "gene_excluded"]),
    "kidney": (126578, ["X_bmi_joint", "discovery", "gene_excluded"]),
    "wot_serum": (165892, ["X_bmi_joint", "X_train"]),
    "wot_2i": (168631, ["X_bmi_joint", "X_train"]),
}
#: expected gateway-set sizes (paper and analysis record; the kidney discovery sizes are not reported in the paper)
PAPER = {
    ("wot_serum", "MET|IPS", "frozen_full_depth"): 66,
    ("wot_2i", "MET|IPS", "frozen_full_depth"): 243,
    ("wot_serum", "MET|IPS", "count_split"): 81,
    ("wot_2i", "MET|IPS", "count_split"): 423,
    ("pancreas_e15", "Ngn3 high EP|Pre-endocrine", "frozen_full_depth"): 86,
    ("pancreas_e15", "Pre-endocrine|Alpha", "frozen_full_depth"): 159,
    ("pancreas_e15", "Pre-endocrine|Beta", "frozen_full_depth"): 162,
    ("pancreas_e14", "Ngn3 high EP|Pre-endocrine", "gene_excluded_confirmation"): 224,
    ("gastrulation", "Paraxial mesoderm|Somitic mesoderm", "discovery"): 343,
    ("gastrulation", "Paraxial mesoderm|Somitic mesoderm", "gene_excluded_confirmation"): 271,
    ("kidney", "PTS3|NewPT1", "discovery"): 2161,
    ("kidney", "PTS2|PTS1", "discovery"): 5356,
    ("kidney", "DCT|DCT-CNT", "discovery"): 1001,
}


def test_checksums_match_registry():
    names = {e["name"] for e in ENTRY["files"]}
    assert names == {f"{a}.npz" for a in LATENTS} | {"gateway_sets.tsv.gz"}
    for e in ENTRY["files"]:
        p = FROZEN / e["name"]
        assert p.stat().st_size == e["bytes"], e["name"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == e["sha256"], e["name"]
        assert p.stat().st_size < 50_000_000


def test_latent_layout():
    for atlas, (n, keys) in LATENTS.items():
        with np.load(FROZEN / f"{atlas}.npz") as z:
            names = z["obs_names"]
            assert names.shape == (n,) and np.unique(names).size == n, atlas
            for k in keys:
                Z = z[k]
                assert Z.dtype == np.float32 and Z.shape == (n, 10), (atlas, k)
            assert np.isfinite(z["X_bmi_joint"]).all()
            if "gene_excluded" in keys:
                assert np.isfinite(z["gene_excluded"]).all()
                assert z["gene_excluded_genes"].size in (91, 159, 61)
            if "is_discovery" in z.files:  # held-out designs: discovery latents are defined for discovery cells
                isd = z["is_discovery"]
                assert np.isfinite(z["discovery"][isd]).all()


def test_cell_sets():
    T = pd.read_csv(FROZEN / "gateway_sets.tsv.gz", sep="\t")
    assert list(T.columns) == ["atlas", "boundary", "set_type", "cell"]
    n = T.groupby(["atlas", "boundary", "set_type"]).size()
    for key, size in PAPER.items():
        assert n[key] == size, key
    contact = T[T.set_type == "contact_frozen_full_depth"]
    assert contact.groupby(["atlas", "boundary"]).ngroups == 27
    assert T[T.set_type == "frozen_full_depth"].groupby(["atlas", "boundary"]).ngroups == 23
    for atlas, sub in T.groupby("atlas"):
        with np.load(FROZEN / f"{atlas}.npz") as z:
            names = pd.Index(z["obs_names"])
            isd = z["is_discovery"] if "is_discovery" in z.files else None
        pos = names.get_indexer(sub["cell"])
        assert (pos >= 0).all(), atlas
        if isd is not None:  # held-out designs: each set lies in its own unit
            st = sub["set_type"].str.replace("contact_", "", regex=False).to_numpy()
            assert isd[pos[st == "discovery"]].all()
            assert not isd[pos[st == "gene_excluded_confirmation"]].any()
    gw = T[~T.set_type.str.startswith("contact_")]
    for (atlas, bd, st), cells in gw.groupby(["atlas", "boundary", "set_type"])["cell"]:
        ct = T[(T.atlas == atlas) & (T.boundary == bd) & (T.set_type == "contact_" + st)]["cell"]
        assert set(cells) <= set(ct), (atlas, bd, st)
