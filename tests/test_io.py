"""h5ad readers: categorical obs columns in both on-disk layouts, plain columns and obs names."""

import h5py
import numpy as np

from gateway import io


def _write(path, legacy: bool):
    cats = np.array([b"Epiblast", b"Primitive Streak"])
    codes = np.array([0, 1, 0, -1], dtype=np.int8)
    with h5py.File(path, "w") as f:
        obs = f.create_group("obs")
        obs.attrs["_index"] = "index"
        obs.create_dataset("index", data=np.array([b"c1", b"c2", b"c3", b"c4"]))
        obs.create_dataset("sample", data=np.array([1, 1, 2, 2]))
        if legacy:  # anndata < 0.8: codes in obs/<key>, categories in obs/__categories/<key>
            obs.create_dataset("celltype", data=codes)
            obs.create_group("__categories").create_dataset("celltype", data=cats)
        else:  # anndata >= 0.8
            g = obs.create_group("celltype")
            g.create_dataset("codes", data=codes)
            g.create_dataset("categories", data=cats)


def test_read_obs_column_decodes_both_categorical_layouts(tmp_path):
    expected = np.array(["Epiblast", "Primitive Streak", "Epiblast", ""])
    for legacy in (False, True):
        p = tmp_path / f"obs_{legacy}.h5ad"
        _write(p, legacy)
        assert np.array_equal(io.read_obs_column(p, "celltype"), expected)
        assert np.array_equal(io.read_obs_column(p, "sample"), np.array([1, 1, 2, 2]))
        assert np.array_equal(io.read_obs_names(p), np.array(["c1", "c2", "c3", "c4"]))
