#!/usr/bin/env python
"""Are the original BMI-scVI models (X_bmi_joint) and the scVI latents trained on comparable inputs and budgets?

For both WOT conditions: same HVG input file (sha256, shape, cell order), same architecture and training settings
(compared with the model's training_summary.json), lambda 0 for scVI, and the same training call (text checks of
the original training code in the archive, scvilib.py and graph_arms.py). If any check fails, the comparison is
labelled descriptive in out/verdict.json.

Inputs: archive (wot_gateway_demo/train.py, training_summary.json, HVG inputs, embeddings), the input record of
scvi_vs_bmiscvi (manifest.json, written by a run-summary script that is not shipped), the scVI latents and the
installed scvi-tools source.

    python comparability.py      -> out/comparability.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from _lib.core import data as v2data  # noqa: E402

TAG = "comparability"
man_sv = json.loads((C.SV / "manifest.json").read_text())
man_sv = man_sv.get("inputs", man_sv) if isinstance(man_sv, dict) else {}


def flat(d, pre=""):
    """Flatten a nested dict to {"a/b/c": value}."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "/"))
        else:
            out[pre + k] = v
    return out


man_svf = flat(json.loads((C.SV / "manifest.json").read_text()))


def from_sv_manifest(rel: str):
    for k, v in man_svf.items():
        if k.endswith(rel):
            return v
    return None


def src_text(p: Path) -> str:
    return p.read_text()


hist_code = src_text(C.WOT_DEMO / "wot_gateway_demo/train.py")
sv_code = src_text(C.CODE_SV / "scvilib.py")
graph_code = src_text(P.ANALYSIS / "representations/graph_comparison/graph_arms.py")
graph_seeds = src_text(P.ANALYSIS / "representations/graph_comparison/run_real_seeds.py")
trainrunner = (Path(importlib.util.find_spec("scvi").origin).parent / "train/_trainrunner.py").read_text()

rep = {"items": {}, "not_checkable": [], "notes": []}
all_ok = True
for cond in C.CONDS:
    hs = json.loads((C.WOT_DEMO / f"outputs/wot_{cond}/trained/training_summary.json").read_text())
    hc = hs["config"]
    vin = C.vae_input(cond)
    sha = C.sha256(vin)
    sha_sv = from_sv_manifest(f"traj_hvg_{cond}.h5ad")
    with h5py.File(vin, "r") as f:
        has_counts = "counts" in f["layers"]
        shape = tuple(int(x) for x in f["layers"]["counts"].attrs["shape"]) if has_counts else None
    names = v2data.read_obs_names(str(C.embedding(cond)))
    names_hash = hashlib.sha256("\n".join(map(str, names)).encode()).hexdigest()
    names_vae = v2data.read_obs_names(str(vin))
    r = {"frozen_bmi": {"input_h5ad": hc["input_h5ad"], "n_latent": hc["n_latent"], "n_hidden": hc["n_hidden"],
                        "n_layers": hc["n_layers"], "epochs_max": hc["epochs"], "batch_size": hc["batch_size"],
                        "lr": hc["learning_rate"], "early_stopping": hc["early_stopping"],
                        "patience": hc["early_stopping_patience"], "lambda_bmi": hc["lambda_bmi"],
                        "training_seed": hc["random_seed"], "n_genes_hvg": hs["n_genes_hvg"], "n_cells": hs["n_cells"]},
         "vae_input": {"path": str(vin.relative_to(P.ORIGINAL_ROOT)), "sha256": sha, "sha256_in_scvi_vs_bmiscvi_manifest": sha_sv,
                       "sha256_matches_scvi_vs_bmiscvi": sha == sha_sv, "layer_counts_present": has_counts, "shape": shape,
                       "obs_order_equals_embedding": bool(np.array_equal(names_vae, names))},
         "scvi": {}}
    ok_c = (has_counts and shape is not None and shape[1] == hs["n_genes_hvg"] and shape[0] == hs["n_cells"]
            and r["vae_input"]["obs_order_equals_embedding"] and (sha_sv is None or sha == sha_sv)
            and Path(hc["input_h5ad"]).name == vin.name)
    for arm in C.SCVI:
        p = C.latent_path(cond, arm)
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        prof = meta["profile"]
        chk = {
            "latent": str(p.relative_to(P.WORK)), "sha256": C.sha256(p),
            "obs_hash_equals_embedding": str(z["obs_names_sha256"]) == names_hash,
            "lambda": meta.get("lambda"), "lambda_is_0": float(meta.get("lambda", -1)) == 0.0,
            "n_latent": prof["n_latent"] == hc["n_latent"], "n_hidden": prof["n_hidden"] == hc["n_hidden"],
            "n_layers": prof["n_layers"] == hc["n_layers"], "epochs_max": prof["epochs"] == hc["epochs"],
            "batch_size": prof["batch_size"] == hc["batch_size"], "lr": float(prof["lr"]) == float(hc["learning_rate"]),
            "patience": prof["patience"] == hc["early_stopping_patience"],
            "early_stopping": bool(prof.get("early_stopping", True)) == bool(hc["early_stopping"]),
            "epochs_run": meta.get("epochs"), "Z_shape": list(z["Z"].shape),
            "vae_input_recorded": meta.get("vae_input"),
        }
        if cond == "serum":
            chk["vae_input_source"] = "graph_comparison/run_real_seeds.py: VAE = data/prepared/traj_hvg_serum.h5ad (layer counts via graphs.read_counts_rows)"
            chk["vae_input_ok"] = "traj_hvg_serum.h5ad" in graph_seeds
            chk["early_stopping_source"] = "graph_comparison/graph_arms.train_arm hard-codes early_stopping=True (profile lacks the key)"
        else:
            chk["vae_input_ok"] = str(meta.get("vae_input", "")).endswith(f"traj_hvg_{cond}.h5ad") and meta.get("vae_input_layer") == "counts"
        flags = [chk[k] for k in ("obs_hash_equals_embedding", "lambda_is_0", "n_latent", "n_hidden", "n_layers", "epochs_max",
                                  "batch_size", "lr", "patience", "early_stopping", "vae_input_ok")]
        chk["all_ok"] = bool(all(flags))
        ok_c &= chk["all_ok"]
        r["scvi"][arm] = chk
    r["all_ok"] = bool(ok_c)
    all_ok &= ok_c
    rep["items"][cond] = r

calls = {
    "historical_check_val_every_n_epoch_5": "check_val_every_n_epoch=5" in hist_code,
    "scvilib_check_val_every_n_epoch_5": "check_val_every_n_epoch=5" in sv_code,
    "graphlib_check_val_every_n_epoch_5": "check_val_every_n_epoch=5" in graph_code,
    "historical_export_get_latent_after_train": "model.get_latent_representation()" in hist_code,
    "scvi_trainrunner_sets_module_eval_after_training": bool(re.search(r"self\.model\.module\.eval\(\)", trainrunner)),
    "scvilib_export_eval": "model.module.eval()" in sv_code, "graphlib_export_eval": "model.module.eval()" in graph_code,
    "same_model_class": all("BmiSCVI(" in t for t in (hist_code, sv_code, graph_code)),
}
rep["training_call"] = calls
all_ok &= all(calls.values())
rep["not_checkable"] = [
    "Epochs actually run by the frozen BMI-scVI (not recorded in training_summary.json; same max 400 and early-stopping rule).",
    "scvi-tools version of the historical run (March 2026) vs 1.3.3 used for the scVI fits.",
]
rep["notes"] = [
    "BMI-scVI additionally reads its co-detection graph from traj_full_{cond}.h5ad (all 19,089 genes, tau 1); that graph is the "
    "treatment being compared, not a difference in VAE input.",
    "One frozen BMI fit (training seed 42) vs three scVI seeds (0, 1, 2): BMI training-seed variability is not captured.",
]
rep["comparable"] = bool(all_ok)
rep["label"] = "inferential (decision criterion applies)" if all_ok else "DESCRIPTIVE (comparability check failed)"
C.save_json(C.OUT / "comparability.json", rep)
C.log(TAG, f"comparable={all_ok}; {json.dumps({c: rep['items'][c]['all_ok'] for c in C.CONDS})}; calls={calls}")
