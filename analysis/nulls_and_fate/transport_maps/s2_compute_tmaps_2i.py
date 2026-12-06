"""Compute all 38 2i transport maps with the serum (WOT tutorial) recipe.

Input  : traj_hvg_2i.h5ad, raw integer UMI counts on 1,479 HVGs (float64), all 168,631 cells
Growth : growth_gs_init.txt, column cell_growth_rate
Model  : wot.ot.OTModel(adata, day_field='day', growth_rate_field='cell_growth_rate',
                        local_pca=30, growth_iters=3, epsilon=0.05, lambda1=1, lambda2=50)
Call   : compute_all_transport_maps(tmap_out=tmaps/wot_tmap_expr_traj_2i)

Progress (wot INFO log with timestamps) -> logs/s2_tmaps_2i_progress.log (read by s2_merge_blocks.py)
Timing/versions/params                  -> results/s2_tmaps_2i_run.json
Maps                                    -> tmaps/wot_tmap_expr_traj_2i_<t0>_<t1>.h5ad, _g.txt, parameters.json

Run: python s2_compute_tmaps_2i.py (from this folder; stage "tmaps" of run.py). See run.py for how the
maps were produced in the original run (this script for days 0-5, s2_compute_tmaps_2i_block.py after).
"""
from __future__ import annotations

import json
import logging
import time

import wot

from common import (HVG, LOGS, OT_FIELDS, OT_PARAMS, RES, TMAP_DIR_NEW, TMAP_PREFIX_NEW, build_expression_adata,
                    log, versions, write_json)

PROGRESS = LOGS / "s2_tmaps_2i_progress.log"


def main():
    """Solve all consecutive-day windows of the 2i/LIF expression input and write the maps and a run record."""
    TMAP_DIR_NEW.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(PROGRESS)
    h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    wl = logging.getLogger("wot")
    wl.setLevel(logging.INFO)
    wl.addHandler(h)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    wl.addHandler(sh)

    run = {"input": str(HVG["2i"]), "params": OT_PARAMS, "fields": OT_FIELDS,
           "tmap_out": str(TMAP_DIR_NEW / TMAP_PREFIX_NEW), "versions": versions(),
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    adata = build_expression_adata("2i")
    run["adata_shape"] = list(adata.shape)
    run["n_days"] = int(adata.obs["day"].nunique())
    run["build_seconds"] = time.time() - t0
    log("adata", adata.shape, file=PROGRESS)

    model = wot.ot.OTModel(adata, **OT_FIELDS, **OT_PARAMS)
    run["ot_config"] = {k: v for k, v in model.ot_config.items()}
    run["solver"] = getattr(model.solver, "__name__", str(model.solver))
    write_json(RES / "s2_tmaps_2i_run.json", run)

    t1 = time.time()
    model.compute_all_transport_maps(tmap_out=str(TMAP_DIR_NEW / TMAP_PREFIX_NEW))
    run["compute_seconds"] = time.time() - t1
    run["total_seconds"] = time.time() - t0
    run["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(RES / "s2_tmaps_2i_run.json", run)

    # parameters.json alongside the maps, in the format of the stored map folders
    days = sorted(float(d) for d in set(adata.obs["day"]))
    (TMAP_DIR_NEW / "parameters.json").write_text(json.dumps({
        "condition": "2i", "space": "expression (raw UMI counts, 1,479 HVGs, local_pca=30)",
        "epsilon": OT_PARAMS["epsilon"], "lambda1": OT_PARAMS["lambda1"], "lambda2": OT_PARAMS["lambda2"],
        "growth_iters": OT_PARAMS["growth_iters"], "local_pca": OT_PARAMS["local_pca"],
        "n_cells": int(adata.n_obs), "n_days": len(days), "n_tmaps": len(days) - 1, "days": days,
        "input": str(HVG["2i"]), "growth_prior": "growth_gs_init.txt (cell_growth_rate)",
        "wot_version": run["versions"].get("wot"),
    }, indent=2))
    log("done", f"{run['compute_seconds']:.0f}s", file=PROGRESS)


if __name__ == "__main__":
    main()
