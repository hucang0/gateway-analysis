"""Block variant of s2_compute_tmaps_2i.py (used for days 5.0-18.0, with three blocks run in parallel).

Same input, growth prior and OTModel parameters as s2_compute_tmaps_2i.py, but the OTModel is
restricted to a contiguous block of days with OTModel(..., cell_day_filter=<days>), so
compute_all_transport_maps solves only the consecutive windows inside the block. Each window
uses only the cells of its two days (local PCA on those cells, growth prior per cell), so the
result is the same as in the full-model run.

Usage: python s2_compute_tmaps_2i_block.py <first_day> <last_day> <block_name>
Writes maps to tmaps_blocks/<block_name>/wot_tmap_expr_traj_2i_<t0>_<t1>.h5ad (+ _g.txt);
s2_merge_blocks.py moves them into tmaps/.
"""
from __future__ import annotations

import logging
import sys
import time

import wot

from common import LOGS, OT_FIELDS, OT_PARAMS, OUT, RES, TMAP_PREFIX_NEW, build_expression_adata, log, versions, write_json


def main(day0: float, day1: float, name: str):
    """Solve the consecutive windows between day0 and day1 (inclusive) into tmaps_blocks/<name>/."""
    out_dir = OUT / "tmaps_blocks" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = LOGS / f"s2_block_{name}_progress.log"
    h = logging.FileHandler(progress)
    h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    wl = logging.getLogger("wot")
    wl.setLevel(logging.INFO)
    wl.addHandler(h)
    run = {"block": name, "first_day": day0, "last_day": day1, "params": OT_PARAMS, "fields": OT_FIELDS,
           "versions": versions(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    adata = build_expression_adata("2i")
    all_days = sorted(float(x) for x in set(adata.obs["day"]))
    days = [d for d in all_days if day0 <= d <= day1]
    run["days"] = days
    model = wot.ot.OTModel(adata, **OT_FIELDS, **OT_PARAMS, cell_day_filter=days)
    run["n_cells_in_block"] = int(model.matrix.n_obs)
    run["ot_config"] = dict(model.ot_config)
    log(name, "days", days, "cells", model.matrix.n_obs, file=progress)
    t1 = time.time()
    model.compute_all_transport_maps(tmap_out=str(out_dir / TMAP_PREFIX_NEW))
    run["compute_seconds"] = time.time() - t1
    run["total_seconds"] = time.time() - t0
    run["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(RES / f"s2_block_{name}_run.json", run)
    log(name, "done", f"{run['compute_seconds']:.0f}s", file=progress)


if __name__ == "__main__":
    main(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
