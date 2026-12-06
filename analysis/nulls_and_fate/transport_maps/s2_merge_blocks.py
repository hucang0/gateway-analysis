"""Merge: move the block maps into tmaps/, rebuild the full _g.txt and the run record.

- Windows 0.0->5.0 come from the sequential run (s2_compute_tmaps_2i.py, stopped by hand after
  window 4.5->5.0 was written); 5.0->18.0 from three day-blocks (s2_compute_tmaps_2i_block.py).
- _g.txt is rebuilt as wot writes it: concatenation of every map's obs (g0..g3) in window order,
  tab-separated, index label 'id'.
- Checks: exactly 38 consecutive windows, no window computed twice.
- Run record results/s2_tmaps_2i_run.json: timing of the sequential part from its progress log, of the
  blocks from their run records; parameters.json is rewritten for the merged folder.

Run once, after s2_compute_tmaps_2i.py (stopped after day 5.0) and the three s2_compute_tmaps_2i_block.py
runs (A: 5.0 7.5, B: 7.5 15.5, C: 15.5 18.0) have finished. Not needed when s2_compute_tmaps_2i.py runs to the end.
"""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime

import anndata as ad
import pandas as pd

from common import HVG, LOGS, OT_PARAMS, OUT, RES, TMAP_DIR_NEW, TMAP_PREFIX_NEW, log, parse_tmap_windows, write_json

BLOCKS = ["A", "B", "C"]


def main():
    """Move the block maps into tmaps/, check the 38 windows, rebuild _g.txt and the run record."""
    moved = []
    for b in BLOCKS:
        bdir = OUT / "tmaps_blocks" / b
        for w in parse_tmap_windows(bdir, TMAP_PREFIX_NEW):
            dst = TMAP_DIR_NEW / w["path"].name
            if dst.exists():
                raise RuntimeError(f"{dst.name} exists already (computed twice?)")
            shutil.move(str(w["path"]), dst)
            moved.append((b, w["path"].name))
    wins = parse_tmap_windows(TMAP_DIR_NEW, TMAP_PREFIX_NEW)
    assert len(wins) == 38, len(wins)
    assert all(abs(wins[i]["t2"] - wins[i + 1]["t1"]) < 1e-9 for i in range(37))
    frames = []
    for w in wins:
        a = ad.read_h5ad(w["path"], backed="r")
        frames.append(a.obs.copy())
        a.file.close()
    g = pd.concat(frames, copy=False)
    g.to_csv(TMAP_DIR_NEW / f"{TMAP_PREFIX_NEW}_g.txt", sep="\t", index_label="id")

    # run record: sequential part timed from its progress log, blocks from their json
    seq = json.loads((RES / "s2_tmaps_2i_run.json").read_text())
    lines = (LOGS / "s2_tmaps_2i_progress.log").read_text().splitlines()
    ts = [(datetime.strptime(l[:19], "%Y-%m-%d %H:%M:%S"), l) for l in lines if " wot INFO Computing" in l]
    t_first = ts[0][0]
    t_5 = [t for t, l in ts if re.search(r"from 5\.0 to", l)][0]
    # duration of each sequential window = time to the next "Computing" line; the first 10 windows are 0.0->5.0
    seq_windows = []
    for (t_a, l_a), (t_b, _) in zip(ts, ts[1:]):
        m = re.search(r"from ([0-9.]+) to ([0-9.]+)", l_a)
        seq_windows.append({"t1": float(m.group(1)), "t2": float(m.group(2)), "seconds": (t_b - t_a).total_seconds()})
    blocks = {b: json.loads((RES / f"s2_block_{b}_run.json").read_text()) for b in BLOCKS}
    block_start = min(datetime.strptime(v["started"], "%Y-%m-%d %H:%M:%S") for v in blocks.values())
    block_end = max(datetime.strptime(v["finished"], "%Y-%m-%d %H:%M:%S") for v in blocks.values())
    seq.update({
        "mode": "sequential compute_all_transport_maps for windows 0.0->5.0 (stopped by hand during 5.0->5.5), "
                "then three day-blocks in parallel (4 threads each) for 5.0->18.0",
        "sequential_part": {"windows": seq_windows[:10], "seconds": (t_5 - t_first).total_seconds(), "threads": 12},
        "blocks": {b: {k: v[k] for k in ("first_day", "last_day", "days", "n_cells_in_block", "compute_seconds", "started", "finished")}
                   for b, v in blocks.items()},
        "block_wall_seconds": (block_end - block_start).total_seconds(),
        "compute_seconds": (t_5 - t_first).total_seconds() + (block_end - block_start).total_seconds(),
        "wall_clock_first_window_to_last_map": (block_end - t_first).total_seconds(),
        "finished": block_end.strftime("%Y-%m-%d %H:%M:%S"),
        "moved_from_blocks": moved,
    })
    write_json(RES / "s2_tmaps_2i_run.json", seq)
    days = sorted({w["t1"] for w in wins} | {w["t2"] for w in wins})
    (TMAP_DIR_NEW / "parameters.json").write_text(json.dumps({
        "condition": "2i", "space": "expression (raw UMI counts, 1,479 HVGs, local_pca=30)",
        "epsilon": OT_PARAMS["epsilon"], "lambda1": OT_PARAMS["lambda1"], "lambda2": OT_PARAMS["lambda2"],
        "growth_iters": OT_PARAMS["growth_iters"], "local_pca": OT_PARAMS["local_pca"],
        "n_cells": int(seq["adata_shape"][0]), "n_days": len(days), "n_tmaps": len(wins), "days": days,
        "input": str(HVG["2i"]), "growth_prior": "growth_gs_init.txt (cell_growth_rate)",
        "wot_version": seq["versions"].get("wot"),
        "g_txt": "rebuilt from the maps' obs (g0 = prior, g1-g2 = learned iterates, g3 = final row sums), as wot writes it",
    }, indent=2))
    log("merged", len(moved), "block maps; 38 windows;", "_g.txt rows", len(g))


if __name__ == "__main__":
    main()
