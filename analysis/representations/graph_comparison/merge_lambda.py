#!/usr/bin/env python
"""Assemble real/<ds>_lambda.json from run_real.py log lines and run_real_grid.py per-arm files, apply the
lambda rule (graph_arms.select_lambda), and write the seed-0 latent of each arm at lambda* (copy of the grid fit).

    python merge_lambda.py wot_serum

Reads logs/real_<ds>.log, the saved stdout of run_real.py (one JSON row per lambda fit, and the scVI seed-0 line
with P0), and real/<ds>_lambda_<arm>*.json. Writes real/<ds>_lambda.json and latents/<ds>/<arm>_seed0.npz.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import graph_arms as K  # noqa: E402

DS = sys.argv[1]
log = (K.STEP / "logs" / f"real_{DS}.log").read_text().splitlines()
rows = [json.loads(l.split("] ", 1)[1]) for l in log if l.startswith(f"[{DS}] {{")]
p0_line = [l for l in log if l.startswith(f"[{DS}] scVI seed0")][0]
import ast  # noqa: E402

P0 = ast.literal_eval(p0_line.split("P0=", 1)[1])
for f in sorted((K.STEP / "real").glob(f"{DS}_lambda_*.json")):
    rows += json.loads(f.read_text())["rows"]
seen, uniq = set(), []
for r in rows:
    if (r["arm"], r["lam"]) not in seen:
        seen.add((r["arm"], r["lam"]))
        uniq.append(r)
# R0 (scVI seed-0 validation NLL) is not logged on its own; every row gives it back as R / (1 + dR)
R0 = float(np.median([r["R"] / (1 + r["dR"]) for r in uniq]))
res = {"dataset": DS, "grid": K.LAMBDA_GRID, "budget": K.BUDGET, "R0": R0, "P0": P0, "fits": uniq,
       "lambda_star": {}, "flagged": {}, "lambda_star_sensitivity": {},
       "note": "assembled by merge_lambda.py from run_real.py log lines and run_real_grid.py outputs"}
for a in ["BMI", "MSE", "Pearson"]:
    ra = [r for r in uniq if r["arm"] == a]
    assert sorted(r["lam"] for r in ra) == K.LAMBDA_GRID, (a, [r["lam"] for r in ra])
    ls, flag = K.select_lambda(ra)
    res["lambda_star"][a], res["flagged"][a] = ls, flag
    res["lambda_star_sensitivity"][a] = {str(b): K.select_lambda(ra, b)[0] for b in (0.005, 0.02)}
    z = np.load(K.STEP / "latents" / DS / "lambda_grid" / f"{a}_lam{int(ls)}_seed0.npz")
    dst = K.STEP / "latents" / DS / f"{a}_seed0.npz"
    if not dst.exists():
        meta = json.loads(str(z["meta"]))
        np.savez_compressed(dst, Z=z["Z"], obs_names_sha256=z["obs_names_sha256"],
                            meta=json.dumps({**meta, "source": f"lambda_grid/{a}_lam{int(ls)}_seed0.npz"}))
(K.STEP / "real" / f"{DS}_lambda.json").write_text(json.dumps(res, indent=2))
print(res["lambda_star"], res["lambda_star_sensitivity"])
