#!/usr/bin/env python
"""Driver of the WOT fate comparison by representation: comparability check, ranking scores + set checks, analysis,
figure (Supplementary Note 3; Extended Data Fig. 10 a-f, figS7_scvi_vs_bmiscvi.py; result table R7).

Asks whether the gateway cells selected on BMI-scVI are more enriched for iPSC fate than those selected on scVI, with
the WOT same-day statistic A1 (nulls_and_fate/wot_sameday) on the MET-labelled members. Needs the outputs of
nulls_and_fate/wot_sameday, nulls_and_fate/transport_maps, comparators (contact_sets), scvi_vs_bmiscvi (gate1_loc.py
sets, manifest.json, wot_2i latents) and graph_comparison (wot_serum scVI latents); archive (WOT embeddings).

    nice python run.py      -> work_dir/fate_by_representation/out/, logs/<step>.log
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

PY = P.PYTHON
HERE = Path(__file__).resolve().parent
LOGS = P.out("fate_by_representation") / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
for args in (["comparability.py"], ["prep_scores.py", "serum"], ["prep_scores.py", "2i"], ["analyze.py"], ["figure.py"]):
    name = "_".join(a.removesuffix(".py") for a in args)
    with open(LOGS / f"{name}.log", "w") as fh:
        rc = subprocess.run([PY, str(HERE / args[0]), *args[1:]], stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc:
        sys.exit(f"{name} failed (see logs/{name}.log)")
