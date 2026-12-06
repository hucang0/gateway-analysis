"""Merge the reduced k x m sweep (Extended Data Fig. 16): interface test on the full-depth latent X_bmi_joint
(sweep_frozen.py), interface test on the training-part latent Z_train and the count-split program outcome
(T = bell + valley calls, n_bell, n_valley), both from robustness/labels/gate2.py (gate1_train_runs_*.csv and
labels/gate2/*.json).

    python summarize_sweep.py      -> work_dir/parameters/sweep_summary.csv (read by figS11_labels_params.py)

Columns prefixed ``frozen_`` refer to the full-depth latent, ``train_`` to the training-part latent. A run whose
interface test fails on Z_train has T = 0 ("no interface"); a passing run without program-test output is "pending".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("parameters")
S_LABELS = P.out("labels")


def main():
    """Join the full-depth and training-part rows on boundary, k and m and write sweep_summary.csv."""
    F = pd.read_csv(STEP / "sweep_gate1_frozen.csv")
    F = F.rename(columns={c: f"frozen_{c}" for c in F.columns if c not in ("boundary", "dataset", "k", "m")}).drop(columns=["frozen_rep"])
    rows = []
    for f in sorted(S_LABELS.glob("gate1_train_runs_*.csv")):
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            if r["perturbation"] == "sweep":
                k, m = int(r["k"]), int(r["m"])
            elif r["perturbation"] == "none":
                k, m = 30, 3  # the unperturbed run is the locked setting of the sweep
            else:
                continue
            j = S_LABELS / "gate2" / f"{r['boundary']}__{r['tag']}.json"
            g = json.load(open(j)) if j.exists() else {}
            rows.append({"boundary": r["boundary"], "k": k, "m": m, "train_passed": r["passed"], "train_n_contact": r["n_contact"], "train_n_gateway": r["n_gateway"],
                         "train_jaccard_vs_k30m3": r["jaccard_gw"], "train_flagged": r["flagged_third_state"],
                         "T": g.get("T", 0 if not r["passed"] else None), "n_bell": g.get("n_bell", 0 if not r["passed"] else None),
                         "n_valley": g.get("n_valley", 0 if not r["passed"] else None), "n_genes_tested": g.get("n_genes_tested"),
                         "program_outcome": ("no interface" if not r["passed"] else (f"T = {g['T']}" if g else "pending"))})
    T = pd.DataFrame(rows)
    out = F.merge(T, on=["boundary", "k", "m"], how="left") if len(T) else F
    out = out.sort_values(["boundary", "k", "m"])
    out.to_csv(STEP / "sweep_summary.csv", index=False)
    cols = [c for c in ["boundary", "k", "m", "frozen_passed", "frozen_n_gateway", "frozen_jaccard_gw", "train_passed", "train_n_gateway", "train_jaccard_vs_k30m3", "T", "n_bell", "n_valley", "program_outcome"] if c in out.columns]
    print(out[cols].to_string())


if __name__ == "__main__":
    main()
