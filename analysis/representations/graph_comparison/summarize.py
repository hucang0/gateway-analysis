#!/usr/bin/env python
"""Write v2gates/sim_gate_rows.csv, v2gates/sim_gate_summary.csv (read by Extended Data Fig. 5,
figS4_graph_comparison.py) and v2gates/sim_gate_paired.csv, and print summary tables from the stored CSV/JSON
results (no new computation). v2gates/ is the output folder of v2_gate_eval.py.

    python summarize.py [sims] [gates] [real]     (default: all three; needs the package tabulate for to_markdown)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import graph_arms as K  # noqa: E402

S = K.STEP
ARMS = ["PCA", "scVI", "MSE", "Pearson", "BMI", "BMI_tau1"]


def md(df, floatfmt=3):
    return df.to_markdown(index=False, floatfmt=f".{floatfmt}f")


def sim_tables():
    """Print AUPRC means, verdicts and paired differences of the simulations (outputs of evaluate.py)."""
    df = pd.read_csv(S / "sim_auprc.csv")
    for label, reps in (("primary (reps 0-2)", [0, 1, 2]), ("secondary (reps 0-9)", list(range(10)))):
        d = df[df.rep.isin(reps)]
        t = d.groupby(["regime", "arm"]).auprc.agg(["mean", "std", "count"]).reset_index()
        w = t.pivot(index="regime", columns="arm", values="mean")[ARMS].reindex(["P1", "ED", "REV"])
        print(f"\nAUPRC mean, {label}\n")
        print(w.reset_index().to_markdown(index=False, floatfmt=".3f"))
    v = pd.read_csv(S / "sim_verdict.csv")
    print("\nVerdicts\n")
    print(md(v[["regime", "set", "bmi_arm", "best_comparator", "auprc_bmi", "auprc_best", "mean_diff", "ci_lo", "ci_hi", "n_pos", "n", "verdict"]]))
    p = pd.read_csv(S / "sim_paired_differences.csv")
    p = p[p.arm == "BMI"]
    print("\nBMI(tau2) - X, all comparators\n")
    print(md(p[["regime", "set", "vs", "mean_diff", "ci_lo", "ci_hi", "n_pos", "n"]]))


def gate_tables():
    """Interface-test detection, F1 and (when run) program-test readouts per regime and arm, and the paired F1
    difference of each BMI arm against the best comparator by mean F1 (95% t interval, as in evaluate.py)."""
    rows = []
    for f in sorted((S / "v2gates").glob("sim_*_rep*.json")):
        d = json.loads(f.read_text())
        for a, r in d["arms"].items():
            rows.append(dict(regime=d["regime"], rep=d["rep"], arm=a, **r))
    if not rows:
        return
    g = pd.DataFrame(rows)
    g.to_csv(S / "v2gates" / "sim_gate_rows.csv", index=False)
    aggs = dict(n=("passed", "size"), detected=("passed", "sum"), n_gateway_median=("n_gateway", "median"),
                f1_mean=("f1", "mean"), precision_mean=("precision", "mean"), recall_mean=("recall", "mean"))
    if "peak_recall" in g:  # only when the gene test (fixed offset) was run
        aggs.update(peak_recall_mean=("peak_recall", "mean"), emp_fdr_mean=("emp_fdr", "mean"))
    summ = g.groupby(["regime", "arm"]).agg(**aggs).reset_index()
    summ.to_csv(S / "v2gates" / "sim_gate_summary.csv", index=False)
    print("\nInterface test (locked) in simulations\n")
    print(md(summ))
    W = g.pivot_table(index=["regime", "rep"], columns="arm", values="f1")
    out = []
    for reg in ["P1", "ED", "REV"]:
        if reg not in W.index.get_level_values(0):
            continue
        for label, reps in (("primary_reps0-2", [0, 1, 2]), ("secondary_reps0-9", list(range(10)))):
            Wr = W.loc[reg].reindex(reps).dropna()
            if len(Wr) < len(reps):
                continue
            best = Wr[["scVI", "PCA", "MSE", "Pearson"]].mean().idxmax()
            for bmi in ("BMI", "BMI_tau1"):
                m, lo, hi, npos, n = K.tci(Wr[bmi] - Wr[best])
                out.append(dict(regime=reg, set=label, bmi_arm=bmi, best_comparator_by_F1=best, f1_bmi=Wr[bmi].mean(),
                                f1_best=Wr[best].mean(), mean_diff=m, ci_lo=lo, ci_hi=hi, n_pos=npos, n=n,
                                verdict="ahead" if lo > 0 else ("behind" if hi < 0 else "not resolved")))
    o = pd.DataFrame(out)
    o.to_csv(S / "v2gates" / "sim_gate_paired.csv", index=False)
    print("\nInterface-test F1 (paired)\n")
    print(md(o))


def real_tables():
    """Print the real-data diagnostics, interface-test results and Jaccard tables if present."""
    p = S / "real_diagnostics.csv"
    if p.exists():
        d = pd.read_csv(p)
        cols = ["J_AB", "rho_A", "rho_B", "C3_size", "C5_size", "C5_third_label_share", "n_s0_ge_0p2", "knn_label_purity",
                "latent_mean_sq_pair_dist", "graph_contrast_BMI", "graph_contrast_MSE", "graph_contrast_Pearson"]
        if "sample_mixing_entropy_norm" in d:
            cols.append("sample_mixing_entropy_norm")
        t = d.groupby(["dataset", "arm"])[cols].mean().reset_index()
        print("\nReal diagnostics (mean over seeds)\n")
        print(md(t))
    p = S / "v2gates" / "real_gate1.csv"
    if p.exists():
        d = pd.read_csv(p)
        print("\nInterface test on real data\n")
        print(md(d[["dataset", "arm", "seed", "passed", "coherence_pass", "coh_J", "n_contact", "n_components", "n_gateway",
                    "flagged_third_state", "assort_p", "component_sizes"]]))
    for f in ("real_seed_jaccard.csv", "real_cross_arm_jaccard.csv", "v2gates/real_gate1_jaccard.csv", "graph_hubness.csv"):
        if (S / f).exists():
            print(f"\n{f}\n")
            print(md(pd.read_csv(S / f)))


if __name__ == "__main__":
    what = sys.argv[1:] or ["sims", "gates", "real"]
    if "sims" in what:
        sim_tables()
    if "gates" in what:
        gate_tables()
    if "real" in what:
        real_tables()
