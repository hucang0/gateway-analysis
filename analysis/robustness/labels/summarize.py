"""Label-sensitivity summaries (Supplementary Fig. S11): interface-test Jaccard and bell-gene overlap with
seed-bootstrap CIs; verdict per boundary.

    python summarize.py

Reads gate1_frozen_runs.csv, gate1_train_runs_*.csv, gate2_runs_*.csv and gate2/*.csv.gz.
Writes summary_gate1.csv, summary_gate2.csv, label_sensitivity_verdict.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

STEP = P.out("labels")
G2 = STEP / "gate2"
B = 10000


def boot_ci(x, seed=7):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    if x.size == 1:
        return (x[0], np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, x.size, size=(B, x.size))].mean(axis=1)
    return (x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975))


def summarize_gate1(df: pd.DataFrame, rep: str) -> pd.DataFrame:
    rows = []
    df = df.copy()
    base = df[df["perturbation"] == "none"].set_index("boundary")["n_gateway"]
    df["recall_G0"] = df["n_overlap_gw"] / df["boundary"].map(base)
    df["containment"] = np.where(df["n_gateway"] > 0, df["n_overlap_gw"] / df["n_gateway"].clip(lower=1), np.nan)
    for (bd, kind, lev), g in df.groupby(["boundary", "perturbation", "level"], sort=False):
        mj, lo, hi = boot_ci(g["jaccard_gw"])
        rows.append({"rep": rep, "boundary": bd, "perturbation": kind, "level": lev, "n_runs": len(g), "gate1_pass": f"{int(g['passed'].sum())}/{len(g)}",
                     "n_relabeled_mean": g["n_changed"].mean(), "n_gateway_mean": g["n_gateway"].mean(), "n_gateway_range": f"{g['n_gateway'].min()}–{g['n_gateway'].max()}",
                     "jaccard_mean": mj, "jaccard_ci_lo": lo, "jaccard_ci_hi": hi, "jaccard_min": g["jaccard_gw"].min(), "jaccard_max": g["jaccard_gw"].max(),
                     "recall_G0_mean_passing": g.loc[g["passed"], "recall_G0"].mean(), "containment_mean_passing": g.loc[g["passed"], "containment"].mean(),
                     "flagged_runs": int(g["flagged_third_state"].sum())})
    return pd.DataFrame(rows)


def calls(bd, tag):
    f = G2 / f"{bd}__{tag}.csv.gz"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    return set(t.loc[t["bell"].astype(bool), "gene"]), set(t.loc[t["valley"].astype(bool), "gene"])


def overlap(s0, s1):
    if not s0:
        return np.nan, np.nan
    return len(s0 & s1) / len(s0), (len(s0 & s1) / len(s0 | s1)) if (s0 | s1) else np.nan


def summarize_gate2() -> pd.DataFrame:
    files = sorted(STEP.glob("gate1_train_runs_*.csv"))
    if not files:
        return pd.DataFrame()
    R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    R = R[R["perturbation"].isin(["none", "flip", "leiden_r1"])]
    # keep runs whose program-test output exists (or whose interface test failed: empty bell set)
    done = R.apply(lambda r: (not r["passed"]) or (G2 / f"{r['boundary']}__{r['tag']}.csv.gz").exists(), axis=1)
    R = R[done]
    per = []
    for _, r in R.iterrows():
        base = calls(r["boundary"], "none")
        cur = calls(r["boundary"], r["tag"]) if r["passed"] else (set(), set())
        if base is None or cur is None:
            continue
        rb, jb = overlap(base[0], cur[0])
        rv, jv = overlap(base[1], cur[1])
        per.append({**r.to_dict(), "n_bell0": len(base[0]), "n_bell": len(cur[0]), "n_valley": len(cur[1]), "bell_recall": rb, "bell_jaccard": jb, "valley_recall": rv, "valley_jaccard": jv,
                    "T": len(cur[0]) + len(cur[1])})
    P = pd.DataFrame(per)
    P.to_csv(STEP / "gate2_overlap_per_run.csv", index=False)
    rows = []
    for (bd, kind, lev), g in P.groupby(["boundary", "perturbation", "level"], sort=False):
        out = {"boundary": bd, "perturbation": kind, "level": lev, "n_runs": len(g), "gate1_pass_train": f"{int(g['passed'].sum())}/{len(g)}",
               "n_gateway_mean": g["n_gateway"].mean(), "gw_jaccard_mean": g["jaccard_gw"].mean(), "n_bell0": int(g["n_bell0"].iloc[0]),
               "n_bell_mean": g["n_bell"].mean(), "n_bell_range": f"{g['n_bell'].min()}–{g['n_bell'].max()}", "T_mean": g["T"].mean()}
        for met in ("bell_recall", "bell_jaccard", "valley_recall", "valley_jaccard"):
            m, lo, hi = boot_ci(g[met])
            out.update({f"{met}_mean": m, f"{met}_ci_lo": lo, f"{met}_ci_hi": hi, f"{met}_min": g[met].min()})
        rows.append(out)
    return pd.DataFrame(rows)


def main():
    S1 = [summarize_gate1(pd.read_csv(STEP / "gate1_frozen_runs.csv"), "frozen X_bmi_joint")]
    for f in sorted(STEP.glob("gate1_train_runs_*.csv")):
        d = pd.read_csv(f)
        S1.append(summarize_gate1(d[d["perturbation"] != "sweep"], "training fold Z_train"))
    S1 = pd.concat(S1, ignore_index=True)
    S1.to_csv(STEP / "summary_gate1.csv", index=False)
    S2 = summarize_gate2()
    S2.to_csv(STEP / "summary_gate2.csv", index=False)
    # criterion [P]: flip 10%, frozen, mean Jaccard >= 0.5 per boundary
    v = S1[(S1["rep"] == "frozen X_bmi_joint") & (S1["perturbation"] == "flip") & (S1["level"] == 0.10)].copy()
    v["meets_P"] = v["jaccard_mean"] >= 0.5
    tr = S1[(S1["rep"] == "training fold Z_train") & (S1["perturbation"] == "flip") & (S1["level"] == 0.10)].set_index("boundary")
    v["jaccard_mean_train"] = v["boundary"].map(tr["jaccard_mean"]) if len(tr) else np.nan
    lei = S1[(S1["rep"] == "frozen X_bmi_joint") & (S1["perturbation"] == "leiden_r1")].set_index("boundary")
    v["leiden_r1_pass"] = v["boundary"].map(lei["gate1_pass"])
    lei0 = pd.read_csv(STEP / "gate1_frozen_runs.csv")
    lei0 = lei0[(lei0["perturbation"] == "leiden_r1") & (lei0["seed"] == 0)].set_index("boundary")
    v["leiden_r1_seed0_pass"] = v["boundary"].map(lei0["passed"])
    v["annotation_sensitive"] = (~v["meets_P"]) | (~v["leiden_r1_seed0_pass"].astype(bool))
    v.to_csv(STEP / "label_sensitivity_verdict.csv", index=False)
    pd.set_option("display.width", 250)
    print(S1[["rep", "boundary", "perturbation", "level", "gate1_pass", "n_relabeled_mean", "n_gateway_mean", "jaccard_mean", "jaccard_ci_lo", "jaccard_ci_hi", "jaccard_min"]].round(3).to_string())
    if len(S2):
        print(S2[["boundary", "perturbation", "level", "gate1_pass_train", "n_bell0", "n_bell_mean", "bell_recall_mean", "bell_recall_ci_lo", "bell_recall_ci_hi", "bell_jaccard_mean", "T_mean"]].round(3).to_string())
    print(v[["boundary", "jaccard_mean", "jaccard_ci_lo", "jaccard_ci_hi", "meets_P", "jaccard_mean_train", "leiden_r1_pass", "leiden_r1_seed0_pass", "annotation_sensitive"]].round(3).to_string())


if __name__ == "__main__":
    main()
