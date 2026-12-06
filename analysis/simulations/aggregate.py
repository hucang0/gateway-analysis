"""Aggregate per-unit JSON results into tidy CSVs and summaries (Fig. 2a, Extended Data Fig. 2).

Reads <work>/simulations/out/units/*/*.json (pipeline.stage_b); writes results_replicates.csv and the
summary_*.csv tables in <work>/simulations/. Run through ``python run.py aggregate``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as PL  # noqa: E402

OUT = PL.STEP / "out"


def wilson(k, n, a=0.05):
    """Wilson score interval (level 1 - a) for k successes out of n; (NaN, NaN) if n = 0."""
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - a / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def boot(values_by_rep, stat, B=2000, seed=0):
    """Percentile bootstrap over replicates. values_by_rep: list of per-replicate inputs for ``stat``."""
    n = len(values_by_rep)
    if n == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        out.append(stat([values_by_rep[i] for i in idx]))
    return (float(np.nanquantile(out, 0.025)), float(np.nanquantile(out, 0.975)))


def load_rows():
    """All unit rows as one DataFrame, with the config metadata (scenario, family, n_T, amplitude, ...)
    merged in. ``program`` counts only for pairs that passed the interface test. Unreadable unit files
    (for example a file being written) are skipped."""
    rows = []
    for f in sorted((OUT / "units").glob("*/*.json")):
        try:
            rows.extend(json.loads(f.read_text()))
        except Exception:
            pass
    D = pd.DataFrame(rows)
    if D.empty:
        return D
    meta = []
    for name in D["config"].unique():
        c = PL.CONFIGS[name]
        kw = dict(c["kw"])
        if c.get("ed"):
            kw.update({"ed_regime": c["ed"]["regime"], "n_T": c["ed"]["n_T"]})
        meta.append(dict(config=name, scenario=c["scenario"], family=c["family"], n_T_cfg=kw.get("n_T", np.nan),
                         amplitude=kw.get("amplitude", np.nan), capture=kw.get("capture", 1.0), N=kw.get("n_cells", kw.get("N", 5000)),
                         pulse_center=kw.get("pulse_center", np.nan), label_noise=kw.get("label_noise", np.nan),
                         n_fates=kw.get("n_fates", np.nan), speed=kw.get("speed", np.nan), iffl=kw.get("iffl", np.nan)))
    D = D.merge(pd.DataFrame(meta), on="config", how="left")
    if "program" not in D:
        D["program"] = False
    D["program"] = D["program"].fillna(False).astype(bool) & D["passed"].astype(bool)
    D["gate2_done"] = D["passed"].astype(bool) & D.get("p_boundary", pd.Series(np.nan, index=D.index)).notna() if "p_boundary" in D else False
    return D


def _rate_row(g, col):
    k, n = int(g[col].sum()), int(len(g))
    lo, hi = wilson(k, n)
    return k, n, (k / n if n else np.nan), lo, hi


def summary_nulls(D):
    """Null configs: false-interface and false-program rates (Wilson CIs) per config, label variant and arm."""
    out = []
    N = D[D["family"] == "null"]
    for (cfg, var, arm), g in N.groupby(["config", "variant", "arm"]):
        k1, n, r1, lo1, hi1 = _rate_row(g, "passed")
        kp, _, rp, lop, hip = _rate_row(g, "program")
        gp = g[g["passed"].astype(bool)]
        de_rows = gp[gp.get("gene_mode", pd.Series(index=gp.index, dtype=object)) == "de"] if "gene_mode" in gp else gp.iloc[0:0]
        row = dict(config=cfg, variant=var, arm=arm, n_reps=n, gate1_pass=k1, false_interface_rate=r1, fi_lo=lo1, fi_hi=hi1,
                   false_programs=kp, false_program_rate=rp, fp_lo=lop, fp_hi=hip,
                   n_gate2=int(gp["p_boundary"].notna().sum()) if "p_boundary" in gp else 0,
                   n_not_assessable=int((gp["p_boundary"].isna()).sum()) if "p_boundary" in gp else 0,
                   score_T_ge1=int((gp["T_obs"] >= 1).sum()) if "T_obs" in gp else 0,
                   glm_de_reps=int(len(de_rows)), glm_any_call=int((de_rows["glm_T"] >= 1).sum()) if len(de_rows) and "glm_T" in de_rows else 0,
                   median_n_gateway=float(gp["n_gateway"].median()) if len(gp) else np.nan,
                   median_n_null=float(gp["n_null"].median()) if "n_null" in gp and len(gp) else np.nan)
        if row["glm_de_reps"]:
            row["glm_any_call_rate"] = row["glm_any_call"] / row["glm_de_reps"]
            row["glm_any_lo"], row["glm_any_hi"] = wilson(row["glm_any_call"], row["glm_de_reps"])
            tested = de_rows.filter(like="glm_n_tested").sum().sum()
            row["glm_false_calls_per_gene"] = float(de_rows["glm_T"].sum() / tested) if tested else np.nan
        out.append(row)
    return pd.DataFrame(out)


def _fdr(reps):
    c = sum(r[0] for r in reps)
    f = sum(r[1] for r in reps)
    return f / c if c else 0.0


def summary_signal(D, family):
    """Signal configs of one family: interface detection, program detection and peak-gene recall
    (0 for replicates that fail the interface test), with CIs, per config and arm."""
    out = []
    S = D[D["family"] == family]
    if S.empty:
        return pd.DataFrame()
    keys = ["config", "arm"] + (["variant"] if family in ("GIL",) else [])
    for key, g in S.groupby(keys):
        key = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        # one row per replicate (the multi-pair H1 hub configs are summarised by summary_hub)
        g = g.copy()
        g["recall0"] = np.where(g["passed"].astype(bool), g.get("glm_peak_recall", np.nan), 0.0)
        g["recall0"] = g["recall0"].fillna(0.0)
        k1, n, r1, lo1, hi1 = _rate_row(g, "passed")
        kp, _, rp, lop, hip = _rate_row(g, "program")
        rec = g["recall0"].to_numpy()
        calls = (g.get("glm_T", pd.Series(0, index=g.index)).fillna(0)).to_numpy()
        false = (g.get("glm_false_calls", pd.Series(0, index=g.index)).fillna(0)).to_numpy()
        reps = list(zip(calls, false))
        gp = g[g["passed"].astype(bool)]
        first = g.iloc[0]
        row = dict(**key, n_T=first["n_T_cfg"], N=first["N"], amplitude=first["amplitude"], capture=first["capture"],
                   pulse_center=first["pulse_center"], label_noise=first["label_noise"], n_reps=n,
                   detection=r1, det_lo=lo1, det_hi=hi1, program_detection=rp, prog_lo=lop, prog_hi=hip,
                   peak_recall=float(rec.mean()), recall_lo=boot(list(rec), np.mean)[0], recall_hi=boot(list(rec), np.mean)[1],
                   peak_recall_given_detect=float(gp["glm_peak_recall"].mean()) if len(gp) and "glm_peak_recall" in gp else np.nan,
                   trough_recall=float(np.where(g["passed"].astype(bool), g.get("glm_trough_recall", 0.0), 0.0).mean()),
                   emp_fdr=_fdr(reps), fdr_lo=boot(reps, _fdr)[0], fdr_hi=boot(reps, _fdr)[1],
                   total_calls=int(calls.sum()), total_false=int(false.sum()),
                   gw_precision=float(gp["gw_precision"].mean()) if "gw_precision" in gp and len(gp) else np.nan,
                   gw_recall=float(np.where(g["passed"].astype(bool), g.get("gw_recall", 0.0), 0.0).mean()) if "gw_recall" in g else np.nan,
                   auprc_s0=float(g["auprc_s0"].mean()) if "auprc_s0" in g else np.nan,
                   auprc_s=float(g["auprc_s"].mean()) if "auprc_s" in g else np.nan,
                   prevalence=float(g["prevalence"].mean()) if "prevalence" in g else np.nan)
        out.append(row)
    return pd.DataFrame(out)


def summary_hub(D):
    """H1 hub configs (family code S8): per replicate the minimum hub recall over fate pairs (bootstrap CI),
    fraction of replicates >= 0.8, flags, program detection and background calls."""
    out = []
    H = D[D["family"] == "S8"]
    for (cfg, arm), g in H.groupby(["config", "arm"]):
        per = g.assign(hr=np.where(g["passed"].astype(bool), g["gw_recall"], 0.0)).groupby("seed")
        hub_min = per["hr"].min().to_numpy()
        hub_mean = per["hr"].mean().to_numpy()
        rec = np.where(g["passed"].astype(bool), g.get("glm_peak_recall", 0.0), 0.0)
        lo, hi = boot(list(hub_min), np.mean)
        k = int((hub_min >= 0.8).sum())
        bg = g.get("glm_calls_background", pd.Series(0, index=g.index)).fillna(0)
        bgt = g.get("glm_tested_background", pd.Series(0, index=g.index)).fillna(0)
        out.append(dict(config=cfg, arm=arm, n_reps=len(hub_min), hub_recall_mean_min=float(hub_min.mean()), hub_lo=lo, hub_hi=hi,
                        hub_recall_mean_over_pairs=float(hub_mean.mean()), frac_pairs_flagged=float(g["flagged"].mean()),
                        other_fate_marker_calls_per_pair=float(g.get("glm_calls_increasing", pd.Series(0, index=g.index)).fillna(0).mean()),
                        background_calls_per_pair=float(bg.mean()), background_call_rate=float(bg.sum() / bgt.sum()) if bgt.sum() else np.nan,
                        reps_ge_0p8=k, frac_reps_ge_0p8=k / len(hub_min), pairs_detected=float(g["passed"].mean()),
                        pair_program_detection=float(g["program"].mean()), peak_recall_per_pair=float(np.nanmean(rec)),
                        emp_fdr=_fdr(list(zip(g.get("glm_T", pd.Series(0, index=g.index)).fillna(0), g.get("glm_false_calls", pd.Series(0, index=g.index)).fillna(0))))))
    return pd.DataFrame(out)


def summary_gillespie(D):
    """Gillespie configs: interface and program detection per config and label variant."""
    out = []
    G = D[D["family"] == "GIL"]
    for (cfg, var), g in G.groupby(["config", "variant"]):
        gp = g[g["passed"].astype(bool)]
        row = dict(config=cfg, variant=var, n_reps=len(g), gate1_pass=int(g["passed"].sum()), program=int(g["program"].sum()))
        row["program_rate"] = row["program"] / len(g)
        row["prog_lo"], row["prog_hi"] = wilson(row["program"], len(g))
        tot_c = tot_t = 0
        for terc in (1, 2, 3):
            c = t = 0
            for d in ("up", "down"):
                cc, tc = f"glm_calls_mono_{d}_t{terc}", f"glm_tested_mono_{d}_t{terc}"
                if cc in gp:
                    c += int(gp[cc].fillna(0).sum())
                    t += int(gp[tc].fillna(0).sum())
            row[f"mono_calls_t{terc}"], row[f"mono_tests_t{terc}"] = c, t
            row[f"mono_rate_t{terc}"] = c / t if t else np.nan
            tot_c += c
            tot_t += t
        row["mono_calls"], row["mono_tests"] = tot_c, tot_t
        row["mono_call_rate"] = tot_c / tot_t if tot_t else np.nan
        row["mono_lo"], row["mono_hi"] = wilson(tot_c, tot_t)
        if tot_t:
            per_rep = []
            for _, r in gp.iterrows():
                c = sum(r.get(f"glm_calls_mono_{d}_t{k}", 0) or 0 for d in ("up", "down") for k in (1, 2, 3))
                t = sum(r.get(f"glm_tested_mono_{d}_t{k}", 0) or 0 for d in ("up", "down") for k in (1, 2, 3))
                per_rep.append((c, t))
            row["mono_boot_lo"], row["mono_boot_hi"] = boot(per_rep, lambda x: sum(a for a, _ in x) / max(1, sum(b for _, b in x)))
        if "glm_peak_recall" in g:
            rec = np.where(g["passed"].astype(bool), g["glm_peak_recall"].fillna(0), 0.0)
            row["iffl_recall"] = float(np.mean(rec)) if cfg == "G_iffl" else np.nan
        row["Z_called"] = int(gp.get("glm_calls_iffl_Z", pd.Series(0, index=gp.index)).fillna(0).sum()) if cfg == "G_iffl" else np.nan
        row["background_calls"] = int(gp.get("glm_calls_background", pd.Series(0, index=gp.index)).fillna(0).sum())
        row["background_tests"] = int(gp.get("glm_tested_background", pd.Series(0, index=gp.index)).fillna(0).sum())
        out.append(row)
    return pd.DataFrame(out)


def summary_dyngen(D):
    """dyngen configs: interface and program detection, gateway recall/precision and AUPRC of s0 per speed and N."""
    out = []
    Y = D[D["family"] == "DYN"]
    for (cfg, arm), g in Y.groupby(["config", "arm"]):
        k1, n, r1, lo1, hi1 = _rate_row(g, "passed")
        kp, _, rp, lop, hip = _rate_row(g, "program")
        out.append(dict(config=cfg, speed=g["speed"].iloc[0], N=g["N"].iloc[0], n_reps=n,
                        frac_states_BC_edge=float(g["frac_states_on_BC_edge"].mean()) if "frac_states_on_BC_edge" in g else np.nan,
                        n_interface_cells=float(g["n_interface_sampled"].mean()) if "n_interface_sampled" in g else np.nan,
                        detection=r1, det_lo=lo1, det_hi=hi1, program_detection=rp, prog_lo=lop, prog_hi=hip,
                        gw_recall=float(np.where(g["passed"].astype(bool), g.get("gw_recall", 0.0), 0.0).mean()),
                        gw_precision=float(g.loc[g["passed"].astype(bool), "gw_precision"].mean()) if "gw_precision" in g else np.nan,
                        auprc_s0=float(g["auprc_s0"].mean()) if "auprc_s0" in g else np.nan))
    return pd.DataFrame(out)


def main():
    D = load_rows()
    if D.empty:
        print("no rows")
        return
    D.to_csv(PL.STEP / "results_replicates.csv", index=False)
    print("rows", len(D))
    for nm, df in (("summary_nulls", summary_nulls(D)), ("summary_S1", summary_signal(D, "S1")), ("summary_S7", summary_signal(D, "S7")),
                   ("summary_S8_hub", summary_hub(D)), ("summary_gillespie", summary_gillespie(D)), ("summary_dyngen", summary_dyngen(D))):
        if len(df):
            df.to_csv(PL.STEP / f"{nm}.csv", index=False)
            print(nm, len(df))


if __name__ == "__main__":
    main()
