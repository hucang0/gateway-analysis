#!/usr/bin/env python
"""Benchmark against reference methods: aggregate per-replicate results, paired CIs, C1-C3 verdicts, figure.

Inputs: sims/results/<id>.json, <id>__v2genes.json (genes stage) and <id>__t1patch.json (t1_direct_patch.py).
Outputs (<work>/benchmark/): sim_metrics.csv, sim_summary.csv, paired_differences.csv (read by the Fig. 2b and
Extended Data Fig. 4 scripts), verdict_C1_C3.csv, figures/fig_benchmark_paired.{png,pdf},
figures/fig_benchmark_paired_source.csv. In column names and verdicts, "v2" denotes the two-stage
workflow (arms B1-B3).
Rules: Methods, "Benchmark against reference methods". Usage: python evaluate.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths  # noqa: E402  (not "as P": P is the paired-difference table below)

STEP = paths.out("benchmark")
CFG_P1 = ["P1_nT10", "P1_nT30", "P1_nT100"]
V2_ARMS = ["B3", "B1", "B2"]  # B3 primary
T1_C1_TR = ["T1conn_tr", "T1pt_tr"]
T1_C1_FULL = ["T1conn_full", "T1pt_full"]
T1_GENE = ["T1conn_fixed", "T1conn_matched", "T1pt_fixed", "T1pt_matched"]
G1 = ["G1native", "G1heldout"]


def load():
    """One row per dataset and arm with all metrics; genes-stage results and T1 direct-solver patches
    replace the corresponding cells-stage entries."""
    rows = []
    for f in sorted((STEP / "sims/results").glob("*.json")):
        if f.name.endswith("__v2genes.json") or f.name.endswith("__t1patch.json"):
            continue
        d = json.loads(f.read_text())
        gfile = f.with_name(f.stem + "__v2genes.json")
        if gfile.exists():  # held-out program tests (stage "genes", chosen offset) override the cell-stage entries
            gd = json.loads(gfile.read_text())
            for arm, a in gd["arms"].items():
                d["arms"].setdefault(arm, {}).update(a)
        pfile = f.with_name(f.stem + "__t1patch.json")
        if pfile.exists():  # direct-solver T1 values for datasets whose GMRES solve did not converge
            pd_ = json.loads(pfile.read_text())
            for arm, a in pd_["arms"].items():
                d["arms"].setdefault(arm, {}).update(a)
        cfg = d["dataset"].rsplit("_r", 1)[0]
        base = {"dataset": d["dataset"], "config": cfg, "r": d["r"]}
        for arm, a in d["arms"].items():
            if not isinstance(a, dict) or "error" in a:
                rows.append({**base, "arm": arm, "metric": "error", "value": np.nan, "note": a.get("error") if isinstance(a, dict) else ""})
                continue

            def put(m, v):
                rows.append({**base, "arm": arm, "metric": m, "value": (float(v) if v is not None else np.nan)})

            for k in ("auprc", "auprc_s", "auprc_s0", "auprc_cell"):
                if k in a:
                    put(k, a[k])
            if "gate1_pass" in a:
                put("gate1_pass", a["gate1_pass"])
                put("n_gateway", a["n_gateway"])
            if "set" in a:
                put("set_precision", a["set"]["precision"])
                put("set_recall", a["set"]["recall"])
                put("set_size", a["set"]["size"])
            for rule in ("fixed", "matched"):
                if f"set_{rule}" in a:
                    put(f"set_{rule}_precision", a[f"set_{rule}"]["precision"])
                    put(f"set_{rule}_recall", a[f"set_{rule}"]["recall"])
            if "recall_bell_efdr" in a:
                put("recall_peak_efdr", a["recall_bell_efdr"]["recall"])
                put("recall_trough_efdr", a["recall_valley_efdr"]["recall"])
                put("nominal_peak_recall", a["nominal_bell"]["recall"])
                put("nominal_peak_fdp", a["nominal_bell"]["fdp"])
                put("nominal_peak_ncalls", a["nominal_bell"]["n_calls"])
                put("nominal_trough_recall", a["nominal_valley"]["recall"])
            if "program" in a:
                put("program", a["program"])
            if "program_gene_level" in a:
                put("program_gene_level", a["program_gene_level"])
            if "n_false_calls" in a:
                put("n_false_calls", a["n_false_calls"])
            if "terminal_rule" in a:
                put("terminal_fallback", 0.0 if a["terminal_rule"] == "macrostates" else 1.0)
            if a.get("boundary"):
                put("boundary_p", a["boundary"]["p_boundary"])
                put("boundary_T_obs", a["boundary"]["T_obs_score"])
                put("boundary_n_null", a["boundary"]["n_null"])
    return pd.DataFrame(rows)


def wide(M, metric, config):
    x = M[(M["metric"] == metric) & (M["config"] == config)]
    return x.pivot_table(index="r", columns="arm", values="value", aggfunc="first")


def tci(d):
    d = np.asarray(d, float)
    n = d.size
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return m, m - h, m + h


def boot(d, B=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, d.size, size=(B, d.size))].mean(axis=1)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def wilson(x, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def newcombe_paired(comp, v2):
    """95% CI for rate(comp) - rate(v2), paired binary (Newcombe 1998, method 10).
    Returns (difference, lower, upper, #comp-only events, #v2-only events)."""
    comp = np.asarray(comp).astype(bool)
    v2 = np.asarray(v2).astype(bool)
    n = comp.size
    a = int(np.sum(comp & v2))
    b = int(np.sum(comp & ~v2))
    c = int(np.sum(~comp & v2))
    dd = int(np.sum(~comp & ~v2))
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + dd) * (a + c) * (b + dd)
    phi = (a * dd - b * c) / np.sqrt(den) if den > 0 else 0.0
    theta = p1 - p2
    dl = np.sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0.0))
    eu = np.sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0.0))
    return theta, theta - dl, theta + eu, b, c


def verdict(lo, hi):
    if lo > 0:
        return "favours v2"
    if hi < 0:
        return "favours comparator"
    return "not resolved"


def best_variant(W, variants, higher=True):
    """Comparator variant with the best mean over replicates (highest, or lowest if not ``higher``);
    chosen on the same replicates as the comparison, which favours the comparator."""
    means = {v: W[v].mean() for v in variants if v in W}
    if not means:
        return None
    vals = list(means.values())
    tgt = max(vals) if higher else min(vals)
    for v in variants:  # ties: listed order
        if v in means and means[v] == tgt:
            return v
    return None


def compare_cont(W, v2, comp, claim, config, family, label=None):
    """Paired comparison of a continuous metric (higher is better): mean of v2 - comparator with a paired-t
    CI and a bootstrap CI over replicates."""
    ok = W[[v2, comp]].dropna()
    d = (ok[v2] - ok[comp]).to_numpy()
    m, lo, hi = tci(d)
    blo, bhi = boot(d)
    return {"claim": claim, "config": config, "v2_arm": v2, "comparator_family": family, "comparator": label or comp, "comparator_variant": comp,
            "n": int(d.size), "mean_v2": float(ok[v2].mean()), "mean_comparator": float(ok[comp].mean()), "diff_mean": m, "ci_lo": lo, "ci_hi": hi,
            "ci_method": "paired t", "boot_lo": blo, "boot_hi": bhi, "n_v2_better": int((d > 0).sum()), "n_comp_better": int((d < 0).sum()),
            "verdict": verdict(lo, hi)}


def compare_bin(W, v2, comp, claim, config, family, label=None):
    """Paired comparison of a binary event where lower is better (C3 false programs): Newcombe CI of
    rate(comparator) - rate(v2), so a CI above 0 favours v2."""
    ok = W[[v2, comp]].dropna()
    th, lo, hi, b, c = newcombe_paired(ok[comp].to_numpy(), ok[v2].to_numpy())
    return {"claim": claim, "config": config, "v2_arm": v2, "comparator_family": family, "comparator": label or comp, "comparator_variant": comp,
            "n": int(len(ok)), "mean_v2": float(ok[v2].mean()), "mean_comparator": float(ok[comp].mean()), "diff_mean": th, "ci_lo": lo, "ci_hi": hi,
            "ci_method": "Newcombe paired (method 10)", "boot_lo": np.nan, "boot_hi": np.nan, "n_v2_better": int(b), "n_comp_better": int(c),
            "verdict": verdict(lo, hi)}


def main():
    M = load()
    M.to_csv(STEP / "sim_metrics.csv", index=False)
    S = M.groupby(["config", "arm", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
    S.to_csv(STEP / "sim_summary.csv", index=False)
    rows = []
    # ---------------- C1 (primary: training fold, s vs T1 entropy)
    for cfg in CFG_P1:
        Ws = wide(M, "auprc_s", cfg)
        Wt = wide(M, "auprc", cfg)
        Wc = wide(M, "auprc_cell", cfg)
        Ws0 = wide(M, "auprc_s0", cfg)
        W = pd.concat([Ws[[c for c in Ws if c in V2_ARMS + ["B0h", "B0p", "V2full_pca", "V2full_bmi"]]],
                       Wt[[c for c in Wt if c.startswith("T1")]], Wc.add_suffix("_cell")], axis=1)
        bt = best_variant(W, T1_C1_TR)
        btf = best_variant(W, T1_C1_FULL)
        for v2 in V2_ARMS:
            if bt:
                rows.append(compare_cont(W, v2, bt, "C1", cfg, "T1 (best, training fold)", "T1-best"))
            for c in T1_C1_TR + ["B0h", "B0p", "G1heldout_cell", "G1native_cell"]:
                if c in W:
                    rows.append(compare_cont(W, v2, c, "C1", cfg, "variant"))
        # full-depth secondary table
        for v2 in ("V2full_bmi", "V2full_pca"):
            if btf and v2 in W:
                rows.append(compare_cont(W, v2, btf, "C1-fulldepth", cfg, "T1 (best, full counts)", "T1-best-full"))
        # secondary: s0 instead of s
        W0 = pd.concat([Ws0[[c for c in Ws0 if c in V2_ARMS]], Wt[[c for c in Wt if c.startswith("T1")]]], axis=1)
        for v2 in V2_ARMS:
            if bt and v2 in W0:
                rows.append(compare_cont(W0, v2, bt, "C1-s0", cfg, "T1 (best, training fold)", "T1-best"))
    # ---------------- C2 (peak recall at empirical FDR <= 5%)
    for metric, claim in (("recall_peak_efdr", "C2"), ("recall_trough_efdr", "C2-trough")):
        for cfg in CFG_P1:
            W = wide(M, metric, cfg)
            bt = best_variant(W, T1_GENE)
            bg = best_variant(W, G1)
            for v2 in V2_ARMS:
                if v2 not in W:
                    continue
                if bt:
                    rows.append(compare_cont(W, v2, bt, claim, cfg, "T1 (best)", "T1-best"))
                if bg:
                    rows.append(compare_cont(W, v2, bg, claim, cfg, "G1 (best)", "G1-best"))
                for c in T1_GENE + G1 + ["B0h", "B0p"]:
                    if c in W:
                        rows.append(compare_cont(W, v2, c, claim, cfg, "variant"))
    # ---------------- C3 (S2 false programs; lower is better)
    W = wide(M, "program", "S2")
    if len(W):
        bt = best_variant(W, T1_GENE, higher=False)
        bg = best_variant(W, G1, higher=False)
        for v2 in V2_ARMS:
            if v2 not in W:
                continue
            if bt:
                rows.append(compare_bin(W, v2, bt, "C3", "S2", "T1 (best)", "T1-best"))
            if bg:
                rows.append(compare_bin(W, v2, bg, "C3", "S2", "G1 (best)", "G1-best"))
            for c in T1_GENE + G1 + ["B0h", "B0p"]:
                if c in W:
                    rows.append(compare_bin(W, v2, c, "C3", "S2", "variant"))
        Wg = wide(M, "program_gene_level", "S2")
        Wg = Wg.join(W[[c for c in W if c not in Wg.columns]], how="outer")  # G1 / B0 rules are gene-level already
        btg = best_variant(Wg, T1_GENE, higher=False)
        for v2 in V2_ARMS:
            if v2 in Wg and btg:
                rows.append(compare_bin(Wg, v2, btg, "C3-genelevel", "S2", "T1 (best)", "T1-best"))
            if v2 in Wg and bg:
                rows.append(compare_bin(Wg, v2, bg, "C3-genelevel", "S2", "G1 (best)", "G1-best"))
    P = pd.DataFrame(rows)
    P.to_csv(STEP / "paired_differences.csv", index=False)

    # ---------------- verdict table
    V = []
    req = {"C1": ["T1-best"], "C2": ["T1-best", "G1-best"], "C3": ["T1-best", "G1-best"]}
    for claim in ("C1", "C2", "C3"):
        cfgs = CFG_P1 if claim != "C3" else ["S2"]
        for cfg in cfgs:
            for v2 in V2_ARMS:
                sub = P[(P["claim"] == claim) & (P["config"] == cfg) & (P["v2_arm"] == v2)]
                if sub.empty:
                    continue
                row = {"claim": claim, "config": cfg, "v2_arm": v2, "primary_arm": v2 == "B3"}
                ok_all = True
                for comp in ["T1-best", "G1-best", "B0h", "B0p"]:
                    s = sub[sub["comparator"] == comp]
                    key = comp.replace("-", "_")
                    if s.empty:
                        if comp in req[claim]:
                            ok_all = False
                        continue
                    s = s.iloc[0]
                    row[f"{key}_variant"] = s["comparator_variant"]
                    row[f"{key}_mean_v2"] = round(s["mean_v2"], 4)
                    row[f"{key}_mean_comp"] = round(s["mean_comparator"], 4)
                    row[f"{key}_diff"] = round(s["diff_mean"], 4)
                    row[f"{key}_ci"] = f"[{s['ci_lo']:.3f}, {s['ci_hi']:.3f}]"
                    row[f"{key}_verdict"] = s["verdict"]
                    if comp in req[claim] and s["verdict"] != "favours v2":
                        ok_all = False
                row["required_comparators"] = "+".join(req[claim])
                row["claim_holds"] = ok_all
                V.append(row)
    V = pd.DataFrame(V)
    V.to_csv(STEP / "verdict_C1_C3.csv", index=False)
    print(V.to_string())
    figure(P)


def figure(P):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#0b0b0b", "#52514e", "#d9d8d4"
    col = {"B3": "#2a78d6", "B1": "#eb6834", "B2": "#1baf7a", "V2full_bmi": "#2a78d6", "V2full_pca": "#eb6834"}
    name = {"B3": "B3  BMI-scVI + v2", "B1": "B1  PCA + v2", "B2": "B2  scVI + v2"}
    panels = [("C1", "T1-best", V2_ARMS, "C1  interface AUPRC (training fold)\nv2 s minus CellRank restricted to A, B"),
              ("C1-fulldepth", "T1-best-full", ["V2full_bmi", "V2full_pca"], "C1  same, full-depth counts\n(BMI-scVI and PCA only)"),
              ("C2", "T1-best", V2_ARMS, "C2  peak-gene recall at eFDR <= 5%\nv2 minus CellRank top cells + v2 test"),
              ("C2", "G1-best", V2_ARMS, "C2  peak-gene recall at eFDR <= 5%\nv2 minus Slingshot + tradeSeq"),
              ("C3", "T1-best", V2_ARMS, "C3  false programs on S2\nCellRank rate minus v2 rate"),
              ("C3", "G1-best", V2_ARMS, "C3  false programs on S2\ntradeSeq rate minus v2 rate"),
              ("C3", "B0h", V2_ARMS, "C3  false programs on S2\nhistorical (B0h) rate minus v2 rate")]
    src = []
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.6))
    axes = axs.ravel()
    for i, (ax, (claim, comp, arms, title)) in enumerate(zip(axes, panels)):
        cfgs = CFG_P1 if not claim.startswith("C3") else ["S2"]
        sub = P[(P["claim"] == claim) & (P["comparator"] == comp)]
        ylabels = []
        for y, cfg in enumerate(cfgs):
            for k, v2 in enumerate(arms):
                s = sub[(sub["config"] == cfg) & (sub["v2_arm"] == v2)]
                yy = y + (k - (len(arms) - 1) / 2) * 0.22
                if s.empty:
                    continue
                s = s.iloc[0]
                ax.plot([s["ci_lo"], s["ci_hi"]], [yy, yy], color=col[v2], lw=2, solid_capstyle="round", zorder=2)
                ax.plot([s["diff_mean"]], [yy], "o", ms=7, color=col[v2], mec="white", mew=1.5, zorder=3)
                src.append({"panel": title.replace("\n", " | "), "config": cfg, "v2_arm": v2, "comparator": s["comparator_variant"],
                            "mean_v2": s["mean_v2"], "mean_comparator": s["mean_comparator"], "diff_mean": s["diff_mean"],
                            "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"], "verdict": s["verdict"]})
            ylabels.append(cfg.replace("P1_nT", "n_T = ").replace("S2", "S2 (no program)"))
        ax.axvline(0, color=ink2, lw=1, zorder=1)
        ax.set_yticks(range(len(cfgs)))
        ax.set_yticklabels(ylabels, color=ink, fontsize=9)
        ax.set_ylim(len(cfgs) - 0.5, -0.5)
        ax.set_title(title, fontsize=9.5, color=ink, loc="left")
        ax.grid(axis="x", color=grid, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8.5)
        ax.set_xlabel("paired difference (> 0 favours v2)", fontsize=8.5, color=ink2)
    leg = axes[-1]
    leg.axis("off")
    handles = [plt.Line2D([], [], color=col[a], marker="o", lw=2, ms=7, mec="white", label=name[a]) for a in V2_ARMS]
    leg.legend(handles=handles, loc="upper left", frameon=False, fontsize=10, title="v2 workflow arm", title_fontsize=10)
    leg.text(0.0, 0.35, "Full-depth panel: blue = BMI-scVI, orange = PCA\n(historical representations, full counts).\n\n"
             "Points: mean paired difference, 20 replicates.\nBars: 95% CI (paired t for C1/C2;\nNewcombe paired score for C3).\n"
             "Comparator = best variant of its family.", fontsize=8.5, color=ink2, va="top", transform=leg.transAxes)
    fig.tight_layout()
    out = STEP / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_benchmark_paired.png", dpi=200, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    fig.savefig(out / "fig_benchmark_paired.pdf", bbox_inches="tight", pad_inches=0.15, facecolor="white")
    pd.DataFrame(src).to_csv(out / "fig_benchmark_paired_source.csv", index=False)


if __name__ == "__main__":
    main()
