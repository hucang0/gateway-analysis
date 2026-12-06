"""Per-boundary evidence summary over the 27 boundaries, assembled from the outputs of the other analyses.

Reported columns derived from it (via evidence_table/build_table.py): recurrence of the interface in an
independent biological unit (Fig. 11, result table R3: interface test in the held-out embryo pools, the
held-out kidney animals, the other pancreas stage or the other WOT condition) and the held-out bell-gene call
(Fig. 11, table R3). The other columns (localization, depth, fate, scVI and label agreement, velocity
occupancy, the "demonstrated" summary) are written for completeness and are not reported as such.

Criterion keys: gate1 (interface test), localized, recurrence, heldout_genes, depth (primary depth reading of
doublets/depth.py), heldout_and_depth, fate, scvi, labels, flux (velocity occupancy; read only if present).
Each criterion gets a call (pass, fail, not testable, n/a or pending), a text value, the source file, a note and a
short label. Inputs: the work-folder files in SRC below (all relative to work_dir of analysis/paths.yaml) and the
boundary list of doublets/exlib.py.
Writes <work>/evidence_table/scorecard.csv (long), scorecard_wide.csv (one row per boundary; read by
build_table.py), demonstrated.csv.
Usage: python analysis/evidence_table/scorecard.py   (seconds; before build_table.py)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "doublets"))
import exlib as X  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

C = P.WORK
OUT = P.out("evidence_table")
SRC = {
    "gate1": "gate1_calibration/boundaries27.csv",
    "localized": "nulls/atlases/localization/localization.csv",
    "recurrence_gast": "heldout/gastrulation/out/run_offset_tmm_groups/confirmation/gate1_confirmation.csv",
    "recurrence_kid": "heldout/atlases/kidney/strict/gate2_tmm_groups/confirmation_gate1.csv",
    "recurrence_kid_disc": "heldout/atlases/kidney/strict/discovery_gate1.csv",
    "recurrence_panc": "gate1_calibration/boundaries27.csv (other stage)",
    "recurrence_panc_retrained": "heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/e14_gate1_retrained.csv",
    "recurrence_wot": "gate1_calibration/boundaries27.csv (other condition)",
    "heldout_genes_kid": "heldout/atlases/kidney/replication_kidney_strict.csv",
    "heldout_genes_panc_rep": "heldout/atlases/pancreas_e15_to_e14/gate2_tmm_groups/replication_e15_to_e14.csv",
    "heldout_genes_panc_cs": "nulls/atlases/pancreas/gene_calls_testfold_tmm_groups.csv",
    "heldout_genes_gast": "heldout/gastrulation/out/run_offset_tmm_groups/replication.csv",
    "heldout_genes_wot_serum": "heldout/wot/out/v2_serum_genes_glmgampoi_tmm_groups.csv.gz",
    "heldout_genes_wot_2i": "heldout/wot/out/v2_2i_genes_glmgampoi_tmm_groups.csv.gz",
    "heldout_genes_wot_ii": "heldout/wot/out/ii_tmm_groups/replication.json",
    "depth": "depth/e4b/e4b_depth.csv",
    "fate": "wot_sameday/RESULT.md",
    "scvi": "scvi_vs_bmiscvi/per_boundary.csv",
    "labels": "labels/label_sensitivity_verdict.csv",
    "flux": "depth/flux/flux.csv",
}
ATLAS = {"wot_serum": "WOT serum", "wot_2i": "WOT 2i", "pancreas": "Pancreas E15.5", "pancreas_e14": "Pancreas E14.5",
         "gastrulation": "Gastrulation", "kidney": "Kidney"}
ORDER = ["wot_serum", "wot_2i", "pancreas", "pancreas_e14", "gastrulation", "kidney"]
SHARED = {"Ngn3 high EP|Pre-endocrine", "Pre-endocrine|Alpha", "Pre-endocrine|Beta"}
GAST_TAG = {"Anterior Primitive Streak|Def. endoderm": "APS_DE", "Paraxial mesoderm|Somitic mesoderm": "PAR_SOM",
            "Forebrain-Midbrain-Hindbrain|Neural crest": "FMH_NC", "Haematoendothelial progenitors|Mixed mesoderm": "HAE_MIX"}
LABELS_MAP = {"wot_MET_IPS": ("wot_serum", "MET|IPS"), "panc_PE_Alpha": ("pancreas", "Pre-endocrine|Alpha"),
          "panc_PE_Beta": ("pancreas", "Pre-endocrine|Beta"), "gast_APS_DE": ("gastrulation", "Anterior Primitive Streak|Def. endoderm")}


def rd(key, **kw):
    return pd.read_csv(C / SRC[key].split(" (")[0], **kw)


def f2(x, d=2):
    return f"{x:.{d}f}"


def fq(p):
    return "<.001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 0.1 else f"{p:.2f}".lstrip("0"))


def fp(p):
    if not np.isfinite(p):
        return "NA"
    return f"{p:.0e}" if p < 0.001 else f"{p:.3f}"


def main():
    """Evaluate every criterion for the 27 boundaries and write the long, wide and 'demonstrated' tables.

    Boundaries that fail the interface test are 'not testable' for every later criterion. Recurrence: the interface
    test in the replication pools or animals (gene-excluded replication set), at the other pancreas stage or in the
    other WOT condition (full-depth sets of the interface-test run). Held-out genes: replicated discovery bell genes
    (gastrulation, kidney, the three shared pancreas boundaries) or count-split bell calls (other pancreas
    boundaries, WOT); pass = at least one.
    """
    B = X.boundaries27()
    loc = rd("localized").set_index(["dataset", "pair"])
    g3 = rd("recurrence_gast")
    g3["pair"] = g3.a + "|" + g3.b
    g3 = g3.set_index("pair")
    k3 = rd("recurrence_kid").set_index("pair")
    k3d = rd("recurrence_kid_disc").set_index("pair")
    p3r = rd("recurrence_panc_retrained").set_index("pair")
    b27 = B.set_index(["dataset", "pair"])
    krep = rd("heldout_genes_kid")
    krep = krep[krep.family == "bell"].set_index("pair")
    prep = rd("heldout_genes_panc_rep")
    prep = prep[prep.family == "bell"].set_index("pair")
    pcs = rd("heldout_genes_panc_cs")
    pcs_bell = pcs[pcs.direction == "bell"].groupby(["dataset", "pair"]).size()
    pcs_valley = pcs[pcs.direction == "valley"].groupby(["dataset", "pair"]).size()
    grep = rd("heldout_genes_gast").set_index("boundary")
    wot_tf = {}
    for ds, key in (("wot_serum", "heldout_genes_wot_serum"), ("wot_2i", "heldout_genes_wot_2i")):
        d = pd.read_csv(C / SRC[key])
        wot_tf[ds] = (int(d.bell.sum()), int(d.valley.sum()), ", ".join(d.loc[d.bell, "gene"].tolist()))
    import json
    ii = json.load(open(C / SRC["heldout_genes_wot_ii"]))["routes"]["retrain_2i"]["bell"]
    e4b = pd.read_csv(C / SRC["depth"]).set_index(["dataset", "pair"])
    pb = rd("scvi").set_index(["dataset", "pair"])
    e7 = rd("labels")
    e7 = e7[(e7.rep == "frozen X_bmi_joint") & (e7.perturbation == "flip") & (np.isclose(e7.level, 0.1))]
    e7m = {LABELS_MAP[r.boundary]: r for r in e7.itertuples()}
    flux = pd.read_csv(C / SRC["flux"]) if (C / SRC["flux"]).exists() else None
    e5_res = (C / SRC["fate"]).exists()

    long, wide = [], []
    for r in B.itertuples():
        ds, pair, a, b = r.dataset, r.pair, r.a, r.b
        key = (ds, pair)
        e1 = bool(r.passed)
        recs = {}

        def put(crit, call, value, source, note="", short=""):
            # one record per criterion; ``short`` is a compact label (newline-separated) for figure cells
            recs[crit] = {"dataset": ds, "atlas": ATLAS[ds], "pair": pair, "criterion": crit, "call": call,
                          "value": value, "source": source, "note": note, "short": short}

        # Interface test
        put("gate1", "pass" if e1 else "fail",
            f"{int(r.n_gateway)} gateway cells; J={f2(r.coh_J)}" + ("; third-state flag" if r.flagged_third_state else ""),
            SRC["gate1"], "" if e1 else "fails balanced coherence (J < 0.5)",
            short=f"{int(r.n_gateway):,}" if e1 else f"J {f2(r.coh_J)}")
        NT = "no Gate 1 interface"
        # localization
        if not e1:
            put("localized", "not testable", "", SRC["localized"], NT)
        else:
            L = loc.loc[key]
            put("localized", "pass" if bool(L.localized) else "fail",
                f"contact ratio {f2(L.contact_ratio, 3)}; null median {f2(L.null_q50)}; p={fp(L.p)}; p_BH={fp(L.p_BH)}", SRC["localized"],
                "localized interface" if bool(L.localized) else "broad overlap zone",
                short=f"r {f2(L.contact_ratio)}\nq {fq(L.p_BH)}")
        # recurrence in an independent unit
        if not e1:
            put("recurrence", "not testable", "", "", NT)
        elif ds == "gastrulation":
            g = g3.loc[pair]
            put("recurrence", "pass" if bool(g.passed) else "fail",
                f"confirmation pools: {int(g.n_gateway)} gateway cells, J={f2(g.coh_J)}" + ("; third-state flag" if g.flagged_third_state else ""),
                SRC["recurrence_gast"], "held-out embryo pools, gene-disjoint representation Z_R", short=f"{int(g.n_gateway):,}")
        elif ds == "kidney":
            k = k3.loc[pair]
            kd = k3d.loc[pair]
            note = "held-out animals (replicate-1 animal per time point), gene-disjoint retrain"
            if not bool(kd.passed):
                note += f"; Gate 1 FAILS in the discovery animals (J={f2(kd.coh_J, 3)}), so no frozen genes"
            put("recurrence", "pass" if bool(k.passed) else "fail",
                f"confirmation animals: {int(k.n_gateway)} gateway cells, J={f2(k.coh_J)}" + ("; third-state flag" if k.flagged_third_state else ""),
                SRC["recurrence_kid"], note, short=f"{int(k.n_gateway):,}" + ("\ndisc. fail" if not bool(kd.passed) else ""))
        elif ds in ("pancreas", "pancreas_e14"):
            if pair not in SHARED:
                put("recurrence", "not testable", "", "", "pair not annotated as a boundary in E14.5: no independent unit", short="no unit")
            else:
                other = "pancreas_e14" if ds == "pancreas" else "pancreas"
                o = b27.loc[(other, pair)]
                val = f"{'E14.5' if other == 'pancreas_e14' else 'E15.5'}: {int(o.n_gateway)} gateway cells, J={f2(o.coh_J)}"
                note = "other stage, frozen X_bmi_joint (Gate 1 calibration run)"
                if ds == "pancreas":
                    pr = p3r.loc[pair]
                    val += f"; E14.5 gene-disjoint retrain: {int(pr.n_gateway)} cells ({'pass' if pr.passed else 'fail'})"
                put("recurrence", "pass" if bool(o.passed) else "fail", val, SRC["recurrence_panc"], note,
                    short=f"{'E14.5' if other == 'pancreas_e14' else 'E15.5'}\n{int(o.n_gateway):,}")
        else:  # WOT
            other = "wot_2i" if ds == "wot_serum" else "wot_serum"
            o = b27.loc[(other, pair)]
            put("recurrence", "pass" if bool(o.passed) else "fail",
                f"{ATLAS[other]}: {int(o.n_gateway)} gateway cells, J={f2(o.coh_J, 3)}", SRC["recurrence_wot"],
                "other condition (frozen X_bmi_joint, Gate 1 calibration run). In the held-out WOT analysis the serum-encoder projection of 2i fails assortativity (AUROC 0.52); 2i retrain without the frozen genes passes (178 cells)",
                short=f"{'2i' if other == 'wot_2i' else 'serum'}\n{int(o.n_gateway):,}")
        # held-out bell genes
        if not e1:
            put("heldout_genes", "not testable", "", "", NT)
        elif ds == "kidney":
            if pair not in krep.index:
                put("heldout_genes", "fail", "0 held-out bell genes", SRC["heldout_genes_kid"], "no discovery interface (Gate 1 fails in discovery animals): no frozen genes", short="none\nfrozen")
            else:
                k = krep.loc[pair]
                if not (k.K > 0):
                    put("heldout_genes", "fail", "0 frozen bell genes", SRC["heldout_genes_kid"], "discovery froze no bell/valley gene", short="none\nfrozen")
                else:
                    put("heldout_genes", "pass" if k.confirmed >= 1 else "fail",
                        f"{int(k.confirmed)}/{int(k.K)} frozen bell genes confirmed in held-out animals (rate {f2(k.rate)}; matched-null q99 {f2(k.null_q99)})",
                        SRC["heldout_genes_kid"], "" if k.pass_P else "replication rate not above matched-null q99 (replication criterion not met)",
                        short=f"{int(k.confirmed)}/{int(k.K)}" + ("" if k.pass_P else "\n<null q99"))
        elif ds in ("pancreas", "pancreas_e14"):
            ncs = int(pcs_bell.get(key, 0))
            cs_txt = f"count-split test fold: {ncs} bell, {int(pcs_valley.get(key, 0))} valley"
            if pair in SHARED:
                pr = prep.loc[pair]
                put("heldout_genes", "pass" if pr.confirmed >= 1 else "fail",
                    f"{int(pr.confirmed)}/{int(pr.K)} E15.5-frozen bell genes confirmed on E14.5 counts (matched-null q99 {f2(pr.null_q99)}); {cs_txt}",
                    SRC["heldout_genes_panc_rep"] + "; " + SRC["heldout_genes_panc_cs"], "", short=f"{int(pr.confirmed)}/{int(pr.K)}")
            else:
                put("heldout_genes", "pass" if ncs >= 1 else "fail", cs_txt, SRC["heldout_genes_panc_cs"],
                    "count-split only (no independent unit)" + ("; no glmGamPoi call on the test fold" if ncs == 0 else ""),
                    short=f"{ncs} (split)")
        elif ds == "gastrulation":
            g = grep.loc[GAST_TAG[pair]]
            put("heldout_genes", "pass" if g.confirmed_bell >= 1 else "fail",
                f"{int(g.confirmed_bell)}/{int(g.K_bell)} frozen bell genes confirmed in held-out pools (matched-null q99 {f2(g.null_bell_q99)})",
                SRC["heldout_genes_gast"], "" if g.pass_P else "replication rate not above matched-null q99 (replication criterion not met)",
                short=f"{int(g.confirmed_bell)}/{int(g.K_bell)}" + ("" if g.pass_P else "\n<null q99"))
        else:
            nb, nv, genes = wot_tf[ds]
            val = f"test fold: {nb} bell ({genes}), {nv} valley"
            if ds == "wot_serum":
                val += f"; serum->2i: {ii['confirmed']}/{ii['K']} bell confirmed ({', '.join(ii['confirmed_genes'])})"
            put("heldout_genes", "pass" if nb >= 1 else "fail", val, SRC[f"heldout_genes_{ds}"],
                "2i gateway component third-state flagged in the training fold (21%)" if ds == "wot_2i" else "", short=f"{nb} (split)")
        # depth: primary (strict) reading of the depth check; the secondary (IUT) reading goes into the note
        if not e1:
            put("depth", "not testable", "", SRC["depth"], NT)
        else:
            e = e4b.loc[key]
            val = (f"UMI G/A/B {e.med_umi_G:.0f}/{e.med_umi_Aflank:.0f}/{e.med_umi_Bflank:.0f} (p>A {fp(e.p_umi_G_gt_A)}, p>B {fp(e.p_umi_G_gt_B)}); "
                   f"genes {e.med_genes_G:.0f}/{e.med_genes_Aflank:.0f}/{e.med_genes_Bflank:.0f} (p>A {fp(e.p_genes_G_gt_A)}, p>B {fp(e.p_genes_G_gt_B)}); "
                   f"simulated A+B doublets UMI {e.dbl_summed_median_umi:.0f}, genes {e.dbl_summed_median_genes:.0f}")
            note = "IUT reading (secondary): " + ("pass" if e.E4b_secondary_IUT_pass else "fail")
            put("depth", "pass" if e.E4b_primary_pass else "fail", val, SRC["depth"], note,
                short=f"{e.ratio_umi_G_over_A:.2f}|{e.ratio_umi_G_over_B:.2f}" + ("" if e.E4b_primary_pass else ("\nIUT pass" if e.E4b_secondary_IUT_pass else "\nIUT fail")))
        # held-out genes and depth combined
        c4 = [recs["heldout_genes"]["call"], recs["depth"]["call"]]
        put("heldout_and_depth", "pass" if all(c == "pass" for c in c4) else ("not testable" if "not testable" in c4 else "fail"),
            "", "held-out genes and depth", "")
        # fate (WOT)
        if ds.startswith("wot"):
            if not e5_res:
                put("fate", "pending", "", SRC["fate"], "same-day comparison not yet reported", short="pending")
            else:
                a1 = json.load(open(C / "wot_sameday/out/verdict.json"))["A1"]["serum" if ds == "wot_serum" else "2i"]
                put("fate", "pass" if a1["excludes_0_favoring_gateway"] else "fail",
                    f"A1 top-decile F_iPSC vs same-library matched MET cells: log-OR {f2(a1['log_or'])} (95% CI {f2(a1['ci'][0])}, {f2(a1['ci'][1])})",
                    SRC["fate"] + "; wot_sameday/out/verdict.json", "same-day comparison (frozen full-depth sets 66 / 243)",
                    short=f"logOR\n{f2(a1['log_or'])}")
        else:
            put("fate", "n/a", "", "", "WOT only")
        # scVI agreement
        p6 = pb.loc[key]
        call6 = "pass" if bool(p6.gate1_robust) else "fail"
        put("scvi", call6, f"scVI Gate 1 passes in {int(p6.scvi_n_pass)}/3 seeds; BMI {'passes' if p6.bmi_passed else 'fails'}",
            SRC["scvi"], "agreement of the Gate 1 call" + ("" if e1 else " (both say no interface)" if call6 == "pass" else " (scVI finds an interface BMI rejects)"),
            short=f"{int(p6.scvi_n_pass) if p6.bmi_passed else 3 - int(p6.scvi_n_pass)}/3")
        # label sensitivity
        if key in e7m:
            e = e7m[key]
            put("labels", "pass" if bool(e.meets_P) else "fail",
                f"Jaccard {f2(e.jaccard_mean)} (95% CI {f2(e.jaccard_ci_lo)}-{f2(e.jaccard_ci_hi)}); Gate 1 {e.gate1_pass} at 10% flips", SRC["labels"],
                "annotation-sensitive in the training-fold representation" if bool(e.annotation_sensitive) else "", short=f"J {f2(e.jaccard_mean)}")
        else:
            put("labels", "n/a", "", SRC["labels"], "not a focal boundary")
        # velocity occupancy (not reported)
        if flux is not None and ((flux.dataset == ds) & (flux.pair == pair)).any():
            fr = flux[(flux.dataset == ds) & (flux.pair == pair) & (flux.kernel == "0.8vel+0.2conn")].iloc[0]
            fv = flux[(flux.dataset == ds) & (flux.pair == pair) & (flux.kernel == "1.0vel")].iloc[0]
            ok = (fr.enrichment > 1) and (fr.primary_p_BH <= 0.05)
            put("flux", "pass" if ok else "fail",
                f"enrichment {f2(fr.enrichment)} (null q95 {f2(fr.primary_q95)}; p_BH {fp(fr.primary_p_BH)}); Omega null p_BH {fp(fr.omega_p_BH)}; velocity-only {f2(fv.enrichment)} (p_BH {fp(fv.primary_p_BH)})",
                SRC["flux"], "velocity occupancy, not reported", short=f"\u00d7{f2(fr.enrichment)}\nq {fq(fr.primary_p_BH)}")
        elif ds in ("pancreas", "pancreas_e14", "gastrulation") and e1:
            put("flux", "pending", "", SRC["flux"], "velocity occupancy not run")
        else:
            put("flux", "n/a", "", "", "no velocity kernel" if e1 else NT)
        # "demonstrated" summaries (not reported): all five criteria pass; the same with recurrence not testable;
        # the same with the secondary (IUT) depth reading
        demo = all(recs[c]["call"] == "pass" for c in ("gate1", "localized", "recurrence", "heldout_genes", "depth"))
        demo_x3 = (not demo) and all(recs[c]["call"] == "pass" for c in ("gate1", "localized", "heldout_genes", "depth")) and recs["recurrence"]["call"] == "not testable"
        demo_iut = all(recs[c]["call"] == "pass" for c in ("gate1", "localized", "recurrence", "heldout_genes")) and e1 and bool(e4b.loc[key].E4b_secondary_IUT_pass)
        long.extend(recs.values())
        w = {"dataset": ds, "atlas": ATLAS[ds], "pair": pair}
        for c, v in recs.items():
            w[c] = v["call"]
            w[f"{c}_value"] = v["value"]
            w[f"{c}_short"] = v["short"]
        w["demonstrated"] = demo
        w["third_state_flag"] = bool(r.flagged_third_state)
        w["demonstrated_except_recurrence_not_testable"] = demo_x3
        w["demonstrated_under_depth_IUT_reading"] = demo_iut
        wide.append(w)
    L = pd.DataFrame(long)
    W = pd.DataFrame(wide)
    W["_o"] = W.dataset.map({d: i for i, d in enumerate(ORDER)})
    W = W.sort_values(["_o"], kind="stable").drop(columns="_o")
    OUT.mkdir(parents=True, exist_ok=True)
    L.to_csv(OUT / "scorecard.csv", index=False)
    W.to_csv(OUT / "scorecard_wide.csv", index=False)
    D = W[W.demonstrated | W.demonstrated_except_recurrence_not_testable | W.demonstrated_under_depth_IUT_reading][
        ["atlas", "pair", "demonstrated", "demonstrated_except_recurrence_not_testable", "demonstrated_under_depth_IUT_reading", "fate", "scvi", "labels", "flux", "flux_value"]]
    D.to_csv(OUT / "demonstrated.csv", index=False)
    print(W[["atlas", "pair", "gate1", "localized", "recurrence", "heldout_genes", "depth", "fate", "scvi", "labels", "flux", "demonstrated", "demonstrated_except_recurrence_not_testable", "demonstrated_under_depth_IUT_reading"]].to_string())


if __name__ == "__main__":
    main()
