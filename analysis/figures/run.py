"""Driver for the main and Extended Data figures (figure rendering only). Renders every figure from stored outputs
(Extended Data Fig. 2 is drawn by original_analysis/pbmc/render_bv_lambda_sweep.py), one process per script (so no script's rcParams leak into the next).

Usage: nice python analysis/figures/run.py
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

CODE = Path(__file__).resolve().parent
PY = P.PYTHON
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
SCRIPTS = [
    # Fig. 11, Fig. 5, Extended Data Fig. 3 (drawn as fig3_pbmc), Fig. 9i
    "fig12_evidence", "fig6_wot", "fig3_pbmc", "fig10j_crossstage",
    # fig1ab_met_fix.py writes the painting of Fig. 1a, b (MET label fix), read by both Fig. 1 layouts below.
    # fig1_principle_workflow.py and fig2_simulations.py draw the earlier layouts of Figs. 1 and 2 (not figures of the
    # paper) and hold panel code used below; fig1_overview.py and fig2_bmi_pipeline.py are panel libraries
    "fig1ab_met_fix", "fig1_principle_workflow", "fig2_simulations",
    # Figs. 4, 3, 9a-h, 8, 6, 7 and 10
    "fig5_wot_program", "fig4_wot_interface", "fig10_pancreas_hilltop", "fig9_pancreas",
    "fig7_gastrulation", "fig8_gastrulation_regulators", "fig11_kidney",
    # Extended Data Figs. 4, 5, 7, 8, 9, 10 and 11
    "ed2_wot_scvi", "ed3_wot_covariates", "ed5_wot_controls", "ed6_wot_cellrank",
    "ed7_pancreas_hilltop_permutation", "ed8_pancreas_hilltop", "ed9_kidney_timematched",
    # Extended Data Fig. 6 (serum original maps, 2i/LIF recomputed maps)
    "ed4_wot_perday",
    # Fig. 1 (a, b painting; c workflow), Fig. 2 (a calibration; b benchmark), Extended Data Fig. 1 (BMI-scVI
    # pipeline), the stand-alone graph comparison of an earlier draft (ed_graph_comparison; the paper shows it in
    # Supplementary Fig. S4) and Extended Data Fig. 3 (byte copy of the fig3_pbmc output under its Extended Data
    # name; must run after fig3_pbmc)
    "fig1_principle_workflow_v2", "fig2_simulations_v2", "ed_bmi_pipeline", "ed_graph_comparison", "ed_pbmc_thinning",
]
failed = []
for s in SCRIPTS:
    r = subprocess.run([PY, str(CODE / f"{s}.py")], cwd=CODE, env=ENV, capture_output=True, text=True)
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {s}", flush=True)
    if r.returncode != 0:
        failed.append(s)
        print(r.stderr[-2000:], flush=True)
sys.exit(1 if failed else 0)
