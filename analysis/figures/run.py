"""Driver for the figure scripts of this folder (rendering only; every script reads stored outputs).

Renders the main figures (Figs. 1-11), Extended Data Figs. 1, 7, 12 and 15, alternative layouts of Figs. 1 and 2 and
the figures of analyses that the text describes without a figure (ed2, ed4-ed8, ed_graph_comparison). Each script
runs in its own process, so no script's rcParams leak into the next. A failing script is reported with the end of
its stderr and the driver continues; the exit code is 1 if any script failed.

Not run here: Extended Data Fig. 6 (ed_lambda_sweep.py, after original_analysis/pbmc/render_bv_lambda_sweep.py has
written the sweep table) and the Extended Data figures drawn by supplement/figures/figS*.py. fig1_overview.py and
fig2_bmi_pipeline.py are panel libraries and are not run on their own.

Inputs: outputs of the analyses under work_dir (analysis/README.md, "Paper items and scripts"), the archive under
original_root, and artwork_dir/fig_principle.png. Outputs: <figures_dir>/<name>.{pdf,png} and panel source tables in
<work_dir>/figures/panel_sources/. Output names keep the names the scripts were written under (fig4_wot_interface is
Fig. 3, for example); the comments below give the paper numbers.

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
    # Fig. 11 (fig12_evidence), Fig. 5 (fig6_wot), Extended Data Fig. 7 (drawn as fig3_pbmc), Fig. 9i (fig10j_crossstage)
    "fig12_evidence", "fig6_wot", "fig3_pbmc", "fig10j_crossstage",
    # fig1ab_met_fix.py writes the painting of Fig. 1a, b (MET label fix), read by both Fig. 1 layouts below.
    # fig1_principle_workflow.py and fig2_simulations.py draw alternative layouts of Figs. 1 and 2 (not figures of the
    # paper) and hold panel code used below (Extended Data Fig. 1; graph-comparison panels)
    "fig1ab_met_fix", "fig1_principle_workflow", "fig2_simulations",
    # Fig. 4 (fig5_wot_program), Fig. 3 (fig4_wot_interface), Fig. 9a-h (fig10_pancreas_hilltop), Fig. 8 (fig9_pancreas),
    # Fig. 6 (fig7_gastrulation), Fig. 7 (fig8_gastrulation_regulators) and Fig. 10 (fig11_kidney)
    "fig5_wot_program", "fig4_wot_interface", "fig10_pancreas_hilltop", "fig9_pancreas",
    "fig7_gastrulation", "fig8_gastrulation_regulators", "fig11_kidney",
    # Extended Data Fig. 12 (ed3_wot_covariates) and Extended Data Fig. 15 (ed9_kidney_timematched); ed2, ed5, ed6, ed7
    # and ed8 draw analyses that the text reports without a figure (not figures of the paper)
    "ed2_wot_scvi", "ed3_wot_covariates", "ed5_wot_controls", "ed6_wot_cellrank",
    "ed7_pancreas_hilltop_permutation", "ed8_pancreas_hilltop", "ed9_kidney_timematched",
    # per-day WOT enrichment of the top-percentile sets (serum original maps, 2i/LIF recomputed maps; not a figure of
    # the paper)
    "ed4_wot_perday",
    # Fig. 1 (a, b painting; c workflow), Fig. 2 (a calibration; b benchmark), Extended Data Fig. 1 (BMI-scVI
    # pipeline), a stand-alone layout of the graph comparison (ed_graph_comparison; not a figure of the paper, whose
    # Extended Data Fig. 5 is drawn by supplement/figures/figS4_graph_comparison.py) and Extended Data Fig. 7 (byte
    # copy of the fig3_pbmc output under its Extended Data name; must run after fig3_pbmc)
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
