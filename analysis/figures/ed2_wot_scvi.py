"""WOT transition region with scVI and BMI-scVI (panels a-d; output ed2_wot_scvi_vs_bmiscvi). An additional figure
for an analysis described in the text; not a figure of the paper (the paper's scVI and BMI-scVI comparison is Extended
Data Fig. 10, drawn by supplement/figures/figS7_scvi_vs_bmiscvi.py). The ed<n> prefix of the file name is not an Extended Data
number of the paper (analysis/README.md maps the scripts to the paper).

Rows: serum (a, b), 2i/LIF (c, d); columns: BMI-scVI, scVI.
Per condition and model (stored outputs of the original analysis, <original_root>/analysis/exp/wot/results/):
  UMAP        wot_{cond}/trained/embeddings.h5ad (BMI-scVI) and wot_scvi_{cond}/trained/embeddings.h5ad (scVI), obsm X_umap
  zone        gateway[_scvi]/.../MET_IPS/bridge_diffused.npy > 0 (positive-score transition zone)
  gateway     gateway[_scvi]/.../MET_IPS/is_gateway.npy (original percentile-selected set of that model)
Counts are asserted equal to <work_dir>/original_analysis/wot/results/derived/ed17_scvi_vs_bmiscvi_metrics.csv
(written by original_analysis/wot/render_wot_matched_scvi.py).
Outputs: <figures_dir>/ed2_wot_scvi_vs_bmiscvi.{pdf,png}; <work_dir>/figures/panel_sources/ed2_values.csv.
Run: python analysis/figures/ed2_wot_scvi.py (or run.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ed_wot_common as W
import style as S

MODELS = [("bmi", "BMI-scVI"), ("scvi", "scVI")]
ZONE = S.ORANGE


def main():
    """Draw the four UMAP panels and write the panel source table."""
    met = pd.read_csv(W.V1_OUT / "derived/ed17_scvi_vs_bmiscvi_metrics.csv")
    met["model"] = met["model"].replace({"bmi_scvi": "bmi"})
    H = 140.0
    fig = S.figure(H)
    src = []
    letters = iter("abcd")
    rng = np.random.default_rng(0)  # draw order only
    for r, cond in enumerate(("serum", "2i")):
        for c, (model, mlab) in enumerate(MODELS):
            um, major, _ = W.umap_and_labels(model, cond)
            gw, score = W.original_set(model, cond)
            zone = score > 0
            row = met[(met.condition == cond) & (met.model == model)].iloc[0]
            assert int(zone.sum()) == int(row.n_positive_score) and int(gw.sum()) == int(row.n_hard_gateway)
            x0, y0 = 2 + c * 90, 14 + r * 66
            S.letter(fig, x0 - 1.5, y0 - 4.5, next(letters))
            ax = S.ax_mm(fig, x0 + 4, y0, 80, 58)
            order = rng.permutation(um.shape[0])
            ax.scatter(um[order, 0], um[order, 1], s=0.05, c=S.BG_CELLS, alpha=0.5, lw=0, rasterized=True, zorder=1)
            zi = np.flatnonzero(zone)
            ax.scatter(um[zi, 0], um[zi, 1], s=0.08, c=ZONE, alpha=0.7, lw=0, rasterized=True, zorder=2)
            gi = np.flatnonzero(gw)
            ax.scatter(um[gi, 0], um[gi, 1], s=9, marker="x", c=S.GATEWAY, lw=0.7, zorder=4)
            W.umap_axis(ax)
            fig.text((x0 + 4) / 180, 1 - (y0 - 3.6) / H, f"{W.COND_LABEL[cond]} · {mlab}", fontsize=S.FS,
                     fontweight="bold", color=S.INK, va="top")
            # the per-panel cell counts are in the caption
            src.append(dict(condition=cond, model=model, n_cells=um.shape[0], n_positive_score=int(zone.sum()),
                            n_gateway=int(gw.sum()),
                            source=f"analysis/exp/wot/results/{W.GW_DIR[(model, cond)].relative_to(W.V1)}; "
                                   f"{W.EMB[(model, cond)].relative_to(W.V1)} (X_umap)"))
    # legend
    lg = S.ax_mm(fig, 6, 3.0, 170, 4)
    lg.axis("off")
    lg.set_xlim(0, 170)
    lg.set_ylim(0, 1)
    lg.scatter([1], [0.5], s=10, c=S.BG_CELLS, lw=0)
    lg.text(2.6, 0.5, "all cells", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([20], [0.5], s=10, c=ZONE, lw=0)
    lg.text(21.6, 0.5, "positive-score zone", fontsize=S.FS_SMALL, va="center", color=S.INK)
    lg.scatter([50], [0.5], s=12, marker="x", c=S.GATEWAY, lw=0.8)
    lg.text(51.8, 0.5, "gateway cells (top-percentile)", fontsize=S.FS_SMALL, va="center", color=S.INK)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "ed2_values.csv", index=False)
    print(S.save(fig, "ed2_wot_scvi_vs_bmiscvi"))


if __name__ == "__main__":
    main()
