"""Shared loaders and colours for the pancreas figures: Figs. 8 and 9 (fig9_pancreas.py, fig10_pancreas_hilltop.py)
and the hilltop figures ed7_pancreas_hilltop_permutation.py and ed8_pancreas_hilltop.py (not figures of the paper).
Reads stored outputs only. "V1" in names below means the original analysis.

Locations: EMB, FULL and V1 are in the archive (<original_root>); V1_DER is
<work_dir>/original_analysis/pancreas/results/derived/pancreas (written by
original_analysis/pancreas/build_pancreas_derived_tables.py); CS and REP are under <work_dir>.

Colours (cell identity is fixed across the pancreas figures):
  gateway cells (any gateway set, including hilltop cells)  S.GATEWAY blue #2a78d6
  Alpha  #1baf7a (aqua)    Beta  #eb6834 (orange)
  Pre-endocrine #52514e (dark neutral), Ngn3 high EP #9b9a94 (mid neutral), other types #d6d5cf (light neutral)
Blue / aqua / orange are the first three palette slots (every pair stays distinct under colour-vision deficiency).
The neutral steps are not hues and always carry direct text labels. Violet is not used: it is too close to the gateway
blue (colour difference dE 4.5 under simulated colour-vision deficiency, 10.5 with normal vision).
"""
from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import style as S

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

EMB = P.original("original/bmi_paper/exp/pancreas/results/pancreas/trained/embeddings.h5ad")
FULL = P.original("original/bmi_paper/exp/pancreas/results/inputs/pancreas_full.h5ad")
V1 = P.original("analysis/exp/pancreas/results")
V1_GW = V1 / "gateway/pancreas"
V1_DER = P.out("original_analysis/pancreas") / "results/derived/pancreas"
CS = P.out("comparators") / "contact_sets"
REP = P.out("heldout/atlases") / "pancreas_e15_to_e14/gate2_tmm_groups"

ALPHA_C, BETA_C = S.AQUA, S.ORANGE
PRE_C, NGN3H_C, OTHER_T = "#52514e", "#9b9a94", "#d6d5cf"
TYPE_COL = {"Pre-endocrine": PRE_C, "Alpha": ALPHA_C, "Beta": BETA_C, "Ngn3 high EP": NGN3H_C,
            "Ductal": OTHER_T, "Ngn3 low EP": OTHER_T, "Delta": OTHER_T, "Epsilon": OTHER_T}
GREY_RAMP = ["#e1e0d9", "#c3c2b7", "#a9a8a2", "#898781", "#6b6a66", "#52514e", "#2e2d2b", "#0b0b0b"]


def grey_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq_grey", GREY_RAMP)


def diverging_cmap():
    """Diverging map blue <-> red with a neutral grey midpoint."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div_blue_red", ["#1c5cab", "#6da7ec", "#f0efec", "#ee8a89", "#c23534"])


class Bundle:
    """E15.5 pancreas cells: obs names, cell types (obs clusters) and UMAP of the trained embedding, plus the raw
    counts of pancreas_full.h5ad in the same cell order (asserted)."""

    def __init__(self):
        e = ad.read_h5ad(EMB, backed="r")
        self.obs_names = np.asarray(e.obs_names).astype(str)
        self.cell_types = np.asarray(e.obs["clusters"]).astype(str)
        self.umap = np.asarray(e.obsm["X_umap"])[:, :2]
        e.file.close()
        f = ad.read_h5ad(FULL)
        assert (np.asarray(f.obs_names).astype(str) == self.obs_names).all()
        self.counts = f.layers["counts"]
        self.var = pd.Index(np.asarray(f.var_names).astype(str))

    def log1p(self, gene, mask=None):
        j = self.var.get_loc(gene)
        x = self.counts[:, j]
        x = x.toarray().ravel() if sparse.issparse(x) else np.asarray(x).ravel()
        x = np.log1p(x.astype(float))
        return x if mask is None else x[mask]


def frozen_gateway_mask(obs_names, tag):
    """Full-depth gateway set as a boolean mask over obs_names (comparator analysis contact_sets; locked interface
    test on the trained BMI-scVI latent X_bmi_joint)."""
    c = pd.read_csv(CS / f"pancreas__{tag}_cells.csv")
    g = c[c.role == "gateway"]
    assert (obs_names[g.row.values] == g.obs_name.values).all()
    m = np.zeros(len(obs_names), bool)
    m[g.row.values] = True
    return m


def v1_smoothed(pair_dir):
    """Smoothed gateway score of the original pipeline for one pair (bridge_diffused.npy in the archive)."""
    return np.load(V1_GW / pair_dir / "bridge_diffused.npy").astype(float)


def v1_cores(bundle, percentile=95, corridor=True):
    """Original percentile-selected alpha-exit and beta-exit sets, rebuilt from the stored smoothed scores and the
    stored thresholds in hilltop_threshold_sweep.csv (no recomputation of thresholds)."""
    sw = pd.read_csv(V1_DER / "hilltop_threshold_sweep.csv").set_index("percentile").loc[percentile]
    a = v1_smoothed("Pre-endocrine_Alpha") > sw.threshold_alpha
    b = v1_smoothed("Pre-endocrine_Beta") > sw.threshold_beta
    if corridor:
        cor = np.isin(bundle.cell_types, ["Pre-endocrine", "Alpha", "Beta"])
        a, b = a & cor, b & cor
    return a, b, sw


def hilltop_mask(bundle):
    """The 54 hilltop cells of the original 95th-percentile sets (hilltop_cells_95.csv) as a mask over the cells."""
    h = pd.read_csv(V1_DER / "hilltop_cells_95.csv")
    return np.isin(bundle.obs_names, h.barcode.astype(str).values)


def umap_axes(ax, xy, pad=0.04):
    """Square, equal-aspect UMAP view around all points of xy, without ticks or spines."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    x0, x1 = xy[:, 0].min(), xy[:, 0].max()
    y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    span = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set_xlim(cx - span / 2, cx + span / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    ax.set_aspect("equal", adjustable="box")


def umap_frame(ax, xy):
    """Small UMAP axis arrows in the lower-left corner (labels 6 pt)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    L = 0.14 * (x1 - x0)
    ox, oy = x0 + 0.02 * (x1 - x0), y0 + 0.02 * (y1 - y0)
    ax.annotate("", xy=(ox + L, oy), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", lw=0.5, color=S.INK2,
                                                                     mutation_scale=4))
    ax.annotate("", xy=(ox, oy + L), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", lw=0.5, color=S.INK2,
                                                                     mutation_scale=4))
    ax.text(ox + L / 2, oy - 0.012 * (y1 - y0), "UMAP 1", ha="center", va="top", fontsize=S.FS_SMALL, color=S.INK2)
    ax.text(ox - 0.012 * (x1 - x0), oy + L / 2, "UMAP 2", ha="right", va="center", rotation=90,
            fontsize=S.FS_SMALL, color=S.INK2)
