#!/usr/bin/env python3
"""
lambda_BMI penalty sweep on PBMC8k (Extended Data Fig. 6; Supplementary Note 7).

Trains the dense-BMI PBMC model at 16 values of lambda_BMI (0-64,000) x 2 CD8 retention levels (all CD8 T cells,
1,448; 5%, 72) x 3 seeds = 96 fits, and records per fit:
  reconstruction loss and BMI penalty (evaluated after training on all cells; panels a, b),
  CD8 kNN retention: mean CD8 share among the k = 30 latent neighbours of CD8 cells (panel c),
  CD8 cluster purity: largest CD8 share of any Leiden cluster (resolution 1.0) that contains CD8 cells (panel d).
lambda_BMI = 0 is plain scVI (stars in panels c, d); lambda_BMI = 4,000 is the value used for PBMC (Table R4).

Inputs (archive of the original analysis under original_root): original/binary_mi_2025/pbmc/data/pbmc8k_{keep100,
keep005}.h5ad (thinned PBMC8k, counts layer, true_celltype) and results/retrained/pbmc/<keep>/seed0/mi_full.npz (dense
BMI matrix of each thinning level). The model class comes from representations/pbmc_markers/dense_model.py.
Outputs: <work_dir>/original_analysis/pbmc/results/lambda_sweep/lambda_sweep_results.csv (one row per fit; read by
figures/ed_lambda_sweep.py, which draws Extended Data Fig. 6) and this script's own rendering,
<figures_dir>/bv_lambda_sweep.{png,pdf}. The sweep ran on one CUDA GPU (train_model falls back to the CPU).
The original script also wrote a markdown summary and a caption file; these writers are left out.

Usage:
    python render_bv_lambda_sweep.py              # train the missing fits (existing rows are kept), then plot
    python render_bv_lambda_sweep.py --plot-only  # plot from the stored results table
"""
import os, sys, json, argparse, time
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import torch
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

# ── Paths ─────────────────────────────────────────────────────────────
BASE = P.out("original_analysis/pbmc")
FIG_DIR = P.FIGURES
RES_DIR = BASE / "results" / "lambda_sweep"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# archive of the original analysis (read-only)
DATA_DIR = P.original("original/binary_mi_2025/pbmc/data")
EXP_DIR = P.original("results/retrained/pbmc")

# Module path for BmiSCVIJoint: dense PBMC model of representations/pbmc_markers/dense_model.py (code-identical to
# the model module of the original PBMC analysis)
sys.path.insert(0, str(P.ANALYSIS / "representations" / "pbmc_markers"))
from dense_model import BmiSCVIJoint, set_deterministic_seed

# Reference PBMC4k lambda sweep CSV of the original analysis (defined but not read by this script)
PBMC4K_CSV = P.original("original/binary_mi_2025/arxivs") / "arxiv_2" / "v3_pbmc_lambda" / "figures" / "pbmc4k_lambda_losses.csv"

# ── Configuration ─────────────────────────────────────────────────────
LAMBDA_GRID = [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000,
               6000, 8000, 12000, 16000, 32000, 64000]
THINNING = {"keep100": 1.0, "keep005": 0.05}  # share of CD8 T cells kept
SEEDS = [0, 1, 2]       # multiple seeds for error bars
N_LATENT = 10
N_HIDDEN = 128
N_LAYERS = 1
EPOCHS = 300
BATCH_SIZE = 512
K_KNN = 30          # k for kNN retention (as the k = 30 neighbourhood metrics of the PBMC benchmark, Table R1)
K_LEIDEN = 12       # n_neighbors for Leiden clustering
LEIDEN_RES = 1.0
CD8 = "CD8 T cells"
CHOSEN_LAMBDA = 4000

# ── Style ─────────────────────────────────────────────────────────────
# Liberation Sans / Arial are used when installed; matplotlib otherwise falls back to its default font
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial"],
    "font.size": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
})

KEEP_COLORS = {"keep100": "#2ca02c", "keep005": "#d62728"}
KEEP_LABELS = {"keep100": "Full (1,448 CD8)", "keep005": "5% thin (72 CD8)"}
KEEP_MARKERS = {"keep100": "o", "keep005": "s"}


# ── Helper functions ──────────────────────────────────────────────────

def load_data_and_mi(keep_tag):
    """Load PBMC8k thinned dataset and its pre-computed MI matrix."""
    h5_path = DATA_DIR / f"pbmc8k_{keep_tag}.h5ad"
    adata = sc.read_h5ad(str(h5_path))
    adata.obs["_scvi_index"] = np.arange(adata.n_obs, dtype=int)

    mi_path = EXP_DIR / keep_tag / "seed0" / "mi_full.npz"
    mi_full = np.load(str(mi_path))["mi"].astype(np.float32)
    assert mi_full.shape[0] == adata.n_obs
    return adata, mi_full


def train_model(adata, mi_full, lambda_bmi, seed=0):
    """Train BmiSCVIJoint at given lambda. Returns model."""
    set_deterministic_seed(seed)
    scvi.settings.seed = seed

    adata_train = adata.copy()
    BmiSCVIJoint.setup_anndata(
        adata_train,
        layer="counts" if "counts" in adata_train.layers else None,
    )

    # softmax_temp=0 means row normalization (direct MI weighting)
    model = BmiSCVIJoint(
        adata_train,
        mi_full=mi_full,
        n_latent=N_LATENT,
        n_hidden=N_HIDDEN,
        n_layers=N_LAYERS,
        lambda_bmi=float(lambda_bmi),
        softmax_temp=0.0,
        sinkhorn_iters=0,
        sinkhorn_diag_suppress=True,
    )

    accel = "gpu" if torch.cuda.is_available() else "cpu"
    model.train(
        max_epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        accelerator=accel,
        devices=1,
    )
    return model


def compute_losses_posthoc(model, batch_size=512):
    """Compute reconstruction loss and BMI penalty post-hoc."""
    dl = model._make_data_loader(
        adata=model.adata,
        batch_size=batch_size,
        shuffle=False,
    )
    device = model.device
    model.module.eval()

    recon_vals, kl_vals, bmi_vals = [], [], []

    with torch.no_grad():
        for tensors in dl:
            tensors = {k: v.to(device) for k, v in tensors.items()}
            inf_in = model.module._get_inference_input(tensors)
            inf_out = model.module.inference(**inf_in)
            gen_in = model.module._get_generative_input(tensors, inf_out)
            gen_out = model.module.generative(**gen_in)
            loss_out = model.module.loss(tensors, inf_out, gen_out, kl_weight=1.0)

            # Reconstruction loss
            rec = loss_out.reconstruction_loss
            if isinstance(rec, dict):
                rec = rec.get("mean", next(iter(rec.values())))
            if torch.is_tensor(rec):
                rec = float(rec.detach().mean().cpu())
            recon_vals.append(float(rec))

            # KL divergence
            kl = loss_out.kl_local
            if isinstance(kl, dict):
                kl = kl.get("kl_divergence_z", next(iter(kl.values())))
            if torch.is_tensor(kl):
                kl = float(kl.detach().mean().cpu())
            kl_vals.append(float(kl))

            # BMI penalty
            bmi_pen = 0.0
            extra = getattr(loss_out, "extra_metrics", None)
            if extra and "bmi_penalty" in extra:
                bp = extra["bmi_penalty"]
                if torch.is_tensor(bp):
                    bp = float(bp.detach().mean().cpu())
                bmi_pen = float(bp)
            bmi_vals.append(bmi_pen)

    return {
        "recon_loss": float(np.mean(recon_vals)),
        "kl_div": float(np.mean(kl_vals)),
        "bmi_penalty": float(np.mean(bmi_vals)),
    }


def knn_cd8_retention(X, labels, k=K_KNN):
    """Fraction of CD8 cells' k-nearest neighbors that are CD8."""
    mask = labels == CD8
    idx = np.where(mask)[0]
    if len(idx) < 2:
        return np.nan
    nn = NearestNeighbors(n_neighbors=min(k + 1, X.shape[0]))
    nn.fit(X)
    _, nbrs = nn.kneighbors(X[idx])
    return float(mask[nbrs[:, 1:]].mean())


def cd8_cluster_purity(X, labels, n_neighbors=K_LEIDEN, resolution=LEIDEN_RES):
    """Purity of the best CD8 Leiden cluster."""
    tmp = sc.AnnData(np.zeros((X.shape[0], 1)))
    tmp.obsm["X_latent"] = X
    sc.pp.neighbors(tmp, use_rep="X_latent", n_neighbors=n_neighbors)
    sc.tl.leiden(tmp, resolution=resolution, key_added="leiden")

    lei = np.array(tmp.obs["leiden"])
    cd8_mask = labels == CD8
    best_pur = 0.0
    for c in np.unique(lei):
        cmask = lei == c
        n_cd8_in = (cd8_mask & cmask).sum()
        if n_cd8_in > 0:
            pur = n_cd8_in / cmask.sum()
            if pur > best_pur:
                best_pur = pur
    return float(best_pur)


# ── Main pipeline ─────────────────────────────────────────────────────

def run_sweep():
    """Train models at all lambda values × seeds and collect metrics.

    Loads existing CSV and skips already-computed (keep_tag, lambda, seed)
    combinations so we can incrementally add new lambdas or seeds.
    """
    results_csv = RES_DIR / "lambda_sweep_results.csv"

    # Load existing results (if any); tables without a seed column hold seed-0 fits
    if results_csv.exists():
        existing = pd.read_csv(str(results_csv))
        if "seed" not in existing.columns:
            existing["seed"] = 0  # legacy data was all seed=0
        rows = existing.to_dict("records")
        done = set()
        for r in rows:
            done.add((r["keep_tag"], int(r["lambda_bmi"]), int(r["seed"])))
        print(f"Loaded {len(rows)} existing results, {len(done)} unique combos")
    else:
        rows = []
        done = set()

    for keep_tag, frac in THINNING.items():
        print(f"\n{'='*60}")
        print(f"Loading {keep_tag} (frac={frac})")
        print(f"{'='*60}")

        adata, mi_full = load_data_and_mi(keep_tag)
        labels = np.array(adata.obs["true_celltype"])
        n_cd8 = (labels == CD8).sum()
        print(f"  {adata.n_obs} cells, {n_cd8} CD8 T cells")

        for lam in LAMBDA_GRID:
            for seed in SEEDS:
                key = (keep_tag, lam, seed)
                if key in done:
                    print(f"  [skip] {keep_tag}_lam{lam}_s{seed} (already done)")
                    continue

                tag = f"{keep_tag}_lam{lam}_s{seed}"
                print(f"\n--- {tag} ---")
                t0 = time.time()

                # Train
                model = train_model(adata, mi_full, lam, seed=seed)
                Z = model.get_latent_representation()

                # Losses
                losses = compute_losses_posthoc(model)

                # kNN retention
                knn_ret = knn_cd8_retention(Z, labels, k=K_KNN)

                # Cluster purity
                pur = cd8_cluster_purity(Z, labels)

                elapsed = time.time() - t0
                print(f"  recon={losses['recon_loss']:.1f}, "
                      f"kl={losses['kl_div']:.3f}, "
                      f"bmi={losses['bmi_penalty']:.6f}")
                print(f"  kNN_ret={knn_ret:.4f}, purity={pur:.4f}")
                print(f"  Time: {elapsed:.0f}s")

                rows.append({
                    "keep_tag": keep_tag,
                    "keep_frac": frac,
                    "lambda_bmi": lam,
                    "seed": seed,
                    "recon_loss": losses["recon_loss"],
                    "kl_div": losses["kl_div"],
                    "bmi_penalty": losses["bmi_penalty"],
                    "knn_cd8_retention": knn_ret,
                    "cd8_cluster_purity": pur,
                    "n_cells": adata.n_obs,
                    "n_cd8": n_cd8,
                    "elapsed_s": elapsed,
                })

                # Save intermediate
                df = pd.DataFrame(rows)
                df.to_csv(results_csv, index=False)

                # Free memory
                del model, Z
                torch.cuda.empty_cache()

        del adata, mi_full
        torch.cuda.empty_cache()

    print(f"\nResults saved: {results_csv} ({len(rows)} rows)")
    return pd.DataFrame(rows)


def _agg_seeds(df, keep_tag):
    """Aggregate metrics across seeds: return (lambda, mean, sem) arrays."""
    dk = df[df.keep_tag == keep_tag]
    g = dk.groupby("lambda_bmi")
    agg = g.agg(
        recon_mean=("recon_loss", "mean"), recon_sem=("recon_loss", "sem"),
        bmi_mean=("bmi_penalty", "mean"), bmi_sem=("bmi_penalty", "sem"),
        knn_mean=("knn_cd8_retention", "mean"), knn_sem=("knn_cd8_retention", "sem"),
        pur_mean=("cd8_cluster_purity", "mean"), pur_sem=("cd8_cluster_purity", "sem"),
        n_seeds=("recon_loss", "count"),
    ).reset_index().sort_values("lambda_bmi")
    # Fill SEM with 0 for single-seed lambdas
    for col in ["recon_sem", "bmi_sem", "knn_sem", "pur_sem"]:
        agg[col] = agg[col].fillna(0)
    return agg


def make_figure(df):
    """Draw this script's rendering of the sweep (means and SEM over seeds; panels a-d as in the module docstring).

    Extended Data Fig. 6 of the paper is redrawn from the same table by figures/ed_lambda_sweep.py.
    """

    # Ensure seed column exists (legacy compat)
    if "seed" not in df.columns:
        df["seed"] = 0

    n_seeds = df.groupby(["keep_tag", "lambda_bmi"])["seed"].nunique().max()
    print(f"Max seeds per combo: {n_seeds}")

    # Aggregate across seeds
    agg100 = _agg_seeds(df, "keep100")
    agg005 = _agg_seeds(df, "keep005")
    agg100_pos = agg100[agg100.lambda_bmi > 0]
    agg005_pos = agg005[agg005.lambda_bmi > 0]

    # ── Figure layout ─────────────────────────────────────────────────
    fig = plt.figure(figsize=(7.08, 6.8))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.40,
                          left=0.10, right=0.95, top=0.96, bottom=0.07)

    # ── Panel a: L-curve (reconstruction vs BMI penalty) ──────────────
    # Scatter plot with error bars; points ordered by lambda
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.text(-0.22, 1.06, "a", transform=ax_a.transAxes,
              fontsize=12, fontweight="bold", va="bottom")

    ax_a.errorbar(agg100_pos["recon_mean"], agg100_pos["bmi_mean"],
                  xerr=agg100_pos["recon_sem"], yerr=agg100_pos["bmi_sem"],
                  fmt="o", color="#1f77b4", ms=5, lw=0.8, capsize=2,
                  ecolor="#1f77b4", elinewidth=0.6, zorder=3)

    # Annotate a subset of lambda values to avoid clutter
    LABEL_LAMBDAS = {100, 500, 1000, 2000, 4000, 8000, 16000, 64000}
    label_offsets = {
        100: (6, 6), 500: (6, 3), 1000: (6, 0),
        2000: (6, -4), 4000: (0, 0),  # handled separately
        8000: (6, 4), 16000: (-44, -6), 64000: (-44, 4),
    }
    for _, row in agg100_pos.iterrows():
        lam = int(row["lambda_bmi"])
        x, y = row["recon_mean"], row["bmi_mean"]
        if lam == CHOSEN_LAMBDA:
            ax_a.plot(x, y, "o", ms=10, mec="#d62728", mfc="none", mew=2, zorder=5)
            ax_a.annotate(f"$\\lambda$={lam:,}\n(chosen)",
                         xy=(x, y), xytext=(12, 12),
                         textcoords="offset points", fontsize=6,
                         fontweight="bold", color="#d62728",
                         arrowprops=dict(arrowstyle="->", color="#d62728",
                                         lw=0.8, connectionstyle="arc3,rad=0.15"))
        elif lam in LABEL_LAMBDAS:
            dx, dy = label_offsets.get(lam, (5, -6))
            lam_str = f"{lam:,}" if lam >= 1000 else str(lam)
            ax_a.annotate(lam_str, xy=(x, y),
                         xytext=(dx, dy), textcoords="offset points",
                         fontsize=5, color="#666666")

    ax_a.set_xlabel("Reconstruction loss", fontsize=7)
    ax_a.set_ylabel("BMI penalty", fontsize=7)
    ax_a.set_yscale("log")
    ax_a.set_title("L-curve: reconstruction vs BMI trade-off", fontsize=7,
                    fontweight="bold")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # ── Panel b: Dual elbow plot (recon + BMI vs lambda) ──────────────
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.text(-0.22, 1.06, "b", transform=ax_b.transAxes,
              fontsize=12, fontweight="bold", va="bottom")

    color_recon = "#1f77b4"
    color_bmi = "#ff7f0e"

    lam_pos = agg100_pos["lambda_bmi"].values
    line1 = ax_b.errorbar(lam_pos, agg100_pos["recon_mean"],
                           yerr=agg100_pos["recon_sem"],
                           fmt="o-", color=color_recon, lw=1.5, ms=4,
                           capsize=2, elinewidth=0.6, label="Reconstruction loss")
    ax_b.set_xlabel(r"$\lambda_{\mathrm{BMI}}$", fontsize=7)
    ax_b.set_ylabel("Reconstruction loss", color=color_recon, fontsize=7)
    ax_b.tick_params(axis="y", labelcolor=color_recon)
    ax_b.set_xscale("log")

    ax_b2 = ax_b.twinx()
    line2 = ax_b2.errorbar(lam_pos, agg100_pos["bmi_mean"],
                            yerr=agg100_pos["bmi_sem"],
                            fmt="s--", color=color_bmi, lw=1.2, ms=3.5,
                            capsize=2, elinewidth=0.6, label="BMI penalty")
    ax_b2.set_ylabel("BMI penalty", color=color_bmi, fontsize=7)
    ax_b2.tick_params(axis="y", labelcolor=color_bmi)
    ax_b2.set_yscale("log")

    # Highlight elbow range
    ax_b.axvspan(2000, 8000, alpha=0.10, color="#4CAF50", zorder=0,
                 label="Elbow range")
    ax_b.axvline(CHOSEN_LAMBDA, color="#d62728", ls="--", lw=1.0,
                 alpha=0.8, zorder=4)
    ylim = ax_b.get_ylim()
    ax_b.text(CHOSEN_LAMBDA * 1.15, ylim[1] - (ylim[1] - ylim[0]) * 0.05,
              f"$\\lambda$={CHOSEN_LAMBDA:,}", fontsize=6, color="#d62728",
              fontweight="bold", va="top")

    lines = [line1, line2]
    labels_leg = [l.get_label() for l in lines]
    ax_b.legend(lines, labels_leg, fontsize=5.5, loc="center left",
                framealpha=0.9, borderpad=0.3)
    ax_b.set_title("Elbow plot: losses vs $\\lambda_{\\mathrm{BMI}}$", fontsize=7,
                    fontweight="bold")
    ax_b.spines["top"].set_visible(False)
    ax_b2.spines["top"].set_visible(False)

    # ── Panel c: kNN CD8 retention vs lambda ──────────────────────────
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.text(-0.22, 1.06, "c", transform=ax_c.transAxes,
              fontsize=12, fontweight="bold", va="bottom")

    agg_map = {"keep100": agg100, "keep005": agg005}
    for keep_tag in ["keep100", "keep005"]:
        agg_k = agg_map[keep_tag]
        agg_k_pos = agg_k[agg_k.lambda_bmi > 0]
        ax_c.errorbar(agg_k_pos["lambda_bmi"], agg_k_pos["knn_mean"],
                      yerr=agg_k_pos["knn_sem"],
                      marker=KEEP_MARKERS[keep_tag], ls="-", lw=1.5, ms=5,
                      color=KEEP_COLORS[keep_tag], label=KEEP_LABELS[keep_tag],
                      capsize=2, elinewidth=0.6, zorder=3)

    # Baselines (lambda=0) as star markers
    for keep_tag in ["keep100", "keep005"]:
        agg_k = agg_map[keep_tag]
        dk0 = agg_k[agg_k.lambda_bmi == 0]
        if len(dk0) > 0:
            val = dk0["knn_mean"].values[0]
            ax_c.axhline(val, color=KEEP_COLORS[keep_tag], ls=":",
                         lw=0.6, alpha=0.4)
            ax_c.plot(80, val, "*", ms=8, color=KEEP_COLORS[keep_tag],
                      mec="black", mew=0.3, zorder=5, clip_on=False)

    ax_c.axvline(CHOSEN_LAMBDA, color="#d62728", ls="--", lw=1.0, alpha=0.8)
    ax_c.axvspan(2000, 8000, alpha=0.10, color="#4CAF50", zorder=0)
    ax_c.set_xlabel(r"$\lambda_{\mathrm{BMI}}$", fontsize=7)
    ax_c.set_ylabel(f"CD8 kNN retention (k={K_KNN})", fontsize=7)
    ax_c.set_xscale("log")
    ax_c.set_xlim(60, 100000)
    ax_c.legend(fontsize=5.5, loc="lower left", framealpha=0.9,
                borderpad=0.3, bbox_to_anchor=(0.02, 0.38))
    ax_c.text(0.03, 0.34, "$\\bigstar$ = scVI ($\\lambda$=0)",
              transform=ax_c.transAxes, fontsize=5, color="#666666",
              style="italic")
    ax_c.set_title("CD8 T-cell kNN retention vs $\\lambda_{\\mathrm{BMI}}$",
                    fontsize=7, fontweight="bold")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # ── Panel d: CD8 cluster purity vs lambda ─────────────────────────
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.text(-0.22, 1.06, "d", transform=ax_d.transAxes,
              fontsize=12, fontweight="bold", va="bottom")

    for keep_tag in ["keep100", "keep005"]:
        agg_k = agg_map[keep_tag]
        agg_k_pos = agg_k[agg_k.lambda_bmi > 0]
        ax_d.errorbar(agg_k_pos["lambda_bmi"], agg_k_pos["pur_mean"],
                      yerr=agg_k_pos["pur_sem"],
                      marker=KEEP_MARKERS[keep_tag], ls="-", lw=1.5, ms=5,
                      color=KEEP_COLORS[keep_tag], label=KEEP_LABELS[keep_tag],
                      capsize=2, elinewidth=0.6, zorder=3)

    # Baselines
    for keep_tag in ["keep100", "keep005"]:
        agg_k = agg_map[keep_tag]
        dk0 = agg_k[agg_k.lambda_bmi == 0]
        if len(dk0) > 0:
            val = dk0["pur_mean"].values[0]
            ax_d.axhline(val, color=KEEP_COLORS[keep_tag], ls=":",
                         lw=0.6, alpha=0.4)
            ax_d.plot(80, val, "*", ms=8, color=KEEP_COLORS[keep_tag],
                      mec="black", mew=0.3, zorder=5, clip_on=False)

    ax_d.axvline(CHOSEN_LAMBDA, color="#d62728", ls="--", lw=1.0, alpha=0.8)
    ax_d.axvspan(2000, 8000, alpha=0.10, color="#4CAF50", zorder=0)
    ax_d.set_xlabel(r"$\lambda_{\mathrm{BMI}}$", fontsize=7)
    ax_d.set_ylabel("CD8 cluster purity (best Leiden)", fontsize=7)
    ax_d.set_xscale("log")
    ax_d.set_xlim(60, 100000)
    ax_d.legend(fontsize=5.5, loc="lower left", framealpha=0.9,
                borderpad=0.3, bbox_to_anchor=(0.02, 0.38))
    ax_d.text(0.03, 0.34, "$\\bigstar$ = scVI ($\\lambda$=0)",
              transform=ax_d.transAxes, fontsize=5, color="#666666",
              style="italic")
    ax_d.set_title("CD8 cluster purity vs $\\lambda_{\\mathrm{BMI}}$",
                    fontsize=7, fontweight="bold")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    # ── Save ──────────────────────────────────────────────────────────
    for ext in ["png", "pdf"]:
        out = FIG_DIR / f"bv_lambda_sweep.{ext}"
        fig.savefig(str(out), dpi=300, bbox_inches="tight")
        print(f"Saved: {out}")
    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────

def main():
    """Run the sweep (or read the stored table with --plot-only) and draw the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true",
                        help="Skip training, plot from cached results")
    args = parser.parse_args()

    results_csv = RES_DIR / "lambda_sweep_results.csv"

    if args.plot_only:
        if not results_csv.exists():
            print(f"ERROR: {results_csv} not found. Run without --plot-only first.")
            sys.exit(1)
        df = pd.read_csv(str(results_csv))
    else:
        df = run_sweep()

    print(f"\n{'='*60}")
    print("Generating figure...")
    print(f"{'='*60}")
    make_figure(df)

    print("\nDone!")


if __name__ == "__main__":
    main()
