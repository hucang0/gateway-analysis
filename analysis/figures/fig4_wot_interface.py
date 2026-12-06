"""Fig. 3: a compact MET-iPSC interface in MEF-to-iPSC reprogramming (WOT serum and 2i/LIF).

Panels: (a, c) cell type, (b, d) day, (e, g) F_iPSC, (f, h) smoothed gateway score with the gateway cells, for serum
(a, b, e, f) and 2i/LIF (c, d, g, h); (i) localization test; (j, k) gateway cells per day with the MET-labelled share.

Per-cell table (barcode, day, wot_fine, F_iPSC, full-depth gateway set gw_primary, contact set ct_primary,
smoothed gateway score s_bmi on the trained BMI-scVI latent X_bmi_joint):
    <work_dir>/wot_sameday/out/cells_{serum,2i}.parquet
    (F: serum = stored expression-based maps F_hist; 2i/LIF = recomputed maps (transport_maps), F_new; s_bmi = locked
     interface-test PPR-smoothed score; gw_primary is identical to comparators/contact_sets, 66 / 243 cells)
UMAP coordinates: <original_root>/analysis/exp/wot/results/wot_{serum,2i}/trained/embeddings.h5ad, obsm/X_umap (read
    with h5py; barcode order asserted equal to the per-cell table)
Localization null (999 subcluster relabelings) and observed contact ratio, q (BH):
    <work_dir>/nulls/atlases/localization/null_wot_{serum,2i}_MET__IPS.npy, localization.csv
Display transforms only: F_iPSC drawn as log10 F, clipped to the 1st-99th percentile of the positive values (F = 0
drawn at the lower clip); s clipped at the 99th percentile of positive values; per-day counts are counts of the stored
set by stored day and label.
Outputs: <figures_dir>/fig4_wot_interface.{pdf,png} (the file name keeps the number it was written under);
<work_dir>/figures/panel_sources/fig4_values.csv. Run: python analysis/figures/fig4_wot_interface.py (or run.py).
Needs the adjustText package (label placement in a, c).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

import h5py
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from adjustText import adjust_text

import style as S

# F_iPSC set as in the WOT same-day figures: Arial, italic F, subscript iPSC at >= 6 pt (0.93 x a 6.5-pt label).
# SHRINK_FACTOR is a private matplotlib setting (matplotlib 3.10); without Arial installed, matplotlib substitutes
# another font for the mathtext label.
import matplotlib as _mpl  # noqa: E402
import matplotlib._mathtext as _mathtext  # noqa: E402
_mathtext.SHRINK_FACTOR = 0.93
_mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                      "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial"})
FIPSC = r"$\mathit{F}_{\mathrm{iPSC}}$"

CELLS = {c: P.out("wot_sameday") / f"out/cells_{c}.parquet" for c in ("serum", "2i")}
EMB = {c: P.original(f"analysis/exp/wot/results/wot_{c}/trained/embeddings.h5ad") for c in ("serum", "2i")}
LOC = P.out("nulls/atlases") / "localization"
COND = [("serum", "Serum"), ("2i", "2i/LIF")]
H = 156.0
OTHER_TYPES = ["Stromal", "Epithelial", "Trophoblast", "Neural"]
UNASSIGNED = "#e7e6e1"


def load(cond):
    """Per-cell table of one condition with UMAP coordinates (u1, u2) and the coarse WOT label (first ';' field)."""
    d = pd.read_parquet(CELLS[cond], columns=["barcode", "day", "wot_fine", "F", "gw_primary", "ct_primary", "s_bmi"])
    with h5py.File(EMB[cond], "r") as f:
        obs = f["obs"]
        bc = obs[obs.attrs["_index"]][:].astype(str)
        um = f["obsm"]["X_umap"][:].astype(np.float32)
    assert np.array_equal(bc, d.barcode.astype(str).to_numpy()), "barcode order differs"
    d["u1"], d["u2"] = um[:, 0], um[:, 1]
    d["coarse"] = d.wot_fine.astype(str).str.split(";").str[0]
    return d


def umap_axes(ax, d):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    pad = 0.03
    x0, x1 = np.percentile(d.u1, [0.05, 99.95])
    y0, y1 = np.percentile(d.u2, [0.05, 99.95])
    ax.set_xlim(x0 - pad * (x1 - x0), x1 + pad * (x1 - x0))
    ax.set_ylim(y0 - pad * (y1 - y0), y1 + pad * (y1 - y0))


def cbar(fig, x, y, w, cmap, norm, ticks, labels, title, title_fs=S.FS_SMALL):
    """Horizontal colour bar of width w (mm) at (x, y) mm, with its title to the left."""
    ax = S.ax_mm(fig, x, y, w, 1.5)
    grad = np.linspace(norm.vmin, norm.vmax, 256)[None, :]
    ax.imshow(grad, aspect="auto", cmap=cmap, norm=norm, extent=(norm.vmin, norm.vmax, 0, 1))
    ax.set_yticks([])
    ax.set_xticks(ticks, labels, fontsize=S.FS_SMALL)
    ax.tick_params(axis="x", length=1.5, pad=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(norm.vmin - 0.03 * (norm.vmax - norm.vmin), 0.5, title, ha="right", va="center", fontsize=title_fs,
            color=S.INK2)


def gw_arrow(ax, d, off):
    """Arrow pointing to the median UMAP position of the gateway cells; off = start offset in units of the UMAP span."""
    g = d[d.gw_primary]
    tx, ty = float(np.median(g.u1)), float(np.median(g.u2))
    sx = tx + off[0] * (d.u1.max() - d.u1.min())
    sy = ty + off[1] * (d.u2.max() - d.u2.min())
    ann = ax.annotate("", xy=(tx, ty), xytext=(sx, sy), zorder=8,
                      arrowprops=dict(arrowstyle="-|>", lw=1.0, color=S.GATEWAY, mutation_scale=7, shrinkA=0,
                                      shrinkB=1.5))
    ann.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.4, foreground=S.SURF), pe.Normal()])


def main():
    """Draw panels a-k and write the panel source table."""
    rng = np.random.default_rng(42)  # draw order only
    fig = S.figure(H)
    fig.set_dpi(300)  # rasterized point layers at 300 dpi in the PDF
    src = []
    W, gx = 41.0, 4.0
    xs = [3 + i * (W + gx) for i in range(4)]
    r1, r2, ph = 10.0, 63.0, 35.0
    data = {c: load(c) for c, _ in COND}
    seq_o, seq_b = S.seq_cmap("orange"), S.seq_cmap("blue")
    for k, (cond, cl) in enumerate(COND):
        d = data[cond]
        n_gw = int(d.gw_primary.sum())
        assert n_gw == (66 if cond == "serum" else 243)
        cx = xs[2 * k]
        # condition headers
        for yy in (r1, r2):
            fig.text((cx + W + gx / 2) / S.WIDTH_MM, 1 - (yy - 5.2) / H, cl, ha="center", va="top", fontsize=S.FS,
                     fontweight="bold", color=S.INK)
        order = rng.permutation(len(d))
        # (a, c) cell type: MET and iPSC coloured; other annotated types grey with direct labels
        ax = S.ax_mm(fig, xs[2 * k], r1, W, ph)
        col = np.full(len(d), S.BG_CELLS, dtype=object)
        col[(d.coarse == "") | (d.coarse == "nan")] = UNASSIGNED
        col[d.coarse == "MET"] = S.FLANK_A
        col[d.coarse == "IPS"] = S.FLANK_B
        lay = [(col == UNASSIGNED), (col == S.BG_CELLS), (col == S.FLANK_A), (col == S.FLANK_B)]
        for m in lay:
            idx = order[m.to_numpy()[order]] if hasattr(m, "to_numpy") else order[m[order]]
            ax.scatter(d.u1.to_numpy()[idx], d.u2.to_numpy()[idx], s=0.05, c=col[idx][0] if len(idx) else "k", lw=0,
                       alpha=0.6, rasterized=True)
        texts = []
        for t in OTHER_TYPES + ["MET", "IPS"]:
            m = d.coarse == t
            src.append(dict(panel="a" if cond == "serum" else "c", condition=cond, type=t, n_cells=int(m.sum())))
            if m.sum() < 500:
                continue
            hx, ex, ey = np.histogram2d(d.u1[m], d.u2[m], bins=40)
            bi, bj = np.unravel_index(np.argmax(hx), hx.shape)  # label at the densest bin of the type
            texts.append(ax.text(float((ex[bi] + ex[bi + 1]) / 2), float((ey[bj] + ey[bj + 1]) / 2),
                                 {"IPS": "iPSC"}.get(t, t),
                                 fontsize=S.FS_SMALL, color=S.INK, ha="center", va="center", zorder=6,
                                 path_effects=[pe.withStroke(linewidth=1.8, foreground=S.SURF)]))
        umap_axes(ax, d)
        adjust_text(texts, ax=ax, expand=(1.2, 1.4), only_move={"text": "y"})
        S.letter(fig, xs[2 * k] - 3, r1 - 1.5, "a" if cond == "serum" else "c")
        # (b, d) day
        ax = S.ax_mm(fig, xs[2 * k + 1], r1, W, ph)
        dn = Normalize(0, 18)
        o2 = np.argsort(d.day.to_numpy(), kind="stable")
        ax.scatter(d.u1.to_numpy()[o2], d.u2.to_numpy()[o2], s=0.05, c=d.day.to_numpy()[o2], cmap=seq_b, norm=dn,
                   lw=0, rasterized=True)
        umap_axes(ax, d)
        S.letter(fig, xs[2 * k + 1] - 3, r1 - 1.5, "b" if cond == "serum" else "d")
        cbar(fig, xs[2 * k + 1] + 17, r1 + ph + 1.5, 22, seq_b, dn, [0, 6, 12, 18], ["0", "6", "12", "18"], "day")
        # (e, g) log10 F_iPSC (clipped to the 1st-99th percentile of positive values) + arrow to the gateway cells
        ax = S.ax_mm(fig, xs[2 * k], r2, W, ph)
        Fv = d.F.to_numpy(float)
        lo_, hi_ = np.log10(np.percentile(Fv[Fv > 0], [1, 99]))
        lf = np.clip(np.log10(np.where(Fv > 0, Fv, 10 ** lo_)), lo_, hi_)
        o3 = np.argsort(lf, kind="stable")
        fn = Normalize(lo_, hi_)
        ax.scatter(d.u1.to_numpy()[o3], d.u2.to_numpy()[o3], s=0.05, c=lf[o3], cmap=seq_o, norm=fn, lw=0,
                   rasterized=True)
        src.append(dict(panel="e" if cond == "serum" else "g", condition=cond, log10F_clip_lo_q01=lo_,
                        log10F_clip_hi_q99=hi_, n_F_zero=int((Fv == 0).sum())))
        gw_arrow(ax, d, (0.16, 0.17) if cond == "serum" else (0.18, -0.2))
        umap_axes(ax, d)
        S.letter(fig, xs[2 * k] - 3, r2 - 1.5, "e" if cond == "serum" else "g")
        ax.set_title(FIPSC, fontsize=S.FS, color=S.INK2, pad=1.5, loc="left")  # 6.5 pt so the subscript is >= 6 pt
        tk = [np.ceil(lo_), np.floor(hi_)]
        cbar(fig, xs[2 * k] + 17, r2 + ph + 1.5, 22, seq_o, fn, tk, [f"{int(t)}" for t in tk], "log10 " + FIPSC, title_fs=S.FS)
        # (f, h) smoothed gateway score + full-depth gateway cells (crosses)
        ax = S.ax_mm(fig, xs[2 * k + 1], r2, W, ph)
        s = d.s_bmi.to_numpy(float)
        pos = s > 0
        clip = float(np.percentile(s[pos], 99))
        sn = Normalize(0, clip)
        ax.scatter(d.u1.to_numpy()[~pos], d.u2.to_numpy()[~pos], s=0.05, c=S.BG_CELLS, lw=0, alpha=0.5,
                   rasterized=True)
        o4 = np.where(pos)[0][np.argsort(s[pos])]
        ax.scatter(d.u1.to_numpy()[o4], d.u2.to_numpy()[o4], s=0.25, c=np.clip(s[o4], 0, clip), cmap=seq_o, norm=sn,
                   lw=0, rasterized=True)
        g = d[d.gw_primary]
        ax.scatter(g.u1, g.u2, marker="x", s=7, c=S.GATEWAY, linewidths=0.6, zorder=7)
        umap_axes(ax, d)
        S.letter(fig, xs[2 * k + 1] - 3, r2 - 1.5, "f" if cond == "serum" else "h")
        ax.set_title("Gateway score", fontsize=S.FS_SMALL, color=S.INK2, pad=1.5, loc="left")
        cbar(fig, xs[2 * k + 1] + 17, r2 + ph + 1.5, 22, seq_o, sn, [0, clip], ["0", f"{clip:.2f}"], "score")
        src.append(dict(panel="f" if cond == "serum" else "h", condition=cond, n_gateway=n_gw,
                        n_score_positive=int(pos.sum()), score_clip_q99=clip))

    # legend rows under (a-d) and (e-h)
    def legend_row(y, items):
        lg = S.ax_mm(fig, 3, y, 176, 3.2)
        lg.axis("off")
        lg.set_xlim(0, 176)
        lg.set_ylim(0, 1)
        x = 0.0
        for kind, c, lab in items:
            if kind == "dot":
                lg.scatter([x + 1], [0.5], s=9, c=c, lw=0)
            elif kind == "x":
                lg.scatter([x + 1], [0.5], s=9, c=c, marker="x", linewidths=0.7)
            elif kind == "arrow":
                lg.annotate("", xy=(x + 2.2, 0.5), xytext=(x - 0.2, 0.5),
                            arrowprops=dict(arrowstyle="-|>", lw=1.0, color=c, mutation_scale=6))
            lg.text(x + 2.8, 0.5, lab, fontsize=S.FS_SMALL, va="center", color=S.INK)
            x += 4.0 + 1.15 * len(lab)

    legend_row(r1 + ph + 7.4, [("dot", S.FLANK_A, "MET"), ("dot", S.FLANK_B, "iPSC"),
                               ("dot", S.BG_CELLS, "other annotated types"),
                               ("dot", UNASSIGNED, "unassigned")])
    legend_row(r2 + ph + 7.4, [("arrow", S.GATEWAY, "gateway cells"),
                               ("x", S.GATEWAY, "gateway cells"), ("dot", S.BG_CELLS, "score 0")])

    # (i) contact ratio against 999 subcluster relabelings ---------------------------------------------
    r3 = 119.0
    loc = pd.read_csv(LOC / "localization.csv")
    S.letter(fig, 0, r3 - 3.5, "i")
    fig.text(6 / S.WIDTH_MM, 1 - (r3 - 3.0) / H, "Localization test", fontsize=S.FS, fontweight="bold",
             color=S.INK, va="top")
    for k, (cond, cl) in enumerate(COND):
        nul = np.load(LOC / f"null_wot_{cond}_MET__IPS.npy")
        r = loc[loc.dataset == f"wot_{cond}"].iloc[0]
        assert len(nul) == 999
        ax = S.ax_mm(fig, 13, r3 + 6.5 + k * 13.5, 40, 6.5)
        ax.hist(nul, bins=np.linspace(0, 1.0, 51), color=S.OTHER, edgecolor=S.SURF, linewidth=0.3, zorder=2)
        ymax = ax.get_ylim()[1]
        ax.plot([r.contact_ratio] * 2, [0, ymax], color=S.GATEWAY, lw=1.4, zorder=3, solid_capstyle="butt")
        ax.set_xlim(0, 1.0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.text(-0.02, 0.5, cl, transform=ax.transAxes, ha="right", va="center", fontsize=S.FS_SMALL, color=S.INK)
        ax.text(0.0, 1.12, f"q = {r.p_BH:.4f}", transform=ax.transAxes, fontsize=S.FS_SMALL, color=S.INK,
                va="bottom", ha="left")
        if k == 1:  # direct labels instead of a "grey: ...; blue: ..." footer
            ax.text(r.contact_ratio + 0.02, 0.4, "observed", transform=ax.get_xaxis_transform(),
                    fontsize=S.FS_SMALL, color=S.INK2, va="center", ha="left")
            ax.text(0.55, 0.5, "subcluster relabelings", transform=ax.get_xaxis_transform(),
                    fontsize=S.FS_SMALL, color=S.INK2, va="center", ha="left")
        if k == 1:
            ax.set_xlabel("Contact ratio |C| / min(nA, nB)", labelpad=1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        else:
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], [])
        src.append(dict(panel="i", condition=cond, contact_ratio=r.contact_ratio, n_contact=int(r.n_contact),
                        n_A=int(r.n_A), n_B=int(r.n_B), null_q05=r.null_q05, null_q50=r.null_q50, p=r.p, q=r.p_BH,
                        n_null=len(nul)))

    # (j, k) per-day gateway cell counts with the MET-labelled share ------------------------------------
    for k, (cond, cl) in enumerate(COND):
        d = data[cond]
        g = d[d.gw_primary]
        days = np.sort(g.day.unique())
        tot = g.groupby("day").size().reindex(days).to_numpy()
        met = g[g.coarse == "MET"].groupby("day").size().reindex(days).fillna(0).to_numpy()
        x0 = 68 + k * 57
        ax = S.ax_mm(fig, x0, r3 + 5, 50, 22)
        ax.bar(days, tot, width=0.42, color=S.GATEWAY, zorder=2, label="gateway cells")
        ax.bar(days, met, width=0.22, color=S.FLANK_A, zorder=3, label="MET-labeled")
        ax.set_xlim(6.5, 18.2)
        ax.set_xticks([8, 10, 12, 14, 16, 18])
        ax.set_xlabel("Day", labelpad=1)
        ax.set_ylabel("Gateway cells", labelpad=1)
        S.ygrid(ax)
        S.letter(fig, x0 - 9, r3 - 3.5, "j" if cond == "serum" else "k")
        ax.set_title(cl, fontsize=S.FS_SMALL, color=S.INK, loc="left", pad=2)
        for dd, t_, m_ in zip(days, tot, met):
            src.append(dict(panel="j" if cond == "serum" else "k", condition=cond, day=float(dd), n_gateway=int(t_),
                            n_MET_labelled=int(m_)))
        if k == 1:
            ax.legend(loc="upper right", fontsize=S.FS_SMALL, handlelength=1.0)
    S.SRC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(src).to_csv(S.SRC / "fig4_values.csv", index=False)
    print(S.save(fig, "fig4_wot_interface"))


if __name__ == "__main__":
    main()
