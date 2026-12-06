"""Inputs of the summed-doublet model: per-boundary feature arrays for the real fit, the spike-in validation and the
WOT within-library variants (Methods, "Summed-doublet model and depth diagnostics"; Extended Data Fig. 13).

Run after depth.py. Reads, for the 23 boundaries that pass the interface test (dlib.boundaries23): the per-cell
totals of depth.py (work_dir/depth/e4b/cell_metrics_<ds>.parquet), the gateway and contact cells
(comparators/contact_sets), the counts (archive embeddings; for WOT the raw UMIs of heldout/wot through
wot_sameday/lib.py) and, for WOT, the library of each cell (wot_sameday/out/cells_<cond>.parquet).

Each cache file holds (n, 2) feature arrays (log10 UMI, log10 detected genes):
  xG, xA, xB, xD          gateway cells, A and B flanks, simulated summed A+B doublets (primary fit)
  v_*_ref, v_*_ho         flanks split in random halves: reference half (KDEs and doublets) and held-out half
                          (cells of the spike-in sets), so that spike-in cells never enter their own reference KDE
  wl_*                    WOT within-library: references and doublet parents restricted to libraries that contain
                          gateway cells, weighted by the gateway library composition pi (weights wl_wA, wl_wB)
  wls_*                   strict form: only libraries with enough A and B cells, gateway cells of those libraries only
  wlv_*                   within-library spike-in halves (split per library and side)
Writes out/d1_cache/<tag>.npz, out/d1_wot_libraries_<ds>.csv and out/d1_prepare_meta.json.

Usage: GW_THREADS=6 nice python prepare.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dlib as D  # noqa: E402

D.cap_threads()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

from _lib.core import data, de, doublets  # noqa: E402

sys.path.insert(0, str(P.ANALYSIS / "nulls_and_fate" / "wot_sameday"))
import lib as Lsd  # noqa: E402  (WOT same-day helpers, read-only: CSRStore over the recovered raw UMIs of heldout/wot)

D.CACHE.mkdir(parents=True, exist_ok=True)


def split_half(idx: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Random halves of ``idx`` (the first one gets the extra cell when the size is odd), each sorted."""
    p = rng.permutation(idx.size)
    k = int(np.ceil(idx.size / 2))
    return np.sort(idx[p[:k]]), np.sort(idx[p[k:]])


def lib_weights(cells: np.ndarray, lib: np.ndarray, pi: dict) -> np.ndarray:
    """Weight pi_l / n_l per cell of library l (libraries absent from pi get 0), normalized to sum 1."""
    s = pd.Series(lib[cells])
    n_l = s.map(s.value_counts()).to_numpy(float)
    w = np.array([pi.get(l, 0.0) for l in lib[cells]]) / n_l
    assert w.sum() > 0
    return w / w.sum()


def within_lib_pairs(A: np.ndarray, B: np.ndarray, lib: np.ndarray, libs_both: list, pi: dict, n: int, rng):
    """Doublet parents: library ~ pi over libs_both, then uniform A and B parent of that library."""
    p = np.array([pi[l] for l in libs_both], float)
    p /= p.sum()
    ld = rng.choice(np.arange(len(libs_both)), size=n, p=p)
    ia = np.empty(n, np.int64)
    ib = np.empty(n, np.int64)
    for k, l in enumerate(libs_both):
        sel = np.flatnonzero(ld == k)
        if sel.size == 0:
            continue
        Al, Bl = A[lib[A] == l], B[lib[B] == l]
        ia[sel] = rng.choice(Al, size=sel.size, replace=True)
        ib[sel] = rng.choice(Bl, size=sel.size, replace=True)
    return ia, ib


class Rows:
    """Count rows of a set of cells with exact parent-metric check against the depth-diagnostics parquet."""

    def __init__(self, getter, cells: np.ndarray, tot: np.ndarray, det: np.ndarray):
        self.cells = np.unique(cells)
        self.X = sparse.csr_matrix(getter(self.cells))
        self.pos = pd.Index(self.cells)
        t, d = D.row_metrics(self.X)
        self.max_abs_tot = float(np.abs(t - tot[self.cells]).max())
        self.max_abs_det = float(np.abs(d - det[self.cells]).max())
        if self.max_abs_tot > 0 or self.max_abs_det > 0:
            raise RuntimeError(f"parent metrics differ from the depth-diagnostics parquet: tot {self.max_abs_tot}, det {self.max_abs_det}")

    def loc(self, cells):
        p = self.pos.get_indexer(np.asarray(cells))
        assert (p >= 0).all()
        return p

    def dbl_v2(self, A, B, seed):
        """Features of N_DOUBLETS summed A+B doublets (uniform parents, no downsampling) via
        _lib.core.doublets.simulate_doublets; the method name is the one of the original run."""
        Dm, _ = doublets.simulate_doublets(self.X, self.loc(A), self.loc(B), D.N_DOUBLETS, seed=seed, downsample=False)
        t, d = D.row_metrics(Dm)
        return D.features(t, d)

    def dbl_pairs(self, ia, ib):
        """Features of summed doublets for given parent pairs (cell indices of the condition)."""
        return D.doublet_features(self.X, self.loc(ia), self.loc(ib))


def main():
    B = D.boundaries23()
    meta = {"versions": D.versions(), "threads": D.N_THREADS, "boundaries": []}
    for ds in ["wot_serum", "wot_2i", "pancreas", "pancreas_e14", "gastrulation", "kidney"]:
        sub = B[B.dataset == ds]
        p = str(D.emb_path(ds))
        labels = data.read_obs_column(p, D.CFG[ds]["label_key"]).astype(str)
        names = data.read_obs_names(p).astype(str)
        cm = pd.read_parquet(D.E4B / f"cell_metrics_{ds}.parquet")
        assert np.array_equal(cm.obs_name.astype(str).to_numpy(), names), ds
        assert np.array_equal(cm.label.astype(str).to_numpy(), labels), ds
        tot = cm.total_umi.to_numpy(float)
        det = cm.detected_genes.to_numpy(float)
        n = labels.size
        if ds.startswith("wot"):
            cond = ds.split("_")[1]
            store = Lsd.full_depth(cond)
            getter = store.rows
            csd = pd.read_parquet(D.SAMEDAY / "out" / f"cells_{cond}.parquet", columns=["barcode", "library"])
            assert np.array_equal(csd.barcode.astype(str).to_numpy(), names)
            lib = csd.library.astype(str).to_numpy()
        else:
            getter = lambda rows, p=p: data.read_counts_rows(p, rows, layer="counts")  # noqa: E731
            lib = None
        for _, r in sub.iterrows():
            a, b = r["a"], r["b"]
            G, C = D.load_contact(ds, a, b)
            grp = de.make_groups(n, C, labels, a, b, max_flank=5000, seed=42)
            fa, fb = np.flatnonzero(grp == "A_flank"), np.flatnonzero(grp == "B_flank")
            out = {"G": G, "fa": fa, "fb": fb, "xG": D.features(tot[G], det[G]), "xA": D.features(tot[fa], det[fa]),
                   "xB": D.features(tot[fb], det[fb])}
            m = {"tag": r["tag"], "dataset": ds, "pair": r["pair"], "localized": bool(r["localized"]),
                 "n_G": int(G.size), "n_contact": int(C.size), "n_A_flank": int(fa.size), "n_B_flank": int(fb.size)}
            D.log(f"{r['tag']}: G {G.size}, flanks {fa.size}/{fb.size}; reading counts")
            # ---------------- primary procedure (flanks: A/B cells outside the contact set, at most 5000 each, seed 42)
            rw = Rows(getter, np.concatenate([fa, fb]), tot, det)
            m["parent_check_max_abs"] = [rw.max_abs_tot, rw.max_abs_det]
            out["xD"] = rw.dbl_v2(fa, fb, D.SEED_DBL)
            rng = np.random.default_rng(D.SEED_SPLIT)
            fa_r, fa_h = split_half(fa, rng)
            fb_r, fb_h = split_half(fb, rng)
            out.update({"v_xA_ref": D.features(tot[fa_r], det[fa_r]), "v_xB_ref": D.features(tot[fb_r], det[fb_r]),
                        "v_xA_ho": D.features(tot[fa_h], det[fa_h]), "v_xB_ho": D.features(tot[fb_h], det[fb_h]),
                        "v_xD_ref": rw.dbl_v2(fa_r, fb_r, D.SEED_DBL_REF), "v_xD_ho": rw.dbl_v2(fa_h, fb_h, D.SEED_DBL_HO)})
            del rw
            # ---------------- WOT within-library variants
            if lib is not None:
                # pi = library composition of the gateway set; references are A / B cells outside the contact set from
                # those libraries, and a library is used on one side only with >= MIN_LIB_SIDE cells there
                inC = np.zeros(n, bool)
                inC[C] = True
                libs_G = pd.Series(lib[G]).value_counts()
                pi = (libs_G / libs_G.sum()).to_dict()
                inLG = np.isin(lib, list(pi))
                Aall = np.flatnonzero((labels == a) & ~inC & inLG)
                Ball = np.flatnonzero((labels == b) & ~inC & inLG)
                nA_l = pd.Series(lib[Aall]).value_counts()
                nB_l = pd.Series(lib[Ball]).value_counts()
                eligA = sorted(l for l in pi if nA_l.get(l, 0) >= D.MIN_LIB_SIDE)
                eligB = sorted(l for l in pi if nB_l.get(l, 0) >= D.MIN_LIB_SIDE)
                both = sorted(set(eligA) & set(eligB))
                A = Aall[np.isin(lib[Aall], eligA)]
                Bc = Ball[np.isin(lib[Ball], eligB)]
                rw = Rows(getter, np.concatenate([A, Bc]), tot, det)
                lib_tab = pd.DataFrame({"library": list(pi), "n_G": [int(libs_G[l]) for l in pi],
                                        "n_A": [int(nA_l.get(l, 0)) for l in pi], "n_B": [int(nB_l.get(l, 0)) for l in pi]})
                lib_tab["A_eligible"] = lib_tab.library.isin(eligA)
                lib_tab["B_eligible"] = lib_tab.library.isin(eligB)
                lib_tab.sort_values("library").to_csv(D.OUT / f"d1_wot_libraries_{ds}.csv", index=False)
                # primary within-library (all gateway cells)
                ia, ib = within_lib_pairs(A, Bc, lib, both, pi, D.N_DOUBLETS, np.random.default_rng(D.SEED_DBL))
                out.update({"wl_xA": D.features(tot[A], det[A]), "wl_wA": lib_weights(A, lib, pi),
                            "wl_xB": D.features(tot[Bc], det[Bc]), "wl_wB": lib_weights(Bc, lib, pi),
                            "wl_xD": rw.dbl_pairs(ia, ib), "wl_xG": D.features(tot[G], det[G])})
                # strict: gateway cells of libraries eligible on both sides; references from those libraries
                pis = {l: pi[l] for l in both}
                Gs = G[np.isin(lib[G], both)]
                As, Bs = A[np.isin(lib[A], both)], Bc[np.isin(lib[Bc], both)]
                ia_s, ib_s = within_lib_pairs(As, Bs, lib, both, pis, D.N_DOUBLETS, np.random.default_rng(D.SEED_DBL))
                out.update({"wls_xA": D.features(tot[As], det[As]), "wls_wA": lib_weights(As, lib, pis),
                            "wls_xB": D.features(tot[Bs], det[Bs]), "wls_wB": lib_weights(Bs, lib, pis),
                            "wls_xD": rw.dbl_pairs(ia_s, ib_s), "wls_xG": D.features(tot[Gs], det[Gs])})
                # spike-in halves (per library x side)
                rng = np.random.default_rng(D.SEED_SPLIT)
                halves = {}
                for side, cells, elig in (("A", A, eligA), ("B", Bc, eligB)):
                    rr, hh = [], []
                    for l in elig:
                        x, y = split_half(cells[lib[cells] == l], rng)
                        rr.append(x)
                        hh.append(y)
                    halves[side] = (np.sort(np.concatenate(rr)), np.sort(np.concatenate(hh)))
                (Ar, Ah), (Br, Bh) = halves["A"], halves["B"]
                ia_r, ib_r = within_lib_pairs(Ar, Br, lib, both, pi, D.N_DOUBLETS, np.random.default_rng(D.SEED_DBL_REF))
                ia_h, ib_h = within_lib_pairs(Ah, Bh, lib, both, pi, D.N_DOUBLETS, np.random.default_rng(D.SEED_DBL_HO))
                out.update({"wlv_xA_ref": D.features(tot[Ar], det[Ar]), "wlv_wA_ref": lib_weights(Ar, lib, pi),
                            "wlv_xB_ref": D.features(tot[Br], det[Br]), "wlv_wB_ref": lib_weights(Br, lib, pi),
                            "wlv_xA_ho": D.features(tot[Ah], det[Ah]), "wlv_pA_ho": lib_weights(Ah, lib, pi),
                            "wlv_xB_ho": D.features(tot[Bh], det[Bh]), "wlv_pB_ho": lib_weights(Bh, lib, pi),
                            "wlv_xD_ref": rw.dbl_pairs(ia_r, ib_r), "wlv_xD_ho": rw.dbl_pairs(ia_h, ib_h)})
                m.update({"wl_n_libraries_G": len(pi), "wl_A_eligible_libs": len(eligA), "wl_B_eligible_libs": len(eligB),
                          "wl_both_eligible_libs": len(both), "wl_n_A_ref": int(A.size), "wl_n_B_ref": int(Bc.size),
                          "wl_G_share_A_eligible": float(sum(pi[l] for l in eligA)),
                          "wl_G_share_B_eligible": float(sum(pi[l] for l in eligB)),
                          "wls_n_G": int(Gs.size), "wl_parent_check_max_abs": [rw.max_abs_tot, rw.max_abs_det]})
                del rw
            np.savez_compressed(D.CACHE / f"{r['tag']}.npz", **out)
            meta["boundaries"].append(m)
            D.log(f"  saved; median log10 UMI G/A/B/D {np.median(out['xG'][:, 0]):.2f}/{np.median(out['xA'][:, 0]):.2f}/"
                  f"{np.median(out['xB'][:, 0]):.2f}/{np.median(out['xD'][:, 0]):.2f}")
            D.save_json(D.OUT / "d1_prepare_meta.json", meta)
    D.save_json(D.OUT / "d1_prepare_meta.json", meta)
    D.log("prepare done")


if __name__ == "__main__":
    main()
