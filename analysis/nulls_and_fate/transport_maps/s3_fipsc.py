"""Backward F_iPSC (per-cell iPSC fate value: mass pulled back from the iPSC cells of the last day through the
transport maps; the vector over all cells sums to 1) with the original analysis code
(step 3 of the original figure script fig_wot_1.py; identical to
build_local_validation_tables.compute_backward_p_ipsc of the archive), on stored and new maps.

Modes
  repro : reproduction checks on the STORED maps, result keys A3_2i and A3_serum (per-cell values against
          the archived lookup tables) and A3c_fig_wot_1 (fig_wot_1.py's own metadata against the numbers
          in its run log); exit code 3 if a check fails
  new   : F_iPSC on the NEW 2i maps (tmaps/), same metadata, terminal set and normalisation
(The labels A3/A4 of this folder are check labels; they are unrelated to the analyses A1-A3 of wot_sameday.)

Cell metadata: the original analysis embeddings (analysis/exp/wot/results/wot_<c>/trained), fate =
wot_major_simple with empty entries whose wot_fine == 'MET' set to 'MET'. Terminal: day ==
last t2 and fate == 'IPS'. Uniform mass on terminal cells; each step row-normalises the map
(rows with sum <= 1e-12 left at 0), pulls back p_t1 = P @ p_t2, writes into the global array and
renormalises the global array to sum 1.

Outputs: results/fipsc_<cond>_stored.parquet (repro), results/fipsc_<cond>.parquet and .csv.gz (new; per cell,
columns F_hist (archived), F_hist_reimpl (stored maps, this code), F_new (2i only)), 2i_pipsc_lookup_new.csv.gz
(archived lookup format, read by s4_claims.py), results/fipsc_repro.json, results/fipsc_new.json.
Run: python s3_fipsc.py repro|new (from this folder; "new" needs the output of "repro").
"""
from __future__ import annotations

import sys
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import (EMB, FIGWOT1_EMB, GW_DIR, HIST_LOOKUP, RES, STORED_DIR, STORED_PREFIX, TMAP_DIR_NEW,
                    TMAP_PREFIX_NEW, log, parse_tmap_windows, read_index, write_json)


def load_meta(path):
    """cell ids, day, fate (MET-filled wot_major_simple), fine, as in fig_wot_1.py STEP 1."""
    with h5py.File(path, "r") as h:
        obs = ad.io.read_elem(h["obs"])
    cell_ids = np.array(obs.index).astype(str)
    day = np.array(obs["day"]).astype(float)
    fate = np.array(obs["wot_major_simple"]).astype(str)
    fine = np.array(obs["wot_fine"]).astype(str)
    met_mask = fine == "MET"
    fate[met_mask & (fate == "")] = "MET"
    return cell_ids, day, fate, fine


def backward_pull(cell_ids, day, fate, windows, verbose=True):
    """Verbatim logic of fig_wot_1.py step 3 (vectorised id lookup only).

    cell_ids, day, fate: per-cell arrays of the embedding; windows: parse_tmap_windows() output. Walks the
    windows from the last to the first; each source cell gets the row-normalised map times the values of the
    target cells, and the whole array is rescaled to sum 1 after every step. Returns (F per cell, summary dict).
    """
    n_cells = len(cell_ids)
    idx = pd.Index(cell_ids)
    max_t = max(d["t2"] for d in windows)
    terminal_mask = (day == max_t) & (fate == "IPS")
    n_terminal = int(terminal_mask.sum())
    p_ipsc = np.zeros(n_cells, dtype=np.float64)
    p_ipsc[terminal_mask] = 1.0 / max(n_terminal, 1)
    t0 = time.time()
    for di, d in enumerate(reversed(windows)):
        tmap_ad = ad.read_h5ad(str(d["path"]))
        T = tmap_ad.X
        T = np.array(T.todense()) if sp.issparse(T) else np.array(T)
        src_ids = np.asarray(tmap_ad.obs.index).astype(str)
        tgt_ids = np.asarray(tmap_ad.var.index).astype(str)
        del tmap_ad
        row_sums = T.sum(axis=1)
        valid_rows = row_sums > 1e-12
        P = np.zeros_like(T)
        P[valid_rows] = T[valid_rows] / row_sums[valid_rows, None]
        tpos = idx.get_indexer(tgt_ids)
        p_t2_local = np.zeros(len(tgt_ids), dtype=np.float64)
        ok = tpos >= 0
        p_t2_local[ok] = p_ipsc[tpos[ok]]
        p_t1_local = P @ p_t2_local
        spos = idx.get_indexer(src_ids)
        ok = spos >= 0
        p_ipsc[spos[ok]] = p_t1_local[ok]
        total = p_ipsc.sum()
        if total > 0:
            p_ipsc /= total
        del T, P
        if verbose and (di + 1) % 10 == 0:
            log(f"  backward step {di + 1}/{len(windows)} ({d['t1']}<-{d['t2']}), {time.time() - t0:.0f}s")
    info = {"n_terminal": n_terminal, "max_t": max_t, "n_windows": len(windows), "max": float(p_ipsc.max()),
            "min": float(p_ipsc.min()), "n_nonzero": int((p_ipsc > 0).sum()), "sum": float(p_ipsc.sum()),
            "seconds": time.time() - t0}
    return p_ipsc, info


def compare_to(F, F_ref):
    """Largest absolute difference and zero-pattern mismatches between two per-cell F_iPSC vectors."""
    d = np.abs(F - F_ref)
    return {"max_abs_diff": float(d.max()), "max_abs_diff_rel_to_max": float(d.max() / max(F_ref.max(), 1e-300)),
            "n_zero_pattern_mismatch": int(((F > 0) != (F_ref > 0)).sum()),
            "n_exact_equal": int((F == F_ref).sum()), "n": int(len(F))}


def hist_lookup(cond, cell_ids):
    lk = pd.read_csv(HIST_LOOKUP[cond])
    lk["barcode"] = lk["barcode"].astype(str)
    return lk.set_index("barcode").reindex(cell_ids)["p_ipsc"].to_numpy(float)


def percell_frame(cond, cell_ids, day, fate, fine):
    gw = np.load(GW_DIR[cond] / "is_gateway.npy").astype(bool)
    return pd.DataFrame({"barcode": cell_ids, "day": day, "major": fate, "fine": fine, "is_gateway": gw})


def repro():
    """Reproduce the archived F_iPSC on the stored maps (2i, serum) and fig_wot_1.py's run log; True if all pass."""
    out = {}
    tol = 1e-9
    for cond in ("2i", "serum"):
        log(f"[repro {cond}] stored maps")
        cell_ids, day, fate, fine = load_meta(EMB[cond])
        wins = parse_tmap_windows(STORED_DIR[cond], STORED_PREFIX[cond])
        F, info = backward_pull(cell_ids, day, fate, wins)
        Fh = hist_lookup(cond, cell_ids)
        c = compare_to(F, Fh)
        c["pass"] = bool(c["max_abs_diff_rel_to_max"] <= tol and c["n_zero_pattern_mismatch"] == 0)
        out[f"A3_{cond}"] = {"pull": info, "vs_historical_lookup": c, "stored_dir": str(STORED_DIR[cond])}
        log(out[f"A3_{cond}"])
        df = percell_frame(cond, cell_ids, day, fate, fine)
        df["F_hist"] = Fh
        df["F_reimpl_stored"] = F
        df.to_parquet(RES / f"fipsc_{cond}_stored.parquet", index=False)
        write_json(RES / "fipsc_repro.json", out)

    # A3c: fig_wot_1.py's own metadata (2i BMI-scVI training embedding of the WOT project) vs its run log
    log("[repro A3c] fig_wot_1 metadata")
    cell_ids, day, fate, fine = load_meta(FIGWOT1_EMB)
    wins = parse_tmap_windows(STORED_DIR["2i"], STORED_PREFIX["2i"])
    F, info = backward_pull(cell_ids, day, fate, wins)
    # numbers printed in the run log of fig_wot_1.py (max F to two significant digits)
    runlog = {"n_terminal": 2962, "max_2sig": 1.26e-05, "n_nonzero": 167956, "n_cells": 168631}
    a3c = {"pull": info, "runlog": runlog,
           "pass": bool(info["n_terminal"] == runlog["n_terminal"] and f"{info['max']:.2e}" == "1.26e-05"
                        and info["n_nonzero"] == runlog["n_nonzero"] and len(cell_ids) == runlog["n_cells"])}
    emb_ids, *_ = load_meta(EMB["2i"])
    a3c["same_cells_as_local_embedding"] = bool(np.array_equal(cell_ids, emb_ids))
    if a3c["same_cells_as_local_embedding"]:
        a3c["vs_historical_lookup"] = compare_to(F, hist_lookup("2i", cell_ids))
    out["A3c_fig_wot_1"] = a3c
    log(a3c)
    write_json(RES / "fipsc_repro.json", out)
    ok = out["A3_2i"]["vs_historical_lookup"]["pass"] and out["A3_serum"]["vs_historical_lookup"]["pass"] and a3c["pass"]
    log("A3 pass" if ok else "A3 FAILED")
    return ok


def new():
    """F_iPSC on the new 2i maps; writes the per-cell tables of both conditions (serum: stored maps only)."""
    cond = "2i"
    cell_ids, day, fate, fine = load_meta(EMB[cond])
    wins = parse_tmap_windows(TMAP_DIR_NEW, TMAP_PREFIX_NEW)
    if len(wins) != 38:
        raise RuntimeError(f"expected 38 new windows, found {len(wins)}")
    F, info = backward_pull(cell_ids, day, fate, wins)
    st = pd.read_parquet(RES / f"fipsc_{cond}_stored.parquet")
    if not np.array_equal(st["barcode"].to_numpy(str), cell_ids):
        raise RuntimeError("cell order mismatch")
    df = st.rename(columns={"F_reimpl_stored": "F_hist_reimpl"})
    df["F_new"] = F
    df.to_parquet(RES / "fipsc_2i.parquet", index=False)
    df.to_csv(RES / "fipsc_2i.csv.gz", index=False)
    # serum per-cell table (control; stored maps only)
    se = pd.read_parquet(RES / "fipsc_serum_stored.parquet").rename(columns={"F_reimpl_stored": "F_hist_reimpl"})
    se.to_parquet(RES / "fipsc_serum.parquet", index=False)
    se.to_csv(RES / "fipsc_serum.csv.gz", index=False)
    # lookups in the archived format, for the original scripts
    pd.DataFrame({"barcode": cell_ids, "p_ipsc": F}).to_csv(RES / "2i_pipsc_lookup_new.csv.gz", index=False)
    rep = {"new_pull": info, "tmap_dir": str(TMAP_DIR_NEW)}
    write_json(RES / "fipsc_new.json", rep)
    log(rep)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "repro":
        sys.exit(0 if repro() else 3)
    elif mode == "new":
        new()
