"""Turn a dyngen run (dyngen_run.R output) into a simulation dataset (Methods, "Simulations", dyngen).

* Cells: N states drawn uniformly without replacement from all post-burn census states of all simulations
  (census every 1 time unit), so the number of cells in a phase is proportional to the time spent in it.
* Counts: binomial capture of the true mRNA molecules (pre-mRNA + mRNA) with p_i = c0 * LogNormal(0, 0.3),
  c0 = 3,000 / median molecule total (median library about 3,000 UMI). Held-out replicate: an independent
  binomial capture of the same molecules.
* Labels: nearer milestone of the gold-standard progression (from if progression < 0.5, else to).
  Pair (sB, sC). Interface truth: states on the sB -> sC edge with progression in [0.25, 0.75].
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as spio
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

RUNS = P.out("simulations") / "cache" / "dyngen_runs"


def run_dir(speed: float, seed: int) -> Path:
    return RUNS / f"s{speed}_seed{seed}"


def ready(speed: float, seed: int) -> bool:
    return (run_dir(speed, seed) / "info.txt").exists()


def load(speed: float, seed: int, N: int):
    """Sample N census states of one dyngen run and capture them twice (Binomial, median ~3,000 UMI per cell,
    log-normal capture sd 0.3). Labels: the nearer milestone; interface cells: sB -> sC progression in
    [0.25, 0.75]. Returns (counts, held-out counts, labels, cells, genes, info); cells without counts in either
    capture are dropped."""
    d = run_dir(speed, seed)
    M = sparse.csr_matrix(spio.mmread(str(d / "molecules.mtx")))
    st = pd.read_csv(d / "states.csv")
    fi = pd.read_csv(d / "features.csv")
    rng = np.random.default_rng(seed + 50_000_000 + N)
    pick = np.sort(rng.choice(M.shape[0], size=N, replace=False))
    Mi = M[pick].toarray().astype(np.int64)
    s = st.iloc[pick].reset_index(drop=True)
    tot_all = np.asarray(M.sum(1)).ravel()
    c0 = 3000.0 / np.median(tot_all)
    p = np.minimum(1.0, c0 * np.exp(rng.normal(0, 0.3, N)))
    X = rng.binomial(Mi, p[:, None])
    Xh = rng.binomial(Mi, p[:, None])
    lab = np.where(s["time"].to_numpy() < 0.5, s["from"].to_numpy(), s["to"].to_numpy()).astype(str)
    edge = (s["from"] == "sB") & (s["to"] == "sC")
    interface = (edge & (s["time"] >= 0.25) & (s["time"] <= 0.75)).to_numpy()
    mod = fi["module_id"].fillna("").astype(str).to_numpy()
    typ = np.where(fi["is_hk"].to_numpy(), "hk", np.where(fi["is_tf"].to_numpy(), np.char.add("tf_", np.array([m[:1] if m else "x" for m in mod])), "target"))
    typ = np.where(mod == "B3", "tf_B3_transient", typ)
    genes = pd.DataFrame({"gene": [f"g{j:04d}" for j in range(M.shape[1])], "feature_id": fi["feature_id"], "type": typ, "module": mod})
    cells = pd.DataFrame({"label": lab, "from": s["from"], "to": s["to"], "progression": s["time"], "sim_time": s["sim_time"],
                          "simulation_i": s["simulation_i"], "is_interface": interface, "is_doublet": False,
                          "role": np.where(interface, "transition", lab), "capture": p})
    ok = (X.sum(1) > 0) & (Xh.sum(1) > 0)
    info = dict(n_states=int(M.shape[0]), frac_states_on_BC_edge=float(((st["from"] == "sB") & (st["to"] == "sC")).mean()),
                frac_states_BC_mid=float((((st["from"] == "sB") & (st["to"] == "sC")) & (st["time"] >= 0.25) & (st["time"] <= 0.75)).mean()),
                n_interface_sampled=int(interface[ok].sum()), c0=float(c0),
                n_sB=int((lab[ok] == "sB").sum()), n_sC=int((lab[ok] == "sC").sum()))
    return (sparse.csr_matrix(X[ok].astype(np.int32)), sparse.csr_matrix(Xh[ok].astype(np.int32)), lab[ok],
            cells[ok].reset_index(drop=True), genes, info)
