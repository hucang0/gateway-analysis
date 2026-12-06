"""Persistent-R bridge for the glmGamPoi gene test of ``_lib.core.de`` (simulation helper).

``RServer.run_jobs`` has the same inputs and outputs as ``_lib.core.de.run_glmgampoi_jobs``
(modes "de" and "fit"): one count matrix, many cell subsets. The model block in ``de_server.R`` is the
same code as ``_lib/core/de_glmgampoi.R``; only the transport differs (binary int32 counts instead of
MatrixMarket, one long-lived R process instead of one Rscript per call). The tables were checked
against ``de.run_glmgampoi_jobs`` on the same inputs during development.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

RSCRIPT = os.environ.get("GW_RSCRIPT", P.RSCRIPT)
SERVER = Path(__file__).with_name("de_server.R")


class RServer:
    """One long-lived ``Rscript de_server.R`` process (single-threaded BLAS) that fits glmGamPoi jobs on request."""

    def __init__(self, log_path=None, tmp_root=None):
        env = dict(os.environ)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[v] = "1"
        self.log = open(log_path, "a") if log_path else subprocess.DEVNULL
        self.tmp_root = tmp_root
        self.p = subprocess.Popen([RSCRIPT, str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, text=True, env=env, bufsize=1)
        line = self.p.stdout.readline()
        if not line.startswith("READY"):
            raise RuntimeError(f"R server failed to start: {line!r}")

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()

    def run_jobs(self, counts, gene_names, covars: pd.DataFrame, jobs: list, cfg, mode: str = "de") -> list:
        """Same inputs and outputs as ``de.run_glmgampoi_jobs`` (modes "de" and "fit"); raises if R reports an error."""
        td = Path(tempfile.mkdtemp(prefix="simde_", dir=self.tmp_root))
        try:
            X = sparse.csr_matrix(counts)
            union = np.unique(np.concatenate([np.asarray(j["cells"], dtype=np.int64) for j in jobs]))
            pos = -np.ones(X.shape[0], dtype=np.int64)
            pos[union] = np.arange(union.size)
            Xu = X[union].toarray()
            if not np.all(np.mod(Xu, 1) == 0):
                raise ValueError("counts must be integers")
            np.ascontiguousarray(Xu.astype(np.int32)).tofile(td / "counts.bin")  # cells x genes row-major = genes x cells column-major
            (td / "dims.txt").write_text(f"{Xu.shape[1]} {Xu.shape[0]}\n")
            (td / "genes.txt").write_text("\n".join(map(str, gene_names)) + "\n")
            cv = covars.iloc[union].reset_index(drop=True)
            keep_cols = ["log_L"] + [c for c in cfg.covariates if c in cv.columns]
            cv[keep_cols].to_csv(td / "covars.csv", index=False)
            rows = []
            for jid, j in enumerate(jobs):
                cells = np.asarray(j["cells"], dtype=np.int64)
                grp = np.asarray(j.get("group", np.repeat("gateway", cells.size))).astype(str)
                df = pd.DataFrame({"job": jid, "cell": pos[cells] + 1, "group": grp})
                if any("offset" in jj for jj in jobs):
                    df["offset"] = np.asarray(j["offset"], dtype=np.float64) if "offset" in j else cv["log_L"].to_numpy()[pos[cells]]
                rows.append(df)
            pd.concat(rows).to_csv(td / "jobs.csv", index=False)
            params = {"min_detect_frac": cfg.min_detect_frac, "min_cells": cfg.min_cells, "covariates": ";".join(cfg.covariates)}
            pd.DataFrame({"key": list(params), "value": [str(v) for v in params.values()]}).to_csv(td / "params.csv", index=False)
            out = td / "out"
            self.p.stdin.write(f"{td} {out} {mode}\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
            if not line.startswith("DONE") or not line.rstrip().endswith("OK"):
                raise RuntimeError(f"R server error: {line!r}")
            results = []
            for jid in range(len(jobs)):
                meta = (out / f"meta_{jid}.txt").read_text().splitlines()
                attrs = {"covariates_used": meta[0], "fit_seconds": float(meta[1]), "n_cells": int(meta[2]), "n_genes_tested": int(meta[3])}
                df = pd.read_csv(out / (f"job_{jid}.csv" if mode == "de" else f"fit_{jid}.csv"))
                df.attrs.update(attrs)
                results.append(df)
            return results
        finally:
            shutil.rmtree(td, ignore_errors=True)
