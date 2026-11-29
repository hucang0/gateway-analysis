"""Stage 'train': scVI + BMI-scVI (tier 1) and MSE/Pearson graph arms (tiers 2, 3) on the fold HVGs of each draw.

The model calls, order, export and failure rule are those of `train_worker.run_one` of the all-cell HVG analysis and of
its graph arms (legacy functions of dense_train.py and train_worker.py's `eval_export`, `last_loss`, `GpuPeak`, imported
unchanged); only the training genes differ.
Jobs: 'RID:t1' (scVI, MI matrix, BMI-scVI) and 'RID:ARM' (ARM in mse_dm, pearson_dm, mse_k32, pearson_k32).
Usage: python train.py --threads 1 --queue [--tier3]      or      python train.py JOB [JOB ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib as C  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "_lib" / "paths.py").is_file())))
from _lib import paths as P  # noqa: E402

TW = None
legacy = None


def init(threads: int = 1):
    """Import train_worker.py (legacy trainer, eval export, progress-bar silencer) as a module."""
    global TW, legacy
    if TW is None:
        C.set_threads(threads)
        TW = C.load_module("train_worker_mod", C.CODE / "train_worker.py", ["--threads", str(threads)])
        legacy = TW.legacy
    return TW


def load_graph(path):
    import numpy as np
    import scipy.sparse as sp
    g = np.load(path)
    M = sp.csr_matrix((g["data"], g["indices"], g["indptr"]), shape=tuple(g["shape"]))
    return M.toarray().astype(np.float32)


def run_tier1(rid, genes, full, counts_all, all_genes, split, cfg, mon, lat_dir, mod_dir, log_dir):
    """train_worker.run_one of the all-cell HVG analysis with the training genes given explicitly."""
    import json
    import time

    import cupy as cp
    import numpy as np
    import torch
    tag, d, s = C.CA.parse_rid(rid)
    out = lat_dir / f"{rid}.npz"
    if out.exists():
        print("skip", rid, flush=True)
        return
    rows = C.CA.thinned_rows(tag, d, split)
    a = C.training_adata_genes(full, counts_all, all_genes, rows, genes)
    rec = {"rid": rid, "tag": tag, "draw": d, "seed": s, "n_cells": int(a.n_obs), "n_genes": int(a.n_vars),
           "n_cd8": int((a.obs[C.CA.LABEL_KEY].astype(str) == C.CA.RARE).sum())}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    m_s = legacy.train_scvi(a, cfg, s)
    rec["scvi_train_s"] = round(time.time() - t0, 1)
    rec["scvi_last_elbo_train"] = TW.last_loss(m_s)
    torch.save({k: v.detach().cpu() for k, v in m_s.module.state_dict().items()}, mod_dir / f"{rid}_scvi.pt")
    z_s, same_s, dmax_s = TW.eval_export(m_s)
    rec.update({"scvi_eval_repeat_identical": same_s, "scvi_eval_repeat_max_abs": dmax_s})
    del m_s
    torch.cuda.empty_cache()
    t1 = time.time()
    mi, mi_rep = legacy.compute_global_mi(a, cfg)
    cp.get_default_memory_pool().free_all_blocks()
    rec["mi_s"] = round(time.time() - t1, 1)
    rec.update({f"mi_{k}": v for k, v in mi_rep.items()})
    t2 = time.time()
    m_b = legacy.train_bmi_scvi(a, mi, cfg, s)
    rec["bmi_train_s"] = round(time.time() - t2, 1)
    rec["bmi_last_elbo_train"] = TW.last_loss(m_b)
    torch.save({k: v.detach().cpu() for k, v in m_b.module.state_dict().items()}, mod_dir / f"{rid}_bmi.pt")
    z_b, same_b, dmax_b = TW.eval_export(m_b)
    rec.update({"bmi_eval_repeat_identical": same_b, "bmi_eval_repeat_max_abs": dmax_b})
    del m_b, mi
    torch.cuda.empty_cache()
    rec["finite"] = bool(np.isfinite(z_s).all() and np.isfinite(z_b).all())
    rec["torch_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    rec["proc_gpu_peak_mib_so_far"] = mon.peak
    rec["total_s"] = round(time.time() - t0, 1)
    if not rec["finite"]:
        raise FloatingPointError(f"non-finite latent in {rid}")
    np.savez_compressed(out, scvi=z_s, bmi=z_b, obs_names=np.asarray(a.obs_names),
                        labels=a.obs[C.CA.LABEL_KEY].astype(str).to_numpy())
    (log_dir / f"train_{rid}_t1.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    print("DONE", json.dumps(rec, default=float), flush=True)


def run_graph_arm(rid, arm, genes, graph_file, full, counts_all, all_genes, split, cfg, mon, lat_dir, mod_dir, log_dir):
    """train_worker.run_one of the all-cell HVG graph arms with the training genes given explicitly."""
    import json
    import time

    import numpy as np
    import torch
    tag, d, s = C.CA.parse_rid(rid)
    out = lat_dir / f"{rid}_{arm}.npz"
    if out.exists():
        print("skip", rid, arm, flush=True)
        return
    rows = C.CA.thinned_rows(tag, d, split)
    a = C.training_adata_genes(full, counts_all, all_genes, rows, genes)
    rec = {"rid": rid, "arm": arm, "tag": tag, "draw": d, "seed": s, "n_cells": int(a.n_obs), "n_genes": int(a.n_vars),
           "n_cd8": int((a.obs[C.CA.LABEL_KEY].astype(str) == C.CA.RARE).sum())}
    t0 = time.time()
    S = load_graph(graph_file)
    rec["graph_nnz"] = int((S > 0).sum())
    assert S.shape == (a.n_obs, a.n_obs)
    rec["graph_s"] = round(time.time() - t0, 1)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    m = legacy.train_bmi_scvi(a, S, cfg, s)
    rec["train_s"] = round(time.time() - t1, 1)
    rec["last_elbo_train"] = TW.last_loss(m)
    try:
        rec["epochs_trained"] = int(len(m.history["elbo_train"]))
    except Exception:
        rec["epochs_trained"] = None
    rec["torch_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    torch.save({k: v.detach().cpu() for k, v in m.module.state_dict().items()}, mod_dir / f"{rid}_{arm}.pt")
    z, same, dmax = TW.eval_export(m)
    rec.update({"eval_repeat_identical": same, "eval_repeat_max_abs": dmax})
    del m, S
    torch.cuda.empty_cache()
    rec["finite"] = bool(np.isfinite(z).all())
    rec["proc_gpu_peak_mib_so_far"] = mon.peak
    rec["total_s"] = round(time.time() - t0, 1)
    if not rec["finite"]:
        raise FloatingPointError(f"non-finite latent in {rid} {arm}")
    np.savez_compressed(out, Z=z, obs_names=np.asarray(a.obs_names), labels=a.obs[C.CA.LABEL_KEY].astype(str).to_numpy())
    (log_dir / f"train_{rid}_{arm}.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    print("DONE", json.dumps(rec, default=float), flush=True)


def job_list(tier3=False):
    rids = C.replicate_ids()
    jobs = [f"{r}:t1" for r in rids]
    jobs += [f"{r}:{a}" for r in rids for a in ("mse_dm", "pearson_dm")]
    if tier3:
        jobs += [f"{r}:{a}" for r in rids for a in ("mse_k32", "pearson_k32")]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--queue", action="store_true")
    ap.add_argument("--tier3", action="store_true")
    ap.add_argument("jobs", nargs="*")
    a = ap.parse_args()
    init(a.threads)
    import os
    import time

    import torch
    import yaml
    torch.set_num_threads(a.threads)
    cfg = yaml.safe_load((P.CONFIG / C.CFG["inputs"]["pbmc_config"]).read_text())
    split = C.CA.load_split()
    full = C.CA.load_full()
    counts_all, all_genes, _ = C.recover_counts(full)
    for p in (C.LAT, C.MOD, C.LOG):
        p.mkdir(exist_ok=True)
    mon = TW.GpuPeak()
    mon.start()
    jobs = job_list(a.tier3) if a.queue else a.jobs
    claims = C.LOG / "claims"
    claims.mkdir(exist_ok=True)
    for job in jobs:
        rid, arm = job.split(":")
        tag, d, s = C.CA.parse_rid(rid)
        if a.queue:
            try:
                os.close(os.open(claims / job.replace(":", "__"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        genes = C.fold_hvgs(tag, d)
        if arm != "t1":
            gf = C.graph_path(tag, d, arm)
            while not gf.exists():          # graphs are built by graphs.py; wait for them
                time.sleep(30)
        for attempt in (1, 2):
            try:
                if arm == "t1":
                    run_tier1(rid, genes, full, counts_all, all_genes, split, cfg, mon, C.LAT, C.MOD, C.LOG)
                else:
                    run_graph_arm(rid, arm, genes, C.graph_path(tag, d, arm), full, counts_all, all_genes, split, cfg,
                                  mon, C.LAT, C.MOD, C.LOG)
                break
            except Exception as e:  # failure rule: rerun once with the same seed
                print(f"FAIL {job} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
                with open(C.LOG / "train_failures.txt", "a") as f:
                    f.write(f"{job}\tattempt{attempt}\t{type(e).__name__}: {e}\n")
    mon.stop()
    print("worker peak GPU MiB", mon.peak, flush=True)


if __name__ == "__main__":
    main()
