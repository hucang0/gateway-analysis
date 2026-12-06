"""GPU (torch, float64) port of ``_lib.core.de.score_test`` for the boundary-level null.

Same model and formulas as ``de.score_test`` (NB score test with overdispersion fixed from the observed
boundary's glmGamPoi fit, offset log L, no covariates in the simulations; Neyman-orthogonalised score; closed-form
efficient information; 3 Newton steps from the Poisson start with the same global stopping rule; lfc from
per-group MLEs capped at +-10; group-blind gene filter detected >= max(3, ceil(1% n)); one-sided p, IUT,
BH within boundary, calls bell/valley with |lfc| >= 0.5 log2, T = bell + valley). T and p were checked
against the CPU implementation (``de.score_test``) during development.
"""
from __future__ import annotations

import math

import numpy as np
import torch

GROUPS = ("gateway", "A_flank", "B_flank")


class ScoreGPU:
    """Holds the held-out counts of the cells that any set may use (dense float64 on the GPU)."""

    def __init__(self, counts_csr, offset: np.ndarray, phi: np.ndarray, gene_cols: np.ndarray, device="cuda",
                 lfc_thr=0.5, fdr=0.05, min_cells=3, min_detect_frac=0.01, newton_iter=3):
        self.dev = torch.device(device)
        X = counts_csr[:, gene_cols]
        self.Y = torch.as_tensor(X.toarray(), dtype=torch.float64, device=self.dev)
        self.E = torch.as_tensor(np.exp(np.asarray(offset, dtype=np.float64)), device=self.dev)[:, None]
        self.phi = torch.as_tensor(np.asarray(phi, dtype=np.float64), device=self.dev)
        self.thr, self.fdr = lfc_thr, fdr
        self.min_cells, self.min_frac, self.newton_iter = min_cells, min_detect_frac, newton_iter

    # -------------------------------------------------------------- pieces mirroring de.score_test
    def _group_mle(self, parts, ph):
        sy = sum(Y.sum(0) for Y, _ in parts)
        se = sum(E.sum() for _, E in parts)  # E is (n, 1): identical for every gene
        m = torch.where(sy > 0, sy / torch.clamp(se, min=1e-300), torch.zeros_like(sy))
        pos = torch.nonzero(sy > 0).flatten()
        if pos.numel() == 0 or self.newton_iter == 0:
            return m
        sub = [(Y[:, pos], E) for Y, E in parts]
        p = ph[pos]
        eta = torch.log(m[pos])
        for _ in range(self.newton_iter):
            mm = torch.exp(eta)[None, :]
            f = 0.0
            fp = 0.0
            for Y, E in sub:
                mu = E * mm
                den = 1.0 + p[None, :] * mu
                f = f + ((Y - mu) / den).sum(0)
                fp = fp - (mu * (1.0 + p[None, :] * Y) / den ** 2).sum(0)
            step = torch.clamp(f / torch.where(fp < 0, fp, torch.full_like(fp, -1e-12)), -5, 5)
            eta = eta - step
            if float(torch.max(torch.abs(step))) < 1e-8:
                break
        m = m.clone()
        m[pos] = torch.exp(eta)
        return m

    def table(self, idx: dict):
        """idx: {'gateway': LongTensor, 'A_flank': ..., 'B_flank': ...} row indices into self.Y.
        Returns dict of tensors over kept genes: keep (bool over all genes), lfc_A, p_A, lfc_B, p_B."""
        parts_rows = [idx[k] for k in GROUPS]
        n = sum(int(r.numel()) for r in parts_rows)
        Ys = {k: self.Y.index_select(0, idx[k]) for k in GROUPS}
        Es = {k: self.E.index_select(0, idx[k]) for k in GROUPS}
        det = sum((Ys[k] > 0).sum(0) for k in GROUPS)
        keep = det >= max(self.min_cells, int(math.ceil(self.min_frac * n)))
        kk = torch.nonzero(keep).flatten()
        Ys = {k: v[:, kk] for k, v in Ys.items()}
        ph = self.phi[kk]
        part = {k: (Ys[k], Es[k]) for k in GROUPS}
        m_full = {k: self._group_mle([part[k]], ph) for k in GROUPS}
        out = {"keep": keep}
        for side, key in (("A_flank", "A"), ("B_flank", "B")):
            merged = [part["gateway"], part[side]]
            m0 = self._group_mle(merged, ph)
            stats = []
            for Yk, Ek in merged:
                mu = Ek * m0[None, :]
                den = 1.0 + ph[None, :] * mu
                stats.append((((Yk - mu) / den).sum(0), (mu / den).sum(0)))
            (rg, Wg), (rk, Wk) = stats
            tot = Wk + Wg
            pos = tot > 0
            U = rk - torch.where(pos, Wk / torch.clamp(tot, min=1e-300), torch.zeros_like(tot)) * (rk + rg)
            I = torch.where(pos, Wk * Wg / torch.clamp(tot, min=1e-300), torch.zeros_like(tot))
            z = torch.where(I > 0, U / torch.sqrt(torch.clamp(I, min=1e-300)), torch.zeros_like(I))
            p = torch.where(I > 0, 2 * torch.special.ndtr(-torch.abs(z)), torch.ones_like(I))
            mg, ms = m_full["gateway"], m_full[side]
            lfc = torch.log2(ms / mg)
            lfc = torch.where((mg == 0) & (ms == 0), torch.zeros_like(lfc), lfc)
            lfc = torch.nan_to_num(lfc, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10, 10)
            out[f"lfc_{key}"], out[f"p_{key}"], out[f"z_{key}"] = lfc, p, z
        return out

    @staticmethod
    def _bh(p):
        m = p.numel()
        if m == 0:
            return p
        order = torch.argsort(p)
        ranked = p[order] * m / torch.arange(1, m + 1, device=p.device, dtype=p.dtype)
        ranked = torch.flip(torch.cummin(torch.flip(ranked, [0]), 0).values, [0])
        q = torch.empty_like(p)
        q[order] = torch.clamp(ranked, max=1.0)
        return q

    def calls(self, t):
        def one_sided(p, lfc, neg):
            good = lfc < 0 if neg else lfc > 0
            o = torch.where(good, p / 2, 1 - p / 2)
            return torch.clamp(o, 0, 1)

        pb = torch.maximum(one_sided(t["p_A"], t["lfc_A"], True), one_sided(t["p_B"], t["lfc_B"], True))
        pv = torch.maximum(one_sided(t["p_A"], t["lfc_A"], False), one_sided(t["p_B"], t["lfc_B"], False))
        qb, qv = self._bh(pb), self._bh(pv)
        bell = (qb < self.fdr) & (t["lfc_A"] <= -self.thr) & (t["lfc_B"] <= -self.thr)
        valley = (qv < self.fdr) & (t["lfc_A"] >= self.thr) & (t["lfc_B"] >= self.thr)
        return bell, valley

    def T(self, idx: dict) -> int:
        t = self.table(idx)
        bell, valley = self.calls(t)
        return int(bell.sum() + valley.sum())

    def T_and_calls(self, idx: dict):
        t = self.table(idx)
        bell, valley = self.calls(t)
        kk = torch.nonzero(t["keep"]).flatten().cpu().numpy()
        return int(bell.sum() + valley.sum()), kk, bell.cpu().numpy(), valley.cpu().numpy()

    # ------------------------------------------------------------------ batched nulls
    def _mle_batch(self, Yp, Ep, W, ph, keep):
        """Group MLE for B sets at once. Yp (n, G) rows of the population, Ep (n, 1), W (B, n) 0/1 weights
        of the group (or merged groups), ph (G,). Mirrors ``de._group_mle`` per set, including its stopping
        rule (a set stops after the Newton step whose max |step| < 1e-8)."""
        sy = W @ Yp  # (B, G)
        se = (W[:, :, None] * Ep).sum(1)  # (B, 1); Ep is (B, n, 1)
        m = torch.where(sy > 0, sy / torch.clamp(se, min=1e-300), torch.zeros_like(sy))
        pos = sy > 0
        if self.newton_iter == 0:
            return m
        eta = torch.where(pos, torch.log(torch.where(pos, m, torch.ones_like(m))), torch.zeros_like(m))
        active = (pos & (keep > 0)).any(1)  # de._group_mle runs Newton only if a tested gene has a positive sum
        Wc = W[:, :, None]
        for _ in range(self.newton_iter):
            if not bool(active.any()):
                break
            mm = torch.where(pos, torch.exp(eta), torch.zeros_like(eta))[:, None, :]  # (B,1,G)
            mu = Ep * mm  # (B, n, G)
            den = 1.0 + ph[None, None, :] * mu
            f = (Wc * ((Yp[None] - mu) / den)).sum(1)
            fp = -(Wc * (mu * (1.0 + ph[None, None, :] * Yp[None]) / den ** 2)).sum(1)
            del mu, den
            step = torch.clamp(f / torch.where(fp < 0, fp, torch.full_like(fp, -1e-12)), -5, 5)
            step = torch.where(pos & active[:, None], step, torch.zeros_like(step))
            eta = eta - step
            done = torch.amax(torch.abs(step) * keep, 1) < 1e-8  # de._group_mle stops on the tested genes only
            active = active & ~done
        return torch.where(pos, torch.exp(eta), torch.zeros_like(eta))

    def T_batch(self, rows: np.ndarray, codes: np.ndarray, max_elems: float = 4e7, log_offsets: np.ndarray | None = None) -> np.ndarray:
        """T for many sets drawn from the same population ``rows`` (indices into self.Y).
        codes: (B, len(rows)) int with 0 = gateway, 1 = A_flank, 2 = B_flank, -1 = not in the set.
        log_offsets: optional (B, len(rows)) per-set natural-log offsets (per-job offset methods);
        default: the per-cell offset given at construction."""
        r = torch.as_tensor(np.asarray(rows), dtype=torch.long, device=self.dev)
        Yp = self.Y.index_select(0, r)
        Ep0 = self.E.index_select(0, r)
        Eall = None if log_offsets is None else torch.exp(torch.as_tensor(np.asarray(log_offsets, dtype=np.float64), device=self.dev))
        nz = (Yp > 0).to(torch.float64)
        n, G = Yp.shape
        bs = max(1, int(max_elems // (n * G)))
        out = []
        C_all = torch.as_tensor(np.asarray(codes), dtype=torch.int8, device=self.dev)
        for s in range(0, C_all.shape[0], bs):
            C = C_all[s:s + bs]
            Ep = Ep0[None].expand(C.shape[0], -1, -1) if Eall is None else Eall[s:s + bs][:, :, None]
            Wg, Wa, Wb = [(C == k).to(torch.float64) for k in (0, 1, 2)]
            inset = Wg + Wa + Wb
            nset = inset.sum(1)
            det = inset @ nz  # (B, G)
            thr = torch.clamp(torch.ceil(self.min_frac * nset), min=self.min_cells)
            keep = det >= thr[:, None]
            ph = self.phi
            kf = keep.to(torch.float64)
            mg = self._mle_batch(Yp, Ep, Wg, ph, kf)
            res = {}
            for key, Wk in (("A", Wa), ("B", Wb)):
                ms = self._mle_batch(Yp, Ep, Wk, ph, kf)
                m0 = self._mle_batch(Yp, Ep, Wg + Wk, ph, kf)
                mu = Ep * m0[:, None, :]
                den = 1.0 + ph[None, None, :] * mu
                resid = (Yp[None] - mu) / den
                wmu = mu / den
                del mu, den
                rg = (Wg[:, :, None] * resid).sum(1)
                rk = (Wk[:, :, None] * resid).sum(1)
                Wgs = (Wg[:, :, None] * wmu).sum(1)
                Wks = (Wk[:, :, None] * wmu).sum(1)
                del resid, wmu
                tot = Wks + Wgs
                pz = tot > 0
                U = rk - torch.where(pz, Wks / torch.clamp(tot, min=1e-300), torch.zeros_like(tot)) * (rk + rg)
                I = torch.where(pz, Wks * Wgs / torch.clamp(tot, min=1e-300), torch.zeros_like(tot))
                z = torch.where(I > 0, U / torch.sqrt(torch.clamp(I, min=1e-300)), torch.zeros_like(I))
                p = torch.where(I > 0, 2 * torch.special.ndtr(-torch.abs(z)), torch.ones_like(I))
                lfc = torch.log2(ms / mg)
                lfc = torch.where((mg == 0) & (ms == 0), torch.zeros_like(lfc), lfc)
                lfc = torch.nan_to_num(lfc, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10, 10)
                res[key] = (p, lfc)
            out.append(self._calls_batch(res, keep))
        return torch.cat(out).cpu().numpy()

    def _calls_batch(self, res, keep):
        (pA, lA), (pB, lB) = res["A"], res["B"]

        def os_(p, l, neg):
            good = l < 0 if neg else l > 0
            return torch.clamp(torch.where(good, p / 2, 1 - p / 2), 0, 1)

        pb = torch.maximum(os_(pA, lA, True), os_(pB, lB, True))
        pv = torch.maximum(os_(pA, lA, False), os_(pB, lB, False))
        qb, qv = self._bh_rows(pb, keep), self._bh_rows(pv, keep)
        bell = keep & (qb < self.fdr) & (lA <= -self.thr) & (lB <= -self.thr)
        valley = keep & (qv < self.fdr) & (lA >= self.thr) & (lB >= self.thr)
        return bell.sum(1) + valley.sum(1)

    @staticmethod
    def _bh_rows(p, keep):
        """Row-wise BH over the kept genes of each row (others ignored)."""
        B, G = p.shape
        pm = torch.where(keep, p, torch.full_like(p, float("inf")))
        order = torch.argsort(pm, dim=1)
        ps = torch.gather(pm, 1, order)
        m = keep.sum(1, keepdim=True).to(p.dtype)
        rank = torch.arange(1, G + 1, device=p.device, dtype=p.dtype)[None, :]
        ranked = ps * m / rank
        ranked = torch.flip(torch.cummin(torch.flip(ranked, [1]), 1).values, [1])
        q = torch.empty_like(p)
        q.scatter_(1, order, torch.clamp(ranked, max=1.0))
        return torch.where(keep, q, torch.full_like(q, float("nan")))

    def idx_from_groups(self, groups: np.ndarray, rows: np.ndarray | None = None) -> dict:
        """groups: per-cell labels over the cells of self.Y (or over ``rows``, mapping to self.Y rows)."""
        g = np.asarray(groups).astype(str)
        r = np.arange(g.size) if rows is None else np.asarray(rows)
        return {k: torch.as_tensor(r[g == k], dtype=torch.long, device=self.dev) for k in GROUPS}
