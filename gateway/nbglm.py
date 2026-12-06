"""NumPy negative-binomial GLM with the program-test model and glmGamPoi's fitting sequence.

Used inside cross-validation folds, where one glmGamPoi fit per fold and per null set is too slow.

Model for gene g (natural log): log mu_ig = off_i + a_{group(i), g} + sum_q c_{q, g} x_iq + d_{batch(i), g}, d_ref = 0.
Three group indicators without an intercept span the same space as glmGamPoi's Intercept + groupA_flank + groupB_flank,
so the fitted means, phi and the covariate effects (S, G2M, batch contrasts) are the same quantities.

Steps (as glmGamPoi ``glm_gp`` with a given offset, size_factors = FALSE and the Cox-Reid adjustment):
  1. Poisson start (alternating group / batch margins), method-of-moments phi0;
  2. Fisher scoring for beta given phi0;
  3. phi = argmax of the Cox-Reid adjusted profile log-likelihood at the step-2 means (golden section on log phi);
  4. Fisher scoring for beta given phi, started from step 2.

The design is never formed densely: X'WX is assembled from per-(group, batch) sums, the diagonal batch block is
eliminated by a Schur complement, and only (3 + q) x (3 + q) systems are solved per gene.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.special import gammaln

GROUPS = ("gateway", "A_flank", "B_flank")
ETA_MAX = 40.0  # cap on the linear predictor (log mean) to avoid overflow in exp
STEP_MAX = 3.0  # largest Fisher-scoring step on the log scale
STEP_RULE = "scale"  # "scale": the per-gene Newton step is scaled as a whole so that max |step| <= STEP_MAX (keeps its direction)
LOG_PHI_LO, LOG_PHI_HI = np.log(1e-8), np.log(1e3)
GOLD = (np.sqrt(5.0) - 1.0) / 2.0


class Design:
    """Structured design for one fit: groups, continuous covariates, batch factor. Reference level ``ref`` (index into the
    sorted levels); default the most populated level. ``fit`` uses, per gene, the most populated level in which it is detected."""

    def __init__(self, groups, xcont: dict, batch, ref=None):
        groups = np.asarray(groups).astype(str)
        n = groups.size
        self.n = n
        self.glev = [g for g in GROUPS if np.any(groups == g)]
        self.k = len(self.glev)
        self.gi = np.array([self.glev.index(g) for g in groups])
        # continuous covariates: drop constant columns (as build_covs in the R backend)
        self.cnames = [nm for nm, v in xcont.items() if np.unique(np.asarray(v)).size >= 2]
        self.X = np.column_stack([np.asarray(xcont[nm], dtype=np.float64) for nm in self.cnames]) if self.cnames else np.zeros((n, 0))
        self.q = len(self.cnames)
        batch = np.asarray(batch).astype(str)
        lev, cnt = np.unique(batch, return_counts=True)
        self.blev = list(lev)
        self.B = len(lev)
        self.use_batch = self.B >= 2
        self.bi = np.searchsorted(lev, batch)
        self.ref = int(np.argmax(cnt)) if ref is None else int(ref)
        self.nonref = np.array([l for l in range(self.B) if l != self.ref], dtype=np.int64) if self.use_batch else np.zeros(0, np.int64)
        self.P = self.k + self.q
        self.p = self.P + self.nonref.size
        # sparse design X_s (n x p)
        cols = [sparse.csr_matrix((np.ones(n), (np.arange(n), self.gi)), shape=(n, self.k))]
        if self.q:
            cols.append(sparse.csr_matrix(self.X))
        if self.use_batch:
            pos = -np.ones(self.B, dtype=np.int64)
            pos[self.nonref] = np.arange(self.nonref.size)
            m = pos[self.bi] >= 0
            cols.append(sparse.csr_matrix((np.ones(m.sum()), (np.flatnonzero(m), pos[self.bi[m]])), shape=(n, self.nonref.size)))
        self.Xs = sparse.hstack(cols, format="csr")
        self.XsT = self.Xs.T.tocsr()
        # aggregation matrix: joint (group, batch) indicators; joint x x_q; x_a x_b rows
        Bb = self.B if self.use_batch else 1
        bi = self.bi if self.use_batch else np.zeros(n, dtype=np.int64)
        self.Bb, self.bix = Bb, bi
        J = self.gi * Bb + bi
        KB = self.k * Bb
        blocks = [sparse.csr_matrix((np.ones(n), (J, np.arange(n))), shape=(KB, n))]
        for a in range(self.q):
            blocks.append(sparse.csr_matrix((self.X[:, a], (J, np.arange(n))), shape=(KB, n)))
        self.pairs = [(a, b) for a in range(self.q) for b in range(a, self.q)]
        if self.pairs:
            blocks.append(sparse.csr_matrix(np.vstack([self.X[:, a] * self.X[:, b] for a, b in self.pairs])))
        self.Agg = sparse.vstack(blocks, format="csr")
        self.KB = KB
        # small designs: dense BLAS products are faster than sparse ones (same arithmetic)
        self.Agg_d = self.Agg.toarray() if self.Agg.shape[0] <= 64 else None
        self.Xs_d = self.Xs.toarray() if self.p <= 16 else None

    def agg(self, W):
        """Sums of W (cells x genes) needed for X'WX: W and W x_q per (group, batch) cell, W x_a x_b over all cells."""
        return self.Agg_d @ W if self.Agg_d is not None else np.asarray(self.Agg @ W)

    def lin(self, beta):
        """Linear predictor without offset, X beta (cells x genes) for beta (p x genes)."""
        return self.Xs_d @ beta if self.Xs_d is not None else np.asarray(self.Xs @ beta)

    def score(self, R):
        """X' R (p x genes) for working residuals R (cells x genes)."""
        return self.Xs_d.T @ R if self.Xs_d is not None else np.asarray(self.XsT @ R)

    # ---------------------------------------------------------------- X'WX pieces
    def blocks(self, W):
        """A (G,P,P), C (G,P,L), D (G,L) for weights W (n x G); L = non-reference batch levels."""
        G = W.shape[1]
        k, q, Bb, KB = self.k, self.q, self.Bb, self.KB
        S = self.agg(W)
        w_gb = S[:KB].reshape(k, Bb, G)
        wx_gb = S[KB:KB * (1 + q)].reshape(q, k, Bb, G) if q else np.zeros((0, k, Bb, G))
        A = np.zeros((G, self.P, self.P))
        wg = w_gb.sum(1)  # k x G
        for i in range(k):
            A[:, i, i] = wg[i]
        if q:
            wxg = wx_gb.sum(2)  # q x k x G
            for a in range(q):
                for i in range(k):
                    A[:, i, k + a] = wxg[a, i]
                    A[:, k + a, i] = wxg[a, i]
            xx = S[KB * (1 + q):]
            for r, (a, b) in enumerate(self.pairs):
                A[:, k + a, k + b] = xx[r]
                A[:, k + b, k + a] = xx[r]
        if self.use_batch:
            nr = self.nonref
            C = np.zeros((G, self.P, nr.size))
            C[:, :k, :] = w_gb[:, nr, :].transpose(2, 0, 1)
            if q:
                C[:, k:, :] = wx_gb.sum(1)[:, nr, :].transpose(2, 0, 1)
            D = w_gb.sum(0)[nr].T  # G x L
        else:
            C = np.zeros((G, self.P, 0))
            D = np.zeros((G, 0))
        return A, C, D

    def schur(self, A, C, D):
        """Schur complement M = A - C D^-1 C' of the diagonal batch block (with a small ridge), D^-1 and C D^-1."""
        Dinv = np.where(D > 1e-300, 1.0 / np.maximum(D, 1e-300), 0.0)
        CD = C * Dinv[:, None, :]
        M = A - np.einsum("gpl,gql->gpq", CD, C)
        dg = np.einsum("gpp->gp", M)
        M[:, np.arange(self.P), np.arange(self.P)] += 1e-12 + 1e-10 * np.abs(dg)
        return M, Dinv, CD

    def logdet(self, W):
        """log det(X'WX) per gene, = log det(M) + sum log D (block determinant)."""
        A, C, D = self.blocks(W)
        M, _, _ = self.schur(A, C, D)
        sign, ld = np.linalg.slogdet(M)
        return ld + np.log(np.maximum(D, 1e-300)).sum(1)


def _rlog1p(phi, m):
    """(1/phi) log(1 + phi m), = m at phi = 0."""
    phi = np.broadcast_to(phi, m.shape) if np.ndim(phi) else phi
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log1p(phi * m) / phi
    return np.where(phi > 0, out, m)


def _deviance(Y, eta, mu, phi, ylogy, const_phi):
    """NB (Poisson at phi = 0) deviance per gene, with eta = log mu (capped as mu is). ylogy: sum y log y per gene;
    const_phi: sum_{y>0} (y + 1/phi) log1p(phi y).
    D/2 = sum [y log y - y log mu - (y + 1/phi) log1p(phi y) + (y + 1/phi) log1p(phi mu)]."""
    lp = np.log1p(mu * phi[None, :])
    ylin = np.einsum("ij,ij->j", Y, eta - lp)
    pos = phi > 0
    rl = np.empty(phi.size)
    rl[pos] = lp[:, pos].sum(0) / phi[pos]
    if (~pos).any():
        rl[~pos] = mu[:, ~pos].sum(0)
    return 2.0 * (ylogy - ylin - const_phi + rl)


def _const_phi(Y, phi):
    """sum_{y>0} (y + 1/phi) log1p(phi y) (Poisson limit: sum y)."""
    return (Y * np.log1p(phi[None, :] * Y)).sum(0) + _rlog1p(phi[None, :], Y).sum(0)


def fisher(Y, off, des: Design, phi, beta0, max_iter: int = 60, tol: float = 1e-8):
    """Fisher scoring for beta (p x G) with fixed phi; per-gene convergence on the relative deviance change."""
    G = Y.shape[1]
    beta = beta0.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ylogy = np.where(Y > 0, Y * np.log(np.where(Y > 0, Y, 1.0)), 0.0).sum(0)
    cphi = _const_phi(Y, phi)
    act = np.arange(G)
    eta = np.minimum(off[:, None] + des.lin(beta), ETA_MAX)
    mu = np.exp(eta)
    dev = _deviance(Y, eta, mu, phi, ylogy, cphi)
    n_iter = np.zeros(G, dtype=np.int64)
    conv = np.zeros(G, dtype=bool)
    Ya, ph, ba = Y, phi, beta
    for it in range(max_iter):
        if act.size == 0:
            break
        den = 1.0 + ph[None, :] * mu
        Wt = mu / den
        R = (Ya - mu) / den
        s = des.score(R)  # p x Ga
        A, C, D = des.blocks(Wt)
        M, Dinv, CD = des.schur(A, C, D)
        sP, sD = s[:des.P].T, s[des.P:].T  # Ga x P, Ga x L
        rhs = sP - np.einsum("gpl,gl->gp", CD, sD)
        dP = np.linalg.solve(M, rhs[..., None])[..., 0]
        dD = Dinv * (sD - np.einsum("gpl,gp->gl", C, dP))
        step = np.concatenate([dP, dD], axis=1).T  # p x Ga
        step = np.nan_to_num(step, nan=0.0)
        if STEP_RULE == "scale":
            step *= np.minimum(1.0, STEP_MAX / np.maximum(np.abs(step).max(0), 1e-300))[None, :]
        else:  # alternative rule, not used: elementwise clip (changes the step direction when a weakly identified coefficient wants a large step)
            step = np.clip(step, -STEP_MAX, STEP_MAX)
        bnew = ba + step
        eta = np.minimum(off[:, None] + des.lin(bnew), ETA_MAX)
        mu = np.exp(eta)
        dnew = _deviance(Ya, eta, mu, ph, ylogy[act], cphi[act])
        beta[:, act] = bnew
        n_iter[act] += 1
        done = (np.abs(dnew - dev[act]) / (np.abs(dnew) + 0.1) < tol) | (np.abs(step).max(0) < 1e-9)
        dev[act] = dnew
        conv[act[done]] = True
        keep = ~done
        act = act[keep]
        if not keep.all():  # eta/mu of the new beta are the next iteration's
            Ya, eta, mu = Ya[:, keep], eta[:, keep], mu[:, keep]
        ph, ba = phi[act], beta[:, act]
    return beta, conv, n_iter, dev


def poisson_start(Y, off, des: Design, sweeps: int = 10):
    """Group and batch effects by alternating Poisson margin updates; continuous effects 0.

    Each margin update is log((observed + 0.5) / (expected + 0.5)). The 0.5 keeps effects that the data cannot identify
    (e.g. the levels that hold only cells of a group with no counts) near 0 instead of at extreme values; Fisher scoring
    never moves such directions (no information), so their starting value is what the score test later uses
    (glmGamPoi likewise leaves them near its start)."""
    G = Y.shape[1]
    e = np.exp(off)
    gi, bi, k, Bb = des.gi, des.bix, des.k, des.Bb
    Ig = sparse.csr_matrix((np.ones(des.n), (gi, np.arange(des.n))), shape=(k, des.n))
    Ib = sparse.csr_matrix((np.ones(des.n), (bi, np.arange(des.n))), shape=(Bb, des.n))
    yg = np.asarray(Ig @ Y) + 0.5
    yb = np.asarray(Ib @ Y) + 0.5
    d = np.zeros((Bb, G))
    a = np.log(yg / (np.asarray(Ig @ (np.exp(d)[bi] * e[:, None])) + 0.5))
    if Bb > 1:
        for _ in range(sweeps):
            Ea = np.exp(a)[gi] * e[:, None]
            d = np.log(yb / (np.asarray(Ib @ Ea) + 0.5))
            d -= d[des.ref]  # d_ref = 0 (the reference holds counts of the gene)
            Eb = np.exp(d)[bi] * e[:, None]  # n x G
            a = np.log(yg / (np.asarray(Ig @ Eb) + 0.5))
    beta = np.zeros((des.p, G))
    beta[:k] = a
    if des.use_batch:
        beta[des.P:] = d[des.nonref]
    return beta


Y_TAB = 3000  # counts up to this value use the exact tail-count form of the lgamma difference


def phi_mle(Y, mu, des: Design, n_iter: int = 45):
    """Cox-Reid adjusted profile MLE of phi at fixed means (golden section on log phi in [1e-8, 1e3]); 0 at the lower end.

    Profile log-likelihood in phi (terms free of phi dropped):
      sum_i [lgamma(y + 1/phi) - lgamma(1/phi) + y log phi] - sum_i (y + 1/phi) log(1 + phi mu) - 0.5 log det(X' W X),
    with W = mu / (1 + phi mu). The first sum equals sum_i sum_{j<y_i} log(1 + phi j) = sum_j N_j log(1 + phi j),
    N_j = #{i: y_i > j}, which is exact and stable for small phi (counts above Y_TAB use gammaln)."""
    G = Y.shape[1]
    Ysp = sparse.csc_matrix(Y)
    yv = Ysp.data
    gcol = np.repeat(np.arange(G), np.diff(Ysp.indptr))
    rcol = Ysp.indices
    mu_nz = mu[rcol, gcol]
    yint = np.rint(yv).astype(np.int64)
    big = yint > Y_TAB
    ymax = int(min(yint.max(initial=1), Y_TAB))
    H = np.zeros((G, ymax + 1))
    np.add.at(H, (gcol[~big], yint[~big]), 1.0)
    N = H[:, ::-1].cumsum(1)[:, ::-1]  # N[:, j] = #{y >= j}
    N = N[:, 2:] if ymax >= 2 else np.zeros((G, 0))  # #{y > j} for j = 1 .. ymax-1
    tg, tj = np.nonzero(N)  # sparse form: only (gene, j) with N > 0
    tN, tjv = N[tg, tj], (tj + 1).astype(np.float64)
    del H, N
    gb, yb = gcol[big], yv[big]

    def f(u):
        phi = np.exp(u)
        lgsum = np.bincount(tg, weights=tN * np.log1p(phi[tg] * tjv), minlength=G)
        if gb.size:
            pg = phi[gb]
            lgsum += np.bincount(gb, weights=gammaln(yb + 1.0 / pg) - gammaln(1.0 / pg) + yb * np.log(pg), minlength=G)
        ylp = np.bincount(gcol, weights=yv * np.log1p(phi[gcol] * mu_nz), minlength=G)
        pm = mu * phi[None, :]
        lpsum = np.log1p(pm).sum(0)
        pm += 1.0
        Wt = mu / pm
        ll = lgsum - ylp - lpsum / phi
        return ll - 0.5 * des.logdet(Wt)

    a = np.full(G, LOG_PHI_LO)
    b = np.full(G, LOG_PHI_HI)
    c = b - GOLD * (b - a)
    d = a + GOLD * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(n_iter):
        left = fc > fd  # maximum in [a, d]
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        newc = np.where(left, b - GOLD * (b - a), d)
        newd = np.where(left, c, a + GOLD * (b - a))
        fnew_pt = np.where(left, newc, newd)
        fn = f(fnew_pt)
        fc, fd = np.where(left, fn, fd), np.where(left, fc, fn)
        c, d = newc, newd
    u = 0.5 * (a + b)
    phi = np.exp(u)
    phi[u < LOG_PHI_LO + 0.01] = 0.0
    return phi


def fit(Y, off, groups, xcont: dict, batch, gene_chunk: int = 1500):
    """Fit all genes (Y: cells x genes, dense or sparse counts). Returns dict with phi (G,), gamma (G x [cont, batch levels]),
    gamma column names (glmGamPoi style: 'S', 'G2M', 'batch<level>' for every level incl. the reference, median re-centred),
    convergence flags and iteration counts."""
    des = Design(groups, xcont, batch)
    designs = {des.ref: des}
    off = np.asarray(off, dtype=np.float64)
    G = Y.shape[1]
    phi_all = np.zeros(G)
    cont_all = np.zeros((des.q, G))
    Bfull = np.zeros((des.B, G))
    ref_all = np.zeros(G, dtype=np.int64)
    conv_all = np.zeros(G, dtype=bool)
    it_all = np.zeros(G, dtype=np.int64)
    Ysp = sparse.csc_matrix(Y)
    Ib = sparse.csr_matrix((np.ones(des.n), (des.bix, np.arange(des.n))), shape=(des.Bb, des.n))
    pop_order = np.argsort(-np.bincount(des.bix, minlength=des.Bb), kind="stable")
    for s0 in range(0, G, gene_chunk):
        cols_c = np.arange(s0, min(G, s0 + gene_chunk))
        Yall = Ysp[:, cols_c].toarray().astype(np.float64)
        # reference level per gene: the most populated level in which the gene is detected. A reference level in which it is
        # never detected forces every identified coefficient to drift (the MLE sits at -inf for that level), which
        # leaves arbitrary finite values on the other all-zero levels. Changing the reference is a unimodular
        # reparametrisation: fitted means, phi (incl. the Cox-Reid term) and the re-centred gamma are unchanged.
        if des.use_batch:
            tot = np.asarray(Ib @ Yall)[pop_order]  # levels in descending population order
            refs = pop_order[np.argmax(tot > 0, axis=0)]
        else:
            refs = np.zeros(cols_c.size, dtype=np.int64)
        for r in np.unique(refs):
            sub = np.flatnonzero(refs == r)
            if des.use_batch and int(r) not in designs:
                designs[int(r)] = Design(groups, xcont, batch, ref=int(r))
            dr = designs[int(r)] if des.use_batch else des
            cols = cols_c[sub]
            Yc = Yall[:, sub]
            b0 = poisson_start(Yc, off, dr)
            mu0 = np.exp(np.minimum(off[:, None] + dr.lin(b0), ETA_MAX))
            phi0 = np.clip(((Yc - mu0) ** 2 - mu0).sum(0) / np.maximum((mu0 ** 2).sum(0), 1e-300), 0.0, 1e3)
            b1, _, it1, _ = fisher(Yc, off, dr, phi0, b0)
            mu1 = np.exp(np.minimum(off[:, None] + dr.lin(b1), ETA_MAX))
            ph = phi_mle(Yc, mu1, dr)
            b2, cv, it2, _ = fisher(Yc, off, dr, ph, b1)
            phi_all[cols], conv_all[cols], it_all[cols], ref_all[cols] = ph, cv, it1 + it2, int(r)
            cont_all[:, cols] = b2[dr.k:dr.P]
            if des.use_batch:
                Bfull[dr.nonref[:, None], cols[None, :]] = b2[dr.P:]
                Bfull[int(r), cols] = 0.0
    # gamma table: continuous effects, then batch effects for all levels (reference 0), median re-centred per gene
    names, cols_out = [], []
    for a, nm in enumerate(des.cnames):
        names.append(nm)
        cols_out.append(cont_all[a])
    if des.use_batch:
        Bfull -= np.median(Bfull, axis=0)[None, :]
        for l, lv in enumerate(des.blev):
            names.append(f"batch{lv}")
            cols_out.append(Bfull[l])
    gamma = np.vstack(cols_out).T if cols_out else np.zeros((G, 0))
    return {"phi": phi_all, "gamma": gamma, "gamma_names": names, "ref_level": ref_all, "converged": conv_all,
            "n_iter": it_all, "design": {"groups": list(des.glev), "cont": list(des.cnames), "batch_levels": [str(x) for x in des.blev],
                                          "batch_ref": "per gene: most populated level in which the gene is detected",
                                          "n_distinct_refs": int(np.unique(ref_all).size)}}
