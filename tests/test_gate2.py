"""Program test: bell / valley calls (intersection-union test, BH, lfc thresholds), TMM factors,
flank groups, the fixed-overdispersion score test on planted genes, and the glmGamPoi wrapper
(skipped without R and glmGamPoi)."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from gateway import gate2


def _planted(n_gw=60, n_flank=400, g=150, seed=0, theta=10.0):
    """Gateway cells carry 4 bell genes (x4) and 4 valley genes (/4); gene 'm' differs between flanks only."""
    rng = np.random.default_rng(seed)
    n = n_gw + 2 * n_flank
    groups = np.array(["gateway"] * n_gw + ["A_flank"] * n_flank + ["B_flank"] * n_flank, dtype=object)
    base = np.exp(rng.normal(0.5, 0.8, g))
    lfc = np.zeros((n, g))
    lfc[:n_gw, :4] = np.log(4.0)
    lfc[:n_gw, 4:8] = -np.log(4.0)
    lfc[n_gw:n_gw + n_flank, 8] = np.log(3.0)
    L = np.exp(rng.normal(0, 0.3, n))
    mu = L[:, None] * base[None, :] * np.exp(lfc)
    X = sparse.csr_matrix(rng.negative_binomial(theta, theta / (theta + mu)))
    genes = np.array([f"bell{j}" for j in range(4)] + [f"valley{j}" for j in range(4)] + ["m"]
                     + [f"g{j}" for j in range(g - 9)])
    return X, genes, groups


def test_call_genes_intersection_union_and_thresholds():
    t = pd.DataFrame({"gene": ["x", "y", "z", "w"], "lfc_A": [-1.0, -1.0, -0.2, 1.0], "p_A": [1e-8, 1e-8, 1e-8, 1e-8],
                      "lfc_B": [-1.0, 0.5, -1.0, 1.0], "p_B": [1e-8, 1e-8, 1e-8, 1e-8]})
    c = gate2.call_genes(t, gate2.DEConfig.locked())
    assert c["bell"].tolist() == [True, False, False, False]   # y: wrong sign vs B; z: |lfc_A| < 0.5
    assert c["valley"].tolist() == [False, False, False, True]
    assert np.isclose(c.loc[1, "p_bell"], 1 - 1e-8 / 2)        # IUT: max of the one-sided p-values
    assert gate2.boundary_T(c) == 2


def test_tmm_factors_identity_and_composition():
    P = np.tile(np.arange(1, 201, dtype=float)[:, None], (1, 3))
    assert np.allclose(gate2.tmm_factors(P), 1.0)
    P2 = P.copy()
    P2[:10, 0] *= 50  # a few genes dominate one pseudo-bulk: the other genes look depleted there
    f = gate2.tmm_factors(P2)
    assert f[0] < 0.95 and np.isclose(np.exp(np.mean(np.log(f))), 1.0)


def test_make_groups_any_label_and_flank_cap():
    lab = np.array(["A"] * 20 + ["B"] * 20 + ["C"] * 5)
    gw = np.array([0, 1, 25, 41])
    g = gate2.make_groups(lab.size, gw, lab, "A", "B", max_flank=10, seed=0)
    assert (g[gw] == "gateway").all()                    # a C-labelled cell can be a gateway cell
    assert (g == "A_flank").sum() == 10 and (g == "B_flank").sum() == 10
    assert (g[40:] != "A_flank").all()


def test_score_test_recovers_planted_genes():
    X, genes, groups = _planted()
    phi = np.full(len(genes), 0.1)
    c = gate2.score_test(X, genes, groups, phi, "tmm_groups")
    called_bell = set(c.loc[c["bell"], "gene"])
    called_valley = set(c.loc[c["valley"], "gene"])
    assert {f"bell{j}" for j in range(4)} <= called_bell
    assert {f"valley{j}" for j in range(4)} <= called_valley
    assert "m" not in called_bell | called_valley         # differs between flanks only
    assert len(called_bell | called_valley) <= 10


def test_glmgampoi_wrapper(has_r):
    if not has_r:
        pytest.skip("R with glmGamPoi not available (set GATEWAY_RSCRIPT)")
    X, genes, groups = _planted(seed=1)
    cov = gate2.covariates_frame(X)
    called, fit = gate2.gene_test(X, genes, groups, cov, gate2.DEConfig.locked(), with_fit=True)
    assert {f"bell{j}" for j in range(4)} <= set(called.loc[called["bell"], "gene"])
    assert {f"valley{j}" for j in range(4)} <= set(called.loc[called["valley"], "gene"])
    assert called.attrs["T"] <= 10
    ff = gate2.FixedFit.from_fit_table(fit, genes)
    sc = ff.score(X, groups, cov)
    assert sc.attrs["T"] >= 8
    # lfc is log2(flank / gateway): negative for bell genes
    assert (called.set_index("gene").loc[[f"bell{j}" for j in range(4)], ["lfc_A", "lfc_B"]] < 0).all().all()


def test_glmgampoi_batch_labels_that_look_numeric(has_r):
    """Batch labels such as "01" keep their text in R, so the fixed covariate offset finds their coefficients."""
    if not has_r:
        pytest.skip("R with glmGamPoi not available (set GATEWAY_RSCRIPT)")
    X, genes, groups = _planted(seed=2, g=40)
    rng = np.random.default_rng(3)
    batch = np.array(["01", "02", "03"])[rng.integers(0, 3, X.shape[0])]
    cov = gate2.covariates_frame(X, batch=batch)
    called, fit = gate2.gene_test(X, genes, groups, cov, gate2.DEConfig.locked(), with_fit=True)
    ff = gate2.FixedFit.from_fit_table(fit, genes)
    assert {"batch02", "batch03"} <= set(ff.gamma.columns)
    off = gate2._covariate_offset(ff.gamma, cov)
    assert np.abs(off[batch == "01"]).max() == 0          # reference level
    assert np.abs(off[batch != "01"]).max() > 0           # the fitted batch effects reach the offset (they were dropped)
