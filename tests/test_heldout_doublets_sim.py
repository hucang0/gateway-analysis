"""Replication of discovery genes (untestable genes count as not replicated), the summed-doublet
model, and the simulation generator (gene layout, held-out redraw, reproducibility, S3 and S5b)."""

import numpy as np
import pandas as pd
from scipy import sparse

from gateway import doublets, heldout, simulate


def test_confirm_frozen_counts_untestable_as_not_confirmed():
    genes = [f"g{j}" for j in range(200)]
    rng = np.random.default_rng(0)
    bins = pd.DataFrame({"gene": genes, "bin": rng.integers(0, 10, 200)})
    frozen = pd.DataFrame({"gene": ["g0", "g1", "g2", "g3"], "direction": ["bell", "bell", "bell", "valley"]})
    p_bell = {g: 0.5 for g in genes}
    p_bell.update(g0=1e-6, g1=1e-5)       # g2 untestable in the replication unit (absent below)
    del p_bell["g2"]
    called = pd.DataFrame({"gene": list(p_bell), "p_bell": list(p_bell.values()), "p_valley": 0.9, "lfc_A": 0.0, "lfc_B": 0.0})
    summ, tab = heldout.confirm_frozen(frozen, called, bins, seed=0, n_sets=100)
    bell = summ.set_index("family").loc["bell"]
    assert bell["K"] == 3 and bell["confirmed"] == 2 and bell["K_testable"] == 2
    assert set(tab.loc[tab["confirmed"], "gene"]) == {"g0", "g1"}
    assert bell["null_q99"] < bell["rate"]


def test_coherence_p_undefined_without_two_varying_genes(monkeypatch):
    """With fewer than two discovery genes with non-constant residuals the observed coherence is undefined,
    and so is its p-value (it must not come out as the smallest attainable p)."""
    from gateway import gate2

    rng = np.random.default_rng(0)
    genes = np.array([f"g{j}" for j in range(30)])
    R = pd.DataFrame(rng.normal(size=(50, 30)), columns=genes)
    R["g1"] = 0.0                                       # second discovery gene has constant residuals
    monkeypatch.setattr(gate2, "run_glmgampoi", lambda *a, **k: [R])
    X = sparse.csr_matrix(rng.poisson(2.0, size=(50, 30)))
    out = heldout.coherence_test(X, genes, np.arange(50), ["g0", "g1"], pd.DataFrame({"log_L": np.zeros(50)}), n_null=50)
    assert np.isnan(out["observed"]) and np.isnan(out["p"])


def test_doublet_fit_recovers_fraction():
    rng = np.random.default_rng(1)
    xa = rng.normal([3.0, 3.0], 0.1, (1500, 2))
    xb = rng.normal([3.2, 3.1], 0.1, (1500, 2))
    xd = rng.normal([3.45, 3.3], 0.1, (1500, 2))
    pts = np.vstack([rng.normal([3.0, 3.0], 0.1, (90, 2)), rng.normal([3.2, 3.1], 0.1, (80, 2)), rng.normal([3.45, 3.3], 0.1, (30, 2))])
    fit = doublets.fit_grid(doublets.densities(pts, xa, xb, xd))
    assert abs(fit["f_hat"] - 0.15) < 0.07
    assert fit["f_upper"] >= fit["f_hat"] and np.isclose(fit["f_upper"] * 100, round(fit["f_upper"] * 100))
    clean = doublets.fit_grid(doublets.densities(pts[:170], xa, xb, xd))
    assert clean["f_hat"] <= 0.03


def test_summed_doublets_features():
    X = sparse.csr_matrix(np.array([[1, 0, 2], [0, 3, 1], [5, 5, 0], [1, 1, 1]]))
    f = doublets.summed_doublets(X, [0, 1], [2, 3], n=10, seed=0)
    assert f.shape == (10, 2) and (f[:, 0] > np.log10(3)).all()


def test_simulator_layout_and_heldout_redraw():
    s = simulate.simulate("S1", n_cells=1000, n_genes=400, n_T=50, seed=3)
    assert s.counts.shape == (1000, 400)
    assert s.genes["type"].value_counts().to_dict() == {"background": 340, "increasing": 20, "decreasing": 20, "peak": 10, "trough": 10}
    assert int(s.cells["is_interface"].sum()) == 50
    h1, h2 = simulate.heldout_counts(s, 3), simulate.heldout_counts(s, 3)
    assert (h1 != h2).nnz == 0 and (h1 != s.counts).nnz > 0
    s2 = simulate.simulate("S1", n_cells=1000, n_genes=400, n_T=50, seed=3)
    assert (s2.counts != s.counts).nnz == 0
    s5 = simulate.simulate("S5b", n_cells=1000, n_genes=400, n_T=50, seed=4)
    assert s5.cells["side"].sum() == 50 and (s5.labels[s5.cells["side"].to_numpy()] == "A").all()
    assert simulate.simulate("S3", n_cells=1000, n_genes=400, seed=5).cells["is_doublet"].sum() == 20
