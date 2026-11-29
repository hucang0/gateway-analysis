"""Small synthetic tests of gateway.fate (matched comparisons, transport-map fate) and gateway.classifier."""

import numpy as np
import pandas as pd
from scipy import sparse

from gateway import fate


def test_mh_log_or_known_values():
    # every gateway cell positive, half of the controls positive -> MH OR = sum(m - c)/(m+1) / 0 = inf
    assert fate.mh_log_or([1, 1], [2, 2], [4, 4]) == float("inf")
    # one discordant set each way with equal weights -> log OR 0
    assert np.isclose(fate.mh_log_or([1, 0], [0, 1], [1, 1]), 0.0)
    # 1:1 matched pairs: MH OR = (#pairs gw+ ctl-) / (#pairs gw- ctl+)
    y = np.array([1, 1, 1, 0, 1, 0])
    c = np.array([0, 0, 1, 1, 0, 0])
    assert np.isclose(fate.mh_log_or(y, c, np.ones(6)), np.log(3 / 1))


def test_match_controls_rules():
    lib = np.array(["L1"] * 10 + ["L2"] * 10)
    phase = np.array(["G1", "S"] * 10)
    L = np.arange(20, dtype=float)
    dec = fate.within_library_decile(lib, L)
    assert dec.min() == 0 and dec.max() == 9
    pool = np.ones(20, bool)
    pool[[0, 10]] = False  # the gateway cells themselves are not controls
    ctrl = fate.match_controls(np.array([0, 10]), pool, lib, phase, dec, seed=1, n_ctrl=5, max_ddec=2)
    for g, c in zip([0, 10], ctrl):
        assert c.size <= 5
        assert (lib[c] == lib[g]).all() and (phase[c] == phase[g]).all()
        assert (np.abs(dec[c].astype(int) - int(dec[g])) <= 2).all()
        assert g not in c


def test_matched_effect_ci_contains_estimate():
    rng = np.random.default_rng(0)
    n = 200
    Y = np.zeros(1000, dtype=np.int8)
    Y[:n] = rng.random(n) < 0.8          # gateway cells mostly in the top decile
    Y[n:] = rng.random(800) < 0.2        # controls rarely
    gw = np.arange(n)
    controls = [n + rng.choice(800, 5, replace=False) for _ in range(n)]
    day = np.repeat([1.0, 2.0], 500)
    r = fate.matched_effect(Y, gw, controls, day, n_boot=300, seed=2)
    assert r["n_sets"] == n
    assert r["mh_log_or"] > 1.5
    assert r["ci_lo"] <= r["mh_log_or"] <= r["ci_hi"]


def test_pull_back_fate_two_steps():
    ids = np.array(["a0", "b0", "a1", "b1", "t2", "u2"])
    day = np.array([0, 0, 1, 1, 2, 2], float)
    terminal = np.array([0, 0, 0, 0, 1, 0], bool)
    # day 1 -> 2: a1 goes to t2, b1 to u2; day 0 -> 1: a0 splits, b0 goes to b1
    w01 = (np.array(["a0", "b0"]), np.array(["a1", "b1"]), np.array([[0.5, 0.5], [0.0, 1.0]]))
    w12 = (np.array(["a1", "b1"]), np.array(["t2", "u2"]), np.array([[2.0, 0.0], [0.0, 3.0]]))
    F = fate.pull_back_fate(ids, day, terminal, [w01, w12])
    assert np.isclose(F.sum(), 1.0)
    assert F[ids == "b0"][0] == 0 and F[ids == "b1"][0] == 0
    assert F[ids == "a0"][0] > 0 and F[ids == "a1"][0] > 0


def test_fate_top_decile_reference_excludes_terminal_label():
    rng = np.random.default_rng(3)
    F = rng.random(400)
    day = np.repeat([1.0, 2.0], 200)
    ips = np.zeros(400, bool)
    ips[:20] = True
    F[ips] = 10.0                         # terminal-label cells do not shift the reference
    Y, info = fate.fate_top_decile(F, day, ips)
    assert Y[ips].all()
    share = Y[~ips].mean()
    assert 0.07 < share < 0.13
    assert set(info["day"]) == {1.0, 2.0}


def test_nested_classifier_separates_a_program():
    from gateway.classifier import nested_cv

    rng = np.random.default_rng(4)
    n_gw, n_fl, G = 40, 200, 60
    n = n_gw + 2 * n_fl
    mu = np.full((n, G), 2.0)
    mu[:n_gw, :5] *= 6.0                  # bell genes in the gateway cells
    X = sparse.csr_matrix(rng.negative_binomial(10, 10 / (10 + mu)).astype(np.float32))
    groups = np.repeat(["gateway", "A_flank", "B_flank"], [n_gw, n_fl, n_fl])
    batch = np.where(np.arange(n) % 2 == 0, "lib1", "lib2")
    S = rng.normal(size=n)
    G2M = rng.normal(size=n)
    genes = np.array([f"g{j}" for j in range(G)])
    r = nested_cv(X, groups, genes, lambda local: (S[local], G2M[local]), batch=batch, seed=0, record=True)
    assert r["auroc"] > 0.9
    assert r["n_pos"] == n_gw and len(r["folds"]) == 5
    picked = set(r["folds"][0]["genes_bell"])
    assert len(picked & {f"g{j}" for j in range(5)}) >= 4
