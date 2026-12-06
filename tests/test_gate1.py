"""Interface test and localization test on synthetic representations: locked thresholds, kNN
without the query cell, an interface found on a bridge between two blobs, no interface for shuffled
labels or disconnected states, the third-state flag, and a localized bridge."""

import numpy as np

from conftest import two_state_bridge
from gateway import gate1, localization
from gateway.config import locked_profile


def test_locked_profile_values():
    p = gate1.Gate1Params.locked()
    assert (p.k, p.m, p.J_min, p.rho_min, p.n_min, p.assort_alpha, p.third_frac, p.n_perm, p.perm_quantile) == \
        (30, 3, 0.5, 0.6, 5, 0.01, 0.2, 200, 0.99)
    prof = locked_profile()
    assert prof["gate2"]["offset"] == "tmm_groups" and prof["split"]["epsilon"] == 0.5 and prof["bmi"]["tau_umi"] == 2


def test_knn_excludes_self():
    Z, _, _ = two_state_bridge(n_a=50, n_b=50, n_bridge=5)
    idx, dist = gate1.knn_graph(Z, k=10, n_jobs=1)
    assert idx.shape == (105, 10)
    assert not (idx == np.arange(105)[:, None]).any()
    assert (np.diff(dist, axis=1) >= -1e-6).all()


def test_interface_detected_on_bridge(bridge_data):
    Z, labels, is_bridge = bridge_data
    r = gate1.gate1(labels, "A", "B", Z=Z, n_jobs=1)
    assert r.coherence_pass and r.passed
    assert r.n_gateway > 0
    # gateway cells sit on the bridge and at its ends: mostly bridge cells
    assert is_bridge[r.gateway_cells].mean() > 0.5
    assert r.s0 is not None and r.s is not None and r.s0.shape == labels.shape


def test_shuffled_labels_fail_coherence(bridge_data):
    Z, labels, _ = bridge_data
    rng = np.random.default_rng(1)
    r = gate1.gate1(rng.permutation(labels), "A", "B", Z=Z, n_jobs=1)
    assert abs(r.coherence["J"]) < 0.1
    assert not r.coherence_pass and not r.passed and r.n_gateway == 0


def test_disconnected_states_have_no_contact():
    rng = np.random.default_rng(2)
    Z = np.vstack([rng.normal(0, 1, (300, 5)), rng.normal(30, 1, (300, 5))]).astype(np.float32)
    labels = np.array(["A"] * 300 + ["B"] * 300)
    r = gate1.gate1(labels, "A", "B", Z=Z, n_jobs=1)
    assert r.coherence_pass and not r.passed and r.n_contact == 0


def test_third_state_flag():
    Z, labels, is_bridge = two_state_bridge(seed=3)
    lab = labels.copy().astype(object)
    lab[is_bridge] = "M"  # the bridge is annotated as a third state
    r = gate1.gate1(lab.astype(str), "A", "B", Z=Z, n_jobs=1)
    if r.passed:
        assert r.flagged
        assert r.components_table()["frac_third"].max() > 0.2


def test_contact_admits_any_label():
    c_a = np.array([3, 5, 0, 3])
    c_b = np.array([3, 2, 9, 4])
    assert gate1.contact_mask(c_a, c_b, 3).tolist() == [True, False, False, True]
    assert np.allclose(gate1.gateway_score(c_a, c_b, 30), np.minimum(c_a, c_b) / 30)


def test_localization_bridge_is_localized(bridge_data):
    Z, labels, _ = bridge_data
    idx, _ = gate1.knn_graph(Z, k=30, n_jobs=1)
    res = localization.localization_test(idx, labels, "A", "B", n_perm=99, seed=0)
    assert res["n_subclusters"] >= 10
    assert res["contact_ratio"] < res["null_q50"]
    tab = localization.adjust([res])
    assert {"q", "localized", "term"} <= set(tab.columns)
