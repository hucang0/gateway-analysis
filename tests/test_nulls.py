"""Specificity nulls: depth-matched pseudo-boundaries, boundary-level p-value (with early stopping),
BH across boundaries, label permutation within strata, and remote sets."""

import numpy as np
import pandas as pd

from gateway import nulls


def test_pseudo_boundaries_shape_and_depth_matching():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(800, 10))
    lib = np.exp(rng.normal(8, 0.3, 800))
    pops = {"A": np.arange(400), "B": np.arange(400, 800)}
    target = float(np.median(lib))
    pbs, info = nulls.hyperplane_pseudo_boundaries(Z, pops, 30, 20, lib_size=lib, target_median_lib=target, seed=1, max_flank=100)
    assert info["n_accepted"] == 20
    for pb in pbs:
        assert pb.contact.size == 30
        assert abs(np.median(lib[pb.contact]) / target - 1) <= 0.2
        assert not set(pb.contact) & set(pb.flank_a) and not set(pb.contact) & set(pb.flank_b)
        assert pb.flank_a.size <= 100 and pb.flank_b.size <= 100
        pop = pops[pb.population]
        assert np.isin(pb.contact, pop).all() and np.isin(pb.flank_a, pop).all()
        g = pb.groups(800)
        assert (g == "gateway").sum() == 30


def test_boundary_test_p_value():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(600, 5))
    lib = np.ones(600)
    pops = {"A": np.arange(600)}
    res = nulls.boundary_test(10, lambda pbs: [5] * len(pbs), Z, pops, 20, lib, 1.0, n_null=99, seed=0)
    assert res["n_null"] == 99 and np.isclose(res["p_boundary"], 1 / 100)
    res = nulls.boundary_test(10, lambda pbs: [12] * len(pbs), Z, pops, 20, lib, 1.0, n_null=99, seed=0, stop_exceed=10)
    assert res["stopped_early"] and res["p_boundary"] > 0.05
    assert nulls.boundary_test(0, None, Z, pops, 20, lib, 1.0)["p_boundary"] == 1.0


def test_adjust_boundaries_missing_budget_enters_with_p_one():
    t = pd.DataFrame({"p_boundary": [0.001, 0.001, 0.5], "full_budget": [True, False, True], "n_genes_pass": [3, 3, 0]})
    a = nulls.adjust_boundaries(t)
    assert a["p_family"].tolist() == [0.001, 1.0, 0.5]
    assert a["program"].tolist() == [True, False, False]


def test_permute_labels_within_strata_keeps_counts():
    lab = np.array(["A", "B", "C"] * 20)
    st = np.repeat([0, 1], 30)
    p = nulls.permute_labels_within(lab, st, among=("A", "B"), seed=0)
    assert (p[lab == "C"] == "C").all()
    for s in (0, 1):
        assert sorted(p[st == s]) == sorted(lab[st == s])


def test_remote_sets_have_zero_score():
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(300, 4))
    s0 = np.zeros(300)
    s0[:50] = 0.2
    sets = nulls.remote_sets(Z, s0, np.arange(300), 20, 5, seed=0)
    assert len(sets) == 5 and all((s0[s] == 0).all() and s.size == 20 for s in sets)
