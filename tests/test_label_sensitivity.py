"""Label-sensitivity runs of the interface test: number and kind of runs, Jaccard range, and
perturbations confined to the boundary zone."""

import numpy as np

from conftest import two_state_bridge
from gateway import label_sensitivity as ls


def test_label_sensitivity_runs_on_any_representation():
    Z, labels, _ = two_state_bridge(seed=4)
    runs = ls.label_sensitivity(Z, labels, "A", "B", levels=(0.05, 0.2), seeds=(0, 1), leiden=None, n_jobs=1)
    assert len(runs) == 1 + 2 * 2 * 3
    ref = runs[runs.perturbation == "none"].iloc[0]
    assert ref.passed and ref.jaccard == 1.0 and ref.n_gateway > 0
    assert runs.jaccard.between(0, 1).all()
    assert set(runs.perturbation) == {"none", "flip", "majority", "ranked_flip"}
    summ = ls.summarize(runs)
    assert set(summ.columns) >= {"pass_rate", "median_jaccard"} and len(summ) == 1 + 2 * 3


def test_perturbations_touch_only_the_boundary_zone():
    Z, labels, _ = two_state_bridge(seed=5)
    from gateway import gate1

    idx, _ = gate1.knn_graph(Z, k=30, n_jobs=1)
    omega, c_a, c_b, s0 = ls.boundary_zone(idx, labels, "A", "B")
    sel = ls.select_uniform(omega, 0.2, np.random.default_rng(0))
    flipped = ls.flip(labels, sel, "A", "B")
    changed = np.flatnonzero(flipped != labels)
    assert set(changed) <= set(omega) and changed.size == sel.size
    maj = ls.majority(labels, sel, c_a, c_b, "A", "B")
    assert set(np.flatnonzero(maj != labels)) <= set(sel)
