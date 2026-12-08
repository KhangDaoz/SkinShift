import numpy as np

from skinshift.evaluation.metrics import (
    bootstrap_difference,
    bootstrap_metrics,
    classification_metrics,
    group_bootstrap_indices,
)


def test_balanced_accuracy_averages_present_classes():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 0, 0])
    metrics = classification_metrics(y_true, y_pred)
    assert np.isclose(metrics["balanced_accuracy"], (1.0 + 0.5 + 0.0) / 3)
    assert np.isnan(metrics["recall/MEL"])
    assert np.isclose(metrics["accuracy"], 3 / 6)


def test_group_bootstrap_keeps_groups_whole():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    for indices in group_bootstrap_indices(groups, n_boot=20, seed=0):
        picked = groups[indices]
        for name, size in (("a", 2), ("c", 3)):
            assert np.sum(picked == name) % size == 0


def test_bootstrap_interval_contains_point_and_difference_of_equal_models_is_zero():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 5, 300)
    y_pred = np.where(rng.random(300) < 0.7, y_true, rng.integers(0, 5, 300))
    groups = np.arange(300) // 3
    result = bootstrap_metrics(y_true, y_pred, groups, n_boot=200, seed=1)
    ba = result["balanced_accuracy"]
    assert ba["ci_low"] <= ba["value"] <= ba["ci_high"]
    diff = bootstrap_difference(y_true, y_pred, y_pred, groups, n_boot=50, seed=1)
    assert diff["balanced_accuracy"]["ci_low"] == diff["balanced_accuracy"]["ci_high"] == 0
