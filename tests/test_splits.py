import numpy as np
import pandas as pd

from skinshift.data.splits import check_groups_disjoint, group_subsample, split_by_folds


def _toy(n_groups: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 4, n_groups)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], sizes)
    labels = np.repeat(rng.integers(0, 5, n_groups), sizes)
    return labels, groups


def test_split_keeps_groups_together_and_ratios():
    labels, groups = _toy()
    parts = split_by_folds(labels, groups, {"train": 14, "val": 3, "test": 3}, seed=2026)
    frame = pd.DataFrame({"group": groups, "split": parts})
    check_groups_disjoint(frame)
    share = frame["split"].value_counts(normalize=True)
    assert abs(share["train"] - 0.70) < 0.05
    assert abs(share["val"] - 0.15) < 0.05


def test_split_is_reproducible():
    labels, groups = _toy()
    a = split_by_folds(labels, groups, {"train": 12, "calib": 4, "test": 4}, seed=2026)
    b = split_by_folds(labels, groups, {"train": 12, "calib": 4, "test": 4}, seed=2026)
    assert (a == b).all()


def test_check_groups_disjoint_detects_leak():
    frame = pd.DataFrame({"group": ["a", "a", "b"], "split": ["train", "test", "train"]})
    try:
        check_groups_disjoint(frame)
    except ValueError:
        return
    raise AssertionError("leak not detected")


def test_group_subsample_keeps_whole_groups_and_every_class():
    labels, groups = _toy()
    keep = group_subsample(labels, groups, 0.1, seed=1)
    kept_groups = set(groups[keep])
    assert set(np.flatnonzero(np.isin(groups, list(kept_groups)))) == set(keep)
    assert set(labels[keep]) == set(labels)
