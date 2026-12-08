import numpy as np

from skinshift.data.labels import CLASSES, HAM_TO_COMMON, PAD_TO_COMMON
from skinshift.data.splits import group_split


def test_label_maps_cover_the_five_shared_classes():
    assert set(HAM_TO_COMMON.values()) == set(CLASSES)
    assert set(PAD_TO_COMMON.values()) == set(CLASSES)


def test_group_split_keeps_each_group_in_one_part_and_respects_fractions():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(600), rng.integers(1, 4, 600))
    labels = np.array(CLASSES)[groups % 5]
    parts = group_split(labels, groups, ["train", "val", "test"], [0.7, 0.15, 0.15], seed=0)
    for group in np.unique(groups):
        assert len(set(parts[groups == group])) == 1
    shares = {name: np.mean(parts == name) for name in ("train", "val", "test")}
    assert abs(shares["test"] - 0.15) < 0.04
    assert abs(shares["val"] - 0.15) < 0.04
