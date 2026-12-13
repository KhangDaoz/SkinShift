"""Group-aware stratified splits (ADR 0001)."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_splits(
    frame: pd.DataFrame,
    parts: dict[str, int],
    seed: int,
    n_folds: int = 20,
) -> np.ndarray:
    """Split rows into named parts by gathering StratifiedGroupKFold folds.

    `parts` maps a part name to its number of folds, e.g. {"train": 14, "val": 3, "test": 3}.
    Every group (lesion or patient) lands in exactly one part.
    """
    if sum(parts.values()) != n_folds:
        raise ValueError(f"Fold counts {parts} must add up to n_folds={n_folds}.")
    folds = group_folds(frame, n_folds, seed)
    names = np.empty(len(frame), dtype=object)
    start = 0
    for name, count in parts.items():
        names[(folds >= start) & (folds < start + count)] = name
        start += count
    return names


def group_folds(frame: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Fold index per row from StratifiedGroupKFold on `label` and `group`."""
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(frame), -1)
    for fold, (_, test_idx) in enumerate(splitter.split(frame, frame["label"], frame["group"])):
        folds[test_idx] = fold
    return folds
