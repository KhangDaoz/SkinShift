"""Group-aware stratified splits (ADR 0001)."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def assign_folds(labels: np.ndarray, groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold index per sample from a shuffled StratifiedGroupKFold."""
    folds = np.full(len(labels), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        folds[test_idx] = fold
    return folds


def split_by_folds(
    labels: np.ndarray, groups: np.ndarray, parts: dict[str, int], seed: int
) -> np.ndarray:
    """Split into named parts by gathering `sum(parts.values())` folds in order.

    `parts` maps a part name to its number of folds, e.g. {"train": 14, "val": 3, "test": 3}.
    """
    n_folds = sum(parts.values())
    folds = assign_folds(labels, groups, n_folds, seed)
    names = np.empty(len(labels), dtype=object)
    start = 0
    for name, count in parts.items():
        names[(folds >= start) & (folds < start + count)] = name
        start += count
    return names


def check_groups_disjoint(frame: pd.DataFrame, part_col: str = "split") -> None:
    """Raise if any group has samples in more than one part."""
    parts_per_group = frame.groupby("group")[part_col].nunique()
    leaked = parts_per_group[parts_per_group > 1]
    if len(leaked):
        raise ValueError(f"{len(leaked)} groups span several parts, e.g. {leaked.index[0]}")


def group_holdout(groups: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices (fit, holdout) with whole groups held out, used for early stopping."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    fit_idx, hold_idx = next(splitter.split(np.zeros(len(groups)), groups=groups))
    return fit_idx, hold_idx


def group_subsample(
    labels: np.ndarray, groups: np.ndarray, fraction: float, seed: int
) -> np.ndarray:
    """Indices of a class-stratified subsample of whole groups (for learning curves)."""
    if fraction >= 1:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"label": labels, "group": groups})
    first = frame.groupby("group")["label"].first()
    keep = []
    for _, members in first.groupby(first):
        chosen = rng.permutation(members.index.to_numpy())
        keep.extend(chosen[: max(1, round(fraction * len(chosen)))])
    return np.flatnonzero(frame["group"].isin(set(keep)).to_numpy())
