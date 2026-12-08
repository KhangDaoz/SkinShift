"""Group-aware stratified splits: every image of a group lands in one part."""

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def _take_fold(
    labels: np.ndarray, groups: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into (rest, part) with part about `fraction` of the rows."""
    n_splits = max(2, round(1 / fraction))
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, part = next(folds.split(np.zeros(len(labels)), labels, groups))
    return rest, part


def group_split(
    labels: Sequence[str],
    groups: Sequence[str],
    names: Sequence[str],
    fractions: Sequence[float],
    seed: int,
) -> np.ndarray:
    """Assign each row a part name. The first name takes what remains after the others.

    Parts after the first are carved out in order, each as a fraction of the full data.
    """
    if len(names) != len(fractions) or abs(sum(fractions) - 1) > 1e-6:
        raise ValueError("names and fractions must match and fractions must sum to 1.")
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    assigned = np.full(len(labels), names[0], dtype=object)
    remaining = np.arange(len(labels))
    left = 1.0
    for offset, (name, fraction) in enumerate(zip(names[1:], fractions[1:], strict=True)):
        rest, part = _take_fold(
            labels[remaining], groups[remaining], fraction / left, seed + offset
        )
        assigned[remaining[part]] = name
        remaining = remaining[rest]
        left -= fraction
    return assigned


def group_folds(
    labels: Sequence[str], groups: Sequence[str], n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified group k-fold indices for cross-validation."""
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(folds.split(np.zeros(len(labels)), np.asarray(labels), np.asarray(groups)))
