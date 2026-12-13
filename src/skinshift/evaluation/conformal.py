"""Split conformal prediction with LAC and APS scores, plus Mondrian thresholds (ADR 0005)."""

import math

import numpy as np


def scores(proba: np.ndarray, kind: str) -> np.ndarray:
    """Non-conformity score of every label for every row, shape (n, K).

    LAC: 1 - p_y. APS: total probability of labels at least as likely as y (no randomisation).
    """
    if kind == "lac":
        return 1.0 - proba
    if kind == "aps":
        # For label y: sum of p_j over j with p_j >= p_y.
        return (proba[:, None, :] * (proba[:, None, :] >= proba[:, :, None])).sum(axis=2)
    raise ValueError(f"Unknown score {kind!r}.")


def quantile(values: np.ndarray, alpha: float) -> float:
    """Conformal threshold: the ceil((n+1)(1-alpha))/n empirical quantile; inf if n too small."""
    n = len(values)
    rank = math.ceil((n + 1) * (1 - alpha))
    if n == 0 or rank > n:
        return math.inf
    return float(np.sort(values)[rank - 1])


def calibrate(
    proba: np.ndarray, y: np.ndarray, alpha: float, kind: str, mondrian: bool = False
) -> np.ndarray:
    """Threshold per class (all equal unless Mondrian)."""
    s = scores(proba, kind)[np.arange(len(y)), y]
    k = proba.shape[1]
    if not mondrian:
        return np.full(k, quantile(s, alpha))
    return np.array([quantile(s[y == c], alpha) for c in range(k)])


def predict_sets(proba: np.ndarray, thresholds: np.ndarray, kind: str) -> np.ndarray:
    """Boolean matrix: label j is in the set of row i."""
    return scores(proba, kind) <= thresholds[None, :]


def evaluate_sets(sets: np.ndarray, y: np.ndarray, class_names: tuple[str, ...]) -> dict:
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    out = {
        "coverage": float(covered.mean()),
        "avg_set_size": float(size.mean()),
        "empty_rate": float((size == 0).mean()),
        "singleton_rate": float((size == 1).mean()),
    }
    for c, name in enumerate(class_names):
        mask = y == c
        out[f"coverage/{name}"] = float(covered[mask].mean()) if mask.any() else float("nan")
        out[f"set_size/{name}"] = float(size[mask].mean()) if mask.any() else float("nan")
    return out
