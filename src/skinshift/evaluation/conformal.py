"""Split conformal prediction: LAC, APS and Mondrian (class-conditional) thresholds (ADR 0005)."""

import math

import numpy as np


def label_scores(proba: np.ndarray, kind: str) -> np.ndarray:
    """Non-conformity score of every (sample, label) pair.

    LAC: 1 - p_k. APS: sum of probabilities of labels at least as likely as k.
    """
    if kind == "lac":
        return 1.0 - proba
    if kind == "aps":
        order = np.argsort(-proba, axis=1, kind="stable")
        sorted_p = np.take_along_axis(proba, order, axis=1)
        cumulative = np.cumsum(sorted_p, axis=1)
        # Ties share the largest cumulative value, so tied labels enter the set together.
        scores = np.empty_like(proba)
        for i in range(proba.shape[0]):
            for rank in range(proba.shape[1] - 1, -1, -1):
                k = order[i, rank]
                tied = sorted_p[i] == sorted_p[i, rank]
                scores[i, k] = cumulative[i, np.flatnonzero(tied).max()]
        return scores
    raise ValueError(f"Unknown score {kind!r}; use 'lac' or 'aps'")


def true_label_scores(proba: np.ndarray, y: np.ndarray, kind: str) -> np.ndarray:
    return label_scores(proba, kind)[np.arange(len(y)), y]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Empirical quantile at level ceil((n+1)(1-alpha))/n; +inf when n is too small."""
    n = len(scores)
    if n == 0:
        return math.inf
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return math.inf
    return float(np.sort(scores)[rank - 1])


def mondrian_quantiles(
    scores: np.ndarray, y: np.ndarray, alpha: float, n_classes: int
) -> np.ndarray:
    """One threshold per class from the calibration samples of that class."""
    return np.array([conformal_quantile(scores[y == c], alpha) for c in range(n_classes)])


def prediction_sets(proba: np.ndarray, threshold: float | np.ndarray, kind: str) -> np.ndarray:
    """Boolean (n, K) membership. `threshold` is a scalar or one value per class."""
    return label_scores(proba, kind) <= np.asarray(threshold)


def set_metrics(
    sets: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None, classes=None
) -> dict[str, float]:
    """Coverage, mean set size and the share of empty and singleton sets; per-class coverage."""
    w = np.ones(len(y)) if weights is None else weights
    covered = sets[np.arange(len(y)), y].astype(float)
    size = sets.sum(1)
    total = w.sum()
    out = {
        "coverage": float((w * covered).sum() / total),
        "set_size": float((w * size).sum() / total),
        "empty": float((w * (size == 0)).sum() / total),
        "singleton": float((w * (size == 1)).sum() / total),
    }
    for c, name in enumerate(classes or range(sets.shape[1])):
        mask = y == c
        denom = w[mask].sum()
        out[f"coverage_{name}"] = (
            float((w[mask] * covered[mask]).sum() / denom) if denom else np.nan
        )
    return out
