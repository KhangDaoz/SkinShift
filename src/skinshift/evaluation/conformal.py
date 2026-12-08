"""Split conformal prediction with LAC and APS scores, optionally per class (Mondrian)."""

import numpy as np

SCORES = ("lac", "aps")


def _class_scores(probs: np.ndarray, score: str) -> np.ndarray:
    """Nonconformity score of every candidate label, shape (n, K)."""
    if score == "lac":
        return 1.0 - probs
    if score == "aps":
        # Mass of all labels at least as probable as the candidate, candidate included.
        order = np.argsort(-probs, axis=1)
        sorted_probs = np.take_along_axis(probs, order, axis=1)
        cumulative = np.cumsum(sorted_probs, axis=1)
        scores = np.empty_like(probs)
        np.put_along_axis(scores, order, cumulative, axis=1)
        return scores
    raise ValueError(f"Unknown conformal score: {score!r}")


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))/n empirical quantile; +inf when n is too small."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


def calibrate(
    probs: np.ndarray, labels: np.ndarray, alpha: float, score: str, mondrian: bool = False
) -> np.ndarray:
    """One threshold per class. Without Mondrian all classes share the same threshold."""
    true_scores = _class_scores(probs, score)[np.arange(len(labels)), labels]
    n_classes = probs.shape[1]
    if not mondrian:
        return np.full(n_classes, conformal_quantile(true_scores, alpha))
    return np.array([conformal_quantile(true_scores[labels == k], alpha) for k in range(n_classes)])


def predict_sets(probs: np.ndarray, thresholds: np.ndarray, score: str) -> np.ndarray:
    """Boolean matrix (n, K): label k is in the set when its score is within its threshold."""
    return _class_scores(probs, score) <= thresholds[None, :]


def set_statistics(sets: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Coverage, average size and the share of empty and multi-label sets."""
    covered = sets[np.arange(len(labels)), labels]
    sizes = sets.sum(axis=1)
    return {
        "coverage": float(covered.mean()),
        "avg_set_size": float(sizes.mean()),
        "empty_rate": float(np.mean(sizes == 0)),
        "multi_label_rate": float(np.mean(sizes >= 2)),
    }


def class_coverage(sets: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Coverage among rows of each true class; NaN for an absent class."""
    covered = sets[np.arange(len(labels)), labels]
    return np.array(
        [covered[labels == k].mean() if np.any(labels == k) else np.nan for k in range(n_classes)]
    )
