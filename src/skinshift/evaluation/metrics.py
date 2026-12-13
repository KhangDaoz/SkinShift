"""Classification metrics with group bootstrap confidence intervals."""

from collections.abc import Callable

import numpy as np

from skinshift.data.common import CLASSES

N_CLASSES = len(CLASSES)


def confusion(y: np.ndarray, pred: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted confusion matrix, rows = true class, columns = predicted class."""
    w = np.ones(len(y)) if weights is None else weights
    flat = np.bincount(y * N_CLASSES + pred, weights=w, minlength=N_CLASSES * N_CLASSES)
    return flat.reshape(N_CLASSES, N_CLASSES)


def from_confusion(cm: np.ndarray) -> dict[str, float]:
    """Balanced accuracy, macro-F1, accuracy and per-class recall.

    Balanced accuracy and macro-F1 average over the classes present in the true labels.
    """
    support = cm.sum(1)
    predicted = cm.sum(0)
    tp = np.diag(cm)
    present = support > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(present, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(present, np.nan_to_num(2 * precision * recall / (precision + recall)), np.nan)
    out = {
        "balanced_accuracy": float(np.nanmean(recall)),
        "macro_f1": float(np.nanmean(f1)),
        "accuracy": float(tp.sum() / cm.sum()),
    }
    for c, name in enumerate(CLASSES):
        out[f"recall_{name}"] = float(recall[c])
    return out


def classification_metrics(
    y: np.ndarray, pred: np.ndarray, weights: np.ndarray | None = None
) -> dict[str, float]:
    return from_confusion(confusion(y, pred, weights))


def group_bootstrap_weights(groups: np.ndarray, n_boot: int, seed: int):
    """Yield per-sample weights: whole groups resampled with replacement."""
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = inverse.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        yield counts[inverse].astype(float)


def bootstrap(
    statistic: Callable[[np.ndarray], dict[str, float]],
    groups: np.ndarray,
    n_boot: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Point estimate and percentile CI of every value `statistic(weights)` returns."""
    point = statistic(np.ones(len(groups)))
    draws = {k: [] for k in point}
    for weights in group_bootstrap_weights(groups, n_boot, seed):
        values = statistic(weights)
        for k in point:
            draws[k].append(values[k])
    tail = (1 - level) / 2 * 100
    out = {}
    for k, v in point.items():
        arr = np.asarray(draws[k], dtype=float)
        arr = arr[np.isfinite(arr)]
        low, high = np.percentile(arr, [tail, 100 - tail]) if len(arr) else (np.nan, np.nan)
        out[k] = {"value": v, "ci_low": float(low), "ci_high": float(high), "n_boot": len(arr)}
    return out


def evaluate(
    y: np.ndarray, pred: np.ndarray, groups: np.ndarray, n_boot: int, seed: int
) -> dict[str, dict[str, float]]:
    """Metrics of one model with 95% group bootstrap CIs."""
    return bootstrap(lambda w: classification_metrics(y, pred, w), groups, n_boot, seed)


def compare(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Paired difference a - b on the same samples, with a group bootstrap CI."""

    def diff(w: np.ndarray) -> dict[str, float]:
        a = classification_metrics(y, pred_a, w)
        b = classification_metrics(y, pred_b, w)
        return {k: a[k] - b[k] for k in a}

    return bootstrap(diff, groups, n_boot, seed)


def subgroup_metrics(
    y: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    subgroup: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict]:
    """Metrics per subgroup value, with sample and class counts for context."""
    out = {}
    for value in sorted(set(subgroup.tolist()), key=str):
        mask = subgroup == value
        out[str(value)] = {
            "n": int(mask.sum()),
            "n_groups": int(len(set(groups[mask].tolist()))),
            "class_counts": {c: int((y[mask] == i).sum()) for i, c in enumerate(CLASSES)},
            "metrics": evaluate(y[mask], pred[mask], groups[mask], n_boot, seed),
        }
    return out
