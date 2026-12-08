"""Classification metrics with group bootstrap confidence intervals."""

from collections.abc import Callable, Mapping

import numpy as np

from skinshift.data.labels import CLASSES


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Recall of each class; NaN for a class absent from y_true."""
    recall = np.full(n_classes, np.nan)
    for k in range(n_classes):
        mask = y_true == k
        if mask.any():
            recall[k] = float(np.mean(y_pred[mask] == k))
    return recall


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """F1 of each class; NaN for a class absent from y_true."""
    f1 = np.full(n_classes, np.nan)
    for k in range(n_classes):
        support = np.sum(y_true == k)
        if support == 0:
            continue
        true_pos = np.sum((y_true == k) & (y_pred == k))
        predicted = np.sum(y_pred == k)
        f1[k] = 2 * true_pos / (support + predicted)
    return f1


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...] = CLASSES
) -> dict[str, float]:
    """Balanced accuracy, macro-F1, accuracy and per-class recall.

    Balanced accuracy and macro-F1 average over the classes present in y_true, so a
    bootstrap sample that misses a rare class still yields a value.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recall = per_class_recall(y_true, y_pred, len(classes))
    f1 = per_class_f1(y_true, y_pred, len(classes))
    result = {
        "balanced_accuracy": float(np.nanmean(recall)),
        "macro_f1": float(np.nanmean(f1)),
        "accuracy": float(np.mean(y_true == y_pred)),
    }
    for name, value in zip(classes, recall, strict=True):
        result[f"recall/{name}"] = float(value)
    return result


def group_bootstrap_indices(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Row indices for each bootstrap sample, resampling whole groups with replacement."""
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    samples = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(unique), len(unique))
        samples.append(np.concatenate([members[g] for g in picked]))
    return samples


def summarize(point: float, draws: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Point estimate with a percentile interval from bootstrap draws."""
    draws = draws[~np.isnan(draws)]
    tail = (1 - level) / 2 * 100
    if len(draws) == 0:
        return {"value": point, "ci_low": float("nan"), "ci_high": float("nan")}
    low, high = np.percentile(draws, [tail, 100 - tail])
    return {"value": float(point), "ci_low": float(low), "ci_high": float(high)}


def bootstrap(
    statistic: Callable[[np.ndarray], Mapping[str, float]],
    n_rows: int,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Run `statistic(indices)` on all rows and on group bootstrap samples.

    `statistic` returns named values; each gets its own 95% interval. Paired comparisons
    work by returning a difference computed on the same indices.
    """
    point = statistic(np.arange(n_rows))
    draws = {key: [] for key in point}
    for indices in group_bootstrap_indices(groups, n_boot, seed):
        values = statistic(indices)
        for key in point:
            draws[key].append(values[key])
    return {key: summarize(point[key], np.asarray(draws[key], float)) for key in point}


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """classification_metrics with a group bootstrap interval for each value."""
    return bootstrap(
        lambda idx: classification_metrics(y_true[idx], y_pred[idx]),
        len(y_true),
        groups,
        n_boot,
        seed,
    )


def bootstrap_difference(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Paired interval for metric(a) - metric(b) on the same test rows."""

    def difference(idx: np.ndarray) -> dict[str, float]:
        a = classification_metrics(y_true[idx], pred_a[idx])
        b = classification_metrics(y_true[idx], pred_b[idx])
        return {key: a[key] - b[key] for key in a}

    return bootstrap(difference, len(y_true), groups, n_boot, seed)
