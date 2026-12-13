"""Classification metrics with group bootstrap confidence intervals."""

import numpy as np

from skinshift.data.common import CLASSES

N_CLASSES = len(CLASSES)


def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Rows are true classes, columns predicted classes."""
    return np.bincount(y * n_classes + pred, minlength=n_classes**2).reshape(n_classes, n_classes)


def from_confusion(cm: np.ndarray) -> dict[str, float]:
    """Balanced accuracy, macro-F1 and accuracy over the classes present in y.

    Per-class recall is NaN for a class with no true samples.
    """
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm).astype(float)
    present = support > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(present, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(present, 2 * tp / (support + predicted), np.nan)
    out = {
        "balanced_accuracy": float(np.nanmean(recall)),
        "macro_f1": float(np.nanmean(f1)),
        "accuracy": float(tp.sum() / cm.sum()),
    }
    for i, name in enumerate(CLASSES):
        out[f"recall/{name}"] = float(recall[i])
        out[f"precision/{name}"] = float(precision[i]) if present[i] else float("nan")
    return out


def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return from_confusion(confusion(y, pred))


def group_index(groups: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.cumsum(np.bincount(inverse))
    return np.split(order, bounds[:-1])


def bootstrap_metrics(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
    level: float = 0.95,
    contrasts: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Point estimates and percentile CIs from resampling whole groups (patients, lesions).

    `preds` maps a model name to its predicted labels on the same rows. `contrasts` maps a name
    to weights over models, e.g. {"a - b": {"a": 1, "b": -1}}; its CI is computed on the same
    resamples, so it accounts for the pairing of models on one test set.
    """
    members = group_index(groups)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[dict]] = {name: [] for name in preds}
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[i] for i in pick])
        for name, pred in preds.items():
            draws[name].append(from_confusion(confusion(y[idx], pred[idx])))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    result: dict = {"n_images": int(len(y)), "n_groups": len(members), "n_boot": n_boot}
    models = {}
    for name, pred in preds.items():
        point = point_metrics(y, pred)
        models[name] = {
            key: _interval(point[key], [d[key] for d in draws[name]], lo, hi) for key in point
        }
    result["models"] = models
    result["contrasts"] = {}
    for cname, weights in (contrasts or {}).items():
        points = {m: point_metrics(y, preds[m]) for m in weights}
        keys = points[next(iter(weights))].keys()
        result["contrasts"][cname] = {
            key: _interval(
                sum(w * points[m][key] for m, w in weights.items()),
                [sum(w * draws[m][b][key] for m, w in weights.items()) for b in range(n_boot)],
                lo,
                hi,
            )
            for key in keys
        }
    return result


def _interval(point: float, samples: list[float], lo: float, hi: float) -> dict:
    values = np.asarray(samples, dtype=float)
    values = values[np.isfinite(values)]
    if not np.isfinite(point) or len(values) == 0:
        return {"value": point, "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "value": float(point),
        "ci_low": float(np.percentile(values, lo)),
        "ci_high": float(np.percentile(values, hi)),
    }
