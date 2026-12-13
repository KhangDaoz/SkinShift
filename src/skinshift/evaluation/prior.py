"""Prior shift adjustment (Saerens et al., 2002; ADR 0005)."""

import numpy as np


def smoothed_prior(labels: np.ndarray, n_classes: int, smoothing: float = 1.0) -> np.ndarray:
    counts = np.bincount(labels, minlength=n_classes).astype(float) + smoothing
    return counts / counts.sum()


def adjust(proba: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Multiply by target/source class priors and renormalise each row."""
    adjusted = proba * (np.asarray(target) / np.asarray(source))
    return adjusted / adjusted.sum(1, keepdims=True)
