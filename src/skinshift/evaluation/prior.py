"""Prior shift adjustment of predicted probabilities (Saerens et al., 2002; ADR 0005)."""

import numpy as np


def class_prior(y: np.ndarray, n_classes: int, smoothing: float = 0.0) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(float) + smoothing
    return counts / counts.sum()


def adjust(proba: np.ndarray, source_prior: np.ndarray, target_prior: np.ndarray) -> np.ndarray:
    """Multiply by target/source prior per class and renormalise each row."""
    ratio = np.divide(
        target_prior, source_prior, out=np.zeros_like(target_prior), where=source_prior > 0
    )
    adjusted = proba * ratio[None, :]
    total = adjusted.sum(axis=1, keepdims=True)
    return np.divide(
        adjusted, total, out=np.full_like(adjusted, 1 / proba.shape[1]), where=total > 0
    )
