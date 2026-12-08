"""Correct predicted probabilities for a change in class frequencies (label shift)."""

import numpy as np


def class_prior(labels: np.ndarray, n_classes: int, smoothing: float = 1.0) -> np.ndarray:
    """Class frequencies with additive smoothing so no class gets zero prior."""
    counts = np.bincount(labels, minlength=n_classes).astype(float) + smoothing
    return counts / counts.sum()


def adjust_to_prior(
    probs: np.ndarray, source_prior: np.ndarray, target_prior: np.ndarray
) -> np.ndarray:
    """Bayes-rule reweighting p_t(y|x) proportional to p_s(y|x) * pi_t(y) / pi_s(y).

    Valid when p(x|y) stays the same between domains (Saerens et al., 2002). Under image
    shift it only removes the part of the error caused by different class frequencies.
    """
    weighted = probs * (target_prior / source_prior)[None, :]
    return weighted / weighted.sum(axis=1, keepdims=True)
