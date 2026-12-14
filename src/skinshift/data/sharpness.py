"""Image sharpness as the variance of the Laplacian (ADR 0006)."""

import cv2
import numpy as np


def laplacian_variance(path: str, width: int = 512) -> float:
    """Variance of the 4-neighbour Laplacian on the grey image resized to `width` pixels."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Cannot read image {path}")
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    interpolation = cv2.INTER_AREA if image.shape[1] > width else cv2.INTER_CUBIC
    image = cv2.resize(image, (width, height), interpolation=interpolation)
    return float(cv2.Laplacian(image.astype(np.float64), cv2.CV_64F, ksize=1).var())


def thresholds(train_values: np.ndarray) -> dict:
    """Median and tertile cut points, fitted on the PAD-UFES-20 train split only."""
    q1, median, q2 = np.quantile(train_values, [1 / 3, 0.5, 2 / 3])
    return {"median": float(median), "tertiles": [float(q1), float(q2)]}


def sharpness_groups(values: np.ndarray, cuts: dict) -> tuple[np.ndarray, np.ndarray]:
    """(sharp/blurry by median, low/mid/high by tertile) labels."""
    group = np.where(values >= cuts["median"], "sharp", "blurry")
    low, high = cuts["tertiles"]
    tertile = np.where(values < low, "low", np.where(values < high, "mid", "high"))
    return group, tertile
