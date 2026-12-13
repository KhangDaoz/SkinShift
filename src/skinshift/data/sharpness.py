"""Image sharpness as variance of the 4-neighbour Laplacian (ADR 0006)."""

from pathlib import Path

import cv2
import numpy as np


def laplacian_variance(path: Path, width: int = 512) -> float:
    """Variance of the Laplacian on the grayscale image resized to a fixed width."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise OSError(f"Cannot read image {path}.")
    height = max(1, round(gray.shape[0] * width / gray.shape[1]))
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F, ksize=1).var())
