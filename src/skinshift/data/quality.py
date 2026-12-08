"""Image quality measures used to define sharp and blurry subgroups."""

from pathlib import Path

import numpy as np
from PIL import Image


def sharpness(path: Path, size: int = 512) -> float:
    """Variance of the 4-neighbour Laplacian on a grayscale copy resized to `size` px wide.

    Resizing to one width makes scores comparable across cameras and resolutions.
    Higher means sharper.
    """
    with Image.open(path) as image:
        gray = image.convert("L")
        height = max(1, round(gray.height * size / gray.width))
        gray = gray.resize((size, height), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32)
    laplacian = (
        pixels[:-2, 1:-1]
        + pixels[2:, 1:-1]
        + pixels[1:-1, :-2]
        + pixels[1:-1, 2:]
        - 4 * pixels[1:-1, 1:-1]
    )
    return float(laplacian.var())
