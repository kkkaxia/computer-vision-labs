"""Lab 5: telling textures apart by their histograms."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.feature import local_binary_pattern

from cvlabs.pixels import Image

Histogram = NDArray[np.float32]


def brightness_histogram(gray: Image, bins: int = 64) -> Histogram:
    """Share of pixels in each brightness range."""
    counts = cv2.calcHist([gray], [0], None, [bins], [0, 256]).ravel()
    return counts / counts.sum()


def pattern_histogram(gray: Image, radius: int = 2, points: int = 16) -> Histogram:
    """Local binary patterns: compares every pixel with the circle around it.

    Describes edges, spots and flat areas instead of brightness, so a brighter photo of the same
    material gives the same histogram.
    """
    codes = local_binary_pattern(gray, points, radius, method="uniform")
    counts = np.bincount(codes.astype(int).ravel(), minlength=points + 2).astype(np.float32)
    return counts / counts.sum()


def similarity(a: Histogram, b: Histogram) -> float:
    """Pearson correlation of two histograms, 1.0 for equal ones."""
    return float(np.corrcoef(a, b)[0, 1])


def tiles(gray: Image, size: int) -> list[Image]:
    """Cut the picture into non-overlapping squares."""
    rows, cols = gray.shape
    return [
        gray[r : r + size, c : c + size]
        for r in range(0, rows - size + 1, size)
        for c in range(0, cols - size + 1, size)
    ]
