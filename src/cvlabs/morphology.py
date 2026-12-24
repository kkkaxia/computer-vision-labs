"""Labs 3 and 5: thresholds and cleaning of binary masks (object = 255, background = 0)."""

from __future__ import annotations

import cv2
import numpy as np

from cvlabs.pixels import Image


def threshold(gray: Image, value: float, *, dark_objects: bool = False) -> Image:
    """Everything above the value becomes 255. With dark_objects the result is inverted."""
    mode = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
    return cv2.threshold(gray, value, 255, mode)[1]


def otsu(gray: Image) -> float:
    """Threshold that splits the histogram into two groups with the smallest spread inside each."""
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]


def _square(size: int) -> Image:
    return np.ones((size, size), np.uint8)


def opened(mask: Image, size: int) -> Image:
    """Erosion, then dilation: removes specks smaller than the square, keeps the size of larger objects."""
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _square(size))


def closed(mask: Image, size: int) -> Image:
    """Dilation, then erosion: fills holes and gaps smaller than the square."""
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _square(size))


def clean(mask: Image, size: int) -> Image:
    """Opening first, so that specks are gone before closing could glue them to the objects."""
    return closed(opened(mask, size), size)


def count_objects(mask: Image) -> int:
    """Number of separate white regions."""
    return cv2.connectedComponents(mask)[0] - 1


def overlap(mask: Image, truth: Image) -> float:
    """Intersection over union of two masks, 1.0 when they are equal."""
    a, b = mask > 0, truth > 0
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0
