"""Lab 2: resizing, rotating and mirroring."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from cvlabs.pixels import Image


def thumbnail(image: Image, width: int) -> Image:
    """Shrink to the given width and keep the proportions. INTER_AREA averages pixels and avoids moire."""
    rows, cols = image.shape[:2]
    return cv2.resize(image, (width, round(rows * width / cols)), interpolation=cv2.INTER_AREA)


def rotation_matrix(image: Image, angle: float, scale: float = 1.0) -> NDArray[np.float64]:
    """2x3 matrix of a rotation around the centre of the picture, counter-clockwise, in degrees."""
    rows, cols = image.shape[:2]
    return cv2.getRotationMatrix2D(((cols - 1) / 2, (rows - 1) / 2), angle, scale)


def rotate(image: Image, angle: float, scale: float = 1.0) -> Image:
    """Rotate and scale around the centre; the size of the picture does not change, so corners are cut off."""
    rows, cols = image.shape[:2]
    return cv2.warpAffine(image, rotation_matrix(image, angle, scale), (cols, rows))
