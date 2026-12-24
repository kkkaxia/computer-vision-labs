"""Lab 6: Canny edges and the Hough transform for lines and circles."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from cvlabs.pixels import Image

Circles = NDArray[np.float32]  # N rows of (x, y, radius)
Segments = NDArray[np.int32]  # N rows of (x1, y1, x2, y2)


def canny(gray: Image, low: int, high: int, blur: int = 5) -> Image:
    """Edge map. Weak edges (above low) stay only when they touch a strong one (above high)."""
    smooth = cv2.GaussianBlur(gray, (blur, blur), 0) if blur else gray
    return cv2.Canny(smooth, low, high)


def agreement(found: Image, reference: Image) -> tuple[float, float]:
    """Precision and recall of an edge map against a reference, with a tolerance of one pixel."""
    near = np.ones((3, 3), np.uint8)
    precision = np.mean(cv2.dilate(reference, near)[found > 0] > 0)
    recall = np.mean(cv2.dilate(found, near)[reference > 0] > 0)
    return float(precision), float(recall)


def segments(edges: Image, votes: int, min_length: int = 60, max_gap: int = 10) -> Segments:
    """Straight segments found by the probabilistic Hough transform.

    OpenCV 4 returns an array of shape (N, 1, 4), OpenCV 5 returns (N, 4), so the result is reshaped.
    """
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, votes, minLineLength=min_length, maxLineGap=max_gap)
    return np.empty((0, 4), np.int32) if found is None else found.reshape(-1, 4)


def circles(gray: Image, votes: int, distance: float, radius: tuple[int, int]) -> Circles:
    """Circles found by the Hough transform. Fewer votes accept more circles, also false ones."""
    found = cv2.HoughCircles(
        cv2.medianBlur(gray, 5),
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=distance,
        param1=120,
        param2=votes,
        minRadius=radius[0],
        maxRadius=radius[1],
    )
    return np.empty((0, 3), np.float32) if found is None else found.reshape(-1, 3)
