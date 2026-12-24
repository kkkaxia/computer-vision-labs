"""Lab 4: corners, ORB keypoints and matching between two views."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cvlabs.pixels import Image

Points = NDArray[np.float32]  # N rows of (x, y)


def harris(gray: Image, share: float = 0.01) -> NDArray[np.bool_]:
    """Pixels whose Harris response exceeds the given share of the strongest one."""
    response = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)
    return response > share * response.max()


def shi_tomasi(gray: Image, count: int = 80, quality: float = 0.05, distance: float = 15) -> Points:
    """The strongest corners, at least `distance` pixels apart. count=0 means no limit."""
    found = cv2.goodFeaturesToTrack(gray, count, quality, distance)
    return np.empty((0, 2), np.float32) if found is None else found.reshape(-1, 2)


def refine(gray: Image, points: Points) -> Points:
    """Move corners from whole pixels to the exact crossing of the edges, using the gradient around them."""
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    return cv2.cornerSubPix(gray, points.reshape(-1, 1, 2).copy(), (5, 5), (-1, -1), stop).reshape(-1, 2)


@dataclass(frozen=True)
class Features:
    """ORB keypoints with their 256-bit descriptors."""

    points: Points
    descriptors: NDArray[np.uint8]
    keypoints: tuple[cv2.KeyPoint, ...]


def orb(gray: Image, count: int = 500) -> Features:
    keypoints, descriptors = cv2.ORB_create(nfeatures=count).detectAndCompute(gray, None)
    if descriptors is None:
        return Features(np.empty((0, 2), np.float32), np.empty((0, 32), np.uint8), ())
    return Features(np.array([k.pt for k in keypoints], np.float32), descriptors, tuple(keypoints))


def match(first: Features, second: Features) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Pairs of indices that are each other's nearest neighbour, best first, and their Hamming distances."""
    found = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(first.descriptors, second.descriptors)
    found = sorted(found, key=lambda m: m.distance)
    pairs = np.array([(m.queryIdx, m.trainIdx) for m in found], np.int64).reshape(-1, 2)
    return pairs, np.array([m.distance for m in found], np.float32)


def correct(first: Points, second: Points, matrix: NDArray[np.float64], tolerance: float = 3.0) -> NDArray[np.bool_]:
    """Which matched points really show the same place, when the 2x3 transform between the views is known."""
    expected = first @ matrix[:, :2].T + matrix[:, 2]
    return np.linalg.norm(expected - second, axis=1) <= tolerance
