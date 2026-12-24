"""Lab 3: noise, blur and sharpening."""

from __future__ import annotations

import cv2
import numpy as np

from cvlabs.pixels import Image

SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)


def add_salt_and_pepper(image: Image, share: float, rng: np.random.Generator) -> Image:
    """Turn the given share of pixels fully white or fully black, half of each."""
    noisy = image.copy()
    draw = rng.random(image.shape[:2])
    noisy[draw < share / 2] = 0
    noisy[draw > 1 - share / 2] = 255
    return noisy


def gaussian(image: Image, size: int) -> Image:
    return cv2.GaussianBlur(image, (size, size), 0)


def median(image: Image, size: int) -> Image:
    return cv2.medianBlur(image, size)


def sharpen(image: Image) -> Image:
    """Fixed 3x3 kernel: five times the pixel minus its four neighbours."""
    return cv2.filter2D(image, -1, SHARPEN)


def unsharp_mask(image: Image, size: int = 7, amount: float = 0.5) -> Image:
    """Add back a part of what the blur removed. The size sets how wide the strengthened edge is."""
    return cv2.addWeighted(image, 1 + amount, gaussian(image, size), -amount, 0)


def psnr(reference: Image, image: Image) -> float:
    """Peak signal-to-noise ratio in dB. Higher is closer to the reference; equal pictures give infinity."""
    error = float(np.mean((reference.astype(np.float64) - image.astype(np.float64)) ** 2))
    return float("inf") if error == 0 else 10 * np.log10(255**2 / error)
