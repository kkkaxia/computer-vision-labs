"""Lab 2: brightness, contrast and histograms."""

from __future__ import annotations

import cv2
import numpy as np

from cvlabs.pixels import Image


def linear(image: Image, gain: float = 1.0, bias: float = 0.0) -> Image:
    """gain * value + bias, limited to 0..255.

    cv2.convertScaleAbs looks like the same operation, but it takes the absolute value first,
    so with a negative bias the darkest pixels become bright again.
    """
    return np.clip(np.rint(image.astype(np.float32) * gain + bias), 0, 255).astype(np.uint8)


def contrast(image: Image, gain: float, pivot: float = 127.5) -> Image:
    """Push values away from the pivot (gain > 1) or towards it (gain < 1)."""
    return linear(image, gain, pivot * (1 - gain))


def add_haze(image: Image, amount: float) -> Image:
    """Mix the picture with light gray, which squeezes its values into a narrow bright range."""
    return linear(image, 1 - amount, 210 * amount)


def equalize(gray: Image) -> Image:
    """Global histogram equalisation."""
    return cv2.equalizeHist(gray)


def tonal_range(gray: Image) -> int:
    """Distance between the 1st and the 99th percentile: how much of the 0..255 scale is in use."""
    low, high = np.percentile(gray, [1, 99])
    return round(float(high - low))
