"""Lab 1: a picture as an array of numbers.

All functions take and return RGB or gray images of type uint8, indexed as [row, column].
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def read(path: Path) -> Image:
    """Read a colour picture as RGB. OpenCV alone returns None for a missing file, without an error."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"no picture in {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop(image: Image, top: int, left: int, height: int, width: int) -> Image:
    """Cut out a rectangle. Raises ValueError when it does not fit, instead of returning a smaller piece."""
    rows, cols = image.shape[:2]
    if not (0 <= top < top + height <= rows and 0 <= left < left + width <= cols):
        raise ValueError(f"rectangle {height}x{width} at ({top}, {left}) does not fit in {rows}x{cols}")
    return image[top : top + height, left : left + width].copy()


def add_border(image: Image, width: int, color: tuple[int, int, int]) -> Image:
    """Paint a border of the given width over the edges of the picture."""
    framed = image.copy()
    framed[:width], framed[-width:] = color, color
    framed[:, :width], framed[:, -width:] = color, color
    return framed


def swap_channels(image: Image) -> Image:
    """RGB to BGR or back. OpenCV reads files as BGR, matplotlib and Pillow expect RGB."""
    return image[:, :, ::-1].copy()


def keep_channel(image: Image, channel: int) -> Image:
    """Keep one colour channel and set the other two to zero."""
    single = np.zeros_like(image)
    single[:, :, channel] = image[:, :, channel]
    return single


def negative(image: Image) -> Image:
    return 255 - image


def to_gray(image: Image) -> Image:
    """0.299 R + 0.587 G + 0.114 B: green counts most, because the eye is most sensitive to it."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
