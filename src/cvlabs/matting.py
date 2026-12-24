"""Lab 8: cutting an object out of a photo, montage, depth and the portrait effect."""

from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from cvlabs.pixels import Image
from cvlabs.weights import fetch

Mask = NDArray[np.float32]  # values 0..1

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics, used when the networks were trained
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _predict(name: str, image: Image, rows: int, cols: int) -> Mask:
    """Run a network that returns one map and scale that map to 0..1 and to the size of the picture."""
    session = ort.InferenceSession(fetch(name), providers=["CPUExecutionProvider"])
    small = cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA)
    batch = ((small.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1)[None]
    output = session.run(None, {session.get_inputs()[0].name: batch})[0].reshape(rows, cols)
    span = float(output.max() - output.min())
    scaled = (output - output.min()) / span if span else np.zeros_like(output)
    return cv2.resize(scaled.astype(np.float32), (image.shape[1], image.shape[0]))


def alpha(image: Image) -> Mask:
    """How much each pixel belongs to the main object, from U2-Net-p (4.6 MB)."""
    return _predict("u2netp", image, 320, 320)


def depth(image: Image) -> Mask:
    """Relative closeness from one photo, 1 = nearest, from Depth Anything Small. It has no unit."""
    rows, cols = image.shape[:2]
    scale = 518 / min(rows, cols)
    return _predict("depth_anything_small", image, *(round(side * scale / 14) * 14 for side in (rows, cols)))


def blend(front: Image, back: Image, mask: Mask) -> Image:
    """front * mask + back * (1 - mask), so half-transparent edges mix both pictures."""
    weight = mask[..., None]
    return np.rint(front * weight + back * (1 - weight)).astype(np.uint8)


def paste(item: Image, mask: Mask, back: Image, height: float = 0.6, bottom: float = 0.95) -> Image:
    """Montage: trim the object, scale it to a share of the background height and stand it at the given level."""
    ys, xs = np.nonzero(mask > 0.5)
    if ys.size == 0:
        raise ValueError("the mask is empty, no object was found")
    window = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    item, mask = item[window], mask[window]
    scale = min(height * back.shape[0] / item.shape[0], 0.95 * back.shape[1] / item.shape[1])
    size = (max(1, round(item.shape[1] * scale)), max(1, round(item.shape[0] * scale)))
    way = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    item, mask = cv2.resize(item, size, interpolation=way), cv2.resize(mask, size)
    top = max(0, round(bottom * back.shape[0]) - size[1])
    left = (back.shape[1] - size[0]) // 2
    result = back.copy()
    spot = np.s_[top : top + size[1], left : left + size[0]]
    result[spot] = blend(item, back[spot], np.clip(mask, 0, 1))
    return result


def portrait(image: Image, mask: Mask, closeness: Mask, strength: int = 31) -> Image:
    """Keep the object sharp and blur the rest more, the further away it is."""
    result = image.copy()
    edges = np.linspace(0, 1, 6)
    for near, size in zip(edges[:-1][::-1], np.linspace(3, strength, 5), strict=True):
        blurred = cv2.GaussianBlur(image, (int(size) | 1, int(size) | 1), 0)
        result = np.where((closeness <= near + 0.2)[..., None], blurred, result)
    return blend(image, result.astype(np.uint8), mask)
